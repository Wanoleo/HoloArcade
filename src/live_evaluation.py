"""Automatic, session-based live gesture testing during gameplay; never reads test.csv.

Evaluation is CUMULATIVE: every scored observation is appended to dataset/live/<session>.jsonl and
all saved, compatible observations (same classifiers, preprocessing and reference templates) are
loaded again on every game start and on application launch, so the report shows metrics recomputed
from all previous plus current gameplay observations. Live data is never read by training.

Whenever a game starts, a new session (a file / batch of observations) begins. Each distinct held hand pose (a gesture event: the
pose must be steady for HOLD_S and is captured once until the hand moves to a new pose or leaves)
is frozen as one observation. The independent template reference evaluator
(src.reference_evaluator) assigns it an ESTIMATED reference label or rejects it as ambiguous /
insufficiently similar. Accepted observations are classified by KNN, SVM and Random Forest on the
identical frozen features in a background worker process, compared with the reference label and
accumulated into the session's metrics. Nothing is asked of the player.

Reference labels come only from the template matcher, which never sees any classifier output.
They are estimated labels, not human-verified ground truth, so reported numbers are agreement with
the dataset reference, not verified accuracy. Model confidence and inter-model agreement are never
used as labels.
"""
from __future__ import annotations
import json
import time
import uuid
import atexit
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from src.config import GESTURE_CLASSES, MODELS_DIR, PROJECT_ROOT
from src.preprocessing import normalize_landmarks
from src.reference_evaluator import load_reference

MODEL_NAMES = ("knn", "svm", "random_forest")
LIVE_DIR = PROJECT_ROOT / "dataset" / "live"

# Background-capture tuning, measured on real recorded hand sequences and real webcam footage.
HOLD_S = 0.6                  # continuous steady pose required before a background capture
STABILITY_THRESHOLD = 0.10    # mean 2-D landmark shift vs a smoothed reference (wrist/scale normalized)
REFERENCE_SMOOTHING = 0.3     # EMA weight of the newest pose in the reference
DROPOUT_TOLERANCE_S = 0.35    # brief tracking dropouts do not restart the hold
MIN_CAPTURE_INTERVAL_S = 1.0  # never capture more often than this
MAX_IN_FLIGHT = 8             # bounded inference backlog; extra captures are dropped (and counted)
REFERENCE_SOURCE = "reference_template"
DIAGNOSTICS_SUBDIR = "diagnostics"   # per-event reference decisions (accepted AND rejected); never scored
PREPROCESSING_VERSION = "normalize_landmarks:wrist-centred,max-distance-scaled:v1"
EVALUATION_METHOD = "reference_template:event-0.6s:abstain<0.50:v1"


_MODEL_CACHE = {}


def _load_models(models_dir):
    """Load the saved classifiers once per launch; sessions share them read-only (predict_proba only)."""
    key = str(Path(models_dir).resolve())
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = {n: joblib.load(Path(models_dir) / f"{n}_model.joblib") for n in MODEL_NAMES}
    return _MODEL_CACHE[key]


def _infer_with(models, features):
    """Run every model on the identical frozen observation."""
    predictions = {}
    for name, model in models.items():
        start = time.perf_counter()
        probabilities = model.predict_proba(features)[0]
        idx = int(np.argmax(probabilities))
        predictions[name] = {"label": str(model.classes_[idx]), "confidence": float(probabilities[idx]), "latency_ms": (time.perf_counter()-start)*1000}
    return predictions


# Background inference runs in ONE worker process shared by all sessions of a launch. A worker
# thread made every capture stall the game loop ~100 ms (KNN/RF inference holds Python's GIL).
_PROCESS_POOL = None
_WORKER_MODELS = None


def _worker_init(models_dir):
    global _WORKER_MODELS
    _WORKER_MODELS = _load_models(models_dir)


def _worker_infer(features):
    return _infer_with(_WORKER_MODELS, features)


def _shared_process_pool(models_dir):
    global _PROCESS_POOL
    if _PROCESS_POOL is None:
        _PROCESS_POOL = ProcessPoolExecutor(max_workers=1, initializer=_worker_init, initargs=(str(models_dir),))
        atexit.register(shutdown_worker)
        _PROCESS_POOL.submit(int)  # start the worker and load models now, off the game loop
    return _PROCESS_POOL


def shutdown_worker():
    global _PROCESS_POOL
    if _PROCESS_POOL is not None:
        _PROCESS_POOL.shutdown(wait=False, cancel_futures=True)
        _PROCESS_POOL = None


_SIGNATURES = {}


def _model_version(models_dir):
    """Content hash of the three saved classifiers (identical bytes = identical models)."""
    import hashlib
    h = hashlib.sha256()
    for n in MODEL_NAMES:
        f = Path(models_dir) / f"{n}_model.joblib"
        h.update(f.read_bytes() if f.exists() else b"missing")
    return h.hexdigest()[:16]


def compatibility_signature(models_dir=MODELS_DIR, reference=None):
    """Observations are only combined when all of these match."""
    key = (str(Path(models_dir).resolve()), getattr(reference, "version", None))
    if key not in _SIGNATURES:
        _SIGNATURES[key] = {"model_version": _model_version(models_dir),
                            "reference_version": getattr(reference, "version", None),
                            "preprocessing_version": PREPROCESSING_VERSION,
                            "evaluation_method": EVALUATION_METHOD}
    return _SIGNATURES[key]


def _legacy_model_version(models_dir):
    meta = Path(models_dir) / "model_metadata.json"
    return str(meta.stat().st_mtime_ns) if meta.exists() else "unknown"


def _reverified(row, reference):
    """True when the CURRENT reference, applied to the row's stored (frozen) observation, accepts it with the
    same label it was scored against. Used for rows labeled by an earlier version of the reference templates:
    the stored features are wrist-centred and uniformly scaled, and the reference is translation and scale
    invariant, so this re-labels exactly the observation the classifiers saw. Rows it would now reject or
    label differently are excluded, never relabeled."""
    if reference is None or not hasattr(reference, "evaluate"):
        return False
    try:
        feats = row["features"]
        feats = json.loads(feats) if isinstance(feats, str) else feats
        out = reference.evaluate(np.asarray(feats[:63], dtype=float).reshape(21, 3), row.get("handedness", "Right"))
    except (KeyError, TypeError, ValueError):
        return False
    return bool(out.get("accepted")) and out.get("label") == row.get("actual") == row.get("reference_label")


def _compatible(row, signature, models_dir, reference):
    compat = row.get("compat")
    if compat == signature:
        return True
    if compat is not None:
        same_pipeline = all(compat.get(k) == signature.get(k) for k in ("model_version", "preprocessing_version", "evaluation_method"))
    else:   # written before signatures existed: same model files (metadata stamp) and a reference label
        same_pipeline = row.get("model_version") == _legacy_model_version(models_dir) and "reference_label" in row
    return same_pipeline and signature.get("reference_version") is not None and _reverified(row, reference)


def load_history(directory, signature, models_dir=MODELS_DIR, reference=None, exclude_session=None):
    """All saved, valid, compatible reference-scored observations, de-duplicated by trial_id."""
    rows, seen = [], set()
    directory = Path(directory)
    if not directory.exists():
        return rows
    for f in sorted(directory.glob("*.jsonl"), key=lambda x: (x.stat().st_mtime, x.name)):
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue                       # corrupted line: skipped, never guessed
            if not isinstance(row, dict) or row.get("session_id") == exclude_session:
                continue
            if (row.get("ground_truth_source") != REFERENCE_SOURCE or not row.get("valid")
                    or row.get("actual") not in GESTURE_CLASSES or not isinstance(row.get("predictions"), dict)
                    or not row.get("trial_id") or row["trial_id"] in seen):
                continue
            if not _compatible(row, signature, models_dir, reference):
                continue
            seen.add(row["trial_id"])
            rows.append(row)
    return rows


def load_event_log(directory, reference_version):
    """Cumulative reference decisions for every sampled gesture event logged with this reference version."""
    stats = {"events": 0, "accepted": 0, "rejected": 0, "too_far": 0, "ambiguous": 0, "invalid": 0,
             "candidates": {g: {"accepted": 0, "rejected": 0} for g in GESTURE_CLASSES}}
    folder = Path(directory) / DIAGNOSTICS_SUBDIR
    if not folder.exists():
        return stats
    seen = set()
    for f in sorted(folder.glob("*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not isinstance(e, dict) or e.get("reference_version") != reference_version or e.get("event_id") in seen:
                continue
            seen.add(e.get("event_id"))
            stats["events"] += 1
            key = "accepted" if e.get("accepted") else "rejected"
            stats[key] += 1
            if not e.get("accepted") and e.get("reason") in ("too_far", "ambiguous", "invalid"):
                stats[e["reason"]] += 1
            if e.get("candidate") in stats["candidates"]:
                stats["candidates"][e["candidate"]][key] += 1
    return stats


def compute_metrics(rows, name, confidence_threshold=0.5):
    """Metrics recomputed directly from the reference labels and predictions of all given rows."""
    rows = [r for r in rows if r.get("valid") and r.get("actual") in GESTURE_CLASSES]
    if not rows:
        return {"trials": 0, "accuracy": None}
    labels = list(GESTURE_CLASSES)
    actual = [r["actual"] for r in rows]
    predicted = []
    for row in rows:
        p = row["predictions"].get(name, {})
        predicted.append(p.get("label") if p.get("confidence", 0) >= confidence_threshold else "abstain")
    # Macro averages cover the gestures that occur (as reference label or prediction);
    # gestures never seen would otherwise add an undefined 0 and deflate the macro score.
    present = [g for g in labels if g in actual or g in predicted]
    precision, recall, f1, _ = precision_recall_fscore_support(actual, predicted, labels=present, average="macro", zero_division=0)
    correct = sum(a == p for a,p in zip(actual,predicted))
    pc, rc, fc, support = precision_recall_fscore_support(actual, predicted, labels=labels, average=None, zero_division=0)
    return {"trials":len(rows), "correct":correct, "incorrect":len(rows)-correct,
            "accuracy":accuracy_score(actual,predicted), "precision":precision, "recall":recall, "f1":f1,
            "missed":sum(not r.get("detected", True) for r in rows), "abstentions":predicted.count("abstain"),
            "average_latency_ms": float(np.mean([r["predictions"][name]["latency_ms"] for r in rows if name in r["predictions"]])) if any(name in r["predictions"] for r in rows) else None,
            "average_fps": float(np.mean([r["fps"] for r in rows if r.get("fps")])) if any(r.get("fps") for r in rows) else None,
            "labels":labels + ["abstain"], "macro_labels":present, "confusion_matrix":confusion_matrix(actual,predicted,labels=labels+["abstain"]).tolist(),
            "per_gesture":{g: {"correct":sum(a==g and p==g for a,p in zip(actual,predicted)), "total":int(support[i]), "predicted":predicted.count(g), "precision":float(pc[i]), "recall":float(rc[i]), "f1":float(fc[i])} for i, g in enumerate(labels)},
            "hands":{h:{"correct":sum(r.get("handedness")==h and a==p for r,a,p in zip(rows,actual,predicted)), "total":sum(r.get("handedness")==h for r in rows)} for h in ("Left","Right")}}


_REPORT_CACHE = {}


def cumulative_report(live=None, directory=None, models_dir=MODELS_DIR):
    """Report data: cumulative metrics over all saved compatible observations plus the running session.

    Without a running session (fresh launch, report opened first) the saved history alone is shown.
    Returns {} when nothing has ever been scored. Metrics are cached until the observation set changes.
    """
    if live is not None:
        history, current = live.history, live.records
        signature = live.compat
    else:
        from src.reference_evaluator import load_reference
        directory = Path(LIVE_DIR if directory is None else directory)
        reference = load_reference()
        signature = compatibility_signature(models_dir, reference)
        stamp = tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(directory.glob("*.jsonl"))) if directory.exists() else ()
        key = ("history", str(directory), stamp)
        if key not in _REPORT_CACHE:
            _REPORT_CACHE.clear()
            _REPORT_CACHE[key] = load_history(directory, signature, models_dir, reference)
        history, current = _REPORT_CACHE[key], []
    rows = history + current
    if not rows and live is None:
        return {}
    mkey = ("metrics", id(history), len(history), len(current), current[-1]["trial_id"] if current else None)
    metrics = _REPORT_CACHE.get(mkey)
    if metrics is None:
        metrics = {n: compute_metrics(rows, n) for n in MODEL_NAMES}
        _REPORT_CACHE[mkey] = metrics
    summary = {n: m for n, m in metrics.items()}
    sessions = {r.get("session_id") for r in rows}
    games = {}
    for r in rows:
        games[r.get("game")] = games.get(r.get("game"), 0) + 1
    summary["cumulative"] = {"scored": len(rows), "previous": len(history), "this_session": len(current),
                             "sessions": len(sessions), "games": games,
                             "first_at": min((r.get("timestamp", "") for r in rows), default=None),
                             "signature": signature}
    summary["last_scored_at"] = max((r.get("timestamp", "") for r in rows), default=None)
    log_dir = live.directory if live is not None else directory
    summary["reference_events"] = load_event_log(log_dir, signature.get("reference_version"))
    if live is not None:
        counters = live.counter_snapshot()
        counters.update(cumulative_scored=len(rows), previous_scored=len(history))
        summary.update(session=live.session_id, game=live.game or "game", started_at=live.started_at, counters=counters,
                       runtime={"frames": live.frame_count,
                                "detection_coverage": live.detected_frames / live.frame_count if live.frame_count else None,
                                "tracking_latency_ms": sum(live.tracking_times) / len(live.tracking_times) if live.tracking_times else None})
    else:
        summary.update(session=None, game=None, started_at=None, counters={"cumulative_scored": len(rows), "previous_scored": len(rows)},
                       runtime={})
    return summary


class LiveEvaluation:
    def __init__(self, directory=None, models_dir=MODELS_DIR, models=None, asynchronous=False, reference=None, game=None):
        directory = LIVE_DIR if directory is None else directory
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._use_process = asynchronous and models is None
        # In process mode the models live only in the worker process (no load stall in the game loop).
        self.models = models if models is not None else ({} if self._use_process else _load_models(models_dir))
        if self._use_process:
            self.executor = _shared_process_pool(models_dir)
        else:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-eval") if asynchronous else None
        self.reference = reference if reference is not None else load_reference()
        self._in_flight = {}           # trial_id -> Future
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.session_id = uuid.uuid4().hex
        self.path = self.directory / f"{self.session_id}.jsonl"
        self.status = "Automatic testing: watching for gesture events"
        self.records = []              # reference-accepted, classified, scored observations (persisted)
        self.observations = []         # reference-accepted observations awaiting background inference
        self.event_log = []            # every sampled gesture event with the reference decision (diagnostics)
        self.frame_count = 0
        self.detected_frames = 0
        self.tracking_times = []
        self.counters = {"detected": 0, "captured": 0, "reference_accepted": 0, "reference_rejected": 0,
                         "rejected_too_far": 0, "rejected_ambiguous": 0, "rejected_invalid": 0,
                         "inferred": 0, "inference_failed": 0, "scored": 0, "dropped": 0}
        self.last_captured_at = -1e9
        meta = Path(models_dir) / "model_metadata.json"
        self.model_version = str(meta.stat().st_mtime_ns) if meta.exists() else "unknown"
        self.game = game
        # Cumulative evaluation: previous compatible observations from earlier sessions and launches.
        self.compat = compatibility_signature(models_dir, self.reference)
        self.history = load_history(self.directory, self.compat, models_dir, self.reference, exclude_session=self.session_id)
        self.diagnostics_path = self.directory / DIAGNOSTICS_SUBDIR / f"{self.session_id}.jsonl"
        self._seen = {r["trial_id"] for r in self.history}
        self.reset_stability()

    # ------------------------------------------------------------------ state helpers
    def reset_stability(self):
        self.stable_since = None
        self._stable_pose = None
        self._stable_hand = None
        self._last_seen = None
        self._armed = True
        self.hold_progress = 0.0

    @property
    def reference_available(self):
        return self.reference is not None

    @property
    def pending(self):
        """Oldest accepted observation still awaiting classifier inference (or None)."""
        return self.observations[0] if self.observations else None

    @property
    def future(self):
        """Most recent unfinished inference job (None when the worker is idle)."""
        return next(reversed(self._in_flight.values()), None) if self._in_flight else None

    @property
    def inference_backlog(self):
        return len(self._in_flight)

    def counter_snapshot(self):
        c = self.counters
        return {"detected_observations": c["detected"], "gesture_events": c["captured"],
                "reference_accepted": c["reference_accepted"], "reference_rejected": c["reference_rejected"],
                "rejected_too_far": c["rejected_too_far"], "rejected_ambiguous": c["rejected_ambiguous"],
                "rejected_invalid": c["rejected_invalid"], "inferred": c["inferred"],
                "inference_failed": c["inference_failed"], "inference_backlog": self.inference_backlog,
                "awaiting_inference": len(self.observations), "scored": len(self.records),
                "dropped": c["dropped"], "reference_available": self.reference_available}

    @staticmethod
    def _select_hand(detection):
        return detection if detection.detected else None

    def observe(self, detection):
        """Count one evaluated gameplay frame (detected observations counter)."""
        if detection.detected:
            self.counters["detected"] += 1

    # ------------------------------------------------------------------ gesture-event capture
    def update(self, detection, game, prediction=None, fps=None, now=None):
        """Capture each held, steady pose once (one gesture event). Never blocks or prompts the player."""
        now = time.monotonic() if now is None else now
        self.game = game
        hand = self._select_hand(detection)
        try:
            pose = normalize_landmarks(hand.features).reshape(21, 3) if hand is not None else None
        except (ValueError, TypeError):
            pose = None
        if pose is None:
            if self._last_seen is None or now - self._last_seen > DROPOUT_TOLERANCE_S:
                self.stable_since = None
                self._stable_pose = None
                self._stable_hand = None
                self._armed = True          # hand left: the next steady pose is a new event
                self.hold_progress = 0.0
            return False
        self._last_seen = now
        identity = hand.handedness
        if self._stable_pose is None or identity != self._stable_hand:
            moved = True
        else:
            moved = float(np.mean(np.linalg.norm(pose[:, :2] - self._stable_pose[:, :2], axis=1))) > STABILITY_THRESHOLD
        if moved:
            self.stable_since = now
            self._stable_pose = pose.copy()
            self._stable_hand = identity
            self._armed = True              # a new pose is a new gesture event once it is held
        else:
            self._stable_pose = (1 - REFERENCE_SMOOTHING) * self._stable_pose + REFERENCE_SMOOTHING * pose
        held = now - self.stable_since
        self.hold_progress = min(1.0, held / HOLD_S) if self._armed else 0.0
        if self._armed and held >= HOLD_S and now - self.last_captured_at >= MIN_CAPTURE_INTERVAL_S:
            self._armed = False             # never count the same held pose twice
            return self.capture(detection, game, prediction, fps, now=now) is not None
        return False

    guided_update = update

    def capture(self, detection, game, prediction=None, fps=None, now=None):
        """Freeze one gesture event, label it with the reference, and queue identical-input inference."""
        now = time.monotonic() if now is None else now
        self.game = game
        hand = self._select_hand(detection)
        if hand is None:
            return None
        if len(self._in_flight) >= MAX_IN_FLIGHT:
            self.counters["dropped"] += 1
            return None
        self.counters["captured"] += 1
        self.last_captured_at = now
        raw = np.asarray(hand.landmarks_xyz if getattr(hand, "landmarks_xyz", None) is not None
                         else np.asarray(hand.features).reshape(21, 3), dtype=float).reshape(21, 3)
        if self.reference is None:
            ref = {"label": None, "accepted": False, "reason": "invalid", "candidate": None, "distance": None, "ratio": None}
        else:
            ref = self.reference.evaluate(raw, hand.handedness)   # independent of every classifier
        trial_id = uuid.uuid4().hex if ref["accepted"] else None
        self._log_event(hand, ref, game, prediction, trial_id)
        if not ref["accepted"]:
            self.counters["reference_rejected"] += 1
            self.counters[f"rejected_{ref['reason']}"] = self.counters.get(f"rejected_{ref['reason']}", 0) + 1
            return None
        self.counters["reference_accepted"] += 1
        features = normalize_landmarks(hand.features).reshape(1, -1)
        result = {"session_id": self.session_id, "trial_id": trial_id,
                  "timestamp": datetime.now(timezone.utc).isoformat(), "game": game,
                  "handedness": hand.handedness, "detected": True, "capture_mode": "automatic_event",
                  "model_version": self.model_version, "fps": fps, "predictions": {}, "inference_status": "pending",
                  "reference_label": ref["label"], "reference_distance": ref["distance"], "reference_ratio": ref["ratio"],
                  "smoothed_prediction": getattr(prediction, "smoothed_label", None),
                  "triggered_gesture": getattr(prediction, "triggered_gesture", None),
                  "classifier_label": getattr(prediction, "classifier_label", None),
                  "fallback_label": getattr(prediction, "fallback_label", None),
                  "features": features[0].tolist(), "captured_monotonic": now}
        self.observations.append(result)
        if self.executor:
            frozen = features.copy()
            frozen.flags.writeable = False
            job = _worker_infer if self._use_process else self._infer
            self._in_flight[result["trial_id"]] = self.executor.submit(job, frozen)
        else:
            try:
                self._finish(result, self._infer(features))
            except Exception as exc:
                self._fail(result, exc)
        return result

    def _log_event(self, hand, ref, game, prediction, trial_id=None):
        """Diagnostic record of one sampled gesture event and the reference decision (accepted or rejected).
        Kept apart from the scored observations; it lets rejected attempts be traced after a session."""
        try:
            pose = normalize_landmarks(hand.features).tolist()
        except (ValueError, TypeError):
            pose = None
        event = {"event_id": uuid.uuid4().hex, "trial_id": trial_id, "session_id": self.session_id, "timestamp": datetime.now(timezone.utc).isoformat(),
                 "game": game, "handedness": hand.handedness, "reference_version": getattr(self.reference, "version", None),
                 "accepted": bool(ref.get("accepted")), "reason": ref.get("reason"), "label": ref.get("label"),
                 "candidate": ref.get("candidate"), "distance": ref.get("distance"), "ratio": ref.get("ratio"),
                 "class_distances": ref.get("class_distances"),
                 "live_prediction": getattr(prediction, "smoothed_label", None) or getattr(prediction, "classifier_label", None),
                 "features": pose}
        try:
            self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            with self.diagnostics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, default=float) + "\n")
        except OSError:
            pass
        self.event_log.append(event)

    def _infer(self, features):
        return _infer_with(self.models, features)

    def _fail(self, obs, exc):
        self.observations.remove(obs)
        self.counters["inference_failed"] += 1
        print(f"[Live evaluation] Inference failed: {exc}")

    def _finish(self, obs, predictions):
        """Score one observation against its reference label and persist it."""
        self.observations.remove(obs)
        self.counters["inferred"] += 1
        if obs["trial_id"] in self._seen:
            return                              # never count an observation twice
        self._seen.add(obs["trial_id"])
        row = dict(obs, predictions=predictions, inference_status="complete", actual=obs["reference_label"],
                   ground_truth_source=REFERENCE_SOURCE, valid=True, compat=self.compat)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.records.append(row)
        self.counters["scored"] += 1

    def poll(self):
        """Collect finished background inference and score it. Returns the number newly scored."""
        scored = 0
        for trial_id, fut in list(self._in_flight.items()):
            if not fut.done():
                continue
            del self._in_flight[trial_id]
            obs = next((o for o in self.observations if o["trial_id"] == trial_id), None)
            if obs is None:
                continue
            try:
                predictions = fut.result()
            except Exception as exc:
                self._fail(obs, exc)
                continue
            self._finish(obs, predictions)
            scored += 1
        return scored

    def wait_for_inference(self, timeout=5.0):
        for fut in list(self._in_flight.values()):
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass
        self.poll()

    def close(self):
        if self.executor and self._use_process:
            # Shared worker: drop this session's queued jobs without blocking the next game.
            for fut in self._in_flight.values():
                fut.cancel()
            self.executor = None
        elif self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
        self.poll()

    @property
    def all_rows(self):
        """Previous compatible observations plus this session's, in order."""
        return self.history + self.records

    def metrics(self, name, confidence_threshold=0.5, cumulative=True):
        """Cumulative metrics (default) or this session only; always recomputed from the rows."""
        return compute_metrics(self.all_rows if cumulative else self.records, name, confidence_threshold)
