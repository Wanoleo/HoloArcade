"""Independent template-based gesture reference evaluator for automatic live testing.

The reference labels produced here are ESTIMATED labels, not human-verified ground truth. They come
from a nearest-prototype matcher built only from the original labeled gesture recordings
(dataset/raw). It never consults KNN, SVM or Random Forest, so it cannot copy their predictions.

Deliberately different from the deployed classifiers:
  * Representation: landmarks are canonicalized (wrist-centred, the Left hand mirrored onto the
    Right, scaled by palm length, depth down-weighted) and per-finger joint-curl angles (which are
    rotation invariant) are appended. The classifiers use max-distance-scaled coordinates plus
    engineered geometric features and a StandardScaler.
  * Matcher: a few k-means prototypes per gesture (not all 7,457 samples like KNN), Euclidean
    nearest-prototype matching, with no learned decision boundaries.
  * Rejection: an observation is labeled only if it is close enough to its nearest prototype
    (per-gesture distance limit taken from the training samples) AND clearly closer to that
    gesture than to any other (distance-ratio margin). Otherwise the reference abstains and the
    observation is excluded from scoring; it is never assigned an arbitrary label.

Validation (``python -m src.reference_evaluator``) uses leave-one-recorded-session-out grouped
validation: prototypes and thresholds are built on the training folds only, then applied to the
held-out recording. The final templates are then built on the complete cleaned dataset.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import GESTURE_CLASSES, LANDMARK_COLUMNS, MODELS_DIR, PROJECT_ROOT

TEMPLATES_PATH = MODELS_DIR / "reference_templates.npz"
VALIDATION_PATH = PROJECT_ROOT / "results" / "metrics" / "reference_evaluator_validation.json"

# Fixed design parameters (chosen a priori, documented in the validation report).
PROTOTYPES_PER_CLASS = 10
DISTANCE_QUANTILE = 0.97      # distance limit = this quantile of HELD-OUT-recording distances
# The distance limit is an out-of-distribution guard ("is this a recorded kind of hand pose at all"),
# one value shared by every gesture, calibrated on recordings the prototypes were NOT built from
# (leave-one-recording-group-out inside the training data). Which gesture it is, and whether that is
# clear, is decided by the nearest prototype and the distance-ratio margin.
# The original design used per-gesture limits from the training samples themselves. That measured how
# uniformly each gesture happened to be recorded, not how far a valid new instance may lie: two_fingers
# (recorded very uniformly) got 0.67 and open_palm 0.83 versus 1.5-2.5 for the others, while correctly
# matched live gestures typically sit at 0.7-1.4. Live two_fingers poses were therefore rejected as
# "too_far" and never scored (grouped validation with live-like perturbation: 20% two_fingers coverage).
MAX_DISTANCE_RATIO = 0.80     # nearest / nearest-other-gesture must be at most this
Z_WEIGHT = 0.5                # MediaPipe depth is noisier than x/y
ANGLE_WEIGHT = 0.6
# In-plane hand orientation is kept: thumbs_up vs pointing is defined partly by orientation. Natural
# orientation variation is covered by having several prototypes per gesture. A rotation-normalized
# variant was compared once on the same grouped validation (coverage 0.679 / accepted accuracy 0.945
# vs 0.703 / 0.965 without rotation); this single design choice is disclosed in the report.
ROTATION_INVARIANT = False
RANDOM_STATE = 0

_FINGER_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def canonicalize(landmarks, handedness: str) -> np.ndarray:
    """Position-, scale- and handedness-invariant reference representation."""
    p = np.asarray(landmarks, dtype=np.float64).reshape(21, 3).copy()
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite landmarks")
    p -= p[0]
    if str(handedness).lower().startswith("l"):
        p[:, 0] *= -1.0                       # mirror the left hand onto the right
    axis = p[9, :2]
    palm = float(np.linalg.norm(axis))
    if palm < 1e-6:
        raise ValueError("degenerate hand")
    if ROTATION_INVARIANT:
        angle = np.arctan2(axis[0], -axis[1])  # rotate wrist->middle MCP to point straight up (-y)
        c, s = np.cos(angle), np.sin(angle)
        p = np.column_stack([p[:, :2] @ np.array([[c, -s], [s, c]]).T, p[:, 2]])
    p = p / palm
    p[:, 2] *= Z_WEIGHT
    curls = []
    for chain in _FINGER_CHAINS:
        pts = np.vstack([p[0], p[list(chain)]])
        for a, b, c_ in zip(pts[:-2], pts[1:-1], pts[2:]):
            u, v = a - b, c_ - b
            cosang = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
            curls.append(np.arccos(np.clip(cosang, -1.0, 1.0)) / np.pi)
    return np.concatenate([p[1:].reshape(-1), ANGLE_WEIGHT * np.asarray(curls)])


def canonicalize_many(landmarks: np.ndarray, handedness) -> np.ndarray:
    return np.vstack([canonicalize(row, h) for row, h in zip(landmarks, handedness)])


def _kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans
    k = max(1, min(k, len(X)))
    return KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X).cluster_centers_


class ReferenceEvaluator:
    """Nearest-prototype gesture reference with distance and margin rejection."""

    def __init__(self, prototypes: np.ndarray, prototype_labels: np.ndarray, thresholds: dict,
                 max_ratio: float = MAX_DISTANCE_RATIO, info: dict | None = None):
        self.prototypes = np.asarray(prototypes, dtype=np.float64)
        self.prototype_labels = np.asarray(prototype_labels).astype(str)
        self.thresholds = {str(k): float(v) for k, v in thresholds.items()}
        self.max_ratio = float(max_ratio)
        self.info = info or {}
        import hashlib
        # Rounded so that rebuilds differing only by floating-point noise (~1e-15, k-means threading) get the
        # same version; any real change to a prototype or limit still changes it.
        h = hashlib.sha256(np.round(self.prototypes, 9).tobytes())
        h.update(json.dumps([sorted((k, round(v, 9)) for k, v in self.thresholds.items()), round(self.max_ratio, 9),
                             list(self.prototype_labels)]).encode())
        self.version = h.hexdigest()[:16]   # content version: only identical templates are combined

    # ------------------------------------------------------------------ build / persist
    @staticmethod
    def _prototypes(X, y, k, seed):
        protos, plabels = [], []
        for g in GESTURE_CLASSES:
            Xg = X[y == g]
            if not len(Xg):
                continue
            centers = _kmeans(Xg, k, seed)
            protos.append(centers)
            plabels += [g] * len(centers)
        return np.vstack(protos), np.asarray(plabels)

    @staticmethod
    def _own_distances(X, y, P, PL):
        d = np.full(len(X), np.nan)
        for g in set(y):
            m, pm = y == g, PL == g
            if pm.any():
                d[m] = np.min(np.linalg.norm(X[m][:, None, :] - P[pm][None, :, :], axis=2), axis=1)
        return d

    @classmethod
    def fit(cls, landmarks: np.ndarray, handedness, labels, groups=None, k: int = PROTOTYPES_PER_CLASS,
            quantile: float = DISTANCE_QUANTILE, max_ratio: float = MAX_DISTANCE_RATIO, seed: int = RANDOM_STATE):
        """Prototypes from all given samples. Distance limits from held-out recording groups when ``groups``
        is given (each group's samples measured against prototypes built without that group); otherwise
        (no recording structure available) from the training samples themselves."""
        X = canonicalize_many(landmarks, handedness)
        y = np.asarray(labels).astype(str)
        P, PL = cls._prototypes(X, y, k, seed)
        if groups is not None and len(set(groups)) > 1:
            groups = np.asarray(groups).astype(str)
            d = np.full(len(X), np.nan)
            for grp in sorted(set(groups)):
                m = groups == grp
                Pi, PLi = cls._prototypes(X[~m], y[~m], k, seed)
                d[m] = cls._own_distances(X[m], y[m], Pi, PLi)
            calibration = "held-out recording groups"
            limit = float(np.quantile(d[np.isfinite(d)], quantile))
            thresholds = {str(g): limit for g in dict.fromkeys(PL)}   # one limit shared by every gesture
        else:
            # No recording structure: the ORIGINAL rule (per-gesture limits from the training samples
            # themselves). Kept only for comparison and for callers without recording groups.
            d = cls._own_distances(X, y, P, PL)
            calibration = "per-gesture, training samples (original)"
            thresholds = {str(g): float(np.quantile(d[y == g], quantile)) for g in dict.fromkeys(PL)}
        info = {"samples": int(len(X)), "per_class": {g: int((y == g).sum()) for g in GESTURE_CLASSES},
                "prototypes_per_class": k, "distance_quantile": quantile, "threshold_calibration": calibration,
                "calibration_groups": int(len(set(groups))) if groups is not None else 0}
        return cls(P, PL, thresholds, max_ratio, info)

    def save(self, path: Path = TEMPLATES_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, prototypes=self.prototypes, prototype_labels=self.prototype_labels,
                 threshold_labels=np.asarray(list(self.thresholds)), threshold_values=np.asarray(list(self.thresholds.values())),
                 max_ratio=self.max_ratio, info=json.dumps(self.info))

    @classmethod
    def load(cls, path: Path = TEMPLATES_PATH) -> "ReferenceEvaluator":
        z = np.load(path, allow_pickle=False)
        thresholds = dict(zip(z["threshold_labels"].astype(str), z["threshold_values"].astype(float)))
        return cls(z["prototypes"], z["prototype_labels"], thresholds, float(z["max_ratio"]), json.loads(str(z["info"])))

    # ------------------------------------------------------------------ inference
    def evaluate_vector(self, x: np.ndarray) -> dict:
        d = np.linalg.norm(self.prototypes - x[None, :], axis=1)
        best = int(np.argmin(d))
        label = str(self.prototype_labels[best])
        d1 = float(d[best])
        other = d[self.prototype_labels != label]
        d2 = float(other.min()) if len(other) else float("inf")
        ratio = d1 / d2 if d2 > 0 else 1.0
        per_class = {str(g): float(d[self.prototype_labels == g].min()) for g in dict.fromkeys(self.prototype_labels)}
        base = {"candidate": label, "distance": d1, "ratio": ratio, "class_distances": per_class}
        if d1 > self.thresholds.get(label, 0.0):
            return {"label": None, "accepted": False, "reason": "too_far", **base}
        if ratio > self.max_ratio:
            return {"label": None, "accepted": False, "reason": "ambiguous", **base}
        return {"label": label, "accepted": True, "reason": "accepted", **base}

    def evaluate(self, landmarks, handedness: str) -> dict:
        """Reference label for one observation, or a rejection (label None) with the reason."""
        try:
            x = canonicalize(landmarks, handedness)
        except (ValueError, TypeError):
            return {"label": None, "accepted": False, "reason": "invalid", "candidate": None, "distance": None, "ratio": None}
        return self.evaluate_vector(x)


_CACHED = None


def load_reference(path: Path = TEMPLATES_PATH) -> ReferenceEvaluator | None:
    global _CACHED
    if _CACHED is None and Path(path).exists():
        _CACHED = ReferenceEvaluator.load(path)
    return _CACHED


# ---------------------------------------------------------------------- validation / build CLI
def _load_clean():
    """Cleaned labeled recordings. Group = recorded session + participant (12 recording groups)."""
    from src.preprocessing import clean_dataset, load_raw_dataset
    data = clean_dataset(load_raw_dataset())
    groups = (data["session_id"].astype(str) + "/" + data["participant"].astype(str)).to_numpy()
    return (data[list(LANDMARK_COLUMNS)].to_numpy(np.float64), data["handedness"].to_numpy(),
            data["label"].to_numpy().astype(str), groups)


def perturb_landmarks(L, seed: int = 0):
    """Stress test of live-like variation: in-plane rotation +-20 deg, landmark jitter (4% of palm
    length) and depth scaling 0.6-1.4. Used only for validation, never for building templates."""
    rng = np.random.default_rng(seed)
    out = []
    for row in np.asarray(L, dtype=np.float64):
        p = row.reshape(21, 3).copy()
        w = p[0].copy()
        p -= w
        a = np.deg2rad(rng.uniform(-20, 20))
        c, s_ = np.cos(a), np.sin(a)
        p[:, :2] = p[:, :2] @ np.array([[c, -s_], [s_, c]]).T
        p += rng.normal(0, 0.04 * np.linalg.norm(p[9, :2]), p.shape)
        p[:, 2] *= rng.uniform(0.6, 1.4)
        out.append((p + w).ravel())
    return np.asarray(out)


def _summarise(t, r, hnd):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    labels = list(GESTURE_CLASSES)
    acc = r != "rejected"
    p, rc, f1, sup = precision_recall_fscore_support(t[acc], r[acc], labels=labels, average=None, zero_division=0)
    _, _, mf, _ = precision_recall_fscore_support(t[acc], r[acc], labels=labels, average="macro", zero_division=0)
    cell = lambda m: {"observations": int(m.sum()), "coverage": float(acc[m].mean()) if m.any() else None,
                      "accuracy_on_accepted": float((t[m & acc] == r[m & acc]).mean()) if (m & acc).any() else None}
    return {
        "observations": int(len(t)), "accepted": int(acc.sum()), "rejected": int((~acc).sum()),
        "coverage": float(acc.mean()), "accuracy_on_accepted": float((t[acc] == r[acc]).mean()),
        "macro_f1_on_accepted": float(mf),
        "per_class": {g: {"precision": float(p[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support_accepted": int(sup[i]),
                          "support_total": int((t == g).sum()), "coverage": float(acc[t == g].mean())} for i, g in enumerate(labels)},
        "per_hand": {h: cell(hnd == h) for h in ("Left", "Right")},
        "per_class_and_hand": {g: {h: cell((t == g) & (hnd == h)) for h in ("Left", "Right")} for g in labels},
        "rejections_by_true_class": {g: int(((t == g) & ~acc).sum()) for g in labels},
        "confusion_matrix_accepted": {"rows_true": labels, "cols_reference": labels,
                                      "counts": confusion_matrix(t[acc], r[acc], labels=labels).tolist()},
    }


def grouped_validation(L, H, y, groups, calibrate_held_out: bool = True) -> dict:
    """Leave-one-recording-group-out. Prototypes AND distance limits are built from the training groups
    only (limits by an inner leave-one-group-out over those training groups); the held-out group is then
    labeled, both as recorded and with live-like perturbation."""
    Lp = perturb_landmarks(L)
    clean, stress, folds = ([], [], []), ([], [], []), []
    for g in sorted(set(groups)):
        test = groups == g
        ref = ReferenceEvaluator.fit(L[~test], H[~test], y[~test], groups[~test] if calibrate_held_out else None)
        for src_L, bucket in ((L, clean), (Lp, stress)):
            out = [ref.evaluate(row, h) for row, h in zip(src_L[test], H[test])]
            bucket[0].extend(y[test]); bucket[1].extend(o["label"] or "rejected" for o in out); bucket[2].extend(H[test])
            if bucket is clean:
                acc = np.array([o["accepted"] for o in out]); pred = np.array([o["label"] or "rejected" for o in out])
                folds.append({"held_out_group": g, "observations": int(test.sum()), "accepted": int(acc.sum()),
                              "coverage": float(acc.mean()),
                              "accuracy_on_accepted": float((pred[acc] == y[test][acc]).mean()) if acc.any() else None})
    res = _summarise(*(np.array(v) for v in clean))
    res["scheme"] = ("leave-one-recording-group-out over 12 groups (recorded session x participant); prototypes and "
                     "distance limits fit on the training groups only")
    res["folds"] = folds
    res["live_like_perturbation"] = _summarise(*(np.array(v) for v in stress))
    return res


def build_and_validate(save: bool = True) -> dict:
    L, H, y, groups = _load_clean()
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": ("Automatic reference labels are ESTIMATED labels from a template matcher built on the labeled "
                 "training recordings. They are not independently verified human ground truth. The matcher never "
                 "uses KNN, SVM or Random Forest predictions."),
        "parameters": {"prototypes_per_class": PROTOTYPES_PER_CLASS, "distance_quantile": DISTANCE_QUANTILE,
                       "distance_limit_calibration": "one limit for all gestures, from held-out recording groups", "max_distance_ratio": MAX_DISTANCE_RATIO,
                       "z_weight": Z_WEIGHT, "angle_weight": ANGLE_WEIGHT, "rotation_invariant": ROTATION_INVARIANT},
        "design_selection_disclosure": (
            "Compared on this same grouped validation: (a) keeping in-plane orientation vs a rotation-normalized "
            "variant (rotation-normalized: lower accepted accuracy, rejected); (b) distance limits from training "
            "samples (original) vs from held-out recording groups (adopted after the live two_fingers defect). "
            "Both variants of (b) are reported below. The figures may therefore be slightly optimistic."),
        "dataset": {"cleaned_observations": int(len(y)), "recording_groups": sorted(set(groups)),
                    "hands": {h: int((H == h).sum()) for h in ("Left", "Right")},
                    "per_class": {g: int((y == g).sum()) for g in GESTURE_CLASSES}},
        "grouped_validation": grouped_validation(L, H, y, groups, calibrate_held_out=True),
        "grouped_validation_previous_in_sample_limits": grouped_validation(L, H, y, groups, calibrate_held_out=False),
    }
    final = ReferenceEvaluator.fit(L, H, y, groups)
    report["final_templates"] = {"path": str(TEMPLATES_PATH.relative_to(PROJECT_ROOT)), **final.info,
                                 "thresholds": final.thresholds, "max_distance_ratio": final.max_ratio,
                                 "version": final.version}
    if save:
        final.save(TEMPLATES_PATH)
        VALIDATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        VALIDATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = build_and_validate()
    for key in ("grouped_validation", "grouped_validation_previous_in_sample_limits"):
        v = r[key]
        for name, m in (("recorded", v), ("live-like perturbed", v["live_like_perturbation"])):
            print(f"{key} [{name}]: coverage {m['coverage']:.3f}, accuracy on accepted {m['accuracy_on_accepted']:.3f}, "
                  f"macro F1 {m['macro_f1_on_accepted']:.3f}")
            for g, c in m["per_class_and_hand"].items():
                print(f"   {g:12s} " + "  ".join(f"{h}: n={x['observations']} cov={x['coverage'] if x['coverage'] is None else round(x['coverage'], 3)} "
                                                 f"acc={x['accuracy_on_accepted'] if x['accuracy_on_accepted'] is None else round(x['accuracy_on_accepted'], 3)}"
                                                 for h, x in c.items()))
    print("Final thresholds:", {k: round(v, 3) for k, v in r["final_templates"]["thresholds"].items()})
    print("Final templates saved to", TEMPLATES_PATH)
