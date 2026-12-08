import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.config import GESTURE_CLASSES
from src.live_evaluation import REFERENCE_SOURCE, LiveEvaluation, MODEL_NAMES


class Model:
    """Stub classifier: always predicts GESTURE_CLASSES[0] with confidence 0.9."""
    classes_ = np.array(GESTURE_CLASSES)

    def __init__(self):
        self.inputs = []

    def predict_proba(self, x):
        self.inputs.append(x.copy())
        p = np.zeros((1, len(self.classes_)))
        p[0, 0] = 0.9
        return p


class Reference:
    """Stub reference evaluator: returns queued labels (None = reject). Records what it was given."""

    def __init__(self, labels=None, default=GESTURE_CLASSES[0]):
        self.labels = list(labels or [])
        self.default = default
        self.calls = []

    def evaluate(self, landmarks, handedness):
        self.calls.append((np.asarray(landmarks).copy(), handedness))
        label = self.labels.pop(0) if self.labels else self.default
        if label is None:
            return {"label": None, "accepted": False, "reason": "ambiguous", "candidate": None, "distance": 1.0, "ratio": 0.95}
        return {"label": label, "accepted": True, "reason": "accepted", "candidate": label, "distance": 0.1, "ratio": 0.3}


def hand(detected=True, handedness='Right'):
    return SimpleNamespace(detected=detected, handedness=handedness, features=np.arange(63, dtype=float))


def make(tmp, reference=None, models=None, **kw):
    return LiveEvaluation(Path(tmp), models=models or {n: Model() for n in MODEL_NAMES},
                          reference=reference or Reference(), **kw)


class TestAutomaticScoring(unittest.TestCase):
    def test_metrics_and_persistence_from_reference_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = {n: Model() for n in MODEL_NAMES}
            live = make(tmp, Reference([GESTURE_CLASSES[0], GESTURE_CLASSES[1], GESTURE_CLASSES[0]]), models)
            self.assertIsNone(live.metrics('knn')['accuracy'])
            for i in range(3):
                live.capture(hand(), 'board')
                self.assertAlmostEqual(live.metrics('knn')['accuracy'], (1, 0.5, 2 / 3)[i])
            self.assertEqual(len(live.path.read_text().splitlines()), 3)
            self.assertTrue(all(r['ground_truth_source'] == REFERENCE_SOURCE for r in live.records))
            for n in MODEL_NAMES[1:]:
                for a, b in zip(models['knn'].inputs, models[n].inputs):
                    np.testing.assert_equal(a, b)   # identical observation for every model

    def test_100_events_80_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp, Reference([GESTURE_CLASSES[0]] * 80 + [GESTURE_CLASSES[1]] * 20))
            for _ in range(100):
                live.capture(hand(), 'soccer')
            m = live.metrics('knn')
            self.assertEqual((m['trials'], m['correct'], m['incorrect']), (100, 80, 20))
            self.assertEqual(m['accuracy'], 0.8)

    def test_reference_rejections_are_counted_and_never_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = {n: Model() for n in MODEL_NAMES}
            live = make(tmp, Reference([None, GESTURE_CLASSES[2], None]), models)
            for _ in range(3):
                live.capture(hand(), 'board')
            snap = live.counter_snapshot()
            self.assertEqual((snap['gesture_events'], snap['reference_accepted'], snap['reference_rejected'],
                              snap['rejected_ambiguous'], snap['scored']), (3, 1, 2, 2, 1))
            self.assertEqual(len(models['knn'].inputs), 1)      # rejected events are not classified
            self.assertEqual(live.metrics('knn')['trials'], 1)

    def test_reference_never_receives_model_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Reference([GESTURE_CLASSES[3]])
            live = make(tmp, ref)
            live.capture(hand(True, 'Left'), 'escape')
            (landmarks, handed), = ref.calls
            np.testing.assert_equal(landmarks.reshape(-1), np.arange(63, dtype=float))
            self.assertEqual(handed, 'Left')
            # All models say open_palm with 0.9 confidence; the reference label still wins as the label.
            row = live.records[0]
            self.assertEqual(row['actual'], GESTURE_CLASSES[3])
            self.assertEqual(live.metrics('knn')['accuracy'], 0.0)

    def test_no_reference_means_nothing_is_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            live.reference = None
            self.assertIsNone(live.capture(hand(), 'board'))
            self.assertEqual(live.counter_snapshot()['reference_rejected'], 1)
            self.assertIsNone(live.metrics('knn')['accuracy'])

    def test_no_hand_is_not_an_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertIsNone(live.capture(hand(False), 'board'))
            self.assertEqual(live.counters['captured'], 0)

    def test_per_class_support_and_confusion_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp, Reference([GESTURE_CLASSES[0], GESTURE_CLASSES[1]]))
            for _ in range(2):
                live.capture(hand(), 'board')
            result = live.metrics('knn')
            self.assertEqual(result['accuracy'], 0.5)
            self.assertEqual(result['per_gesture'][GESTURE_CLASSES[0]]['precision'], 0.5)
            self.assertEqual(result['per_gesture'][GESTURE_CLASSES[0]]['recall'], 1)
            self.assertEqual(result['per_gesture'][GESTURE_CLASSES[1]]['total'], 1)
            self.assertEqual(result['macro_labels'], list(GESTURE_CLASSES[:2]))
            self.assertAlmostEqual(result['f1'], (2 / 3 + 0) / 2)   # open_palm F1 2/3, fist F1 0
            cm = np.array(result['confusion_matrix'])
            self.assertEqual(cm.shape, (7, 7))
            self.assertEqual(int(cm.sum()), 2)
            self.assertEqual(cm.dtype.kind, 'i')       # raw integer counts, never normalized

    def test_mixed_reference_all_models_match_manual_computation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = GESTURE_CLASSES[:3]
            actual = [a, a, a, b, b, c]
            answers = {'knn': [a, a, b, b, None, None], 'svm': [b, a, b, b, a, None], 'random_forest': [a, a, a, b, c, None]}
            live = make(tmp, Reference(actual), asynchronous=False)
            live.executor = None
            for i in range(6):
                obs_preds = {n: {'label': answers[n][i] or a, 'confidence': 0.9 if answers[n][i] else 0.1, 'latency_ms': 1}
                             for n in MODEL_NAMES}
                live._infer = lambda feats, p=obs_preds: p
                live.capture(hand(), 'escape')
            for name, expected in answers.items():
                metric = live.metrics(name)
                predicted = [x or 'abstain' for x in expected]
                self.assertAlmostEqual(metric['accuracy'], sum(x == y for x, y in zip(actual, predicted)) / 6)
                precisions, recalls, f1s = [], [], []
                present = [g for g in GESTURE_CLASSES if g in actual or g in predicted]
                for label in present:
                    tp = sum(x == label and y == label for x, y in zip(actual, predicted))
                    fp = sum(x != label and y == label for x, y in zip(actual, predicted))
                    fn = sum(x == label and y != label for x, y in zip(actual, predicted))
                    p = tp / (tp + fp) if tp + fp else 0
                    r = tp / (tp + fn) if tp + fn else 0
                    precisions.append(p); recalls.append(r); f1s.append(2 * p * r / (p + r) if p + r else 0)
                for label in GESTURE_CLASSES:
                    self.assertEqual(metric['per_gesture'][label]['total'], actual.count(label))
                self.assertEqual(metric['macro_labels'], present)
                self.assertAlmostEqual(metric['precision'], sum(precisions) / len(present))
                self.assertAlmostEqual(metric['recall'], sum(recalls) / len(present))
                self.assertAlmostEqual(metric['f1'], sum(f1s) / len(present))
                counts = Counter(zip(actual, predicted))
                labels = list(GESTURE_CLASSES) + ['abstain']
                self.assertEqual(metric['confusion_matrix'], [[counts[(x, y)] for y in labels] for x in labels])
                self.assertEqual(metric['abstentions'], predicted.count('abstain'))

    def test_background_inference_is_scored_on_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = {n: Model() for n in MODEL_NAMES}
            live = make(tmp, Reference([GESTURE_CLASSES[1]]), models, asynchronous=True)
            try:
                live.capture(hand(), 'soccer')
                self.assertEqual(len(live.records), 0)
                for _ in range(200):
                    if live.poll():
                        break
                    time.sleep(.01)
                self.assertEqual(len(live.records), 1)
                self.assertEqual(set(live.records[0]['predictions']), set(MODEL_NAMES))
                self.assertEqual(live.metrics('knn')['accuracy'], 0)
            finally:
                live.close()

    def test_delayed_old_session_cannot_change_new_session(self):
        import threading

        class Slow(Model):
            def __init__(self, gate):
                super().__init__(); self.gate = gate

            def predict_proba(self, x):
                self.gate.wait(2); return super().predict_proba(x)

        with tempfile.TemporaryDirectory() as tmp:
            gate = threading.Event()
            old = make(tmp, models={n: Slow(gate) for n in MODEL_NAMES}, asynchronous=True)
            new = make(tmp, Reference([GESTURE_CLASSES[1]]))
            try:
                old.capture(hand(), 'escape')
                new.capture(hand(), 'soccer')
                before = new.metrics('knn')
                gate.set(); old.future.result(timeout=5); old.poll()
                self.assertEqual(before, new.metrics('knn'))
                self.assertEqual(len(old.records), 1)
                self.assertNotEqual(old.session_id, new.session_id)
            finally:
                gate.set(); old.close(); new.close()

    def test_current_report_does_not_export_offline_accuracy(self):
        from src.report_view import ReportData, export_html_report
        with tempfile.TemporaryDirectory() as tmp:
            data = ReportData(total_raw_samples=7457, comparison_rows=[{'accuracy': '0.9999'}])
            output = export_html_report(data, output_path=Path(tmp) / 'live.html').read_text(encoding='utf-8')
            self.assertNotIn('0.9999', output)
            self.assertIn('Not evaluated', output)
            self.assertIn('not human-verified', output)


class TestCumulativeEvaluation(unittest.TestCase):
    """Saved observations from earlier sessions/launches are combined with new ones."""

    def _session(self, tmp, labels, models=None):
        live = make(tmp, Reference(labels), models)
        for _ in labels:
            live.capture(hand(), 'escape')
        return live

    def test_new_session_loads_history_and_recomputes_from_combined_rows(self):
        from src.live_evaluation import compute_metrics
        with tempfile.TemporaryDirectory() as tmp:
            a = self._session(tmp, [GESTURE_CLASSES[0], GESTURE_CLASSES[1], GESTURE_CLASSES[1]])   # acc 1/3
            b = self._session(tmp, [GESTURE_CLASSES[0]] * 2)                                       # acc 2/2
            self.assertEqual(len(b.history), 3)
            m = b.metrics('knn')
            self.assertEqual((m['trials'], m['correct'], m['incorrect']), (5, 3, 2))
            self.assertAlmostEqual(m['accuracy'], 3 / 5)                    # not the mean of 1/3 and 1
            self.assertEqual(m, compute_metrics(a.records + b.records, 'knn'))
            self.assertEqual(b.metrics('knn', cumulative=False)['trials'], 2)
            self.assertEqual(int(np.sum(m['confusion_matrix'])), 5)
            self.assertEqual(m['confusion_matrix'][1][0], 2)                 # fist (reference) predicted open_palm

    def test_gestures_not_used_in_the_current_game_keep_their_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._session(tmp, [GESTURE_CLASSES[1]] * 3)                     # only fist in game 1
            b = self._session(tmp, [GESTURE_CLASSES[0]] * 2)                 # only open_palm in game 2
            per = b.metrics('svm')['per_gesture']
            self.assertEqual(per[GESTURE_CLASSES[1]]['total'], 3)
            self.assertEqual(per[GESTURE_CLASSES[0]]['total'], 2)
            for g in GESTURE_CLASSES[2:]:                                      # never evaluated: no fabricated support
                self.assertEqual(per[g]['total'], 0)

    def test_history_survives_relaunch_without_duplicates_or_incompatible_rows(self):
        import json
        from src.live_evaluation import cumulative_report
        with tempfile.TemporaryDirectory() as tmp:
            a = self._session(tmp, [GESTURE_CLASSES[0], GESTURE_CLASSES[2]])
            row = a.records[0]
            with (Path(tmp) / 'copy.jsonl').open('w') as f:
                f.write(json.dumps(row) + '\n')                                          # duplicate trial
                f.write(json.dumps(dict(row, trial_id='x1', compat=dict(row['compat'], model_version='other'))) + '\n')
                f.write(json.dumps(dict(row, trial_id='x2', ground_truth_source='player')) + '\n')
                f.write(json.dumps(dict(row, trial_id='x3', actual='not_a_gesture')) + '\n')
                f.write('{corrupted\n')
            b = make(tmp)                                                      # "relaunch": new evaluator, same folder
            self.assertEqual(len(b.history), 2)
            self.assertEqual(b.metrics('knn')['trials'], 2)
            sig = b.compat
            with patch_signature(sig):
                r1 = cumulative_report(None, directory=tmp)
                r2 = cumulative_report(None, directory=tmp)
            self.assertEqual(r1['knn']['trials'], 2)
            self.assertEqual(r1, r2)
            self.assertIsNone(r1['session'])

    def test_new_observations_are_appended_not_replacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._session(tmp, [GESTURE_CLASSES[0]])
            before = a.path.read_text()
            b = self._session(tmp, [GESTURE_CLASSES[1]])
            self.assertEqual(a.path.read_text(), before)
            self.assertNotEqual(a.path, b.path)
            c = make(tmp)
            self.assertEqual(sorted(r['actual'] for r in c.history), sorted(GESTURE_CLASSES[:2]))

    def test_rejected_events_are_logged_for_diagnostics_and_never_scored(self):
        import json
        from src.live_evaluation import cumulative_report, load_event_log
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp, Reference([None, GESTURE_CLASSES[5], None]))
            for _ in range(3):
                live.capture(hand(), 'board')
            self.assertEqual(len(live.records), 1)
            events = [json.loads(l) for l in live.diagnostics_path.read_text().splitlines()]
            self.assertEqual([e['accepted'] for e in events], [False, True, False])
            self.assertEqual({e['reason'] for e in events if not e['accepted']}, {'ambiguous'})
            self.assertEqual(len(events[0]['features']), 63)
            self.assertEqual(events[1]['trial_id'], live.records[0]['trial_id'])   # accepted event -> its scored row
            self.assertIsNone(events[0]['trial_id'])
            self.assertEqual(len(make(tmp).history), 1)                   # diagnostics never enter the scored history
            stats = load_event_log(tmp, None)
            self.assertEqual((stats['events'], stats['accepted'], stats['rejected'], stats['ambiguous']), (3, 1, 2, 2))
            self.assertEqual(cumulative_report(live)['reference_events']['rejected'], 2)

    def test_rows_from_an_earlier_reference_version_are_kept_only_when_reverified(self):
        fist, palm = GESTURE_CLASSES[1], GESTURE_CLASSES[0]
        def ref(version, default):
            r = Reference(default=default); r.version = version; return r
        with tempfile.TemporaryDirectory() as tmp:
            a = make(tmp, ref('v1', fist))
            for _ in range(2):
                a.capture(hand(), 'escape')
            self.assertEqual(len(make(tmp, ref('v2', fist)).history), 2)     # same label from the current reference
            self.assertEqual(len(make(tmp, ref('v2', palm)).history), 0)     # would be relabeled: excluded, not changed
            self.assertEqual(len(make(tmp, ref('v2', None)).history), 0)     # now rejected: excluded

    def test_empty_history_gives_empty_report(self):
        from src.live_evaluation import cumulative_report
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(cumulative_report(None, directory=tmp), {})


def patch_signature(sig):
    """Make the report's signature lookup return the given (stub-reference) signature."""
    from unittest.mock import patch
    import src.live_evaluation as le
    return patch.object(le, 'compatibility_signature', return_value=sig)


class TestGestureEventSegmentation(unittest.TestCase):
    """One sample per held gesture event; robust to real tracker jitter and brief dropouts."""

    def _noisy(self, base, rng, handedness='Right'):
        h = hand(True, handedness)
        # sd 0.008 gives ~0.10 median frame-to-frame max landmark shift, as measured on real webcam footage
        h.features = (base + rng.normal(0, 0.008, base.shape)).astype(float)
        return h

    def test_realistic_tracker_jitter_still_samples(self):
        rng = np.random.default_rng(0)
        base = rng.uniform(0.3, 0.7, 63)
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertTrue(any(live.update(self._noisy(base, rng), 'escape', now=t / 15) for t in range(15 * 4)))
            self.assertEqual(live.counters['captured'], 1)

    def test_same_held_pose_is_one_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertEqual(sum(live.update(hand(), 'board', now=t / 15) for t in range(15 * 5)), 1)
            self.assertEqual(len(live.records), 1)

    def test_hold_required_and_movement_starts_new_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertFalse(live.update(hand(), 'board', now=1))
            self.assertTrue(live.update(hand(), 'board', now=2))
            moved = hand(); moved.features = moved.features.copy(); moved.features[24] += 100
            self.assertFalse(live.update(moved, 'board', now=3))
            self.assertTrue(live.update(moved, 'board', now=4))
            self.assertEqual(live.counters['captured'], 2)

    def test_brief_dropout_does_not_restart_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertFalse(live.update(hand(), 'escape', now=2.0))
            self.assertFalse(live.update(hand(False), 'escape', now=2.2))
            self.assertTrue(live.update(hand(), 'escape', now=2.6))

    def test_hand_leaving_rearms_same_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertFalse(live.update(hand(), 'escape', now=1))
            self.assertTrue(live.update(hand(), 'escape', now=2))
            self.assertFalse(live.update(hand(False), 'escape', now=3))
            self.assertFalse(live.update(hand(), 'escape', now=4))
            self.assertTrue(live.update(hand(), 'escape', now=5))

    def test_hand_switch_restarts_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = make(tmp)
            self.assertFalse(live.update(hand(), 'board', now=1))
            self.assertFalse(live.update(hand(True, 'Left'), 'board', now=1.9))
            self.assertTrue(live.update(hand(True, 'Left'), 'board', now=2.6))


class TestRealArtifacts(unittest.TestCase):
    def test_default_session_uses_real_reference_and_worker_process_models(self):
        import pandas as pd
        from src.config import DATASET_RAW_DIR, LANDMARK_COLUMNS
        from src.hand_detection import HandDetectionResult
        from src.reference_evaluator import load_reference
        self.assertIsNotNone(load_reference(), 'models/reference_templates.npz must exist')
        rows = pd.read_csv(sorted(DATASET_RAW_DIR.glob('*.csv'))[0]).iloc[::40].head(30)
        with tempfile.TemporaryDirectory() as tmp:
            live = LiveEvaluation(Path(tmp), asynchronous=True)
            try:
                self.assertEqual(live.models, {})          # nothing loaded in the game process
                for _, row in rows.iterrows():
                    xyz = row[list(LANDMARK_COLUMNS)].to_numpy(np.float32).reshape(21, 3)
                    live.capture(HandDetectionResult(xyz, xyz.flatten(), row.handedness, 1.0, 1, (.5, .5)), 'escape')
                    live.wait_for_inference(timeout=60)   # stay below the bounded in-flight backlog
                live.wait_for_inference(timeout=60)
                snap = live.counter_snapshot()
                self.assertEqual(snap['gesture_events'], 30)
                self.assertEqual(snap['reference_accepted'] + snap['reference_rejected'], 30)
                self.assertGreater(snap['reference_accepted'], 0)
                self.assertEqual(snap['scored'], snap['reference_accepted'])
                for r in live.records:
                    self.assertEqual(set(r['predictions']), set(MODEL_NAMES))
                    self.assertEqual(r['ground_truth_source'], REFERENCE_SOURCE)
                    self.assertEqual(r['actual'], r['reference_label'])
            finally:
                live.close()


if __name__ == '__main__':
    unittest.main()
