import inspect
import unittest

import numpy as np

import src.reference_evaluator as ref_mod
from src.config import GESTURE_CLASSES
from src.reference_evaluator import ReferenceEvaluator, canonicalize, load_reference


class TestReferenceEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L, cls.H, cls.y, cls.groups = ref_mod._load_clean()

    def test_canonicalization_is_position_scale_and_hand_invariant(self):
        p = self.L[0].reshape(21, 3)
        base = canonicalize(p, 'Right')
        np.testing.assert_allclose(canonicalize(p + [0.2, -0.1, 0.05], 'Right'), base, atol=1e-9)
        np.testing.assert_allclose(canonicalize(p * 1.7, 'Right'), base, atol=1e-9)
        mirrored = p.copy(); mirrored[:, 0] = 1.0 - mirrored[:, 0]
        np.testing.assert_allclose(canonicalize(mirrored, 'Left'), base, atol=1e-9)

    def test_held_out_recording_is_labeled_from_training_folds_only(self):
        test = np.char.startswith(self.groups.astype(str), 's6')
        ref = ReferenceEvaluator.fit(self.L[~test], self.H[~test], self.y[~test])
        self.assertEqual(ref.info['samples'], int((~test).sum()))
        out = [ref.evaluate(r, h) for r, h in zip(self.L[test], self.H[test])]
        accepted = np.array([o['accepted'] for o in out])
        labels = np.array([o['label'] for o in out], dtype=object)
        self.assertGreater(accepted.mean(), 0.5)
        self.assertGreater((labels[accepted] == self.y[test][accepted]).mean(), 0.85)
        self.assertTrue(all(o['label'] is None for o in out if not o['accepted']))

    def test_all_six_gestures_and_both_hands_on_a_held_out_recording(self):
        """Hold out recorded session s1 (3 participants, both hands, all six gestures); build prototypes and the
        distance limit from the other recordings only; every gesture x hand must be labeled reliably."""
        test = np.char.startswith(self.groups.astype(str), 's1/')
        ref = ReferenceEvaluator.fit(self.L[~test], self.H[~test], self.y[~test], self.groups[~test])
        out = [ref.evaluate(r, h) for r, h in zip(self.L[test], self.H[test])]
        acc = np.array([o['accepted'] for o in out])
        lab = np.array([o['label'] for o in out], dtype=object)
        y, hnd = self.y[test], self.H[test]
        for g in GESTURE_CLASSES:
            for h in ('Left', 'Right'):
                m = (y == g) & (hnd == h)
                if m.sum() < 50:
                    continue
                # Floor, not a target: right-hand pointing on s1 is 0.41 because 58% of it is rejected as
                # AMBIGUOUS (close to thumbs_up / pinch), which keeps the accepted labels reliable.
                self.assertGreater(acc[m].mean(), 0.35, (g, h))
                self.assertGreater((lab[m & acc] == g).mean(), 0.85, (g, h))
        two = (y == 'two_fingers')
        self.assertGreater(acc[two].mean(), 0.9)
        self.assertTrue(all(lab[acc & (lab == 'two_fingers')] == y[acc & (lab == 'two_fingers')]))

    def test_distance_limit_is_shared_and_calibrated_on_held_out_recordings(self):
        ref = load_reference()
        self.assertEqual(len(set(ref.thresholds.values())), 1)
        self.assertEqual(ref.info['threshold_calibration'], 'held-out recording groups')
        # The original per-gesture, in-sample limits made two_fingers far stricter than the rest.
        in_sample = ReferenceEvaluator.fit(self.L, self.H, self.y)
        self.assertLess(in_sample.thresholds['two_fingers'], 0.5 * max(in_sample.thresholds.values()))
        np.testing.assert_allclose(ref.prototypes, in_sample.prototypes)   # same templates, only the limit changed

    def test_rejects_dissimilar_and_ambiguous_observations(self):
        ref = load_reference()
        rng = np.random.default_rng(1)
        noise = [ref.evaluate(rng.uniform(0, 1, (21, 3)), 'Right') for _ in range(50)]
        self.assertGreater(sum(not o['accepted'] for o in noise), 40)
        a = ref.prototypes[list(ref.prototype_labels).index('fist')]
        b = ref.prototypes[list(ref.prototype_labels).index('open_palm')]
        mid = ref.evaluate_vector((a + b) / 2)
        self.assertFalse(mid['accepted'])
        self.assertIsNone(ref.evaluate(np.full((21, 3), np.nan), 'Right')['label'])

    def test_final_templates_cover_all_classes_and_full_dataset(self):
        ref = load_reference()
        self.assertEqual(set(ref.prototype_labels), set(GESTURE_CLASSES))
        self.assertEqual(set(ref.thresholds), set(GESTURE_CLASSES))
        self.assertEqual(ref.info['samples'], 7457)

    def test_reference_is_independent_of_the_classifiers(self):
        src = inspect.getsource(ref_mod)
        for forbidden in ('joblib', '_model.joblib', 'predict_proba', 'KNeighbors', 'SVC', 'RandomForest'):
            self.assertNotIn(forbidden, src)


if __name__ == '__main__':
    unittest.main()
