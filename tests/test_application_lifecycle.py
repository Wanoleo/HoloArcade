import os
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
import copy
import tempfile
import time as _time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pygame

import main
import src.live_evaluation as le
from src.config import GESTURE_CLASSES
from src.hand_detection import HandDetectionResult, _empty_result
from src.live_evaluation import LiveEvaluation, MODEL_NAMES
from tests.test_live_evaluation import Model, Reference, patch_signature


class Camera:
    def __init__(self, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read_frame(self): return np.zeros((480, 640, 3), dtype=np.uint8)


class Tracker:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def detect(self, frame): return _empty_result()


def _hand():
    xyz = np.linspace(.1, .9, 63, dtype=np.float32).reshape(21, 3)
    return HandDetectionResult(xyz, xyz.flatten(), 'Right', 1.0, 1, (.5, .5))


class IntermittentTracker(Tracker):
    """Hand visible 10 frames, gone 5 frames: one gesture event per cycle."""
    def __init__(self): self.n = 0
    def detect(self, frame):
        self.n += 1
        return _hand() if self.n % 15 < 10 else _empty_result()


class SteadyTracker(Tracker):
    def detect(self, frame): return _hand()


def fake_clock():
    """Each gameplay frame advances evaluation time by 0.1 s (only LiveEvaluation's clock is replaced)."""
    t = [100.0]
    def monotonic():
        t[0] += 0.1
        return t[0]
    return SimpleNamespace(monotonic=monotonic, perf_counter=_time.perf_counter)


def key_events(keys):
    def events():
        k = keys.pop(0) if keys else None
        return [] if k is None else [pygame.event.Event(pygame.KEYDOWN, key=k)]
    return events


class LifecycleIntegration(unittest.TestCase):
    def test_game_start_restart_switch_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            sessions = []; reports = []
            def factory(**kwargs):
                obj = LiveEvaluation(Path(tmp), models={n: Model() for n in MODEL_NAMES}, reference=Reference())
                sessions.append(obj); return obj
            keys = [None, pygame.K_1, pygame.K_r, pygame.K_m, pygame.K_2, pygame.K_m, pygame.K_3, pygame.K_m, pygame.K_4, None]
            original = main.GameRenderer.render_report
            def report(renderer, *args, **kwargs):
                reports.append(dict(kwargs['data'].live_summary))
                return original(renderer, *args, **kwargs)
            with patch.object(main, 'WebcamCapture', Camera), patch.object(main, 'HandTracker', Tracker), \
                 patch.object(main, 'LiveEvaluation', side_effect=factory), patch.object(pygame.event, 'get', side_effect=key_events(keys)), \
                 patch.object(main.GameRenderer, 'render_report', report), patch.object(le, 'LIVE_DIR', Path(tmp)):
                self.assertEqual(main.run_game(max_frames=10), 0)
            self.assertEqual(len(sessions), 4)
            self.assertEqual(len({x.session_id for x in sessions}), 4)
            self.assertEqual(reports[-1]['session'], sessions[-1].session_id)
            self.assertEqual(reports[-1]['game'], 'board')
            self.assertTrue(all(not x.records for x in sessions))

    def test_automatic_cumulative_testing_without_any_evaluation_key(self):
        """Empty report before any play ever; fills automatically; accumulates across games; survives relaunch."""
        K = pygame
        with tempfile.TemporaryDirectory() as tmp:
            sessions = []; snapshots = []
            def factory(**kwargs):
                obj = LiveEvaluation(Path(tmp), models={n: Model() for n in MODEL_NAMES}, reference=Reference())
                sessions.append(obj); return obj
            # Only navigation keys: no F5/F6/F7/F8, no L, no number-key labeling.
            keys = ([K.K_4, K.K_m, K.K_1] + [None] * 60 + [K.K_m, K.K_4] + [K.K_m, K.K_2] + [None] * 20 + [K.K_r]
                    + [None] * 3 + [K.K_m, K.K_3] + [None] * 30 + [K.K_m, K.K_4])
            n_frames = len(keys) + 1
            original = main.GameRenderer.render_report
            def report(renderer, *args, **kwargs):
                snapshots.append(copy.deepcopy(kwargs['data'].live_summary))
                return original(renderer, *args, **kwargs)
            with patch.object(main, 'WebcamCapture', Camera), patch.object(main, 'HandTracker', IntermittentTracker), \
                 patch.object(main, 'LiveEvaluation', side_effect=factory), patch.object(pygame.event, 'get', side_effect=key_events(keys)), \
                 patch.object(main.GameRenderer, 'render_report', report), patch.object(le, 'time', fake_clock()), \
                 patch.object(le, 'LIVE_DIR', Path(tmp)):
                self.assertEqual(main.run_game(max_frames=n_frames), 0)
            self.assertEqual(snapshots[0], {})                                   # nothing ever scored: N/A
            self.assertEqual([s.counters['captured'] > 0 for s in sessions][0], True)
            self.assertEqual(len(sessions), 4)                                   # escape, soccer, soccer restart, board
            escape = next(s for s in snapshots if s.get('game') == 'escape')
            self.assertGreaterEqual(escape['knn']['trials'], 3)
            self.assertEqual(escape['knn']['trials'], len(sessions[0].records))
            self.assertEqual(escape['counters']['gesture_events'], sessions[0].counters['captured'])
            self.assertEqual(snapshots[-1]['game'], 'board')
            self.assertEqual(snapshots[-1]['session'], sessions[-1].session_id)
            total = sum(len(s.records) for s in sessions)
            self.assertGreater(len(sessions[-1].records), 0)
            self.assertEqual(snapshots[-1]['knn']['trials'], total)                # cumulative, not reset per game
            self.assertEqual(snapshots[-1]['cumulative']['this_session'], len(sessions[-1].records))
            self.assertEqual(snapshots[-1]['cumulative']['previous'], total - len(sessions[-1].records))
            for model in MODEL_NAMES:
                self.assertEqual(sum(map(sum, snapshots[-1][model]['confusion_matrix'])), total)
            for model in MODEL_NAMES:
                n = escape[model]['trials']
                self.assertEqual(escape[model]['accuracy'], 1.0)
                self.assertEqual(sum(map(sum, escape[model]['confusion_matrix'])), n)
                self.assertEqual(escape[model]['per_gesture'][GESTURE_CLASSES[0]]['total'], n)
            self.assertTrue(all(r['ground_truth_source'] == 'reference_template' for s in sessions for r in s.records))
            for name in MODEL_NAMES[1:]:
                for left, right in zip(sessions[0].models['knn'].inputs, sessions[0].models[name].inputs):
                    np.testing.assert_array_equal(left, right)
            # Relaunch (twice): the saved history is loaded, never duplicated, before any new gameplay.
            for _ in range(2):
                fresh = []
                def fresh_report(renderer, *args, **kwargs):
                    fresh.append(copy.deepcopy(kwargs['data'].live_summary)); return original(renderer, *args, **kwargs)
                with patch.object(main, 'WebcamCapture', Camera), patch.object(main, 'HandTracker', SteadyTracker), \
                     patch.object(main.GameRenderer, 'render_report', fresh_report), patch.object(pygame.event, 'get', return_value=[]), \
                     patch.object(le, 'LIVE_DIR', Path(tmp)), patch_signature(sessions[0].compat):
                    self.assertEqual(main.run_game(initial_mode='report', max_frames=3), 0)
                self.assertTrue(all(f['knn']['trials'] == total for f in fresh))
                self.assertIsNone(fresh[0]['session'])
                self.assertEqual(fresh[0]['knn']['confusion_matrix'], snapshots[-1]['knn']['confusion_matrix'])

    def test_old_inference_and_historical_data_are_isolated_in_game_loop(self):
        import json, threading
        import src.report_view as reports_module

        class Slow(Model):
            def predict_proba(self, x):
                gate.wait(2)
                return super().predict_proba(x)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'metrics').mkdir(); (root / 'models').mkdir(); (root / 'live').mkdir()
            (root / 'metrics' / 'classification_reports.json').write_text(json.dumps({'legacy': {'accuracy': .98765}}))
            (root / 'metrics' / 'model_comparison.csv').write_text('model,accuracy\nlegacy,0.98765\n')
            (root / 'live' / 'old.jsonl').write_text('{"accuracy":0.98765}\n')
            (root / 'metrics' / 'cm_random_forest.png').write_bytes(b'legacy')
            gate = threading.Event(); sessions = []; snapshots = []
            def factory(**kw):
                models = {n: (Slow() if not sessions else Model()) for n in MODEL_NAMES}
                x = LiveEvaluation(root / 'live', models=models, asynchronous=True, reference=Reference())
                sessions.append(x); return x
            original_load = reports_module.load_report_data
            def load():
                return original_load(metrics_dir=root / 'metrics', models_dir=root / 'models', raw_dir=root / 'raw', processed_dir=root / 'processed')
            keys = [pygame.K_4, pygame.K_m, pygame.K_1] + [None] * 8 + [pygame.K_m, pygame.K_2, pygame.K_m, pygame.K_4]
            def events():
                k = keys.pop(0) if keys else None
                if k == pygame.K_2:
                    threading.Timer(.15, gate.set).start()
                return [] if k is None else [pygame.event.Event(pygame.KEYDOWN, key=k)]
            original = main.GameRenderer.render_report
            def report(renderer, *args, **kwargs):
                snapshots.append(dict(kwargs['data'].live_summary)); return original(renderer, *args, **kwargs)
            try:
                with patch.object(main, 'WebcamCapture', Camera), patch.object(main, 'HandTracker', SteadyTracker), \
                     patch.object(main, 'LiveEvaluation', side_effect=factory), patch.object(reports_module, 'load_report_data', side_effect=load), \
                     patch.object(pygame.event, 'get', side_effect=events), patch.object(main.GameRenderer, 'render_report', report), \
                     patch.object(le, 'time', fake_clock()), patch.object(le, 'LIVE_DIR', root / 'live'):
                    self.assertEqual(main.run_game(max_frames=len(keys) + 1), 0)
                self.assertEqual(snapshots[0], {})
                self.assertEqual(sessions[0].counters['captured'], 1)
                self.assertEqual(snapshots[-1]['session'], sessions[1].session_id)
                # The old session's late result never enters the new session's own data; once saved it is
                # legitimately part of the cumulative history only.
                self.assertEqual(sessions[1].records, [])
                self.assertEqual(snapshots[-1]['cumulative']['this_session'], 0)
                self.assertEqual(snapshots[-1]['knn']['trials'], len(sessions[0].records))
                self.assertTrue(all(r['session_id'] == sessions[0].session_id for r in sessions[1].history))
                self.assertNotEqual(sessions[0].session_id, sessions[1].session_id)
                self.assertNotIn('0.98765', json.dumps(snapshots[-1], default=str))
            finally:
                gate.set()


if __name__ == '__main__':
    unittest.main()
