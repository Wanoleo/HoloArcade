"""Tests for the Model Evaluation Report screen, HTML export, and Hub button."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pygame

from src.gesture_recognition import GesturePrediction
from src.renderer import GameRenderer
from src.report_view import (
    BACK_HUB_BOX,
    MODEL_SELECT_BOXES,
    EXPORT_HTML_BOX,
    TAB_BOXES,
    HoloReportScreen,
    best_performing_model,
    export_html_report,
    load_report_data,
)


def _box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0)


class TestModelReportView(unittest.TestCase):
    def test_load_report_data_and_export_html(self) -> None:
        data = load_report_data()
        self.assertIn(data.selected_model, ("random_forest", "svm", "knn"))
        self.assertGreater(data.total_raw_samples, 0)
        self.assertEqual(len(data.comparison_rows), 3)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.html"
            written = export_html_report(data, output_path=out_path)
            self.assertTrue(written.exists())
            content = written.read_text(encoding="utf-8")
            self.assertIn("HoloArcade", content)
            self.assertIn("RANDOM_FOREST", content)

    def test_report_navigation_tabs_models_dwell_and_back(self) -> None:
        screen_ctrl = HoloReportScreen()
        self.assertEqual(screen_ctrl.state.active_tab, "overview")

        # Pinch on Per-Class & CM tab
        classes_tab_pt = _box_center(TAB_BOXES[1][2])
        screen_ctrl.update("pinch", "pinch", classes_tab_pt, "stable", now=1.0)
        self.assertEqual(screen_ctrl.state.active_tab, "classes")

        # Dwell-to-select on SVM model button
        svm_pt = _box_center(MODEL_SELECT_BOXES[1][2])
        for step in range(10):
            screen_ctrl.update(None, "pointing", svm_pt, "stable", now=2.0 + step * 0.08)
        self.assertEqual(screen_ctrl.state.selected_model, "svm")

        # Back button sets return_to_hub
        screen_ctrl.update("pinch", "pinch", _box_center(BACK_HUB_BOX), "stable", now=3.5)
        self.assertTrue(screen_ctrl.state.return_to_hub)

    def test_render_report_all_tabs_and_hub_button(self) -> None:
        pygame.init()
        try:
            screen = pygame.Surface((960, 540))
            cam = pygame.Surface((640, 480))
            renderer = GameRenderer()
            pred = GesturePrediction("stable", "pointing", "pointing", None, 0.94, 1.0)
            rep = HoloReportScreen()

            renderer.render_hub(screen, cam, pred, (0.5, 0.82), "report", 30.0, "best_model.joblib")
            for tab in ("overview", "classes"):
                rep.state.active_tab = tab
                renderer.render_report(
                    screen,
                    cam,
                    rep.data,
                    rep.state,
                    pred,
                    (0.3, 0.14),
                    30.0,
                    "best_model.joblib",
                )
        finally:
            pygame.quit()

    def test_best_performing_model_ranking(self) -> None:
        def m(acc, f1, ms, n=10):
            return {"trials": n, "accuracy": acc, "f1": f1, "average_latency_ms": ms}
        self.assertIsNone(best_performing_model({}))
        self.assertIsNone(best_performing_model({"knn": {"trials": 0, "accuracy": None}}))
        self.assertEqual(best_performing_model({"knn": m(.90, .8, 9), "svm": m(.92, .7, 2), "random_forest": m(.70, .9, 30)}), "svm")
        # accuracy tie -> macro F1
        self.assertEqual(best_performing_model({"knn": m(.90, .85, 9), "svm": m(.90, .80, 2), "random_forest": m(.70, .9, 30)}), "knn")
        # accuracy and F1 tie -> lower latency
        self.assertEqual(best_performing_model({"knn": m(.90, .85, 9), "svm": m(.90, .85, 2), "random_forest": m(.90, .85, 30)}), "svm")
        # recalculated when new observations change the cumulative metrics
        self.assertEqual(best_performing_model({"knn": m(.95, .9, 9, 12), "svm": m(.92, .9, 2, 12)}), "knn")

    def test_two_tabs_only_and_buttons_fit_without_overlap(self) -> None:
        self.assertEqual([t[0] for t in TAB_BOXES], ["tab_overview", "tab_classes"])
        boxes = [t[2] for t in TAB_BOXES] + [EXPORT_HTML_BOX, BACK_HUB_BOX]
        for a, b in zip(boxes, boxes[1:]):
            self.assertLess(a[0] + a[2], b[0])
        self.assertLessEqual(boxes[-1][0] + boxes[-1][2], 0.97)
        rep = HoloReportScreen()
        rep._activate("tab_classes"); self.assertEqual(rep.state.active_tab, "classes")
        rep._activate("tab_runtime"); self.assertEqual(rep.state.active_tab, "classes")   # no third tab


if __name__ == "__main__":
    unittest.main()
