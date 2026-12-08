"""Model Evaluation Report loader, HTML exporter, and interactive screen state."""

from __future__ import annotations

import base64
import csv
from dataclasses import dataclass, field
import html
import json
from pathlib import Path
import time

from src.config import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_METRICS_DIR,
    RESULTS_PLOTS_DIR,
)
from src.game_logic import _is_confirm_gesture, _point_in_box


REPORT_DWELL_SECONDS = 0.65

# Normalized (0..1) UI hitboxes for the Report screen
TAB_BOXES: tuple[tuple[str, str, tuple[float, float, float, float]], ...] = (
    ("tab_overview", "1. OVERVIEW", (0.04, 0.115, 0.30, 0.065)),
    ("tab_classes", "2. PER-CLASS & CM", (0.355, 0.115, 0.30, 0.065)),
)
EXPORT_HTML_BOX = (0.67, 0.115, 0.165, 0.065)
BACK_HUB_BOX = (0.85, 0.115, 0.115, 0.065)

MODEL_SELECT_BOXES: tuple[tuple[str, str, tuple[float, float, float, float]], ...] = (
    ("model_random_forest", "RANDOM FOREST", (0.04, 0.20, 0.17, 0.055)),
    ("model_svm", "SVM (RBF)", (0.22, 0.20, 0.14, 0.055)),
    ("model_knn", "KNN", (0.37, 0.20, 0.11, 0.055)),
)


@dataclass
class ReportData:
    """Aggregated ML evaluation, dataset, and runtime benchmark data."""

    selected_model: str = "random_forest"
    classes: list[str] = field(default_factory=list)
    comparison_rows: list[dict[str, str]] = field(default_factory=list)
    classification_reports: dict[str, dict] = field(default_factory=dict)
    runtime_benchmark: dict[str, object] = field(default_factory=dict)
    total_raw_samples: int = 0
    session_counts: dict[str, int] = field(default_factory=dict)
    handedness_counts: dict[str, int] = field(default_factory=dict)
    train_samples: int = 0
    test_samples: int = 0
    live_summary: dict = field(default_factory=dict)
    validation_provisional: bool = True


def best_performing_model(live: dict | None) -> str | None:
    """Model with the highest cumulative reference-based accuracy; ties broken by macro F1, then by lower
    inference latency. None when nothing has been scored. Presentation only: the deployed gameplay
    classifier (best_model.joblib) is never changed."""
    scored = [(n, (live or {}).get(n, {})) for n in ("knn", "svm", "random_forest")]
    scored = [(n, m) for n, m in scored if m.get("trials") and m.get("accuracy") is not None]
    if not scored:
        return None
    def key(item):
        m = item[1]
        lat = m.get("average_latency_ms")
        return (-float(m["accuracy"]), -float(m.get("f1") or 0.0), float(lat) if lat is not None else float("inf"))
    return min(scored, key=key)[0]


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def load_report_data(
    metrics_dir: Path = RESULTS_METRICS_DIR,
    models_dir: Path = MODELS_DIR,
    raw_dir: Path = DATASET_RAW_DIR,
    processed_dir: Path = DATASET_PROCESSED_DIR,
) -> ReportData:
    """Load saved evaluation metrics, metadata, benchmark, and dataset counts."""
    data = ReportData()

    meta_path = models_dir / "model_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data.selected_model = str(meta.get("selected_model", "random_forest"))
        data.classes = list(meta.get("classes", []))
        data.validation_provisional = meta.get("selection_provisional", True)
        if meta.get("validation"):
            data.comparison_rows = [{"model": n, "accuracy": str(v["accuracy"]), "f1_macro": str(v["f1_macro"]), "latency_ms_per_sample": str(v["latency_ms"]), "precision_macro": "0", "recall_macro": "0"} for n, v in meta["models"].items()]

    comp_path = metrics_dir / "model_comparison.csv"
    if comp_path.exists() and not data.comparison_rows:
        with comp_path.open("r", encoding="utf-8", newline="") as handle:
            data.comparison_rows = list(csv.DictReader(handle))

    rep_path = metrics_dir / "classification_reports.json"
    if rep_path.exists():
        data.classification_reports = json.loads(rep_path.read_text(encoding="utf-8"))

    bench_path = metrics_dir / "runtime_benchmark.json"
    if bench_path.exists():
        data.runtime_benchmark = json.loads(bench_path.read_text(encoding="utf-8"))

    if raw_dir.exists():
        for csv_path in sorted(raw_dir.glob("*.csv")):
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    data.total_raw_samples += 1
                    sid = row.get("session_id", "unknown")
                    hd = row.get("handedness", "Unknown")
                    data.session_counts[sid] = data.session_counts.get(sid, 0) + 1
                    data.handedness_counts[hd] = data.handedness_counts.get(hd, 0) + 1

    data.train_samples = _count_csv_rows(processed_dir / "train.csv")
    data.test_samples = _count_csv_rows(processed_dir / "test.csv")
    return data


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _fmt(value, pct: bool = False) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2%}" if pct else f"{value:.4f}"


def export_html_report(
    data: ReportData,
    output_path: Path = PROJECT_ROOT / "results" / "evaluation_report.html",
    plots_dir: Path = RESULTS_PLOTS_DIR,
) -> Path:
    """Export the original report layout filled only with current in-memory live-session data.

    ``plots_dir`` is kept for API compatibility; legacy static plots are never embedded.
    """
    from src.config import GESTURE_CLASSES
    from src.report_charts import comparison_chart_png, confusion_chart_png

    live = data.live_summary or {}
    names = ("knn", "svm", "random_forest")
    trials = max((live.get(n, {}).get("trials", 0) for n in names), default=0)
    best = best_performing_model(live)
    rows = []
    for n in names:
        m = live.get(n, {})
        has = bool(m.get("trials"))
        rows.append(f"<tr{' style=\"color:#ffe678\"' if n == best else ''}><td>{html.escape(n.upper())}</td><td>{m.get('trials', 0)}</td>"
                    f"<td>{_fmt(m.get('accuracy') if has else None, True)}</td>"
                    f"<td>{_fmt(m.get('precision') if has else None)}</td>"
                    f"<td>{_fmt(m.get('recall') if has else None)}</td>"
                    f"<td>{_fmt(m.get('f1') if has else None)}</td>"
                    f"<td>{_fmt(m.get('average_latency_ms') if has else None)}</td></tr>")
    runtime = live.get("runtime", {})
    counters = live.get("counters", {})
    bench = {
        "frames_measured": runtime.get("frames", 0),
        "hand_detection_coverage": _fmt(runtime.get("detection_coverage"), True),
        "avg_hand_tracker_ms": _fmt(runtime.get("tracking_latency_ms")),
        **{f"counter_{k}": v for k, v in counters.items()},
    }
    bench_items = "".join(f"<li><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</li>" for k, v in bench.items())
    plots = [("Overall Model Performance", comparison_chart_png(live, 800, 500))]
    for n in names:
        plots.append((f"Confusion Matrix — {n.upper()} (cumulative)", confusion_chart_png(live.get(n, {}), n, list(GESTURE_CLASSES), 700, 600)))
    plots_html = "".join(
        f'<div class="card"><h3>{html.escape(t)}</h3><img src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}" alt="{html.escape(t)}"/></div>'
        for t, png in plots)
    cum = live.get("cumulative", {})
    status = (f"{trials} reference-scored gesture events, cumulative over {cum.get('sessions', 0)} saved gameplay sessions "
              f"({html.escape(', '.join(f'{g}: {n}' for g, n in sorted((cum.get('games') or {}).items(), key=str)))}; "
              f"{cum.get('this_session', 0)} from the current session)"
              if trials else "Not evaluated — no reference-scored gesture events saved yet")
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>HoloArcade — Live Gameplay Model Evaluation Report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; background: #0b101a; color: #e8f0fa; margin: 28px; }}
  h1, h2 {{ color: #6ee7ff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
  .card {{ background: #131c2e; border: 1px solid #2b4263; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid #243652; padding: 8px 10px; text-align: left; }}
  th {{ color: #8be9ff; }}
  img {{ max-width: 100%; border-radius: 8px; background: #fff; }}
</style>
</head>
<body>
  <h1>HoloArcade — Live Gameplay Model Evaluation Report</h1>
  <div class="card">
    <p><strong>Best Performing Model:</strong> {html.escape(best.upper() if best else "N/A (not evaluated yet)")} &nbsp;|&nbsp;
       <strong>Training Samples:</strong> {data.total_raw_samples} &nbsp;|&nbsp;
       <strong>Live Evaluation:</strong> {status}</p>
    <p>Metrics are agreement with an automatic template-based reference evaluator built from the labeled training
       recordings. Its labels are estimated, not human-verified ground truth; ambiguous or dissimilar gesture events
       are rejected and not scored. Classifier outputs below 0.50 confidence count as abstentions.</p>
  </div>
  <div class="card">
    <h2>Model Comparison (cumulative)</h2>
    <table>
      <tr><th>Model</th><th>Scored</th><th>Accuracy</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro F1</th><th>Latency (ms)</th></tr>
      {"".join(rows)}
    </table>
  </div>
  <div class="card">
    <h2>Runtime Benchmark &amp; Evaluation Counters (current session; scored totals cumulative)</h2>
    <ul>{bench_items}</ul>
  </div>
  <div class="grid">{plots_html}</div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


@dataclass
class ReportState:
    """Interactive UI state for the in-app Report & Evaluation dashboard."""

    active_tab: str = "overview"  # "overview" | "classes"
    selected_model: str = "random_forest"
    hovered_target: str | None = None
    dwell_target: str | None = None
    dwell_progress: float = 0.0
    dwell_locked: bool = False
    return_to_hub: bool = False
    status_message: str = "Pinch / Thumbs Up / Hold Point on tabs | M or Fist = Back to Hub"
    last_update_time: float = field(default_factory=time.monotonic)


class HoloReportScreen:
    """Drives the gesture-interactive Model Evaluation Report screen."""

    def __init__(self) -> None:
        self.data = load_report_data()
        self.state = ReportState(selected_model=self.data.selected_model or "random_forest")

    def refresh(self) -> None:
        """Reload metrics from disk and reset navigation state."""
        self.data = load_report_data()
        self.state = ReportState(selected_model=self.data.selected_model or "random_forest")

    def _hit_button(self, pointer_xy: tuple[float, float] | None) -> str | None:
        if pointer_xy is None:
            return None
        for btn_id, _, box in TAB_BOXES:
            if _point_in_box(pointer_xy, box):
                return btn_id
        if _point_in_box(pointer_xy, EXPORT_HTML_BOX):
            return "export_html"
        if _point_in_box(pointer_xy, BACK_HUB_BOX):
            return "back_hub"
        if self.state.active_tab == "classes":
            for btn_id, _, box in MODEL_SELECT_BOXES:
                if _point_in_box(pointer_xy, box):
                    return btn_id
        return None

    def _activate(self, btn_id: str) -> None:
        st = self.state
        if btn_id == "tab_overview":
            st.active_tab = "overview"
            st.status_message = "Viewing Model Comparison & Dataset Overview."
        elif btn_id == "tab_classes":
            st.active_tab = "classes"
            st.status_message = "Viewing Per-Class Metrics & Confusion Matrices."
        elif btn_id.startswith("model_"):
            st.selected_model = btn_id[6:]
            st.status_message = f"Showing {st.selected_model.upper()} metrics & confusion matrix."
        elif btn_id == "export_html":
            out = export_html_report(self.data)
            st.status_message = f"Exported HTML report to {out.name}!"
        elif btn_id == "back_hub":
            st.return_to_hub = True

    def update(
        self,
        triggered_gesture: str | None,
        held_gesture: str | None,
        pointer_xy: tuple[float, float] | None,
        gesture_status: str,
        now: float | None = None,
        secondary_triggered: str | None = None,
    ) -> ReportState:
        """Update tab/button hover, dwell-to-select, and gesture triggers."""
        current_time = time.monotonic() if now is None else now
        st = self.state
        dt = max(0.0, min(0.1, current_time - st.last_update_time))
        st.last_update_time = current_time
        st.return_to_hub = False

        if triggered_gesture == "fist":
            st.return_to_hub = True
            return st

        if gesture_status == "no_hand" or pointer_xy is None:
            st.hovered_target = None
            st.dwell_target = None
            st.dwell_progress = 0.0
            st.dwell_locked = False
            return st

        hovered = self._hit_button(pointer_xy)
        st.hovered_target = hovered

        eff_trigger = triggered_gesture
        if eff_trigger is None and _is_confirm_gesture(secondary_triggered):
            eff_trigger = secondary_triggered

        if hovered is not None and held_gesture == "pointing":
            if hovered != st.dwell_target:
                st.dwell_target = hovered
                st.dwell_progress = 0.0
                st.dwell_locked = False
            elif not st.dwell_locked:
                st.dwell_progress = min(1.0, st.dwell_progress + dt / REPORT_DWELL_SECONDS)
                if st.dwell_progress >= 1.0:
                    st.dwell_locked = True
                    st.dwell_progress = 0.0
                    if eff_trigger is None:
                        eff_trigger = "pinch"
        else:
            st.dwell_target = None
            st.dwell_progress = 0.0
            st.dwell_locked = False

        if hovered is not None and _is_confirm_gesture(eff_trigger):
            self._activate(hovered)

        return st


def export_offline_validation(models_dir: Path = MODELS_DIR, output_path: Path = PROJECT_ROOT / "results" / "offline_validation.html") -> Path:
    """Export grouped-validation metadata separately from gameplay reports."""
    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    payload = html.escape(json.dumps(metadata, indent=2))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("<!doctype html><meta charset='utf-8'><title>Offline validation</title><h1>Offline grouped validation</h1><p>Session grouping may be provisional. This is not live gameplay accuracy.</p><pre>" + payload + "</pre>", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print(export_offline_validation())
