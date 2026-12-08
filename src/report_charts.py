"""Live-session versions of the original report charts (model comparison bars, confusion matrix).

The original dashboard displayed matplotlib PNGs produced by ``src.evaluate_models`` from a static
test split. These functions draw the same chart types, in the same style, from the current gameplay
session's reference-scored gesture events only (estimated reference labels). They return PNG bytes so the pygame dashboard and the HTML export
show identical graphics.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

MODEL_ORDER = ("knn", "svm", "random_forest")


def _figure(width_px: int, height_px: int) -> tuple[Figure, float]:
    dpi = 100
    fig = Figure(figsize=(max(2.0, width_px / dpi), max(1.6, height_px / dpi)), dpi=dpi)
    FigureCanvasAgg(fig)
    font = float(np.clip(min(width_px, height_px * 1.25) / 42.0, 6.5, 12.0))
    return fig, font


def _png(fig: Figure) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi)
    return buf.getvalue()


def comparison_chart_png(live: dict, width_px: int, height_px: int) -> bytes:
    """Grouped Accuracy / Macro F1 / Macro Recall bars per model (original layout)."""
    fig, fs = _figure(width_px, height_px)
    ax = fig.add_subplot(111)
    x = np.arange(len(MODEL_ORDER))
    bar_w = 0.25
    metrics = [live.get(name, {}) for name in MODEL_ORDER]
    trials = max((m.get("trials", 0) for m in metrics), default=0)

    def values(key: str) -> list[float]:
        return [float(m.get(key) or 0.0) if m.get("trials") else 0.0 for m in metrics]

    acc, f1, rec = values("accuracy"), values("f1"), values("recall")
    bars = [ax.bar(x - bar_w, acc, bar_w, label="Accuracy"),
            ax.bar(x, f1, bar_w, label="Macro F1"),
            ax.bar(x + bar_w, rec, bar_w, label="Macro Recall")]
    if trials:
        for group in bars:
            for rect in group:
                h = rect.get_height()
                ax.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=fs * 0.75)
    else:
        ax.text(0.5, 0.55, "No scored gesture events yet\nPlay a game; testing is automatic",
                transform=ax.transAxes, ha="center", va="center", fontsize=fs, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels([n.upper() for n in MODEL_ORDER], fontsize=fs)
    ax.set_ylim(0.0, 1.3)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score", fontsize=fs)
    ax.tick_params(axis="y", labelsize=fs * 0.9)
    ax.set_title(f"Cumulative agreement with reference (n={trials})", fontsize=fs * 1.05)
    ax.legend(fontsize=fs * 0.8, loc="upper right", ncol=3, framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _png(fig)


def confusion_chart_png(metric: dict, model: str, labels: list[str], width_px: int, height_px: int) -> bytes:
    """Blues confusion matrix (rows = reference label, columns = model output incl. abstain)."""
    fig, fs = _figure(width_px, height_px)
    ax = fig.add_subplot(111)
    cols = list(labels) + ["abstain"]
    matrix = np.asarray(metric.get("confusion_matrix") or np.zeros((len(cols), len(cols))), dtype=float)
    matrix = matrix[: len(labels), : len(cols)]
    n = int(metric.get("trials", 0))
    vmax = max(1.0, float(matrix.max()))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    cmap = ax.images[0].cmap
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = cmap(0.0) if val > vmax / 2.0 else cmap(1.0)
            ax.text(j, i, f"{int(val)}", ha="center", va="center", color=color, fontsize=fs * 0.95)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=fs * 0.85)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=fs * 0.85)
    ax.set_xlabel("Predicted label", fontsize=fs)
    ax.set_ylabel("Reference label (template)", fontsize=fs)
    ax.set_title(f"{model.upper()} — cumulative, n={n}", fontsize=fs * 1.05)
    if not n:
        ax.text(0.5, 0.5, "No scored gesture events yet", transform=ax.transAxes, ha="center", va="center",
                fontsize=fs * 1.2, color="#555555",
                bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#999999", "alpha": 0.9})
    fig.tight_layout()
    return _png(fig)
