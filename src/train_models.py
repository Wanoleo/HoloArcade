"""Train and compare KNN, SVM, and Random Forest gesture classifiers (Milestone 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.config import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    LANDMARK_COLUMNS,
    MODELS_DIR,
)
from src.preprocessing import extract_geometric_features, prepare_processed_dataset, load_raw_dataset, clean_dataset


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create the three PRD-specified classifiers with geometric feature augmentation."""
    geom = FunctionTransformer(extract_geometric_features, validate=False)
    return {
        "knn": Pipeline(
            [
                ("geom", geom),
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance")),
            ]
        ),
        "svm": Pipeline(
            [
                ("geom", geom),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=5.0,
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("geom", geom),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=18,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _measure_latency_ms(model: Pipeline, X_test: np.ndarray) -> float:
    """Measure average single-sample prediction latency in milliseconds."""
    if len(X_test) == 0:
        return 0.0
    sample = X_test[:1]
    start = time.perf_counter()
    repeats = 50
    for _ in range(repeats):
        model.predict(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / repeats


def train_all_models(
    processed_dir: Path = DATASET_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    raw_dir: Path = DATASET_RAW_DIR,
    auto_preprocess: bool = True,
) -> dict[str, object]:
    """Train KNN, SVM, and Random Forest on the same split and save artifacts."""
    # Processed split remains available for legacy tools, but is never used for selection.
    if auto_preprocess:
        prepare_processed_dataset(raw_dir=raw_dir, processed_dir=processed_dir)
    raw = load_raw_dataset(raw_dir)
    data = clean_dataset(raw)
    X = data[list(LANDMARK_COLUMNS)].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy()
    mapping_path = raw_dir / "physical_session_mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8")) if mapping_path.exists() else None
    ids = data["session_id"].astype(str)
    if mapping is not None:
        missing = set(ids) - set(mapping)
        if missing or len(set(mapping.values())) != 3:
            raise ValueError("Physical session mapping must cover all IDs and contain exactly three groups")
        groups = ids.map(mapping).to_numpy()
    else:
        groups = ids.to_numpy()
    n_groups = len(set(groups))
    if n_groups < 2:
        raise ValueError("Grouped validation requires at least two independent groups")
    folds = list(GroupKFold(n_splits=n_groups).split(X, y, groups))
    models_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    candidates = build_candidate_models()
    for name, pipeline in candidates.items():
        predicted = np.empty(len(y), dtype=object)
        latencies = []
        for train_idx, validation_idx in folds:
            model = clone(pipeline)
            model.fit(X[train_idx], y[train_idx])
            predicted[validation_idx] = model.predict(X[validation_idx])
            latencies.append(_measure_latency_ms(model, X[validation_idx]))
        results[name] = {"accuracy": float(accuracy_score(y, predicted)),
                         "f1_macro": float(f1_score(y, predicted, average="macro", zero_division=0)),
                         "latency_ms": float(np.mean(latencies))}
    best_name = max(results, key=lambda name: (results[name]["f1_macro"], results[name]["accuracy"], -results[name]["latency_ms"]))
    for name, pipeline in candidates.items():
        pipeline.fit(X, y)
        joblib.dump(pipeline, models_dir / f"{name}_model.joblib")
    joblib.dump(candidates[best_name], models_dir / "best_model.joblib")
    metadata = {"selected_model": best_name, "classes": sorted(np.unique(y).tolist()),
                "models": results, "validation": "grouped cross-validation, out-of-fold predictions",
                "selection_provisional": mapping is None,
                "warning": "Recorded session IDs may share physical sessions; leakage is possible" if mapping is None else None,
                "session_mapping": mapping, "raw_samples": len(raw), "cleaned_samples": len(data),
                "recorded_sessions": ids.value_counts().to_dict(),
                "handedness": data["handedness"].value_counts().to_dict() if "handedness" in data else {},
                "participants": data["participant"].value_counts().to_dict() if "participant" in data else {}}
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Train KNN, SVM, and Random Forest.")
    parser.add_argument("--raw-dir", type=Path, default=DATASET_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DATASET_PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    metadata = train_all_models(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        raw_dir=args.raw_dir,
    )
    print(f"[HoloEscape] Training complete. Selected model: {metadata['selected_model']}")
    print(json.dumps(metadata["models"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
