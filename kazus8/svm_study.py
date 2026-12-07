import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .cache import EXTRAS, calculate_statistics, describe_tile
from .data import GROUPS
from .prepare import prepare, write_json
from .protocol import (
    DELTA, HYPOTHESES, PREPROCESS_LIMIT_MS, RECALL_COLUMNS, RECALL_LIMIT, SCREEN, assess,
    collect_results, complementary, latency, log_experiment, ordered_candidates, save_predictions,
)


def run_svm(root, manifest, rgb, maps, descriptors):
    train = manifest[manifest.split == "train"]
    validation = manifest[manifest.split == "validation"]
    labels = manifest.group.to_numpy()
    size = len(train)
    weights = dict(enumerate((size / (len(GROUPS) * np.bincount(labels[:size]))).tolist()))
    subset, _ = train_test_split(
        np.arange(size), train_size=6000, random_state=42, stratify=train.original_class
    )
    subset.sort()
    train.iloc[subset].to_csv(root / "svm_screen_subset.csv", index=False)
    statistics = calculate_statistics(maps, size)

    def evaluate(experiment, features=(), extras=(), full=False):
        phase = "confirmation" if full else "screen"
        identifier = f"svm-{phase}-{experiment}"
        directory = root / "runs" / identifier
        metric_path = directory / "metrics.json"
        if metric_path.exists():
            return json.loads(metric_path.read_text(encoding="utf-8"))
        config = {
            "experiment": experiment, "model": "SVM", "phase": phase,
            "features": list(features), "extra_descriptors": list(extras),
            "seed": 42, "training_examples": size if full else len(subset),
            "hypothesis": HYPOTHESES[experiment.split("-without-")[0]]
            if not experiment.startswith("E12") else HYPOTHESES["E12"],
            "class_weight": weights, "kernel": "rbf", "C": 1, "gamma": "scale",
        }
        config["class_weight"] = {str(key): value for key, value in weights.items()}
        log_experiment(directory, config)
        print(f"Fitting {identifier}: {features} {extras}", flush=True)
        values = np.column_stack([descriptors[key] for key in ("RGB", *features, *extras)])
        indices = np.arange(size) if full else subset
        model = make_pipeline(StandardScaler(), SVC(class_weight=weights, cache_size=512))
        start = time.perf_counter()
        model.fit(values[indices], labels[indices])
        seconds = time.perf_counter() - start
        prediction = model.predict(values[size:])
        original = save_predictions(directory, validation, prediction)
        model_path = directory / "model.joblib"
        joblib.dump(model, model_path, compress=3)
        pre_ms, infer_ms = latency(
            lambda raw: describe_tile(raw, features, extras, statistics),
            lambda desc: model.predict(desc[None, :]), rgb[size],
        )
        result = {
            **config, **assess(validation.group, prediction), "original_class_accuracy": original,
            "preprocess_ms": pre_ms, "inference_ms": infer_ms, "train_seconds": seconds,
            "model_mb": model_path.stat().st_size / 1e6, "parameters": None,
        }
        write_json(metric_path, result)
        print(f"{identifier} macro F1 {result['macro_f1']:.4f}", flush=True)
        return result

    screens = [evaluate(name, features) for name, features in SCREEN.items()]
    screens += [evaluate("E11", complementary(screens))]
    best = ordered_candidates(screens[1:])[0]
    existing = {tuple(row["features"]) for row in screens}
    for removed in best["features"]:
        reduced = tuple(name for name in best["features"] if name != removed)
        if reduced not in existing:
            screens.append(evaluate(f"E12-without-{removed}", reduced))
    extra_results = [evaluate(name, extras=(name,)) for name in EXTRAS]
    extra_results.append(evaluate(
        "SVM-combined", extras=tuple(row["experiment"] for row in ordered_candidates(extra_results)[:2])
    ))
    baseline = evaluate("E00", full=True)
    finalists = []
    observed = set()
    for row in ordered_candidates(screens[1:] + extra_results):
        spec = (tuple(row["features"]), tuple(row["extra_descriptors"]))
        if spec not in observed:
            observed.add(spec)
            finalists.append(evaluate(row["experiment"], *spec, full=True))
        if len(finalists) == 3:
            break
    accepted = [
        row for row in ordered_candidates(finalists)
        if row["macro_f1"] - baseline["macro_f1"] >= DELTA
        and min(row[key] - baseline[key] for key in RECALL_COLUMNS) >= -RECALL_LIMIT
        and row["preprocess_ms"] <= PREPROCESS_LIMIT_MS
    ]
    write_json(root / "svm_selection.json", {
        "baseline": baseline["experiment"],
        "selected": (accepted or [baseline])[0]["experiment"],
        "ablation_parent": best["experiment"],
        "ablation_reuses": [
            {"removed": removed, "result": next(
                row["experiment"] for row in screens if row["features"] ==
                [name for name in best["features"] if name != removed]
            )} for removed in best["features"]
        ],
        "seed_policy": "Full-data RBF SVC is deterministic. Confirmation is one distinct fit per configuration.",
        "finalists": [row["experiment"] for row in finalists],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run validation-only EuroSAT SVM screening")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    root = parser.parse_args().root
    _, manifest, (rgb, maps, descriptors) = prepare(root)
    run_svm(root, manifest, rgb, maps, descriptors)
    collect_results(root)
