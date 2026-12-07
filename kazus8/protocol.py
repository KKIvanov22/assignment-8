import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import GROUPS
from .prepare import write_json

SCREEN = {
    "E00": (),
    "E01": ("exg",),
    "E02": ("sobel",),
    "E03": ("local_std",),
    "E04": ("gabor",),
    "E05": ("saturation",),
    "E06": ("green_red",),
    "E07": ("entropy",),
    "E08": ("exg", "sobel", "local_std"),
    "E09": ("exg", "sobel", "local_std", "gabor"),
    "E10": ("exg", "sobel", "local_std", "gabor", "saturation", "green_red", "entropy"),
}
HYPOTHESES = {
    "E00": "RGB preserves color and spatial structure as the control.",
    "E01": "Excess Green improves vegetation-rich tiles and separates built surfaces.",
    "E02": "Edges improve identification of built structures and field boundaries.",
    "E03": "Local variance separates smooth water and dense built texture.",
    "E04": "Oriented energy separates crop rows and repeated urban structures.",
    "E05": "Saturation separates low-color built surfaces from vivid landscapes.",
    "E06": "Relative green emphasis improves vegetation separation across brightness.",
    "E07": "Texture diversity separates uniform tiles from structurally mixed tiles.",
    "E08": "Vegetation, edges, and texture provide complementary cues.",
    "E09": "Adding periodic structure improves the vegetation/edge/texture combination.",
    "E10": "All filters span complementary cues, with possible redundancy.",
    "E11": "Validation-ranked filters that improve different group recalls may work together.",
    "E12": "Removing a redundant filter preserves quality and lowers preprocessing cost.",
    "HOG": "Cell gradients preserve edge layout useful for structured land cover.",
    "LBP": "Local binary texture separates surfaces with different fine-scale structure.",
    "GLCM": "Gray-level dependence separates coarse and smooth surfaces.",
    "Gabor directions": "Retaining orientation and frequency distinguishes repetitive patterns.",
    "SVM-combined": "The two best descriptor additions provide complementary information.",
}
RECALL_COLUMNS = [f"recall_{name.lower()}" for name in GROUPS]
DELTA = 0.005
RECALL_LIMIT = 0.02
PREPROCESS_LIMIT_MS = 15


def ordered_candidates(results):
    return sorted(results, key=lambda row: (-row["macro_f1"], len(row["features"]), row["experiment"]))


def complementary(results):
    baseline, *singles = results[:8]
    ranked = ordered_candidates(singles)
    strongest = ranked[0]
    target = np.argmin([strongest[key] - baseline[key] for key in RECALL_COLUMNS])
    second = max(
        ranked[1:], key=lambda row: (row[RECALL_COLUMNS[target]], row["macro_f1"])
    )
    return tuple(name for name in SCREEN["E10"] if name in strongest["features"] + second["features"])


def assess(truth, predicted):
    labels = list(GROUPS)
    report = classification_report(
        truth, predicted, labels=range(len(labels)), target_names=labels,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(truth, predicted, labels=range(len(labels)))
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=range(len(labels)), average="macro")),
        **{key: float(report[name]["recall"]) for key, name in zip(RECALL_COLUMNS, labels)},
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


def save_predictions(directory, sample_table, predicted, scores=None):
    rows = sample_table.copy()
    rows["prediction"] = predicted
    if scores is not None:
        for index, name in enumerate(GROUPS):
            rows["prob_" + name.lower()] = scores[:, index]
    rows.to_csv(directory / "predictions.csv", index=False)
    return {
        name: float((items.group == items.prediction).mean())
        for name, items in rows.groupby("original_class")
    }


def latency(preprocess, predict, example, repeats=20):
    for _ in range(3):
        predict(preprocess(example))
    pre_ms, total_ms = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        values = preprocess(example)
        ready = time.perf_counter()
        predict(values)
        end = time.perf_counter()
        pre_ms.append(1000 * (ready - start))
        total_ms.append(1000 * (end - start))
    return float(np.mean(pre_ms)), float(np.mean(total_ms))


def log_experiment(directory, configuration):
    """Persist the expectation before fitting and reserve the per-run output location."""
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "configuration.json"
    if path.exists() and not (directory / "metrics.json").exists():
        # A previous interrupted fit can be retried with the identical protocol.
        import json
        if json.loads(path.read_text(encoding="utf-8")) != configuration:
            raise ValueError(f"Configuration changed for interrupted run {directory}")
    write_json(path, configuration)


def collect_results(root):
    import json
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "runs").glob("*/metrics.json"))
    ]
    table = pd.DataFrame(records)
    if not table.empty:
        table.drop(
            columns=["classification_report", "confusion_matrix", "original_class_accuracy"],
            errors="ignore",
        ).to_csv(root / "experiment_log.csv", index=False)
    return table
