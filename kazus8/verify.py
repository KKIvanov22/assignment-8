import argparse
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

from .data import SEEDS, sha256
from .prepare import write_json
from .protocol import SCREEN, assess


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    manifest = pd.read_csv(root / "split_manifest.csv")
    require(manifest.sample_id.is_unique, "Overlapping sample IDs")
    counts = manifest.split.value_counts().to_dict()
    require(counts == {"train": 18900, "validation": 4050, "test": 4050}, "Unexpected split counts")
    experiments = pd.read_csv(root / "experiment_log.csv")
    for model in ("CNN", "SVM"):
        screen = experiments[(experiments.phase == "screen") & (experiments.model == model)]
        require(set(SCREEN).issubset(screen.experiment), f"Incomplete {model} screening")
        require("E11" in set(screen.experiment), f"Missing complementary {model} run")
    confirmation = read(root / "cnn_selection.json")
    for run in [confirmation["baseline"], *confirmation["finalists"]]:
        require(run["seeds"] == list(SEEDS) and len(run["scores"]) == 3, "Incomplete matched confirmation")
    require(len(experiments[experiments.phase == "augmented"]) == 6, "Incomplete augmentation matrix")
    require(len(experiments[experiments.phase == "transfer"]) == 6, "Incomplete architecture transfer matrix")
    require(len(experiments[experiments.phase == "directional"]) == 2, "Incomplete directional probes")

    validation = manifest.loc[manifest.split == "validation", "sample_id"].tolist()
    checked = 0
    for metrics_path in sorted((root / "runs").glob("*/metrics.json")):
        results = read(metrics_path)
        predictions = pd.read_csv(metrics_path.with_name("predictions.csv"))
        config = read(metrics_path.with_name("configuration.json"))
        require(bool(config["hypothesis"]), f"Missing pre-fit hypothesis for {metrics_path.parent.name}")
        require(predictions.sample_id.tolist() == validation, f"Validation IDs differ for {metrics_path.parent.name}")
        computed = assess(predictions.group, predictions.prediction)
        require(np.isclose(results["macro_f1"], computed["macro_f1"]), f"Invalid metrics in {metrics_path}")
        checked += 1
    require(checked == len(experiments), "Incomplete experiment log")

    lock = read(root / "locked_final.json")
    checkpoint = root / "export/model.keras"
    require(sha256(checkpoint) == lock["checkpoint_sha256"], "Checkpoint differs from validation lock")
    final = read(root / "audit/eurosat_metrics.json")
    predictions = pd.read_csv(root / "audit/predictions.csv")
    require(predictions.sample_id.tolist() == manifest.loc[manifest.split == "test", "sample_id"].tolist(), "Test IDs differ")
    calculated = assess(predictions.group, predictions.prediction)
    require(np.isclose(final["accuracy"], calculated["accuracy"]), "Test accuracy differs from predictions")
    require(np.isclose(final["macro_f1"], calculated["macro_f1"]), "Test macro F1 differs from predictions")
    require(len(pd.read_csv(root / "audit/error_examples.csv")) >= min(10, int((predictions.group != predictions.prediction).sum())),
            "Insufficient review errors")
    own = read(root / "bulgaria/metrics.json")
    require(own["samples"] >= 20, "Insufficient Bulgarian reference tiles")
    require(sha256(root / "bulgaria/source_manifest.csv") == own["label_manifest_sha256"], "External labels changed")
    parity = read(root / "export/browser_parity.json")
    require(parity["passed"] and parity["checkpoint_sha256"] == lock["checkpoint_sha256"], "Browser parity failed")
    require(all(row["same_class"] for row in parity["selected"]), "Browser classes diverge")
    with zipfile.ZipFile(root / "landscape_human_impact_map.zip") as archive:
        require(archive.testzip() is None and "web/model.json" in archive.namelist(), "Invalid hosting archive")
    executed = nbformat.read(root / "kazus_8_landscape_human_impact_map.executed.ipynb", as_version=4)
    code = [cell for cell in executed.cells if cell.cell_type == "code"]
    require(all(cell.execution_count is not None and all(item.output_type != "error" for item in cell.outputs)
                for cell in code), "Unexecuted or failing notebook cell")
    test_path = root / "feature-unit-tests.xml"
    suites = list(ET.parse(test_path).getroot().iter("testsuite"))
    unit_total = sum(int(suite.attrib["tests"]) for suite in suites)
    require(unit_total >= 6 and all(int(suite.attrib["failures"]) == int(suite.attrib["errors"]) == 0 for suite in suites),
            "Filter unit tests failed")
    result = {
        "passed": True, "split": counts, "run_count": checked, "test_samples": final["samples"],
        "bulgarian_samples": own["samples"], "browser_fixtures": len(parity["selected"]),
        "feature_unit_tests": unit_total, "notebook_code_cells": len(code),
        "checkpoint_sha256": lock["checkpoint_sha256"],
    }
    write_json(root / "verification.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-check split IDs, metrics, and final deliverable artifacts")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    verify(parser.parse_args().root)
