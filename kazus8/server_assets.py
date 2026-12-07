"""Package the remaining fitted models and their recorded validation examples."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from .data import GROUPS

REPO = Path(__file__).resolve().parents[1]
SERVER_ASSETS = REPO / "deployment" / "inference_assets.zip"
MODEL_KEYS = ("deep-cnn", "yolo", "vit", "svm")


def build_assets(study, output):
    with (study / "experiment_log.csv").open(newline="", encoding="utf-8") as file:
        log = list(csv.DictReader(file))
    lock = json.loads((study / "locked_final.json").read_text(encoding="utf-8"))
    selection = json.loads((study / "svm_selection.json").read_text(encoding="utf-8"))
    runs = {"deep-cnn": lock["run_id"], "svm": f"svm-confirmation-{selection['selected']}"}
    for key in ("yolo", "vit"):
        row = max(
            (row for row in log if row["architecture"] == key and row["phase"] == "transfer"),
            key=lambda row: float(row["macro_f1"]),
        )
        runs[key] = row["run_id"]

    fixtures = json.loads((study / "export/parity_fixtures.json").read_text(encoding="utf-8"))
    samples = fixtures["selected"]
    raw = b"".join(bytes(sample["raw"]) for sample in samples)
    records = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key in MODEL_KEYS:
            run = study / "runs" / runs[key]
            with (run / "predictions.csv").open(newline="", encoding="utf-8") as file:
                predictions = {row["sample_id"]: row for row in csv.DictReader(file)}
            expected = []
            for sample in samples:
                row = predictions[sample["id"]]
                expected.append({
                    "index": int(row["prediction"]),
                    "probs": [float(row[f"prob_{group.lower()}"]) for group in GROUPS] if key != "svm" else None,
                })
            filename = "model.joblib" if key == "svm" else "model.keras"
            model = (run / filename).read_bytes()
            member = f"{key}/{filename}"
            if key != "deep-cnn":
                archive.writestr(member, model)
            records[key] = {
                "member": filename if key == "deep-cnn" else member,
                "sha256": hashlib.sha256(model).hexdigest(),
                "expected": expected,
                "run_id": runs[key],
            }
        archive.writestr("fixtures.rgb", raw)
        archive.writestr("index.json", json.dumps(records, indent=2))
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid inference archive")
    pending.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=REPO / "artifacts/feature_study")
    parser.add_argument("--output", type=Path, default=SERVER_ASSETS)
    args = parser.parse_args()
    build_assets(args.study, args.output)
