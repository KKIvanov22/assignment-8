import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .bulgaria import download_bulgarian
from .data import GROUPS, dataset_archive, read_split, sha256
from .features import FEATURES, preprocessing, transform
from .models import keras, probabilities, setup_device, torch
from .prepare import write_json
from .protocol import assess, save_predictions
from .quality import review_test


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_locked(root, device):
    lock = read_json(root / "locked_final.json")
    path = root / "runs" / lock["run_id"] / "model.keras"
    if sha256(path) != lock["checkpoint_sha256"]:
        raise ValueError("The selected checkpoint differs from the frozen validation selection")
    config = preprocessing(lock["features"], read_json(root / "training_statistics.json"), GROUPS)
    return lock, path, keras.models.load_model(path, compile=False).to(device), config


def build_fixtures(root, device):
    lock, model_path, model, config = load_locked(root, device)
    manifest = pd.read_csv(root / "split_manifest.csv")
    samples = manifest[manifest.split == "validation"].groupby("group").head(2)
    raw = read_split(dataset_archive(root), samples.sample_id)
    prepared = np.stack([transform(tile, config) for tile in raw])
    outcomes = probabilities(model, torch.from_numpy(prepared).to(device))
    bundle = root / "export"
    web = bundle / "web"
    web.mkdir(parents=True, exist_ok=True)
    spec = {**config, "model_format": "TensorFlow.js GraphModel", "checkpoint_sha256": lock["checkpoint_sha256"]}
    write_json(web / "preprocessing.json", spec)
    shutil.copyfile(model_path, bundle / "model.keras")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "web" / "preprocessing.mjs", web / "preprocessing.mjs")
    np.save(bundle / "export_inputs.npy", prepared)
    np.save(bundle / "export_probabilities.npy", outcomes)
    fixture = {
        "selected": [
            {"id": tile, "raw": image.ravel().tolist(), "maps": features.ravel().tolist(),
             "probabilities": result.tolist()}
            for tile, image, features, result in zip(samples.sample_id, raw, prepared, outcomes)
        ]
    }
    complete = preprocessing(FEATURES, read_json(root / "training_statistics.json"), GROUPS)
    edge = np.zeros((64, 64, 3), dtype="uint8")
    edge[:, 32:] = 255
    synthetic = [np.zeros_like(edge), edge]
    fixture["all_filters"] = {
        "config": complete,
        "samples": [
            {"id": name, "raw": image.ravel().tolist(), "maps": transform(image, complete).ravel().tolist()}
            for name, image in zip(["constant", "step", *samples.sample_id.iloc[:3]], [*synthetic, *raw[:3]])
        ],
    }
    write_json(bundle / "parity_fixtures.json", fixture)


def batch_predict(model, config, raw, device):
    scores = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for begin in range(0, len(raw), 128):
            windows = raw[begin:begin + 128]
            values = np.stack(list(pool.map(lambda rgb: transform(rgb, config), windows)))
            scores.append(probabilities(model, torch.from_numpy(values).to(device)))
    return np.concatenate(scores)


def misclassifications(output, test, raw, scores):
    decisions = scores.argmax(axis=1)
    errors = np.flatnonzero(test.group.to_numpy() != decisions)
    kept = errors[:12]
    table = test.iloc[kept].copy()
    table["prediction"] = decisions[kept]
    table["confidence"] = scores[kept, decisions[kept]]
    table.to_csv(output / "error_examples.csv", index=False)
    if not len(kept):
        return
    fig, grid = plt.subplots(3, 4, figsize=(12, 9), layout="constrained")
    labels = list(GROUPS)
    for axis in grid.flat:
        axis.axis("off")
    for axis, index in zip(grid.flat, kept):
        row = test.iloc[index]
        axis.imshow(raw[index])
        axis.set_title(
            f"{row.original_class}\n{labels[row.group]} → {labels[decisions[index]]}\n"
            f"{scores[index, decisions[index]]:.1%} for predicted group", fontsize=9
        )
    fig.savefig(output / "error_examples.png", dpi=150)
    plt.close(fig)


def audit(root, device):
    output = root / "audit"
    committed = output / "eurosat_metrics.json"
    if committed.exists():
        print(f"Frozen EuroSAT evaluation already recorded in {committed}")
        return
    lock, _, model, config = load_locked(root, device)
    parity = read_json(root / "export" / "browser_parity.json")
    if not parity["passed"] or parity["checkpoint_sha256"] != lock["checkpoint_sha256"]:
        raise ValueError("The selected bundle must pass browser parity before the holdout audit")
    output.mkdir(exist_ok=True)
    manifest = pd.read_csv(root / "split_manifest.csv")
    test = manifest[manifest.split == "test"].reset_index(drop=True)
    raw = read_split(dataset_archive(root), test.sample_id)
    review_test(root, test, raw)
    scores = batch_predict(model, config, raw, device)
    prediction = scores.argmax(axis=1)
    original = save_predictions(output, test, prediction, scores)
    misclassifications(output, test, raw, scores)
    majority = int(manifest.loc[manifest.split == "train", "group"].mode().iat[0])
    result = {
        "run_id": lock["run_id"], "samples": len(test), "checkpoint_sha256": lock["checkpoint_sha256"],
        **assess(test.group, prediction), "original_class_accuracy": original,
        "majority": assess(test.group, np.full(len(test), majority)),
    }
    directory = root / "bulgaria"
    metadata = download_bulgarian(directory)
    with ThreadPoolExecutor(max_workers=4) as pool:
        def read_tile(name):
            with Image.open(directory / (name + ".png")) as tile:
                return np.asarray(tile.convert("RGB"))
        own_tiles = np.stack(list(pool.map(read_tile, metadata.tile_id)))
    own_scores = batch_predict(model, config, own_tiles, device)
    label_ids = {name: index for index, name in enumerate(GROUPS)}
    metadata["group"] = metadata.label.map(label_ids)
    decisions = own_scores.argmax(axis=1)
    metadata["predicted_label"] = [list(GROUPS)[index] for index in decisions]
    for index, name in enumerate(GROUPS):
        metadata["prob_" + name.lower()] = own_scores[:, index]
    metadata.to_csv(directory / "predictions.csv", index=False)
    write_json(directory / "metrics.json", {
        "samples": len(metadata), "label_manifest_sha256": sha256(directory / "source_manifest.csv"),
        **assess(metadata.group, decisions),
    })
    write_json(committed, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export fixtures or audit the single validation-locked CNN")
    parser.add_argument("stage", choices=("fixtures", "audit"))
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    args = parser.parse_args()
    (build_fixtures if args.stage == "fixtures" else audit)(args.root, setup_device())
