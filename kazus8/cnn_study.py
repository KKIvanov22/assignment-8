import argparse
import importlib.metadata
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import calculate_statistics
from .data import GROUPS, SEEDS, sha256
from .features import FEATURES, preprocessing, transform
from .models import (
    BATCH, MAX_EPOCHS, PATIENCE, build_model, keras, loader, probabilities, setup_device,
    torch, validation_probabilities,
)
from .prepare import prepare, write_json
from .protocol import (
    DELTA, HYPOTHESES, PREPROCESS_LIMIT_MS, RECALL_COLUMNS, RECALL_LIMIT, SCREEN, assess,
    collect_results, complementary, latency, log_experiment, ordered_candidates, save_predictions,
)


def normalized_device_data(rgb, maps, stats, device):
    values = torch.empty((*rgb.shape[:-1], 3 + len(FEATURES)), device=device, dtype=torch.float32)
    for begin in range(0, len(rgb), 256):
        block = slice(begin, begin + 256)
        values[block, ..., :3] = torch.from_numpy(np.array(rgb[block])).to(device) / 255
        for index, name in enumerate(FEATURES):
            s = stats[name]
            normalized = (maps[block, ..., index] - s["mean"]) / s["std"]
            values[block, ..., 3 + index] = torch.from_numpy(normalized).to(device)
    return values


def augmented_device_data(rgb, config, device, seed):
    # A matched, seeded alternative per tile. The loader chooses that view or the
    # original with equal probability during training.
    rng = np.random.default_rng(seed)
    codes = rng.integers(1, 8, size=len(rgb))
    values = torch.empty((len(rgb), *config["input_shape"]), device=device, dtype=torch.float32)

    def augmented(pair):
        raw, code = pair
        turned = np.rot90(raw, code % 4)
        if code >= 4:
            turned = turned[:, ::-1]
        return transform(turned, config)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for begin in range(0, len(rgb), 256):
            stop = min(len(rgb), begin + 256)
            block = np.stack(list(pool.map(augmented, zip(rgb[begin:stop], codes[begin:stop]))))
            values[begin:stop] = torch.from_numpy(block).to(device)
    return values


def run_cnn(root, archive, manifest, rgb, maps, device, screen_only=False):
    train = manifest[manifest.split == "train"]
    validation = manifest[manifest.split == "validation"]
    labels = manifest.group.to_numpy()
    size = len(train)
    n_development = len(rgb)
    group_counts = np.bincount(labels[:size], minlength=len(GROUPS))
    majority = int(group_counts.argmax())
    write_json(root / "majority_validation.json", {
        "group": list(GROUPS)[majority],
        "training_counts": group_counts.tolist(),
        **assess(validation.group, np.full(len(validation), majority)),
    })
    statistics = calculate_statistics(maps, size)
    write_json(root / "training_statistics.json", statistics)
    write_json(root / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("keras", "torch", "scikit-learn", "numpy", "opencv-python-headless", "scipy", "scikit-image")
        },
        "gpu": torch.cuda.get_device_name(device), "torch_cuda": torch.version.cuda,
        "archive_sha256": sha256(archive), "manifest_sha256": sha256(root / "split_manifest.csv"),
        "source_sha256": {
            path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))
        },
    })
    weights = size / (len(GROUPS) * group_counts)
    class_weights = torch.tensor(weights, device=device, dtype=torch.float32)
    targets = torch.tensor(labels[:n_development], device=device)
    values = normalized_device_data(rgb, maps, statistics, device)

    def evaluate(experiment, features=(), seed=42, phase="screen", architecture="small", augment=False):
        identifier = f"cnn-{phase}-{architecture}-{experiment}-{seed}"
        directory = root / "runs" / identifier
        metric_path = directory / "metrics.json"
        if metric_path.exists():
            return json.loads(metric_path.read_text(encoding="utf-8"))
        statement = HYPOTHESES.get(experiment, HYPOTHESES["E12"])
        if phase == "transfer":
            statement = (
                f"{architecture} may learn complementary spatial representations. "
                f"Check the same inputs against its RGB control. {statement}"
            )
        elif augment:
            statement = f"Matched flips and rotations test robustness of the feature effect. {statement}"
        config = {
            "experiment": experiment, "model": "CNN" if architecture != "vit" else "ViT",
            "architecture": architecture, "phase": phase, "features": list(features), "seed": seed,
            "training_examples": size, "hypothesis": statement, "batch_size": BATCH,
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "class_weight": weights.tolist(),
            "augmentation": augment, "optimizer": "Adam", "learning_rate": 0.001,
        }
        log_experiment(directory, config)
        print(f"Fitting {identifier}: {features}", flush=True)
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        spec = preprocessing(features, statistics, GROUPS)
        channels = [0, 1, 2, *[3 + FEATURES.index(name) for name in features]]
        alternate = augmented_device_data(rgb[:size], spec, device, seed) if augment else None
        training = loader(values, 0, size, targets, channels, class_weights, seed, alternate)
        dev = loader(values, size, n_development, targets, channels)
        model = build_model(architecture, len(channels)).to(device)
        callbacks = [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        )]
        torch.cuda.synchronize()
        start = time.perf_counter()
        history = model.fit(training, validation_data=dev, epochs=MAX_EPOCHS, callbacks=callbacks, verbose=2)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        prediction_scores = validation_probabilities(model, dev)
        prediction = prediction_scores.argmax(axis=1)
        original = save_predictions(directory, validation, prediction, prediction_scores)
        pd.DataFrame(history.history).rename_axis("epoch_index").to_csv(directory / "history.csv")
        model_path = directory / "model.keras"
        model.save(model_path)
        pre_ms, infer_ms = latency(
            lambda raw: transform(raw, spec),
            lambda tile: probabilities(model, torch.from_numpy(tile[None]).to(device)),
            rgb[size],
        )
        result = {
            **config, **assess(validation.group, prediction), "original_class_accuracy": original,
            "preprocess_ms": pre_ms, "inference_ms": infer_ms, "train_seconds": train_seconds,
            "model_mb": model_path.stat().st_size / 1e6, "parameters": model.count_params(),
            "epochs": len(history.history["loss"]),
            "best_loss_epoch": int(np.argmin(history.history["val_loss"])) + 1,
            "run_id": identifier,
        }
        write_json(metric_path, result)
        print(f"{identifier} macro F1 {result['macro_f1']:.4f}", flush=True)
        return result

    screens = [evaluate(name, features) for name, features in SCREEN.items()]
    collect_results(root)
    if screen_only:
        return
    screens.append(evaluate("E11", complementary(screens)))
    best = ordered_candidates(screens[1:])[0]
    existing = {tuple(row["features"]): row["experiment"] for row in reversed(screens)}
    reused = []
    for removed in best["features"]:
        reduced = tuple(name for name in best["features"] if name != removed)
        if reduced not in existing:
            screens.append(evaluate(f"E12-without-{removed}", reduced))
            existing[reduced] = screens[-1]["experiment"]
        reused.append({"removed": removed, "result": existing[reduced]})
    finalists = []
    seen = set()
    for row in ordered_candidates(screens[1:]):
        spec = tuple(row["features"])
        if spec and spec not in seen:
            seen.add(spec)
            finalists.append(row)
        if len(finalists) == 3:
            break

    def summarize(candidate):
        name, features = candidate["experiment"], candidate["features"]
        runs = [candidate, *[
            evaluate(name, features, seed, phase="confirmation") for seed in SEEDS[1:]
        ]]
        return {
            "experiment": name, "features": features, "seeds": list(SEEDS),
            "scores": [row["macro_f1"] for row in runs],
            "mean_macro_f1": float(np.mean([row["macro_f1"] for row in runs])),
            "sd_macro_f1": float(np.std([row["macro_f1"] for row in runs], ddof=1)),
            "mean_preprocess_ms": float(np.mean([row["preprocess_ms"] for row in runs])),
            **{key: float(np.mean([row[key] for row in runs])) for key in RECALL_COLUMNS},
        }

    baseline, *replicated = [summarize(row) for row in [screens[0], *finalists]]
    for candidate in replicated:
        paired = np.array(candidate["scores"]) - baseline["scores"]
        candidate["paired_delta"] = paired.tolist()
        candidate["mean_paired_delta"] = float(paired.mean())
        candidate["advances"] = bool(
            paired.mean() >= DELTA
            and min(candidate[key] - baseline[key] for key in RECALL_COLUMNS) >= -RECALL_LIMIT
            and candidate["mean_preprocess_ms"] <= PREPROCESS_LIMIT_MS
        )
    ranked = sorted(replicated, key=lambda row: (-row["mean_macro_f1"], len(row["features"])))
    advancing = [row for row in ranked if row["advances"]]
    selected = (advancing or [baseline])[0]
    probe = (advancing or ranked)[0]
    write_json(root / "cnn_selection.json", {
        "selected": selected["experiment"], "transfer_probe": probe["experiment"],
        "baseline": baseline, "finalists": ranked, "ablation_parent": best["experiment"],
        "ablation_results": reused,
    })

    for seed in SEEDS:
        evaluate("E00", seed=seed, phase="augmented", augment=True)
        evaluate(probe["experiment"], probe["features"], seed=seed, phase="augmented", augment=True)
    transfer = []
    eligible = []
    for architecture in ("deep", "yolo", "vit"):
        control = evaluate("E00", phase="transfer", architecture=architecture)
        treatment = evaluate(probe["experiment"], probe["features"], phase="transfer", architecture=architecture)
        transfer.extend((control, treatment))
        if architecture != "vit":
            eligible.append(control)
            if (
                probe["advances"] and treatment["macro_f1"] - control["macro_f1"] >= DELTA
                and min(treatment[key] - control[key] for key in RECALL_COLUMNS) >= -RECALL_LIMIT
                and treatment["preprocess_ms"] <= PREPROCESS_LIMIT_MS
            ):
                eligible.append(treatment)
    winner = ordered_candidates(eligible)[0]
    write_json(root / "locked_final.json", {
        "run_id": winner["run_id"], "features": winner["features"],
        "architecture": winner["architecture"], "seed": winner["seed"],
        "validation_macro_f1": winner["macro_f1"],
        "eligible": [row["run_id"] for row in eligible],
        "checkpoint_sha256": sha256(root / "runs" / winner["run_id"] / "model.keras"),
    })
    collect_results(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run validation-only EuroSAT CUDA experiments")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    device = setup_device()
    archive, manifest, (rgb, maps, _) = prepare(args.root)
    run_cnn(args.root, archive, manifest, rgb, maps, device, args.screen_only)
