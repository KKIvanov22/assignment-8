import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data import GROUPS
from .features import EPS, extract
from .models import (
    BATCH, MAX_EPOCHS, PATIENCE, build_model, keras, loader, probabilities, setup_device,
    torch, validation_probabilities,
)
from .prepare import write_json
from .protocol import assess, collect_results, latency, log_experiment, save_predictions

OPTIONS = {
    "Gabor-orientation-maps": "Retaining the mean quadrature map for each orientation may preserve useful direction.",
    "Gabor-coherence-map": "The ratio of maximum to summed direction energies may expose regular crop patterns.",
}


def raw_maps(raw):
    rgb, _, gabor = extract(raw, (), orientation=True)
    orientation = gabor.mean(axis=0).transpose(1, 2, 0)
    coherence = orientation.max(axis=-1, keepdims=True) / (orientation.sum(axis=-1, keepdims=True) + EPS)
    return rgb, np.concatenate((orientation, coherence), axis=-1)


def measure(root, device):
    manifest = pd.read_csv(root / "split_manifest.csv")
    training = manifest[manifest.split == "train"]
    validation = manifest[manifest.split == "validation"]
    labels = manifest.group.to_numpy()[:len(training) + len(validation)]
    rgb = np.load(root / "development_rgb.npy", mmap_mode="r")
    limit = len(training)
    weights = limit / (len(GROUPS) * np.bincount(labels[:limit]))
    cache = root / "direction_maps.npy"
    if cache.exists():
        maps = np.load(cache, mmap_mode="r")
    else:
        pending = cache.with_suffix(".tmp")
        maps = np.lib.format.open_memmap(
            pending, mode="w+", dtype="float32", shape=(len(rgb), 64, 64, 5)
        )
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(rgb), 256):
                stop = min(start + 256, len(rgb))
                maps[start:stop] = [result[1] for result in pool.map(raw_maps, rgb[start:stop])]
        maps.flush()
        del maps
        pending.replace(cache)
        maps = np.load(cache, mmap_mode="r")
    reference = maps[:limit:4, ::4, ::4]
    mean = reference.mean(axis=(0, 1, 2), dtype="float64").astype("float32")
    std = reference.std(axis=(0, 1, 2), dtype="float64").astype("float32")
    write_json(root / "direction_statistics.json", {"mean": mean.tolist(), "std": std.tolist()})
    mean_at = torch.from_numpy(mean).to(device)
    std_at = torch.from_numpy(std).to(device)
    values = torch.empty((len(rgb), 64, 64, 8), device=device)
    for begin in range(0, len(rgb), 256):
        block = slice(begin, begin + 256)
        values[block, ..., :3] = torch.from_numpy(rgb[block].copy()).to(device) / 255
        values[block, ..., 3:] = (torch.from_numpy(maps[block].copy()).to(device) - mean_at) / std_at
    targets = torch.tensor(labels, device=device)
    class_weights = torch.tensor(weights, device=device, dtype=torch.float32)
    for experiment, channels in zip(OPTIONS, (list(range(7)), [0, 1, 2, 7])):
        run = root / "runs" / f"cnn-directional-{experiment}"
        if (run / "metrics.json").exists():
            continue
        selected = np.array(channels[3:]) - 3
        config = {
            "experiment": experiment, "model": "CNN", "architecture": "small",
            "phase": "directional", "features": [experiment], "seed": 42, "training_examples": limit,
            "hypothesis": OPTIONS[experiment], "batch_size": BATCH, "patience": PATIENCE,
            "max_epochs": MAX_EPOCHS, "class_weight": weights.tolist(), "augmentation": False,
        }
        log_experiment(run, config)
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        model = build_model("small", len(channels)).to(device)
        training_set = loader(values, 0, limit, targets, channels, class_weights, 42)
        development = loader(values, limit, len(rgb), targets, channels)
        print(f"Fitting {experiment}", flush=True)
        start = time.perf_counter()
        history = model.fit(
            training_set, validation_data=development, epochs=MAX_EPOCHS, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)],
        )
        torch.cuda.synchronize()
        time_taken = time.perf_counter() - start
        prediction = validation_probabilities(model, development)
        original = save_predictions(run, validation, prediction.argmax(axis=1), prediction)
        pd.DataFrame(history.history).to_csv(run / "history.csv", index=False)
        model_path = run / "model.keras"
        model.save(model_path)

        def prepare(raw):
            color, features = raw_maps(raw)
            normalized = (features[..., selected] - mean[selected]) / std[selected]
            return np.concatenate((color, normalized), axis=-1)

        preprocess_ms, inference_ms = latency(
            prepare, lambda tile: probabilities(model, torch.from_numpy(tile[None]).to(device)),
            rgb[limit],
        )
        write_json(run / "metrics.json", {
            **config, **assess(validation.group, prediction.argmax(axis=1)), "original_class_accuracy": original,
            "train_seconds": time_taken, "parameters": model.count_params(), "preprocess_ms": preprocess_ms,
            "inference_ms": inference_ms, "model_mb": model_path.stat().st_size / 1e6,
            "epochs": len(history.history["loss"]),
        })
    collect_results(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run validation-only directional-map probes")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    measure(parser.parse_args().root, setup_device())
