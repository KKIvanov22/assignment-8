from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .data import read_split, sha256
from .features import FEATURES, extra_descriptors, extract, histogram, summary

EXTRAS = ("HOG", "LBP", "GLCM", "Gabor directions")
SUMMARY_COLUMNS = ("mean", "std", "median", "p10", "p90", "above_threshold")


def rgb_descriptor(rgb):
    return np.concatenate([
        rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1)),
        *[histogram(channel, np.linspace(0, 1, 17)) for channel in np.moveaxis(rgb, -1, 0)],
    ])


def calculate_statistics(maps, rows):
    # A fixed subsample of training pixels defines robust histogram ranges and thresholds.
    sample = maps[:rows:4, ::4, ::4].astype("float32")
    statistics = {}
    for index, name in enumerate(FEATURES):
        pixels = sample[..., index]
        low, threshold, high = np.quantile(pixels, [0.005, 0.75, 0.995])
        if high <= low:
            high = low + 1
        statistics[name] = {
            "mean": float(pixels.mean(dtype="float64")),
            "std": float(pixels.std(dtype="float64")) or 1.0,
            "histogram_edges": np.linspace(low, high, 17).tolist(),
            "coverage_threshold": float(threshold),
        }
    return statistics


def build_cache(archive, manifest, output, workers=8):
    development = manifest[manifest.split != "test"].reset_index(drop=True)
    identity = sha256(archive)
    marker = output / "cache_source.txt"
    rgb_path = output / "development_rgb.npy"
    maps_path = output / "development_maps.npy"
    descriptor_path = output / "descriptors.npz"
    if marker.exists() and marker.read_text() == identity:
        return np.load(rgb_path, mmap_mode="r"), np.load(maps_path, mmap_mode="r"), dict(np.load(descriptor_path))

    rgb = read_split(archive, development.sample_id)
    np.save(rgb_path, rgb)
    maps = np.lib.format.open_memmap(
        maps_path, mode="w+", dtype="float32", shape=(len(rgb), 64, 64, len(FEATURES))
    )

    def compute(raw):
        normalized, individual, gabor = extract(raw, orientation=True)
        directions = gabor.mean(axis=0)
        coherence = directions.max(axis=0) / (directions.sum(axis=0) + 1e-6)
        return (
            np.stack([individual[name] for name in FEATURES], axis=-1),
            rgb_descriptor(normalized),
            extra_descriptors(normalized, gabor),
            float(coherence.mean()),
        )

    descriptors = {key: [] for key in ("RGB", *EXTRAS, "coherence")}
    print("Caching development maps and SVM descriptors", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rgb), 256):
            for row, (individual, baseline, extras, coherence) in enumerate(
                pool.map(compute, rgb[start:start + 256]), start
            ):
                maps[row] = individual
                descriptors["RGB"].append(baseline)
                descriptors["coherence"].append(coherence)
                for key in EXTRAS:
                    descriptors[key].append(extras[key])
            if start % 4096 == 0:
                print(f"Cached {start + 1:,}/{len(rgb):,} development tiles", flush=True)
    maps.flush()
    statistics = calculate_statistics(maps, int((development.split == "train").sum()))
    descriptors.update({name: [] for name in FEATURES})
    exploration = []
    print("Summarizing maps", flush=True)
    for begin in range(0, len(maps), 256):
        def describe(row):
            record = []
            vectors = {}
            for channel, name in enumerate(FEATURES):
                values = maps[row, ..., channel]
                stats = statistics[name]
                moments = summary(values)
                vectors[name] = np.concatenate([moments, histogram(values, stats["histogram_edges"])])
                if development.split.iat[row] == "train":
                    coverage = np.mean(values > stats["coverage_threshold"])
                    record.append((row, name, *moments, coverage))
            return vectors, record

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for vectors, record in pool.map(describe, range(begin, min(begin + 256, len(maps)))):
                for name, vector in vectors.items():
                    descriptors[name].append(vector)
                exploration.extend(record)
    table = pd.DataFrame.from_records(exploration, columns=["row", "feature", *SUMMARY_COLUMNS])
    table["directional_coherence"] = np.asarray(descriptors["coherence"])[table.row]
    table["original_class"] = development.original_class.to_numpy()[table.row]
    table["group"] = development.group.to_numpy()[table.row]
    table.to_csv(output / "training_feature_summaries.csv", index=False)
    packed = {key: np.asarray(value, dtype="float32") for key, value in descriptors.items()}
    np.savez(descriptor_path, **packed)
    marker.write_text(identity)
    return rgb, maps, packed


def describe_tile(raw, features, extras, statistics):
    rgb, maps, gabor = extract(raw, features, orientation="Gabor directions" in extras)
    baseline = rgb_descriptor(rgb)
    maps_desc = [
        np.concatenate([summary(maps[name]), histogram(maps[name], statistics[name]["histogram_edges"])])
        for name in features
    ]
    if extras:
        # Individual descriptors are timed independently of the unselected descriptors.
        additional = extra_descriptors(rgb, gabor, extras)
    else:
        additional = {}
    return np.concatenate([baseline, *maps_desc, *[additional[name] for name in extras]])
