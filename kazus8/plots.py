import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .cache import SUMMARY_COLUMNS
from .data import CLASS_GROUP, GROUPS
from .features import FEATURES


def save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def explore(root):
    output = root / "plots"
    output.mkdir(exist_ok=True)
    manifest = pd.read_csv(root / "split_manifest.csv")
    train = manifest[manifest.split == "train"]
    rgb = np.load(root / "development_rgb.npy", mmap_mode="r")
    maps = np.load(root / "development_maps.npy", mmap_mode="r")
    summaries = pd.read_csv(root / "training_feature_summaries.csv")
    classes = list(CLASS_GROUP)
    samples = train.groupby("original_class", sort=False).sample(n=2, random_state=42)
    samples = samples.assign(order=samples.original_class.map(classes.index)).sort_values("order")
    samples.to_csv(output / "feature_grid_sample_ids.csv", index=False)
    reference = maps[:len(train):16, ::4, ::4]
    scales = np.quantile(reference, [0.01, 0.99], axis=(0, 1, 2))
    fig, grid = plt.subplots(len(samples), 8, figsize=(14, 25), layout="constrained")
    for row, (tile, metadata) in enumerate(samples.iterrows()):
        axis = grid[row, 0]
        axis.imshow(rgb[tile])
        axis.set_ylabel(metadata.original_class, fontsize=6)
        for column, name in enumerate(FEATURES):
            axis = grid[row, column + 1]
            axis.imshow(maps[tile, ..., column], vmin=scales[0, column], vmax=scales[1, column], cmap="viridis")
            if row == 0:
                axis.set_title(name)
        for axis in grid[row]:
            axis.set(xticks=[], yticks=[])
    grid[0, 0].set_title("RGB")
    save(fig, output / "training_feature_grid.png")

    pair_names = (
        ("Pasture", "AnnualCrop"), ("River", "Highway"), ("Forest", "PermanentCrop"),
    )
    signals = summaries.pivot(index="row", columns="feature", values="mean").sort_index()
    standardized = StandardScaler().fit_transform(signals)
    fig, grid = plt.subplots(6, 8, figsize=(14, 8), layout="constrained")
    pairs = []
    for pair_index, (first, second) in enumerate(pair_names):
        left = train.index[train.original_class == first].to_numpy()
        right = train.index[train.original_class == second].to_numpy()
        nearest = NearestNeighbors(n_neighbors=1).fit(standardized[right])
        distance, match = nearest.kneighbors(standardized[left])
        match_index = int(distance.argmin())
        examples = (left[match_index], right[match[match_index, 0]])
        pairs.append({
            "class_a": first, "class_b": second,
            "tile_a": train.sample_id.loc[examples[0]], "tile_b": train.sample_id.loc[examples[1]],
            "standardized_distance": distance[match_index, 0],
        })
        for row, tile in zip(grid[2 * pair_index:2 * pair_index + 2], examples):
            row[0].imshow(rgb[tile])
            row[0].set_ylabel(train.original_class.loc[tile], fontsize=8)
            for column, panel in enumerate(row[1:]):
                panel.imshow(
                    maps[tile, ..., column], vmin=scales[0, column],
                    vmax=scales[1, column], cmap="viridis"
                )
            for panel in row:
                panel.set(xticks=[], yticks=[])
    for panel, name in zip(grid[0], ("RGB", *FEATURES)):
        panel.set_title(name)
    save(fig, output / "training_difficult_pairs.png")
    pd.DataFrame(pairs).to_csv(output / "training_difficult_pairs.csv", index=False)

    different_groups = list(GROUPS)
    for by, groups, filename in (
        ("group", list(range(3)), "group_summary_distributions.png"),
        ("original_class", classes, "original_class_distributions.png"),
    ):
        fig, grid = plt.subplots(7, 6, figsize=(22, 17), layout="constrained")
        for i, feature in enumerate(FEATURES):
            filtered = summaries[summaries.feature == feature]
            for j, metric in enumerate(SUMMARY_COLUMNS):
                axis = grid[i, j]
                groups_values = [filtered.loc[filtered[by] == name, metric] for name in groups]
                axis.boxplot(groups_values, showfliers=False)
                axis.set_xticks(
                    range(1, len(groups) + 1),
                    different_groups if by == "group" else classes,
                    rotation=65, fontsize=6,
                )
                if i == 0:
                    axis.set_title(metric)
                if j == 0:
                    axis.set_ylabel(feature)
        save(fig, output / filename)

    probes = pd.DataFrame({
        "group": train.group,
        "edge density": summaries[summaries.feature == "sobel"].set_index("row").above_threshold,
        "directional coherence": summaries[summaries.feature == "gabor"].set_index("row").directional_coherence,
        "texture variation": summaries[summaries.feature == "local_std"].set_index("row")["mean"],
        "vegetation coverage": summaries[summaries.feature == "exg"].set_index("row").above_threshold,
    })
    probes.groupby("group").median().to_csv(output / "signature_medians.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 4), layout="constrained")
    for axis, key in zip(axes, probes.columns[1:]):
        axis.boxplot([probes.loc[probes.group == group, key] for group in range(3)], showfliers=False)
        axis.set_title(key)
        axis.set_xticks([1, 2, 3], different_groups, rotation=35)
    save(fig, output / "signature_boxplots.png")

    wide = summaries.pivot(index="row", columns="feature", values="mean").join(probes.drop(columns="group"))
    correlation = wide.corr()
    correlation.to_csv(output / "feature_correlation.csv")
    fig, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    matrix = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(wide.columns)), wide.columns, rotation=60, ha="right")
    axis.set_yticks(range(len(wide.columns)), wide.columns)
    fig.colorbar(matrix, ax=axis, label="Pearson correlation")
    save(fig, output / "feature_correlations.png")

    fig, grid = plt.subplots(3, 7, figsize=(15, 6), layout="constrained")
    for group, group_name in enumerate(GROUPS):
        rows = train.index[train.group == group].to_numpy()
        total = np.zeros(maps.shape[1:], dtype="float64")
        for block in np.array_split(rows, 64):
            total += maps[block].sum(axis=0, dtype="float64")
        averaged = total / len(rows)
        for j, name in enumerate(FEATURES):
            axis = grid[group, j]
            axis.imshow(averaged[..., j], vmin=scales[0, j], vmax=scales[1, j], cmap="viridis")
            axis.set(xticks=[], yticks=[])
            if group == 0:
                axis.set_title(name)
            if j == 0:
                axis.set_ylabel(group_name)
    fig.suptitle("Training group averages across unaligned tiles")
    save(fig, output / "group_average_maps.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training-only EuroSAT feature exploration")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    explore(parser.parse_args().root)
