import argparse
import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .audit import read_json
from .data import GROUPS
from .models import build_model, keras
from .plots import save

RGB_COLOR = "#516682"
CNN_COLOR = "#007d70"
SVM_COLOR = "#8c4c22"


def draw_learning_curves(root, deep_runs, selected):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for run in deep_runs.itertuples():
        history = pd.read_csv(root / "runs" / run.run_id / "history.csv")
        featured = run.run_id == selected
        label = "RGB + six filters" if featured else "RGB only"
        color = CNN_COLOR if featured else RGB_COLOR
        for axis, metric, ylabel in zip(axes, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy")):
            epochs = history.epoch_index + 1
            axis.plot(epochs, history[metric], color=color, linestyle="--", alpha=0.65)
            axis.plot(epochs, history[f"val_{metric}"], color=color, label=label)
            best = history.loc[epochs == run.best_loss_epoch, f"val_{metric}"].iloc[0]
            axis.scatter(run.best_loss_epoch, best, color=color, zorder=3)
            axis.set(xlabel="Epoch", ylabel=ylabel, xticks=range(1, len(epochs) + 1, 3))
            axis.grid(axis="y", alpha=0.2)
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(loc="lower right")
    fig.suptitle("Deep CNN learning curves", fontweight="bold")
    fig.supxlabel("Dashed = training · Solid = validation · Dot = checkpoint selected by validation loss")
    save(fig, root / "plots" / "deep_cnn_learning_curves.png")


def draw_svm_features(root, svm):
    descriptions = {
        "E00": "RGB only", "E01": "Excess Green", "E02": "Sobel magnitude",
        "E03": "Local standard deviation", "E04": "Averaged Gabor energy", "E05": "Saturation",
        "E06": "Green–red difference", "E07": "Local entropy", "E08": "ExG + Sobel + local std.",
        "E09": "ExG + Sobel + local std. + Gabor", "E10": "All seven filters",
        "E11": "ExG + local entropy", "E12-without-local_std": "All filters except local std.",
        "E12-without-exg": "All filters except Excess Green",
        "E12-without-gabor": "All filters except averaged Gabor",
        "E12-without-green_red": "All filters except green–red difference",
        "E12-without-sobel": "All filters except Sobel",
        "SVM-combined": "LBP + directional Gabor statistics",
        "Gabor directions": "Directional Gabor statistics",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 9.5), layout="constrained", sharex=True)
    for axis, phase, title in zip(
        axes, ("screen", "confirmation"), ("Screening · 6,000 training tiles", "Confirmation · 18,900 training tiles")
    ):
        rows = svm[svm.phase == phase].sort_values("macro_f1")
        baseline = rows.loc[rows.experiment == "E00", "macro_f1"].item()
        positions = np.arange(len(rows))
        axis.axvline(baseline, color=RGB_COLOR, linestyle="--", alpha=0.7)
        axis.scatter(rows.macro_f1, positions, color=SVM_COLOR, s=24)
        for y, row in enumerate(rows.itertuples()):
            axis.annotate(f"{row.macro_f1:.3f}", (row.macro_f1, y), xytext=(6, 0),
                          textcoords="offset points", va="center", fontsize=8)
        labels = [descriptions.get(name, name.replace("E12-without-", "All filters except ")) for name in rows.experiment]
        axis.set(yticks=positions, yticklabels=labels, xlim=(0.80, 0.928),
                 ylim=(-0.65, len(rows) - 0.35), title=title, xlabel="Validation macro F1")
        axis.tick_params(axis="y", labelsize=8, length=0)
        axis.grid(axis="x", alpha=0.2)
    fig.suptitle("RBF SVM feature comparison", fontweight="bold")
    fig.supxlabel("Labels show additions to RGB descriptors. The dashed line marks each phase’s RGB baseline.")
    save(fig, root / "plots" / "svm_feature_comparison.png")


def draw_model_validation(root, deep_runs, svm, selected, svm_winner):
    rows = [
        deep_runs.loc[deep_runs.experiment == "E00"].iloc[0],
        deep_runs.loc[deep_runs.run_id == selected].iloc[0],
        svm.loc[(svm.phase == "confirmation") & (svm.experiment == "E00")].iloc[0],
        svm.loc[(svm.phase == "confirmation") & (svm.experiment == svm_winner)].iloc[0],
    ]
    labels = ["Deep CNN · RGB only", "Deep CNN · RGB + six filters",
              "RBF SVM · RGB descriptors", "RBF SVM · RGB + LBP + directional Gabor"]
    colors = [RGB_COLOR, CNN_COLOR, RGB_COLOR, SVM_COLOR]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained", sharey=True)
    for axis, metric, label in zip(axes, ("macro_f1", "accuracy"), ("Macro F1", "Accuracy")):
        for y, (row, color) in enumerate(zip(rows, colors)):
            value = row[metric]
            axis.scatter(value, y, color=color, s=55, zorder=3)
            axis.annotate(f"{value:.4f}", (value, y), xytext=(7, 0), textcoords="offset points",
                          va="center", fontsize=9)
        axis.set(title=label, xlim=(0.80, 0.995), ylim=(3.55, -0.55), yticks=range(len(rows)))
        axis.grid(axis="x", alpha=0.2)
    axes[0].set_yticklabels(labels)
    fig.suptitle("Deep CNN and RBF SVM on the same 4,050 validation tiles", fontweight="bold")
    save(fig, root / "plots" / "cnn_svm_validation_comparison.png")

    results = [
        read_json(root / "runs" / selected / "metrics.json"),
        read_json(root / "runs" / f"svm-confirmation-{svm_winner}" / "metrics.json"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for axis, result, title in zip(axes, results, ("Deep CNN · RGB + six filters", "RBF SVM · RGB + LBP + directional Gabor")):
        matrix = np.asarray(result["confusion_matrix"])
        recall = matrix / matrix.sum(axis=1, keepdims=True)
        image = axis.imshow(recall, cmap="Blues", vmin=0, vmax=1)
        axis.set(xticks=range(3), yticks=range(3), xticklabels=GROUPS, yticklabels=GROUPS,
                 xlabel="Predicted group", ylabel="Labeled group", title=title)
        for (row, column), value in np.ndenumerate(matrix):
            axis.text(column, row, f"{value:,}\n{recall[row, column]:.1%}", ha="center", va="center",
                      color="white" if recall[row, column] > 0.55 else "#142435")
    fig.colorbar(image, ax=axes, format=PercentFormatter(1), label="Share of labeled group")
    fig.suptitle("Validation confusion matrices · 4,050 tiles per model", fontweight="bold")
    save(fig, root / "plots" / "cnn_svm_validation_confusion.png")


def draw_deep_cnn_diagram(root):
    model = keras.models.load_model(root / "export/model.keras", compile=False)
    layers = keras.layers
    inputs = model.layers[0]
    channels = inputs.output.shape[-1]
    nodes = [("Input", f"RGB + {channels - 3} filters", inputs.output.shape[1:])]
    block = []
    for layer in model.layers[1:]:
        if isinstance(layer, layers.GlobalAveragePooling2D):
            nodes.append(("Global average", "Pool across height\nand width", layer.output.shape[1:]))
        elif isinstance(layer, layers.Dense):
            activation = layer.activation.__name__
            name, activation_label = (
                ("Class probabilities", "Softmax") if activation == "softmax" else ("Dense", "ReLU")
            )
            nodes.append((name, activation_label, layer.output.shape[1:]))
        else:
            block.append(layer)
            if isinstance(layer, layers.MaxPooling2D):
                convolution = [part for part in block if isinstance(part, layers.Conv2D)]
                kernel = "×".join(map(str, convolution[0].kernel_size))
                pool = "×".join(map(str, layer.pool_size))
                nodes.append((f"{convolution[0].filters} filters",
                              f"{len(convolution)} × [{kernel} conv\n→ BatchNorm → ReLU]\n{pool} max pooling",
                              layer.output.shape[1:]))
                block.clear()
    draw_architecture_flow(
        root / "plots/deep_cnn_architecture.png",
        f"Selected deep CNN · {model.count_params():,} parameters", nodes,
    )


def draw_architecture_flow(path, heading, nodes, caption="Natural · Agricultural · Urbanised"):
    fig, axis = plt.subplots(figsize=(max(11, 2.45 * len(nodes)), 3.5), layout="constrained")
    axis.set(xlim=(-0.5, len(nodes) - 0.5), ylim=(0, 1))
    axis.set_axis_off()
    for index, (title, body, shape) in enumerate(nodes):
        axis.add_patch(plt.Rectangle((index - 0.43, 0.17), 0.86, 0.68,
                                     facecolor="#e8f4f2", edgecolor=CNN_COLOR, linewidth=1.2))
        axis.text(index, 0.74, title, ha="center", va="center", fontweight="bold")
        axis.text(index, 0.52, body, ha="center", va="center", fontsize=9, linespacing=1.45)
        axis.text(index, 0.27, " × ".join(map(str, shape)), ha="center", va="center", color=CNN_COLOR)
        if index:
            axis.annotate("", (index - 0.45, 0.51), (index - 0.55, 0.51),
                          arrowprops={"arrowstyle": "->", "color": "#36576b", "shrinkA": 0, "shrinkB": 0})
    fig.suptitle(heading, fontweight="bold")
    fig.supxlabel(caption, fontsize=11)
    save(fig, path)


def draw_transfer_architectures(root, log):
    layers = keras.layers
    treatments = log[(log.phase == "transfer") & (log.experiment != "E00")].set_index("architecture")
    yolo = keras.models.load_model(root / "runs" / treatments.loc["yolo", "run_id"] / "model.keras", compile=False)
    yolo_layers = yolo.layers
    input_shape = yolo.input_shape[1:]
    yolo_nodes = [("Tile input", f"RGB + {input_shape[-1] - 3} filters", input_shape)]
    for index, layer in enumerate(yolo_layers):
        if isinstance(layer, layers.Concatenate):
            fused = yolo_layers[index + 1]
            yolo_nodes.append((
                f"{fused.filters}-channel stage",
                "Stride-2 conv, BN, SiLU\nTwo 1×1 branches\n3×3 residual on one branch\nConcatenate, then 1×1 conv",
                fused.output.shape[1:],
            ))
    yolo_nodes.extend([
        ("Global average", "Pool across height\nand width", yolo_layers[-2].output.shape[1:]),
        ("Class probabilities", "Dense + softmax", yolo.output_shape[1:]),
    ])
    draw_architecture_flow(
        root / "plots/yolo_cnn_architecture.png",
        f"YOLO-inspired CNN classifier · {yolo.count_params():,} parameters", yolo_nodes,
    )

    vit = keras.models.load_model(root / "runs" / treatments.loc["vit", "run_id"] / "model.keras", compile=False)
    projection = next(layer for layer in vit.layers if isinstance(layer, layers.Conv2D))
    tokens = next(layer for layer in vit.layers if isinstance(layer, layers.Reshape)).output.shape[1:]
    attention = [layer for layer in vit.layers if isinstance(layer, layers.MultiHeadAttention)]
    settings = attention[0].get_config()
    hidden = next(layer.units for layer in vit.layers
                  if isinstance(layer, layers.Dense) and layer.activation.__name__ == "gelu")
    vit_nodes = [
        ("Tile input", f"RGB + {vit.input_shape[-1] - 3} filters", vit.input_shape[1:]),
        ("Patch projection", f"{projection.kernel_size[0]}×{projection.kernel_size[1]} stride-8 conv\n"
         "Flatten the spatial grid", tokens),
        ("Position embedding", "Add learned position\nto each token", tokens),
        (f"{len(attention)} transformer blocks",
         f"LayerNorm + self-attention\n{settings['num_heads']} heads × {settings['key_dim']} dimensions\n"
         f"LayerNorm + GELU MLP ({hidden} → {tokens[-1]})\nTwo residual paths", tokens),
        ("Token average", "LayerNorm, then\nmean across tokens", vit.layers[-2].output.shape[1:]),
        ("Class probabilities", "Dense + softmax", vit.output_shape[1:]),
    ]
    draw_architecture_flow(
        root / "plots/vit_architecture.png",
        f"Miniature vision transformer · {vit.count_params():,} parameters", vit_nodes,
    )


def draw_svm_architecture(root, experiment):
    import joblib

    pipeline = joblib.load(root / "runs" / f"svm-confirmation-{experiment}" / "model.joblib")
    scaler, svm = pipeline.steps[0][1], pipeline.steps[-1][1]
    metrics = read_json(root / "runs" / f"svm-confirmation-{experiment}" / "metrics.json")
    nodes = [
        ("Tile input", "Red, green, blue", (64, 64, 3)),
        ("Feature descriptors", "RGB stats + histograms\nLocal binary patterns\nDirectional Gabor stats",
         (f"{scaler.n_features_in_} features",)),
        ("Standard scaling", "Center and scale using\ntraining-set statistics", (f"{svm.n_features_in_} features",)),
        ("RBF SVM", f"C = {svm.C:g} · gamma = {svm.gamma}\nPairwise class voting",
         (f"{sum(svm.n_support_):,} support vectors",)),
        ("Predicted group", "One class label per tile", (f"{len(svm.classes_)} possible groups",)),
    ]
    draw_architecture_flow(
        root / "plots/svm_architecture.png",
        f"Selected RBF SVM pipeline · {metrics['training_examples']:,} training tiles", nodes,
    )


def draw_architecture_details(root, log):
    draw_deep_cnn_diagram(root)
    draw_transfer_architectures(root, log)
    draw_svm_architecture(root, read_json(root / "svm_selection.json")["selected"])


def draw_model_details(root, log):
    selected = read_json(root / "locked_final.json")["run_id"]
    svm_winner = read_json(root / "svm_selection.json")["selected"]
    deep_runs = log[(log.architecture == "deep") & (log.phase == "transfer")]
    svm = log[log.model == "SVM"]
    draw_learning_curves(root, deep_runs, selected)
    draw_svm_features(root, svm)
    draw_model_validation(root, deep_runs, svm, selected, svm_winner)
    draw_deep_cnn_diagram(root)


def draw_validation(root, table):
    for phase, valid in table.groupby("phase"):
        fig, axis = plt.subplots(figsize=(12, 4), layout="constrained")
        if phase == "confirmation":
            valid = table[(table.phase == "confirmation") | (
                (table.phase == "screen") & (table.model == "CNN")
                & table.experiment.isin(valid[valid.model == "CNN"].experiment)
            )]
        shown = valid.assign(series=valid.architecture.fillna(valid.model))
        reference = shown.groupby(["experiment", "series"]).macro_f1.agg(["mean", "std"]).reset_index()
        for sequence, group in reference.groupby("series"):
            error = group["std"].fillna(0) if phase in ("confirmation", "augmented") else None
            axis.errorbar(group.experiment, group["mean"], yerr=error, marker="o", capsize=3, label=sequence)
        axis.set_ylabel("Validation macro F1")
        axis.set_title(phase.capitalize() + " experiments")
        axis.tick_params(axis="x", labelrotation=60 if len(reference) > 10 else 0)
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
        save(fig, root / "plots" / f"validation_{phase}.png")


def draw_architectures(root, lock):
    diagram_dir = root / "plots"
    for architecture in ("small", "deep", "yolo", "vit"):
        model = build_model(architecture, 3, compile_for_training=False)
        keras.utils.plot_model(
            model, to_file=diagram_dir / f"architecture_{architecture}.png",
            show_shapes=True, show_layer_names=False,
        )
    final = keras.models.load_model(root / "export" / "model.keras", compile=False)
    keras.utils.plot_model(
        final, to_file=diagram_dir / "architecture_final.png",
        show_shapes=True, show_layer_activations=True, show_layer_names=True,
    )
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        final.summary(line_length=120, print_fn=print)
    (diagram_dir / "architecture_final_summary.txt").write_text(text.getvalue(), encoding="utf-8")
    fig, axis = plt.subplots(figsize=(12, 2), layout="constrained")
    axis.set_axis_off()
    steps = [
        "Natural-color\nsatellite image", "Split into\n64×64 RGB tiles",
        "Fixed preprocessing\nfrom JSON", f"Trained {lock['architecture']} CNN\n3 probabilities per tile",
        "Class overlay\nand group shares",
    ]
    for i, step in enumerate(steps):
        x = (i + 0.5) / len(steps)
        axis.text(
            x, 0.5, step, ha="center", va="center", fontsize=11,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#e6f4f3", "edgecolor": "#418e84"},
        )
        if i < len(steps) - 1:
            axis.annotate("", (x + 0.115, 0.5), (x + 0.080, 0.5), arrowprops={"arrowstyle": "->"})
    save(fig, diagram_dir / "application_data_flow.png")


def draw_audit(root):
    for part, source in (
        ("eurosat", root / "audit/eurosat_metrics.json"), ("bulgaria", root / "bulgaria/metrics.json")
    ):
        result = read_json(source)
        matrix = np.asarray(result["confusion_matrix"])
        fig, axis = plt.subplots(figsize=(5, 4), layout="constrained")
        image = axis.imshow(matrix, cmap="Blues")
        groups = ["Natural", "Agricultural", "Urbanised"]
        axis.set(xticks=range(3), yticks=range(3), xticklabels=groups, yticklabels=groups,
                 xlabel="Predicted group", ylabel="Labeled group")
        for (row, column), value in np.ndenumerate(matrix):
            axis.text(column, row, value, ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black")
        fig.colorbar(image, ax=axis)
        save(fig, root / "plots" / f"confusion_{part}.png")


def main(root, models_only=False):
    log = pd.read_csv(root / "experiment_log.csv")
    if models_only:
        draw_model_details(root, log)
        return
    draw_validation(root, log)
    lock = root / "locked_final.json"
    if lock.exists() and (root / "export/model.keras").exists():
        draw_architectures(root, read_json(lock))
    if (root / "audit/eurosat_metrics.json").exists():
        draw_audit(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate validation and evaluation charts and diagrams")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--models-only", action="store_true", help="Generate the deep CNN and SVM figures")
    group.add_argument("--architectures-only", action="store_true", help="Draw the four fitted model architectures")
    args = parser.parse_args()
    if args.architectures_only:
        draw_architecture_details(args.root, pd.read_csv(args.root / "experiment_log.csv"))
    else:
        main(args.root, args.models_only)
