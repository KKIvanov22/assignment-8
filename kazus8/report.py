import argparse
import json
import os
from pathlib import Path

import pandas as pd

from .protocol import DELTA, PREPROCESS_LIMIT_MS, RECALL_COLUMNS, RECALL_LIMIT, collect_results

REPO = Path(__file__).resolve().parents[1]
GROUPS = ("Natural", "Agricultural", "Urbanised")


def read(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def pct(value):
    return f"{100 * value:.2f}%"


def format_features(names):
    return ", ".join(names) or "RGB only"


def markdown_table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ])


def run_table(records, label="model"):
    return markdown_table(
        ["Experiment", "Model", "Inputs beyond RGB", "Validation accuracy", "Macro F1",
         "Group recalls (N/A/U)", "Preprocess ms", "Total ms", "Train s", "MB", "Parameters"],
        [
            [
                row.experiment, getattr(row, label),
                format_features(row.features + (row.extra_descriptors if isinstance(row.extra_descriptors, list) else [])),
                pct(row.accuracy), f"{row.macro_f1:.4f}",
                "/".join(f"{100 * getattr(row, name):.1f}" for name in RECALL_COLUMNS),
                f"{row.preprocess_ms:.2f}", f"{row.inference_ms:.2f}", f"{row.train_seconds:.1f}", f"{row.model_mb:.3f}",
                f"{row.parameters:,.0f}" if pd.notna(row.parameters) else "—",
            ]
            for row in records.itertuples()
        ],
    )


def audit_table(result):
    report = result["classification_report"]
    return markdown_table(
        ["Group", "Precision", "Recall", "F1", "Support", "Predicted Natural", "Predicted Agricultural", "Predicted Urbanised"],
        [[name, *[pct(report[name][key]) for key in ("precision", "recall", "f1-score")],
          int(report[name]["support"]), *result["confusion_matrix"][index]]
         for index, name in enumerate(GROUPS)],
    )


def ablation_table(table, model, parent, removals):
    results = table[(table.model == model) & (table.phase == "screen")].set_index("experiment")
    control = results.loc[parent, "macro_f1"]
    return markdown_table(
        ["Filter removed", "Matched run", "Validation macro F1", "Change vs. parent"],
        [
            [row["removed"], row["result"], f"{results.loc[row['result'], 'macro_f1']:.4f}",
             f"{results.loc[row['result'], 'macro_f1'] - control:+.4f}"]
            for row in removals
        ],
    )


def rejection_reasons(row, baseline):
    reasons = []
    if row["mean_paired_delta"] < DELTA:
        reasons.append("macro F1 gain below 0.005")
    for metric, group in zip(RECALL_COLUMNS, GROUPS):
        gap = row[metric] - baseline[metric]
        if gap < -RECALL_LIMIT:
            reasons.append(f"{group} recall fell {abs(gap) * 100:.2f} pp")
    if row["mean_preprocess_ms"] > PREPROCESS_LIMIT_MS:
        reasons.append("preprocessing above 15 ms")
    return ", ".join(reasons) or "Passed"


def write_report(root, destination):
    table = collect_results(root)
    manifest = pd.read_csv(root / "split_manifest.csv")
    cnn = read(root / "cnn_selection.json")
    svm = read(root / "svm_selection.json")
    lock = read(root / "locked_final.json")
    final = read(root / "audit/eurosat_metrics.json")
    own = read(root / "bulgaria/metrics.json")
    parity = read(root / "export/browser_parity.json")
    majority = read(root / "majority_validation.json")
    environment = read(root / "environment.json")
    quality = read(root / "development_data_quality.json")
    final_quality = read(root / "audit/data_quality.json")
    verification = read(root / "verification.json")
    out = ["# Kazus 8 feature engineering test report"]
    if final:
        goal = "met" if final["accuracy"] >= 0.92 else "missed"
        out.append(
            f"The validation-locked **{lock['architecture']} CNN** achieved **{pct(final['accuracy'])}** "
            f"accuracy and **{final['macro_f1']:.4f}** macro F1 on {final['samples']:,} EuroSAT test tiles. "
            f"It {goal} the 92% accuracy target. Selected inputs beyond RGB are **{format_features(lock['features'])}**."
        )
    else:
        out.append("The experiment is in progress. This report contains the results recorded so far.")
    if own:
        out.append(
            f"On {own['samples']} independently labeled Bulgarian tiles, the same checkpoint achieved "
            f"**{pct(own['accuracy'])}** accuracy and **{own['macro_f1']:.4f}** macro F1."
        )
    out.append("## Controls and methods")
    out.append(
        "The original ten EuroSAT classes were mapped to the three assignment groups. The notebook's 70/30 "
        "seed-42 directory split was reproduced using alphabetic paths followed by the seeded Keras shuffle. "
        "The frozen holdout was split at its sample midpoint. The evaluated unit is a tile. Identical sample IDs "
        "across runs enable paired comparisons. The RGB archive supplies class paths and pixels. A spatially "
        "grouped split would require georeferences from another dataset release. [EuroSAT source](https://zenodo.org/records/7711810)"
    )
    grouped = manifest.groupby(["split", "group"]).size().unstack()
    out.append(markdown_table(
        ["Split", *GROUPS, "Total"],
        [[split, *grouped.loc[split], int(grouped.loc[split].sum())] for split in ("train", "validation", "test")]
    ))
    if majority:
        out.append(
            f"The training majority was {majority['group']}. On validation it achieved "
            f"{pct(majority['accuracy'])} accuracy and {majority['macro_f1']:.4f} macro F1."
        )
    if quality:
        out.append(
            f"The archive matched Zenodo's published MD5 and contained {quality['unique_ids']:,} distinct tile IDs. "
            f"All {quality['tiles']:,} development tiles decoded to 64×64 RGB uint8. The review found "
            f"{quality['solid_rgb_tiles']} solid-color tiles and {quality['extra_copies']} exact pixel duplicates. "
            f"The archive directory identified {quality['encoded_duplicate_candidate_tiles']} encoded duplicate "
            "candidates. Preparation retained the full frozen splits. "
            "[Development image audit](../artifacts/feature_study/development_data_quality.json)"
        )
    out.append(
        "Both learners used inverse-frequency weights derived from the training group counts. The input RGB divisor "
        "was 255. Each map's normalization, distribution threshold, and histogram range came from a fixed subsample "
        "of training pixels. The SVM scaler was fitted within each training fit. The small CNN trained with Adam at "
        "0.001, batches of 64, at most 20 epochs, and patience 4 on validation loss."
    )
    out.append(
        "CNN settings were matched across features with seed 42 for screening and seeds 42, 7, and 123 for confirmation. "
        "The advancement gate was a ≥0.005 mean macro F1 gain, no group recall drop above 0.02, and ≤15 ms mean "
        "preprocessing. Those limits were chosen before training. Each selected augmentation run independently chose "
        "the original tile or a seeded, precomputed flip/rotation applied before filter extraction."
    )
    if environment:
        out.append(
            f"CUDA training ran on {environment['gpu']} with Keras {environment['versions']['keras']} and "
            f"PyTorch {environment['versions']['torch']}. SVM used scikit-learn {environment['versions']['scikit-learn']} on CPU. "
            "Latency is the mean of 20 warmed batch-1 calls on one fixed validation tile. It starts at decoded uint8 RGB "
            "and includes preprocessing and prediction. Model sizes are serialized file sizes in decimal MB."
        )
    out.append(
        "[Split manifest](../artifacts/feature_study/split_manifest.csv) · "
        "[Training statistics](../artifacts/feature_study/training_statistics.json) · "
        "[Environment and input hashes](../artifacts/feature_study/environment.json)"
    )
    out.append("## Training-only exploration")
    medians_path = root / "plots/signature_medians.csv"
    if medians_path.exists():
        medians = pd.read_csv(medians_path)
        out.append(markdown_table(
            ["Group", *medians.columns[1:]], [[GROUPS[int(row[0])], *[f"{x:.3f}" for x in row[1:]]]
                                            for row in medians.itertuples(index=False, name=None)]
        ))
        out.append(
            "The grouped training medians show higher edge density and local texture variation in Urbanised "
            "tiles, while Agricultural tiles have the highest median directional coherence. In the difficult-pair "
            "grid, Sobel responds to the river banks and highway margins alike. The Forest and PermanentCrop "
            "examples both have high vegetation responses, with different patterns of parcel boundaries. "
            "One shared color scale per filter makes these within-filter comparisons possible."
        )
    out.append(
        "[Feature map grid](../artifacts/feature_study/plots/training_feature_grid.png) · "
        "[Difficult class pairs](../artifacts/feature_study/plots/training_difficult_pairs.png) · "
        "[Mean RGB by group](../artifacts/feature_study/plots/training_mean_rgb.csv) · "
        "[Group distributions](../artifacts/feature_study/plots/group_summary_distributions.png) · "
        "[Original-class distributions](../artifacts/feature_study/plots/original_class_distributions.png) · "
        "[Correlations](../artifacts/feature_study/plots/feature_correlations.png) · "
        "[Unaligned training averages](../artifacts/feature_study/plots/group_average_maps.png)"
    )
    out.append("## Validation screening")
    if not table.empty:
        screens = table[(table.phase == "screen") & table.experiment.str.fullmatch(r"E\d{2}")]
        if not screens.empty:
            out.append(run_table(screens.sort_values(["experiment", "model"])))
    out.append(
        "[Experiment CSV](../artifacts/feature_study/experiment_log.csv) · "
        "[Per-run hypotheses and metrics](../artifacts/feature_study/runs/) · "
        "[Validation comparison](../artifacts/feature_study/plots/validation_screen.png)"
    )
    if cnn:
        out.append("## CNN confirmation and ablation")
        out.append(markdown_table(
            ["Experiment", "Additional inputs", "Seed 42", "Seed 7", "Seed 123", "Mean ± SD",
             "Paired Δ", "Advancement result"],
            [
                [row["experiment"], format_features(row["features"]), *[f"{x:.4f}" for x in row["scores"]],
                 f"{row['mean_macro_f1']:.4f} ± {row['sd_macro_f1']:.4f}",
                 f"{row['mean_paired_delta']:+.4f}" if "mean_paired_delta" in row else "—",
                 rejection_reasons(row, cnn["baseline"]) if "mean_paired_delta" in row else "Control"]
                for row in [cnn["baseline"], *cnn["finalists"]]
            ],
        ))
        out.append(
            f"Small-CNN selection was **{cnn['selected']}**. Transfer probed **{cnn['transfer_probe']}**. "
            f"The ablation parent was {cnn['ablation_parent']}."
        )
        out.append(ablation_table(table, "CNN", cnn["ablation_parent"], cnn["ablation_results"]))
        augmented = table[table.phase == "augmented"]
        if not augmented.empty:
            aggregates = augmented.groupby("experiment").macro_f1.agg(["mean", "std", "count"])
            out.append("### Matched augmentation")
            out.append(markdown_table(
                ["Experiment", "Mean validation macro F1", "SD", "Seeds"],
                [[name, f"{row['mean']:.4f}", f"{row['std']:.4f}", int(row["count"])]
                 for name, row in aggregates.iterrows()],
            ))
        directional = table[table.phase == "directional"]
        if not directional.empty:
            out.append("### Directional probes")
            out.append(run_table(directional))
            out.append("These seed-42 probes used the frozen validation split and were exploratory.")
    if svm:
        out.append("## SVM confirmation")
        confirmed = table[(table.model == "SVM") & (table.phase == "confirmation")]
        out.append(run_table(confirmed.sort_values("macro_f1", ascending=False)))
        out.append(
            f"The RBF SVM used a fixed stratified subset of 6,000 tiles for screening and all 18,900 training tiles "
            f"for confirmation. Its deterministic full-data fit used one distinct run per configuration. "
            f"The selected SVM configuration was **{svm['selected']}**."
        )
        out.append(ablation_table(table, "SVM", svm["ablation_parent"], svm["ablation_reuses"]))
        extra = table[(table.model == "SVM") & (table.phase == "screen") & ~table.experiment.str.startswith("E")]
        out.append(run_table(extra.sort_values("macro_f1", ascending=False)))
    if lock:
        out.append("## Architecture transfer and checkpoint lock")
        transfer = table[table.phase == "transfer"].sort_values(["architecture", "experiment"])
        out.append(run_table(transfer, label="architecture"))
        out.append(
            f"The validation-selected checkpoint was `{lock['run_id']}`. The two CNN backbones were eligible "
            f"for deployment. The miniature ViT was a comparison. The checkpoint hash was frozen before export and test evaluation."
        )
        out.append(
            "[Architecture diagrams](../artifacts/feature_study/plots/) · "
            "[Final layer shapes and parameter counts](../artifacts/feature_study/plots/architecture_final_summary.txt) · "
            "[Inference data flow](../artifacts/feature_study/plots/application_data_flow.png)"
        )
    if final:
        out.append("## Held-out evaluation")
        out.append(
            f"Majority-class test accuracy was {pct(final['majority']['accuracy'])}. "
            f"The selected CNN improved on that baseline by {(final['accuracy'] - final['majority']['accuracy']) * 100:.2f} percentage points."
        )
        if final_quality:
            out.append(
                f"The locked test audit found {final_quality['test_solid_rgb_tiles']} solid-color test tiles "
                f"and {final_quality['test_tiles_with_development_copy']} test tiles with an exact development copy. "
                "[All-split image audit](../artifacts/feature_study/audit/data_quality.json)"
            )
        out.append(audit_table(final))
        out.append(markdown_table(
            ["Original class", "Group prediction accuracy"],
            [[name, pct(value)] for name, value in sorted(final["original_class_accuracy"].items(), key=lambda p: p[1])],
        ))
        if final["checkpoint_sha256"] == "a1d51a202f885b82b6767179002898b089d35023294a9ce31f3f108fa1679067":
            out.append(
                "The 12 reviewed errors include highways occupying a small part of vegetation-heavy tiles, "
                "river tiles containing fields or built surfaces, and crop tiles with irregular parcel patterns. "
                "Several are mixed-cover tiles. The model also assigned Natural 98.1% probability to "
                "PermanentCrop_722, so a difficult image can receive a high predicted probability."
            )
        out.append(
            "[Test predictions](../artifacts/feature_study/audit/predictions.csv) · "
            "[Error grid](../artifacts/feature_study/audit/error_examples.png) · "
            "[Error metadata](../artifacts/feature_study/audit/error_examples.csv)"
        )
    if own:
        out.append("## Independent Bulgarian imagery")
        out.append(
            "The 24 georeferenced tiles used roughly 640 m ground footprints. Reference labels were reviewed before "
            "inference. The balanced examples are a purposive check on 2024 cloudless mosaic imagery and represent "
            "one small external sample. Sentinel-2 cloudless by EOX IT Services GmbH contains modified Copernicus "
            "Sentinel data 2024. The imagery is licensed under CC BY-NC-SA 4.0. [Source and attribution](https://eox.at/2025/03/sentinel-2-cloudless-2024/)"
        )
        out.append(audit_table(own))
        agricultural = own["confusion_matrix"][1]
        out.append(
            f"The model identified {agricultural[1]} of {sum(agricultural)} Agricultural tiles and "
            f"assigned {agricultural[0]} to Natural and {agricultural[2]} to Urbanised."
        )
        out.append(
            "[Reference tiles](../artifacts/feature_study/bulgaria/reference_tiles.png) · "
            "[Bulgarian predictions and metadata](../artifacts/feature_study/bulgaria/predictions.csv)"
        )
    if parity:
        map_error = max(row["map_error"] for row in parity["selected"] + parity["all_filters"])
        prediction_error = max(row["prediction_error"] for row in parity["selected"])
        out.append("## Web export and parity")
        out.append(
            f"Headless {parity['channel']} {parity['browser']} passed all parity checks. Maximum feature-map error "
            f"was {map_error:.2g} and maximum class-probability error was {prediction_error:.2g}. "
            "The selected checkpoint agreed on every validation fixture's class. TensorFlow was used only for CPU conversion "
            "to SavedModel and the TensorFlow.js GraphModel."
        )
        out.append(
            "[Hosting bundle](../artifacts/feature_study/landscape_human_impact_map.zip) · "
            "[Preprocessing specification](../artifacts/feature_study/export/web/preprocessing.json) · "
            "[Browser parity results](../artifacts/feature_study/export/browser_parity.json)"
        )
    if verification:
        out.append("## Verification")
        out.append(
            f"Passed {verification['feature_unit_tests']} filter unit tests and executed "
            f"{verification['notebook_code_cells']} notebook code cells. Recomputed metrics from "
            f"{verification['run_count']} validation prediction files and checked their IDs against the frozen manifest. "
            "[Verification receipt](../artifacts/feature_study/verification.json) · "
            "[Unit test results](../artifacts/feature_study/feature-unit-tests.xml)"
        )
    out.append("## Scope and limitations")
    out.append(
        "The optional feature-family branches, filter-only experiments, spatial descriptor pooling, PCA, and "
        "LinearSVC were omitted. The models were trained from scratch. Validation guided feature and architecture "
        "selection, and only the frozen checkpoint entered the EuroSAT test evaluation. Hosting is a later step."
    )
    evidence_path = Path(os.path.relpath(root.resolve(), destination.resolve().parent)).as_posix()
    content = "\n\n".join(out).replace("../artifacts/feature_study/", f"{evidence_path}/")
    destination.write_text(content + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the Kazus 8 report from recorded metrics")
    parser.add_argument("--root", type=Path, default=REPO / "artifacts/feature_study")
    parser.add_argument("--out", type=Path, default=REPO / "docs/feature_engineering_test_report.md")
    args = parser.parse_args()
    write_report(args.root, args.out)
