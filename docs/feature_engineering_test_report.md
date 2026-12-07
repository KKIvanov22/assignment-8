# Kazus 8 feature engineering test report

The validation-locked **deep CNN** achieved **95.85%** accuracy and **0.9542** macro F1 on 4,050 EuroSAT test tiles. It met the 92% accuracy target. Selected inputs beyond RGB are **exg, sobel, local_std, saturation, green_red, entropy**.

On 24 independently labeled Bulgarian tiles, the same checkpoint achieved **75.00%** accuracy and **0.7219** macro F1.

## Controls and methods

The original ten EuroSAT classes were mapped to the three assignment groups. The notebook's 70/30 seed-42 directory split was reproduced using alphabetic paths followed by the seeded Keras shuffle. The frozen holdout was split at its sample midpoint. The evaluated unit is a tile. Identical sample IDs across runs enable paired comparisons. The RGB archive supplies class paths and pixels. A spatially grouped split would require georeferences from another dataset release. [EuroSAT source](https://zenodo.org/records/7711810)

| Split | Natural | Agricultural | Urbanised | Total |
| --- | --- | --- | --- | --- |
| train | 9424 | 3844 | 5632 | 18900 |
| validation | 2031 | 835 | 1184 | 4050 |
| test | 2045 | 821 | 1184 | 4050 |

The training majority was Natural. On validation it achieved 50.15% accuracy and 0.2227 macro F1.

The archive matched Zenodo's published MD5 and contained 27,000 distinct tile IDs. All 22,950 development tiles decoded to 64×64 RGB uint8. The review found 0 solid-color tiles and 0 exact pixel duplicates. The archive directory identified 0 encoded duplicate candidates. Preparation retained the full frozen splits. [Development image audit](study_results/development_data_quality.json)

Both learners used inverse-frequency weights derived from the training group counts. The input RGB divisor was 255. Each map's normalization, distribution threshold, and histogram range came from a fixed subsample of training pixels. The SVM scaler was fitted within each training fit. The small CNN trained with Adam at 0.001, batches of 64, at most 20 epochs, and patience 4 on validation loss.

CNN settings were matched across features with seed 42 for screening and seeds 42, 7, and 123 for confirmation. The advancement gate was a ≥0.005 mean macro F1 gain, no group recall drop above 0.02, and ≤15 ms mean preprocessing. Those limits were chosen before training. Each selected augmentation run independently chose the original tile or a seeded, precomputed flip/rotation applied before filter extraction.

CUDA training ran on NVIDIA GeForce RTX 4060 Laptop GPU with Keras 3.11.3 and PyTorch 2.8.0+cu128. SVM used scikit-learn 1.7.2 on CPU. Latency is the mean of 20 warmed batch-1 calls on one fixed validation tile. It starts at decoded uint8 RGB and includes preprocessing and prediction. Model sizes are serialized file sizes in decimal MB.

[Split manifest](study_results/split_manifest.csv) · [Training statistics](study_results/training_statistics.json) · [Environment and input hashes](study_results/environment.json)

## Training-only exploration

| Group | edge density | directional coherence | texture variation | vegetation coverage |
| --- | --- | --- | --- | --- |
| Natural | 0.040 | 0.408 | 0.014 | 0.139 |
| Agricultural | 0.210 | 0.426 | 0.031 | 0.111 |
| Urbanised | 0.513 | 0.399 | 0.056 | 0.043 |

The grouped training medians show higher edge density and local texture variation in Urbanised tiles, while Agricultural tiles have the highest median directional coherence. In the difficult-pair grid, Sobel responds to the river banks and highway margins alike. The Forest and PermanentCrop examples both have high vegetation responses, with different patterns of parcel boundaries. One shared color scale per filter makes these within-filter comparisons possible.

[Feature map grid](study_results/plots/training_feature_grid.png) · [Difficult class pairs](study_results/plots/training_difficult_pairs.png) · [Mean RGB by group](study_results/plots/training_mean_rgb.csv) · [Group distributions](study_results/plots/group_summary_distributions.png) · [Original-class distributions](study_results/plots/original_class_distributions.png) · [Correlations](study_results/plots/feature_correlations.png) · [Unaligned training averages](study_results/plots/group_average_maps.png)

## Validation screening

| Experiment | Model | Inputs beyond RGB | Validation accuracy | Macro F1 | Group recalls (N/A/U) | Preprocess ms | Total ms | Train s | MB | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | CNN | RGB only | 87.33% | 0.8627 | 88.7/78.2/91.5 | 0.08 | 4.84 | 112.1 | 0.356 | 25,763 |
| E00 | SVM | RGB only | 82.10% | 0.8132 | 79.1/86.5/84.2 | 0.79 | 1.84 | 0.5 | 0.448 | — |
| E01 | CNN | exg | 88.37% | 0.8748 | 87.6/84.1/92.7 | 0.19 | 3.88 | 129.2 | 0.357 | 25,907 |
| E01 | SVM | exg | 85.21% | 0.8428 | 83.6/86.9/86.8 | 2.10 | 3.44 | 0.9 | 0.644 | — |
| E02 | CNN | sobel | 88.89% | 0.8822 | 86.8/90.5/91.4 | 0.25 | 5.53 | 145.4 | 0.357 | 25,907 |
| E02 | SVM | sobel | 85.23% | 0.8433 | 84.4/88.0/84.6 | 0.77 | 1.29 | 1.4 | 0.597 | — |
| E03 | CNN | local_std | 88.25% | 0.8753 | 87.4/93.5/85.9 | 0.29 | 4.65 | 115.3 | 0.357 | 25,907 |
| E03 | SVM | local_std | 84.84% | 0.8386 | 83.9/86.7/85.2 | 0.70 | 1.17 | 0.9 | 0.591 | — |
| E04 | CNN | gabor | 85.04% | 0.8445 | 79.4/89.2/91.8 | 6.21 | 10.38 | 109.0 | 0.357 | 25,907 |
| E04 | SVM | gabor | 83.58% | 0.8264 | 82.0/86.2/84.4 | 5.55 | 6.15 | 0.8 | 0.610 | — |
| E05 | CNN | saturation | 84.17% | 0.8289 | 86.2/87.8/78.2 | 0.42 | 4.07 | 51.0 | 0.357 | 25,907 |
| E05 | SVM | saturation | 84.05% | 0.8303 | 82.7/85.5/85.3 | 0.56 | 0.90 | 0.8 | 0.655 | — |
| E06 | CNN | green_red | 90.02% | 0.8923 | 91.0/89.8/88.5 | 0.17 | 3.68 | 106.0 | 0.357 | 25,907 |
| E06 | SVM | green_red | 83.95% | 0.8298 | 82.1/86.8/85.1 | 0.44 | 0.77 | 0.7 | 0.646 | — |
| E07 | CNN | entropy | 89.23% | 0.8848 | 88.5/90.2/89.9 | 2.54 | 16.28 | 99.3 | 0.357 | 25,907 |
| E07 | SVM | entropy | 85.46% | 0.8454 | 84.7/88.1/84.9 | 0.91 | 1.24 | 0.6 | 0.602 | — |
| E08 | CNN | exg, sobel, local_std | 92.40% | 0.9176 | 92.2/93.8/91.8 | 0.78 | 10.02 | 226.3 | 0.361 | 26,195 |
| E08 | SVM | exg, sobel, local_std | 87.58% | 0.8682 | 86.9/90.7/86.6 | 0.77 | 1.10 | 0.6 | 0.944 | — |
| E09 | CNN | exg, sobel, local_std, gabor | 92.69% | 0.9211 | 91.9/92.6/94.1 | 7.74 | 13.44 | 181.0 | 0.363 | 26,339 |
| E09 | SVM | exg, sobel, local_std, gabor | 87.51% | 0.8671 | 86.6/89.9/87.3 | 4.22 | 4.62 | 0.7 | 1.127 | — |
| E10 | CNN | exg, sobel, local_std, gabor, saturation, green_red, entropy | 93.23% | 0.9271 | 93.0/93.3/93.7 | 9.37 | 15.28 | 123.2 | 0.368 | 26,771 |
| E10 | SVM | exg, sobel, local_std, gabor, saturation, green_red, entropy | 88.32% | 0.8752 | 87.4/91.1/87.8 | 5.40 | 5.87 | 0.8 | 1.690 | — |
| E11 | CNN | exg, green_red | 90.62% | 0.8988 | 90.7/92.5/89.1 | 0.35 | 7.33 | 115.9 | 0.359 | 26,051 |
| E11 | SVM | exg, entropy | 87.36% | 0.8664 | 86.3/91.1/86.6 | 1.05 | 1.39 | 0.5 | 0.774 | — |

[Experiment CSV](study_results/experiment_log.csv) · [Per-run hypotheses and metrics](study_results/runs/) · [Validation comparison](study_results/plots/validation_screen.png)

## CNN confirmation and ablation

| Experiment | Additional inputs | Seed 42 | Seed 7 | Seed 123 | Mean ± SD | Paired Δ | Advancement result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | RGB only | 0.8627 | 0.8203 | 0.8249 | 0.8359 ± 0.0233 | — | Control |
| E12-without-gabor | exg, sobel, local_std, saturation, green_red, entropy | 0.9291 | 0.9298 | 0.9258 | 0.9282 ± 0.0021 | +0.0923 | Passed |
| E10 | exg, sobel, local_std, gabor, saturation, green_red, entropy | 0.9271 | 0.9245 | 0.9287 | 0.9268 ± 0.0021 | +0.0908 | Passed |
| E12-without-entropy | exg, sobel, local_std, gabor, saturation, green_red | 0.9295 | 0.9157 | 0.9314 | 0.9255 ± 0.0085 | +0.0896 | Passed |

Small-CNN selection was **E12-without-gabor**. Transfer probed **E12-without-gabor**. The ablation parent was E10.

| Filter removed | Matched run | Validation macro F1 | Change vs. parent |
| --- | --- | --- | --- |
| exg | E12-without-exg | 0.9187 | -0.0084 |
| sobel | E12-without-sobel | 0.9222 | -0.0049 |
| local_std | E12-without-local_std | 0.9251 | -0.0020 |
| gabor | E12-without-gabor | 0.9291 | +0.0020 |
| saturation | E12-without-saturation | 0.9242 | -0.0028 |
| green_red | E12-without-green_red | 0.9216 | -0.0055 |
| entropy | E12-without-entropy | 0.9295 | +0.0024 |

### Matched augmentation

| Experiment | Mean validation macro F1 | SD | Seeds |
| --- | --- | --- | --- |
| E00 | 0.8345 | 0.0200 | 3 |
| E12-without-gabor | 0.9223 | 0.0072 | 3 |

### Directional probes

| Experiment | Model | Inputs beyond RGB | Validation accuracy | Macro F1 | Group recalls (N/A/U) | Preprocess ms | Total ms | Train s | MB | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gabor-coherence-map | CNN | Gabor-coherence-map | 85.60% | 0.8460 | 86.4/82.6/86.4 | 5.71 | 9.96 | 90.7 | 0.357 | 25,907 |
| Gabor-orientation-maps | CNN | Gabor-orientation-maps | 86.86% | 0.8555 | 89.1/83.7/85.2 | 6.03 | 10.05 | 109.6 | 0.363 | 26,339 |

These seed-42 probes used the frozen validation split and were exploratory.

## SVM confirmation

| Experiment | Model | Inputs beyond RGB | Validation accuracy | Macro F1 | Group recalls (N/A/U) | Preprocess ms | Total ms | Train s | MB | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SVM-combined | SVM | LBP, Gabor directions | 91.60% | 0.9100 | 90.1/94.5/92.2 | 5.14 | 5.79 | 5.3 | 2.254 | — |
| E12-without-gabor | SVM | exg, sobel, local_std, saturation, green_red, entropy | 90.94% | 0.9020 | 90.2/93.2/90.6 | 1.84 | 2.62 | 8.9 | 3.915 | — |
| E12-without-local_std | SVM | exg, sobel, gabor, saturation, green_red, entropy | 90.89% | 0.9015 | 90.1/93.2/90.6 | 8.29 | 9.71 | 13.6 | 3.909 | — |
| E00 | SVM | RGB only | 84.79% | 0.8404 | 81.8/88.5/87.2 | 0.29 | 0.96 | 6.0 | 1.208 | — |

The RBF SVM used a fixed stratified subset of 6,000 tiles for screening and all 18,900 training tiles for confirmation. Its deterministic full-data fit used one distinct run per configuration. The selected SVM configuration was **SVM-combined**.

| Filter removed | Matched run | Validation macro F1 | Change vs. parent |
| --- | --- | --- | --- |
| exg | E12-without-exg | 0.8655 | -0.0097 |
| sobel | E12-without-sobel | 0.8741 | -0.0011 |
| local_std | E12-without-local_std | 0.8762 | +0.0010 |
| gabor | E12-without-gabor | 0.8779 | +0.0027 |
| saturation | E12-without-saturation | 0.8720 | -0.0032 |
| green_red | E12-without-green_red | 0.8751 | -0.0001 |
| entropy | E12-without-entropy | 0.8720 | -0.0032 |

| Experiment | Model | Inputs beyond RGB | Validation accuracy | Macro F1 | Group recalls (N/A/U) | Preprocess ms | Total ms | Train s | MB | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SVM-combined | SVM | LBP, Gabor directions | 89.28% | 0.8851 | 88.2/91.6/89.5 | 5.50 | 5.93 | 0.6 | 0.866 | — |
| LBP | SVM | LBP | 87.90% | 0.8714 | 86.2/92.1/87.9 | 0.74 | 1.07 | 0.5 | 0.470 | — |
| Gabor directions | SVM | Gabor directions | 85.93% | 0.8517 | 84.4/88.1/86.9 | 5.26 | 5.76 | 0.6 | 0.847 | — |
| GLCM | SVM | GLCM | 84.00% | 0.8307 | 82.8/87.8/83.4 | 0.53 | 0.84 | 0.6 | 0.660 | — |
| HOG | SVM | HOG | 82.30% | 0.8098 | 82.1/80.1/84.1 | 1.36 | 6.24 | 34.0 | 35.393 | — |

## Architecture transfer and checkpoint lock

| Experiment | Model | Inputs beyond RGB | Validation accuracy | Macro F1 | Group recalls (N/A/U) | Preprocess ms | Total ms | Train s | MB | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E00 | deep | RGB only | 92.42% | 0.9175 | 92.3/88.1/95.6 | 0.09 | 9.20 | 128.7 | 2.115 | 167,499 |
| E12-without-gabor | deep | exg, sobel, local_std, saturation, green_red, entropy | 96.35% | 0.9584 | 96.8/91.5/99.1 | 1.48 | 10.05 | 246.6 | 2.130 | 168,795 |
| E00 | vit | RGB only | 90.37% | 0.8958 | 88.4/87.7/95.7 | 0.07 | 10.67 | 182.1 | 0.741 | 50,499 |
| E12-without-gabor | vit | exg, sobel, local_std, saturation, green_red, entropy | 92.37% | 0.9179 | 92.6/92.5/92.0 | 2.45 | 20.10 | 295.4 | 0.962 | 68,931 |
| E00 | yolo | RGB only | 93.31% | 0.9263 | 92.7/90.5/96.3 | 0.10 | 12.53 | 166.0 | 1.779 | 137,059 |
| E12-without-gabor | yolo | exg, sobel, local_std, saturation, green_red, entropy | 94.67% | 0.9410 | 96.0/90.4/95.4 | 1.54 | 14.06 | 160.5 | 1.800 | 138,787 |

The validation-selected checkpoint was `cnn-transfer-deep-E12-without-gabor-42`. The two CNN backbones were eligible for deployment. The miniature ViT was a comparison. The checkpoint hash was frozen before export and test evaluation.

[Architecture diagrams](study_results/plots/) · [Final layer shapes and parameter counts](study_results/plots/architecture_final_summary.txt) · [Inference data flow](study_results/plots/application_data_flow.png)

## Held-out evaluation

Majority-class test accuracy was 50.49%. The selected CNN improved on that baseline by 45.36 percentage points.

The locked test audit found 0 solid-color test tiles and 0 test tiles with an exact development copy. [All-split image audit](study_results/audit/data_quality.json)

| Group | Precision | Recall | F1 | Support | Predicted Natural | Predicted Agricultural | Predicted Urbanised |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Natural | 96.51% | 96.04% | 96.27% | 2045 | 1964 | 44 | 37 |
| Agricultural | 93.88% | 91.60% | 92.73% | 821 | 58 | 752 | 11 |
| Urbanised | 96.05% | 98.48% | 97.25% | 1184 | 13 | 5 | 1166 |

| Original class | Group prediction accuracy |
| --- | --- |
| PermanentCrop | 86.39% |
| River | 90.00% |
| HerbaceousVegetation | 93.81% |
| Highway | 95.72% |
| AnnualCrop | 96.13% |
| Pasture | 98.13% |
| Forest | 98.66% |
| Industrial | 99.47% |
| SeaLake | 99.79% |
| Residential | 100.00% |

The 12 reviewed errors include highways occupying a small part of vegetation-heavy tiles, river tiles containing fields or built surfaces, and crop tiles with irregular parcel patterns. Several are mixed-cover tiles. The model also assigned Natural 98.1% probability to PermanentCrop_722, so a difficult image can receive a high predicted probability.

[Test predictions](study_results/audit/predictions.csv) · [Error grid](study_results/audit/error_examples.png) · [Error metadata](study_results/audit/error_examples.csv)

## Independent Bulgarian imagery

The 24 georeferenced tiles used roughly 640 m ground footprints. Reference labels were reviewed before inference. The balanced examples are a purposive check on 2024 cloudless mosaic imagery and represent one small external sample. Sentinel-2 cloudless by EOX IT Services GmbH contains modified Copernicus Sentinel data 2024. The imagery is licensed under CC BY-NC-SA 4.0. [Source and attribution](https://eox.at/2025/03/sentinel-2-cloudless-2024/)

| Group | Precision | Recall | F1 | Support | Predicted Natural | Predicted Agricultural | Predicted Urbanised |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Natural | 77.78% | 87.50% | 82.35% | 8 | 7 | 1 | 0 |
| Agricultural | 75.00% | 37.50% | 50.00% | 8 | 2 | 3 | 3 |
| Urbanised | 72.73% | 100.00% | 84.21% | 8 | 0 | 0 | 8 |

The model identified 3 of 8 Agricultural tiles and assigned 2 to Natural and 3 to Urbanised.

[Reference tiles](study_results/bulgaria/reference_tiles.png) · [Bulgarian predictions and metadata](study_results/bulgaria/predictions.csv)

## Web export and parity

Headless chromium 140.0.7339.186 passed all parity checks. Maximum feature-map error was 9.5e-07 and maximum class-probability error was 8.9e-05. The selected checkpoint agreed on every validation fixture's class. TensorFlow was used only for CPU conversion to SavedModel and the TensorFlow.js GraphModel.

[Hosting bundle](study_results/landscape_human_impact_map.zip) · [Preprocessing specification](study_results/export/web/preprocessing.json) · [Browser parity results](study_results/export/browser_parity.json)

## Verification

Passed 6 filter unit tests and executed 10 notebook code cells. Recomputed metrics from 69 validation prediction files and checked their IDs against the frozen manifest. [Verification receipt](study_results/verification.json) · [Unit test results](study_results/feature-unit-tests.xml)

## Scope and limitations

The optional feature-family branches, filter-only experiments, spatial descriptor pooling, PCA, and LinearSVC were omitted. The models were trained from scratch. Validation guided feature and architecture selection, and only the frozen checkpoint entered the EuroSAT test evaluation. Hosting is a later step.
