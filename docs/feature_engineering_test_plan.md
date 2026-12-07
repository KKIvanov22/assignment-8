# EuroSAT — Feature engineering test plan

## 1. Objective

Determine which handcrafted RGB features improve classification of natural, agricultural and urbanised landscapes before investing compute in larger CNN, YOLO-inspired and ViT architectures. Use Keras (PyTorch CUDA backend for training) and scikit-learn. The final deployed model must remain a CNN trained from scratch, as required by the assignment.

Research hypothesis: the three landscape groups have different spatial distributions of vegetation, edges, texture and directional patterns. Explicit feature maps may make these differences easier to learn. This is a hypothesis, not an assumed result.

## 2. Dataset and experimental controls

- EuroSAT RGB: 27,000 images, 64 × 64 pixels, approximately 10 m/pixel.
- Natural: Forest, HerbaceousVegetation, Pasture, River, SeaLake.
- Agricultural: AnnualCrop, PermanentCrop.
- Urbanised: Highway, Industrial, Residential.
- Preserve original 10-class labels for subgroup analysis.
- Use the notebook's train/holdout split; freeze holdout ordering before dividing it into validation and test. Verify disjoint sample IDs. Use identical splits for every experiment.
- Normalize RGB to float32 [0,1]. Fit feature scaling on training data only. Keep test untouched until final evaluation.
- Fix seeds (42, 7, 123 for confirmation runs). Use the same class weighting policy across feature configurations. Initially disable augmentation to isolate feature effects; later repeat selected runs with consistent flips/90-degree rotations applied before feature extraction.
- Record majority-class baseline using the most frequent training group.

## 3. Candidate filters

All spatial maps retain shape 64 × 64. Use grayscale Y = 0.299R + 0.587G + 0.114B where needed. Use reflect padding for local filters; document exact implementation and scaling for browser parity.

| ID | Feature | Transformation | Hypothesis | Browser implementation |
|---|---|---|---|---|
| F0 | RGB | Divide uint8 values by 255 | Raw colour and spatial baseline | Pixel buffer |
| F1 | Excess Green | 2G − R − B; scale using fixed range or training statistics | Vegetation vs built-up areas | Pixel arithmetic |
| F2 | Sobel magnitude | sqrt(Gx² + Gy²), 3×3 Sobel kernels on Y | Roads, boundaries, buildings | 2D convolution |
| F3 | Local standard deviation | sqrt(max(mean(Y²) − mean(Y)², 0)), 5×5 window | Local texture and complexity | Box filters |
| F4 | Gabor energy | Quadrature magnitude per orientation; mean energy across orientations | Crop rows and repetitive urban patterns | Fixed convolution kernels |
| F5 | HSV saturation | (max(R,G,B) − min(R,G,B))/(max(R,G,B)+epsilon) | Colour intensity | Pixel arithmetic |
| F6 | Green-red difference | (G−R)/(G+R+epsilon) | Relative vegetation signal | Pixel arithmetic |
| F7 | Local entropy | 5×5 window, 16 fixed grayscale bins, −sum(p log2 p) | Local texture diversity | Sliding histogram |

Gabor starting settings: orientations 0°, 45°, 90°, 135°; wavelengths 4 and 8 pixels; sigma = 0.56 × wavelength; aspect ratio 0.5; odd kernel size approximately 6 sigma + 1. Compute real and imaginary responses, then magnitude. First use a single averaged map; separately test orientation-specific maps and directional coherence (max orientation energy / sum orientation energy, with epsilon). These are proposed settings, not tuned values.

Do not use standard NDVI, NDWI or NDBI: the necessary non-RGB bands are absent. Optional exploratory descriptors: FFT radial/directional energy, LBP, HOG and GLCM.

## 4. Class-specific feature map investigation

Before training, inspect whether the filters produce distinguishable responses for each landscape group. Use training images only for exploratory analysis.

1. Select the same number of examples from each original class, including difficult cases (pasture vs annual crop, river vs highway, forest vs permanent crop).
2. Produce a grid: rows = sample images, columns = RGB, ExG, Sobel, local std, Gabor energy, saturation, green-red difference, entropy. Use a shared colour scale per filter across all classes.
3. For each filter and group, plot distributions of mean, standard deviation, median, 10th/90th percentile and fraction above a training-derived threshold. Include original-class breakdowns to avoid hiding heterogeneous natural landscapes.
4. Compare edge density, directional coherence, texture variation and vegetation coverage. Plot boxplots and feature correlations; optionally use PCA on standardized summary descriptors.
5. Produce group-average response maps as exploratory visuals only. Since tiles are not spatially aligned, averages may hide structure; prioritize response distributions and texture statistics.
6. Record expected discriminative filters before fitting models.

Expected signatures (to be tested):

| Group | Candidate signature |
|---|---|
| Natural | Variable vegetation; irregular textures; water may be smooth; rivers can have strong edges |
| Agricultural | Vegetation or bare soil; field boundaries; repeated directional patterns |
| Urbanised | Dense edges, geometric structures, high local variation; highways may be sparse |

### Optional class-specific feature fusion

Compare shared feature maps against three branches in a small Keras CNN: vegetation branch (ExG, saturation, green-red), geometry branch (Sobel, Gabor), texture branch (local std, entropy). Concatenate branch embeddings and predict all three classes with softmax. All branches must receive every image at inference; never choose a filter using the true label. Compare against a parameter-matched shared CNN. This tests whether separating feature families is useful without leaking labels.

## 5. Cheap screening models

### A. Small CNN (Keras)

- Input: (64,64,C), where C depends on experiment.
- Conv2D(16,3,padding='same',activation='relu') → MaxPooling2D(2).
- Conv2D(32,3,padding='same',activation='relu') → MaxPooling2D(2).
- Conv2D(64,3,padding='same',activation='relu') → GlobalAveragePooling2D.
- Dense(32,relu) → Dense(3,softmax).
- Adam, learning rate 0.001, sparse categorical crossentropy, batch size 64, maximum 20 epochs, early stopping on validation loss (patience 4, restore best weights).
- Keep architecture and training budget fixed; log parameter changes caused by input channel count.

### B. SVM (scikit-learn)

Use a Pipeline(StandardScaler(), SVC(kernel='rbf', C=1, gamma='scale')). Start with a fixed stratified training subset if runtime is excessive; use the same subset for all SVM runs and confirm finalists on full training data. Also consider LinearSVC as a cheaper comparison. No probability calibration needed for screening.

Use fixed-length descriptors instead of flattening all feature maps:

- RGB baseline: per-channel mean/std and 16-bin histograms (54 values).
- Each engineered map: mean, std, median, p10, p90, plus 16-bin histogram with fixed training-derived edges. Optionally add 2×2 spatial pooling to retain coarse layout.
- Additional SVM-only tests: HOG (8×8 cells, 2×2 blocks, 9 orientations: 1764 values), uniform LBP (P=8,R=1: 10 bins), GLCM (16 gray levels, distance 1, four orientations, contrast/dissimilarity/homogeneity/energy/correlation/ASM: 24 values), Gabor orientation/frequency statistics.
- Fit scaling and histogram ranges only on training data. Use the same SVM settings during screening; tune C/gamma only for finalists using validation or training CV.

Dependencies: Keras, CUDA-enabled PyTorch, scikit-learn, NumPy, OpenCV, SciPy, scikit-image, pandas, and Matplotlib. The CPU-only TensorFlow environment is used for SavedModel and TensorFlow.js conversion. SciPy/scikit-image are feature extraction utilities, not additional modeling frameworks.

## 6. Experiment matrix

Run both cheap models for each shared configuration. CNN receives maps; SVM receives descriptors derived from those maps.

| Experiment | Inputs | CNN channels |
|---|---|---:|
| E00 | RGB only | 3 |
| E01 | RGB + ExG | 4 |
| E02 | RGB + Sobel | 4 |
| E03 | RGB + local std | 4 |
| E04 | RGB + Gabor energy | 4 |
| E05 | RGB + saturation | 4 |
| E06 | RGB + green-red difference | 4 |
| E07 | RGB + entropy | 4 |
| E08 | RGB + ExG + Sobel + local std | 6 |
| E09 | RGB + ExG + Sobel + local std + Gabor | 7 |
| E10 | RGB + all seven filters | 10 |
| E11 | RGB + best complementary subset from validation | Variable |
| E12 | Best subset minus one filter at a time | Variable |
| E13 | Feature-family branches vs shared CNN | Matched budget |

SVM-only: add HOG, LBP, GLCM and orientation-specific Gabor statistics individually to the RGB descriptor baseline, then combine the best descriptors. Optional filter-only runs (without RGB) measure how informative each map is on its own.

Screen E00–E10 with seed 42. Confirm baseline and top 2–3 configurations using all three seeds. Perform E12 to identify redundant filters. Avoid exhaustive combinations unless screening indicates a reason.

## 7. Evaluation and selection

Use validation macro F1 as primary screening metric; accuracy, per-class precision/recall/F1 and confusion matrix as secondary metrics. Also record accuracy by original EuroSAT class, feature extraction time, training time, model size, parameter count (CNN), and batch-1 inference latency including preprocessing. Use the same hardware and warm-up procedure.

Log each run using the notebook's log_experiment helper where applicable, with hypothesis written before training. Save predictions, configurations and results to CSV.

| Run | Model | Features | Seed | Val accuracy | Val macro F1 | Natural recall | Agricultural recall | Urbanised recall | Preprocess ms | Train s | Inference ms | Size MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E00 | CNN | RGB | 42 | | | | | | | | | |
| E00 | SVM | RGB | 42 | | | | | | | | | |

Proposed advancement rule: prioritize features improving mean validation macro F1 by at least 0.5 percentage points across confirmation seeds without a material loss of class recall or excessive preprocessing cost. This is a provisional practical threshold, not a statistical significance claim. If improvements are inconsistent, retain RGB or the simplest competitive subset. Report mean and standard deviation across seeds.

## 8. Transfer to larger architectures

After screening, compare RGB-only against the selected feature subset on a deeper standard CNN, YOLO-inspired classification backbone and miniature ViT. Train from scratch using Keras. Do not assume the best small-CNN features also help larger models. Compare validation quality, parameters, file size, training time and inference time; generate architecture diagrams. The final model must be a CNN; ViT and SVM are comparative experiments. Verify web export and preprocessing parity before selecting the final CNN.

Evaluate the locked final model on the held-out test set, report accuracy (client target ≥92%), macro F1, classification report, confusion matrix, original-class accuracy and at least 10 errors. Evaluate the separate Bulgarian imagery as required by the assignment.

## 9. Deliverables and acceptance checklist

- [x] Reproducible, disjoint split manifest and training-only normalization statistics.
- [x] Feature extraction functions with unit tests (constant image, synthetic edges, directional stripes, finite outputs and correct shapes).
- [x] Class-specific feature map grids and distribution plots.
- [x] Small CNN and SVM RGB baselines, majority-class baseline and ablation results.
- [x] Feature selection decision with evidence and documented rejected features.
- [x] CSV experiment log and validation comparison plots.
- [x] Selected filter specification in preprocessing.json: channel order, formulas, kernel coefficients, padding, window sizes, epsilon, normalization and input shape.
- [x] Python/browser parity test for selected maps and predictions before deployment.

See the [test report](feature_engineering_test_report.md) for recorded outcomes and the [README](../README.md) for reproduction.
