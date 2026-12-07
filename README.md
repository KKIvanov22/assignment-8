# Kazus 8 · Landscape human-impact study

The [assignment notebook](assignment/kazus_8_landscape_human_impact_map.ipynb) presents the EuroSAT feature study. The [test plan](docs/feature_engineering_test_plan.md) describes the experiments. The [report](docs/feature_engineering_test_report.md) is written from the saved measurements.

## Documentation handoff

The [study results](docs/study_results/) contain the published metrics and figures from the completed run. Start with the [deep CNN](docs/study_results/plots/deep_cnn_architecture.png), [YOLO-inspired CNN](docs/study_results/plots/yolo_cnn_architecture.png), [vision transformer](docs/study_results/plots/vit_architecture.png), and [RBF SVM](docs/study_results/plots/svm_architecture.png) architecture graphics.

The [model bundle](docs/study_results/landscape_human_impact_map.zip) includes the validated TensorFlow.js graph and feature preprocessor. The FastAPI server uses the saved Keras checkpoint and computes the nine-channel input from RGB tiles.

## Run the map with FastAPI

Use the existing training environment or create a Python 3.12 virtual environment. Install the server requirements first. For CPU-only inference, install the CPU version of PyTorch if the environment does not already have the CUDA build.

```powershell
uv venv --python 3.12   # Skip when .venv already exists.
uv pip install --python .venv/Scripts/python.exe -r requirements-server.txt
uv pip install --python .venv/Scripts/python.exe "torch==2.8.0+cpu" --index https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m uvicorn kazus8.server:app --host 127.0.0.1 --port 8000
```

In the existing CUDA training environment, skip the CPU PyTorch installation. Open `http://127.0.0.1:8000/`, choose Deep CNN, YOLO-inspired CNN, ViT, or RBF SVM, upload an image, and click **Класифицирай**. The browser tiles the image and sends RGB batches to FastAPI. The server applies the recorded preprocessing and loads the chosen model on first use. The fitted SVM returns class labels and the confidence display is disabled for that model.

The API schema is available at `http://127.0.0.1:8000/docs`. `GET /api/models` lists the available model IDs. `POST /api/predict/{model}` accepts up to 64 packed 64×64 RGB uint8 tiles as `application/octet-stream` and returns predictions in request order. `GET /api/self-test/{model}` compares the current predictions with the saved validation outputs. The published deep CNN bundle and `deployment/inference_assets.zip` provide the trained weights and self-test fixtures.

To repackage the comparison checkpoints after a full study run, run `.venv/Scripts/python.exe -m kazus8.server_assets` from the repository root.

## Windows setup

Use Python 3.12, an NVIDIA GPU and compatible CUDA driver, Node.js, and Graphviz (`dot` on PATH) for architecture diagrams. Install from the repository root with uv.

```powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe -r requirements-gpu.txt
uv venv --python 3.12 artifacts/.venv-export
uv pip install --python artifacts/.venv-export/Scripts/python.exe -r requirements-export.txt
uv pip install --python artifacts/.venv-export/Scripts/python.exe --no-deps -r requirements-tfjs.txt
npm ci
npx playwright-core install chromium
```

The training environment uses Keras with CUDA-enabled PyTorch and scikit-learn. The separate CPU TensorFlow environment exports SavedModel and TensorFlow.js. The converter uses the local model graph and requires no JAX, Hub, or decision forest runtime.

## Run the study

```powershell
.\scripts\run_study.ps1
```

The study downloads EuroSAT and independent Bulgarian imagery, saves the split and training-only exploratory plots, fits the screen and confirmation runs, locks the CNN using validation, and checks its browser export before the test audit. Completed model runs are reused. The development cache takes several GB of disk space. Running the GPU matrix can take a sustained session.

After validation runs complete, `.\scripts\run_study.ps1 -FinalizeOnly` resumes with the directional probes, export, and audit. Use `.venv/Scripts/python.exe -m pytest -q` for the filter tests. The generated notebook kernel is named `kazus8`.

## Outputs

| Path inside `artifacts/feature_study/` | Contents |
| --- | --- |
| `split_manifest.csv`, `training_statistics.json` | Frozen sample assignment and map normalization |
| `experiment_log.csv`, `runs/` | Validation metrics, configurations, class metrics, predictions and checkpoints |
| `plots/` | Training-only examples, distributions, validation charts, architecture diagrams and test confusion matrices |
| `audit/`, `bulgaria/` | Evaluation for the selected checkpoint, test errors, and independent sample provenance |
| `landscape_human_impact_map.zip` | Keras model, SavedModel, TF.js graph and weights, browser preprocessing and parity record |
| `kazus_8_landscape_human_impact_map.executed.ipynb` | Executed notebook with figures and evaluation |

For later static hosting, extract `web/`, load `model.json` with TensorFlow.js `loadGraphModel`, and import `preprocessing.mjs`. Its `preprocess` function takes decoded 64×64 RGB uint8 and the exported JSON and returns a row-major HWC Float32Array. The graph takes a batch of these arrays and returns group probabilities in the JSON label order.

Bulgarian evaluation imagery is Sentinel-2 cloudless from EOX IT Services GmbH. It contains modified Copernicus Sentinel data from 2024. The imagery terms apply to the independently downloaded tiles and their derived images. [Source and attribution](https://eox.at/2025/03/sentinel-2-cloudless-2024/)
