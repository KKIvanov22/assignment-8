"""Serve the fitted Kazus 8 models and the satellite map from one origin."""

import hashlib
import io
import json
import logging
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .cache import describe_tile
from .data import GROUPS
from .features import transform
from .models import keras, probabilities, torch
from .server_assets import MODEL_KEYS, REPO, SERVER_ASSETS

STUDY = REPO / "docs" / "study_results"
DEEP_BUNDLE = STUDY / "landscape_human_impact_map.zip"
SHAPE = (64, 64, 3)
TILE_BYTES = int(np.prod(SHAPE))
MAX_TILES = 64
DEFAULT_MODEL = "deep-cnn"
SELF_TEST_TOLERANCE = 0.002
MODEL_INFO = {
    "deep-cnn": ("Дълбока CNN", "RGB + 6 филтъра"),
    "yolo": ("YOLO-подобна CNN", "RGB + 6 филтъра"),
    "vit": ("Vision Transformer", "RGB + 6 филтъра"),
    "svm": ("RBF SVM", "RGB дескриптори + LBP + Gabor"),
}
LABELS = ["Природни", "Земеделски", "Урбанизирани"]
logger = logging.getLogger(__name__)


class TilePrediction(BaseModel):
    index: int
    probs: list[float] | None
    confidence: float | None


class PredictionBatch(BaseModel):
    model: str
    predictions: list[TilePrediction]


class Inference:
    def __init__(self):
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(4)
        with zipfile.ZipFile(DEEP_BUNDLE) as bundle:
            self.spec = json.loads(bundle.read("web/preprocessing.json"))
        with zipfile.ZipFile(SERVER_ASSETS) as bundle:
            self.index = json.loads(bundle.read("index.json"))
            self.fixtures = bundle.read("fixtures.rgb")
        self.statistics = json.loads((STUDY / "training_statistics.json").read_text(encoding="utf-8"))
        self.svm_metrics = json.loads((STUDY / "runs" / self.index["svm"]["run_id"] / "metrics.json")
                                      .read_text(encoding="utf-8"))
        if list(self.spec["labels"]) != list(GROUPS):
            raise ValueError("The export uses an unexpected class order")
        self.loaded = {}

    def catalog(self):
        return {
            "default": DEFAULT_MODEL,
            "tile_size": SHAPE[0],
            "max_batch": MAX_TILES,
            "labels": LABELS,
            "device": self.device.type,
            "models": [
                {"id": key, "name": MODEL_INFO[key][0], "inputs": MODEL_INFO[key][1],
                 "has_probabilities": key != "svm"}
                for key in MODEL_KEYS
            ],
        }

    def load(self, key):
        if key in self.loaded:
            return self.loaded[key]
        source = DEEP_BUNDLE if key == DEFAULT_MODEL else SERVER_ASSETS
        record = self.index[key]
        with zipfile.ZipFile(source) as bundle:
            contents = bundle.read(record["member"])
        if hashlib.sha256(contents).hexdigest() != record["sha256"]:
            raise ValueError("Model checksum differs from the inference manifest")
        if key == "svm":
            model = joblib.load(io.BytesIO(contents))
        else:
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "model.keras"
                path.write_bytes(contents)
                model = keras.models.load_model(path, compile=False).to(self.device)
        self.loaded[key] = model
        return model

    def predict(self, key, payload):
        raw = np.frombuffer(payload, dtype=np.uint8).reshape((-1, *SHAPE))
        if key == "svm":
            features = self.svm_metrics["features"]
            extras = self.svm_metrics["extra_descriptors"]
            values = np.stack([describe_tile(tile, features, extras, self.statistics) for tile in raw])
            with self.lock:
                indices = self.load(key).predict(values)
            return [TilePrediction(index=int(index), probs=None, confidence=None) for index in indices]
        values = np.stack([transform(tile, self.spec) for tile in raw])
        with self.lock:
            scores = probabilities(self.load(key), torch.from_numpy(values).to(self.device))
        return [
            TilePrediction(index=int(row.argmax()), probs=row.tolist(), confidence=float(row.max()))
            for row in scores
        ]

    def self_test(self, key):
        expected = self.index[key]["expected"]
        rows = []
        for reference, found in zip(expected, self.predict(key, self.fixtures), strict=True):
            error = (float(np.max(np.abs(np.asarray(found.probs) - reference["probs"])))
                     if found.probs is not None else None)
            rows.append({
                "expected": reference["index"], "predicted": found.index, "confidence": found.confidence,
                "maxDiff": error,
                "pass": reference["index"] == found.index and (error is None or error <= SELF_TEST_TOLERANCE),
            })
        return rows


@asynccontextmanager
async def lifespan(app):
    app.state.inference = await run_in_threadpool(Inference)
    yield


app = FastAPI(title="Kazus 8 model server", lifespan=lifespan)


@app.get("/api/models")
def models(request: Request):
    return request.app.state.inference.catalog()


def check_model(key):
    if key not in MODEL_KEYS:
        raise HTTPException(404, "Unknown model")


def run_inference(callback, *args):
    try:
        return callback(*args)
    except Exception as error:
        logger.exception("Model inference failed")
        raise HTTPException(500, "Model inference failed; see server logs") from error


@app.post(
    "/api/predict/{key}",
    response_model=PredictionBatch,
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/octet-stream": {"schema": {
            "type": "string", "format": "binary", "description": "Consecutive 64×64 RGB uint8 tiles (1–64).",
        }},
    }}},
)
async def predict(key: str, request: Request):
    check_model(key)
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/octet-stream":
        raise HTTPException(415, "Send packed RGB uint8 tiles as application/octet-stream")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_TILES * TILE_BYTES:
            raise HTTPException(413, f"Send at most {MAX_TILES} tiles per request")
        data.extend(chunk)
    if not data or len(data) % TILE_BYTES:
        raise HTTPException(422, f"Each 64×64 RGB tile requires exactly {TILE_BYTES} bytes")
    inference = request.app.state.inference
    rows = await run_in_threadpool(run_inference, inference.predict, key, bytes(data))
    return PredictionBatch(model=key, predictions=rows)


@app.get("/api/self-test/{key}")
def self_test(key: str, request: Request):
    check_model(key)
    return run_inference(request.app.state.inference.self_test, key)


app.mount("/", StaticFiles(directory=REPO / "frontend", html=True), name="map")
