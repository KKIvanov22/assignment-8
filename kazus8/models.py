import os

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import keras
import numpy as np
import torch
from keras import layers
from torch.utils.data import DataLoader, IterableDataset

BATCH = 64
MAX_EPOCHS = 20
PATIENCE = 4


def setup_device():
    if keras.backend.backend() != "torch" or not torch.cuda.is_available():
        raise RuntimeError("The study requires Keras with the Torch CUDA backend")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch.device("cuda")


def build_model(architecture, channels, compile_for_training=True):
    inputs = layers.Input((64, 64, channels), name="features")
    x = inputs
    if architecture == "small":
        for units in (16, 32, 64):
            x = layers.Conv2D(units, 3, padding="same", activation="relu")(x)
            if units < 64:
                x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(32, activation="relu")(x)
    elif architecture == "deep":
        for units in (24, 48, 96):
            for _ in range(2):
                x = layers.Conv2D(units, 3, padding="same", use_bias=False)(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(48, activation="relu")(x)
    elif architecture == "yolo":
        for units in (32, 64, 96):
            x = layers.Conv2D(units, 3, strides=2, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("silu")(x)
            left = layers.Conv2D(units // 2, 1, activation="silu")(x)
            right = layers.Conv2D(units // 2, 1, activation="silu")(x)
            residual = layers.Conv2D(units // 2, 3, padding="same", activation="silu")(right)
            x = layers.Concatenate()([left, layers.Add()([right, residual])])
            x = layers.Conv2D(units, 1, activation="silu")(x)
        x = layers.GlobalAveragePooling2D()(x)
    elif architecture == "vit":
        x = layers.Conv2D(48, 8, strides=8)(x)
        x = layers.Reshape((64, 48))(x)
        x = PatchPositions(64, 48, name="patch_positions")(x)
        for _ in range(2):
            normalized = layers.LayerNormalization()(x)
            x = layers.Add()([x, layers.MultiHeadAttention(3, 16)(normalized, normalized)])
            normalized = layers.LayerNormalization()(x)
            dense = layers.Dense(96, activation="gelu")(normalized)
            x = layers.Add()([x, layers.Dense(48)(dense)])
        x = layers.LayerNormalization()(x)
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"Unknown architecture {architecture}")
    outputs = layers.Dense(3, activation="softmax", dtype="float32", name="groups")(x)
    model = keras.Model(inputs, outputs, name=architecture)
    if compile_for_training:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
            jit_compile=False,
        )
    return model


@keras.saving.register_keras_serializable(package="kazus8")
class PatchPositions(layers.Layer):
    def __init__(self, number, width, **kwargs):
        super().__init__(**kwargs)
        self.number = number
        self.width = width

    def build(self, input_shape):
        self.positions = self.add_weight(
            name="positions", shape=(self.number, self.width),
            initializer="random_normal", trainable=True
        )

    def call(self, inputs):
        return inputs + self.positions

    def get_config(self):
        return {**super().get_config(), "number": self.number, "width": self.width}


class CudaBatches(IterableDataset):
    """Feed fixed-size Keras batches from device memory without CPU transfers each epoch."""

    def __init__(self, values, start, stop, labels, channels, weights=None, seed=42, alternate=None):
        self.values = values
        self.labels = labels
        self.start = start
        self.stop = stop
        self.channels = torch.tensor(channels, device=values.device)
        self.use_all = len(channels) == values.shape[-1]
        self.weights = weights
        self.generator = torch.Generator(device=values.device).manual_seed(seed)
        self.alternate = alternate

    def __len__(self):
        return (self.stop - self.start + BATCH - 1) // BATCH

    def __iter__(self):
        count = self.stop - self.start
        device = self.values.device
        if self.weights is None:
            rows = torch.arange(self.start, self.stop, device=device)
        else:
            rows = torch.randperm(count, device=device, generator=self.generator) + self.start
        for indices in rows.split(BATCH):
            x = self.values[indices]
            if not self.use_all:
                x = x.index_select(-1, self.channels)
            y = self.labels[indices]
            if self.weights is None:
                yield x, y
            else:
                if self.alternate is not None:
                    alternate = self.alternate[indices]
                    use_alt = torch.rand(len(indices), device=device, generator=self.generator) < 0.5
                    x = torch.where(use_alt[:, None, None, None], alternate, x)
                yield x, y, self.weights[y]


def loader(*args, **kwargs):
    return DataLoader(CudaBatches(*args, **kwargs), batch_size=None, num_workers=0)


@torch.inference_mode()
def probabilities(model, values):
    return keras.ops.convert_to_numpy(model(values, training=False))


def validation_probabilities(model, validation):
    return np.concatenate([probabilities(model, x) for x, _ in validation])
