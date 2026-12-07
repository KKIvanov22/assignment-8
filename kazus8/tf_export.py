import argparse
import os
import sys
import types
from pathlib import Path

from .prepare import write_json

os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")

import keras
import numpy as np
import tensorflow as tf


def converter():
    # The converter imports integrations for JAX, Hub, and decision forests
    # during startup. This local SavedModel has none of those dependencies.
    for name in ("tensorflow_decision_forests", "tensorflow_hub", "jax", "jax.experimental"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules.setdefault(name, package)
    sys.modules.setdefault("jax.experimental.jax2tf", types.ModuleType("jax.experimental.jax2tf"))
    from tensorflowjs.converters.tf_saved_model_conversion_v2 import convert_tf_saved_model

    return convert_tf_saved_model


def export(bundle):
    model = keras.models.load_model(bundle / "model.keras", compile=False)
    target = bundle / "saved_model"
    model.export(target, verbose=False)
    inputs = np.load(bundle / "export_inputs.npy")
    expected = np.load(bundle / "export_probabilities.npy")
    saved_model = tf.saved_model.load(str(target))
    reloaded = saved_model.serve(inputs).numpy()
    np.testing.assert_allclose(reloaded, expected, rtol=0, atol=1e-4)
    converter()(str(target), str(bundle / "web"))
    difference = float(np.max(np.abs(reloaded - expected)))
    write_json(bundle / "export_parity.json", {"samples": len(inputs), "max_probability_error": difference})
    print(f"SavedModel prediction max absolute difference {difference:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert the fixed Keras CNN to SavedModel and TensorFlow.js")
    parser.add_argument("bundle", type=Path)
    export(parser.parse_args().bundle)
