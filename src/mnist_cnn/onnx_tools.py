"""ONNX export, parity check and latency benchmark for the best model.

Requires the optional ``onnx`` extra: ``pip install -e ".[onnx]"``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def export_onnx(model_path, output_path):
    """Convert a saved Keras model to ONNX; returns the output path."""
    import keras
    import tensorflow as tf
    import tf2onnx

    model = keras.models.load_model(model_path)
    spec = (tf.TensorSpec((None, 28, 28, 1), tf.float32, name="input"),)
    tf2onnx.convert.from_keras(
        model, input_signature=spec, output_path=str(output_path)
    )
    return Path(output_path)


def predict_onnx(model_path, batch):
    """Run an ONNX model on a float32 (N, 28, 28, 1) batch."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return session.run(None, {name: np.asarray(batch, dtype=np.float32)})[0]


def _time_calls(fn, repeats):
    fn()  # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1000.0


def benchmark(keras_path, onnx_path, batch, repeats=50):
    """Parity and mean latency (ms) for Keras vs ONNX on the same batch."""
    import keras

    model = keras.models.load_model(keras_path)
    keras_out = np.asarray(model.predict(batch, verbose=0))
    onnx_out = np.asarray(predict_onnx(onnx_path, batch))
    return {
        "batch_size": int(len(batch)),
        "max_probability_difference": float(np.max(np.abs(keras_out - onnx_out))),
        "keras_ms_per_batch": round(
            _time_calls(lambda: model.predict(batch, verbose=0), repeats), 3
        ),
        "onnx_ms_per_batch": round(
            _time_calls(lambda: predict_onnx(onnx_path, batch), repeats), 3
        ),
        "repeats": repeats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results/best_model.keras"))
    parser.add_argument("--output", type=Path, default=Path("results/best_model.onnx"))
    parser.add_argument(
        "--benchmark-output", type=Path, default=Path("results/onnx_benchmark.json")
    )
    args = parser.parse_args()
    export_onnx(args.model, args.output)
    from mnist_cnn.data import load_data

    _, x_test, _, _ = load_data()
    results = {
        "single_image": benchmark(args.model, args.output, x_test[:1], repeats=50),
        "batch_100": benchmark(args.model, args.output, x_test[:100], repeats=20),
    }
    args.benchmark_output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
