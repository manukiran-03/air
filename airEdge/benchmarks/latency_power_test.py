"""Run latency benchmark for the TFLite model to estimate a power score.

Runs inference `runs` times and returns avg/min/max latencies and a
latency-based power score: score = 1 - (avg_ms / 100)
"""
import os
import time
from typing import Optional

import numpy as np
import pandas as pd


def _load_tflite_interpreter(model_path: str):
    try:
        from tflite_runtime.interpreter import Interpreter
    except Exception:
        try:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter
        except Exception:
            raise RuntimeError("No TFLite interpreter available. Install tflite-runtime or tensorflow.")
    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


def _load_onnx_session(model_path: str):
    try:
        import onnxruntime as ort
    except Exception:
        raise RuntimeError("onnxruntime is required to run ONNX models. Install onnxruntime.")
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return sess


def run_latency_benchmark(model_path: str, scaler_path: str, csv_path: Optional[str] = None, runs: int = 100) -> dict:
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    if csv_path is None:
        csv_path = os.path.join(root, "data", "synthetic_aqi.csv")

    df = pd.read_csv(csv_path)
    sample = df[["pm25", "co2", "voc", "temp", "humidity"]].iloc[0].values.astype(np.float32)

    is_onnx = str(model_path).lower().endswith(".onnx")
    if is_onnx:
        sess = _load_onnx_session(model_path)
        input_name = sess.get_inputs()[0].name
        # warmup
        for _ in range(5):
            sess.run(None, {input_name: sample.reshape(1, -1).astype(np.float32)})

        latencies = []
        for _ in range(runs):
            start = time.perf_counter()
            sess.run(None, {input_name: sample.reshape(1, -1).astype(np.float32)})
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0)
    else:
        interp = _load_tflite_interpreter(model_path)
        input_details = interp.get_input_details()
        # warmup
        for _ in range(5):
            interp.set_tensor(input_details[0]["index"], sample.reshape(1, -1).astype(np.float32))
            interp.invoke()

        latencies = []
        for _ in range(runs):
            start = time.perf_counter()
            interp.set_tensor(input_details[0]["index"], sample.reshape(1, -1).astype(np.float32))
            interp.invoke()
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0)

    avg_ms = float(np.mean(latencies))
    min_ms = float(np.min(latencies))
    max_ms = float(np.max(latencies))
    latency_score = max(0.0, min(1.0, 1.0 - (avg_ms / 100.0)))
    result = {"avg_ms": avg_ms, "min_ms": min_ms, "max_ms": max_ms, "latency_score": latency_score}
    print(f"Benchmark: avg={avg_ms:.2f}ms min={min_ms:.2f}ms max={max_ms:.2f}ms score={latency_score:.3f}")
    return result


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    mp_tflite = os.path.join(root, "models", "aqi_classifier.tflite")
    mp_onnx = os.path.join(root, "models", "aqi_classifier.onnx")
    sp = os.path.join(root, "models", "scaler.npz")
    mp = mp_tflite if os.path.exists(mp_tflite) else mp_onnx
    run_latency_benchmark(mp, sp, runs=100)
