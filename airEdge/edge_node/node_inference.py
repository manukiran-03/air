"""Simulate edge nodes loading a local TFLite model and running inference.

Each node loads the same model independently and processes a different slice
of the synthetic dataset. Nodes return an aggregated status (mode), mean
confidence and measured average latency per inference.
"""
import os
import time
from typing import List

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


def run_node(node_name: str, model_path: str, scaler_path: str, df: pd.DataFrame) -> dict:
    npz = np.load(scaler_path)
    mean = npz["mean"]
    std = npz["std"]

    X = df[["pm25", "co2", "voc", "temp", "humidity"]].values.astype(np.float32)
    Xn = (X - mean) / std

    is_onnx = str(model_path).lower().endswith(".onnx")
    if is_onnx:
        sess = _load_onnx_session(model_path)
        input_name = sess.get_inputs()[0].name
    else:
        interp = _load_tflite_interpreter(model_path)
        input_details = interp.get_input_details()
        output_details = interp.get_output_details()

    preds: List[int] = []
    confidences: List[float] = []
    latencies: List[float] = []

    for x in Xn:
        start = time.perf_counter()
        if is_onnx:
            res = sess.run(None, {input_name: x.reshape(1, -1).astype(np.float32)})
            out = res[0][0]
        else:
            interp.set_tensor(input_details[0]["index"], x.reshape(1, -1).astype(np.float32))
            interp.invoke()
            out = interp.get_tensor(output_details[0]["index"])[0]
        end = time.perf_counter()

        pred = int(np.argmax(out))
        conf = float(np.max(out))
        preds.append(pred)
        confidences.append(conf)
        latencies.append((end - start) * 1000.0)

    label_map = {0: "Good", 1: "Moderate", 2: "Unhealthy", 3: "Hazardous"}
    counts = np.bincount(preds, minlength=4)
    mode_idx = int(np.argmax(counts))
    mode_label = label_map[mode_idx]

    if any(p == mode_idx for p in preds):
        mode_conf = float(np.mean([c for p, c in zip(preds, confidences) if p == mode_idx]))
    else:
        mode_conf = float(np.mean(confidences) if confidences else 0.0)

    avg_latency = float(np.mean(latencies) if latencies else 0.0)

    return {
        "node": node_name,
        "status": mode_label,
        "confidence": mode_conf,
        "avg_latency_ms": avg_latency,
        "samples": len(X),
    }


def run_all_nodes(model_path: str | None = None, scaler_path: str | None = None, csv_path: str | None = None, sample_n: int | None = None) -> List[dict]:
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    if csv_path is None:
        csv_path = os.path.join(root, "data", "synthetic_aqi.csv")
    if model_path is None:
        # prefer TFLite if present, else ONNX
        tflite = os.path.join(root, "models", "aqi_classifier.tflite")
        onnxp = os.path.join(root, "models", "aqi_classifier.onnx")
        if os.path.exists(tflite):
            model_path = tflite
        else:
            model_path = onnxp
    if scaler_path is None:
        scaler_path = os.path.join(root, "models", "scaler.npz")

    df = pd.read_csv(csv_path)
    # allow a quick preview/sample to keep UI responsive
    if sample_n is not None and sample_n > 0 and sample_n < len(df):
        df = df.sample(n=sample_n, random_state=42).reset_index(drop=True)
    else:
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    parts = np.array_split(df, 3)

    node_names = ["Node A", "Node B", "Node C"]
    results: List[dict] = []
    for name, part in zip(node_names, parts):
        res = run_node(name, model_path, scaler_path, part)
        results.append(res)

    return results


if __name__ == "__main__":
    res = run_all_nodes()
    for r in res:
        print(r)
