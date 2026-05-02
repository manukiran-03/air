"""Train a small MLP on the synthetic AQI data and export to TFLite.

Saves:
 - models/aqi_classifier.tflite
 - models/scaler.npz (mean/std for normalization)

Requires: tensorflow (for training and conversion)
"""
import os
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except Exception:
    tf = None


def _sklearn_to_onnx_and_save(clf, model_path: str, input_dim: int):
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except Exception as e:
        raise RuntimeError("skl2onnx is required for the sklearn->ONNX fallback: %s" % e)

    initial_type = [("float_input", FloatTensorType([None, input_dim]))]
    onnx_model = convert_sklearn(clf, initial_types=initial_type)
    with open(model_path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def train_and_export(csv_path: str | None = None, model_path: str | None = None, scaler_path: str | None = None, epochs: int = 30):
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    if csv_path is None:
        csv_path = os.path.join(root, "data", "synthetic_aqi.csv")
    model_dir = os.path.join(root, "models")
    os.makedirs(model_dir, exist_ok=True)
    if scaler_path is None:
        scaler_path = os.path.join(model_dir, "scaler.npz")

    df = pd.read_csv(csv_path)
    X = df[["pm25", "co2", "voc", "temp", "humidity"]].values.astype(np.float32)
    label_map = {"Good": 0, "Moderate": 1, "Unhealthy": 2, "Hazardous": 3}
    y = df["label"].map(label_map).values.astype(np.int32)

    # simple split
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    split = int(0.8 * len(X))
    train_idx = idx[:split]
    val_idx = idx[split:]

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    np.savez(scaler_path, mean=mean, std=std)

    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std

    # Prefer TensorFlow -> TFLite if available, else fallback to sklearn -> ONNX
    if tf is not None:
        tf.random.set_seed(42)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(5,)),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(4, activation="softmax"),
            ]
        )
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

        model.fit(X_train_n, y_train, validation_data=(X_val_n, y_val), epochs=epochs, batch_size=32, verbose=1)

        if model_path is None:
            model_path = os.path.join(model_dir, "aqi_classifier.tflite")

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()

        with open(model_path, "wb") as f:
            f.write(tflite_model)

        size_kb = os.path.getsize(model_path) / 1024.0
        size_mb = size_kb / 1024.0
        print(f"Saved TFLite model: {model_path} ({size_kb:.1f} KB, {size_mb:.3f} MB)")
        assert size_mb < 50, "Model exceeds 50MB limit"
        return model_path, scaler_path

    # sklearn -> ONNX fallback
    print("TensorFlow not available — using sklearn -> ONNX fallback")
    try:
        from sklearn.neural_network import MLPClassifier
    except Exception:
        raise ImportError("scikit-learn is required for the ONNX fallback. Install scikit-learn and skl2onnx.")

    clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
    clf.fit(X_train_n, y_train)

    if model_path is None or not model_path.lower().endswith(".onnx"):
        model_path = os.path.join(model_dir, "aqi_classifier.onnx")

    _sklearn_to_onnx_and_save(clf, model_path, input_dim=X_train_n.shape[1])
    size_kb = os.path.getsize(model_path) / 1024.0
    size_mb = size_kb / 1024.0
    print(f"Saved ONNX model: {model_path} ({size_kb:.1f} KB, {size_mb:.3f} MB)")
    assert size_mb < 50, "Model exceeds 50MB limit"
    return model_path, scaler_path


if __name__ == "__main__":
    train_and_export()
