"""Entry point that wires dataset generation, training, edge inference, aggregation and display."""
import os
import sys
import argparse


def _ensure_path():
    # make sure local modules (data/, training/, ...) are importable
    here = os.path.dirname(__file__)
    if here not in sys.path:
        sys.path.insert(0, here)


def main(skip_train: bool = False):
    _ensure_path()

    from data.synthetic_sensor_data import generate_synthetic_data
    from training.train_model import train_and_export
    from edge_node.node_inference import run_all_nodes
    from aggregator.federated_aggregator import aggregate
    from dashboard.display import show_dashboard
    from benchmarks.latency_power_test import run_latency_benchmark

    root = os.path.dirname(__file__)
    data_path = os.path.join(root, "data", "synthetic_aqi.csv")
    tflite_path = os.path.join(root, "models", "aqi_classifier.tflite")
    onnx_path = os.path.join(root, "models", "aqi_classifier.onnx")
    scaler_path = os.path.join(root, "models", "scaler.npz")

    if not os.path.exists(data_path):
        print("Generating synthetic sensor data...")
        generate_synthetic_data(out_path=data_path)

    model_path = None
    if not skip_train:
        print("Training model and exporting (TensorFlow preferred, else sklearn->ONNX)...")
        try:
            model_path, scaler_path = train_and_export(csv_path=data_path, model_path=None, scaler_path=scaler_path)
        except Exception as e:
            print("Training failed:", e)
            print("If training cannot run, place a model at either", tflite_path, "or", onnx_path)
    else:
        # user asked to skip training — pick existing model if available
        if os.path.exists(tflite_path):
            model_path = tflite_path
        elif os.path.exists(onnx_path):
            model_path = onnx_path

    if model_path is None:
        # as a last resort, prefer TFLite if present, else ONNX
        if os.path.exists(tflite_path):
            model_path = tflite_path
        elif os.path.exists(onnx_path):
            model_path = onnx_path

    if model_path is None:
        raise RuntimeError("No model available. Run without --skip-train to train, or place a model in models/.")

    print("Running edge nodes (local inference)...")
    nodes_results = run_all_nodes(model_path=model_path, scaler_path=scaler_path, csv_path=data_path)

    print("Aggregating predictions...")
    aggregation = aggregate(nodes_results)

    print("Running latency benchmarks per node (simulated)...")
    bench_results = []
    for n in nodes_results:
        br = run_latency_benchmark(model_path, scaler_path, csv_path=data_path, runs=100)
        bench_results.append(br)

    # check constraints
    avg_latency_across = sum(b["avg_ms"] for b in bench_results) / len(bench_results)
    assert avg_latency_across < 100, f"Average latency {avg_latency_across:.1f}ms exceeds 100ms target"

    show_dashboard(nodes_results, aggregation, bench_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AirEdge demo orchestration")
    parser.add_argument("--skip-train", action="store_true", help="Skip training (use existing TFLite model)")
    args = parser.parse_args()
    main(skip_train=args.skip_train)
