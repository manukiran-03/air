"""Short (60-90s) live demo runner for AirEdge.

Runs a few quick iterations: each iteration runs local inference on 3
simulated nodes, aggregates results, runs a short latency benchmark, then
prints the CLI dashboard and a couple talking points. Designed for live demos.
"""
import os
import sys
import time

root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, root)

from edge_node.node_inference import run_all_nodes
from aggregator.federated_aggregator import aggregate
from dashboard.display import show_dashboard
from benchmarks.latency_power_test import run_latency_benchmark


def _get_model_path_and_size():
    tflite = os.path.join(root, "models", "aqi_classifier.tflite")
    onnx = os.path.join(root, "models", "aqi_classifier.onnx")
    if os.path.exists(tflite):
        p = tflite
    elif os.path.exists(onnx):
        p = onnx
    else:
        return None, None
    size_kb = os.path.getsize(p) / 1024.0
    return p, size_kb


def run_demo(iterations: int = 3, bench_runs: int = 30, pause: int = 3) -> None:
    print("AirEdge — short live demo starting.")
    model_path, size_kb = _get_model_path_and_size()
    if not model_path:
        print("No model found in models/. Run training or place a model file there.")
        return

    print(f"Using model: {model_path} ({size_kb:.1f} KB)")

    for i in range(iterations):
        print("\n" + "=" * 60)
        print(f"Iteration {i+1}/{iterations}: running local inference on 3 nodes...")

        # Each node runs inference on its local slice
        nodes = run_all_nodes(model_path=model_path)

        # Aggregate predictions (majority vote)
        agg = aggregate(nodes)
        print(f"Aggregated: {agg.get('aggregated_status')}  agreement={agg.get('agreement_score'):.2f}\n")

        # Quick per-node latency benchmark (small runs for demo speed)
        print("Running quick latency benchmark (short run)...")
        bench_results = []
        scaler_path = os.path.join(root, "models", "scaler.npz")
        for _ in nodes:
            br = run_latency_benchmark(model_path, scaler_path, runs=bench_runs)
            bench_results.append(br)

        # Show dashboard (rich if available)
        show_dashboard(nodes, agg, bench_results)

        # Talking points to present aloud during the demo
        print("\nTalking points:")
        print("- Each node inferred locally; no raw sensor data left the node.")
        print(f"- Aggregated label: {agg.get('aggregated_status')} (agreement {agg.get('agreement_score'):.2f}).")
        print("- Latency-based power score shown per node (proxy for efficiency).")

        if i < iterations - 1:
            print(f"\nPause {pause}s to explain these points...")
            time.sleep(pause)

    print("\nDemo complete.")


if __name__ == "__main__":
    # conservative defaults for a quick 60s-style demo
    run_demo(iterations=3, bench_runs=30, pause=3)
