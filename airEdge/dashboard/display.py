"""Simple CLI dashboard to show node status and aggregated result.

Uses `rich` if available, otherwise falls back to plain text table.
"""
from typing import List

import math


def _compute_power_score(avg_latency_ms: float) -> float:
    score = 1.0 - (avg_latency_ms / 100.0)
    return max(0.0, min(1.0, score))


def show_dashboard(nodes_results: List[dict], aggregation: dict, benchmarks: List[dict] | None = None) -> None:
    try:
        from rich.table import Table
        from rich.console import Console

        console = Console()
        table = Table(title="AirEdge Node Status")
        table.add_column("Node")
        table.add_column("AQI Status")
        table.add_column("Confidence")
        table.add_column("Latency (ms)")
        table.add_column("Power Score")

        for n in nodes_results:
            ps = _compute_power_score(n["avg_latency_ms"])
            table.add_row(
                n["node"], n["status"], f"{n["confidence"]:.3f}", f"{n["avg_latency_ms"]:.1f}", f"{ps:.3f}"
            )

        # aggregated
        table.add_row("—", "—", "—", "—", "—")
        table.add_row(
            "AGGREGATED",
            aggregation.get("aggregated_status", "?"),
            f"score={aggregation.get('agreement_score', 0):.2f}",
            "—",
            ("ANOMALY" if aggregation.get("anomaly") else "OK"),
        )

        console.print(table)

    except Exception:
        # fallback plain text
        print("Node | AQI Status | Confidence | Latency(ms) | PowerScore")
        for n in nodes_results:
            ps = _compute_power_score(n["avg_latency_ms"])
            print(f"{n['node']} | {n['status']} | {n['confidence']:.3f} | {n['avg_latency_ms']:.1f} | {ps:.3f}")
        print("---")
        print(f"AGGREGATED: {aggregation.get('aggregated_status')}  agreement={aggregation.get('agreement_score'):.2f} anomaly={aggregation.get('anomaly')}")


if __name__ == "__main__":
    sample_nodes = [
        {"node": "Node A", "status": "Good", "confidence": 0.85, "avg_latency_ms": 12.3},
        {"node": "Node B", "status": "Good", "confidence": 0.80, "avg_latency_ms": 15.0},
        {"node": "Node C", "status": "Moderate", "confidence": 0.60, "avg_latency_ms": 18.5},
    ]
    from aggregator.federated_aggregator import aggregate

    agg = aggregate(sample_nodes)
    show_dashboard(sample_nodes, agg)
