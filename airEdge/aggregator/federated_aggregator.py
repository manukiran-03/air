"""Lightweight aggregator that performs a majority-vote consensus over node labels."""
from collections import Counter
from typing import List


def aggregate(nodes_results: List[dict]) -> dict:
    statuses = [n["status"] for n in nodes_results]
    counts = Counter(statuses)
    most_common, count = counts.most_common(1)[0]
    agreement_score = count / len(statuses)
    anomaly = not all(s == statuses[0] for s in statuses)
    return {
        "aggregated_status": most_common,
        "agreement_score": agreement_score,
        "anomaly": anomaly,
    }


if __name__ == "__main__":
    # quick self-check
    sample = [{"status": "Good"}, {"status": "Moderate"}, {"status": "Good"}]
    print(aggregate(sample))
