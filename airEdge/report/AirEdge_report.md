# AirEdge — Demo Report

**Model:** aqi_classifier.onnx (4.5 KB)

## Aggregated Result
- Aggregated status: **Good**
- Agreement score: **1.00**

## Node Results
- **Node A**: status=Good, confidence=0.548, avg_latency_ms=0.22, power_score=0.998
  - benchmark: avg=0.109 ms (min=0.092, max=0.195), latency_score=0.999
- **Node B**: status=Good, confidence=0.664, avg_latency_ms=0.11, power_score=0.999
  - benchmark: avg=0.100 ms (min=0.083, max=0.139), latency_score=0.999
- **Node C**: status=Good, confidence=0.658, avg_latency_ms=0.10, power_score=0.999
  - benchmark: avg=0.110 ms (min=0.080, max=0.168), latency_score=0.999

## Notes
- All inference is local to nodes (no raw data shared).
- Power score is a latency-based proxy: 1 - (avg_ms/100).