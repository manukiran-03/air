# AirEdge — Edge AI AQI Monitoring (On-device only)

Project demonstrating an on-device Air Quality Index (AQI) classification pipeline across distributed edge nodes.

Features
- Synthetic sensor data generator (PM2.5, CO2, VOC, temp, humidity)
- Tiny MLP exported to TensorFlow Lite for on-device inference
- Simulated 3 edge nodes — independent local inference (no raw-data sharing)
- Lightweight majority-vote aggregator
- Latency-based power score benchmark
- CLI dashboard with `rich` fallback

Quickstart

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Run the full demo (generate data, train, run nodes, aggregate, display):

```bash
python main.py
```

If you already have a TFLite model, skip training:

```bash
python main.py --skip-train
```

Architecture (ASCII)

airEdge/
├─ data/                    # synthetic data generator + CSV
├─ models/                  # exported aqi_classifier.tflite + scaler.npz
├─ training/                # training script to export TFLite
├─ edge_node/               # each node loads TFLite and infers locally
├─ aggregator/              # majority vote consensus
├─ dashboard/               # CLI table (rich) or plain text
└─ benchmarks/              # latency & power estimation

Constraints checklist
- On-device only: ✅ (nodes load local TFLite)
- Model size: asserted < 50MB during export
- Latency: average latency asserted < 100ms (benchmark)
- No cloud APIs or HTTP calls: ✅

Notes
- Training requires `tensorflow` to be installed for TFLite conversion. If TF is not available, place a TFLite model at `models/aqi_classifier.tflite` and run with `--skip-train`.
