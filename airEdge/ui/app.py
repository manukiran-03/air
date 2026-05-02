import os
import sys
import time
from typing import List

import pandas as pd
import altair as alt
import streamlit as st
import inspect

# make project root importable
HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from edge_node.node_inference import run_all_nodes
from aggregator.federated_aggregator import aggregate
from benchmarks.latency_power_test import run_latency_benchmark
from report.generate_pdf import generate_pdf


def compute_power_score(avg_latency_ms: float) -> float:
    score = 1.0 - (avg_latency_ms / 100.0)
    return max(0.0, min(1.0, score))


def get_model_path():
    tflite = os.path.join(ROOT, "models", "aqi_classifier.tflite")
    onnx = os.path.join(ROOT, "models", "aqi_classifier.onnx")
    if os.path.exists(tflite):
        return tflite
    if os.path.exists(onnx):
        return onnx
    return None


def make_report(nodes: List[dict], agg: dict, bench_results: List[dict], model_path: str) -> str:
    model_size_kb = os.path.getsize(model_path) / 1024.0 if model_path and os.path.exists(model_path) else 0
    lines = [
        "# AirEdge — Demo Report",
        "",
        f"**Model:** {os.path.basename(model_path) if model_path else 'N/A'} ({model_size_kb:.1f} KB)",
        "",
        "## Aggregated Result",
        f"- Aggregated status: **{agg.get('aggregated_status')}**",
        f"- Agreement score: **{agg.get('agreement_score'):.2f}**",
        "",
        "## Node Results",
    ]

    for n, b in zip(nodes, bench_results):
        lines += [
            f"- **{n['node']}**: status={n['status']}, confidence={n['confidence']:.3f}, avg_latency_ms={n['avg_latency_ms']:.2f}, power_score={compute_power_score(n['avg_latency_ms']):.3f}",
            f"  - benchmark: avg={b.get('avg_ms', 0):.3f} ms (min={b.get('min_ms', 0):.3f}, max={b.get('max_ms', 0):.3f}), latency_score={b.get('latency_score', 0):.3f}",
        ]

    lines += ["", "## Notes", "- All inference is local to nodes (no raw data shared).", "- Power score is a latency-based proxy: 1 - (avg_ms/100)."]
    return "\n".join(lines)


st.set_page_config(page_title="AirEdge Dashboard", layout="wide", page_icon="🌬️")
st.markdown(
        """
        <style>
            /* Background and general text color for contrast (avoid forcing interactive elements) */
            .stApp { background: linear-gradient(180deg, #ffffff 0%, #f7fbff 100%); }
            .stApp, .stApp p, .stApp span, .stApp div, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #0b2b48 !important; }
            /* Make metric values more visible */
            .stMetricValue, .stMetricLabel, .stMetricDelta { color: #0b2b48 !important; }
            /* Improve sidebar contrast */
            .css-1d391kg { background-color: #1f2937 !important; }

            /* Global main-area buttons: white text on accent background for legibility */
            .stButton>button, .stButton>button * , .stDownloadButton>button, .stDownloadButton>button * { color: #ffffff !important; }

            /* Sidebar: make general sidebar text white and remove any highlighted background on markdown/text elements */
            [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] .stMarkdown *,
            [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
            [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
            [data-testid="stSidebar"] code, [data-testid="stSidebar"] mark {
                color: #ffffff !important;
                background: transparent !important;
            }

            /* Sidebar buttons: dark text on white background (placed after global button rule to override it) */
            [data-testid="stSidebar"] .stButton>button, [data-testid="stSidebar"] .stButton>button * ,
            [data-testid="stSidebar"] .stDownloadButton>button, [data-testid="stSidebar"] .stDownloadButton>button * {
                color: #0b2b48 !important;
                background-color: #ffffff !important;
                border: 1px solid rgba(0,0,0,0.06) !important;
            }

            /* Link / code badges smaller and hidden where not needed */
            .stCaption { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
)

# Hero header
st.markdown(
    "<h1 style='color:#0b2b48; margin:0'>AirEdge</h1><p style='color:#3c5f8a; margin:0 0 16px 0; font-size:18px'>Air Quality Monitoring — Distributed On-device Inference & Federated Consensus</p>",
    unsafe_allow_html=True,
)

model_path = get_model_path()
scaler_path = os.path.join(ROOT, "models", "scaler.npz")

# initialize placeholders for last run
nodes = None
agg = None
bench_results = None

# Landing hero / instructions
st.markdown(
    """
    ## On-device AQI Monitoring

    Distributed intelligence across 3 simulated edge nodes — privacy-preserving
    (no raw sensor data leaves nodes), lightweight consensus, and latency-based
    power proxy. Use the sidebar controls to run inference and generate reports.
    """
)
if not model_path:
    st.warning("No model found. Run training or place a .tflite/.onnx model in models/. ")

with st.sidebar:
    st.header("Controls")
    st.write("Model: ", os.path.basename(model_path) if model_path else "(none)")
    if model_path:
        st.write(f"Size: {os.path.getsize(model_path)/1024.0:.1f} KB")

    run_once = st.button("Run inference once")
    run_benchmark = st.button("Run benchmark (per-node)")
    bench_runs = st.slider("Benchmark runs", 10, 500, 100)
    live_demo = st.button("Run short live demo (3 iters)")
    auto_refresh = st.checkbox("Auto-refresh", value=False)
    refresh_interval = st.slider("Refresh interval (s)", 1, 10, 3)
    gen_report = st.button("Generate report (Markdown)")
    gen_pdf = st.button("Generate & download report (PDF)")

    st.markdown("---")

placeholder_table = st.empty()
placeholder_metrics = st.empty()
placeholder_charts = st.empty()


def _render(nodes, agg, bench_results):
    # Top metrics (columns per node)
    cols = st.columns(len(nodes))
    for col, n, b in zip(cols, nodes, bench_results if bench_results else [{}] * len(nodes)):
        col.subheader(n.get("node", "Node"))
        col.metric("AQI", n.get("status", "-"))
        col.metric("Confidence", f"{n.get('confidence', 0):.3f}")
        col.metric("Latency (ms)", f"{n.get('avg_latency_ms', 0):.2f}")

    # Table view
    df = pd.DataFrame(nodes)
    if not df.empty:
        df = df[["node", "status", "confidence", "avg_latency_ms", "samples"]]
        df = df.rename(columns={"avg_latency_ms": "latency_ms"})
        df["power_score"] = df["latency_ms"].apply(compute_power_score)
        placeholder_table.subheader("Node Status")
        placeholder_table.dataframe(df, use_container_width=True)

    # Benchmark chart
    if bench_results:
        bench_df = pd.DataFrame(bench_results)
        # add node names
        bench_df["node"] = [n.get("node", f"Node{i}") for i, n in enumerate(nodes)]
        chart = alt.Chart(bench_df).mark_bar().encode(
            x=alt.X("node:N", title="Node"),
            y=alt.Y("avg_ms:Q", title="Avg latency (ms)"),
            color=alt.Color("avg_ms:Q", scale=alt.Scale(scheme="greens")),
            tooltip=["node", "avg_ms", "min_ms", "max_ms"],
        )
        placeholder_charts.subheader("Benchmark: avg latency per node")
        placeholder_charts.altair_chart(chart, use_container_width=True)

    st.markdown("---")
    st.write(f"**Aggregated:** {agg.get('aggregated_status')} — agreement {agg.get('agreement_score'):.2f}")


# show a friendly preview on the landing page so it's not empty
if nodes is None:
    sample_nodes = [
        {"node": "Node A", "status": "—", "confidence": 0.0, "avg_latency_ms": 0.0, "samples": 0},
        {"node": "Node B", "status": "—", "confidence": 0.0, "avg_latency_ms": 0.0, "samples": 0},
        {"node": "Node C", "status": "—", "confidence": 0.0, "avg_latency_ms": 0.0, "samples": 0},
    ]
    sample_agg = {"aggregated_status": "—", "agreement_score": 0.0}
    sample_bench = []
    st.info("Preview: click 'Run inference once' to populate live results")
    _render(sample_nodes, sample_agg, sample_bench)

if run_once or run_benchmark or live_demo or auto_refresh:
    if not model_path:
        st.error("No model found in models/. Place a .tflite or .onnx file there or train first.")
    else:
        iters = 3 if live_demo else 1
        # run iterations (or single run)
        for i in range(iters):
            with st.spinner(f"Iteration {i+1}/{iters}: running inference..."):
                nodes = run_all_nodes(model_path=model_path)
                agg = aggregate(nodes)

            bench_results = []
            scaler_path = os.path.join(ROOT, "models", "scaler.npz")
            if run_benchmark or live_demo or auto_refresh:
                with st.spinner("Running quick per-node benchmark..."):
                    for _ in nodes:
                        br = run_latency_benchmark(model_path, scaler_path, runs=bench_runs)
                        bench_results.append(br)

            _render(nodes, agg, bench_results)

            # generate / download report
            if gen_report:
                report_md = make_report(nodes, agg, bench_results or [{}] * len(nodes), model_path)
                st.download_button("Download report (Markdown)", data=report_md, file_name="AirEdge_report.md", mime="text/markdown")

            if gen_pdf:
                # write the markdown to file then convert
                report_md = make_report(nodes, agg, bench_results or [{}] * len(nodes), model_path)
                report_path = os.path.join(ROOT, "report", "AirEdge_report.md")
                os.makedirs(os.path.dirname(report_path), exist_ok=True)
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(report_md)
                pdf_path = generate_pdf(md_path=report_path)
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                st.download_button("Download report (PDF)", data=pdf_bytes, file_name="AirEdge_report.pdf", mime="application/pdf")

            if auto_refresh:
                time.sleep(refresh_interval)
                st.experimental_rerun()

        st.success("Run complete")

# If user clicked report buttons without running, perform a quick preview run
if (gen_report or gen_pdf) and not (run_once or run_benchmark or live_demo or auto_refresh):
    if not model_path:
        st.error("No model found in models/. Place a .tflite or .onnx file there or train first.")
    else:
        # quick preview sample to build a report
        if nodes is None:
            with st.spinner("Preparing quick preview for report..."):
                sig = inspect.signature(run_all_nodes)
                if "sample_n" in sig.parameters:
                    nodes = run_all_nodes(model_path=model_path, sample_n=30)
                else:
                    nodes = run_all_nodes(model_path=model_path)
                agg = aggregate(nodes)
                bench_results = []
                for _ in nodes:
                    bench_results.append(run_latency_benchmark(model_path, scaler_path, runs=min(50, bench_runs)))

        report_md = make_report(nodes, agg, bench_results or [{}] * len(nodes), model_path)
        if gen_report:
            st.download_button("Download report (Markdown)", data=report_md, file_name="AirEdge_report.md", mime="text/markdown")

        if gen_pdf:
            report_path = os.path.join(ROOT, "report", "AirEdge_report.md")
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_md)
            pdf_path = generate_pdf(md_path=report_path)
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            st.download_button("Download report (PDF)", data=pdf_bytes, file_name="AirEdge_report.pdf", mime="application/pdf")

st.markdown("---")
st.write("")
