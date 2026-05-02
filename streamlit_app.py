"""Streamlit entrypoint for Streamlit Cloud.

This file executes the app located at `airEdge/ui/app.py` so Streamlit
Cloud can detect and run the app from the repository root.
"""
import os
import sys
from importlib import util

ROOT = os.path.dirname(__file__)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

app_path = os.path.join(ROOT, "airEdge", "ui", "app.py")
if not os.path.exists(app_path):
    raise FileNotFoundError(f"Cannot find app at {app_path}")

spec = util.spec_from_file_location("airEdge.ui.app", app_path)
module = util.module_from_spec(spec)
spec.loader.exec_module(module)
