"""Launcher for the Streamlit ATP results dashboard.

Run from the repo root::

    streamlit run dashboard_app.py --server.port 4830

This thin wrapper puts ``src`` on the path and executes the dashboard module,
so it works without installing the package.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Execute the dashboard module as if it were the main script. Streamlit imports
# this file, and the dashboard's module-level main() call renders the page.
runpy.run_module("tennis_analysis.dashboard", run_name="__main__")
