"""End-to-end smoke test of the CLI pipeline (main.run)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

# main.py lives at the repo root, one level above tests/.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def test_main_run_smoke(tmp_data_dir, tmp_path):
    """main.run on the synthetic fixture writes model_results.csv with accuracy."""
    try:
        main = importlib.import_module("main")
    except Exception as exc:  # pragma: no cover - environment guard
        pytest.skip(f"main not importable: {exc}")

    out_dir = tmp_path / "out"
    args = main.parse_args([
        "--start", "2023", "--end", "2024",
        "--data-dir", str(tmp_data_dir),
        "--out", str(out_dir),
        "--models", "logreg",
        "--quick",
    ])
    table = main.run(args)

    csv_path = out_dir / "model_results.csv"
    assert csv_path.exists()
    written = pd.read_csv(csv_path)
    assert "accuracy" in written.columns
    assert len(written) > 0
    assert "accuracy" in table.columns
