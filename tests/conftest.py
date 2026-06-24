"""Shared pytest fixtures: a tiny synthetic ATP-style match frame.

We deliberately do NOT depend on the full dataset. The fixture mimics the
column schema of Jeff Sackmann's ``atp_matches_*.csv`` files closely enough to
exercise the loading, cleaning, encoding and modelling code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make the src/ package importable during tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _make_matches(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic match frame where the better-ranked player wins
    more often, so models should beat 0.5 accuracy."""
    rng = np.random.default_rng(seed)
    surfaces = rng.choice(["Hard", "Clay", "Grass"], size=n, p=[0.5, 0.35, 0.15])

    rows = []
    for i in range(n):
        ra = int(rng.integers(1, 200))
        rb = int(rng.integers(1, 200))
        # Better (lower) rank wins with high probability -> learnable signal.
        better_wins = rng.random() < 0.8
        if (ra < rb) == better_wins:
            w_rank, l_rank = ra, rb
        else:
            w_rank, l_rank = rb, ra

        rows.append(
            {
                "surface": surfaces[i],
                "winner_id": 1000 + i,
                "loser_id": 5000 + i,
                "winner_name": f"W{i}",
                "loser_name": f"L{i}",
                "winner_rank": w_rank,
                "loser_rank": l_rank,
                "winner_rank_points": 8000 - w_rank * 10,
                "loser_rank_points": 8000 - l_rank * 10,
                "winner_age": round(float(rng.uniform(18, 38)), 1),
                "loser_age": round(float(rng.uniform(18, 38)), 1),
                "winner_ht": int(rng.integers(175, 205)),
                "loser_ht": int(rng.integers(175, 205)),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def matches() -> pd.DataFrame:
    return _make_matches()


@pytest.fixture
def tmp_data_dir(tmp_path) -> Path:
    """Write a couple of synthetic year CSVs to a temp data dir."""
    d = tmp_path / "tennis_atp"
    d.mkdir()
    for year in (2023, 2024):
        df = _make_matches(n=120, seed=year)
        df.to_csv(d / f"atp_matches_{year}.csv", index=False)
    return d
