"""Tests for plotting helpers (smoke tests that files are produced)."""

from __future__ import annotations

from tennis_analysis import data as D
from tennis_analysis import models as M
from tennis_analysis import plots as P


def test_lower_rank_win_rate(matches):
    rates = P.lower_rank_win_rate(matches)
    assert not rates.empty
    assert (rates >= 0).all() and (rates <= 1).all()


def test_plot_surface_saves(matches, tmp_path):
    out = tmp_path / "surface.png"
    P.plot_lower_rank_win_percentages(matches, out_path=out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_accuracy_saves(matches, tmp_path):
    df = D.build_model_frame(matches, seed=7)
    results = [
        M.train_logistic(df, surfaces=True),
        M.train_logistic(df, use_rank_diff=True, surfaces=True),
    ]
    out = tmp_path / "acc.png"
    P.plot_accuracy_comparison(results, out_path=out)
    assert out.exists() and out.stat().st_size > 0
