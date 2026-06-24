"""Data-leakage regression tests.

These guard against the classic ways outcome information sneaks into the
features of a match-prediction model:

* the relabel must actually randomise winner/loser ordering;
* a chronological split must never train on matches that happen after the
  test matches;
* the feature set must never contain post-match columns;
* a missing surface must drop the row rather than create a spurious indicator.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from tennis_analysis import data as D
from tennis_analysis import models as M


# Columns that are only known *after* the match is over. None of these may ever
# appear in the modelling frame.
POST_MATCH = {
    "minutes", "score", "round",
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
}

# Everything the pipeline is allowed to emit (pre-match attributes + targets +
# engineered diffs + one-hot surfaces, which are checked separately).
ALLOWED_NON_SURFACE = {
    "player1_id", "player2_id",
    "player1_rank", "player2_rank",
    "player1_age", "player2_age",
    "player1_ht", "player2_ht",
    "player1_rank_points", "player2_rank_points",
    "player1_hand", "player2_hand",
    "player1_lefty", "player2_lefty", "hand_matchup_diff",
    "tourney_date", "year",
    "player1_won",
    "rank_diff", "ht_diff", "age_diff", "log_rank_diff", "rank_points_diff",
}


def test_relabel_symmetry_balanced_large_frame():
    """The random relabel must shuffle: label mean ~0.5, both classes present."""
    from tests.conftest import _make_matches  # type: ignore

    big = _make_matches(n=2000, seed=123)
    out = D.build_model_frame(big, seed=99)

    labels = out["player1_won"]
    assert set(labels.unique()) <= {0, 1}
    assert labels.nunique() == 2, "relabel collapsed to a single class"
    # With 2000 coin flips the mean is tightly concentrated around 0.5.
    assert 0.45 < labels.mean() < 0.55


def test_relabel_not_predictable_from_ordering():
    """player1_won must not be a deterministic function of rank ordering.

    If player1 were always the winner, player1_rank < player2_rank would
    predict the label perfectly. The relabel breaks that.
    """
    from tests.conftest import _make_matches  # type: ignore

    big = _make_matches(n=2000, seed=7)
    out = D.build_model_frame(big, seed=11)
    p1_better = (out["player1_rank"] < out["player2_rank"]).astype(int)
    agreement = (p1_better == out["player1_won"]).mean()
    # Should be near the underlying signal (~0.8 win rate for better player),
    # never 1.0 (which would mean the ordering leaks the label perfectly).
    assert agreement < 0.95


def test_time_split_no_temporal_overlap(matches_with_date):
    """The chronological split's max train date <= min test date."""
    df = D.build_model_frame(matches_with_date, seed=5)
    assert "tourney_date" in df.columns

    cols = ["rank_diff"]
    X_train, X_test, y_train, y_test = M._split(df, cols, time_split=True)

    train_dates = df.loc[X_train.index, "tourney_date"]
    test_dates = df.loc[X_test.index, "tourney_date"]

    assert train_dates.max() <= test_dates.min(), "future leaked into train set"
    # Sanity: the split actually held something out on each side.
    assert len(X_train) > 0 and len(X_test) > 0


def test_time_split_falls_back_without_date(matches):
    """No date column -> time split warns and falls back to random."""
    df = D.build_model_frame(matches, seed=3)
    assert "tourney_date" not in df.columns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X_train, X_test, _, _ = M._split(df, ["rank_diff"], time_split=True)
    assert any("time_split" in str(w.message) for w in caught)
    assert len(X_train) > 0 and len(X_test) > 0


def test_train_logistic_time_split_runs(matches_with_date):
    """split='time' is wired through train_logistic and tags the result."""
    df = D.build_model_frame(matches_with_date, seed=5)
    res = M.train_logistic(df, use_rank_diff=True, split="time")
    assert res.split == "time"
    assert 0.0 <= res.accuracy <= 1.0


def test_feature_frame_has_no_post_match_columns(matches):
    """Guard against future leakage: no post-match column in the frame."""
    df = D.build_model_frame(matches, seed=7)
    leaked = POST_MATCH & set(df.columns)
    assert not leaked, f"post-match (leaky) columns present: {leaked}"

    # Every non-surface column must be in the allowed pre-match set.
    non_surface = {c for c in df.columns if not c.startswith("surface_")}
    unexpected = non_surface - ALLOWED_NON_SURFACE
    assert not unexpected, f"unexpected columns in frame: {unexpected}"


def test_no_surface_nan_column_and_rows_dropped(matches):
    """NaN surfaces are dropped; no 'surface_nan' indicator is created."""
    dirty = matches.copy()
    dirty.loc[dirty.index[:10], "surface"] = np.nan
    n_nan = dirty["surface"].isna().sum()
    assert n_nan > 0

    df = D.build_model_frame(dirty, seed=7)
    assert "surface_nan" not in df.columns
    assert not any(c == "surface_nan" or c.endswith("_nan")
                   for c in df.columns)
    # The dropped rows mean fewer rows than the clean frame would have.
    clean = D.build_model_frame(matches, seed=7)
    assert len(df) == len(clean) - n_nan
