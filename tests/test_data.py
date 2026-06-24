"""Tests for the data-loading and feature-engineering layer."""

from __future__ import annotations

import pandas as pd
import pytest

from tennis_analysis import data as D


def test_load_matches_from_dir(tmp_data_dir):
    df = D.load_matches(2023, 2024, data_dir=tmp_data_dir)
    assert len(df) == 240  # 120 per year * 2 years
    assert "winner_rank" in df.columns


def test_find_data_dir_missing(tmp_path, monkeypatch):
    # Run from an empty directory so the built-in relative candidates miss,
    # and patch the home-based candidate to also miss.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(D, "_DATA_DIR_CANDIDATES", (tmp_path / "none",))
    with pytest.raises(FileNotFoundError):
        D.find_data_dir(extra=tmp_path / "nope")


def test_find_data_dir_with_extra(tmp_data_dir):
    assert D.find_data_dir(extra=tmp_data_dir) == tmp_data_dir


def test_load_matches_drops_carpet(tmp_data_dir):
    # Inject a carpet row and confirm it is removed.
    p = tmp_data_dir / "atp_matches_2024.csv"
    df = pd.read_csv(p)
    df.loc[0, "surface"] = "Carpet"
    df.to_csv(p, index=False)

    out = D.load_matches(2024, 2024, data_dir=tmp_data_dir)
    assert "Carpet" not in out["surface"].unique()


def test_create_player_match_df_balanced_and_reproducible(matches):
    a = D.create_player_match_df(matches, seed=42)
    b = D.create_player_match_df(matches, seed=42)

    assert list(a["player1_won"]) == list(b["player1_won"])  # reproducible
    assert set(a["player1_won"].unique()) <= {0, 1}
    # Roughly balanced labels (coin flip), not all one class.
    frac = a["player1_won"].mean()
    assert 0.3 < frac < 0.7


def test_encode_surface(matches):
    pm = D.create_player_match_df(matches, seed=1)
    enc = D.encode_surface(pm)
    assert "surface" not in enc.columns
    surface_cols = [c for c in enc.columns if c.startswith("surface_")]
    # drop="first" -> n_unique - 1 columns
    assert len(surface_cols) == pm["surface"].nunique() - 1
    assert set(enc[surface_cols].iloc[0]).issubset({0, 1})


def test_add_diff_features(matches):
    pm = D.create_player_match_df(matches, seed=1)
    out = D.add_diff_features(pm)
    for col in ("rank_diff", "ht_diff", "age_diff"):
        assert col in out.columns
    assert (out["rank_diff"] == out["player1_rank"] - out["player2_rank"]).all()


def test_build_model_frame_clean(matches):
    df = D.build_model_frame(matches, seed=7)
    assert df.isnull().sum().sum() == 0
    assert "player1_won" in df.columns
    assert "rank_diff" in df.columns


def test_feature_columns_toggles(matches):
    df = D.build_model_frame(matches, seed=7)
    cols = D.feature_columns(df, ["rank_diff"], surfaces=True, height=True, age=True)
    assert "rank_diff" in cols
    assert "ht_diff" in cols and "age_diff" in cols
    assert any(c.startswith("surface_") for c in cols)
