"""Data loading, cleaning and feature engineering for ATP match data.

The raw data are Jeff Sackmann's ``atp_matches_<year>.csv`` files
(https://github.com/JeffSackmann/tennis_atp). Each row is one match, recorded
from the *winner's* perspective (``winner_*`` / ``loser_*`` columns), which is
useless for training a classifier directly. We therefore randomly relabel each
match into a neutral ``player1`` / ``player2`` frame with a binary
``player1_won`` target.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# Where the per-year CSVs may live, relative to the project root.
_DATA_DIR_CANDIDATES = (
    Path(".cache") / "tennis_atp",
    Path("tennis_atp"),
    Path("data") / "tennis_atp",
    Path.home() / ".cache" / "tennis_atp",
)

DEFAULT_START_YEAR = 2000
DEFAULT_END_YEAR = 2024

# Columns we carry through the modelling pipeline.
_BASE_NUMERIC = ["winner_rank", "loser_rank", "winner_age", "loser_age",
                 "winner_ht", "loser_ht"]


def find_data_dir(extra: Path | None = None) -> Path:
    """Return the first existing directory that contains the ATP CSVs.

    Parameters
    ----------
    extra:
        An optional directory to check before the built-in candidates. This is
        what lets a caller (e.g. the CLI ``--data-dir`` flag) override the
        search.
    """
    candidates: list[Path] = []
    if extra is not None:
        candidates.append(Path(extra))
    candidates.extend(_DATA_DIR_CANDIDATES)

    for d in candidates:
        # A directory is "the data dir" if it has at least one matches CSV.
        if d.is_dir() and any(d.glob("atp_matches_*.csv")):
            return d

    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not locate the ATP match CSVs. Looked in:\n  "
        f"{searched}\n"
        "Clone Jeff Sackmann's tennis_atp repo into '.cache/tennis_atp' "
        "(or pass an explicit data directory)."
    )


def load_year(year: int, data_dir: Path) -> pd.DataFrame:
    """Load a single ``atp_matches_<year>.csv`` file."""
    path = Path(data_dir) / f"atp_matches_{year}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing match file: {path}")
    return pd.read_csv(path)


def load_matches(
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    data_dir: Path | None = None,
    drop_carpet: bool = True,
) -> pd.DataFrame:
    """Load and concatenate singles matches over a range of years.

    Parameters
    ----------
    start_year, end_year:
        Inclusive year range.
    data_dir:
        Directory holding the CSVs. If ``None`` it is auto-discovered.
    drop_carpet:
        Carpet courts were phased out in 2009 and are sparse, so they are
        dropped by default (matching the notebook).
    """
    if data_dir is None:
        data_dir = find_data_dir()
    data_dir = Path(data_dir)

    frames = [load_year(y, data_dir) for y in range(start_year, end_year + 1)]
    df = pd.concat(frames, ignore_index=True)

    if drop_carpet and "surface" in df.columns:
        df = df[df["surface"] != "Carpet"]

    return df.reset_index(drop=True)


def create_player_match_df(df: pd.DataFrame, seed: int | None = 42) -> pd.DataFrame:
    """Convert winner/loser rows into a symmetric player1/player2 frame.

    For each match we flip a coin: with probability 0.5 the actual winner
    becomes ``player1`` (and ``player1_won == 1``), otherwise the loser becomes
    ``player1`` (``player1_won == 0``). This removes the trivial "the winner is
    always player1" leak.

    Using a fixed ``seed`` keeps the relabelling reproducible.
    """
    rng = random.Random(seed)

    rows = []
    for _, row in df.iterrows():
        if rng.random() > 0.5:
            p1, p2 = "winner", "loser"
            player1_won = 1
        else:
            p1, p2 = "loser", "winner"
            player1_won = 0

        rows.append(
            {
                "surface": row["surface"],
                "player1_id": row[f"{p1}_id"],
                "player2_id": row[f"{p2}_id"],
                "player1_rank": row[f"{p1}_rank"],
                "player2_rank": row[f"{p2}_rank"],
                "player1_age": row[f"{p1}_age"],
                "player2_age": row[f"{p2}_age"],
                "player1_ht": row[f"{p1}_ht"],
                "player2_ht": row[f"{p2}_ht"],
                "player1_won": player1_won,
            }
        )

    return pd.DataFrame(rows)


def encode_surface(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the ``surface`` column (drop-first to avoid collinearity).

    Returns a new frame with the ``surface`` column replaced by
    ``surface_<value>`` indicator columns.
    """
    enc = OneHotEncoder(drop="first", sparse_output=False)
    encoded = enc.fit_transform(df[["surface"]])
    encoded_df = pd.DataFrame(
        encoded,
        columns=enc.get_feature_names_out(["surface"]),
        index=df.index,
    ).astype(int)

    out = df.drop(columns=["surface"])
    return pd.concat([out, encoded_df], axis=1)


def add_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add player1-minus-player2 difference features used by the models."""
    df = df.copy()
    df["rank_diff"] = df["player1_rank"] - df["player2_rank"]
    df["ht_diff"] = df["player1_ht"] - df["player2_ht"]
    df["age_diff"] = df["player1_age"] - df["player2_age"]
    return df


def build_model_frame(
    raw: pd.DataFrame,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Full feature pipeline: relabel -> drop NaNs -> encode -> diff features.

    This is the single entry point the CLI and tests use so the ordering of
    steps (which mattered and was easy to get wrong in the notebook) lives in
    exactly one place.
    """
    model_df = create_player_match_df(raw, seed=seed)
    # Drop rows with missing rank/age/height so every model sees clean inputs.
    model_df = model_df.dropna().reset_index(drop=True)
    model_df = encode_surface(model_df)
    model_df = add_diff_features(model_df)
    return model_df


def feature_columns(
    df: pd.DataFrame,
    base: Sequence[str],
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
) -> list[str]:
    """Assemble the list of feature columns for a given configuration."""
    cols = list(base)
    if surfaces:
        cols += [c for c in df.columns if c.startswith("surface_")]
    if height:
        cols += ["ht_diff"]
    if age:
        cols += ["age_diff"]
    return cols
