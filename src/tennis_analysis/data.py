"""Data loading, cleaning and feature engineering for ATP match data.

The raw data are Jeff Sackmann's ``atp_matches_<year>.csv`` files
(https://github.com/JeffSackmann/tennis_atp). Each row is one match, recorded
from the *winner's* perspective (``winner_*`` / ``loser_*`` columns), which is
useless for training a classifier directly. We therefore randomly relabel each
match into a neutral ``player1`` / ``player2`` frame with a binary
``player1_won`` target.

Only attributes that are *known before the ball is struck* (rank, rank points,
age, height, surface, handedness) are turned into features. Post-match columns
(scores, aces, double faults, serve stats, minutes, ...) are deliberately
ignored: using them would leak the outcome into the inputs.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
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

# Raw columns that MUST exist for the pipeline to work at all.
_REQUIRED_RAW = ("surface", "winner_id", "loser_id",
                 "winner_rank", "loser_rank")

# Core player-match features that must be non-null for a row to be usable.
# (rank_points / hand / date are optional and handled gracefully.)
_CORE_FEATURES = ("player1_rank", "player2_rank",
                  "player1_age", "player2_age",
                  "player1_ht", "player2_ht")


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


def _validate_required_columns(df: pd.DataFrame) -> None:
    """Raise a clear error if the raw frame is missing essential columns."""
    missing = [c for c in _REQUIRED_RAW if c not in df.columns]
    if missing:
        raise ValueError(
            "Raw match frame is missing required columns: "
            f"{missing}. Got columns: {list(df.columns)}"
        )


def _parse_tourney_date(s: pd.Series) -> pd.Series:
    """Parse the ``tourney_date`` (YYYYMMDD int) column into datetimes.

    Invalid / missing values become ``NaT`` rather than raising.
    """
    return pd.to_datetime(
        pd.to_numeric(s, errors="coerce").astype("Int64").astype("string"),
        format="%Y%m%d",
        errors="coerce",
    )


def create_player_match_df(df: pd.DataFrame, seed: int | None = 42) -> pd.DataFrame:
    """Convert winner/loser rows into a symmetric player1/player2 frame.

    For each match we flip a coin: with probability 0.5 the actual winner
    becomes ``player1`` (and ``player1_won == 1``), otherwise the loser becomes
    ``player1`` (``player1_won == 0``). This removes the trivial "the winner is
    always player1" leak.

    Using a fixed ``seed`` keeps the relabelling reproducible.

    Optional raw columns are carried through symmetrically when present:

    * ``winner_rank_points`` / ``loser_rank_points`` -> ``playerN_rank_points``
    * ``winner_hand`` / ``loser_hand``               -> ``playerN_hand``
    * ``tourney_date`` (YYYYMMDD)                     -> ``tourney_date`` (datetime)
                                                         and ``year`` (Int64)

    They are handled gracefully (simply omitted) when absent, so the synthetic
    test fixture - which has no date/hand columns - still works.
    """
    _validate_required_columns(df)
    rng = random.Random(seed)

    has_points = {"winner_rank_points", "loser_rank_points"} <= set(df.columns)
    has_hand = {"winner_hand", "loser_hand"} <= set(df.columns)
    has_date = "tourney_date" in df.columns

    # Reproducible per-row coin flips. player1_is_winner[i] == True means the
    # actual winner is mapped to player1 (label 1).
    flips = [rng.random() > 0.5 for _ in range(len(df))]
    player1_is_winner = np.asarray(flips, dtype=bool)

    def pick(winner_col: str, loser_col: str) -> np.ndarray:
        """Vectorised selection between winner/loser columns per the coin flip."""
        return np.where(player1_is_winner,
                        df[winner_col].to_numpy(),
                        df[loser_col].to_numpy())

    def pick_rev(winner_col: str, loser_col: str) -> np.ndarray:
        """player2 gets the opposite side of the flip."""
        return np.where(player1_is_winner,
                        df[loser_col].to_numpy(),
                        df[winner_col].to_numpy())

    data: dict[str, np.ndarray] = {
        "surface": df["surface"].to_numpy(),
        "player1_id": pick("winner_id", "loser_id"),
        "player2_id": pick_rev("winner_id", "loser_id"),
        "player1_rank": pick("winner_rank", "loser_rank"),
        "player2_rank": pick_rev("winner_rank", "loser_rank"),
    }

    # Age / height are present in both real data and the fixture.
    for attr in ("age", "ht"):
        wc, lc = f"winner_{attr}", f"loser_{attr}"
        if wc in df.columns and lc in df.columns:
            data[f"player1_{attr}"] = pick(wc, lc)
            data[f"player2_{attr}"] = pick_rev(wc, lc)

    if has_points:
        data["player1_rank_points"] = pick("winner_rank_points", "loser_rank_points")
        data["player2_rank_points"] = pick_rev("winner_rank_points", "loser_rank_points")

    if has_hand:
        data["player1_hand"] = pick("winner_hand", "loser_hand")
        data["player2_hand"] = pick_rev("winner_hand", "loser_hand")

    data["player1_won"] = player1_is_winner.astype(int)

    out = pd.DataFrame(data)

    if has_date:
        parsed = _parse_tourney_date(df["tourney_date"]).to_numpy()
        out["tourney_date"] = parsed
        out["year"] = pd.Series(parsed, index=out.index).dt.year.astype("Int64")

    return out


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
    """Add player1-minus-player2 difference features used by the models.

    Always adds ``rank_diff``. Adds ``ht_diff`` / ``age_diff`` when those
    attributes are present. When rank-points are present it also adds
    ``rank_points_diff`` and ``log_rank_diff`` (difference of log ranks, which
    compresses the long tail of weak ranks and is often more predictive than
    the raw rank gap). When handedness is present it adds ``player1_lefty`` /
    ``player2_lefty`` indicators and a ``hand_matchup_diff`` feature.

    All additions beyond ``rank_diff`` are guarded so this function is safe to
    call on frames missing the optional columns.
    """
    df = df.copy()
    df["rank_diff"] = df["player1_rank"] - df["player2_rank"]

    if "player1_ht" in df.columns and "player2_ht" in df.columns:
        df["ht_diff"] = df["player1_ht"] - df["player2_ht"]
    if "player1_age" in df.columns and "player2_age" in df.columns:
        df["age_diff"] = df["player1_age"] - df["player2_age"]

    # log-rank difference: log of rank is more linearly related to skill than
    # raw rank. Ranks are >= 1 so log is well defined; guard non-positive.
    p1r = df["player1_rank"].astype(float)
    p2r = df["player2_rank"].astype(float)
    df["log_rank_diff"] = np.log(p1r.clip(lower=1)) - np.log(p2r.clip(lower=1))

    if "player1_rank_points" in df.columns and "player2_rank_points" in df.columns:
        df["rank_points_diff"] = (
            df["player1_rank_points"] - df["player2_rank_points"]
        )

    if "player1_hand" in df.columns and "player2_hand" in df.columns:
        p1_lefty = (df["player1_hand"].astype("string").str.upper() == "L")
        p2_lefty = (df["player2_hand"].astype("string").str.upper() == "L")
        df["player1_lefty"] = p1_lefty.astype(int)
        df["player2_lefty"] = p2_lefty.astype(int)
        # +1 only player1 lefty, -1 only player2 lefty, 0 if same handedness.
        df["hand_matchup_diff"] = df["player1_lefty"] - df["player2_lefty"]

    return df


def build_model_frame(
    raw: pd.DataFrame,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Full feature pipeline: relabel -> drop NaNs -> encode -> diff features.

    This is the single entry point the CLI and tests use so the ordering of
    steps (which mattered and was easy to get wrong in the notebook) lives in
    exactly one place.

    Robustness note: we only drop rows on the *core* features actually used by
    every model (ranks, age, height). Optional columns such as
    ``rank_points`` (often NaN for older years) or ``hand`` are NOT part of the
    dropna subset, so one mostly-empty optional column can never wipe out the
    whole frame.
    """
    model_df = create_player_match_df(raw, seed=seed)

    # Drop rows with missing core inputs only.
    core = [c for c in _CORE_FEATURES if c in model_df.columns]
    model_df = model_df.dropna(subset=core).reset_index(drop=True)

    # Surface is always one-hot encoded and used as a feature, so a missing
    # surface would otherwise create a spurious ``surface_nan`` indicator
    # column. Drop those rows up front to keep the feature space clean.
    if "surface" in model_df.columns:
        model_df = (
            model_df[model_df["surface"].notna()].reset_index(drop=True)
        )

    model_df = encode_surface(model_df)
    model_df = add_diff_features(model_df)
    return model_df


def feature_columns(
    df: pd.DataFrame,
    base: Sequence[str],
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
    rank_points: bool = False,
    log_rank: bool = False,
    hand: bool = False,
) -> list[str]:
    """Assemble the list of feature columns for a given configuration.

    The original toggles (``surfaces`` / ``height`` / ``age``) are unchanged.
    New optional toggles add leakage-free features when their columns exist:

    * ``rank_points`` -> ``rank_points_diff``
    * ``log_rank``    -> ``log_rank_diff``
    * ``hand``        -> ``player1_lefty`` / ``player2_lefty`` / ``hand_matchup_diff``

    Each new toggle only contributes columns that are actually present in
    ``df``, so callers can request them unconditionally.
    """
    cols = list(base)
    if surfaces:
        cols += [c for c in df.columns if c.startswith("surface_")]
    if height and "ht_diff" in df.columns:
        cols += ["ht_diff"]
    if age and "age_diff" in df.columns:
        cols += ["age_diff"]
    if rank_points and "rank_points_diff" in df.columns:
        cols += ["rank_points_diff"]
    if log_rank and "log_rank_diff" in df.columns:
        cols += ["log_rank_diff"]
    if hand:
        cols += [c for c in ("player1_lefty", "player2_lefty", "hand_matchup_diff")
                 if c in df.columns]
    return cols
