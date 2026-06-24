"""Plotting helpers (extracted from rf_model.ipynb)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # non-interactive backend so plots save without a display
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def lower_rank_win_rate(df: pd.DataFrame) -> pd.Series:
    """Fraction of matches per surface won by the *lower-ranked* player.

    A lower rank *number* means a better player (rank 1 is the best). The
    lower-ranked (better) player winning is the expected/"chalk" result, so a
    high value here means few upsets on that surface.

    Expects a raw match frame with ``surface``, ``winner_rank`` and
    ``loser_rank`` columns.
    """
    data = df.dropna(subset=["winner_rank", "loser_rank", "surface"]).copy()
    data["lower_rank_won"] = data["winner_rank"] < data["loser_rank"]
    return data.groupby("surface")["lower_rank_won"].mean().sort_values()


def plot_lower_rank_win_percentages(df: pd.DataFrame, out_path: Path | str | None = None):
    """Bar chart of the lower-ranked-player win rate per surface."""
    rates = lower_rank_win_rate(df)

    fig, ax = plt.subplots(figsize=(7, 4))
    (rates * 100).plot(kind="bar", ax=ax, color="#2a7ab9")
    ax.set_ylabel("Lower-ranked player win %")
    ax.set_xlabel("Surface")
    ax.set_title("How often the better-ranked player wins, by surface")
    ax.set_ylim(0, 100)
    for i, v in enumerate(rates * 100):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center")
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=120)
    return fig, ax


def plot_accuracy_comparison(results: Iterable, out_path: Path | str | None = None):
    """Horizontal bar chart comparing model accuracies.

    ``results`` is an iterable of :class:`tennis_analysis.models.TrainResult`.
    """
    results = list(results)
    names = [r.name for r in results]
    accs = [r.accuracy for r in results]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(names))))
    ax.barh(names, accs, color="#5aa469")
    ax.set_xlabel("Test accuracy")
    ax.set_xlim(0, 1)
    ax.set_title("Model accuracy comparison")
    for i, v in enumerate(accs):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center")
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=120)
    return fig, ax
