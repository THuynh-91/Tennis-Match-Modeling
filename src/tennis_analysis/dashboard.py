"""Streamlit results dashboard for the ATP match-prediction pipeline.

Run it from the repo root with::

    streamlit run dashboard_app.py --server.port 4830

or directly (PYTHONPATH=src)::

    PYTHONPATH=src streamlit run src/tennis_analysis/dashboard.py --server.port 4830

The dashboard lets you pick a (small, fast) year range, the models to train,
and the train/test split, then trains the models live and shows:

* a metrics table (accuracy / ROC-AUC / log-loss / Brier / CV score),
* the model-accuracy comparison bar chart,
* the per-surface upset-rate chart,
* a predicted-probability calibration histogram for the best model.

Everything reuses the package API (``data``, ``models``, ``plots``) so the
dashboard stays a thin presentation layer.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``import tennis_analysis`` work whether or not the package is installed,
# mirroring the sys.path trick in main.py. This file lives at
# <repo>/src/tennis_analysis/dashboard.py, so the package root is parents[1].
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib

matplotlib.use("Agg")  # headless backend; figures go straight to st.pyplot
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from tennis_analysis.data import build_model_frame, find_data_dir, load_matches  # noqa: E402
from tennis_analysis.models import train_logistic, train_random_forest  # noqa: E402
from tennis_analysis.plots import (  # noqa: E402
    plot_accuracy_comparison,
    plot_lower_rank_win_percentages,
)

# Leakage-free feature toggles shared by every model (matches main.py's "rich").
RICH_FEATURES = dict(
    surfaces=True, height=True, age=True,
    rank_points=True, log_rank=True, hand=True,
)


@st.cache_data(show_spinner=False)
def _load_raw(start: int, end: int) -> pd.DataFrame:
    """Load and cache the raw match frame for a year range.

    Cached on (start, end) so re-running with the same range is instant; the
    cache key changes when the sliders move, so training reruns appropriately.
    """
    return load_matches(start, end)


def _quick_rf_grid(quick: bool) -> dict | None:
    """Tiny grid for a fast demo run, or None for the full default grid."""
    return {"n_estimators": [100], "max_depth": [10, None]} if quick else None


def _train_models(df: pd.DataFrame, models: list[str], split: str,
                  quick: bool, cv: int) -> list:
    """Train the selected models and return a list of TrainResult."""
    results = []
    rf_grid = _quick_rf_grid(quick)
    for m in models:
        if m == "logreg":
            results.append(
                train_logistic(df, split=split, cv=cv, **RICH_FEATURES)
            )
            results.append(
                train_logistic(df, use_rank_diff=True, split=split, cv=cv,
                               **RICH_FEATURES)
            )
        elif m == "rf":
            results.append(
                train_random_forest(df, param_grid=rf_grid, split=split,
                                    cv=cv, **RICH_FEATURES)
            )
    return results


def _metrics_table(results: list) -> pd.DataFrame:
    def _round(x):
        return round(x, 4) if x is not None else None

    return pd.DataFrame(
        [
            {
                "model": r.name,
                "split": r.split,
                "accuracy": round(r.accuracy, 4),
                "roc_auc": _round(r.roc_auc),
                "log_loss": _round(r.log_loss),
                "brier": _round(r.brier_score),
                "cv_score": _round(r.cv_score),
                "n_features": len(r.features),
            }
            for r in results
        ]
    ).sort_values("accuracy", ascending=False).reset_index(drop=True)


def _calibration_fig(result):
    """Predicted-probability histogram split by actual outcome for one model."""
    y_test = np.asarray(result.y_test).astype(int)
    y_proba = np.asarray(result.y_proba, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(y_proba[y_test == 1], bins=bins, alpha=0.6, color="#5aa469",
            label="player1 actually won")
    ax.hist(y_proba[y_test == 0], bins=bins, alpha=0.6, color="#b95a5a",
            label="player1 actually lost")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted P(player1 wins)")
    ax.set_ylabel("Test matches")
    ax.set_title(f"Predicted-probability separation - {result.name}")
    ax.legend()
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="ATP Match Prediction", layout="wide")
    st.title("ATP Match-Prediction Dashboard")
    st.caption(
        "Train rank-based models on Jeff Sackmann's ATP data and inspect their "
        "predictions and evaluation metrics."
    )

    # ---- Sidebar controls -------------------------------------------------
    with st.sidebar:
        st.header("Controls")
        start, end = st.slider(
            "Year range", min_value=1990, max_value=2024,
            value=(2018, 2024), step=1,
            help="Smaller ranges train much faster.",
        )
        model_choices = st.multiselect(
            "Models", options=["logreg", "rf"], default=["logreg", "rf"],
        )
        split = st.radio(
            "Train/test split", options=["random", "time"], index=0,
            help="'time' = leakage-safe chronological split (train on earliest "
                 "~80%, test on latest ~20%).",
        )
        quick = st.checkbox(
            "Quick mode (tiny RF grid)", value=True,
            help="Use a tiny hyperparameter grid so training takes seconds.",
        )
        cv = st.slider("CV folds", min_value=2, max_value=5, value=3, step=1)
        run = st.button("Run training", type="primary")

    if start > end:
        st.error("Start year must not be after end year.")
        return

    # Friendly error instead of a stack trace if the data isn't present.
    try:
        find_data_dir()
    except FileNotFoundError as exc:
        st.error(
            "Could not find the ATP match CSVs. Clone Jeff Sackmann's "
            "`tennis_atp` repo into `.cache/tennis_atp` (or `tennis_atp/`).\n\n"
            f"```\n{exc}\n```"
        )
        return

    if not run:
        st.info("Set the controls in the sidebar and click **Run training**.")
        return

    if not model_choices:
        st.warning("Select at least one model in the sidebar.")
        return

    # ---- Load + train -----------------------------------------------------
    try:
        with st.spinner(f"Loading matches {start}-{end} ..."):
            raw = _load_raw(start, end)
        st.success(f"Loaded {len(raw):,} matches ({start}-{end}).")
    except Exception as exc:  # pragma: no cover - surfaced in the UI
        st.error(f"Failed to load matches: {exc}")
        return

    try:
        with st.spinner("Building modelling frame ..."):
            df = build_model_frame(raw)
        with st.spinner("Training models ..."):
            results = _train_models(df, model_choices, split, quick, cv)
    except Exception as exc:  # pragma: no cover - surfaced in the UI
        st.error(f"Training failed: {exc}")
        return

    if not results:
        st.warning("No models were trained.")
        return

    st.caption(f"Modelling frame: {len(df):,} rows after cleaning.")

    # ---- Metrics table ----------------------------------------------------
    st.subheader("Evaluation metrics")
    table = _metrics_table(results)
    st.dataframe(table, use_container_width=True, hide_index=True)

    best = max(results, key=lambda r: r.accuracy)
    st.metric("Best model", best.name, f"accuracy {best.accuracy:.3f}")

    # ---- Charts -----------------------------------------------------------
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model accuracy comparison")
        fig_acc, _ = plot_accuracy_comparison(results)
        st.pyplot(fig_acc)
    with col2:
        st.subheader("Upset rate by surface")
        fig_surf, _ = plot_lower_rank_win_percentages(raw)
        st.pyplot(fig_surf)

    st.subheader("Best model: predicted-probability separation")
    if best.y_proba is not None and best.y_test is not None:
        st.pyplot(_calibration_fig(best))
    else:
        st.info("No probability output available for the best model.")


# Streamlit executes the script top-to-bottom, so just call main().
main()
