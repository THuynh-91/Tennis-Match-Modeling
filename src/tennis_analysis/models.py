"""Model training functions extracted from the notebooks.

Each ``train_*`` function takes a fully-prepared model frame (see
:func:`tennis_analysis.data.build_model_frame`) plus feature toggles and
returns a :class:`TrainResult`. This replaces the notebook's print-heavy,
side-effecting cells with composable, testable functions.

Evaluation rigor
----------------
Beyond bare accuracy, every result now carries ``roc_auc``, ``log_loss`` and
``brier_score`` (probability calibration), plus an optional ``cv_score`` from
the grid search / cross-validation.

Two split strategies are supported:

* ``"random"`` (default) - stratified random train/test split, preserving the
  original behaviour the tests rely on.
* ``"time"`` - chronological split (earliest ~80% train, latest ~20% test)
  using the frame's ``tourney_date`` / ``year`` column. This is the
  leakage-safe evaluation: a model is never trained on matches that happened
  *after* the ones it is tested on. When no date column exists (e.g. the
  synthetic test fixture) it falls back to the random split with a warning.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import feature_columns

try:  # XGBoost is optional; the rest of the pipeline works without it.
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:  # pragma: no cover - depends on environment
    XGBClassifier = None  # type: ignore
    HAS_XGBOOST = False


@dataclass
class TrainResult:
    """Outcome of training a single model configuration.

    The original fields (``name``, ``accuracy``, ``features``, ``model``,
    ``y_test``, ``y_pred``, ``y_proba``, ``best_params``) are kept intact for
    backward compatibility - the dashboard, plots and tests depend on them.

    New evaluation fields:

    * ``roc_auc``    - area under the ROC curve (discrimination).
    * ``log_loss``   - cross-entropy of the predicted probabilities.
    * ``brier_score``- mean squared error of probabilities (calibration).
    * ``cv_score``   - mean cross-validated score from the grid search /
      ``cross_val_score`` (``None`` when not available).

    ``metrics`` is a convenience dict mirroring the scalar metric fields.
    """

    name: str
    accuracy: float
    features: list[str]
    model: Any = field(repr=False)
    y_test: pd.Series = field(repr=False, default=None)
    y_pred: np.ndarray = field(repr=False, default=None)
    y_proba: np.ndarray = field(repr=False, default=None)
    best_params: dict | None = None
    roc_auc: float | None = None
    log_loss: float | None = None
    brier_score: float | None = None
    cv_score: float | None = None
    split: str = "random"
    metrics: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        parts = [f"accuracy={self.accuracy:.3f}"]
        if self.roc_auc is not None:
            parts.append(f"auc={self.roc_auc:.3f}")
        if self.log_loss is not None:
            parts.append(f"logloss={self.log_loss:.3f}")
        if self.brier_score is not None:
            parts.append(f"brier={self.brier_score:.3f}")
        if self.cv_score is not None:
            parts.append(f"cv={self.cv_score:.3f}")
        return f"{self.name}: " + " ".join(parts) + f" (features={self.features})"


def _compute_metrics(y_test, y_pred, y_proba) -> dict[str, float | None]:
    """Compute accuracy + probabilistic metrics, guarding degenerate cases.

    ROC-AUC / log-loss / Brier need both classes present in ``y_test`` and a
    probability vector. Anything that cannot be computed cleanly is returned as
    ``None`` rather than raising.
    """
    acc = float(accuracy_score(y_test, y_pred))
    roc = ll = brier = None

    y_true = np.asarray(y_test).astype(int)
    if y_proba is not None and len(np.unique(y_true)) > 1:
        proba = np.asarray(y_proba, dtype=float)
        try:
            roc = float(roc_auc_score(y_true, proba))
        except Exception:  # pragma: no cover - defensive
            roc = None
        try:
            ll = float(log_loss(y_true, proba, labels=[0, 1]))
        except Exception:  # pragma: no cover - defensive
            ll = None
        try:
            brier = float(brier_score_loss(y_true, proba))
        except Exception:  # pragma: no cover - defensive
            brier = None

    return {"accuracy": acc, "roc_auc": roc, "log_loss": ll, "brier_score": brier}


def _split(df: pd.DataFrame, feature_cols: Sequence[str], test_size: float = 0.2,
           random_state: int = 42, time_split: bool = False):
    """Train/test split.

    With ``time_split=False`` (default) this is the original stratified random
    split. With ``time_split=True`` the frame is ordered by ``tourney_date``
    (or ``year``) and the latest ``test_size`` fraction is held out as the test
    set - so the model never trains on matches that occurred after the ones it
    is evaluated on. When no usable date column exists it falls back to the
    random split with a warning, keeping the synthetic fixture working.
    """
    X = df[list(feature_cols)]
    y = df["player1_won"].astype(int)

    if time_split:
        date_col = None
        if "tourney_date" in df.columns and df["tourney_date"].notna().any():
            date_col = "tourney_date"
        elif "year" in df.columns and df["year"].notna().any():
            date_col = "year"

        if date_col is None:
            warnings.warn(
                "time_split requested but no 'tourney_date'/'year' column is "
                "available; falling back to a random stratified split.",
                stacklevel=2,
            )
        else:
            # Stable sort by date keeps ties in their original order.
            order = df[date_col].argsort(kind="stable")
            n = len(order)
            n_test = max(1, int(round(n * test_size)))
            n_train = n - n_test
            train_idx = order[:n_train]
            test_idx = order[n_train:]
            return (X.iloc[train_idx], X.iloc[test_idx],
                    y.iloc[train_idx], y.iloc[test_idx])

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def _resolve_split(split: str | None, time_split: bool) -> bool:
    """Normalise the ``split`` / ``time_split`` arguments to a single bool.

    ``split`` (``"random"`` | ``"time"``) takes precedence when provided; the
    legacy ``time_split`` bool is kept for convenience.
    """
    if split is not None:
        return split.lower() == "time"
    return time_split


def train_logistic(
    df: pd.DataFrame,
    use_rank_diff: bool = False,
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
    rank_points: bool = False,
    log_rank: bool = False,
    hand: bool = False,
    time_split: bool = False,
    split: str | None = None,
    cv: int | None = None,
) -> TrainResult:
    """Logistic regression on either raw ranks or the rank difference.

    Features are standardised inside a :class:`~sklearn.pipeline.Pipeline`
    (rank magnitudes ~1-2000 dwarf binary surface flags, which hurts an
    unscaled logistic fit). ``predict`` / ``predict_proba`` still work through
    the pipeline. Set ``cv`` to an int to also report a mean cross-validated
    accuracy as ``cv_score``.
    """
    base = ["rank_diff"] if use_rank_diff else ["player1_rank", "player2_rank"]
    cols = feature_columns(df, base, surfaces=surfaces, height=height, age=age,
                           rank_points=rank_points, log_rank=log_rank, hand=hand)

    use_time = _resolve_split(split, time_split)
    X_train, X_test, y_train, y_test = _split(df, cols, time_split=use_time)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = _compute_metrics(y_test, y_pred, y_proba)

    cv_score = None
    if cv:
        try:
            cv_score = float(
                cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="accuracy").mean()
            )
        except Exception:  # pragma: no cover - defensive
            cv_score = None

    name = "logreg_rankdiff" if use_rank_diff else "logreg_ranks"
    return TrainResult(
        name, metrics["accuracy"], cols, model, y_test, y_pred, y_proba,
        roc_auc=metrics["roc_auc"], log_loss=metrics["log_loss"],
        brier_score=metrics["brier_score"], cv_score=cv_score,
        split="time" if use_time else "random", metrics=metrics,
    )


def train_random_forest(
    df: pd.DataFrame,
    use_rank_diff: bool = False,
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
    rank_points: bool = False,
    log_rank: bool = False,
    hand: bool = False,
    param_grid: dict | None = None,
    cv: int = 3,
    n_jobs: int = -1,
    time_split: bool = False,
    split: str | None = None,
    calibrate: bool = False,
) -> TrainResult:
    """Random forest with a small grid search (mirrors the notebook).

    ``calibrate=True`` wraps the tuned forest in a
    :class:`~sklearn.calibration.CalibratedClassifierCV` (isotonic) to improve
    the Brier score / probability calibration. It is opt-in because it adds an
    extra internal CV fit.
    """
    if param_grid is None:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10],
        }

    base = ["rank_diff"] if use_rank_diff else ["player1_rank", "player2_rank"]
    cols = feature_columns(df, base, surfaces=surfaces, height=height, age=age,
                           rank_points=rank_points, log_rank=log_rank, hand=hand)

    use_time = _resolve_split(split, time_split)
    X_train, X_test, y_train, y_test = _split(df, cols, time_split=use_time)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=n_jobs,
    )
    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    if calibrate:
        from sklearn.calibration import CalibratedClassifierCV

        # cv="prefit" would skip refitting; instead refit-with-CV on the train
        # split so the base estimator's own probabilities get recalibrated.
        calibrated = CalibratedClassifierCV(
            RandomForestClassifier(random_state=42, **grid.best_params_),
            method="isotonic",
            cv=min(cv, 3),
        )
        calibrated.fit(X_train, y_train)
        model = calibrated

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = _compute_metrics(y_test, y_pred, y_proba)

    name = "rf_rankdiff" if use_rank_diff else "rf_ranks"
    return TrainResult(
        name, metrics["accuracy"], cols, model, y_test, y_pred, y_proba,
        best_params=grid.best_params_,
        roc_auc=metrics["roc_auc"], log_loss=metrics["log_loss"],
        brier_score=metrics["brier_score"], cv_score=float(grid.best_score_),
        split="time" if use_time else "random", metrics=metrics,
    )


def train_xgboost(
    df: pd.DataFrame,
    use_rank_diff: bool = False,
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
    rank_points: bool = False,
    log_rank: bool = False,
    hand: bool = False,
    param_grid: dict | None = None,
    cv: int = 3,
    use_gpu: bool = False,
    time_split: bool = False,
    split: str | None = None,
) -> TrainResult:
    """XGBoost with a small grid search.

    Unlike the notebook (which hard-coded ``device="cuda"`` and crashed on
    CPU-only machines), this defaults to CPU and only requests the GPU when
    ``use_gpu=True``.
    """
    if not HAS_XGBOOST:
        raise RuntimeError(
            "xgboost is not installed. Install it (pip install xgboost) or "
            "use the logistic/random-forest models instead."
        )

    if param_grid is None:
        param_grid = {
            "n_estimators": [200, 400],
            "max_depth": [3, 4, 5],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
        }

    base = ["rank_diff"] if use_rank_diff else ["player1_rank", "player2_rank"]
    cols = feature_columns(df, base, surfaces=surfaces, height=height, age=age,
                           rank_points=rank_points, log_rank=log_rank, hand=hand)

    use_time = _resolve_split(split, time_split)
    X_train, X_test, y_train, y_test = _split(df, cols, time_split=use_time)
    estimator = XGBClassifier(
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    grid = GridSearchCV(
        estimator, param_grid, cv=cv, scoring="accuracy", n_jobs=1,
    )
    grid.fit(X_train, y_train)

    y_pred = grid.predict(X_test)
    y_proba = grid.predict_proba(X_test)[:, 1]
    metrics = _compute_metrics(y_test, y_pred, y_proba)

    name = "xgb_rankdiff" if use_rank_diff else "xgb_ranks"
    return TrainResult(
        name, metrics["accuracy"], cols, grid.best_estimator_, y_test, y_pred,
        y_proba, best_params=grid.best_params_,
        roc_auc=metrics["roc_auc"], log_loss=metrics["log_loss"],
        brier_score=metrics["brier_score"], cv_score=float(grid.best_score_),
        split="time" if use_time else "random", metrics=metrics,
    )
