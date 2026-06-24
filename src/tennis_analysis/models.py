"""Model training functions extracted from the notebooks.

Each ``train_*`` function takes a fully-prepared model frame (see
:func:`tennis_analysis.data.build_model_frame`) plus feature toggles and
returns a :class:`TrainResult`. This replaces the notebook's print-heavy,
side-effecting cells with composable, testable functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split

from .data import feature_columns

try:  # XGBoost is optional; the rest of the pipeline works without it.
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:  # pragma: no cover - depends on environment
    XGBClassifier = None  # type: ignore
    HAS_XGBOOST = False


@dataclass
class TrainResult:
    """Outcome of training a single model configuration."""

    name: str
    accuracy: float
    features: list[str]
    model: Any = field(repr=False)
    y_test: pd.Series = field(repr=False, default=None)
    y_pred: np.ndarray = field(repr=False, default=None)
    y_proba: np.ndarray = field(repr=False, default=None)
    best_params: dict | None = None

    def summary(self) -> str:
        return f"{self.name}: accuracy={self.accuracy:.3f} (features={self.features})"


def _split(df: pd.DataFrame, feature_cols: Sequence[str], test_size: float = 0.2,
           random_state: int = 42):
    X = df[list(feature_cols)]
    y = df["player1_won"].astype(int)
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def train_logistic(
    df: pd.DataFrame,
    use_rank_diff: bool = False,
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
) -> TrainResult:
    """Logistic regression on either raw ranks or the rank difference."""
    base = ["rank_diff"] if use_rank_diff else ["player1_rank", "player2_rank"]
    cols = feature_columns(df, base, surfaces=surfaces, height=height, age=age)

    X_train, X_test, y_train, y_test = _split(df, cols)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)

    name = "logreg_rankdiff" if use_rank_diff else "logreg_ranks"
    return TrainResult(name, acc, cols, model, y_test, y_pred, y_proba)


def train_random_forest(
    df: pd.DataFrame,
    use_rank_diff: bool = False,
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
    param_grid: dict | None = None,
    cv: int = 3,
    n_jobs: int = -1,
) -> TrainResult:
    """Random forest with a small grid search (mirrors the notebook)."""
    if param_grid is None:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10],
        }

    base = ["rank_diff"] if use_rank_diff else ["player1_rank", "player2_rank"]
    cols = feature_columns(df, base, surfaces=surfaces, height=height, age=age)

    X_train, X_test, y_train, y_test = _split(df, cols)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=n_jobs,
    )
    grid.fit(X_train, y_train)

    y_pred = grid.predict(X_test)
    y_proba = grid.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)

    name = "rf_rankdiff" if use_rank_diff else "rf_ranks"
    return TrainResult(
        name, acc, cols, grid.best_estimator_, y_test, y_pred, y_proba,
        best_params=grid.best_params_,
    )


def train_xgboost(
    df: pd.DataFrame,
    use_rank_diff: bool = False,
    surfaces: bool = False,
    height: bool = False,
    age: bool = False,
    param_grid: dict | None = None,
    cv: int = 3,
    use_gpu: bool = False,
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
    cols = feature_columns(df, base, surfaces=surfaces, height=height, age=age)

    X_train, X_test, y_train, y_test = _split(df, cols)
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
    acc = accuracy_score(y_test, y_pred)

    name = "xgb_rankdiff" if use_rank_diff else "xgb_ranks"
    return TrainResult(
        name, acc, cols, grid.best_estimator_, y_test, y_pred, y_proba,
        best_params=grid.best_params_,
    )
