"""Tests for the model-training functions."""

from __future__ import annotations

import numpy as np

from tennis_analysis import data as D
from tennis_analysis import models as M


def _frame(matches):
    return D.build_model_frame(matches, seed=7)


def test_train_logistic_runs_and_learns(matches):
    df = _frame(matches)
    res = M.train_logistic(df, surfaces=True, height=True, age=True)
    assert 0.0 <= res.accuracy <= 1.0
    # Synthetic data has real signal; logreg should clear a coin flip.
    assert res.accuracy > 0.55
    assert res.y_proba.shape == res.y_test.shape
    assert set(np.unique(res.y_pred)) <= {0, 1}


def test_train_logistic_rank_diff(matches):
    df = _frame(matches)
    res = M.train_logistic(df, use_rank_diff=True, surfaces=True)
    assert res.name == "logreg_rankdiff"
    assert "rank_diff" in res.features


def test_train_random_forest_small_grid(matches):
    df = _frame(matches)
    grid = {"n_estimators": [50], "max_depth": [5, None]}
    res = M.train_random_forest(df, surfaces=True, age=True, param_grid=grid,
                                cv=2, n_jobs=1)
    assert res.best_params is not None
    assert res.accuracy > 0.5


def test_train_xgboost_optional(matches):
    df = _frame(matches)
    if not M.HAS_XGBOOST:
        import pytest
        pytest.skip("xgboost not installed")
    grid = {"n_estimators": [50], "max_depth": [3]}
    res = M.train_xgboost(df, surfaces=True, param_grid=grid, cv=2)
    assert res.accuracy > 0.5


def test_trainresult_summary(matches):
    df = _frame(matches)
    res = M.train_logistic(df)
    assert "accuracy" in res.summary()


# --- New metrics -----------------------------------------------------------

def _assert_metrics_valid(res):
    assert res.roc_auc is not None and 0.0 <= res.roc_auc <= 1.0
    assert res.brier_score is not None and 0.0 <= res.brier_score <= 1.0
    assert res.log_loss is not None and res.log_loss >= 0.0


def test_logistic_metrics_populated_and_in_range(matches):
    df = _frame(matches)
    res = M.train_logistic(df, surfaces=True, height=True, age=True)
    _assert_metrics_valid(res)


def test_random_forest_metrics_populated_and_in_range(matches):
    df = _frame(matches)
    grid = {"n_estimators": [50], "max_depth": [5]}
    res = M.train_random_forest(df, surfaces=True, param_grid=grid, cv=2, n_jobs=1)
    _assert_metrics_valid(res)
    assert res.cv_score is not None


def test_metrics_dict_consistent_with_fields(matches):
    df = _frame(matches)
    res = M.train_logistic(df, surfaces=True)
    assert res.metrics["accuracy"] == res.accuracy
    assert res.metrics["roc_auc"] == res.roc_auc
    assert res.metrics["log_loss"] == res.log_loss
    assert res.metrics["brier_score"] == res.brier_score


def test_logistic_rank_points_and_log_rank_features(matches):
    df = _frame(matches)
    res = M.train_logistic(df, use_rank_diff=True, rank_points=True, log_rank=True)
    assert "rank_points_diff" in res.features
    assert "log_rank_diff" in res.features
