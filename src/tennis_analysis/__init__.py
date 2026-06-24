"""Tennis match-outcome prediction package.

Predicts the winner of an ATP singles match from features such as player
rankings, court surface, height and age, using logistic regression, random
forests and (optionally) XGBoost.

The logic here was extracted from the exploratory notebooks
``rf_model.ipynb`` and ``tennis_model_v2.ipynb`` into a clean, importable and
testable module.
"""

from .data import (
    find_data_dir,
    load_year,
    load_matches,
    create_player_match_df,
    encode_surface,
    add_diff_features,
    build_model_frame,
)
from .models import (
    train_logistic,
    train_random_forest,
    train_xgboost,
    HAS_XGBOOST,
)
from .plots import plot_lower_rank_win_percentages, plot_accuracy_comparison

__all__ = [
    "find_data_dir",
    "load_year",
    "load_matches",
    "create_player_match_df",
    "encode_surface",
    "add_diff_features",
    "build_model_frame",
    "train_logistic",
    "train_random_forest",
    "train_xgboost",
    "HAS_XGBOOST",
    "plot_lower_rank_win_percentages",
    "plot_accuracy_comparison",
]
