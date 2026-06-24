"""End-to-end ATP match-prediction pipeline.

Loads ATP match data, builds the modelling frame, trains a set of models and
writes a results table + plots to an output directory.

Examples
--------
    python main.py                         # 2000-2024, logreg + RF
    python main.py --start 2018 --end 2024 # smaller, faster range
    python main.py --models logreg         # logistic regression only
    python main.py --models logreg rf xgb  # include XGBoost (if installed)
    python main.py --quick                 # tiny grids for a fast smoke run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running straight from the repo without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from tennis_analysis import (  # noqa: E402
    HAS_XGBOOST,
    build_model_frame,
    load_matches,
    plot_accuracy_comparison,
    plot_lower_rank_win_percentages,
)
from tennis_analysis.models import (  # noqa: E402
    train_logistic,
    train_random_forest,
    train_xgboost,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ATP match-outcome prediction pipeline")
    p.add_argument("--start", type=int, default=2000, help="first year (inclusive)")
    p.add_argument("--end", type=int, default=2024, help="last year (inclusive)")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="directory with atp_matches_*.csv (auto-detected if omitted)")
    p.add_argument("--out", type=Path, default=Path("output"),
                   help="output directory for results + plots")
    p.add_argument("--models", nargs="+", default=["logreg", "rf"],
                   choices=["logreg", "rf", "xgb"], help="which models to train")
    p.add_argument("--quick", action="store_true",
                   help="use tiny hyperparameter grids for a fast run")
    p.add_argument("--split", choices=["random", "time"], default="random",
                   help="train/test split: 'random' (default, stratified) or "
                        "'time' (chronological, leakage-safe eval - trains on "
                        "earliest ~80%% of matches, tests on latest ~20%%)")
    p.add_argument("--seed", type=int, default=42, help="relabelling/split seed")
    return p.parse_args(argv)


def run(args) -> pd.DataFrame:
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Loading matches {args.start}-{args.end} ...")
    raw = load_matches(args.start, args.end, data_dir=args.data_dir)
    print(f"  loaded {len(raw):,} matches")

    # Surface-upset plot uses the raw (winner/loser) frame.
    plot_lower_rank_win_percentages(raw, out_path=args.out / "surface_win_rates.png")
    print(f"  wrote {args.out / 'surface_win_rates.png'}")

    df = build_model_frame(raw, seed=args.seed)
    print(f"  modelling frame: {len(df):,} rows after cleaning")

    rf_grid = {"n_estimators": [100], "max_depth": [10, None]} if args.quick else None
    xgb_grid = {"n_estimators": [100], "max_depth": [3, 4]} if args.quick else None

    split = args.split
    print(f"Using {split} train/test split"
          + (" (leakage-safe chronological eval)" if split == "time" else ""))

    # Richer, leakage-free feature set: rank points + log-rank diff + handedness
    # are strong signals that are all known before the match. feature_columns
    # silently drops any toggle whose columns are absent (e.g. the fixture).
    rich = dict(surfaces=True, height=True, age=True,
                rank_points=True, log_rank=True, hand=True)

    results = []
    for m in args.models:
        if m == "logreg":
            print("Training logistic regression ...")
            results.append(train_logistic(df, split=split, **rich))
            results.append(train_logistic(df, use_rank_diff=True, split=split,
                                          **rich))
        elif m == "rf":
            print("Training random forest (grid search) ...")
            results.append(train_random_forest(df, param_grid=rf_grid,
                                                split=split, **rich))
        elif m == "xgb":
            if not HAS_XGBOOST:
                print("  [skip] xgboost not installed")
                continue
            print("Training XGBoost (grid search) ...")
            results.append(train_xgboost(df, param_grid=xgb_grid, split=split,
                                         **rich))

    if not results:
        print("No models were trained.")
        return pd.DataFrame()

    def _round(x):
        return round(x, 4) if x is not None else None

    table = pd.DataFrame(
        [
            {"model": r.name, "split": r.split, "accuracy": round(r.accuracy, 4),
             "roc_auc": _round(r.roc_auc), "log_loss": _round(r.log_loss),
             "brier": _round(r.brier_score), "cv_score": _round(r.cv_score),
             "n_features": len(r.features), "best_params": r.best_params}
            for r in results
        ]
    ).sort_values("accuracy", ascending=False)

    csv_path = args.out / "model_results.csv"
    table.to_csv(csv_path, index=False)
    plot_accuracy_comparison(results, out_path=args.out / "model_accuracy.png")

    print("\n=== Results ===")
    print(table.to_string(index=False))
    print(f"\nWrote {csv_path}")
    print(f"Wrote {args.out / 'model_accuracy.png'}")
    return table


def main(argv=None):
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
