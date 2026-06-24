# Tennis Match-Outcome Prediction (ATP)

Predict the winner of an ATP singles match from pre-match features —
player rankings, court surface, height and age — using logistic regression,
random forests and (optionally) XGBoost.

The project started as two exploratory notebooks (`rf_model.ipynb`,
`tennis_model_v2.ipynb`). Their logic has been extracted into a clean,
runnable Python package under `src/tennis_analysis/` with a CLI (`main.py`)
and unit tests, so the full analysis runs end-to-end without stepping through
a notebook.

## What it does

1. **Load** ATP match CSVs for a range of years.
2. **Relabel** each match into a neutral `player1` / `player2` frame with a
   binary `player1_won` target (the raw data is recorded winner-first, which
   would leak the answer).
3. **Clean & engineer features**: drop carpet courts and rows with missing
   rank/age/height, one-hot encode the surface, and build `rank_diff`,
   `ht_diff`, `age_diff` features.
4. **Train & evaluate** logistic regression, a grid-searched random forest,
   and optionally XGBoost, on a held-out test split.
5. **Output** a results table (`output/model_results.csv`) and plots
   (`output/surface_win_rates.png`, `output/model_accuracy.png`).

Typical test accuracy is ~0.62–0.64 (rank is the dominant signal; surface,
height and age add little — consistent with the notebooks' findings).

## Data

Uses [Jeff Sackmann's `tennis_atp`](https://github.com/JeffSackmann/tennis_atp)
CSVs (`atp_matches_<year>.csv`). The pipeline auto-detects them in, in order:

```
.cache/tennis_atp/   tennis_atp/   data/tennis_atp/   ~/.cache/tennis_atp/
```

Or pass an explicit directory with `--data-dir`. The data directory is **not**
committed (see `.gitignore`). To fetch it:

```bash
git clone https://github.com/JeffSackmann/tennis_atp .cache/tennis_atp
```

## Setup

```bash
pip install -r requirements.txt
```

`xgboost` is optional — the pipeline runs without it and the `xgb` models are
simply skipped.

## Running

```bash
python main.py                              # 2000-2024, logreg + random forest
python main.py --start 2018 --end 2024      # smaller, faster year range
python main.py --models logreg              # logistic regression only
python main.py --models logreg rf xgb       # include XGBoost (if installed)
python main.py --quick                      # tiny grids -> fast smoke run
python main.py --data-dir /path/to/csvs     # explicit data location
```

Results and plots are written to `output/` (override with `--out`).

## Package layout

```
src/tennis_analysis/
  data.py     # loading, cleaning, relabelling, encoding, feature engineering
  models.py   # train_logistic / train_random_forest / train_xgboost
  plots.py    # surface upset-rate and model-accuracy charts
main.py       # end-to-end CLI pipeline
tests/        # unit tests using a small synthetic fixture (no full dataset)
```

## Tests

```bash
python -m pytest
```

Tests use a small synthetic match frame (see `tests/conftest.py`) and do not
require the full dataset.

## Keeping notebooks clean

The notebooks are kept for reference but their executed output bloats diffs.
To strip output automatically on commit:

```bash
pip install nbstripout
nbstripout --install        # installs a git filter for this repo
nbstripout rf_model.ipynb tennis_model_v2.ipynb   # strip existing output
```
