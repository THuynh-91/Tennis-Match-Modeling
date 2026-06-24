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
3. **Clean & engineer features**: drop carpet courts, rows with missing
   core inputs, and rows with an unknown surface; one-hot encode the surface;
   and build leakage-free difference features — `rank_diff`, `log_rank_diff`,
   `rank_points_diff`, `ht_diff`, `age_diff`, plus handedness indicators
   (`player1_lefty` / `player2_lefty` / `hand_matchup_diff`) when available.
   Only **pre-match** attributes are used — no scores, aces, or match stats.
4. **Train & evaluate** logistic regression (now scaled in a `StandardScaler`
   pipeline), a grid-searched random forest, and optionally XGBoost. Each
   model reports **accuracy, ROC-AUC, log-loss, Brier score** (calibration)
   and, for grid-searched models, the cross-validated `cv_score`.
5. **Output** a results table (`output/model_results.csv`) and plots
   (`output/surface_win_rates.png`, `output/model_accuracy.png`).

Typical test accuracy is ~0.63–0.64 (rank/rank-points are the dominant signal;
surface, height and age add little — consistent with the notebooks' findings).

### Avoiding data leakage

Two leakage risks are explicitly handled:

* **Outcome leakage** — the raw data is winner-first, so each match is randomly
  relabelled into a neutral `player1` / `player2` frame (`player1_won` is a
  balanced ~0.5 coin flip).
* **Temporal leakage** — `--split time` holds out the chronologically *latest*
  ~20 % of matches as the test set, so the model never trains on matches played
  *after* those it is evaluated on. The default `--split random` is a stratified
  random split; the time split is the more honest, leakage-safe evaluation
  (and typically scores a touch lower).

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
python main.py --split time                 # leakage-safe chronological split
python main.py --data-dir /path/to/csvs     # explicit data location
```

Results and plots are written to `output/` (override with `--out`).

## Dashboard

A Streamlit dashboard visualises the metrics and prediction quality
interactively (year-range / model / split controls, a metrics table, the
accuracy and surface-upset charts, and a predicted-probability separation
histogram):

```bash
pip install streamlit
streamlit run dashboard_app.py --server.port 4830
```

Then open http://localhost:4830 and click **Run training**.

## Package layout

```
src/tennis_analysis/
  data.py      # loading, cleaning, relabelling, encoding, feature engineering
  models.py    # train_logistic / train_random_forest / train_xgboost + metrics
  plots.py     # surface upset-rate and model-accuracy charts
  dashboard.py # Streamlit results dashboard
main.py        # end-to-end CLI pipeline
dashboard_app.py  # thin Streamlit launcher
tests/         # unit + leakage tests using a small synthetic fixture (no full dataset)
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
