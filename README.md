# Market Making — Options (MTH 9871, HW4)

Implied-vol surface fitting on OPRA snapshots, a cross-sectional factor model of vol surfaces, and a relative-value signal on its residuals.

## Contents

| Path | What |
|---|---|
| `MTH9871_HW4_Laferte_Smalhout.ipynb` | The notebook. Section 1: arbitrage-free NVDA surface (sequential spline fit with a calendar penalty). Section 2: 8 underlyings, common grid, smoothed PCA (3 factors), residuals. |
| `hw4/market_data.py` | OPRA snapshot → implied forward (put–call parity) → Black-76 bid/ask/mid implied vols per expiry |
| `hw4/vol_surface.py` | Cubic B-spline fit in standard-normal-strike space as a convex QP (cvxpy): positivity, wing slopes, Roger Lee bound, roughness penalty, sequential calendar-arbitrage penalty `λ_j = λ0·√(τj/τ1)`, Durrleman check |
| `hw4/surface_panel.py` | Fits every ticker every 5 minutes, projects the surfaces on a constant-maturity grid (9 sns points × 10/15/21/30/45 days) and caches the results per ticker-day |
| `hw4/rv_signal.py` | Walk-forward 3-factor model (smoothed PCA re-estimated daily on past data only) → residual z-scores |
| `hw4/build_notebook.py` | Regenerates the notebook |

## Data

The OPRA 1-minute snapshots are **not** in the repo. Put them next to `hw4/` in monthly folders:

```
202609/NVDA_20260901.parquet
202610/SPX_20261001.parquet
...
```

Underlyings: NVDA, TSLA, NFLX, GME, SPY, QQQ, SPX, VIX.

## Run

```bash
python hw4/surface_panel.py          # fit every ticker-day not yet cached (parallel) -> hw4/cache/
python hw4/build_notebook.py         # write the notebook
jupyter nbconvert --to notebook --execute --inplace MTH9871_HW4_Laferte_Smalhout.ipynb
```

Requires numpy, scipy, pandas, pyarrow, cvxpy, plotly, nbformat.
