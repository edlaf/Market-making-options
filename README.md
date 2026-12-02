# Market Making — Options (MTH 9871, HW4)

Implied-vol surface fitting on OPRA snapshots, a cross-sectional factor model of vol surfaces, and a relative-value signal on its residuals.

## Two versions — pick one

| | Notebook | Slides |
|---|---|---|
| **Without PCA** (HW4 Parts 1 & 2) | `MTH9871_HW4_Laferte_Smalhout_Pakala_noPCA.ipynb` — §1 surface · §2 Part 1 attribution · §3 Part 2 jump overlay | `hw4/slides/hw4_slides.pdf` (8 slides) |
| **With PCA + RV strategy** | `MTH9871_HW4_Laferte_Smalhout_Pakala_PCA.ipynb` — same §1–3 + §4 cross-sectional PCA of 8 surfaces · §5 walk-forward relative-value strategy | `hw4/slides/hw4_slides_PCA.pdf` (11 slides) |

Both are generated from the same sources (`hw4/build_notebook.py`; slides share `preamble.tex` + `core_frames.tex`, the PCA deck adds `pca_frames.tex`), so §1–3 / slides 1–8 are identical in the two versions.

## Contents

| Path | What |
|---|---|
| `hw4/market_data.py` | OPRA snapshot → implied forward (put–call parity) → Black-76 bid/ask/mid implied vols per expiry |
| `hw4/vol_surface.py` | Cubic B-spline fit in standard-normal-strike space as a convex QP (cvxpy): positivity, wing slopes, Roger Lee bound, roughness penalty, sequential calendar-arbitrage penalty `λ_j = λ0·√(τj/τ1)`, Durrleman check |
| `hw4/surface_panel.py` | Fits every ticker every 5 minutes, projects the surfaces on a constant-maturity grid (9 sns points × 10/15/21/30/45 days) and caches the results per ticker-day |
| `hw4/pnl_attribution.py` | Part 1: Greek PnL attribution of an option book marked on the fitted surface (Delta, Gamma implied-realised, Theta forward/financing via the full carry identity, Vega level/skew/kurtosis/shape/smile-roll, Vanna, Volga, Rho, Borrow, Dividend), fees counted once, reconciliation against full revaluation |
| `hw4/jump_riccati.py` | Part 2 (C): matrix Riccati risk control for a multi-option book with the compound-Poisson tail-risk overlay (jump covariance from full revaluation at ±10%/±20%, intensities from the overnight-gap variance) |
| `hw4/rv_signal.py` | Walk-forward 3-factor model (smoothed PCA re-estimated daily on past data only) → residual z-scores |
| `hw4/slides/` | Beamer decks (Madrid theme): `hw4_slides.tex` (no PCA) and `hw4_slides_PCA.tex`; figures from `hw4/make_slide_figs.py` and `hw4/make_slide_figs_pca.py` |
| `strategy/backtest_rv.py`, `strategy/variants.py` | Walk-forward relative-value backtest on the factor residuals (z-score entry, costs = real half bid/ask in vol, variants A–F); cached signal/trades are not versioned |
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
python strategy/backtest_rv.py       # walk-forward signal + baseline backtest (PCA version only)
python hw4/build_notebook.py         # write both notebooks
jupyter nbconvert --to notebook --execute --inplace MTH9871_HW4_Laferte_Smalhout_Pakala_noPCA.ipynb
jupyter nbconvert --to notebook --execute --inplace MTH9871_HW4_Laferte_Smalhout_Pakala_PCA.ipynb
cd hw4/slides && tectonic hw4_slides.tex && tectonic hw4_slides_PCA.tex
```

Requires numpy, scipy, pandas, pyarrow, cvxpy, plotly, nbformat.
