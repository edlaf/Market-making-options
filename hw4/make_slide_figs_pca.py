"""Static figures for the PCA / strategy slides (hw4/slides/figs/pca_*.png, strategy.png)."""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "strategy"))
from rv_signal import COLS, NS, NT, P_ROUGH, smooth_pca  # noqa: E402
from surface_panel import S_GRID, TAU_GRID, TICKERS, load_panel  # noqa: E402
from backtest_rv import backtest  # noqa: E402

OUT = os.path.join(HERE, "slides", "figs")
plt.rcParams.update({"figure.dpi": 200, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GREY = "#1f4e99", "#d1495b", "#999999"

# ---------------------------------------------------------------- PCA on the month (same as notebook §4)
panel = load_panel().sort_values(["ticker", "time"]).reset_index(drop=True)
XL = np.log(panel[COLS].astype(float).values)
obs = ~np.isnan(XL)
tick = panel.ticker.values
X = XL - pd.DataFrame(XL).groupby(tick).transform("mean").values
scale = pd.Series({tk: np.sqrt(np.nanmean(X[tick == tk] ** 2)) for tk in TICKERS})
Xs = X / scale.loc[tick].values[:, None]
Z, L, F = smooth_pca(Xs, obs, alpha=0.1)
tot = (Z ** 2).sum()
expl = [1 - ((Z - np.outer(Z @ L[:, j] / (L[:, j] @ L[:, j]), L[:, j])) ** 2).sum() / tot for j in range(3)]
load = (L / np.linalg.norm(L, axis=0)).T
for f in range(3):
    if load[f].sum() < 0:
        load[f] *= -1
names = ["PC1: level", "PC2: term slope", "PC3: skew"]
fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.7), sharey=True)
vmax = np.abs(load).max()
for f in range(3):
    im = ax[f].imshow(load[f].reshape(NT, NS), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
    ax[f].set_xticks(range(NS)); ax[f].set_xticklabels([f"{s:+.0f}" if s == int(s) else "" for s in S_GRID], fontsize=7)
    ax[f].set_yticks(range(NT)); ax[f].set_yticklabels([f"{int(round(t * 365))}d" for t in TAU_GRID], fontsize=7)
    ax[f].set_xlabel("sns s"); ax[f].set_title(f"{names[f]} ({expl[f]:.0%})", fontsize=9); ax[f].grid(False)
ax[0].set_ylabel("maturity")
fig.colorbar(im, ax=ax, shrink=0.85, label="loading (log-vol)")
fig.savefig(os.path.join(OUT, "pca_factors.png"), bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- strategy variants
sig = pd.read_parquet(os.path.join(ROOT, "strategy", "signal.parquet"))
hs = pd.read_csv(os.path.join(ROOT, "strategy", "half_spreads.csv"), index_col=0)
X_ = ("GME", "VIX")
VARIANTS = {"A  top |z|, flat at close": dict(), "B  top |z|, no GME/VIX": dict(exclude=X_),
            "C  top edge, flat at close": dict(rank="edge"), "D  top edge, held ≤3d": dict(rank="edge", overnight=True),
            "E  top edge, no GME/VIX, ≤3d": dict(rank="edge", exclude=X_, overnight=True),
            "F  as E, |z|≥3": dict(rank="edge", exclude=X_, overnight=True, z_in=3.0)}
trades = {k: backtest(sig, panel, hs, **kw) for k, kw in VARIANTS.items()}
col = dict(zip(VARIANTS, [GREY, "#c7c7c7", "#edae49", "#8fb0d9", BLUE, "#00798c"]))
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0), gridspec_kw={"width_ratios": [1.45, 1]})
for k, tr in trades.items():
    s = tr.sort_values("t_out")
    ax[0].plot(pd.to_datetime(s.t_out), s.resid_net.cumsum(), color=col[k], lw=2.2 if k[0] in "DE" else 1.3, label=k)
ax[0].axhline(0, color="black", lw=0.6)
ax[0].set_ylabel("cum. net PnL (vol pts)"); ax[0].set_title("Out-of-sample, factor-hedged, after costs", fontsize=9)
ax[0].legend(fontsize=6.5, ncol=2, loc="lower left"); ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
lab = [k.split()[0] for k in VARIANTS]
hed = [tr.resid_net.mean() for tr in trades.values()]
raw = [tr.raw_net.mean() for tr in trades.values()]
ix = np.arange(len(lab))
ax[1].bar(ix - 0.2, hed, 0.4, color=BLUE, label="factor-hedged")
ax[1].bar(ix + 0.2, raw, 0.4, color=RED, label="no factor hedge")
ax[1].axhline(0, color="black", lw=0.6); ax[1].set_xticks(ix); ax[1].set_xticklabels(lab)
ax[1].set_ylabel("net PnL / trade (vol pts)"); ax[1].set_title("Net per trade", fontsize=9); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "strategy.png")); plt.close(fig)
print("expl", np.round(expl, 3), {k: (len(t), round(t.resid_net.mean(), 2)) for k, t in trades.items()})
