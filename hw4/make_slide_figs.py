"""Static figures for the Beamer slides (matplotlib -> hw4/slides/figs/*.png)."""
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
sys.path.insert(0, HERE)
from jump_riccati import (calibrate_eta, exposures, factor_cov, jump_cov, jump_vectors, liquidity,  # noqa: E402
                          solve_riccati)
from pnl_attribution import BUCKETS, attribute, load_states, random_book  # noqa: E402

OUT = os.path.join(HERE, "slides", "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 200, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GOLD, TEAL, GREEN, PURPLE, GREY = "#1f4e99", "#d1495b", "#edae49", "#00798c", "#66a182", "#8d6a9f", "#999999"
DAY = "20261001"
states = load_states(DAY)
T0 = min(states)
book = random_book(states[T0])

# 1. smiles + sigma sqrt(tau) ------------------------------------------------------------
st = states[pd.Timestamp("2026-10-01 11:15")]
exps = [e for e in sorted(k for k in st if isinstance(k, pd.Timestamp))]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
cm = plt.cm.Blues(np.linspace(0.35, 1, len(exps)))
for e, c in zip(exps, cm):
    f, F = st[e]
    k = np.linspace(*f.k_range, 200)
    ax[0].plot(F * np.exp(k), f.vol_k(k), color=c, lw=1.4)
ax[0].set_xlabel("strike K"); ax[0].set_ylabel("implied vol"); ax[0].set_title("NVDA smiles, 2026-10-01 11:15 (all expiries)")
ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
for kv, c in zip([-0.10, -0.05, 0.0, 0.05], [GREY, TEAL, BLUE, GOLD]):
    pts = [(st[e][0].tau * 365, np.sqrt(st[e][0].total_var_k([kv])[0])) for e in exps if st[e][0].k_range[0] <= kv <= st[e][0].k_range[1]]
    x, y = zip(*pts)
    ax[1].plot(x, y, "o-", color=c, lw=3 if kv == 0 else 1.3, ms=3, label=f"k = {kv:+.2f}")
ax[1].set_xlabel("τ (days)"); ax[1].set_ylabel("σ√τ"); ax[1].set_title("σ√τ rises with maturity: no calendar arb.")
ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "surface.png")); plt.close(fig)

# 2. attribution -------------------------------------------------------------------------
A = attribute(states, book, delta_hedged=True)
x = pd.to_datetime(A.time)
groups = {"Gamma (impl.−real.)": (["Gamma: implied-realised"], RED), "Theta (fwd/fin.)": (["Theta: forward/financing"], GOLD),
          "Vega level": (["Vega: level"], TEAL), "Vega skew": (["Vega: skew"], GREEN),
          "Vega kurt.+shape": (["Vega: kurtosis", "Vega: shape (other)"], PURPLE), "Vega smile roll": (["Vega: smile roll"], BLUE),
          "Vanna+Volga": (["Vanna", "Volga"], GREY)}
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
for g, (cols, c) in groups.items():
    ax[0].plot(x, A[cols].sum(axis=1).cumsum(), color=c, lw=1.3, label=g)
ax[0].plot(x, A.actual.cumsum(), color="black", lw=2, ls=":", label="actual (full reval)")
ax[0].set_title("Delta-hedged book: cumulative PnL by bucket ($)"); ax[0].legend(fontsize=6, ncol=2)
ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
Au = attribute(states, book)
sh = pd.DataFrame({n: {k: B[k].cov(B.actual) / B.actual.var() for k in BUCKETS} for n, B in [("unhedged", Au), ("delta-hedged", A)]})
sh = sh.loc[sh.abs().max(axis=1) > 0.01]
idx = np.arange(len(sh))
ax[1].barh(idx - 0.2, sh["unhedged"], 0.4, color=GREY, label="unhedged")
ax[1].barh(idx + 0.2, sh["delta-hedged"], 0.4, color=BLUE, label="delta-hedged")
ax[1].set_yticks(idx); ax[1].set_yticklabels(sh.index, fontsize=7); ax[1].invert_yaxis()
ax[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax[1].set_title("Share of PnL variance"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "attribution.png")); plt.close(fig)

# 3. jump overlay ------------------------------------------------------------------------
cov_f, _ = factor_cov()
eta, info = calibrate_eta()
G, _ = exposures(states[T0], book)
OM = G @ cov_f @ G.T
J = jump_vectors(states[T0], book)
OJ = jump_cov(J, eta)
liq = liquidity(book, DAY)
L = np.diag(liq.l.values)
qv = book.qty.values.astype(float)
g, gJ, T = 1e-6, 5e-6, 5 / 252
_, Pd = solve_riccati(g * OM, L, T)
_, Pj = solve_riccati(g * OM + gJ * OJ, L, T)
lab = [f"{e.strftime('%m-%d')} {int(k)}{'C' if c else 'P'}" for e, k, c in zip(book.expiration, book.K, book.is_call)]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
i = np.arange(len(lab))
ax[0].bar(i - 0.2, -Pd[0] @ qv, 0.4, color="#8fb0d9", label="diffusive only")
ax[0].bar(i + 0.2, -Pj[0] @ qv, 0.4, color=BLUE, label="with jump overlay")
ax[0].set_xticks(i); ax[0].set_xticklabels(lab, rotation=70, fontsize=6); ax[0].axhline(0, color="black", lw=0.6)
ax[0].set_title("Optimal deflection d* = −Πq ($/contract)"); ax[0].legend(fontsize=7)
lim_d, lim_j = liq.psi / np.diag(Pd[0]), liq.psi / np.diag(Pj[0])
ax[1].scatter(lim_d, lim_j, color=BLUE, s=14)
lo, hi = min(lim_j.min(), lim_d.min()) * 0.7, max(lim_d.max(), lim_j.max()) * 1.4
ax[1].plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi)
ax[1].set_xlabel("soft limit ψ/Π_ii, diffusive (contracts)"); ax[1].set_ylabel("with jumps")
ax[1].set_title(f"Soft limits {np.min(lim_d / lim_j):.0f}–{np.max(lim_d / lim_j):.0f}× tighter")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "jumps.png")); plt.close(fig)

# 4. validation --------------------------------------------------------------------------
sc = np.array([1.0, 0.3, 0.1, 0.03, 0.01])
gap = [np.linalg.norm(solve_riccati(g * OM + gJ * jump_cov(J, {m: s * e for m, e in eta.items()}), L, T, 2000)[1][0] - Pd[0])
       / np.linalg.norm(Pd[0]) for s in sc]
OMf = OM + 0.01 * np.mean(np.diag(OM)) * np.eye(len(OM))
P0f = solve_riccati(g * OMf, L, T, 2000)[1][0]
scf = np.array([1e-4, 3e-5, 1e-5, 3e-6])
gapf = [np.linalg.norm(solve_riccati(g * OMf + s * gJ * OJ, L, T, 2000)[1][0] - P0f) / np.linalg.norm(P0f) for s in scf]
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.loglog(sc, gap, "o-", color=BLUE, label=f"rank-3 Ω: slope {np.polyfit(np.log(sc[-2:]), np.log(gap[-2:]), 1)[0]:.2f} (½)")
ax.loglog(scf, gapf, "s-", color=RED, label=f"full-rank Ω: slope {np.polyfit(np.log(scf), np.log(gapf), 1)[0]:.2f} (1)")
ax.set_xlabel("η_J scale"); ax.set_ylabel("‖Π_J − Π_diff‖ / ‖Π_diff‖"); ax.legend(fontsize=7)
ax.set_title("Collapse to the diffusive Riccati as η_J → 0")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "validation.png")); plt.close(fig)

pd.Series({"resid": A.residual.sum(), "maxstep": A.residual.abs().max(), "eta10": eta[0.10], "eta20": eta[0.20],
           **info}).to_csv(os.path.join(OUT, "numbers.csv"))
print("figures written to", OUT)
