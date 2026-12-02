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

# 1. 3-D surface of sigma sqrt(tau) + term structure ---------------------------------------
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401
from surface_panel import load_day  # noqa: E402
from market_data import build_slices  # noqa: E402
WHEN = pd.Timestamp("2026-10-01 11:15")
st = states[WHEN]
exps = [e for e in sorted(k for k in st if isinstance(k, pd.Timestamp))]
raw = load_day("NVDA", DAY)
mkt = {d["expiration"]: d for d in build_slices(raw[raw.quote_datetime == WHEN], exps, s_max=3.75, r=0.04,
                                                 max_vol_spread=0.10, rel_vol_spread=0.25)}
KG = np.arange(160.0, 330.0 + 0.5, 1.0)
TD = np.array([st[e][0].tau for e in exps]) * 365
Z = np.full((len(exps), len(KG)), np.nan)
for j, e in enumerate(exps):
    f, F = st[e]
    k = np.log(KG / F)
    m = (k >= f.k_range[0]) & (k <= f.k_range[1])
    Z[j, m] = np.sqrt(f.total_var_k(k[m]))                        # sigma sqrt(tau) = sqrt(w)
fig = plt.figure(figsize=(9.6, 3.9))
ax3 = fig.add_axes([-0.04, -0.06, 0.62, 1.08], projection="3d")
Kx, Ty = np.meshgrid(KG, TD)
ax3.plot_surface(Kx, Ty, np.ma.masked_invalid(Z) * 100, cmap="Blues", vmin=-4, vmax=np.nanmax(Z) * 100,
                 edgecolor="none", alpha=0.75, rstride=1, cstride=1, antialiased=True)
cmap_l = plt.cm.Blues(np.linspace(0.45, 1, len(exps)))
for j, e in enumerate(exps):
    f, F = st[e]
    kk = np.linspace(max(f.k_range[0], np.log(KG[0] / F)), min(f.k_range[1], np.log(KG[-1] / F)), 120)
    ax3.plot(F * np.exp(kk), np.full_like(kk, f.tau * 365), np.sqrt(f.total_var_k(kk)) * 100, color=cmap_l[j], lw=1.4)
    d = mkt.get(e)
    if d is not None:
        m = (d["K"] >= KG[0]) & (d["K"] <= KG[-1])
        ax3.scatter(d["K"][m], np.full(m.sum(), d["tau"] * 365), d["vol_mid"][m] * np.sqrt(d["tau"]) * 100,
                    s=1.5, color="black", depthshade=False)
ax3.set_box_aspect((1.5, 1.2, 0.9))
ax3.set_xlabel("strike K", fontsize=8, labelpad=0); ax3.set_ylabel("τ (days)", fontsize=8, labelpad=0)
ax3.set_zlabel("σ√τ (%)", fontsize=8, labelpad=0)
ax3.tick_params(labelsize=7, pad=0)
ax3.view_init(elev=24, azim=-122)
ax3.set_title("NVDA total std. dev. σ√τ (K, τ) — fitted smiles, dots = market mids", fontsize=9, y=0.98)
ax2 = fig.add_axes([0.66, 0.16, 0.32, 0.68])
for kv, c in zip([-0.10, -0.05, 0.0, 0.05], [GREY, TEAL, BLUE, GOLD]):
    pts = [(st[e][0].tau * 365, np.sqrt(st[e][0].total_var_k([kv])[0])) for e in exps if st[e][0].k_range[0] <= kv <= st[e][0].k_range[1]]
    x, y = zip(*pts)
    ax2.plot(x, y, "o-", color=c, lw=3 if kv == 0 else 1.3, ms=3, label=f"k = {kv:+.2f}")
ax2.set_xlabel("τ (days)"); ax2.set_ylabel("σ√τ")
ax2.set_title("σ√τ rises with maturity at fixed k:\nno calendar arbitrage", fontsize=8)
ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax2.legend(fontsize=7)
fig.savefig(os.path.join(OUT, "surface.png")); plt.close(fig)

# 2. PnL through the day: unhedged vs delta-hedged, spot below -----------------------------
from pnl_attribution import entry_edge, inputs, bs, R, Q  # noqa: E402
a0 = inputs(states[T0], book)
theo0 = bs(a0["S"], book.K.values, a0["sig"], a0["tau"], R, Q, a0["b"], book.is_call.values)["V"]
edge = entry_edge(book, theo0, DAY, T0).edge_net.sum()
att = {"unhedged": attribute(states, book), "delta-hedged": attribute(states, book, delta_hedged=True)}
CASES = {"unhedged": GREY, "delta-hedged": BLUE}
fig, ax = plt.subplots(2, 1, figsize=(8.6, 3.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for name, A in att.items():
    x = pd.to_datetime(A.time); y = edge + A.actual.cumsum()
    ax[0].plot(x, y, color=CASES[name], lw=2, label=f"{name}: {y.iloc[-1]:+,.0f} $ at close")
ax[0].axhline(edge, color=GREY, ls=":", lw=1)
ax[0].legend(fontsize=8, loc="lower right", title=f"entry edge {edge:,.0f} $ (dotted)", title_fontsize=7)
ax[0].set_ylabel("PnL net of fees ($)"); ax[0].set_title("Book PnL through the day: unhedged vs delta-hedged")
ax[0].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ax[1].plot(pd.to_datetime(att["unhedged"].time), att["unhedged"].S, color="black", lw=1.2); ax[1].set_ylabel("spot")
ax[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "pnl_day.png")); plt.close(fig)

# 3. decomposition through the day: hourly stacked bars + cumulative line ----------------
GROUPS = {"Delta": (["Delta"], BLUE), "Gamma (impl.−real.)": (["Gamma: implied-realised"], RED),
          "Theta (fwd/fin.)": (["Theta: forward/financing"], GOLD), "Vega level": (["Vega: level"], TEAL),
          "Vega skew": (["Vega: skew"], GREEN), "Vega kurt.+shape": (["Vega: kurtosis", "Vega: shape (other)"], PURPLE),
          "Vega smile roll": (["Vega: smile roll"], "#7fb3d5"), "Vanna+Volga": (["Vanna", "Volga"], GREY)}
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3))
for a_, (name, A) in zip(ax, att.items()):
    hour = pd.to_datetime(A.time).dt.floor("h")
    H = pd.DataFrame({g: A[c].sum(axis=1) for g, (c, _) in GROUPS.items()}).groupby(hour.values).sum()
    xs = np.arange(len(H)); pos = np.zeros(len(H)); neg = np.zeros(len(H))
    for g, (_, colr) in GROUPS.items():
        if name == "delta-hedged" and g == "Delta": continue
        v = H[g].values
        a_.bar(xs, np.where(v > 0, v, 0), bottom=pos, color=colr, width=0.7, label=g)
        a_.bar(xs, np.where(v < 0, v, 0), bottom=neg, color=colr, width=0.7)
        pos += np.where(v > 0, v, 0); neg += np.where(v < 0, v, 0)
    a_.plot(xs, H.sum(axis=1).cumsum(), color="black", lw=2, marker="o", ms=3, label="cumulative total")
    a_.axhline(0, color="black", lw=0.6)
    span = max(pos.max(), -neg.min(), np.abs(H.sum(axis=1).cumsum()).max())
    a_.set_ylim(min(neg.min(), H.sum(axis=1).cumsum().min()) - 0.08 * span, max(pos.max(), H.sum(axis=1).cumsum().max()) + 0.08 * span)
    a_.set_xticks(xs); a_.set_xticklabels([f"{h:%H}h" for h in H.index], fontsize=7)
    a_.set_title(f"{name}: PnL by bucket, per hour"); a_.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(os.path.join(OUT, "decomposition.png")); plt.close(fig)
A, Au = att["delta-hedged"], att["unhedged"]

# 3b. jump overlay: Monte-Carlo of the policies ------------------------------------------
from jump_riccati import hedged_inputs, policy_comparison, risk_table  # noqa: E402
cov_f, _ = factor_cov()
eta, info = calibrate_eta()
G, greeks = exposures(states[T0], book)
J = jump_vectors(states[T0], book)
liq = liquidity(book, DAY)
qv = book.qty.values.astype(float)
g, gJ, T = 1e-6, 5e-6, 5 / 252
G_h, J_h = hedged_inputs(G, J, greeks)
mc = {"unhedged": policy_comparison(qv, G, cov_f, J, eta, liq, g, gJ, T, n_paths=10000, seed=0),
      "delta-hedged": policy_comparison(qv, G_h, cov_f[1:, 1:], J_h, eta, liq, g, gJ, T, n_paths=10000, seed=0)}
POL = {"no control": GREY, "diffusive Riccati": "#8fb0d9", "Riccati + jump overlay": BLUE}
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.1), gridspec_kw={"width_ratios": [1.3, 1]})
xl = np.linspace(0, 1500, 400)
for pol, colr in POL.items():
    loss = -mc["delta-hedged"][pol]["pnl"] / 1e3
    ax[0].semilogy(xl, [(loss > v).mean() for v in xl], color=colr, lw=2.2, label=pol)
ax[0].axhline(0.01, color="black", lw=0.6, ls=":"); ax[0].text(1480, 0.011, "1%", fontsize=7, ha="right")
ax[0].set_ylim(1e-4, 1); ax[0].set_xlabel("loss over 5 days (k$)"); ax[0].set_ylabel("probability of a larger loss")
ax[0].set_title("Delta-hedged book: how often do we lose more than x?"); ax[0].legend(fontsize=7)
xs = np.arange(3); w = 0.38
for k, (case, hatch) in enumerate([("unhedged", "///"), ("delta-hedged", "")]):
    es = risk_table(mc[case])["ES 1% (avg loss in worst 1%)"] / 1e3
    bars = ax[1].bar(xs + (k - 0.5) * w, es.values, w, color=[POL[p] for p in es.index], hatch=hatch, edgecolor="white", label=case)
    for b_, v in zip(bars, es.values):
        ax[1].text(b_.get_x() + b_.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=7)
ax[1].set_xticks(xs); ax[1].set_xticklabels(["no\ncontrol", "diffusive\nRiccati", "Riccati +\njump overlay"], fontsize=7)
ax[1].set_ylabel("k$"); ax[1].set_title("Avg loss in worst 1% (ES)\nhatched = unhedged, plain = hedged", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "mc.png")); plt.close(fig)
OM = G @ cov_f @ G.T
OJ = jump_cov(J, eta)
L = np.diag(liq.l.values)
_, Pd = solve_riccati(g * OM, L, T)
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

pd.Series({"resid": att["delta-hedged"].residual.sum(), "maxstep": A.residual.abs().max(), "eta10": eta[0.10], "eta20": eta[0.20],
           **info}).to_csv(os.path.join(OUT, "numbers.csv"))
print("figures written to", OUT)

# 5. Q2: cumulative residual, raw parity borrow vs fixed daily borrow ----------------------
st_raw = load_states(DAY, fixed_borrow=False)
A_raw = attribute(st_raw, book, delta_hedged=True)
A_fix = att["delta-hedged"]
fig, ax = plt.subplots(figsize=(4.6, 2.7))
ax.plot(pd.to_datetime(A_raw.time), A_raw.residual.cumsum(), color=RED, lw=2, label=f"raw parity borrow: {A_raw.residual.sum():+,.0f} $")
ax.plot(pd.to_datetime(A_fix.time), A_fix.residual.cumsum(), color=BLUE, lw=2, label=f"fixed daily borrow: {A_fix.residual.sum():+,.2f} $")
ax.axhline(0, color="black", lw=0.6)
ax.set_ylabel("cumulative residual ($)"); ax.legend(fontsize=7, loc="lower left")
ax.set_title("Reconciliation residual through the day", fontsize=9)
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "residual.png")); plt.close(fig)

# 6. why jumps: share of daily variance that arrives overnight, per ticker ------------------
from surface_panel import TICKERS, load_panel  # noqa: E402
from jump_riccati import STEPS_PER_YEAR  # noqa: E402
pn = load_panel(); pn["day"] = pd.to_datetime(pn.time).dt.normalize()
rows = []
for tk in [x for x in TICKERS if x != "VIX"]:     # VIX: no spot, the front future rolls -> not comparable
    gg = pn[pn.ticker == tk].sort_values("time")
    px = gg.F_near if tk == "VIX" else gg.S
    gg = gg.assign(lp=np.log(px.values))
    intra = gg.groupby("day").lp.diff().dropna().var() * STEPS_PER_YEAR
    cc = np.log(gg.groupby("day").apply(lambda d: (d.F_near if tk == "VIX" else d.S).iloc[-1])).diff().dropna().var() * 252
    rows.append((tk, np.sqrt(intra), np.sqrt(cc)))
gv = pd.DataFrame(rows, columns=["ticker", "intraday", "close_close"]).set_index("ticker")
gv["gap share"] = (1 - gv.intraday ** 2 / gv.close_close ** 2).clip(lower=0)
fig, ax = plt.subplots(figsize=(4.6, 2.7))
ix = np.arange(len(gv))
ax.bar(ix - 0.2, gv.intraday * 100, 0.4, color="#8fb0d9", label="intraday (diffusion)")
ax.bar(ix + 0.2, gv.close_close * 100, 0.4, color=BLUE, label="close-to-close (incl. gaps)")
for i, (a_, s_) in enumerate(zip(gv.close_close, gv["gap share"])):
    ax.text(i + 0.2, a_ * 100 + 1.5, f"{s_:.0%}", ha="center", fontsize=6.5, color=RED)
ax.set_xticks(ix); ax.set_xticklabels(gv.index, fontsize=7); ax.set_ylabel("annualised vol (%)")
ax.set_title("Realised vol, Sep 2026 (red: share of variance in overnight gaps)", fontsize=8)
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "gaps.png")); plt.close(fig)
print(gv.round(3))
