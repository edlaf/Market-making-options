import os
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Exercise Lecture 4 — PnL Attribution & Risk Control
**MTH 9871 – Market Making** · Inventory and risk management

Part 1 attributes the PnL of an option book to its Greeks, and that attribution is only as good as the **implied-vol surface** used to mark the book. This first section therefore rebuilds the surface from Exercise 3 on fresh OPRA data, with one upgrade: Exercise 3 fitted a single expiry, but a book with several expiries needs a **surface that is also free of calendar arbitrage**.

| Step | What | Section |
|---|---|---|
| 1 | Load one OPRA snapshot (NVDA, 2026-10-01, 11:15) | 1.1 |
| 2 | Implied forward per expiry from put–call parity, Black-76 implied vols | 1.2 |
| 3 | Cubic B-spline in standard-normal-strike space with no-arb constraints (Exercise 3) | 1.3 |
| 4 | **Sequential calendar fit**: shortest expiry first, each next expiry penalised for crossing the previous one | 1.4 |
| 5 | The fitted surface | 1.5 |
| 6 | Static no-arbitrage checks (calendar, Durrleman, call-price convexity) | 1.6 |

The fitting code lives in `hw4/market_data.py` (data → implied vols) and `hw4/vol_surface.py` (spline fit); this notebook explains and drives it.
""")

code(r"""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib import cm
import plotly.graph_objects as go
from plotly.subplots import make_subplots
sys.path.insert(0, "hw4")
from market_data import load_snapshot, build_slices, black_price
from vol_surface import (fit_surface, calendar_violation, durrleman_g, common_k_grid,
                         basis_matrix, DEFAULT_NODES)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.precision", 4)
""")

md(r"""
## 1.1 Data

OPRA 1-minute snapshots (`202610/NVDA_20261001.parquet`): for every (expiry, strike, call/put) we get the consolidated NBBO bid/ask with sizes, the underlying bid/ask, volume and open interest.

Choices:
* **NVDA**: a liquid single stock with weekly expiries and a negligible dividend.
* **Snapshot 11:15**: away from the open and the close, when quotes are at their tightest.
* **All expiries up to 2026-11-20**, from 1 day (10-02) to 50 days: 12 expiries. Beyond about 2 months the flat-rate assumption starts to matter (Exercise 3 guideline).
""")

code(r"""
WHEN = "2026-10-01 11:15"
snap = load_snapshot("202610/NVDA_20261001.parquet", WHEN)
expiries = [e for e in sorted(snap.expiration.unique())
            if pd.Timestamp(e) <= pd.Timestamp("2026-11-30")]
print(f"spot mid = {snap.S.iloc[0]:.3f}   |   {len(expiries)} expiries:",
      [str(pd.Timestamp(e).date()) for e in expiries])
""")

md(r"""
## 1.2 Forward and implied vols

**Time to expiry.** $\tau = (T_{16:00} - t)/365$ days, calendar time (ACT/365).

**Discounting.** $D = e^{-r\tau}$ with a flat $r = 4\%$. With $\tau < 2$ months, $D \in [0.995, 1]$, so a 50 bp error in $r$ moves prices by less than 0.01% and is irrelevant here.

**Implied forward.** Put–call parity gives $C - P = D\,(F - K)$, so each strike provides its own estimate
$$F_K = K + \frac{C_{mid} - P_{mid}}{D},$$
and we take the **median over the 6 strikes closest to spot**: they have the tightest quotes and the least early-exercise premium (NVDA options are American). The implied forward absorbs **dividends and borrow**, so neither has to be modelled separately. We also tried estimating $D$ jointly by regressing $C-P$ on $K$, but it gave $D > 1$: the parity relation is too noisy to pin $D$ from options this short.

**Implied vols.** We invert Black-76 on the forward for bid, ask and mid, always on the **OTM** option (puts for $K<F$, calls for $K \ge F$). OTM options carry no intrinsic value and almost no early-exercise premium. The solver is a vectorised bisection: Black-76 prices are monotone in $\sigma$, so it always converges, and quotes outside the no-arbitrage bounds return NaN.

**Coordinates.**
$$k = \log(K/F), \qquad s = \frac{k}{\sigma_{ref}\sqrt{\tau}},$$
where $\sigma_{ref}$ is the market ATM mid vol, interpolated linearly at $k=0$.

**Filters.** We keep only two-sided quotes with $|s| \le 3.75$ (Exercise 3 range) and a **bid/ask vol spread ≤ 10 vol points**. The spread filter matters for the sequential fit, as explained in 1.4.
""")

code(r"""
slices = build_slices(snap, expiries, s_max=3.75, r=0.04, max_vol_spread=0.10)
pd.DataFrame([{"expiry": d["expiration"].date(), "tau (days)": d["tau"] * 365, "F": d["F"],
               "F - S": d["F"] - d["S"], "ATM vol (mkt)": d["sigma_ref"], "# quotes": len(d["s"]),
               "s range": f"[{d['s'].min():.2f}, {d['s'].max():.2f}]",
               "median vol spread": np.median(d["vol_ask"] - d["vol_bid"])} for d in slices])
""")

md(r"""
## 1.3 The per-expiry spline model (Exercise 3)

For each expiry we fit the **per-annum variance** as a cubic B-spline in sns space:
$$v(s) = \sigma^2(s) = \sum_i \beta_i B_i(s), \qquad \text{nodes } s \in \{-3.5,-2,-1,-0.5,0,0.25,0.5,1,1.5,2,3.5\},$$
with nodes concentrated near the money, where the smile bends the most. Outside the node range the curve is extended **linearly in $s$** (value plus end slope), which makes total variance asymptotically linear in $k$ (condition C6 of the lecture).

Because $v$ is **linear in $\beta$**, every quantity below (fitted values, derivatives, the calendar penalty) is linear in $\beta$, and the whole fit is a convex QP solved with `cvxpy`.

**Objective.**
$$\min_\beta\; \frac1N\sum_j w_j\big(v(s_j) - \sigma_{mid,j}^2\big)^2 \;+\; \mu \int v''(s)^2\,ds,\qquad w_j \propto \frac{1}{\sigma_{ask,j}-\sigma_{bid,j}}.$$
* **Weights = inverse bid/ask spread in vol**, $w_j = 1/(\sigma_{ask,j}-\sigma_{bid,j})$ (normalised to mean 1): a quote with a 0.3-vol-point spread counts 10× more than one with a 3-point spread. Tight quotes are the ones the market really stands behind.
* The roughness term ($\mu = 10^{-3}$) is new compared with Exercise 3. Without it, an illiquid weekly with only a few wide wing quotes lets the spline oscillate, and its linear extrapolation then explodes, as we saw for 11-13 below. It also removes most butterfly violations (1.6).

**Constraints**, enforced inside the QP rather than checked afterwards:
* $v(0) \ge \varepsilon$ and $v(s_j) \ge 0$ at the data (positivity);
* $v'(s_{min}) \le 0 \le v'(s_{max})$, so the wings go up;
* **Roger Lee bound.** $|\partial_k w| < 2$ with $w = \tau v$ and $\partial s/\partial k = 1/(\sigma_{ATM}\sqrt\tau)$ gives
$$|\partial_k w| = \frac{\tau\,|v'(s)|}{\sigma_{ATM}\sqrt\tau} < 2 \;\Longleftrightarrow\; |v'(s)| < \frac{2\,\sigma_{ATM}}{\sqrt\tau},\qquad \sigma_{ATM} = \sqrt{v(0)} = \sqrt{E_{atm}^\top\beta}.$$
$\sigma_{ATM}$ is the fit's own value at $s=0$, not an input. Since $\sqrt{\cdot}$ of a linear function is **concave**, the constraint "linear ≤ concave" is convex, so cvxpy can handle it with no bootstrapping loop.
""")

md(r"""
## 1.4 Sequential calendar-arbitrage fit

**The condition.** With $k$ forward log-moneyness, the surface is free of calendar arbitrage iff total variance is non-decreasing in maturity at fixed $k$ (lecture condition C4):
$$w(k,\tau_2) \ge w(k,\tau_1) \quad \forall k,\ \tau_2 > \tau_1, \qquad w = \sigma^2\tau.$$
Fitting each expiry on its own does not guarantee this: two noisy smiles can cross.

**The method: fit period by period, from the shortest expiry up, with a growing calendar penalty.**
1. Fit $\tau_1$ (the 1-day expiry) on its own, exactly as in 1.3: bid/ask-weighted, no calendar term.
2. For $j = 2,3,\dots$ (5 days, 7 days, …): freeze the already-fitted curve $w_{j-1}$ and fit $\tau_j$ with an extra loss on a common grid $\{k_g\}$:
$$\mathcal L_{cal} = \lambda_j \cdot \frac1G\sum_g \left[\frac{\big(w_{j-1}(k_g) - \tau_j\, v_j(s_j(k_g))\big)_+}{\tau_j}\right]^2,\qquad s_j(k) = \frac{k}{\sigma_{ref,j}\sqrt{\tau_j}}.$$
   * The loss is **zero when there is no arbitrage** and grows quadratically with the size of the crossing. A squared hinge keeps the QP smooth.
   * $w_{j-1}(k_g)$ is a fixed number, and $v_j(s_j(k_g)) = B(s_j(k_g))\,\beta_j$ is linear in $\beta_j$ because $\sigma_{ref,j}$ is fixed. So $(\cdot)_+^2$ of an affine function is convex and the problem **stays a QP**.
   * Dividing by $\tau_j$ puts the loss in per-annum variance units, the same units as the data term, so $\lambda$ has a stable meaning across expiries.
   * The grid $k_g$ (201 points) spans the **union of the quoted strike ranges** of both expiries: wherever either expiry has a market price, we want them ordered.
   * **The penalty grows with the square root of maturity**: $\lambda_j = \lambda_0\sqrt{\tau_j/\tau_1}$ with $\lambda_0 = 10^3$, so about $1.9\cdot10^3$ for the 4-day expiry and $6.5\cdot10^3$ for the 50-day one. $\sqrt\tau$ is the natural time scale of the smile (it is the scaling of the sns coordinate). Short expiries have the noisiest, most event-driven smiles, so we let them deviate a bit. Long expiries are the anchor of the surface and must be strictly ordered.
   * $\lambda \to \infty$ is the hard constraint $w_j \ge w_{j-1}$ on the grid. We implement it directly (`lam=np.inf`) as a reference.
3. Each new expiry only has to sit above one curve: the previous one, which itself sits above all earlier ones. Pairwise ordering is therefore enough for the whole surface by transitivity.

**Why a penalty and not a hard constraint?** Market quotes are noisy. With a finite $\lambda$, the fit can accept a tiny crossing when the market really prices one within bid/ask, instead of distorting the curve to remove it. In practice the growing schedule already drives every violation to zero (below $10^{-6}$ in total variance).

**Caveat: errors only flow forward.** Earlier expiries are never revised, so a bad short-expiry fit drags every longer expiry. Here, without the vol-spread filter, the illiquid weekly **11-13** (wing quotes with 30+ vol-point spreads) had an over-steep right wing. Forcing the liquid monthly **11-20** above it pushed 11-20 out of its bid/ask on 55% of strikes. Filtering quotes with spread above 10 vol points removes the problem at its source.
""")

code(r"""
LAM0, MU = 1e3, 1e-3
SEQ = "sequential, λ_j = λ0·√(τj/τ1)"
fits = {"independent (λ=0)": fit_surface(slices, lam=0.0, smooth=MU, growing=False),
        SEQ: fit_surface(slices, lam=LAM0, smooth=MU, growing=True),
        "sequential hard (λ=∞)": fit_surface(slices, lam=np.inf, smooth=MU, growing=False)}

def diagnostics(fs):
    cal = [0.0] + calendar_violation(fs)
    rows = []
    for f, d, c in zip(fs, slices, cal):
        v = f.vol(d["s"])
        rows.append({"expiry": d["expiration"].date(), "ATM vol": f.atm_vol,
                     "in bid/ask": np.mean((v >= d["vol_bid"]) & (v <= d["vol_ask"])),
                     "RMSE (vol pts)": 100 * np.sqrt(np.mean((v - d["vol_mid"]) ** 2)),
                     "max cal. viol. vs prev (Δw)": c,
                     "min Durrleman g": durrleman_g(f, np.linspace(*f.k_range, 400)).min()})
    return pd.DataFrame(rows).set_index("expiry")

summary = pd.concat({name: diagnostics(fs).agg({"in bid/ask": "mean", "RMSE (vol pts)": "mean",
                                                "max cal. viol. vs prev (Δw)": "max",
                                                "min Durrleman g": "min"}) for name, fs in fits.items()}, axis=1).T
summary
""")

md(r"""
The independent fit leaves a calendar crossing of order $10^{-4}$ in total variance between 10-14 and 10-16, and $10^{-3}$ between 11-06 and 11-13. Both disappear in the sequential fit, while the in-bid/ask ratio and the RMSE are essentially unchanged. The penalty only moves the curves where they actually crossed. We keep the **growing-λ sequential fit** as the working surface. Per expiry:
""")

code(r"""
fs = fits[SEQ]
diagnostics(fs)
""")

md(r"""
## 1.5 The fitted surface

Four views:
1. **Smiles per expiry** with market bid/ask vols. The fit should sit inside the bars.
2. **Total variance $w(k)$**: the calendar condition is simply that the curves never cross, longer expiries on top.
3. **3-D surface of the total standard deviation** $\sigma\sqrt\tau\,(K,\tau)$ against the strike, each expiry drawn only on its quoted strikes. This is the quantity that must increase with $\tau$. Short expiries quote a narrow range of strikes and long ones a wide range.
4. **Heat map** of the same surface, with the market quotes overlaid.

Curves are drawn only on each expiry's **quoted strike range**. Beyond it the spline is a linear extrapolation that the calendar penalty does not see.

Color encodes maturity: one hue, light for short and dark for long.
""")

code(r"""
taus = np.array([d["tau"] for d in slices])
def col(tau):                                    # light blue (short) -> dark blue (long)
    r, g, b, _ = cm.Blues(0.35 + 0.65 * (tau - taus.min()) / (taus.max() - taus.min()))
    return f"rgb({int(255*r)},{int(255*g)},{int(255*b)})"

FIT_C, BA_C, MID_C = "#1f4e99", "rgba(120,120,120,0.75)", "#222222"
n = len(slices); ncol = 4; nrow = int(np.ceil(n / ncol))
titles = []
for f, d in zip(fs, slices):
    inside = np.mean((f.vol(d["s"]) >= d["vol_bid"]) & (f.vol(d["s"]) <= d["vol_ask"]))
    titles.append(f"{d['expiration'].date()} · τ={d['tau']*365:.1f}d · {inside:.0%} in bid/ask")
fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles,
                    horizontal_spacing=0.05, vertical_spacing=0.09)
for j, (f, d) in enumerate(zip(fs, slices)):
    r, c = j // ncol + 1, j % ncol + 1
    KK = np.linspace(d["K"].min(), d["K"].max(), 300)
    mid = 0.5 * (d["vol_bid"] + d["vol_ask"])
    hover = [f"K={K:.1f}<br>bid {b:.2%} / ask {a:.2%}<br>mid {m:.2%}<br>fit {v:.2%}"
             for K, b, a, m, v in zip(d["K"], d["vol_bid"], d["vol_ask"], d["vol_mid"], f.vol(d["s"]))]
    fig.add_trace(go.Scatter(x=d["K"], y=mid, mode="markers", marker=dict(size=0.1, color=BA_C),
                             error_y=dict(type="data", symmetric=False, array=d["vol_ask"] - mid,
                                          arrayminus=mid - d["vol_bid"], color=BA_C, thickness=1.5, width=3),
                             name="market bid/ask", legendgroup="ba", showlegend=j == 0, hoverinfo="skip"), r, c)
    fig.add_trace(go.Scatter(x=d["K"], y=d["vol_mid"], mode="markers", marker=dict(size=5, color=MID_C),
                             name="market mid", legendgroup="mid", showlegend=j == 0,
                             text=hover, hovertemplate="%{text}<extra></extra>"), r, c)
    fig.add_trace(go.Scatter(x=KK, y=f.vol_k(np.log(KK / d["F"])), mode="lines", line=dict(color=FIT_C, width=2.2),
                             name="spline fit", legendgroup="fit", showlegend=j == 0,
                             hovertemplate="K=%{x:.1f}<br>fit %{y:.2%}<extra></extra>"), r, c)
    fig.add_vline(x=d["F"], line=dict(color="gray", width=1, dash="dot"), row=r, col=c)
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(title_text="strike K", title_font_size=10)
fig.update_annotations(font_size=11)
fig.update_layout(height=330 * nrow, width=1250, template="plotly_white",
                  title=f"NVDA implied-vol fit per expiry — {WHEN} — sequential fit, λ_j = λ0·√(τj/τ1)",
                  legend=dict(orientation="h", y=1.04, x=1, xanchor="right"), margin=dict(t=100))
fig.show()
""")

code(r"""
# Zoom on one expiry: the 10-16 monthly. Top: fit vs market. Bottom: residuals vs the bid/ask band.
j = [str(d["expiration"].date()) for d in slices].index("2026-10-16")
f, d = fs[j], slices[j]
KK = np.linspace(d["K"].min(), d["K"].max(), 400)
res = 100 * (f.vol(d["s"]) - d["vol_mid"])
half = 100 * 0.5 * (d["vol_ask"] - d["vol_bid"])
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
fig.add_trace(go.Scatter(x=d["K"], y=d["vol_ask"], mode="lines", line=dict(width=0, shape="hvh"),
                         showlegend=False, hoverinfo="skip"), 1, 1)
fig.add_trace(go.Scatter(x=d["K"], y=d["vol_bid"], mode="lines", line=dict(width=0, shape="hvh"),
                         fill="tonexty", fillcolor="rgba(160,160,160,0.35)", name="market bid/ask",
                         hoverinfo="skip"), 1, 1)
fig.add_trace(go.Scatter(x=d["K"], y=d["vol_mid"], mode="markers", marker=dict(size=6, color=MID_C),
                         name="market mid", customdata=np.c_[d["K"], d["vol_bid"], d["vol_ask"]],
                         hovertemplate="K=%{customdata[0]:.1f}<br>bid %{customdata[1]:.2%} / ask %{customdata[2]:.2%}"
                                       "<br>mid %{y:.2%}<extra></extra>"), 1, 1)
fig.add_trace(go.Scatter(x=KK, y=f.vol_k(np.log(KK / d["F"])), mode="lines", line=dict(color=FIT_C, width=2.5),
                         name="spline fit", hovertemplate="K=%{x:.1f}<br>fit %{y:.2%}<extra></extra>"), 1, 1)
fig.add_trace(go.Scatter(x=d["K"], y=half, mode="lines", line=dict(width=0, shape="hvh"),
                         showlegend=False, hoverinfo="skip"), 2, 1)
fig.add_trace(go.Scatter(x=d["K"], y=-half, mode="lines", line=dict(width=0, shape="hvh"),
                         fill="tonexty", fillcolor="rgba(160,160,160,0.35)", name="± half bid/ask",
                         hoverinfo="skip"), 2, 1)
fig.add_trace(go.Scatter(x=d["K"], y=res, mode="markers", marker=dict(size=7, color=FIT_C),
                         name="fit − mid", hovertemplate="K=%{x:.1f}<br>%{y:.2f} vol pts<extra></extra>"), 2, 1)
fig.add_hline(y=0, line=dict(color="gray", width=1), row=2, col=1)
fig.add_vline(x=d["F"], line=dict(color="gray", width=1, dash="dot"), row=1, col=1)
fig.update_yaxes(title_text="implied vol", tickformat=".0%", row=1, col=1)
fig.update_yaxes(title_text="vol points", row=2, col=1)
fig.update_xaxes(title_text="strike K  (dotted line = forward F)", row=2, col=1)
fig.update_layout(height=650, width=950, template="plotly_white", hovermode="closest",
                  title=f"{d['expiration'].date()} expiry (τ = {d['tau']*365:.1f} days) — ATM fitted vol {f.atm_vol:.2%}")
fig.show()
""")

code(r"""
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                    subplot_titles=["Total variance w(k, τ) — independent (λ=0)", f"Total variance w(k, τ) — {SEQ}"])
for c, name in enumerate(["independent (λ=0)", SEQ], start=1):
    for f, d in zip(fits[name], slices):
        KK = np.linspace(d["K"].min(), d["K"].max(), 300)   # each expiry on its quoted strikes only
        lab = str(d["expiration"].date())
        fig.add_trace(go.Scatter(x=KK, y=f.total_var_k(np.log(KK / d["F"])), mode="lines", line=dict(color=col(d["tau"]), width=2),
                                 name=lab, legendgroup=lab, showlegend=c == 1,
                                 hovertemplate=lab + "<br>K=%{x:.1f}<br>w=%{y:.5f}<extra></extra>"), 1, c)
fig.update_xaxes(title_text="strike K")
fig.update_yaxes(title_text="w = σ²τ", col=1)
fig.update_layout(height=500, width=1250, template="plotly_white", legend_title_text="expiry")
fig.show()

# zoom on the crossing the sequential fit removes (11-06 vs 11-13), on the grid the penalty acts on
i = [str(d["expiration"].date()) for d in slices].index("2026-11-13")
kz = common_k_grid(fits[SEQ][i - 1], fits[SEQ][i], 400)
fig = go.Figure()
for name, dash in [("independent (λ=0)", "dash"), (SEQ, "solid")]:
    gap = fits[name][i].total_var_k(kz) - fits[name][i - 1].total_var_k(kz)
    fig.add_trace(go.Scatter(x=kz, y=gap, mode="lines", name=name, line=dict(color="#222222", dash=dash, width=2),
                             hovertemplate="k=%{x:.3f}<br>Δw=%{y:.2e}<extra></extra>"))
fig.add_hline(y=0, line=dict(color="gray", width=1))
fig.update_layout(height=380, width=900, template="plotly_white",
                  title="w(k, 11-13) − w(k, 11-06): must stay ≥ 0", xaxis_title="k = log(K/F)", yaxis_title="Δw")
fig.show()
""")

md(r"""
**Reading calendar arbitrage correctly.** The no-arbitrage condition is on **total variance at fixed log-moneyness**, $w(k,\tau)=\sigma^2\tau$ non-decreasing in $\tau$. It is **not** a condition on the vol $\sigma$. A vol that *falls* with maturity is perfectly fine as long as $\sigma^2\tau$ still rises. For example, 10-02 has an ATM vol of 34% and 10-05 has 26%, but $w$ goes from 0.00039 to 0.00078. Likewise, comparing vols at fixed $s$ across expiries is not a calendar test, because a fixed $s$ is a different $k$ for each $\tau$.

The plot below is the actual test: for fixed $k$, $w$ against $\tau$, drawn only for expiries that quote that $k$. Every line must go up.
""")

code(r"""
fig = go.Figure()
k_levels = [-0.30, -0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
for kv in k_levels:
    pts = [(f.tau * 365, f.total_var_k([kv])[0], str(d["expiration"].date()))
           for f, d in zip(fs, slices) if f.k_range[0] <= kv <= f.k_range[1]]
    if len(pts) < 2: continue
    x, y, e = map(list, zip(*pts))
    mono = np.all(np.diff(y) >= -1e-7)
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=f"k = {kv:+.2f}" + ("" if mono else "  ✗ NOT monotone"),
                             customdata=e, hovertemplate="%{customdata}<br>τ=%{x:.1f}d<br>w=%{y:.5f}<extra></extra>"))
fig.update_layout(height=480, width=1000, template="plotly_white",
                  title="Calendar test: total variance w(k, τ) at fixed k must increase with τ",
                  xaxis_title="τ (days)", yaxis_title="w = σ²τ", legend_title_text="fixed log-moneyness")
fig.show()
""")

md(r"""
**Same test in vol units: $\sigma\sqrt\tau$.** The price of an option depends on the total standard deviation $\sigma\sqrt\tau = \sqrt{w}$, not on $\sigma$ alone, so no calendar arbitrage means $\sigma\sqrt\tau$ increases with $\tau$ at fixed moneyness. The bold line is ATM ($k=0$). The black diamonds are computed straight from the market ATM straddle mids, with no fit: $\sigma\sqrt\tau \approx \text{straddle}/(0.8\,F)$.
""")

code(r"""
fig = go.Figure()
for kv in [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10]:
    pts = [(f.tau * 365, np.sqrt(f.total_var_k([kv])[0]), str(d["expiration"].date()), f.vol_k([kv])[0])
           for f, d in zip(fs, slices) if f.k_range[0] <= kv <= f.k_range[1]]
    if len(pts) < 2: continue
    x, y, e, v = map(list, zip(*pts))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=f"k = {kv:+.2f}",
                             line=dict(width=4 if kv == 0 else 1.5), marker=dict(size=8 if kv == 0 else 5),
                             opacity=1.0 if kv == 0 else 0.45, customdata=np.c_[e, v],
                             hovertemplate="%{customdata[0]}<br>τ=%{x:.1f}d<br>σ√τ=%{y:.2%}<br>σ=%{customdata[1]:.2%}<extra></extra>"))
# model-free check from raw market quotes: ATM straddle at the strike closest to the forward
xs, ys, es = [], [], []
for d in slices:
    ch = snap[snap.expiration == d["expiration"]]
    K0 = ch.strike.values[np.argmin(np.abs(ch.strike.values - d["F"]))]
    st = ch[ch.strike == K0].mid.sum()
    xs.append(d["tau"] * 365); ys.append(st / (0.8 * d["F"])); es.append(f"{d['expiration'].date()}  K={K0:.0f}  straddle {st:.2f}$")
fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="market ATM straddle / (0.8 F)",
                         marker=dict(symbol="diamond", size=9, color="#222222"), text=es,
                         hovertemplate="%{text}<br>σ√τ≈%{y:.2%}<extra></extra>"))
# label every ATM point with expiry, σ√τ and σ
for f, d in zip(fs, slices):
    fig.add_annotation(x=f.tau * 365, y=np.sqrt(f.total_var_k([0.0])[0]),
                       text=f"<b>{str(d['expiration'].date())[5:]}</b><br>σ√τ {np.sqrt(f.total_var_k([0.0])[0]):.2%}<br>σ {f.atm_vol:.1%}",
                       showarrow=True, arrowhead=0, ax=-30, ay=-40, font=dict(size=9), bgcolor="rgba(255,255,255,0.85)")
fig.update_layout(height=500, width=1000, template="plotly_white",
                  title="σ√τ (total standard deviation) against maturity — increasing ⇒ no calendar arbitrage",
                  xaxis_title="τ (days)", yaxis=dict(title="σ√τ", tickformat=".1%"),
                  legend=dict(title_text="fixed log-moneyness", x=0.01, y=0.99))
fig.show()
print("ATM σ√τ increasing:", bool(np.all(np.diff([np.sqrt(f.total_var_k([0.0])[0]) for f in fs]) > 0)),
      "| market straddle σ√τ increasing:", bool(np.all(np.diff(ys) > 0)))
""")

code(r"""
KG = np.arange(140.0, 380.0 + 0.5, 1.0)            # strike grid
T = np.array([f.tau for f in fs]) * 365
Z = np.full((len(fs), len(KG)), np.nan)          # NaN outside each expiry's quoted strikes
for j, (f, d) in enumerate(zip(fs, slices)):
    m = (KG >= d["K"].min()) & (KG <= d["K"].max())
    Z[j, m] = f.vol_k(np.log(KG[m] / d["F"]))

ZT = Z * np.sqrt(T / 365)[:, None]              # σ√τ = total standard deviation
fig = go.Figure(go.Surface(x=KG, y=T, z=ZT, customdata=Z, colorscale="Blues",
                           colorbar=dict(title="σ√τ", tickformat=".1%"),
                           hovertemplate="K=%{x:.0f}<br>τ=%{y:.1f}d<br>σ√τ=%{z:.2%}<br>σ=%{customdata:.2%}<extra></extra>"))
for d in slices:                                 # market mids on top of the surface
    fig.add_trace(go.Scatter3d(x=d["K"], y=np.full_like(d["K"], d["tau"] * 365), z=d["vol_mid"] * np.sqrt(d["tau"]),
                               mode="markers", marker=dict(size=2.5, color="#222222"), showlegend=False,
                               hovertemplate=str(d["expiration"].date()) + "<br>K=%{x:.0f}<br>mid σ√τ %{z:.2%}<extra></extra>"))
fig.update_layout(height=650, width=1000, template="plotly_white",
                  title="NVDA total standard deviation σ√τ (K, τ) — quoted strikes only, dots = market mids",
                  scene=dict(xaxis_title="strike K", yaxis_title="τ (days)", zaxis=dict(title="σ√τ", tickformat=".1%"),
                             camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.8))))
fig.show()

fig = go.Figure(go.Heatmap(x=KG, y=T, z=Z, colorscale="Blues",
                           colorbar=dict(title="implied vol", tickformat=".0%"),
                           hovertemplate="K=%{x:.0f}<br>τ=%{y:.1f}d<br>σ=%{z:.2%}<extra></extra>"))
for d in slices:
    fig.add_trace(go.Scatter(x=d["K"], y=np.full_like(d["K"], d["tau"] * 365), mode="markers",
                             marker=dict(size=4, color="#222222"), showlegend=False, hoverinfo="skip"))
fig.add_vline(x=slices[0]["S"], line=dict(color="gray", width=1, dash="dot"))
fig.update_layout(height=500, width=1000, template="plotly_white",
                  title=f"Heat map σ(K, τ) — dots = quoted strikes, dotted line = spot {slices[0]['S']:.2f}",
                  xaxis_title="strike K", yaxis_title="τ (days)")
fig.show()
""")

md(r"""
**Reading the surface.**
* **Skew**: a downside skew at every expiry, as is typical for a single stock. At $s=-3$ the put wing is 15–20 vol points above ATM, and the call wing ($s=+2.5$) is only 2–4 points above ATM: a mild smile.
* **ATM term structure**: about 26–31% from 4 days to 6 weeks, then a **jump to about 36% at 11-20**. NVDA reports earnings around 19 November, so 11-20 is the first expiry that contains the announcement, and the event variance is priced into it alone. The penalty $w_{11\text{-}20} \ge w_{11\text{-}13}$ is easily satisfied there.
* **Short end**: the 1-day 10-02 expiry is at about 34%, then the 4-day 10-05 drops to about 26%. A weekend sits inside the 10-05 life and calendar-day $\tau$ counts it as trading time, which dilutes the vol. Measured in trading days, the two would be much closer. We keep calendar time to stay consistent with Exercise 3. Total variance is still increasing: $w_{10\text{-}05} \ge w_{10\text{-}02}$.
""")

md(r"""
## 1.6 Static no-arbitrage checks

A fit that "runs without errors" proves nothing, so we test the surface directly:
1. **Calendar (C4)**: $\min_k\,[w_j(k) - w_{j-1}(k)] \ge 0$ on a dense grid of 401 points, finer than the 201-point fitting grid.
2. **Butterfly (C5, Durrleman)**: $g(k) = \big(1 - \tfrac{k w'}{2w}\big)^2 - \tfrac{w'^2}{4}\big(\tfrac1w + \tfrac14\big) + \tfrac{w''}{2} \ge 0$ on the quoted range.
3. **Price space**: rebuild undiscounted Black call prices on a fine strike grid and check that $C$ is decreasing and convex in $K$, i.e. call spreads and butterflies are non-negative. The grid is uniform in $k$, so it is **not** uniform in $K$. A plain second difference $\Delta^2 C$ would then mix in grid curvature (it gave false negatives of about $10^{-5}$), so we check that the slopes $\Delta C/\Delta K$ are increasing.
""")

code(r"""
rows = []
for j, (f, d) in enumerate(zip(fs, slices)):
    k = np.linspace(*f.k_range, 801)
    K = d["F"] * np.exp(k)
    C = black_price(d["F"], K, 1.0, f.tau, f.vol_k(k), True)
    slope = np.diff(C) / np.diff(K)              # K-grid is non-uniform (uniform in k)
    gap = np.nan if j == 0 else (f.total_var_k(k) - fs[j - 1].total_var_k(k)).min()
    rows.append({"expiry": d["expiration"].date(),
                 "min w_j − w_{j−1}": gap,
                 "min Durrleman g": durrleman_g(f, k).min(),
                 "max ∂C/∂K (≤0)": slope.max(),
                 "min Δ(∂C/∂K) (≥0)": np.diff(slope).min()})
checks = pd.DataFrame(rows).set_index("expiry")
print("all calendar gaps ≥ -1e-6 :", bool((checks["min w_j − w_{j−1}"].dropna() >= -1e-6).all()))
print("all Durrleman g ≥ 0       :", bool((checks["min Durrleman g"] >= 0).all()))
print("calls decreasing in K     :", bool((checks["max ∂C/∂K (≤0)"] <= 1e-12).all()))
print("calls convex in K         :", bool((checks["min Δ(∂C/∂K) (≥0)"] >= -1e-10).all()))
checks
""")

md(r"""
**Result.** On the sequential surface all three families of static-arbitrage conditions hold on the quoted range. This surface `fs` (with `slices` for forwards and $\tau$) is what we use in the rest of Part 1 to mark the option book and to compute Greeks, including the level/skew/kurtosis vega decomposition.
""")


md(r"""
# 2. Cross-sectional vol surfaces and PCA (8 underlyings)

The goal is to fit the vol surface of all 8 underlyings with the NVDA method above, reduce their joint dynamics to **3 PCA factors**, and look at the **residuals**, which are the candidates for relative-value trades.

## 2.1 Panel of fitted surfaces

* **Underlyings**: NVDA, TSLA, NFLX, GME, SPY, QQQ, SPX, VIX.
* **Dates**: 2026-10-01 and 2026-10-02, one snapshot every 5 minutes from 09:45 to 15:55 (≈150 per name). Only two days of OPRA data are in the folder; more days would give more stable factors.
* **Clean-up per name**:
  * SPX: SPXW only. The AM-settled monthly SPX root settles at a different time.
  * GME: the adjusted `GME1` root is dropped, since its deliverable is non-standard.
  * VIX: there is no spot quote, so the forward of each expiry is taken from put–call parity at the strikes where $|C-P|$ is smallest. That is the VIX future for that expiry. All names now use this rule.
  * Expiries between 2 and 65 days.
  * The quote filter also allows a spread of $25\%$ of the mid vol, so high-vol names (GME, VIX) keep their quotes.
* **Fit**: exactly the NVDA method of section 1. Sequential spline, calendar penalty $\lambda_j=\lambda_0\sqrt{\tau_j/\tau_1}$, weights = 1/bid-ask.

**Common grid.** To compare surfaces across time and across names, each fitted surface is projected on a fixed grid. The grid is 9 sns points $s\in\{-2,\dots,2\}$ by 5 **constant maturities** $\tau_c\in\{10,15,21,30,45\}$ days:
* the ATM vol at $\tau_c$ comes from interpolating the ATM total variance linearly in $\tau$ between the two bracketing expiries;
* we set $k = s\,\sigma_{ATM}(\tau_c)\sqrt{\tau_c}$;
* $w(k,\tau_c)$ is linear in $\tau$ between the two expiries at that **fixed $k$**, which keeps $w$ non-decreasing in $\tau$;
* finally $\sigma=\sqrt{w/\tau_c}$.
* **No extrapolation.** A grid point is kept only if its $k$ lies inside the quoted strikes of **both** bracketing expiries, otherwise it is NaN. Without this rule, VIX broke the first PCA. VIX quotes almost no puts (its smile slopes upward), so its $s=-2$ point was pure extrapolation and collapsed to $\sigma\approx0$. That single point took 98% of the variance. As a result, VIX has no downside grid points and GME misses some deep puts.

Each snapshot becomes a 45-vector. Everything is computed once by `hw4/surface_panel.py` and cached in `hw4/cache/*.parquet`.
""")

code(r"""
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)          # nan-reductions over VIX's empty downside columns
from surface_panel import load_panel, load_fits, grid_columns, S_GRID, TAU_GRID, TICKERS
panel = load_panel().sort_values(["ticker", "time"]).reset_index(drop=True)
fitsdb = load_fits()
COLS = grid_columns()
NT, NS = len(TAU_GRID), len(S_GRID)
TD = (TAU_GRID * 365).round().astype(int)

qual = fitsdb.groupby("ticker").agg(snapshots=("time", "nunique"), in_bidask=("in_bidask", "mean"),
                                    rmse_volpts=("rmse_volpts", "mean"))
qual["slices per snapshot"] = fitsdb.groupby("ticker").size() / qual["snapshots"]
qual["grid NaN %"] = panel.groupby("ticker")[COLS].apply(lambda g: 100 * g.isna().values.mean())
qual["ATM 30d vol (mean)"] = panel.groupby("ticker")["T30_s+0.0"].mean()
qual.loc[TICKERS]
""")

md(r"""
## 2.2 PCA: 3 common factors

**What goes into the PCA.**
$$X_{i,t}(g) = \log\sigma_{i,t}(g) - \overline{\log\sigma_{i}}(g),$$
for name $i$, time $t$ and grid point $g$.
* **Log vol** makes the names comparable: VIX at about 90% and SPX at about 13% move in percentage terms, not in vol points.
* **Subtracting each name's time-average surface** removes its static shape: its own skew, and its earnings bump (NFLX, TSLA, NVDA). The PCA then sees only **how surfaces move**.
* **Each name is divided by its own RMS move**, so every underlying weighs the same in the PCA. Without this, the index names (SPX, SPY), whose surfaces move the most in log terms, would define the factors alone.
* All names are stacked: rows are (name, time) and columns are the 45 grid points. One SVD gives factors **common to the 8 underlyings**.
* **Smoothness penalty on the loadings** (Silverman's penalised PCA). Each factor $v$ maximises
$$\frac{v^\top S v}{v^\top v + \alpha\, v^\top P v},\qquad P = D_s^\top D_s + D_\tau^\top D_\tau ,$$
  where $D_s$ and $D_\tau$ are second differences of the loading surface along moneyness and along maturity (one grid step each). This is the generalised eigenproblem $S v = \lambda (I + \alpha P) v$. With $\alpha = 0$ it is the plain PCA. Since the loadings are no longer orthogonal, scores are obtained by least squares, $F = Z L (L^\top L)^{-1}$.
  **Choice of $\alpha$:** we take the largest value that keeps the variance explained by the 3 factors within 1% of the plain PCA, which gives $\alpha = 0.1$. The scan table below shows the trade-off. From $\alpha \ge 1$, PC2 is flattened out of existence (12.5% → 3%). PC2 is a kink in $\tau$, so the smoothness penalty is exactly what destroys it, a sign that it is at least partly mechanical (weekend / grid sliding).
* **Missing grid points** (VIX downside, GME deep puts) are handled by EM-PCA. Each gap starts at 0 (the name's mean) and is then replaced, over and over, by its rank-3 reconstruction until convergence. The factors are extracted from the completed matrix. Residuals are only reported at observed points.

Each factor is a surface shape on the $(s,\tau_c)$ grid, its loading vector. Each (name, time) has a score on each factor. The **residual** is
$$e_{i,t} = X_{i,t} - \sum_{f=1}^{3} \text{score}_{i,t,f}\;\text{loading}_f ,$$
the part of the surface move that the 3 common factors do not explain. Multiplied by $\sigma$, it is in vol points.
""")

code(r"""
X_log = np.log(panel[COLS].astype(float).values)
OBS = ~np.isnan(X_log)                                               # observed grid points
pan = panel
tick = pan.ticker.values
X = X_log - pd.DataFrame(X_log).groupby(tick).transform("mean").values   # demean per name
scale = pd.Series({tk: np.sqrt(np.nanmean(X[tick == tk] ** 2)) for tk in TICKERS})
Xs = X / scale.loc[tick].values[:, None]                            # equal weight per name

import scipy.linalg as sla

def d2(n):                                                          # second-difference operator
    D = np.zeros((n - 2, n))
    for i in range(n - 2): D[i, i:i + 3] = [1, -2, 1]
    return D
# roughness of a loading surface (grid ordered tau-major): curvature along s + curvature along tau
P_ROUGH = np.kron(np.eye(NT), d2(NS).T @ d2(NS)) + np.kron(d2(NT).T @ d2(NT), np.eye(NS))

def smooth_pca(Xs, OBS, alpha, nf=3, tol=1e-9, max_it=5000):
    # Silverman penalised PCA with EM gap filling.
    # loadings v maximise  v'Sv / (v'v + alpha v'Pv)  ->  S v = lambda (I + alpha P) v
    Z = np.where(OBS, Xs, 0.0)
    A = np.eye(Xs.shape[1]) + alpha * P_ROUGH
    for it in range(max_it):
        _, V = sla.eigh(Z.T @ Z / len(Z), A)
        L = V[:, ::-1][:, :nf]                                       # (45, nf)
        F = Z @ L @ np.linalg.inv(L.T @ L)                           # scores by least squares
        Znew = np.where(OBS, Xs, F @ L.T)
        if np.max(np.abs(Znew - Z)) < tol: break
        Z = Znew
    tot = (Z ** 2).sum()
    expl = np.array([1 - ((Z - np.outer(Z @ L[:, j] / (L[:, j] @ L[:, j]), L[:, j])) ** 2).sum() / tot for j in range(nf)])
    rough = np.array([L[:, j] @ P_ROUGH @ L[:, j] / (L[:, j] @ L[:, j]) for j in range(nf)])
    return Z, L, F, expl, 1 - ((Z - F @ L.T) ** 2).sum() / tot, rough, it

scan = []
for a in [0.0, 0.1, 1.0, 10.0]:
    _, _, _, ex, ex3, rough, _ = smooth_pca(Xs, OBS, a)
    scan.append({"alpha": a, "PC1 var": ex[0], "PC2 var": ex[1], "PC3 var": ex[2], "3 factors": ex3,
                 "rough PC1": rough[0], "rough PC2": rough[1], "rough PC3": rough[2]})
display(pd.DataFrame(scan).set_index("alpha").style.format("{:.3f}"))

NF, ALPHA = 3, 0.1
Z, L, F, expl, expl3, rough, it = smooth_pca(Xs, OBS, ALPHA, NF)
nrm = np.linalg.norm(L, axis=0)
load = (L / nrm).T                                                   # (3, 45), unit-norm factor shapes
scores = F * nrm                                                     # so that scores @ load = F @ L.T
for f in range(NF):                                                  # sign: positive = vols up on average
    if load[f].sum() < 0: load[f] *= -1; scores[:, f] *= -1
resid = np.where(OBS, (Z - scores @ load) * scale.loc[tick].values[:, None], np.nan)   # log-vol residuals
print(f"{len(pan)} surfaces, {(~OBS).mean():.1%} of grid points missing, EM converged in {it} iterations")
print(f"smoothed PCA, alpha = {ALPHA}:", "  ".join(f"PC{i+1} {e:.1%}" for i, e in enumerate(expl)),
      f"|  3 factors together = {expl3:.1%}")
print("per-name scale (RMS log-vol move):", scale.round(3).to_dict())
""")

code(r"""
from plotly.subplots import make_subplots
names = [f"PC{f+1} ({expl[f]:.0%} of variance)" for f in range(NF)]
fig = make_subplots(rows=1, cols=NF, specs=[[{"type": "surface"}] * NF], subplot_titles=names, horizontal_spacing=0.02)
for f in range(NF):
    Zf = load[f].reshape(NT, NS)
    fig.add_trace(go.Surface(x=S_GRID, y=TD, z=Zf, colorscale="RdBu_r", cmid=0, showscale=False,
                             hovertemplate="s=%{x:+.1f}<br>τ=%{y}d<br>loading=%{z:.3f}<extra></extra>"), 1, f + 1)
scene = dict(xaxis_title="s (sns)", yaxis_title="τ (days)", zaxis_title="loading", camera=dict(eye=dict(x=-1.5, y=-1.6, z=0.9)))
fig.update_layout(height=450, width=1000, template="plotly_white", margin=dict(l=0, r=0, t=60, b=0),
                  title=f"The 3 common factors — smoothed PCA (α = {ALPHA}), loadings on the log-vol grid",
                  scene=scene, scene2=scene, scene3=scene)
fig.show()
""")

md(r"""
**Reading the factors.** Each loading is a shape on (moneyness $s$, maturity $\tau$). Red is positive and blue negative, so a positive score pushes vols up where the loading is red.

| Factor | Variance | Shape | Interpretation |
|---|---|---|---|
| **PC1** | 80.3% | positive everywhere, ≈0.25 at 10 days falling to ≈0.05 at 45 days, flat across $s$ | **Level**. All vols up or down together, and short maturities move about 5× more than 45-day ones. This is the usual "front moves most" pattern. |
| **PC2** | 12.5% | ≈−0.21 at 10 days, ≈+0.2 at 15 days, +0.12 to 0.28 at 21 days, ≈0 at 30–45 days; flat in $s$ | **Front-end term structure**: the 10-day point against the 15–21-day points. Part of it is mechanical. Over the two days the constant-maturity points slide across the weekly expiries and the weekend (cf. the weekend effect in section 1). |
| **PC3** | 3.2% | ≈−0.2 for puts ($s<0$), ≈+0.2 for calls ($s>0$), at every maturity | **Skew**: put vols against call vols. A positive score flattens the put skew. |

With 3 smoothed factors the cross-section is described at **96.0%** (96.5% without smoothing), which matches the level / term / skew decomposition from the lectures. The smoothing mostly removes small grid-point wiggles in the factors, without changing their meaning.
""")

code(r"""
fig = make_subplots(rows=NF, cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=[f"PC{f+1} score" for f in range(NF)])
for tk in TICKERS:
    m = (pan.ticker == tk).values
    x = np.arange(m.sum())                                  # snapshot index (2 days back to back)
    for f in range(NF):
        fig.add_trace(go.Scatter(x=x, y=scores[m, f], mode="lines", name=tk, legendgroup=tk, showlegend=f == 0,
                                 customdata=pan.time[m].astype(str), hovertemplate=tk + " %{customdata}<br>%{y:.3f}<extra></extra>"),
                      f + 1, 1)
fig.update_xaxes(title_text="snapshot (5-min, 2026-10-01 then 2026-10-02)", row=NF, col=1)
fig.update_layout(height=650, width=1000, template="plotly_white", title="Factor scores through time, per underlying")
fig.show()
""")

md(r"""
## 2.3 Residual surfaces

For a market maker, the residual is the candidate signal. If a name's surface sits above what the common factors imply, its options are rich relative to the cross-section, and the trade is to sell them and hedge the factor exposure with the other names.

* First the residual surface of each name at **one snapshot**, the last one (2026-10-02 15:55), in **vol points** ($e\times\sigma\times100$).
* Then a quick look at **how residuals behave**: their size, and whether they **mean-revert**. Mean reversion is what makes them tradable.
""")

code(r"""
resid_vp = resid * np.exp(X_log) * 100                      # log-vol residual -> vol points (NaN = not quoted)
last = pan.groupby("ticker").time.transform("max").eq(pan.time).values
fig = make_subplots(rows=2, cols=4, specs=[[{"type": "surface"}] * 4] * 2, subplot_titles=TICKERS,
                    horizontal_spacing=0.01, vertical_spacing=0.06)
zmax = np.nanpercentile(np.abs(resid_vp), 99)
for n, tk in enumerate(TICKERS):
    i = np.where(last & (pan.ticker == tk).values)[0][0]
    fig.add_trace(go.Surface(x=S_GRID, y=TD, z=resid_vp[i].reshape(NT, NS), colorscale="RdBu_r", cmin=-zmax, cmax=zmax,
                             showscale=n == 0, colorbar=dict(title="vol pts", len=0.8),
                             hovertemplate=tk + "<br>s=%{x:+.1f}<br>τ=%{y}d<br>resid=%{z:.2f} vol pts<extra></extra>"),
                  n // 4 + 1, n % 4 + 1)
scene = dict(xaxis_title="s", yaxis_title="τ", zaxis=dict(title="", range=[-zmax, zmax]), camera=dict(eye=dict(x=-1.5, y=-1.6, z=0.9)))
fig.update_layout(height=700, width=1000, template="plotly_white", margin=dict(l=0, r=0, t=60, b=0),
                  title=f"Residual surfaces after 3 factors — {pan.time.max()} (vol points)",
                  **{f"scene{'' if n == 0 else n + 1}": scene for n in range(8)})
fig.show()
""")

code(r"""
def half_life(x):
    # AR(1) on the residual series: x_t = a + b x_{t-1}; half-life = -ln2 / ln b (in snapshots)
    x0, x1 = x[:-1], x[1:]
    m = np.isfinite(x0) & np.isfinite(x1)
    if m.sum() < 20: return np.nan
    b = np.polyfit(x0[m], x1[m], 1)[0]
    return np.inf if b >= 1 else (-np.log(2) / np.log(b) if b > 0 else 0.0)

rows = []
for tk in TICKERS:
    m = (pan.ticker == tk).values
    R = resid_vp[m]
    hl = np.array([half_life(R[:, g]) for g in range(R.shape[1])]) * 5        # minutes
    hl = hl[~np.isnan(hl)]
    rows.append({"ticker": tk,
                 "resid std (vol pts)": np.nanmean(np.nanstd(R, axis=0)),
                 "max |resid| (vol pts)": np.nanmax(np.abs(R)),
                 "R² of 3 factors": 1 - np.nansum(resid[m] ** 2) / np.nansum(X[m] ** 2),
                 "median half-life (min)": np.median(hl[np.isfinite(hl)]),
                 "% grid pts mean-reverting (hl<60min)": np.mean(hl < 60) * 100})
res_stats = pd.DataFrame(rows).set_index("ticker")
res_stats
""")

md(r"""
**What the residuals do.**
* **Size.** For the index names (SPX, SPY, QQQ) the 3 factors explain about 99% of the surface moves, leaving 0.07 vol points of residual std, which is inside a typical bid/ask. For the single stocks the residual std is 0.2–0.5 vol points (R² 88–98%). VIX is noisiest at about 1 vol point. Single-name and VIX residuals are therefore large enough to matter against the spread, while index residuals are mostly noise.
* **Mean reversion.** The AR(1) half-life of the residuals is short: 7–40 minutes (median per name), and 67–100% of grid points revert within an hour. Short-lived, mean-reverting residuals are exactly what a relative-value strategy needs: sell the options of a name whose residual is high, hedge the 3 factor exposures with the other names, and wait for the residual to decay.
* **Caveat.** Two days of 5-minute data is a small sample. The half-lives mix intraday noise with the overnight gap, and the factors themselves may not be stable. More days of OPRA data would be needed before trusting the numbers.
""")

code(r"""
# where the residual is large: RMS residual surface per name over the whole sample
rms = pd.DataFrame({tk: np.sqrt(np.nanmean(resid_vp[(pan.ticker == tk).values] ** 2, axis=0)) for tk in TICKERS}, index=COLS)
fig = make_subplots(rows=2, cols=4, subplot_titles=TICKERS, horizontal_spacing=0.04, vertical_spacing=0.12)
for n, tk in enumerate(TICKERS):
    fig.add_trace(go.Heatmap(x=S_GRID, y=TD, z=rms[tk].values.reshape(NT, NS), coloraxis="coloraxis",
                             hovertemplate=tk + "<br>s=%{x:+.1f}<br>τ=%{y}d<br>RMS resid=%{z:.2f} vol pts<extra></extra>"),
                  n // 4 + 1, n % 4 + 1)
fig.update_layout(height=520, width=1000, template="plotly_white", coloraxis=dict(colorscale="Blues", colorbar_title="vol pts"),
                  title="RMS residual over the 2 days (vol points): where the 3 factors fail")
fig.update_xaxes(title_text="s"); fig.update_yaxes(title_text="τ (d)")
fig.show()
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python (dev)", "language": "python", "name": "dev"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "MTH9871_HW4_Laferte_Smalhout.ipynb"))
print("written")
