import os
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Exercise Lecture 4 — PnL Attribution & Risk Control
**MTH 9871 – Market Making** · Inventory and risk management  
*Laferte · Smalhout · Pakala*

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
# 2. Part 1 — PnL attribution that reconciles

**The book.** 15 NVDA options picked at random with a fixed seed (`random_book`, seed 7):
* calls and puts, mostly OTM with some slightly ITM, across 7 expiries from 6 to 50 days;
* strikes on the $5 grid, inside the quoted range of their expiry;
* no deep ITM options: a European BS cannot price their early-exercise premium. A first draw included an 11-20 295 put whose European value, 62.67, is below its intrinsic value of 65.5.
* sizes between 5 and 50 contracts, long and short.

These are placeholder weights: every function below takes the book as an input, so the real weights can be swapped in later.

**Day.** 2026-10-01, 75 snapshots every 5 minutes from 09:45 to 15:55. Each option is marked on the fitted surface of section 1 (cached spline fits).

**Pricing.** Generalised Black–Scholes with carry:
$$F = S\,e^{(r-q-b)\tau},\qquad V = e^{-r\tau}\,\text{Black76}(F,K,\sigma_{surf}(K),\tau),$$
* $r = 4\%$ flat;
* $q = 0$: NVDA pays \$0.01 a quarter, a 0.02% yield;
* $b$ is one borrow rate per expiry, the **median over the day** of the parity-implied $b = r - q - \ln(F/S)/\tau$.
* The **same forward** $F = Se^{(r-q-b)\tau}$ is used to locate each strike on the surface ($k=\log K/F$) and to price it, so every mark is self-consistent. Looking the vol up with the noisy snapshot parity forward while pricing with $F$ would mix two forwards; the difference is small (book value ±\$16, at most \$42) but it is a genuine inconsistency, so we remove it.

Snapshot by snapshot, the parity forward of American options is noisy. On the 10-12 expiry, $F-S$ jumps between −\$0.18 and +\$0.44, so the implied $b$ would swing between −2% and +6% in 5 minutes. Borrow does not move like that intraday. Treating that noise as a risk factor was the leak in our first attribution (see Q2).

**Fees and edge — decided once.** Every position is traded at 09:45 at the market: buy at the ask, sell at the bid, with a fee of \$0.65 per contract. The edge
$$E = (tv_{t_0} - p_{t_0})\,\delta q - \text{fee}\,|\delta q|$$
already contains the fee. **The reported PnL is net of fees**: Edge (net) + mark-to-model PnL. Fees appear in the Edge bucket and nowhere else.
""")

code(r"""
from pnl_attribution import load_states, random_book, entry_edge, attribute, inputs, bs, BUCKETS, R, Q, MULT, FEE
DAY = "20261001"
states = load_states(DAY)
T0 = min(states)
book = random_book(states[T0])
a0 = inputs(states[T0], book)
theo0 = bs(a0["S"], book.K.values, a0["sig"], a0["tau"], R, Q, a0["b"], book.is_call.values)["V"]
book_e = entry_edge(book, theo0, DAY, T0)
show = book_e.assign(expiry=book_e.expiration.dt.date, type=np.where(book_e.is_call, "C", "P"), vol=a0["sig"], s=a0["s"])
show[["expiry", "K", "type", "qty", "s", "vol", "bid", "ask", "trade_px", "theo", "fees", "edge_net"]].round(3)
""")

code(r"""
print(f"Edge at inception: gross {((book_e.theo - book_e.trade_px) * book_e.qty * MULT).sum():,.0f} $, "
      f"fees {book_e.fees.sum():,.0f} $, net {book_e.edge_net.sum():,.0f} $")
""")

md(r"""
Crossing the spread on all 15 lines costs \$2,115 against theo, plus \$305 of fees, for an edge of **−\$2,420 net**, as expected for an aggressor. A market maker earns this edge instead of paying it. It is reported once, in the Edge bucket.

## Q1 — Greek attribution

For each 5-minute step $t_0 \to t_1$ and each option, with Greeks at $t_0$ (all analytic, checked against finite differences):

| Bucket | Formula |
|---|---|
| Delta | $\Delta\,dS$ |
| Gamma: implied − realised | $\tfrac12\Gamma\,(dS^2 - \sigma^2 S^2 dt)$ |
| Theta: forward / financing | $(rV - (r-q-b)S\Delta)\,dt$ |
| Vega: level, skew, kurtosis | $\text{vega}\times$ (projection of the smile change at fixed $s$ on $1$, $s$, $s^2$) |
| Vega: shape (other) | vega × the part of the smile change that is not quadratic |
| Vega: smile roll | vega × $[\sigma_0(s_1) - \sigma_0(s_0)]$, i.e. moving along the old smile because $F$, $\tau$ and $\sigma_{ATM}$ moved (sticky-strike effect) |
| Vanna, Volga | $\text{vanna}\,dS\,d\sigma$, $\ \tfrac12\text{volga}\,d\sigma^2$ |
| Rho, Borrow, Dividend | $\partial_r V\,dr$, $\ \partial_b V\,db$, $\ \partial_q V\,dq$ |

The Gamma/Theta split uses the **full** carry identity
$$\Theta + (r-q-b)S\Delta + \tfrac12\sigma^2S^2\Gamma = rV .$$
It gives $\tfrac12\Gamma dS^2 + \Theta dt = \underbrace{\tfrac12\Gamma(dS^2-\sigma^2S^2dt)}_{\text{implied − realised}} + \underbrace{(rV-(r-q-b)S\Delta)\,dt}_{\text{forward/financing}}$ exactly. Without the $(r-q-b)S\Delta$ term, the carry would leak into the Gamma/Theta buckets.

The vol change is split **exactly**: $\sigma_1(K)-\sigma_0(K) = \text{roll} + \text{level} + \text{skew} + \text{kurtosis} + \text{shape}$, so nothing is lost there.

Rho, Borrow and Dividend are **zero intraday by construction**: $r$, $q$ and $b$ are constant within the day. They would only be non-zero across days.

We run the attribution twice. **Unhedged** is the book alone. **Delta-hedged** adds a stock hedge rebalanced at every snapshot, whose PnL $-\Delta\,dS$ cancels the Delta bucket exactly.
""")

code(r"""
att = {"unhedged": attribute(states, book), "delta-hedged": attribute(states, book, delta_hedged=True)}
edge = book_e.edge_net.sum()
tab = {}
for name, A in att.items():
    col = A[BUCKETS].sum()
    tab[name] = pd.concat([pd.Series({"Edge (net of fees)": edge}), col,
                           pd.Series({"= sum of buckets": edge + col.sum(), "actual PnL (full reval + edge)": edge + A.actual.sum(),
                                      "residual": A.residual.sum()})])
pd.DataFrame(tab).round(2)
""")

code(r"""
# --- shared look for the Part 1 charts
GROUPS = {"Delta": ["Delta"],
          "Gamma (implied − realised)": ["Gamma: implied-realised"],
          "Theta (forward/financing)": ["Theta: forward/financing"],
          "Vega level": ["Vega: level"],
          "Vega skew": ["Vega: skew"],
          "Vega kurtosis + shape": ["Vega: kurtosis", "Vega: shape (other)"],
          "Vega smile roll": ["Vega: smile roll"],
          "Vanna + Volga": ["Vanna", "Volga"]}
GCOL = dict(zip(GROUPS, ["#1f4e99", "#d1495b", "#edae49", "#00798c", "#66a182", "#8d6a9f", "#7fb3d5", "#999999"]))
CASES = {"unhedged": "#999999", "delta-hedged": "#1f4e99"}

# --- Figure 1: total PnL through the day, unhedged vs delta-hedged (spot below, same time axis)
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05,
                    subplot_titles=["Book PnL through the day, net of fees (edge booked at 09:45)", "NVDA spot"])
for name, A in att.items():
    x = pd.to_datetime(A.time)
    y = edge + A.actual.cumsum()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=CASES[name], width=2.5),
                             hovertemplate=name + "<br>%{x|%H:%M}<br>PnL %{y:,.0f} $<extra></extra>"), 1, 1)
    fig.add_annotation(x=x.iloc[-1], y=y.iloc[-1], text=f"<b>{name}</b><br>{y.iloc[-1]:+,.0f} $", showarrow=False,
                       xanchor="left", xshift=6, font=dict(color=CASES[name], size=11), row=1, col=1)
fig.add_hline(y=edge, line=dict(color="gray", dash="dot", width=1), row=1, col=1,
              annotation_text=f"edge at entry {edge:,.0f} $", annotation_position="bottom left")
A0 = att["unhedged"]
fig.add_trace(go.Scatter(x=pd.to_datetime(A0.time), y=A0.S, mode="lines", line=dict(color="#222222", width=1.5),
                         showlegend=False, hovertemplate="%{x|%H:%M}<br>S = %{y:.2f}<extra></extra>"), 2, 1)
fig.update_yaxes(title_text="$", tickformat=",.0f", row=1, col=1)
fig.update_yaxes(title_text="S", row=2, col=1)
fig.update_layout(height=560, width=1000, template="plotly_white", margin=dict(r=140), hovermode="x unified",
                  legend=dict(orientation="h", y=1.08, x=0))
fig.show()
""")

md(r"""
**Reading.** Both books start at the entry edge (−\$2.4k, the cost of crossing the spread plus fees). The **unhedged** book then swings by several thousand dollars with the spot: it is net long delta. The **delta-hedged** book stays within a few hundred dollars of its entry level. What is left is vol-surface risk, decomposed hour by hour below.
""")

code(r"""
# --- Figure 2: decomposition through the day -- hourly PnL by bucket (stacked) + cumulative total
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                    subplot_titles=[f"{n}: PnL by bucket, per hour (bars) and cumulative (line)" for n in att])
for r, (name, A) in enumerate(att.items(), start=1):
    hour = pd.to_datetime(A.time).dt.floor("h")
    H = pd.DataFrame({g: A[cols].sum(axis=1) for g, cols in GROUPS.items()}).groupby(hour.values).sum()
    for g in GROUPS:
        if name == "delta-hedged" and g == "Delta": continue
        fig.add_trace(go.Bar(x=H.index, y=H[g], name=g, marker_color=GCOL[g], legendgroup=g, showlegend=r == 1,
                             hovertemplate=g + "<br>%{x|%H:00}–%{x|%H:59}<br>%{y:+,.0f} $<extra></extra>"), r, 1)
    tot = H.sum(axis=1).cumsum()
    fig.add_trace(go.Scatter(x=H.index, y=tot, mode="lines+markers", name="cumulative total", legendgroup="tot",
                             showlegend=r == 1, line=dict(color="black", width=2.5),
                             hovertemplate="cumulative %{y:+,.0f} $<extra></extra>"), r, 1)
    fig.update_yaxes(title_text="$", tickformat=",.0f", row=r, col=1)
fig.update_layout(barmode="relative", height=720, width=1000, template="plotly_white",
                  legend=dict(orientation="h", y=-0.08), title="Where the PnL comes from, hour by hour")
fig.show()
""")

code(r"""
# --- Figure 3: end-of-day attribution, unhedged vs delta-hedged
eod = pd.DataFrame({name: {g: A[cols].sum().sum() for g, cols in GROUPS.items()} for name, A in att.items()})
eod.loc["Edge (net of fees)"] = edge
eod.loc["residual"] = [A.residual.sum() for A in att.values()]
order = ["Edge (net of fees)"] + list(GROUPS) + ["residual"]
eod = eod.loc[order]
fig = go.Figure()
for name in att:
    fig.add_trace(go.Bar(y=eod.index, x=eod[name], orientation="h", name=name, marker_color=CASES[name],
                         text=[f"{v:+,.0f}" for v in eod[name]], textposition="outside",
                         hovertemplate="%{y}<br>%{x:+,.0f} $<extra>" + name + "</extra>"))
fig.update_yaxes(autorange="reversed")
fig.update_xaxes(title_text="$ over the day", tickformat=",.0f")
fig.update_layout(height=520, width=1000, template="plotly_white", barmode="group",
                  title="End-of-day PnL attribution (sum = actual PnL, residual shown last)")
fig.show()
""")

md(r"""
## Q2 — Reconciliation residual

The residual is the full-revaluation PnL minus the sum of all buckets.

* **First version, with the raw snapshot-by-snapshot parity borrow: −\$212 over the day, 22% of the delta-hedged PnL**, plus a Borrow bucket of +\$1,179 for a book whose borrow does not really move. That is not small.
* **Finding the leak.** We revalued one input at a time (spot only, time only, vol only, borrow only) and compared each with its Taylor bucket (table below). Spot, time and vol match to within \$0.40. **Borrow does not: full revaluation +\$1,319 vs Taylor +\$1,179.** The noisy parity borrow jumps by several % in 5 minutes, so its second-order and cross terms are large, and it is not a risk the book carries.
* **Fix**: hold borrow at its daily median per expiry (see the pricing paragraph above).
* **After the fix, the residual is −\$0.36 over the whole day.** The largest single-step residual is \$0.70, against a per-step PnL standard deviation of \$219 (hedged) and \$2,204 (unhedged). What remains is genuine third-order (speed, $dS\,dt$, $d\sigma\,dt$ cross terms).
""")

code(r"""
from pnl_attribution import factor_check
states_raw = load_states(DAY, fixed_borrow=False)
A_raw = attribute(states_raw, book, delta_hedged=True)
print(f"raw parity borrow : residual {A_raw.residual.sum():8.2f} $ on a hedged PnL of {A_raw.actual.sum():8.2f} $, "
      f"Borrow bucket {A_raw['Borrow'].sum():8.2f} $")
display(pd.concat({"raw parity borrow": factor_check(states_raw, book), "fixed daily borrow": factor_check(states, book)}, axis=1).round(2))
for name, A in att.items():
    print(f"{name:13s} residual over the day = {A.residual.sum():8.3f} $  ({A.residual.sum() / A.actual.sum():+.3%} of PnL) | "
          f"max |step residual| = {A.residual.abs().max():.3f} $ vs step PnL std {A.actual.std():,.1f} $")
""")

md(r"""
## Q3 — Which Greeks explain the PnL variance?

Each bucket's share of the variance of the per-step PnL is measured by its covariance with the total: $\text{share}_k = \text{cov}(\text{bucket}_k, \text{PnL}) / \text{var}(\text{PnL})$. The shares add up to 1, the residual included. A negative share means the bucket offsets the others.
""")

code(r"""
shares = {}
for name, A in att.items():
    tot = A.actual
    shares[name] = pd.Series({k: A[k].cov(tot) / tot.var() for k in BUCKETS + ["residual"]})
shares = pd.DataFrame(shares)
fig = go.Figure()
for name, colr in zip(shares.columns, ["#1f4e99", "#d1495b"]):
    fig.add_trace(go.Bar(x=shares.index, y=shares[name], name=name, marker_color=colr,
                         hovertemplate="%{x}<br>%{y:.1%}<extra>" + name + "</extra>"))
fig.update_layout(height=430, width=1000, template="plotly_white", barmode="group", yaxis_tickformat=".0%",
                  title="Share of per-step PnL variance explained by each bucket")
fig.show()
shares.round(3)
""")

md(r"""
**Answer.**
* **Unhedged book: Delta, about 106% of the variance.** It is above 100% because the vega buckets slightly offset it. This is expected: the book is net long **+6,800 shares of delta** at the open, so the spot moves swamp everything else.
* **Delta-hedged book: the vol surface, in three roughly equal parts.**
  * **Vega skew ≈ 34%**: the book is short downside puts (210, 205, 195 strikes) and long upside calls, a classic risk-reversal exposure to the skew.
  * **Vega level ≈ 30%**: net vega is −\$732 per vol point.
  * **Smile roll ≈ 31%**: when the spot moves, each strike slides along the steep NVDA skew. It shows up as a vega term but is driven by spot, the "spot-vol" or skew-delta exposure.
  * **Gamma (implied − realised) is only ≈ 2%**: over 5-minute steps, realised variance is small compared with the vol-surface moves.

**Is it what we expected?** Delta for the naked book, yes. Once hedged, we expected vega level to dominate on its own. In fact **skew and smile roll matter as much as the level**, which is exactly why the vega had to be split into level/skew/kurtosis. The risk to control in Part 2 is therefore the **vol surface and the spot-vol joint move**. Its most violent form is a jump: a spot gap combined with a vol and skew shock.
""")

md(r"""
# 3. Part 2 — Tail-risk jump overlay (extension C)

## Choice and motivation

We pick **extension (C), the compound-Poisson jump penalty**. Markets are very volatile right now, and the data show that this volatility comes **in jumps, not in smooth diffusion**:

| September 2026 | NVDA | TSLA | NFLX | GME | VIX |
|---|---|---|---|---|---|
| intraday realised vol (5-min) | 18.6% | | | | |
| close-to-close realised vol | 27.3% | 41.7% | 37.1% | 47.0% | 72.3% |
| largest overnight gap | 4.1% | 5.6% | 5.6% | 4.9% | 8.0% |
| 5-min return kurtosis incl. overnight | 108 | 110 | 197 | 51 | 39 |

* For NVDA, the close-to-close variance is **more than twice** the intraday diffusive variance ($0.273^2$ vs $0.186^2$). Half of the variance arrives in overnight gaps, the earnings-type jumps a diffusive model cannot see.
* The option surfaces carry event bumps: NVDA earnings in the 11-20 expiry (section 1), NFLX and TSLA earnings in October (section 4).

A Gaussian quadratic penalty, calibrated on intraday moves, under-prices exactly the risk that hurts a short-gamma market maker. The jump overlay prices it continuously.

## Model — portfolio of options

We work with a book of $N$ options on the same underlying, so $q\in\mathbb R^N$ (lecture eqs. 6.16 + 9.2):
$$\Pi'(t) + \gamma\,\Omega(t) + \gamma_J\,\Omega_J(t) - \Pi(t) L \Pi(t) = 0,\qquad \Pi(T)=0,$$
$$\text{risk cost}\quad C(t,q) = \tfrac12 q^\top \Pi(t) q,\qquad d^* = -\Pi q \;\;(\$\text{ per contract}).$$
(The lecture's value function is $V = u(t) + C(t,q)$, a *minimised cost*; $u$ does not depend on $q$, so only $C$ matters for decisions.)

**Calibration from data**, all in \$ per contract and per year:
* **Diffusive covariance** $\Omega = G\Sigma_f G^\top$.
  * $G$ holds each option's exposures to spot, ATM vol level and smile slope: $100\times[\Delta S,\ \text{vega},\ \text{vega}\cdot s]$.
  * $\Sigma_f$ is the covariance of **intraday** 5-minute changes of these 3 factors over September, annualised. Overnight changes are excluded because they are the jumps.
* **Jump covariance** $\Omega_J = \sum_m \eta_m\,\tfrac12(J_{m+}J_{m+}^\top + J_{m-}J_{m-}^\top)$.
  * $J_{m\pm}$ is the **full-revaluation** PnL of every option for a spot jump of $\pm m$, with $m$ = 10% or 20%.
  * Each jump comes with a vol shock $d\sigma = -0.5\times$jump, so spot −10% means vols +5 pts.
  * Full revaluation captures the non-linearity (gamma, wings) that a delta approximation would miss.
* **Intensities**: the jump variance rate is the gap variance, close-to-close minus intraday, $0.273^2 - 0.186^2 \approx 0.040$/yr. We put ¾ of it on ±10% jumps and ¼ on ±20% jumps, which gives $\eta_{10}\approx3.0$/yr and $\eta_{20}\approx0.25$/yr.
* **Liquidity** $L=\text{diag}(l_i)$, $l_i = \lambda_i\delta Q_i/\psi_i$: contracts traded per year (OPRA `trade_volume` on 2026-10-01) divided by the half-spread in \$ per contract.
* **Risk aversion**: $\gamma = 10^{-6}$, and $\gamma_J = 5\gamma$, since a dollar of tail variance should cost more than a dollar of ordinary variance. The horizon is $T = 5$ trading days.
""")

code(r"""
from jump_riccati import factor_cov, calibrate_eta, exposures, jump_vectors, jump_cov, liquidity, solve_riccati, steady_state
cov_f, _ = factor_cov()
eta, info = calibrate_eta()
print(f"intraday vol {info['vol_intraday']:.1%}, close-to-close vol {info['vol_close_close']:.1%}, "
      f"jump variance rate {info['jump_var']:.4f}/yr -> eta: " + ", ".join(f"±{m:.0%}: {e:.2f}/yr" for m, e in eta.items()))
print("factor vols (ann.): spot %.1f%%, ATM level %.1f vol pts, slope %.1f vol pts" % tuple(100 * np.sqrt(np.diag(cov_f))))

G, greeks = exposures(states[T0], book)
OM = G @ cov_f @ G.T
J = jump_vectors(states[T0], book)
OJ = jump_cov(J, eta)
liq = liquidity(book, DAY)
L = np.diag(liq.l.values)
qv = book.qty.values.astype(float)
GAMMA, GAMMA_J, T_H = 1e-6, 5e-6, 5 / 252

stress = pd.DataFrame({f"spot {j:+.0%}": J[j] * qv for j in sorted(J)}, index=book.index)
print(f"book: diffusive sd {np.sqrt(qv @ OM @ qv / 252):,.0f} $/day vs jump sd {np.sqrt(qv @ OJ @ qv / 252):,.0f} $/day")
stress.sum().round(0).to_frame("book stress PnL ($)").T
""")

code(r"""
A_diff = GAMMA * OM
A_jump = GAMMA * OM + GAMMA_J * OJ
tg, P_diff = solve_riccati(A_diff, L, T_H)
_, P_jump = solve_riccati(A_jump, L, T_H)
d_diff, d_jump = -P_diff[0] @ qv, -P_jump[0] @ qv
lab = [f"{e.strftime('%m-%d')} {int(k)}{'C' if c else 'P'} ({q:+d})" for e, k, c, q in zip(book.expiration, book.K, book.is_call, book.qty)]

fig = make_subplots(rows=1, cols=2, subplot_titles=["Optimal deflection d* = −Πq at t = 0 ($ per contract)",
                                                    "Π_ii(t) for 3 options: diffusive (dashed) vs with jumps (solid)"],
                    horizontal_spacing=0.1)
fig.add_trace(go.Bar(x=lab, y=d_diff, name="diffusive only", marker_color="#8fb0d9"), 1, 1)
fig.add_trace(go.Bar(x=lab, y=d_jump, name="with jump overlay", marker_color="#1f4e99"), 1, 1)
fig.add_trace(go.Scatter(x=lab, y=liq.psi, mode="markers", name="half-spread ψ", marker=dict(symbol="line-ew-open", size=14, color="black")), 1, 1)
days = (T_H - tg) * 252
for i, colr in zip(np.argsort(-np.diag(P_jump[0]))[:3], ["#d1495b", "#00798c", "#edae49"]):
    fig.add_trace(go.Scatter(x=days, y=P_diff[:, i, i], mode="lines", line=dict(color=colr, dash="dash"), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=days, y=P_jump[:, i, i], mode="lines", line=dict(color=colr), name=lab[i]), 1, 2)
fig.update_xaxes(title_text="trading days to horizon", autorange="reversed", row=1, col=2)
fig.update_yaxes(type="log", row=1, col=2)
fig.update_layout(height=480, width=1000, template="plotly_white", barmode="group")
fig.show()
pd.DataFrame({"option": lab, "qty": book.qty, "half-spread ψ": liq.psi.round(2), "volume/day": liq.volume_day,
              "d* diffusive": d_diff.round(3), "d* with jumps": d_jump.round(3), "ratio": (d_jump / d_diff).round(1),
              "soft limit ψ/Π_ii diffusive": (liq.psi / np.diag(P_diff[0])).round(0),
              "soft limit ψ/Π_ii jumps": (liq.psi / np.diag(P_jump[0])).round(0)})
""")

md(r"""
**Reading.**
* **The book's tail.** It is net long delta (+6,800 shares), so it loses \$135k on a −10% gap and \$284k on a −20% gap, with a vol shock of +5 / +10 pts. Its jump risk, about \$24.5k/day of standard deviation, is larger than its diffusive risk, about \$18.7k/day.
* **Deflection.** With the overlay, the optimal lean $d^*$ is **2.4 to 6.2 times larger** on every line. The sign is always the one that unwinds the position: lean the price down on long lines to attract sellers, and up on short lines.
* **Soft limits.** The soft risk limits $\psi/\Pi_{ii}$, the position at which the lean reaches the half-spread, are **2.7 to 48 times tighter**. The biggest changes are on **cheap OTM wings** (10-07 215P, 10-09 245C, 10-16 255C). Their local Greeks are tiny, so the diffusive model lets you hold thousands of them, but a 10–20% gap moves them by multiples of their price. This is exactly the risk the overlay exists to price.

## Validation (deliverable 3)

1. **Collapse to the diffusive solution.** As $\eta_J\to0$ (or $\gamma_J\to0$), $\Pi_J\to\Pi_{diff}$, and the gap must be exactly 0 at $\eta_J=0$.
   * **Rate of convergence.** In steady state $\Pi \approx L^{-1/2}(L^{1/2}AL^{1/2})^{1/2}L^{-1/2}$, a *square root* of $A$. Where $\gamma\Omega$ is non-zero, adding $\epsilon\,\gamma_J\Omega_J$ moves $\Pi$ by $O(\epsilon)$, a log-log slope of 1. But $\Omega = G\Sigma_fG^\top$ has **rank 3** for 15 options: in the other 12 directions the diffusive $\Pi$ is (almost) zero, and the jump term moves it by $O(\sqrt\epsilon)$, a slope of ½.
   * **Expected:** slope ½ with our rank-3 $\Omega$, and slope 1 once $\Omega$ is made full-rank. To check the latter we add a small idiosyncratic noise, 1% of the mean variance, on the diagonal.
2. **Near-horizon asymptotics.** $\Pi(t)\approx A\,(T-t)$ when $T-t\to0$, with $A = \gamma\Omega + \gamma_J\Omega_J$ (lecture 6.12).
3. **Steady state.** For $T-t\to\infty$, $\Pi L \Pi = A$, i.e. $\Pi_{ss} = L^{-1/2}(L^{1/2}AL^{1/2})^{1/2}L^{-1/2}$ (matrix version of lecture 6.13), and $\Pi(0)$ over 5 days must be close to it.
""")

code(r"""
scales = [1.0, 0.3, 0.1, 0.03, 0.01, 0.0]
gaps_eta, gaps_g = [], []
for s in scales:
    _, P = solve_riccati(GAMMA * OM + GAMMA_J * jump_cov(J, {m: s * e for m, e in eta.items()}), L, T_H, n_steps=2000)
    gaps_eta.append(np.linalg.norm(P[0] - P_diff[0]) / np.linalg.norm(P_diff[0]))
    _, P = solve_riccati(GAMMA * OM + s * GAMMA_J * OJ, L, T_H, n_steps=2000)
    gaps_g.append(np.linalg.norm(P[0] - P_diff[0]) / np.linalg.norm(P_diff[0]))
print(pd.DataFrame({"scale": scales, "‖Π_J − Π_diff‖/‖Π_diff‖ (η_J scaled)": gaps_eta, "(γ_J scaled)": gaps_g}).to_string(index=False))
sl = np.polyfit(np.log(scales[3:5]), np.log(gaps_eta[3:5]), 1)[0]
print(f"log-log slope for small η_J, rank-3 Ω: {sl:.3f}  (expected ½)")
OM_full = OM + 0.01 * np.mean(np.diag(OM)) * np.eye(len(OM))    # full-rank check
_, P0 = solve_riccati(GAMMA * OM_full, L, T_H, n_steps=2000)
g_full = []
SC_FULL = [1e-4, 3e-5, 1e-5, 3e-6]                               # small enough to be in the linear regime
for s in SC_FULL:
    _, P = solve_riccati(GAMMA * OM_full + s * GAMMA_J * OJ, L, T_H, n_steps=2000)
    g_full.append(np.linalg.norm(P[0] - P0[0]) / np.linalg.norm(P0[0]))
sl_full = np.polyfit(np.log(SC_FULL), np.log(g_full), 1)[0]
print(f"log-log slope for small η_J, full-rank Ω: {sl_full:.3f}  (expected 1)")

i_near = -2                                                     # one step before the horizon
dt_near = tg[-1] - tg[i_near]
err_near = np.linalg.norm(P_jump[i_near] - A_jump * dt_near) / np.linalg.norm(A_jump * dt_near)
P_ss = steady_state(A_jump, L)
err_ss = np.linalg.norm(P_jump[0] - P_ss) / np.linalg.norm(P_ss)
print(f"near horizon: ‖Π(T−dt) − A dt‖/‖A dt‖ = {err_near:.2e}")
print(f"steady state: ‖Π(0) − Π_ss‖/‖Π_ss‖ = {err_ss:.2%}  (and ‖Π_ss L Π_ss − A‖/‖A‖ = "
      f"{np.linalg.norm(P_ss @ L @ P_ss - A_jump) / np.linalg.norm(A_jump):.1e})")
""")

md(r"""
## Does the control pay off? Monte-Carlo of the book over 5 days

The Riccati gives a policy, $d^*=-\Pi q$. To see what it does to the **PnL**, we simulate the book for 5 trading days in 130 steps of 15 minutes, 10,000 paths, using the calibrated model:
* **Market.** Factor moves drawn from $\Sigma_f$, plus compound-Poisson jumps of ±10% and ±20% at rates $\eta_{10}$ and $\eta_{20}$. Option values move by the exposures $G$, or by the full-revaluation jump PnL $J$ when a jump hits.
* **Client flow.** Random client flow on every option, with $\sigma_F^2 = \lambda\,\delta Q^2$ = traded volume × 10 contracts.
* **Lean.** The lean pulls the inventory back: $dq = L\,d\,dt + dM$. Its cost is the price concession on the flow it attracts, $l\,d^2\,dt$, which is subtracted from the PnL. The step is implicit, $(I+dt\,L\Pi)\,q^+ = q$, because very liquid lines make an explicit step unstable.
* **Policies.** **No control** ($d=0$), **diffusive Riccati**, and **Riccati + jump overlay**, each on the **unhedged** book and on the **delta-hedged** book. For the hedged book, $\Omega$ and $\Omega_J$ are rebuilt without the delta part. All 6 cases use the same random numbers.
""")

code(r"""
from jump_riccati import policy_comparison, risk_table, hedged_inputs
G_h, J_h = hedged_inputs(G, J, greeks)
mc = {"unhedged": policy_comparison(qv, G, cov_f, J, eta, liq, GAMMA, GAMMA_J, T_H, n_paths=10000, seed=0),
      "delta-hedged": policy_comparison(qv, G_h, cov_f[1:, 1:], J_h, eta, liq, GAMMA, GAMMA_J, T_H, n_paths=10000, seed=0)}
risk = pd.concat({k: risk_table(v) for k, v in mc.items()})
risk.style.format("{:,.0f}")
""")

code(r"""
POL = {"no control": "#999999", "diffusive Riccati": "#8fb0d9", "Riccati + jump overlay": "#1f4e99"}
fig = make_subplots(rows=1, cols=2, column_widths=[0.58, 0.42], horizontal_spacing=0.1,
                    subplot_titles=["Delta-hedged book: how often do we lose more than x?", "Average loss in the worst 1% of paths (ES 1%)"])
xl = np.linspace(0, 1500, 300)
for pol, colr in POL.items():
    loss = -mc["delta-hedged"][pol]["pnl"] / 1e3
    fig.add_trace(go.Scatter(x=xl, y=[(loss > v).mean() for v in xl], mode="lines", name=pol, line=dict(color=colr, width=2.5),
                             legendgroup=pol, hovertemplate=pol + "<br>P(loss > %{x:,.0f} k$) = %{y:.2%}<extra></extra>"), 1, 1)
fig.add_hline(y=0.01, line=dict(color="black", dash="dot", width=1), annotation_text="1%", row=1, col=1)
for case, pat in [("unhedged", "/"), ("delta-hedged", "")]:
    es = risk.loc[case]["ES 1% (avg loss in worst 1%)"] / 1e3
    fig.add_trace(go.Bar(x=[f"{p}" for p in es.index], y=es.values, name=case, marker_color=[POL[p] for p in es.index],
                         marker_pattern_shape=pat, text=[f"{v:,.0f}k" for v in es.values], textposition="outside",
                         showlegend=False, hovertemplate=case + "<br>%{x}<br>ES 1% = %{y:,.0f} k$<extra></extra>",
                         offsetgroup=case), 1, 2)
fig.update_xaxes(title_text="loss over 5 days (k$)", row=1, col=1)
fig.update_yaxes(title_text="probability of a larger loss", type="log", range=[-4, 0], row=1, col=1)
fig.update_yaxes(title_text="k$", row=1, col=2)
fig.update_layout(barmode="overlay", height=480, width=1000, template="plotly_white",
                  legend=dict(orientation="h", y=-0.15), bargroupgap=0.1)
fig.add_annotation(text="hatched = unhedged, plain = delta-hedged", xref="x2 domain", yref="y2 domain", x=0.5, y=1.02,
                   showarrow=False, font=dict(size=10))
fig.show()
""")

md(r"""
**Result.**
* **The jump overlay cuts the tail.** On the delta-hedged book, the average loss in the worst 1% of 5-day paths falls from about **\$2.0M with no control** to **\$0.72M with the diffusive Riccati** and **\$0.27M with the jump overlay**. The standard deviation falls from \$351k to \$145k to \$51k. The ranking is the same on the unhedged book, at larger amounts: \$3.1M, then \$0.78M, then \$0.42M. It is stable across random seeds: 0.24–0.27M with the overlay and 0.58–0.72M diffusive.
* **What it costs.** Leaning harder costs more in price concessions (about \$1.5k over 5 days hedged, \$2.8k unhedged) and slightly lowers the mean PnL. That is the insurance premium for a 60% smaller tail.
* **Delta hedging and risk control are complements.** The hedge removes the linear spot risk. The Riccati overlay controls what the hedge cannot: the inventory build-up and the non-linear jump PnL of the options.
""")

md(r"""
## What the overlay buys, and what it costs (deliverable 4)

**Buys**
* **Tail risk priced continuously.** The deflection leans against tail-heavy inventory at every position size, instead of a hard stress limit that only bites at the boundary.
* **Portfolio aware.** $\Omega_J$ is built from full revaluation of the actual book, so offsetting tail exposures across strikes (e.g. long and short puts) are netted, and concentrated wing risk is penalised. A Greek-only penalty cannot do that for ±10–20% moves.
* **No new machinery.** It is the same Riccati with $\gamma\Omega \to \gamma\Omega + \gamma_J\Omega_J$. It solves in a fraction of a second for 15 options, and the risk cost still prices any new trade: a trade is worth doing only if its edge pays for the extra risk cost, accept $\delta q$ if $E \ge C(t,q+\delta q) - C(t,q) = q^\top\Pi\,\delta q + \tfrac12\delta q^\top\Pi\,\delta q$. (Lecture 4 §7 writes $E + V(q+\delta q) \ge V(q)$, which is the right rule only for a value to *maximise*; with $V = u + C$ a minimised cost, the sign must be flipped.)

**Costs**
* **More parameters, the hard-to-calibrate kind.** Jump sizes, the vol shock per jump, intensities and $\gamma_J$. One month of data gives the gap variance, but not its split between ±10% and ±20%, which we set to ¾ / ¼ by assumption.
* **State dependence.** $\Omega_J$ depends on the book and the spot level through full revaluation, so it must be recomputed as positions and spot move. We freeze Greeks over the 5-day horizon.
* **Scenario blind spots.** The penalty only protects against the scenarios we put in. A book can still be built to look fine at ±10/±20% and lose at ±15% (lecture 4, section 9). Hard position limits remain necessary as a catch-all.
* **Liquidity estimates are fragile.** One day of volumes, with zero-volume options floored at 1 contract per day, makes $L$ noisy. Illiquid lines get very large $\Pi_{ii}$.
""")


md(r"""
# 4. Cross-sectional vol surfaces and PCA (8 underlyings)

The goal is to fit the vol surface of all 8 underlyings with the NVDA method above, reduce their joint dynamics to **3 PCA factors**, and look at the **residuals**, which are the candidates for relative-value trades.

## 4.1 Panel of fitted surfaces

* **Underlyings**: NVDA, TSLA, NFLX, GME, SPY, QQQ, SPX, VIX.
* **Dates**: 23 trading days, 2026-09-01 to 2026-10-02, one snapshot every 5 minutes from 09:45 to 15:55 (1,725 surfaces per name, 13,800 in total). New days dropped into a `YYYYMM/` folder are fitted incrementally.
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
## 4.2 PCA: 3 common factors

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
  **Choice of $\alpha$:** we take the largest value that keeps the variance explained by the 3 factors within 1% of the plain PCA, which gives $\alpha = 0.1$ (91.1% vs 91.3%). The scan table below shows the trade-off: from $\alpha = 1$ the factors start losing variance (89.1%), and at $\alpha = 10$ they are almost planar.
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
| **PC1** | 71.7% | positive everywhere, ≈0.24 at 10 days falling to ≈0.08 at 45 days, nearly flat across $s$ | **Level**. All vols up or down together, and short maturities move about 3× more than 45-day ones. This is the usual "front moves most" pattern. |
| **PC2** | 11.7% | ≈−0.25 at 10 days, ≈0 at 15 days, ≈+0.2 at 21–30 days, ≈+0.05 at 45 days | **Term-structure slope**: the front against the 3–4-week point. A positive score steepens the curve; a negative score inverts the front. On two days only, this factor looked like a mechanical kink (10 days vs 15–21 days). On the month it is a smooth slope. |
| **PC3** | 7.8% | ≈−0.1 to −0.2 for puts ($s<0$), ≈+0.15 to +0.33 for calls ($s>0$), strongest at 10 days | **Skew**: put vols against call vols. A positive score flattens the put skew. |

With 3 smoothed factors the cross-section is described at **91.1%** (91.3% without smoothing), which matches the level / term / skew decomposition from the lectures. The smoothing mostly removes small grid-point wiggles in the factors, without changing their meaning.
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
## 4.3 Residual surfaces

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
* **Size.** For the index names (SPX, SPY, QQQ) the residual std is 0.18–0.27 vol points (R² ≈ 95–97%), around a typical index bid/ask. For the single stocks it is 0.4–1.7 vol points: NVDA and GME are well explained (R² 94–97%), but TSLA and NFLX much less (R² ≈ 76%), because their October earnings bumps move independently of the common factors. VIX is the noisiest at about 1.7 vol points.
* **Mean reversion — slower than it first looked.** Over the month, the median AR(1) half-life is **44 minutes for VIX and 1 hour for GME, but 2–4 hours for NVDA, SPY and QQQ, and 8–15 hours for SPX, TSLA and NFLX**. On only two days we had measured 7–40 minutes: that was mostly fit noise reverting from one snapshot to the next. Residuals are tradable, but on an hours-to-days horizon, not minutes, and the event-driven ones (TSLA and NFLX earnings) barely revert at all within the sample.
* **Caveat.** These figures are **in-sample**: the factors, the per-name means and the residual stds are estimated on the same month on which the residuals are measured. Removing an in-sample mean mechanically creates some mean reversion. The walk-forward version (`hw4/rv_signal.py`, factors re-estimated each day on the previous 10 days only) is the next step before any trading decision.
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


md(r"""
# 5. Relative-value strategy on the factor residuals (walk-forward)

Section 4 showed residuals that are sizeable for single names and VIX, and that revert over hours to days, but measured **in-sample**. Here we ask the only question that matters: **would trading them have made money out-of-sample, after costs?**

**Signal: no look-ahead.** For each test day $d$, the per-name means, scales, the 3 smoothed-PCA loadings and the residual standard deviations are estimated on the **10 previous days only** (`hw4/rv_signal.py`). Then, at every 5-minute snapshot of day $d$, each surface is projected on the 3 factors and gives
$$z_{i,t}(g) = \frac{r_{i,t}(g)}{\text{sd}_i(g)},$$
the residual divided by its usual size. That leaves 13 test days, from 2026-09-16 to 2026-10-02.

**Trades** are taken on grid points (constant-maturity, constant-sns vol), 1 vega each.
* **Entry**: open the best candidates, up to 10 open positions. Sell vol when $z > 0$ (rich), buy it when $z < 0$.
* **Exit**: when $|z| \le 0.5$, at the close, or after at most 3 days, depending on the variant.
* **Costs**: half the bid/ask in vol, paid at entry **and** at exit. It is measured on real quotes, per name and per $|s|$ bucket. It ranges from 0.04 vol points (SPX ATM) to 2–5 vol points (GME, VIX).
* **PnL**, in vol points:
  * **factor-hedged** $= -\text{sign}(z)\,\Delta r\,\sigma$ assumes the 3 factor exposures are hedged at no cost;
  * **raw** $= -\text{sign}(z)\,\Delta\sigma$ is the PnL without any factor hedge.

**Variants.**
* Ranking by $|z|$ or by the **expected edge net of cost**, $|r|\sigma - 2\times$half-spread $>0$.
* All 8 names, or without GME/VIX.
* Flat at every close, or held overnight for up to 3 days.
""")

code(r"""
import os, sys
sys.path.insert(0, "strategy")
from backtest_rv import backtest, half_spreads
from rv_signal import walk_forward
SIG_F, HS_F = "strategy/signal.parquet", "strategy/half_spreads.csv"
if os.path.exists(SIG_F):
    sig = pd.read_parquet(SIG_F)
else:                                    # first run: walk-forward model, a few minutes
    sig = walk_forward(panel); sig.to_parquet(SIG_F)
hs = pd.read_csv(HS_F, index_col=0) if os.path.exists(HS_F) else half_spreads()
print(f"walk-forward signal: {sig.time.nunique()} snapshots on {pd.to_datetime(sig.time).dt.normalize().nunique()} test days")
display(hs.round(2).rename_axis("half-spread (vol pts) by |s| bucket"))

X_ = ("GME", "VIX")
VARIANTS = {
    "A  top |z|, all names, flat at close": dict(),
    "B  top |z|, no GME/VIX, flat at close": dict(exclude=X_),
    "C  top edge net of cost, all names, flat at close": dict(rank="edge"),
    "D  top edge, all names, held ≤3 days": dict(rank="edge", overnight=True),
    "E  top edge, no GME/VIX, held ≤3 days": dict(rank="edge", exclude=X_, overnight=True),
    "F  top edge, |z|≥3, no GME/VIX, held ≤3 days": dict(rank="edge", exclude=X_, overnight=True, z_in=3.0),
}
trades = {k: backtest(sig, panel, hs, **kw) for k, kw in VARIANTS.items()}
rows = []
for k, tr in trades.items():
    x = tr.resid_net
    d = tr.groupby(pd.to_datetime(tr.t_out).dt.date).resid_net.sum()
    rows.append({"variant": k, "trades": len(tr), "reverted": (tr.reason == "revert").mean(), "hit (gross)": (tr.resid_pnl > 0).mean(),
                 "gross / trade": tr.resid_pnl.mean(), "cost / trade": tr.cost.mean(),
                 "net / trade, factor-hedged": x.mean(), "t-stat": x.mean() / (x.std() / np.sqrt(len(x))),
                 "net / trade, raw (no factor hedge)": tr.raw_net.mean(), "total net, factor-hedged": x.sum(),
                 "winning days": (d > 0).mean(), "median hold (h)": tr.minutes.median() / 60})
strat = pd.DataFrame(rows).set_index("variant")
strat.style.format("{:.2f}").format({"trades": "{:.0f}", "reverted": "{:.0%}", "hit (gross)": "{:.0%}", "winning days": "{:.0%}"})
""")

code(r"""
VCOL = dict(zip(VARIANTS, ["#999999", "#c7c7c7", "#edae49", "#8fb0d9", "#1f4e99", "#00798c"]))
fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.1,
                    subplot_titles=["Cumulative net PnL, factor-hedged (vol points, 1 vega per trade)",
                                    "Net PnL per trade: factor-hedged vs raw"])
for k, tr in trades.items():
    s = tr.sort_values("t_out")
    fig.add_trace(go.Scatter(x=pd.to_datetime(s.t_out), y=s.resid_net.cumsum(), mode="lines", name=k,
                             line=dict(color=VCOL[k], width=2.5 if k.startswith(("D", "E")) else 1.5),
                             hovertemplate=k + "<br>%{x|%m-%d %H:%M}<br>cum %{y:+.1f} vol pts<extra></extra>"), 1, 1)
lab = [k.split()[0] for k in VARIANTS]
fig.add_trace(go.Bar(x=lab, y=strat["net / trade, factor-hedged"], name="factor-hedged", marker_color="#1f4e99",
                     showlegend=False, hovertemplate="%{x}: %{y:+.2f} vol pts/trade<extra>factor-hedged</extra>"), 1, 2)
fig.add_trace(go.Bar(x=lab, y=strat["net / trade, raw (no factor hedge)"], name="raw", marker_color="#d1495b",
                     showlegend=False, hovertemplate="%{x}: %{y:+.2f} vol pts/trade<extra>raw (no factor hedge)</extra>"), 1, 2)
fig.add_hline(y=0, line=dict(color="black", width=0.8), row=1, col=1)
fig.add_hline(y=0, line=dict(color="black", width=0.8), row=1, col=2)
fig.add_annotation(text="blue: factor-hedged · red: no factor hedge", xref="x2 domain", yref="y2 domain", x=0.5, y=1.0,
                   showarrow=False, font=dict(size=10))
fig.update_layout(height=500, width=1000, template="plotly_white", barmode="group", legend=dict(orientation="h", y=-0.15))
fig.show()

best = trades[list(VARIANTS)[4]]
best.groupby("ticker").agg(trades=("resid_net", "size"), gross=("resid_pnl", "mean"), cost=("cost", "mean"),
                           net=("resid_net", "mean"), total=("resid_net", "sum")).round(2).rename_axis("variant E, by name")
""")

md(r"""
**Result: there is a signal, but it is not yet a strategy.**
* **Flat at every close, it always loses** (A, B, C). Residuals revert over hours to days (section 4), so an intraday exit pays the round-trip spread before the reversion happens. Ranking by raw $|z|$ (A) is the worst: it picks GME and VIX, where $z$ is large because the residuals are noisy, and the spreads cost 4–6 vol points per round trip.
* **Ranking by edge net of cost and holding up to 3 days turns it positive** (D, E): about **+0.5 to +0.6 vol points per trade after costs, with a t-stat ≈ 2.7**, and 58–62% winning days.
* **But three caveats are decisive:**
  1. **Without the factor hedge, every variant loses** (red bars, about −2 vol points per trade). The edge only exists if the 3 common factors are hedged, which we assumed costless. A real hedge, for example with SPX/SPY/QQQ options, costs spread and leaves basis risk.
  2. **About half of the trades are NFLX**, around its October earnings bump. Without NFLX, variant E earns only about +0.3 vol points per trade over 22 trades.
  3. Trades are on **synthetic grid points**, not listed options, and the sample is **13 days**.

**Next steps before trusting it:** hedge the factors explicitly with index options and pay their spread, trade the nearest listed option instead of the grid point, and extend the test to several months.
""")

KERNEL = {"display_name": "Python (dev)", "language": "python", "name": "dev"}
HERE_NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# Two versions to choose from:
#   _PCA   : sections 1-5 (surface, Part 1, Part 2, cross-sectional PCA, RV strategy)
#   _noPCA : sections 1-3 (surface, Part 1, Part 2)
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = KERNEL
nbf.write(nb, os.path.join(HERE_NB, "MTH9871_HW4_Laferte_Smalhout_Pakala_PCA.ipynb"))

cut = next(i for i, c in enumerate(cells) if c.cell_type == "markdown" and c.source.startswith("# 4. Cross-sectional"))
nb_short = nbf.v4.new_notebook(cells=cells[:cut])
nb_short.metadata["kernelspec"] = KERNEL
nbf.write(nb_short, os.path.join(HERE_NB, "MTH9871_HW4_Laferte_Smalhout_Pakala_noPCA.ipynb"))
print("written")
