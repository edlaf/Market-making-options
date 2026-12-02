"""
Part 1 — Greek PnL attribution of an option book marked on the fitted vol surface.

Pricing: generalised Black-Scholes with carry
    F = S exp((r - q - b) tau),  V = exp(-r tau) Black76(F, K, sigma, tau)
    r = flat rate, q = dividend yield, b = borrow, sigma = sigma_surface(K) from the fitted spline.
    b per expiry = median over the day of the parity-implied b = r - q - ln(F/S)/tau.
    The snapshot-by-snapshot parity forward is noisy (American options): taken at face value
    it makes b jump by several % in 5 minutes, which is not a real borrow move. Borrow is
    therefore held fixed intraday and the pricing forward is F = S exp((r-q-b) tau).

Per step t0 -> t1 (5 min) and per option, with Greeks at t0:
    Delta            Delta dS
    Gamma/Theta      split with the full carry identity  Theta + (r-q-b) S Delta + 1/2 s^2 S^2 Gamma = r V:
      implied-realised   1/2 Gamma (dS^2 - sigma^2 S^2 dt)
      forward/financing  (r V - (r-q-b) S Delta) dt
      (their sum is exactly 1/2 Gamma dS^2 + Theta dt)
    Vega             vega * dsigma_K, dsigma_K = sigma_1(K) - sigma_0(K) split exactly into
      roll        sigma_0 at the new sns point minus sigma_0 at the old one (moving along the old smile)
      level/skew/kurtosis   projection of the smile change at fixed s on {1, s, s^2}
      shape (other)         what the quadratic projection does not capture
    Vanna, Volga     dS dsigma and 1/2 dsigma^2 cross terms
    Rho, Borrow, Dividend   dV/dr dr, dV/db db, dV/dq dq
    residual         full revaluation V1 - V0 minus the sum of the buckets (3rd order and up)
Edge at inception:  (theo - trade price) q - fee |q|   -> fees counted once, reported PnL is net.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from surface_panel import cache_path, load_day  # noqa: E402
from vol_surface import SliceFit  # noqa: E402

R, Q = 0.04, 0.0                     # flat rate; NVDA dividend ($0.01/qtr) is negligible -> q = 0
MULT, FEE = 100, 0.65                # contract multiplier, fee per contract ($)
S_PROJ = np.linspace(-2.5, 2.5, 101)  # s-range used to project the smile change on {1, s, s^2}


# ----------------------------------------------------------------------------- pricing & Greeks
def bs(S, K, sig, tau, r, q, b, is_call):
    """Price and analytic Greeks of the generalised BS model (vectorised)."""
    S, K, sig, tau, r, q, b = map(np.asarray, (S, K, sig, tau, r, q, b))
    c = q + b
    sq = sig * np.sqrt(tau)
    d1 = (np.log(S / K) + (r - c + 0.5 * sig ** 2) * tau) / sq
    d2 = d1 - sq
    dfc, dfr = np.exp(-c * tau), np.exp(-r * tau)
    n1 = norm.pdf(d1)
    cp = np.where(is_call, 1.0, -1.0)
    V = cp * (S * dfc * norm.cdf(cp * d1) - K * dfr * norm.cdf(cp * d2))
    delta = cp * dfc * norm.cdf(cp * d1)
    gamma = dfc * n1 / (S * sq)
    vega = S * dfc * n1 * np.sqrt(tau)
    rho = cp * K * tau * dfr * norm.cdf(cp * d2)             # dV/dr at fixed S
    dq = -cp * S * tau * dfc * norm.cdf(cp * d1)             # dV/dq = dV/db at fixed S
    theta = r * V - (r - c) * S * delta - 0.5 * sig ** 2 * S ** 2 * gamma   # dV/dt (calendar), from the PDE
    vanna = -dfc * n1 * d2 / sig
    volga = vega * d1 * d2 / sig
    return dict(V=V, delta=delta, gamma=gamma, vega=vega, rho=rho, dq=dq, db=dq, theta=theta,
                vanna=vanna, volga=volga)


# ----------------------------------------------------------------------------- surface states
def load_states(date: str, ticker: str = "NVDA", fixed_borrow: bool = True) -> dict:
    """time -> {"S": spot, "b": {expiration: borrow}, expiration -> (SliceFit, F_parity)} from the cached fits.
    fixed_borrow=False uses the raw snapshot-by-snapshot parity borrow (noisy; kept to show the leak)."""
    fd = pd.read_parquet(cache_path("fits", ticker, date))
    fd["b_imp"] = R - Q - np.log(fd.F / fd.S) / fd.tau
    b_day = fd.groupby("expiration").b_imp.median()                  # one borrow per expiry for the day
    states = {}
    for when, g in fd.groupby("time"):
        b_now = b_day.to_dict() if fixed_borrow else dict(zip(g.expiration, g.b_imp))
        st = {"S": float(g.S.iloc[0]), "b": {pd.Timestamp(e): float(v) for e, v in b_now.items()}}
        for r in g.itertuples():
            st[pd.Timestamp(r.expiration)] = (SliceFit(tau=r.tau, sigma_ref=r.sigma_ref, beta=np.asarray(r.beta),
                                                       k_range=(r.k_lo, r.k_hi)), float(r.F))
        states[pd.Timestamp(when)] = st
    return states


def model_forward(state: dict, expiration) -> float:
    """Pricing forward F = S exp((r - q - b) tau) with the fixed daily borrow of that expiry.
    The SAME forward is used to locate a strike on the surface (k = log K/F) and to price it,
    so the mark is self-consistent (the noisy snapshot parity forward is not used for either)."""
    f, _ = state[expiration]
    return state["S"] * np.exp((R - Q - state["b"][expiration]) * f.tau)


def inputs(state: dict, book: pd.DataFrame) -> dict:
    """Market inputs of every option in `state`: S, sigma(K), tau, b, plus sns coordinate."""
    S = state["S"]
    out = {k: [] for k in ("sig", "tau", "b", "s", "F")}
    for r in book.itertuples():
        f, _ = state[r.expiration]
        F = model_forward(state, r.expiration)
        k = np.log(r.K / F)
        out["sig"].append(f.vol_k([k])[0]); out["tau"].append(f.tau); out["F"].append(F)
        out["b"].append(state["b"][r.expiration]); out["s"].append(f.s_of_k([k])[0])
    return {"S": S, **{k: np.array(v) for k, v in out.items()}}


def vol_split(s0: dict, s1: dict, book: pd.DataFrame) -> dict:
    """Exact split of sigma_1(K) - sigma_0(K) into roll / level / skew / kurtosis / shape."""
    comp = {k: np.zeros(len(book)) for k in ("roll", "level", "skew", "kurt", "shape")}
    B = np.vstack([np.ones_like(S_PROJ), S_PROJ, S_PROJ ** 2]).T
    for i, r in enumerate(book.itertuples()):
        f0, f1 = s0[r.expiration][0], s1[r.expiration][0]
        F0, F1 = model_forward(s0, r.expiration), model_forward(s1, r.expiration)
        sA = f0.s_of_k([np.log(r.K / F0)])[0]                       # old sns point
        sB = f1.s_of_k([np.log(r.K / F1)])[0]                       # new sns point
        comp["roll"][i] = f0.vol([sB])[0] - f0.vol([sA])[0]         # move along the old smile
        dcurve = f1.vol(S_PROJ) - f0.vol(S_PROJ)                     # smile change at fixed s
        lvl, sk, ku = np.linalg.lstsq(B, dcurve, rcond=None)[0]
        comp["level"][i], comp["skew"][i], comp["kurt"][i] = lvl, sk * sB, ku * sB ** 2
        comp["shape"][i] = (f1.vol([sB])[0] - f0.vol([sB])[0]) - (lvl + sk * sB + ku * sB ** 2)
    return comp


# ----------------------------------------------------------------------------- book
def random_book(state: dict, n: int = 15, seed: int = 7, expiries=None) -> pd.DataFrame:
    """Random mix of calls/puts, moneyness and sizes, on strikes quoted in every expiry's fit."""
    rng = np.random.default_rng(seed)
    expiries = expiries or [e for e in sorted(k for k in state if isinstance(k, pd.Timestamp))
                            if 5 <= state[e][0].tau * 365 <= 55]
    rows = []
    while len(rows) < n:
        e = expiries[rng.integers(len(expiries))]
        f, F = state[e]
        k = rng.uniform(0.6 * f.k_range[0], 0.6 * f.k_range[1])     # stay well inside the quoted range
        K = float(np.round(F * np.exp(k) / 5) * 5)                   # NVDA strikes on a $5 grid
        is_call = bool(K >= F) if rng.random() < 0.7 else bool(K < F)   # mostly OTM, some ITM
        itm = (is_call and K < F) or (not is_call and K > F)
        if itm and abs(f.s_of_k([np.log(K / F)])[0]) > 0.7:          # no deep ITM: European BS can't price
            continue                                                 # their early-exercise premium
        q = int(rng.choice([-1, 1]) * rng.integers(5, 51))
        if not any((r["expiration"] == e) & (r["K"] == K) & (r["is_call"] == is_call) for r in rows):
            rows.append(dict(expiration=e, K=K, is_call=is_call, qty=q))
    return pd.DataFrame(rows).sort_values(["expiration", "K"]).reset_index(drop=True)


def entry_edge(book: pd.DataFrame, theo: np.ndarray, date: str, when: pd.Timestamp) -> pd.DataFrame:
    """Trade every position at t0 at the market (buy at ask, sell at bid). Edge net of fees."""
    raw = load_day("NVDA", date)
    snap = raw[raw.quote_datetime == when]
    px = []
    for r in book.itertuples():
        row = snap[(snap.expiration == r.expiration) & (snap.strike == r.K) & (snap.option_type == ("C" if r.is_call else "P"))]
        bid, ask = float(row.bid.iloc[0]), float(row.ask.iloc[0])
        px.append((bid, ask, ask if r.qty > 0 else bid))
    b = book.copy()
    b[["bid", "ask", "trade_px"]] = np.array(px)
    b["theo"] = theo
    b["fees"] = FEE * b.qty.abs()
    b["edge_net"] = (b.theo - b.trade_px) * b.qty * MULT - b.fees            # E = (tv - p) dq - fee |dq|
    return b


# ----------------------------------------------------------------------------- attribution
BUCKETS = ["Delta", "Gamma: implied-realised", "Theta: forward/financing",
           "Vega: level", "Vega: skew", "Vega: kurtosis", "Vega: shape (other)", "Vega: smile roll",
           "Vanna", "Volga", "Rho", "Borrow", "Dividend"]


def attribute(states: dict, book: pd.DataFrame, delta_hedged: bool = False) -> pd.DataFrame:
    """Per-step bucket PnL of the book ($), plus actual full-revaluation PnL and residual."""
    times = sorted(states)
    qty = book.qty.values * MULT
    calls = book.is_call.values
    rows = []
    for t0, t1 in zip(times[:-1], times[1:]):
        a, c = inputs(states[t0], book), inputs(states[t1], book)
        g = bs(a["S"], book.K.values, a["sig"], a["tau"], R, Q, a["b"], calls)
        V1 = bs(c["S"], book.K.values, c["sig"], c["tau"], R, Q, c["b"], calls)["V"]
        dS, dt = c["S"] - a["S"], a["tau"] - c["tau"]
        dsig = c["sig"] - a["sig"]
        vs = vol_split(states[t0], states[t1], book)
        carry = R - Q - a["b"]
        per = {
            "Delta": g["delta"] * dS,
            "Gamma: implied-realised": 0.5 * g["gamma"] * (dS ** 2 - a["sig"] ** 2 * a["S"] ** 2 * dt),
            "Theta: forward/financing": (R * g["V"] - carry * a["S"] * g["delta"]) * dt,
            "Vega: level": g["vega"] * vs["level"], "Vega: skew": g["vega"] * vs["skew"],
            "Vega: kurtosis": g["vega"] * vs["kurt"], "Vega: shape (other)": g["vega"] * vs["shape"],
            "Vega: smile roll": g["vega"] * vs["roll"],
            "Vanna": g["vanna"] * dS * dsig, "Volga": 0.5 * g["volga"] * dsig ** 2,
            "Rho": g["rho"] * 0.0, "Borrow": g["db"] * (c["b"] - a["b"]), "Dividend": g["dq"] * 0.0,
        }
        row = {k: float(np.sum(qty * v)) for k, v in per.items()}
        actual = float(np.sum(qty * (V1 - g["V"])))
        if delta_hedged:                                             # stock hedge rebalanced every step
            hedge = -float(np.sum(qty * g["delta"])) * dS
            row["Delta"] += hedge
            actual += hedge
        row.update(time=t1, actual=actual, S=c["S"], residual=actual - sum(row[k] for k in BUCKETS))
        rows.append(row)
    return pd.DataFrame(rows)


def factor_check(states: dict, book: pd.DataFrame) -> pd.DataFrame:
    """Revalue one input at a time (spot, time, vol, borrow) and compare with its Taylor bucket.
    A mismatch on one line locates a leak in the attribution."""
    times = sorted(states)
    qty, K, c = book.qty.values * MULT, book.K.values, book.is_call.values
    acc = {k: [0.0, 0.0] for k in ("spot", "time", "vol", "borrow")}
    for t0, t1 in zip(times[:-1], times[1:]):
        a, n = inputs(states[t0], book), inputs(states[t1], book)
        P = lambda S, s, tau, b: bs(S, K, s, tau, R, Q, b, c)["V"]
        g = bs(a["S"], K, a["sig"], a["tau"], R, Q, a["b"], c)
        dS, dt, ds, db = n["S"] - a["S"], a["tau"] - n["tau"], n["sig"] - a["sig"], n["b"] - a["b"]
        pairs = {"spot": (P(n["S"], a["sig"], a["tau"], a["b"]), g["delta"] * dS + 0.5 * g["gamma"] * dS ** 2),
                 "time": (P(a["S"], a["sig"], n["tau"], a["b"]), g["theta"] * dt),
                 "vol": (P(a["S"], n["sig"], a["tau"], a["b"]), g["vega"] * ds + 0.5 * g["volga"] * ds ** 2),
                 "borrow": (P(a["S"], a["sig"], a["tau"], n["b"]), g["db"] * db)}
        for k, (full, taylor) in pairs.items():
            acc[k][0] += float(np.sum(qty * (full - g["V"])))
            acc[k][1] += float(np.sum(qty * taylor))
    return pd.DataFrame(acc, index=["full revaluation", "Taylor bucket"]).T
