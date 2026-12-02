"""
Part 2 (C) — tail-risk jump overlay on the multi-option Riccati risk control.

Lecture 4, eq. (6.16) + (9.2), for a book of N options on one underlying:
    Pi'(t) + gamma Omega(t) + gamma_J Omega_J(t) - Pi(t) L(t) Pi(t) = 0,   Pi(T) = 0
    value function  v(t, q) = u(t) + 1/2 q' Pi(t) q,   optimal deflection  d* = -Pi q   ($ per contract)

Calibration (all in $ per contract, time in years):
    Omega   = G Sigma_f G'          diffusive covariance of option values per year
              G (N x 3) = exposures to (spot log-return, ATM vol level, smile slope)  = 100 x [Delta S, vega, vega s]
              Sigma_f   = covariance of intraday 5-min factor changes over the month, annualised
                          (overnight changes excluded: they are the jumps)
    Omega_J = sum_m eta_m * 1/2 (J_m+ J_m+' + J_m- J_m-')
              J_m+/- (N,) = full-revaluation PnL of each option for a spot jump of +/- m (m = 10%, 20%)
              with a vol shock dsigma = -0.5 x jump (spot down 10% -> vols +5 pts)
    eta_m   calibrated from data: jump variance rate = close-to-close variance - intraday diffusive
            variance (the overnight-gap variance), split 3/4 on +/-10% and 1/4 on +/-20% jumps
    L       = diag(l_i),  l_i = lambda_i dQ_i / psi_i = (traded contracts per year) / (half-spread in $ per contract)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pnl_attribution import MULT, Q, R, bs, inputs  # noqa: E402
from surface_panel import load_day, load_panel  # noqa: E402

STEPS_PER_YEAR = 75 * 252                 # 5-min steps in a trading year (intraday only)
JUMPS = (0.10, 0.20)
VOL_SHOCK_PER_JUMP = -0.5                 # dsigma = -0.5 x spot jump


# ----------------------------------------------------------------------------- diffusive covariance
def factor_cov(ticker: str = "NVDA") -> tuple[np.ndarray, pd.DataFrame]:
    """Annualised covariance of (dlnS, dATMvol, dslope) from 5-min changes, intraday only."""
    p = load_panel()
    p = p[p.ticker == ticker].sort_values("time").copy()
    p["day"] = pd.to_datetime(p.time).dt.normalize()
    f = pd.DataFrame({"dlnS": np.log(p.S).values,
                      "level": p["T21_s+0.0"].values,
                      "slope": 0.5 * (p["T21_s+1.0"] - p["T21_s-1.0"]).values, "day": p.day.values})
    d = f.groupby("day")[["dlnS", "level", "slope"]].diff().dropna()        # no overnight changes
    cov = d.cov().values * STEPS_PER_YEAR
    return cov, d


def calibrate_eta(ticker: str = "NVDA", jumps=JUMPS, split=(0.75, 0.25)) -> tuple[dict, dict]:
    """Jump intensities from the gap variance: eta_m m^2 = split_m x (sigma_cc^2 - sigma_intraday^2)."""
    p = load_panel()
    p = p[p.ticker == ticker].sort_values("time").copy()
    p["day"] = pd.to_datetime(p.time).dt.normalize()
    lnS = np.log(p.set_index("time").S)
    intraday = p.assign(r=np.log(p.S)).groupby("day").r.diff().dropna()
    close = p.groupby("day").S.last()
    var_intra = intraday.var() * STEPS_PER_YEAR
    var_cc = np.log(close).diff().dropna().var() * 252
    jump_var = max(var_cc - var_intra, 0.0)
    eta = {m: s * jump_var / m ** 2 for m, s in zip(jumps, split)}
    return eta, dict(vol_intraday=np.sqrt(var_intra), vol_close_close=np.sqrt(var_cc), jump_var=jump_var)


def exposures(state: dict, book: pd.DataFrame) -> tuple[np.ndarray, dict]:
    a = inputs(state, book)
    g = bs(a["S"], book.K.values, a["sig"], a["tau"], R, Q, a["b"], book.is_call.values)
    G = MULT * np.column_stack([g["delta"] * a["S"], g["vega"], g["vega"] * a["s"]])
    return G, {**a, **g}


# ----------------------------------------------------------------------------- jump covariance
def jump_vectors(state: dict, book: pd.DataFrame, jumps=JUMPS) -> dict:
    """Full-revaluation PnL ($) of each option for each spot jump +/- m with its vol shock."""
    a = inputs(state, book)
    K, c = book.K.values, book.is_call.values
    V0 = bs(a["S"], K, a["sig"], a["tau"], R, Q, a["b"], c)["V"]
    out = {}
    for m in jumps:
        for sgn in (+1, -1):
            j = sgn * m
            sig = np.maximum(a["sig"] + VOL_SHOCK_PER_JUMP * j, 0.01)
            out[j] = MULT * (bs(a["S"] * (1 + j), K, sig, a["tau"], R, Q, a["b"], c)["V"] - V0)
    return out


def jump_cov(J: dict, eta: dict) -> np.ndarray:
    """Omega_J = sum_m eta_m * E[J J'] with +/- m equally likely."""
    n = len(next(iter(J.values())))
    OJ = np.zeros((n, n))
    for m, e in eta.items():
        OJ += e * 0.5 * (np.outer(J[m], J[m]) + np.outer(J[-m], J[-m]))
    return OJ


# ----------------------------------------------------------------------------- liquidity
def liquidity(book: pd.DataFrame, date: str, ticker: str = "NVDA", floor: float = 1.0) -> pd.DataFrame:
    """l_i = (contracts traded per year) / (half-spread, $ per contract), from one day of OPRA data."""
    raw = load_day(ticker, date)
    rows = []
    for r in book.itertuples():
        o = raw[(raw.expiration == r.expiration) & (raw.strike == r.K) & (raw.option_type == ("C" if r.is_call else "P"))]
        vol_day = float(o.trade_volume.sum())
        psi = float(MULT * 0.5 * (o.ask - o.bid).median())
        rows.append(dict(volume_day=vol_day, psi=psi, l=max(vol_day, floor) * 252 / psi))
    return pd.DataFrame(rows, index=book.index)


# ----------------------------------------------------------------------------- Riccati
def solve_riccati(A: np.ndarray, L: np.ndarray, T: float, n_steps: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Backward RK4 for Pi' = -A + Pi L Pi, Pi(T) = 0 (A = gamma Omega + gamma_J Omega_J).
    Returns time grid t (from 0 to T) and Pi(t) of shape (n_steps+1, N, N)."""
    h = T / n_steps
    f = lambda P: -A + P @ L @ P                                     # dPi/dt
    P = np.zeros_like(A)
    out = [P]
    for _ in range(n_steps):                                         # integrate from T down to 0
        k1 = f(P); k2 = f(P - 0.5 * h * k1); k3 = f(P - 0.5 * h * k2); k4 = f(P - h * k3)
        P = P - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        P = 0.5 * (P + P.T)
        out.append(P)
    t = np.linspace(T, 0, n_steps + 1)[::-1]
    return t, np.array(out[::-1])


def steady_state(A: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Pi L Pi = A  ->  Pi = L^-1/2 (L^1/2 A L^1/2)^1/2 L^-1/2  (the t -> -inf limit)."""
    Lh = np.diag(np.sqrt(np.diag(L)))
    Lih = np.diag(1 / np.sqrt(np.diag(L)))
    return np.real(Lih @ sqrtm(Lh @ A @ Lh) @ Lih)
