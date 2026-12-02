"""
Spline implied-vol surface, fitted expiry by expiry (shortest first) with a
calendar-arbitrage penalty against the previously fitted (shorter) expiry.

Conventions (Lecture 3):
    k  = log(K / F_tau)                      forward log-moneyness
    s  = k / (sigma_ref * sqrt(tau))         standard-normal strike (sns)
    v(s) = sigma^2(s) = B(s) @ beta          per-annum variance, cubic B-spline in s
    w(k) = tau * v(s(k))                     total variance
Outside the node range the curve is extended linearly in s (value + end slope).

Per-slice constraints (as in Lecture 3, fit_spline_var):
    v(0) >= eps,  v >= 0 at data,  v'(s_min) <= 0 <= v'(s_max)
    Roger Lee: |dw/dk| < 2  <=>  |v'(s)| < 2 sigma_ATM / sqrt(tau),
    with sigma_ATM = sqrt(v(0)) = sqrt(Eatm @ beta)  (concave in beta -> convex constraint).
Objective: weighted mean squared error in variance + smooth * int v''(s)^2 ds.

Calendar (C4: w(k, tau) non-decreasing in tau), sequential method:
    for slice j > 0, add  lam * mean_g [ (w_{j-1}(k_g) - w_j(k_g))_+ / tau_j ]^2
    on a common k-grid spanning the quoted strikes of both expiries.  w_j(k_g) is linear in beta_j (sigma_ref fixed), so the
    problem stays a convex QP.  lam = np.inf turns it into a hard constraint.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
from scipy.interpolate import BSpline

DEFAULT_NODES = np.array([-3.5, -2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.5])
DEGREE = 3


# ----------------------------------------------------------------------------- basis
def _knots(nodes: np.ndarray) -> np.ndarray:
    return np.concatenate((np.full(DEGREE, nodes[0]), nodes, np.full(DEGREE, nodes[-1])))


def basis_matrix(s: np.ndarray, nodes: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Rows = points s, cols = basis functions. Linear extrapolation outside nodes."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    t = _knots(nodes)
    n_basis = len(t) - DEGREE - 1
    lo, hi = nodes[0], nodes[-1]
    sc = np.clip(s, lo, hi)
    M = np.zeros((len(s), n_basis))
    for i in range(n_basis):
        c = np.zeros(n_basis)
        c[i] = 1.0
        spl = BSpline(t, c, DEGREE)
        d1 = spl.derivative()
        if deriv == 0:
            val = spl(sc)
            val = np.where(s < lo, spl(lo) + d1(lo) * (s - lo), val)
            val = np.where(s > hi, spl(hi) + d1(hi) * (s - hi), val)
        elif deriv == 1:
            val = np.where(s < lo, d1(lo), np.where(s > hi, d1(hi), d1(sc)))
        elif deriv == 2:
            d2 = spl.derivative(2)
            val = np.where((s < lo) | (s > hi), 0.0, d2(sc))
        else:
            raise ValueError("deriv must be 0, 1 or 2")
        M[:, i] = val
    return M


# ----------------------------------------------------------------------------- slice
@dataclass
class SliceFit:
    tau: float
    sigma_ref: float          # sns scaling used for the coordinates (fixed)
    beta: np.ndarray
    nodes: np.ndarray = field(default_factory=lambda: DEFAULT_NODES.copy())
    status: str = ""
    cal_penalty: float = 0.0  # value of the calendar penalty term at optimum
    k_range: tuple = (np.nan, np.nan)  # log-moneyness range of the quoted strikes

    def s_of_k(self, k):
        return np.asarray(k) / (self.sigma_ref * np.sqrt(self.tau))

    def var(self, s):                        # per-annum variance v(s)
        return basis_matrix(s, self.nodes) @ self.beta

    def vol(self, s):
        return np.sqrt(np.maximum(self.var(s), 0.0))

    def total_var_k(self, k):                # w(k)
        return self.tau * self.var(self.s_of_k(k))

    def vol_k(self, k):
        return np.sqrt(np.maximum(self.total_var_k(k), 0.0) / self.tau)

    @property
    def atm_vol(self) -> float:
        return float(np.sqrt(self.var(0.0)[0]))

    # derivatives of w wrt k, for Durrleman's condition
    def w_derivs_k(self, k):
        s = self.s_of_k(k)
        a = 1.0 / (self.sigma_ref * np.sqrt(self.tau))
        w = self.tau * (basis_matrix(s, self.nodes) @ self.beta)
        wk = self.tau * a * (basis_matrix(s, self.nodes, 1) @ self.beta)
        wkk = self.tau * a * a * (basis_matrix(s, self.nodes, 2) @ self.beta)
        return w, wk, wkk


def fit_slice(
    s: np.ndarray,
    vol_mid: np.ndarray,
    tau: float,
    sigma_ref: float,
    weights: np.ndarray | None = None,
    nodes: np.ndarray = DEFAULT_NODES,
    prev: SliceFit | None = None,
    k_grid: np.ndarray | None = None,
    lam: float = 1e4,
    smooth: float = 1e-3,
    eps: float = 1e-8,
) -> SliceFit:
    """Weighted LSQ fit of v(s)=sigma^2 for one expiry, optionally penalising
    calendar arbitrage against `prev` (the next-shorter fitted expiry)."""
    s = np.asarray(s, float)
    y = np.asarray(vol_mid, float) ** 2
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    w = w / w.mean()

    H = basis_matrix(s, nodes)
    Eatm = basis_matrix(0.0, nodes)[0]
    dEmin = basis_matrix(nodes[0], nodes, 1)[0]
    dEmax = basis_matrix(nodes[-1], nodes, 1)[0]

    beta = cp.Variable(H.shape[1])
    v0 = Eatm @ beta
    slope_bound = 2 * cp.sqrt(v0) / np.sqrt(tau)
    cons = [
        v0 >= eps,
        H @ beta >= 0,
        dEmin @ beta <= 0, dEmax @ beta >= 0,
        dEmin @ beta >= -slope_bound, dEmax @ beta <= slope_bound,
    ]
    obj = cp.sum(cp.multiply(w, cp.square(H @ beta - y))) / len(y)

    # roughness penalty  smooth * int v''(s)^2 ds  (trapezoid on the node range)
    sq = np.linspace(nodes[0], nodes[-1], 141)
    H2 = basis_matrix(sq, nodes, 2) * np.sqrt(sq[1] - sq[0])
    obj = obj + smooth * cp.sum_squares(H2 @ beta)
    k_range = (float(s.min() * sigma_ref * np.sqrt(tau)), float(s.max() * sigma_ref * np.sqrt(tau)))

    cal_term = None
    if prev is not None:
        if k_grid is None:
            k_grid = np.linspace(min(prev.k_range[0], k_range[0]), max(prev.k_range[1], k_range[1]), 201)
        w_prev = prev.total_var_k(k_grid)
        G = basis_matrix(k_grid / (sigma_ref * np.sqrt(tau)), nodes)
        viol = (w_prev - tau * (G @ beta)) / tau        # in per-annum variance units
        if np.isinf(lam):
            cons.append(viol <= 0)
        else:
            cal_term = lam * cp.sum_squares(cp.pos(viol)) / len(k_grid)
            obj = obj + cal_term

    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL)
    if beta.value is None:
        raise RuntimeError(f"fit failed: {prob.status}")
    return SliceFit(
        tau=tau, sigma_ref=sigma_ref, beta=np.asarray(beta.value), nodes=nodes,
        status=prob.status,
        cal_penalty=float(cal_term.value) if cal_term is not None else 0.0,
        k_range=k_range,
    )


def common_k_grid(a: SliceFit, b: SliceFit, n: int = 401):
    """k-grid covering the quoted strikes of both slices (union of data ranges)."""
    return np.linspace(min(a.k_range[0], b.k_range[0]), max(a.k_range[1], b.k_range[1]), n)


# ----------------------------------------------------------------------------- surface
def fit_surface(slices: list[dict], lam: float = 1e4, smooth: float = 1e-3, nodes=DEFAULT_NODES,
                growing: bool = True) -> list[SliceFit]:
    """slices: list of dicts with keys s, vol_mid, tau, sigma_ref, [weights].
    Fitted in increasing tau (shortest first); each one penalised against the
    previous fit. With growing=True the penalty increases with maturity:
        lam_j = lam * sqrt(tau_j / tau_1)."""
    out: list[SliceFit] = []
    sl = sorted(slices, key=lambda d: d["tau"])
    tau1 = sl[0]["tau"]
    for d in sl:
        lam_j = lam * np.sqrt(d["tau"] / tau1) if growing else lam
        out.append(fit_slice(
            d["s"], d["vol_mid"], d["tau"], d["sigma_ref"], d.get("weights"),
            nodes=nodes, prev=out[-1] if out else None, lam=lam_j, smooth=smooth,
        ))
    return out


# ----------------------------------------------------------------------------- checks
def calendar_violation(fits: list[SliceFit], n: int = 401) -> list[float]:
    """max_k (w_{j-1}(k) - w_j(k))_+ for each consecutive pair (0 = no calendar arb)."""
    res = []
    for a, b in zip(fits[:-1], fits[1:]):
        k = common_k_grid(a, b, n)
        res.append(float(np.max(np.maximum(a.total_var_k(k) - b.total_var_k(k), 0.0))))
    return res


def durrleman_g(fit: SliceFit, k: np.ndarray) -> np.ndarray:
    """Durrleman g(k) (C5); g >= 0 <=> no butterfly arbitrage."""
    w, wk, wkk = fit.w_derivs_k(k)
    return (1 - k * wk / (2 * w)) ** 2 - wk ** 2 / 4 * (1 / w + 0.25) + wkk / 2
