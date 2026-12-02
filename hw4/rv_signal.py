"""
Out-of-sample relative-value signal on the 3-factor vol model.

For every test day d (after TRAIN_DAYS of history):
  1. estimate on the TRAIN_DAYS previous days only (no look-ahead):
       mu_i(g)    mean log-vol surface of name i on grid point g
       scale_i    RMS of the demeaned log-vol moves of name i
       L          3 smoothed-PCA loadings (alpha = ALPHA), EM gap filling
       sd_i(g)    std of the in-sample residual of name i at g  ("how far it usually is")
  2. for each snapshot t of day d and each name i:
       x = (log sigma_i,t - mu_i) / scale_i  on observed grid points
       f = least-squares factor scores of x on L (observed points only)
       residual  r_i,t(g) = scale_i * (x - L f)            (log-vol, ~ relative vol move)
       z_i,t(g)  = r_i,t(g) / sd_i(g)
  -> z > 0: name i's surface is rich at g relative to the 3 common factors.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from surface_panel import S_GRID, TAU_GRID, TICKERS, grid_columns, load_panel  # noqa: E402

COLS = grid_columns()
NT, NS = len(TAU_GRID), len(S_GRID)
NF, ALPHA, TRAIN_DAYS = 3, 0.1, 10


def _d2(n):
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i:i + 3] = [1, -2, 1]
    return D


P_ROUGH = np.kron(np.eye(NT), _d2(NS).T @ _d2(NS)) + np.kron(_d2(NT).T @ _d2(NT), np.eye(NS))


def smooth_pca(Xs, obs, alpha=ALPHA, nf=NF, tol=1e-9, max_it=5000):
    """Silverman penalised PCA with EM gap filling. Returns completed Z, loadings (45, nf), scores."""
    Z = np.where(obs, Xs, 0.0)
    A = np.eye(Xs.shape[1]) + alpha * P_ROUGH
    for _ in range(max_it):
        _, V = sla.eigh(Z.T @ Z / len(Z), A)
        L = V[:, ::-1][:, :nf]
        F = Z @ L @ np.linalg.inv(L.T @ L)
        Znew = np.where(obs, Xs, F @ L.T)
        if np.max(np.abs(Znew - Z)) < tol:
            break
        Z = Znew
    return Z, L, F


def scores_ls(x, obs, L):
    """Factor scores of one surface by least squares on its observed points."""
    m = obs
    if m.sum() < NF + 2:
        return np.full(NF, np.nan)
    return np.linalg.lstsq(L[m], x[m], rcond=None)[0]


def fit_model(train: pd.DataFrame) -> dict:
    """Estimate mu_i, scale_i, L, sd_i on a training panel."""
    XL = np.log(train[COLS].astype(float).values)
    obs = ~np.isnan(XL)
    tick = train.ticker.values
    mu = {tk: np.nanmean(XL[tick == tk], axis=0) for tk in TICKERS}
    X = XL - np.vstack([mu[t] for t in tick])
    scale = {tk: np.sqrt(np.nanmean(X[tick == tk] ** 2)) for tk in TICKERS}
    sc = np.array([scale[t] for t in tick])[:, None]
    Z, L, F = smooth_pca(X / sc, obs)
    resid = np.where(obs, (Z - F @ L.T) * sc, np.nan)
    sd = {tk: np.nanstd(resid[tick == tk], axis=0) for tk in TICKERS}
    return dict(mu=mu, scale=scale, L=L, sd=sd)


def apply_model(model: dict, test: pd.DataFrame) -> pd.DataFrame:
    """Residuals, z-scores and factor-implied vols for every (name, time, grid point) of test."""
    XL = np.log(test[COLS].astype(float).values)
    out_r, out_z, out_hat = [], [], []
    for row, tk in zip(XL, test.ticker.values):
        obs = ~np.isnan(row)
        x = (row - model["mu"][tk]) / model["scale"][tk]
        f = scores_ls(x, obs & ~np.isnan(model["mu"][tk]), model["L"])
        fit = model["L"] @ f
        r = np.where(obs, (x - fit) * model["scale"][tk], np.nan)
        out_r.append(r)
        out_z.append(r / model["sd"][tk])
        out_hat.append(np.exp(model["mu"][tk] + model["scale"][tk] * fit))        # factor-implied vol
    base = test[["ticker", "time"]].reset_index(drop=True)
    mk = lambda a, p: pd.DataFrame(np.array(a), columns=[f"{p}{c}" for c in COLS])
    return pd.concat([base, mk(out_r, "r_"), mk(out_z, "z_"), mk(out_hat, "hat_")], axis=1)


def walk_forward(panel: pd.DataFrame | None = None, train_days: int = TRAIN_DAYS) -> pd.DataFrame:
    """Re-estimate the model every day on the previous train_days days; apply to that day."""
    panel = load_panel() if panel is None else panel
    panel = panel.sort_values(["time", "ticker"]).reset_index(drop=True)
    day = pd.to_datetime(panel.time).dt.normalize()
    days = sorted(day.unique())
    res = []
    for i in range(train_days, len(days)):
        train = panel[(day >= days[i - train_days]) & (day < days[i])]
        test = panel[day == days[i]]
        res.append(apply_model(fit_model(train), test))
    return pd.concat(res, ignore_index=True)


def long_format(sig: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, time, grid point) with tau_c, s, residual, z, factor vol."""
    rows = []
    for c in COLS:
        tau = int(c.split("_")[0][1:])
        s = float(c.split("_s")[1])
        rows.append(pd.DataFrame({"ticker": sig.ticker, "time": sig.time, "point": c, "tau_days": tau, "s": s,
                                  "r": sig[f"r_{c}"], "z": sig[f"z_{c}"], "vol_hat": sig[f"hat_{c}"]}))
    return pd.concat(rows, ignore_index=True).dropna(subset=["z"])
