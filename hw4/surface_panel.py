"""
Panel of fitted vol surfaces: every ticker, every N minutes, projected on a common grid.

For each (ticker, snapshot):
  1. build_slices (market_data) for expiries with MIN_DAYS <= tau <= MAX_DAYS
  2. sequential calendar fit (vol_surface.fit_surface, lam_j = lam0 sqrt(tau_j/tau_1))
  3. project on a fixed grid  (s, tau_c):  s in S_GRID (sns), tau_c in TAU_GRID (constant maturities)
       sigma_ATM(tau_c): ATM total variance interpolated linearly in tau between the
                         two bracketing expiries
       k = s * sigma_ATM(tau_c) * sqrt(tau_c)
       w(k, tau_c)     : linear in tau between the bracketing expiries at that fixed k
                         (preserves w non-decreasing in tau -> no calendar arbitrage)
       sigma = sqrt(w / tau_c)
     -> a 45-vector of implied vols, comparable across time and across tickers.

Data files are discovered automatically in every <YYYYMM>/ folder next to hw4/.
Results are cached per ticker-day in hw4/cache/fits/<T>_<date>.parquet (slice
parameters) and hw4/cache/grid/<T>_<date>.parquet (gridded surfaces): adding new
days only fits the new days.

Run:  python hw4/surface_panel.py                 (fit every ticker-day not yet cached, in parallel)
      python hw4/surface_panel.py --force         (refit everything)
      python hw4/surface_panel.py --reproject     (rebuild the grids from cached fits)
"""
from __future__ import annotations

import os
import sys
import time
import glob
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from market_data import build_slices  # noqa: E402
from vol_surface import SliceFit, fit_surface  # noqa: E402

ROOT_DIR = os.path.join(HERE, "..")                                 # data folders: <YYYYMM>/<TICKER>_<YYYYMMDD>.parquet
CACHE = os.path.join(HERE, "cache")
FIT_DIR, GRID_DIR = os.path.join(CACHE, "fits"), os.path.join(CACHE, "grid")

TICKERS = ["NVDA", "TSLA", "NFLX", "GME", "SPY", "QQQ", "SPX", "VIX"]
ROOTS = {"SPX": ["SPXW"], "GME": ["GME"], "VIX": ["VIX", "VIXW"]}   # drop AM-settled SPX, adjusted GME1

S_GRID = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
TAU_GRID = np.array([10, 15, 21, 30, 45]) / 365.0
MIN_DAYS, MAX_DAYS = 2.0, 65.0
FREQ = "5min"
FIRST, LAST = "09:45", "15:55"
LAM0, MU = 1e3, 1e-3
FIT_KW = dict(s_max=3.75, r=0.04, max_vol_spread=0.10, rel_vol_spread=0.25)


def grid_columns() -> list[str]:
    return [f"T{int(round(t * 365))}_s{s:+.1f}" for t in TAU_GRID for s in S_GRID]


# ----------------------------------------------------------------------------- projection
def project(fits: list[SliceFit]) -> np.ndarray:
    """Fitted slices -> sigma on the (TAU_GRID x S_GRID) grid.
    NaN where tau_c is not bracketed by two fitted expiries, and NaN where k is not
    inside the quoted strikes of BOTH bracketing expiries (no extrapolation, no edge:
    e.g. VIX quotes almost no puts, so its s = -2 point would be pure extrapolation)."""
    taus = np.array([f.tau for f in fits])
    w_atm = np.array([f.total_var_k([0.0])[0] for f in fits])
    out = np.full((len(TAU_GRID), len(S_GRID)), np.nan)
    for i, tc in enumerate(TAU_GRID):
        j = np.searchsorted(taus, tc)
        if j == 0 or j == len(taus):
            continue
        a, b = fits[j - 1], fits[j]
        x = (tc - a.tau) / (b.tau - a.tau)
        sig_atm = np.sqrt(((1 - x) * w_atm[j - 1] + x * w_atm[j]) / tc)
        k = S_GRID * sig_atm * np.sqrt(tc)
        w = (1 - x) * a.total_var_k(k) + x * b.total_var_k(k)
        quoted = (k >= max(a.k_range[0], b.k_range[0])) & (k <= min(a.k_range[1], b.k_range[1]))
        out[i] = np.where(quoted & (w > 0), np.sqrt(np.maximum(w, 1e-12) / tc), np.nan)
    return out


# ----------------------------------------------------------------------------- data discovery
def data_files() -> dict:
    """{(ticker, 'YYYYMMDD'): path} for every OPRA file found in any <YYYYMM>/ folder."""
    out = {}
    for path in glob.glob(os.path.join(ROOT_DIR, "[0-9]" * 6, "*.parquet")):
        m = re.match(r"([A-Z0-9]+)_(\d{8})\.parquet$", os.path.basename(path))
        if m and m.group(1) in TICKERS:
            out[(m.group(1), m.group(2))] = path
    return out


def cache_path(kind: str, ticker: str, date: str) -> str:
    return os.path.join(FIT_DIR if kind == "fits" else GRID_DIR, f"{ticker}_{date}.parquet")


# ----------------------------------------------------------------------------- one ticker-day
def load_day(ticker: str, date: str, path: str | None = None) -> pd.DataFrame:
    path = path or data_files()[(ticker, date)]
    df = pd.read_parquet(path).reset_index()
    if ticker in ROOTS:
        df = df[df.root.isin(ROOTS[ticker])]
    df["quote_datetime"] = pd.to_datetime(df.quote_datetime)
    df["S"] = 0.5 * (df.underlying_bid + df.underlying_ask)
    df["mid"] = 0.5 * (df.bid + df.ask)
    return df


def fit_snapshot(snap: pd.DataFrame):
    when = snap.quote_datetime.iloc[0]
    days = (snap.expiration.drop_duplicates() + pd.Timedelta(hours=16) - when).dt.total_seconds() / 86400
    exps = snap.expiration.drop_duplicates()[(days >= MIN_DAYS) & (days <= MAX_DAYS)].sort_values()
    slices = build_slices(snap, exps, **FIT_KW)
    if len(slices) < 2:
        return slices, []
    return slices, fit_surface(slices, lam=LAM0, smooth=MU, growing=True)


def run_day(job: tuple) -> str:
    """Fit every FREQ snapshot of one (ticker, date) and cache fits + grid."""
    ticker, date, path = job
    t0 = time.time()
    fit_rows, grid_rows = [], []
    df = load_day(ticker, date, path)
    day = pd.Timestamp(date)
    times = pd.date_range(day + pd.Timedelta(FIRST + ":00"), day + pd.Timedelta(LAST + ":00"), freq=FREQ)
    df = df[df.quote_datetime.isin(times)]
    for when, snap in df.groupby("quote_datetime"):
        try:
            slices, fits = fit_snapshot(snap)
        except Exception as e:                          # keep going, log the failure
            print(f"[{ticker}] {when} fit failed: {e}", flush=True)
            continue
        if not fits:
            continue
        for f, d in zip(fits, slices):
            v = f.vol(d["s"])
            fit_rows.append(dict(
                ticker=ticker, time=when, expiration=d["expiration"], tau=f.tau, F=d["F"], S=d["S"],
                sigma_ref=f.sigma_ref, atm_vol=f.atm_vol, k_lo=f.k_range[0], k_hi=f.k_range[1],
                n_quotes=len(d["s"]), in_bidask=float(np.mean((v >= d["vol_bid"]) & (v <= d["vol_ask"]))),
                rmse_volpts=float(100 * np.sqrt(np.mean((v - d["vol_mid"]) ** 2))),
                beta=list(map(float, f.beta)),
            ))
        grid_rows.append(dict(ticker=ticker, time=when, S=slices[0]["S"], F_near=slices[0]["F"],
                              **dict(zip(grid_columns(), project(fits).ravel()))))
    os.makedirs(FIT_DIR, exist_ok=True); os.makedirs(GRID_DIR, exist_ok=True)
    pd.DataFrame(fit_rows).to_parquet(cache_path("fits", ticker, date))
    pd.DataFrame(grid_rows).to_parquet(cache_path("grid", ticker, date))
    return f"{ticker} {date}: {len(grid_rows)} snapshots, {len(fit_rows)} slices, {time.time() - t0:.0f}s"


def reproject_day(job: tuple) -> str:
    """Rebuild a grid cache file from the cached slice fits (no refit)."""
    ticker, date, _ = job
    fd = pd.read_parquet(cache_path("fits", ticker, date))
    rows = []
    for when, g in fd.groupby("time"):
        g = g.sort_values("tau")
        fits = [SliceFit(tau=r.tau, sigma_ref=r.sigma_ref, beta=np.asarray(r.beta), k_range=(r.k_lo, r.k_hi))
                for r in g.itertuples()]
        rows.append(dict(ticker=ticker, time=when, S=g.S.iloc[0], F_near=g.F.iloc[0],
                         **dict(zip(grid_columns(), project(fits).ravel()))))
    pd.DataFrame(rows).to_parquet(cache_path("grid", ticker, date))
    return f"{ticker} {date}: reprojected {len(rows)} snapshots"


def _load_all(directory: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_panel() -> pd.DataFrame:
    """All cached gridded surfaces, one row per (ticker, time)."""
    return _load_all(GRID_DIR)


def load_fits() -> pd.DataFrame:
    return _load_all(FIT_DIR)


if __name__ == "__main__":
    # python surface_panel.py [--reproject] [--force] [TICKER ...]
    args = sys.argv[1:]
    reproj, force = "--reproject" in args, "--force" in args
    names = [a for a in args if not a.startswith("--")] or TICKERS
    files = data_files()
    jobs = [(tk, d, p) for (tk, d), p in sorted(files.items()) if tk in names]
    if reproj:
        jobs = [j for j in jobs if os.path.exists(cache_path("fits", j[0], j[1]))]
    elif not force:                                                   # only new ticker-days
        jobs = [j for j in jobs if not os.path.exists(cache_path("grid", j[0], j[1]))]
    print(f"{len(jobs)} ticker-days to process", flush=True)
    # one BLAS/solver thread per worker: workers are spawned fresh and inherit this env,
    # otherwise 10 processes x ~30 threads thrash the CPU
    for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"]:
        os.environ[v] = "1"
    jobs.sort(key=lambda j: -os.path.getsize(j[2]))                  # big files first
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for msg in ex.map(reproject_day if reproj else run_day, jobs):
            print(msg, flush=True)
