"""
OPRA snapshot -> per-expiry implied-vol slices ready for the spline fit.

Pipeline for one snapshot time t and one expiry T:
  1. tau = (T 16:00 - t) / 365 days  (calendar time, ACT/365)
  2. discount D = exp(-r tau) (r assumed flat), implied forward from put-call parity
     F = median_K [K + (C_mid - P_mid)/D] over the strikes where |C - P| is smallest
     (ATM by parity; works without a spot quote, e.g. VIX options on futures).
     F absorbs dividends and borrow, so no dividend/borrow inputs are needed.
  3. Black-76 implied vols for bid / ask / mid of the OTM option
     (puts for K < F, calls for K >= F), on the forward with discount D.
  4. k = log(K/F),  sigma_ref = ATM mid vol (interpolated at k=0),  s = k/(sigma_ref sqrt(tau))
  5. filters: two-sided quotes, |s| <= s_max, valid IV for bid and ask,
     bid/ask vol spread <= max(max_vol_spread, rel_vol_spread * vol_mid)
     (drops junk wing quotes of illiquid weeklies; relative part for high-vol names).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

YEAR = 365.0 * 24 * 3600


def load_snapshot(path: str, when: str) -> pd.DataFrame:
    df = pd.read_parquet(path).reset_index()
    df["quote_datetime"] = pd.to_datetime(df.quote_datetime)
    df = df[df.quote_datetime == pd.Timestamp(when)].copy()
    df["S"] = 0.5 * (df.underlying_bid + df.underlying_ask)
    df["mid"] = 0.5 * (df.bid + df.ask)
    return df


# ----------------------------------------------------------------------------- Black-76
def black_price(F, K, D, tau, vol, is_call):
    sd = vol * np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * sd ** 2) / sd
    d2 = d1 - sd
    call = D * (F * ndtr(d1) - K * ndtr(d2))
    put = D * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def implied_vol(price, F, K, D, tau, is_call, lo=1e-4, hi=10.0, n_iter=80):
    """Vectorised bisection on Black-76 (monotone in vol -> always converges).
    Returns NaN where price is outside the no-arbitrage range."""
    price, K, is_call = map(np.asarray, (price, K, is_call))
    intrinsic = D * np.where(is_call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = D * np.where(is_call, F, K)
    ok = (price > intrinsic + 1e-12) & (price < upper)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        too_high = black_price(F, K, D, tau, m, is_call) > price
        b = np.where(too_high, m, b)
        a = np.where(too_high, a, m)
    return np.where(ok, 0.5 * (a + b), np.nan)


# ----------------------------------------------------------------------------- forward
def implied_forward(chain: pd.DataFrame, D: float, n_near: int = 6) -> float:
    """Put-call parity C - P = D (F - K)  =>  F = K + (C - P)/D, per strike.
    Take the median over the n_near strikes with the smallest |C - P|, i.e. the
    strikes closest to the forward (tightest, least early-exercise-contaminated
    pairs). D is fixed from the rate assumption: estimating D jointly from
    <2-month options is far too noisy."""
    two_sided = chain[chain.bid > 0]
    piv = two_sided.pivot_table(index="strike", columns="option_type", values="mid").dropna()
    if len(piv) < 2:
        return np.nan
    near = piv.iloc[np.argsort(np.abs((piv["C"] - piv["P"]).values))[:n_near]]
    return float(np.median(near.index.values + (near["C"] - near["P"]).values / D))


# ----------------------------------------------------------------------------- slices
def build_slice(chain: pd.DataFrame, when: pd.Timestamp, s_max: float = 3.75, r: float = 0.04,
                max_vol_spread: float = 0.10, rel_vol_spread: float = 0.0, min_quotes: int = 6) -> dict | None:
    exp = pd.Timestamp(chain.expiration.iloc[0]) + pd.Timedelta(hours=16)
    tau = (exp - when).total_seconds() / YEAR
    S = chain.S.iloc[0]
    D = float(np.exp(-r * tau))
    F = implied_forward(chain, D)
    if not np.isfinite(F) or F <= 0:
        return None

    otm = chain[((chain.option_type == "P") & (chain.strike < F))
                | ((chain.option_type == "C") & (chain.strike >= F))]
    otm = otm[(otm.bid > 0) & (otm.ask > otm.bid)].sort_values("strike")
    K = otm.strike.values
    is_call = (otm.option_type == "C").values
    iv = {c: implied_vol(otm[c].values, F, K, D, tau, is_call) for c in ("bid", "ask", "mid")}

    k = np.log(K / F)
    good = np.isfinite(iv["bid"]) & np.isfinite(iv["ask"]) & np.isfinite(iv["mid"])
    if good.sum() < 6:
        return None
    sigma_ref = float(np.interp(0.0, k[good], iv["mid"][good]))
    s = k / (sigma_ref * np.sqrt(tau))
    spread = iv["ask"] - iv["bid"]
    good &= (np.abs(s) <= s_max) & (spread <= np.maximum(max_vol_spread, rel_vol_spread * iv["mid"]))
    if good.sum() < min_quotes:
        return None
    return dict(
        expiration=chain.expiration.iloc[0], tau=tau, F=F, D=D, S=S, sigma_ref=sigma_ref,
        K=K[good], k=k[good], s=s[good], is_call=is_call[good],
        vol_bid=iv["bid"][good], vol_ask=iv["ask"][good], vol_mid=iv["mid"][good],
        price_bid=otm.bid.values[good], price_ask=otm.ask.values[good],
        weights=1.0 / np.maximum(spread[good], 1e-3),
    )


def build_slices(snap: pd.DataFrame, expiries, s_max: float = 3.75, r: float = 0.04,
                 max_vol_spread: float = 0.10, rel_vol_spread: float = 0.0, min_quotes: int = 6) -> list[dict]:
    when = pd.Timestamp(snap.quote_datetime.iloc[0])
    out = []
    for e in expiries:
        ch = snap[snap.expiration == pd.Timestamp(e)]
        if len(ch):
            sl = build_slice(ch, when, s_max, r, max_vol_spread, rel_vol_spread, min_quotes)
            if sl is not None:
                out.append(sl)
    return sorted(out, key=lambda d: d["tau"])
