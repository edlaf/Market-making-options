"""
First look at the relative-value strategy on the 3-factor vol model (read-only use of hw4/).

Walk-forward: model re-estimated each day on the previous 10 days (hw4/rv_signal.walk_forward),
applied out-of-sample to the next day. Grid-level trades (synthetic constant-maturity points):
  enter  : the 10 largest |z| >= Z_IN not already open (z>0: sell vol, z<0: buy vol)
  exit   : |z| <= Z_OUT, or at the close (no overnight risk), or end of test day
  PnL    : vol points per 1-vega position
           residual PnL = -sign(z_in) * (r_exit - r_in) * sigma_in   (factors hedged at no cost)
           raw vol PnL  = -sign(z_in) * (sigma_exit - sigma_in)      (factors not hedged)
  costs  : half bid/ask in vol at entry and at exit, measured on real quotes per name and |s| bucket
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "hw4"))
from market_data import build_slices  # noqa: E402
from rv_signal import COLS, walk_forward  # noqa: E402
from surface_panel import TICKERS, FIT_KW, load_day, load_panel  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
Z_IN, Z_OUT, TOP = 2.0, 0.5, 10
S_BINS = [0, 0.75, 1.5, 10]


def half_spreads() -> pd.DataFrame:
    """Median half bid/ask in vol points per (ticker, |s| bucket), from two sample snapshots per name."""
    rows = []
    for tk in TICKERS:
        for date, hhmm in [("20260915", "12:00"), ("20261001", "12:00")]:
            df = load_day(tk, date)
            when = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:]} {hhmm}")
            snap = df[df.quote_datetime == when]
            days = (snap.expiration.drop_duplicates() + pd.Timedelta(hours=16) - when).dt.total_seconds() / 86400
            exps = snap.expiration.drop_duplicates()[(days >= 7) & (days <= 50)]
            for d in build_slices(snap, exps, **FIT_KW):
                for s, b, a in zip(d["s"], d["vol_bid"], d["vol_ask"]):
                    rows.append((tk, abs(s), 50 * (a - b)))                # half spread, vol points
    hs = pd.DataFrame(rows, columns=["ticker", "abs_s", "half_spread"])
    hs["bucket"] = pd.cut(hs.abs_s, S_BINS, right=False)
    return hs.groupby(["ticker", "bucket"]).half_spread.median().unstack()


def backtest(sig: pd.DataFrame, panel: pd.DataFrame, hs: pd.DataFrame, z_in: float = Z_IN, z_out: float = Z_OUT,
             top: int = TOP, rank: str = "z", exclude=(), overnight: bool = False, max_days: int = 3) -> pd.DataFrame:
    """rank='z': largest |z|; rank='edge': largest expected edge net of round-trip cost (must be > 0).
    overnight=False: flat at every close; True: exit only on reversion or after max_days trading days."""
    vol = panel.set_index(["ticker", "time"])[COLS]
    sig = sig[~sig.ticker.isin(exclude)].sort_values(["time", "ticker"]).reset_index(drop=True)
    sig["day"] = pd.to_datetime(sig.time).dt.normalize()
    days = sorted(sig.day.unique())
    day_idx = {d: i for i, d in enumerate(days)}
    final_t = sig.time.max()
    hs_at = lambda tk, s: hs.loc[tk].iloc[np.searchsorted(S_BINS, abs(s), side="right") - 1]
    trades, open_ = [], {}
    for t, g in sig.groupby("time"):
        g = g.set_index("ticker")
        last_of_day = t == sig.loc[sig.day == pd.Timestamp(t).normalize(), "time"].max()
        force = (last_of_day and not overnight) or t == final_t
        # exits
        for key in list(open_):
            tk, c = key
            if tk not in g.index: continue
            z, r = g.at[tk, f"z_{c}"], g.at[tk, f"r_{c}"]
            s_now = vol.at[(tk, t), c]
            if np.isfinite(z) and np.isfinite(r) and np.isfinite(s_now):     # remember the last observed mark
                open_[key].update(z_last=z, r_last=r, sigma_last=s_now, t_last=t)
            aged = day_idx[pd.Timestamp(t).normalize()] - day_idx[pd.Timestamp(open_[key]["t_in"]).normalize()] >= max_days
            reverted = np.isfinite(z) and abs(z) <= z_out
            if reverted or force or (overnight and aged and last_of_day):     # never exit on an unobserved point
                tr = open_.pop(key)
                tr.update(t_out=tr["t_last"], z_out=tr["z_last"], r_out=tr["r_last"], sigma_out=tr["sigma_last"],
                          reason="revert" if reverted else ("max hold" if aged else "close"))
                trades.append(tr)
        if force or last_of_day:
            continue
        # entries: top |z| not already open
        cand = []
        for tk in g.index:
            for c in COLS:
                z = g.at[tk, f"z_{c}"]
                if np.isfinite(z) and abs(z) >= z_in and (tk, c) not in open_:
                    s = float(c.split("_s")[1])
                    dev = abs(g.at[tk, f"r_{c}"]) * vol.at[(tk, t), c] * 100        # vol points away from the model
                    edge = dev - 2 * hs_at(tk, s)                                   # if it fully reverts, net of costs
                    score = abs(z) if rank == "z" else edge
                    if rank == "edge" and edge <= 0:
                        continue
                    cand.append((score, tk, c, z, edge))
        for _, tk, c, z, edge in sorted(cand, reverse=True)[: max(0, top - len(open_))]:
            s = float(c.split("_s")[1])
            open_[(tk, c)] = dict(ticker=tk, point=c, t_in=t, z_in=z, r_in=g.at[tk, f"r_{c}"],
                                  sigma_in=vol.at[(tk, t), c], half_spread=hs_at(tk, s), edge_in=edge,
                                  z_last=z, r_last=g.at[tk, f"r_{c}"], sigma_last=vol.at[(tk, t), c], t_last=t)
    tr = pd.DataFrame(trades)
    sgn = -np.sign(tr.z_in)
    tr["resid_pnl"] = sgn * (tr.r_out - tr.r_in) * tr.sigma_in * 100          # vol points
    tr["raw_pnl"] = sgn * (tr.sigma_out - tr.sigma_in) * 100
    tr["cost"] = 2 * tr.half_spread
    tr["resid_net"] = tr.resid_pnl - tr.cost
    tr["raw_net"] = tr.raw_pnl - tr.cost
    tr["minutes"] = (pd.to_datetime(tr.t_out) - pd.to_datetime(tr.t_in)).dt.total_seconds() / 60
    return tr


if __name__ == "__main__":
    panel = load_panel()
    print("walk-forward signal ...", flush=True)
    sig = walk_forward(panel)
    sig.to_parquet(os.path.join(OUT, "signal.parquet"))
    print("half spreads ...", flush=True)
    hs = half_spreads()
    hs.to_csv(os.path.join(OUT, "half_spreads.csv"))
    tr = backtest(sig, panel, hs)
    tr.to_parquet(os.path.join(OUT, "trades.parquet"))
    print(hs.round(2))
    print(f"\n{len(tr)} trades over {sig.time.nunique()} snapshots ({pd.to_datetime(sig.time).dt.normalize().nunique()} test days)")
