"""Strategy variants on the cached walk-forward signal (run backtest_rv.py first)."""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from backtest_rv import backtest, load_panel  # noqa: E402

sig = pd.read_parquet(os.path.join(HERE, "signal.parquet"))
hs = pd.read_csv(os.path.join(HERE, "half_spreads.csv"), index_col=0)
panel = load_panel()
X = ("GME", "VIX")
VARIANTS = {
    "A  baseline: top |z|, all names, flat at close": dict(),
    "B  top |z|, no GME/VIX, flat at close": dict(exclude=X),
    "C  top edge net of cost, all names, flat at close": dict(rank="edge"),
    "D  top edge, all names, hold overnight (≤3d)": dict(rank="edge", overnight=True),
    "E  top edge, no GME/VIX, hold overnight (≤3d)": dict(rank="edge", exclude=X, overnight=True),
    "F  top edge, |z|≥3, no GME/VIX, overnight (≤3d)": dict(rank="edge", exclude=X, overnight=True, z_in=3.0),
}
rows, all_tr = [], {}
for name, kw in VARIANTS.items():
    tr = backtest(sig, panel, hs, **kw)
    all_tr[name] = tr
    d = tr.groupby(pd.to_datetime(tr.t_out).dt.date).resid_net.sum()
    rows.append({"variant": name, "trades": len(tr), "reverted": (tr.reason == "revert").mean(),
                 "hit (gross)": (tr.resid_pnl > 0).mean(), "gross / trade": tr.resid_pnl.mean(),
                 "cost / trade": tr.cost.mean(), "net / trade (factor-hedged)": tr.resid_net.mean(),
                 "net / trade (raw vol)": tr.raw_net.mean(), "total net (factor-hedged)": tr.resid_net.sum(),
                 "winning days": (d > 0).mean(), "median hold (h)": tr.minutes.median() / 60})
res = pd.DataFrame(rows).set_index("variant")
pd.to_pickle(all_tr, os.path.join(HERE, "variant_trades.pkl"))
res.to_csv(os.path.join(HERE, "variants_summary.csv"))
pd.set_option("display.width", 250)
print(res.round(2).to_string())
best = all_tr[list(VARIANTS)[4]]
print("\nvariant E by ticker:\n", best.groupby("ticker")[["resid_pnl", "cost", "resid_net"]].agg(["count", "mean"]).round(2).to_string())
