"""Study 216: Treasury ETFs in the last trading days of the month.

Question: bond index funds must extend duration at the month-end close whatever the price (Hartley and Schwarz 2019; NY
Fed 2024). Does holding IEF or TLT only over the last K trading days of each month beat T-bills after costs?
Data: Yahoo adjusted daily closes (total return) for IEF, TLT, SHY and the 13-week T-bill yield ^IRX, 2002-08 onward,
cached in data/local/etf_long/tsy_daily.parquet.
Design: buy at the close of the (K+1)th-last trading day of the month, sell at the last close (K daily returns),
K in {3, 4, 5}, ETF in {IEF, TLT}. Return per trade is in excess of the T-bill yield over the same days.
Cost 3 bp round trip (1.5 bp per side: 1 cent spread on a $95 ETF plus slippage).
Protocol (pre-registered 2026-12-19): choose ETF and K on 2003-2015 by the t-statistic of the net excess return per
trade, write results/study216_frozen.json, score 2016-01..2026-11 once. Pass: net excess per trade at least 3x the cost
(9 bp), t > 2, positive in at least 7 of the 11 years. Also reported: the same days' return on all other days (is the
month end special?), by sub-period, and dollars a year on $10,000.
    python src/study216_treasury_month_end.py fetch | discover | confirm
Output: results/study216_treasury_month_end.csv, results/study216_frozen.json, results/study216_trades.csv
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from core import RES

FN = os.path.join(os.path.dirname(__file__), "..", "data", "local", "etf_long", "tsy_daily.parquet")
FROZEN = os.path.join(RES, "study216_frozen.json")
COST = 3.0


def fetch():
    import yfinance as yf
    d = yf.download(["IEF", "TLT", "SHY", "^IRX"], start="2002-07-01", auto_adjust=True, progress=False)["Close"]
    os.makedirs(os.path.dirname(FN), exist_ok=True)
    d.to_parquet(FN)
    print(d.dropna().iloc[[0, -1]])


def trades(etf, K):
    d = pd.read_parquet(FN).dropna(subset=[etf])
    r = d[etf].pct_change()
    tb = (d["^IRX"].ffill() / 100 / 252).shift(1)          # yesterday's bill yield earned today
    ex = (r - tb) * 1e4
    m = d.index.to_period("M")
    pos = pd.Series(np.arange(len(d)), index=d.index)
    from_end = pos.groupby(m).transform("max") - pos        # 0 = last trading day of the month
    win = from_end < K
    last = d.index[-1].to_period("M")
    ok = m != last                                           # the running month is incomplete
    t = ex[win & ok].groupby(m[win & ok]).sum()
    other = ex[~win & ok]
    return t, other


def stat(x):
    x = x.dropna()
    return dict(n=len(x), mean_bp=x.mean(), t=x.mean() / x.std() * np.sqrt(len(x)), pos=float((x > 0).mean()))


def discover():
    rows = []
    for etf in ["IEF", "TLT"]:
        for K in [3, 4, 5]:
            t, other = trades(etf, K)
            a = t[(t.index.year >= 2003) & (t.index.year <= 2015)] - COST
            o = other[(other.index.year >= 2003) & (other.index.year <= 2015)]
            rows.append(dict(tag="choice_2003_2015", etf=etf, K=K, **{f"net_{k}": v for k, v in stat(a).items()},
                             other_days_bp_per_day=o.mean(), window_bp_per_day=(a.mean() + COST) / K))
    g = pd.DataFrame(rows)
    b = g.sort_values("net_t", ascending=False).iloc[0]
    json.dump(dict(etf=b.etf, K=int(b.K), choice_net_t=float(b.net_t), frozen_on="2026-12-19",
                   pass_rule="2016-01..2026-11: net excess per trade >= 9 bp, t > 2, positive in >= 7 of 11 years"),
              open(FROZEN, "w"), indent=1)
    g.to_csv(os.path.join(RES, "study216_treasury_month_end.csv"), index=False)
    print(g.round(2).to_string(index=False)); print(open(FROZEN).read())


def confirm():
    fz = json.load(open(FROZEN))
    t, other = trades(fz["etf"], fz["K"])
    a = t[t.index.year >= 2016] - COST
    o = other[other.index.year >= 2016]
    rows = [dict(tag="confirm_2016_2026", etf=fz["etf"], K=fz["K"], **{f"net_{k}": v for k, v in stat(a).items()},
                 other_days_bp_per_day=o.mean(), window_bp_per_day=(a.mean() + COST) / fz["K"])]
    for lab, lo, hi in [("confirm_2016_2020", 2016, 2020), ("confirm_2021_2026", 2021, 2026)]:
        s = a[(a.index.year >= lo) & (a.index.year <= hi)]
        rows.append(dict(tag=lab, etf=fz["etf"], K=fz["K"], **{f"net_{k}": v for k, v in stat(s).items()}))
    yr = a.groupby(a.index.year).sum()
    for y, v in yr.items():
        rows.append(dict(tag=f"year_{y}", etf=fz["etf"], K=fz["K"], net_n=int((a.index.year == y).sum()), net_mean_bp=v))
    for etf in ["IEF", "TLT"]:                               # information only
        for K in [3, 4, 5]:
            tt, _ = trades(etf, K)
            s = tt[tt.index.year >= 2016] - COST
            rows.append(dict(tag="confirm_other_settings", etf=etf, K=K, **{f"net_{k}": v for k, v in stat(s).items()}))
    c = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(RES, "study216_treasury_month_end.csv"))
    pd.concat([old[old.tag.str.startswith("choice")], c]).to_csv(os.path.join(RES, "study216_treasury_month_end.csv"), index=False)
    a.rename("net_excess_bp").to_csv(os.path.join(RES, "study216_trades.csv"))
    print(c.round(2).to_string(index=False))
    print("years positive:", int((yr > 0).sum()), "of", len(yr), "| dollars a year on $10,000:", round(yr.mean() / 1e4 * 1e4, 0))


if __name__ == "__main__":
    {"fetch": fetch, "discover": discover, "confirm": confirm}[sys.argv[1]]()
