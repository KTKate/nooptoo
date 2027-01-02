"""Study 222: measured execution cost at Alpaca from its SEC Rule 605 reports, against the project's cost model.

Question
--------
What does a small market order or marketable limit order at Alpaca cost per side, measured from Alpaca's own
Rule 605 execution-quality files, and how does that compare with the cost model of the 221 earlier studies
(core.exec_cost_bps: quoted half-spread from core.half_spread_model + 2.0 bp slippage + 0.3 bp fees per
marketable side; 0.3 + 1.0 bp + 0.1 x the 15:45 half-spread per auction side; many studies add 2.5 bp per side)?
Which rejections depended on the cost model? This is a measurement, not a strategy test. No verdict is changed.

Data
----
* Alpaca Securities LLC Rule 605 monthly files, 2026-08 .. 2026-11 (all that exist on 2027-01-02; 2026-07 and
  2026-12 return HTTP 403), https://files.alpaca.markets/disclosures/library/SEC+Rule+605/<ID><YYYYMM>.zip with
  ID = APCA ("Agency Flow" on Alpaca's disclosure page; FINRA lists APCA as a broker-dealer reporter; 69.0 million
  covered orders in the four months; 99.8% of executed market-order shares are executed at another venue) and
  ID = ALPO ("Fractional Executions": 12.7 million orders of about 0.5-1.5 shares, all executed by Alpaca itself).
  A whole-share order from an API account is in APCA. Each zip holds the detailed pipe-delimited report
  (Rule 605(a)(1)), the summary CSV and its PDF (Rule 605(a)(2)). Cached in data/local/r605/.
* Definitions: SEC Release 34-99679 (2024-03-06), amended 17 CFR 242.600(b) and 242.605(a); field order, codes
  and formats from the Rule 605 NMS Plan as approved in Release 34-103939 (2025-09-10), Exhibit A. Compliance
  date 2026-08-01 (Release 34-104147).
* Project panel (core.load_panel) for the model's quoted half-spread per stock and day.
* A read-only NBBO sample (Alpaca SIP quotes endpoint, method of src/cost_calib.py): 239 symbols, 30 per file
  spread band drawn with probability proportional to their market orders, one random day per month (2026-08-18,
  09-14, 10-20, 11-13), seven times of day: the median quoted half-spread of that minute. 5,612 observations.
* Result CSVs of the earlier studies in results/ for the re-scoring. No earlier file is changed.

Definitions used (the rule sentences are quoted in the study report)
-------------------------------------------------------------------
* Effective spread (AvgEffctvSprd, dollars): share-weighted average of 2 x (execution price - NBBO midpoint at
  the time of order receipt) for buys, 2 x (midpoint - price) for sells. Cost per side in bp of the midpoint
  = AvgEffctvSprd / 2 / ExctdOrderMidPtAvg x 1e4. Can be negative.
* Quoted spread (ExctdOrderAvgQuotSprd): share-weighted average of NBO - NBB at the time of order receipt.
* AvgEFQPct = average effective spread / average quoted spread (a fraction, 0.40 = 40%).
* Realized spread at 50 ms, 1 s, 15 s, 1 min, 5 min: 2 x (execution price - midpoint at that interval after the
  execution) for buys, mirrored for sells. Half of it is the customer's cost against the later midpoint; a
  negative value means the customer is ahead of the later midpoint. Effective - realized = the move of the
  midpoint in the order's direction after the trade.
* Price improvement: execution at a price better than the NBBO at receipt (buy below the offer). In every row
  quoted/2 - (PI shares x PI amount - outside-quote shares x outside amount) / executed shares = effective/2
  (checked to 1e-6 dollars), so "price improvement" and "effective below quoted" are the same thing.
* There is no field for shares executed at the midpoint or better and no time-of-day split. The fields for
  improvement against the best displayed odd-lot price are zero in the 2026-08..10 files and filled only in 11.
* Order size: 8 notional bands (<$250, $250-<$1,000, $1,000-<$5,000, ... , $200,000+), each split into less
  than one share (FRACT), odd lot (ODD) and round lot or more (ROUND).
* Order types: MXXNN market, LYNNN marketable limit, LYNYN marketable immediate-or-cancel, LNYNN
  midpoint-or-better limit, LNYYN the same as IOC, LNNNN executable non-marketable limit (buy limit at or above
  the national best bid but below the midpoint; an order priced below the bid enters the report only when the
  bid falls to it), LNNYN the same as IOC, MXXNY / LYNNY / LNNNY triggered stop orders.
* Covered orders only: received in regular hours (09:30-16:00) after the primary market's first firm quote and
  executed in regular hours (plus non-marketable limits received earlier and executed in regular hours).
  Excluded: market-on-open, market-on-close, limit-on-open/close, all-or-none, not-held, non-regular settlement,
  and market orders queued before the open.

Weights
-------
nw: ratio of share-weighted dollar sums (the SEC summary-report method) = notional-weighted mean of the bp cost.
sw: executed-share-weighted mean of each row's bp cost (low-priced stocks dominate).
ow: order-count-weighted mean of each row's bp cost.
med: unweighted median over rows (symbol x lot x size x month).
A cell is marked thin with fewer than 1,000 orders or fewer than 30 symbols.

Results (2026-08..11; bp per side of the midpoint at order receipt)
-------------------------------------------------------------------
1. Whole-share market orders of $250 to under $5,000 in stocks at $5 or more (8.8 million orders): the effective
   half-spread is 0.39-0.49 of the quoted half-spread in every spread band (quoted -> paid, nw): 0.66 -> 0.31,
   1.49 -> 0.62, 3.20 -> 1.38, 6.93 -> 2.98, 13.8 -> 5.46, 28.8 -> 12.3, 64.7 -> 27.0, 175.7 -> 86.0. By month
   0.37, 0.40, 0.48, 0.48. Below $5 the ratio is 0.58-0.69. 94-96% of shares get price improvement, 3-5% fill
   at the quote, 0.2-1.7% outside it; over 99.8% of shares execute within one second. Marketable limit orders
   pay 0.30-0.52 of the quoted half-spread, marketable IOC orders 0.74-0.80 (48,000 orders, thin), fractional
   orders (ALPO) 0.34-0.39. Across symbol rows with 50+ orders the ratio has median 0.38, quartiles 0.32-0.47.
   The first look's figures (2.9 -> 1.0 etc.) were full spreads; the cost per side is half of them.
2. Against the model on the same symbol-months: for the 500 most traded stocks the model's half-spread is
   2.14 (15:45), 2.84 (12:00), 9.39 (09:35) and its charge 4.44 / 5.14 / 11.69; the file's quoted half-spread
   is 3.42 and the effective half-spread 1.28 (1.38 with 0.1 bp of fees). ADV $20M+ outside the top 500: charge
   7.57 / 9.01 / 23.91, quoted 7.48, paid 3.09. ADV $5-20M: 13.8 / 18.4 / 59.9, quoted 20.4, paid 8.80.
   ADV $1-5M: 36.0 / 49.5 / 147.9, quoted 43.3, paid 19.3.
3. Time of day (quote sample, order-weighted): for the 500 most traded stocks the actual quoted half-spread is
   9.2 bp at 09:31, 6.5 at 09:35, 3.5 at 10:30, 2.7 at 12:00, 2.2 at 15:30, 2.0 at 15:45; the model says 13.1,
   10.2, 6.3, 3.1, 2.35, 2.3. The file's all-day quoted half-spread equals the 10:30 level. Over all sampled
   symbols the model is within 3% from 12:00 on and 17-35% too high from 09:31 to 10:30.
   Gap at 15:45, top 500: charge 4.61 against 0.83 (0.37 x 1.98 + 0.1): 0.33 from the model's quoted spread,
   1.25 from price improvement, 2.0 from the slippage term, 0.2 from fees. At 09:35: 12.50 against 2.47:
   3.73 + 4.10 + 2.0 + 0.2. The 09:35 figure assumes the all-day effective/quoted ratio holds at the open,
   which Rule 605 cannot show.
4. Non-marketable limit orders, $250-5k whole shares (27.4 million): 27% of shares executed and 23% of orders
   with any fill, although for 93% of the order shares the market traded at a price that could have filled the
   order while it was in force. Filled orders are 3.7 bp ahead of the midpoint 50 ms after the fill, 1.8 bp
   after 15 s, 0.8 bp after a minute and 0.3 bp behind it after 5 minutes (quoted half-spread 9.8 bp): the
   midpoint moves against the order by about the spread it earned. Midpoint-or-better limits: 67% executed,
   paying 0.31 of the quoted half-spread.
5. Fees (Alpaca fee schedule read 2027-01-02): SEC fee 0.206 bp of sales, FINRA TAF $0, CAT $0.000003 a share,
   each summed per day and rounded up to a cent: about 0.1 bp a side, against 0.3 in the model.
6. Re-scoring (results/study222_rescore.csv; measured marketable side = 0.43 x quoted half-spread at the order's
   time + 0.1 bp, auction sides as each study charged them): 18 studies with a marketable side were re-scored.
   No rejection is reversed. In 13 of them at least one period changes sign or crosses t = 2, but in none does
   a rejected rule meet its own condition in every period. Two existing leads rise above t = 2 in both periods
   in variants with a marketable entry and were set aside for other reasons: study 62's short of premarket
   gap-ups above 10% (borrow, squeezes) and study 64's top day gainers held overnight (weaker than the blend).
   Study 0's statement that a daily round trip costs more than the overnight edge of SPY no longer holds at the
   measured cost (SPY +3.6 bp a night net, t 1.76 over 2020-01..2026-09; IWM +6.5, t 2.54), but overnight-only
   SPY and QQQ still earn less than buy and hold. Study 201 stays negative in 2024 and 2025 because its
   closing-auction side alone is charged 4.3 bp. 20 further studies whose costs were charged on auction orders
   on both sides or on trades outside regular hours cannot be re-scored: Rule 605 excludes those orders.

Limits
------
Four months; all Alpaca customers and all times of day (no time-of-day split exists in Rule 605); market orders
sent before the primary market's first quote and queued pre-open orders are excluded; a systematic account may
get less improvement than the average customer (Schwarz, Barber, Huang, Jorion and Odean, Journal of Finance
2025: round-trip cost of identical orders ranged from 0.07% to 0.46% across six accounts at five brokers,
Alpaca not among them); buys and sells, and short sales, are not separated; the re-scored t-statistics are
approximations except where the daily series was available (studies 0, 201, 202).

Run
---
    python src/study222_rule605_costs.py fetch     # download + parse the 605 files
    python src/study222_rule605_costs.py quotes    # NBBO sample (about 45 minutes at 150 requests a minute)
    python src/study222_rule605_costs.py tables    # results/study222_cost_table.csv, study222_limit_orders.csv
    python src/study222_rule605_costs.py model     # results/study222_model_vs_measured.csv
    python src/study222_rule605_costs.py rescore   # results/study222_rescore.csv
"""
import io
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "data", "local", "r605")
UA = "nooptoo-research/1.0 (stock research script)"
URL = "https://files.alpaca.markets/disclosures/library/SEC+Rule+605/{}{}.zip"
SERIES = ["APCA", "ALPO"]
MONTHS = ["202607", "202608", "202609", "202610", "202611", "202612"]

OT = {"MXXNN": "market", "LYNNN": "marketable limit", "LYNYN": "marketable IOC", "LNYNN": "midpoint-or-better limit",
      "LNYYN": "midpoint-or-better IOC", "LNNNN": "non-marketable limit", "LNNYN": "non-marketable IOC",
      "MXXNY": "stop market", "LYNNY": "stop marketable limit", "LNNNY": "stop non-marketable limit"}
SIZE = {0: "<$250", 250: "$250-1k", 1000: "$1k-5k", 5000: "$5k-10k", 10000: "$10k-20k", 20000: "$20k-50k",
        50000: "$50k-200k", 200000: "$200k+"}
HS_EDGES = [0, 1, 2, 5, 10, 20, 50, 100, np.inf]
HS_LABELS = ["<1", "1-2", "2-5", "5-10", "10-20", "20-50", "50-100", "100+"]
PX_EDGES = [0, 1, 5, 20, 100, 250, np.inf]
PX_LABELS = ["<$1", "$1-5", "$5-20", "$20-100", "$100-250", "$250+"]
RS = [("50ms", "AvgRealSprd50millisec"), ("1s", "AvgRealSprd1sec"), ("15s", "AvgRealSprd15sec"),
      ("1m", "AvgRealSprd1min"), ("5m", "AvgRealSprd5min")]
THIN_ORDERS, THIN_SYMS = 1000, 30


# ------------------------------------------------------------------------------------------------ fetch
def fetch():
    """Download every monthly zip of both series; a 403/404 means the month is not published."""
    import requests
    os.makedirs(os.path.join(CACHE, "zips"), exist_ok=True)
    for s in SERIES:
        for m in MONTHS:
            fn = os.path.join(CACHE, "zips", f"{s}{m}.zip")
            if os.path.exists(fn):
                continue
            r = requests.get(URL.format(s, m), headers={"User-Agent": UA}, timeout=120)
            print(s, m, r.status_code, len(r.content))
            if r.status_code == 200 and r.content[:2] == b"PK":
                open(fn, "wb").write(r.content)
            time.sleep(1)
    frames, summ = [], []
    for fn in sorted(os.listdir(os.path.join(CACHE, "zips"))):
        z = zipfile.ZipFile(os.path.join(CACHE, "zips", fn))
        for i in z.infolist():
            data = z.read(i)
            if i.filename.lower().endswith(".zip"):          # the detail file is zipped again from 2026-09
                zz = zipfile.ZipFile(io.BytesIO(data))
                data, name = zz.read(zz.infolist()[0]), zz.infolist()[0].filename
            else:
                name = i.filename
            if name.lower().endswith(".txt"):
                frames.append(pd.read_csv(io.BytesIO(data), sep="|", keep_default_na=False, na_values=[""],
                                          dtype={"Symbol": str, "OrderType": str, "LotSizeFlag": str}))
            elif name.lower().endswith(".csv"):
                summ.append(pd.read_csv(io.BytesIO(data)))
    d = pd.concat(frames, ignore_index=True)
    d.to_parquet(os.path.join(CACHE, "all605.parquet"), index=False)
    pd.concat(summ, ignore_index=True).to_csv(os.path.join(CACHE, "summary605.csv"), index=False)
    print(d.groupby(["RprtEntityCd", "RptDate"]).agg(rows=("Symbol", "size"), symbols=("Symbol", "nunique"),
                                                     orders=("CvrdOrderCnt", "sum")))
    return d


def load():
    fn = os.path.join(CACHE, "all605.parquet")
    d = pd.read_parquet(fn) if os.path.exists(fn) else fetch()
    d["exq"] = d.CvrdOrderExctdQty.fillna(0) + d.CvrdOrderExctdAwayQty.fillna(0)
    d["mid"] = d.ExctdOrderMidPtAvg
    d["q_hs"] = d.ExctdOrderAvgQuotSprd / 2 / d.mid * 1e4           # quoted half-spread, bp of the midpoint
    d["e_hs"] = d.AvgEffctvSprd / 2 / d.mid * 1e4                   # effective half-spread = cost per side
    for k, c in RS:
        d["rs_" + k] = d[c] / 2 / d.mid * 1e4                       # realized half-spread, bp
    d["hs_band"] = pd.cut(d.q_hs, HS_EDGES, labels=HS_LABELS, right=False).astype(object)
    d["px_band"] = pd.cut(d.mid, PX_EDGES, labels=PX_LABELS, right=False).astype(object)
    d["size_band"] = d.OrderSize.map(SIZE)
    d["month"] = d.RptDate.astype(str)
    d["price5"] = np.where(d.mid >= 5, "price>=$5", "price<$5")
    # share-weighted time from receipt to execution (ms) over the three price groups
    q = [d.ExctdPIOrdersQty.fillna(0), d.ExctdOrderAtQuotQty.fillna(0), d.ExctdOrderOutQuotQty.fillna(0)]
    t = [d.ExctdPIOrdWghtdAvgTime.fillna(0), d.ExctdAtQuotOrdWghtdAvgTime.fillna(0),
         d.ExctdOutQuotOrdWghtdAvgTime.fillna(0)]
    d["t_ms"] = (q[0] * t[0] + q[1] * t[1] + q[2] * t[2]) / (q[0] + q[1] + q[2]).replace(0, np.nan)
    d["lt1s"] = d[["CvrdOrderQtyto100microsec", "CvrdOrderQtyto1millisec", "CvrdOrderQtyto10millisec",
                   "CvrdOrderQtyto1sec"]].fillna(0).sum(axis=1)
    return d


def wmean(x, w):
    ok = x.notna() & w.notna() & (w > 0)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() and w[ok].sum() > 0 else np.nan


def wmedian(x, w):
    ok = x.notna() & (w > 0)
    if not ok.any():
        return np.nan
    x, w = x[ok].values, w[ok].values
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def cell(x):
    """Statistics of one group of rows of marketable orders."""
    x = x[(x.exq > 0) & x.mid.notna() & (x.mid > 0)]
    w, n = x.exq, x.CvrdOrderCnt
    dol = (w * x.mid).sum()
    out = dict(rows=len(x), symbols=x.Symbol.nunique(), orders=int(n.sum()),
               avg_order_usd=x.CvrdOrderSize.sum() / max(n.sum(), 1), exec_notional_musd=dol / 1e6,
               avg_mid=dol / w.sum() if w.sum() else np.nan,
               quoted_hs_nw=(w * x.ExctdOrderAvgQuotSprd).sum() / 2 / dol * 1e4 if dol else np.nan,
               cost_nw=(w * x.AvgEffctvSprd).sum() / 2 / dol * 1e4 if dol else np.nan)
    out["efq_nw"] = out["cost_nw"] / out["quoted_hs_nw"] if out["quoted_hs_nw"] else np.nan
    out.update(quoted_hs_sw=wmean(x.q_hs, w), cost_sw=wmean(x.e_hs, w),
               quoted_hs_ow=wmean(x.q_hs, n), cost_ow=wmean(x.e_hs, n),
               quoted_hs_med=x.q_hs.median(), cost_med=x.e_hs.median(), efq_med=x.AvgEFQPct.median(),
               efq_ow_median=wmedian(x.AvgEFQPct, n),
               pi_share=x.ExctdPIOrdersQty.sum() / w.sum(), at_quote_share=x.ExctdOrderAtQuotQty.sum() / w.sum(),
               outside_share=x.ExctdOrderOutQuotQty.sum() / w.sum(),
               pi_vs_best_displayed_share=x.ExctdPIOrderRltvBestPrQty.sum() / w.sum(),
               rows_cost_le0_share=w[x.AvgEffctvSprd <= 0].sum() / w.sum(),
               time_ms_sw=wmean(x.t_ms, w), exec_lt_1s=x.lt1s.sum() / w.sum(),
               exec_ge_30s=(x.CvrdOrderQtyto5min.fillna(0) + x.CvrdOrderQtyOthr.fillna(0)).sum() / w.sum(),
               fill_share=w.sum() / x.CvrdOrderQty.sum())
    for k, c in RS:
        out[f"real_{k}_nw"] = (w * x[c]).sum() / 2 / dol * 1e4 if dol else np.nan
    out["real_5m_ow"] = wmean(x.rs_5m, n)
    out["thin"] = int(out["orders"] < THIN_ORDERS or out["symbols"] < THIN_SYMS)
    return out


def tables():
    d = load()
    rows = []

    def add(x, series, otype, pop, cut, band):
        r = dict(series=series, order_type=OT[otype], population=pop, cut=cut, band=band)
        r.update(cell(x))
        rows.append(r)

    for series in SERIES:
        for otype in ["MXXNN", "LYNNN", "LYNYN", "LNYNN"]:
            a = d[(d.RprtEntityCd == series) & (d.OrderType == otype)]
            if not len(a):
                continue
            # by order value and lot flag, every size
            whole = a[a.LotSizeFlag != "FRACT"] if series == "APCA" else a
            pop_all = "whole-share orders, all sizes" if series == "APCA" else "all orders"
            add(whole, series, otype, pop_all, "all", "all")
            for s, lab in SIZE.items():
                add(whole[whole.OrderSize == s], series, otype, pop_all, "order value", lab)
            for lf in ["FRACT", "ODD", "ROUND"]:
                add(a[a.LotSizeFlag == lf], series, otype, "all sizes", "lot flag", lf)
            # the project's order size: $250 to under $5,000
            b = whole[whole.OrderSize.isin([250, 1000])]
            pop = "$250-5k " + ("whole shares" if series == "APCA" else "all orders")
            add(b, series, otype, pop, "all", "all")
            for lab in HS_LABELS:
                add(b[b.hs_band == lab], series, otype, pop, "quoted half-spread bp", lab)
            for p5 in ["price>=$5", "price<$5"]:
                for lab in HS_LABELS:
                    add(b[(b.hs_band == lab) & (b.price5 == p5)], series, otype, pop + ", " + p5,
                        "quoted half-spread bp", lab)
            for lab in PX_LABELS:
                add(b[b.px_band == lab], series, otype, pop, "price", lab)
            for m in sorted(b.month.unique()):
                add(b[b.month == m], series, otype, pop, "month", m)
                add(b[(b.month == m) & (b.mid >= 5)], series, otype, pop + ", price>=$5", "month", m)
            for lf in ["ODD", "ROUND"]:
                add(b[b.LotSizeFlag == lf], series, otype, pop, "lot flag", lf)
    t = pd.DataFrame(rows)
    t = t[t.rows > 0]
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(4)
    t.to_csv(os.path.join(RES, "study222_cost_table.csv"), index=False)
    limit_orders(d)
    return t


def limit_orders(d):
    """Non-marketable and midpoint-or-better limit orders. These rows have no quoted spread, so the spread band
    of a symbol-month comes from that symbol-month's market and marketable limit orders in the same series."""
    ref = d[d.OrderType.isin(["MXXNN", "LYNNN"]) & (d.exq > 0) & (d.mid > 0)]
    g = ref.assign(a=ref.exq * ref.ExctdOrderAvgQuotSprd, b=ref.exq * ref.mid).groupby(
        ["RprtEntityCd", "Symbol", "month"])[["a", "b"]].sum()
    g["sym_hs"] = g.a / 2 / g.b * 1e4
    x = d[d.OrderType.isin(["LNNNN", "LNYNN", "LNNYN", "LNYYN", "LNNNY"])].merge(
        g[["sym_hs"]].reset_index(), on=["RprtEntityCd", "Symbol", "month"], how="left")
    x["sym_band"] = pd.cut(x.sym_hs, HS_EDGES, labels=HS_LABELS, right=False).astype(object)
    x["sym_band"] = x.sym_band.fillna("no marketable orders")
    rows = []

    def add(y, series, otype, pop, cut, band):
        if not len(y):
            return
        sh, n = y.CvrdOrderQty.sum(), y.CvrdOrderCnt.sum()
        e = y[(y.exq > 0) & (y.mid > 0)]
        dol = (e.exq * e.mid).sum()
        r = dict(series=series, order_type=OT[otype], population=pop, cut=cut, band=band, rows=len(y),
                 symbols=y.Symbol.nunique(), orders=int(n), avg_order_usd=y.CvrdOrderSize.sum() / max(n, 1),
                 shares_executed=y.exq.sum() / sh, shares_cancelled=y.CvrdOrderCnclQty.sum() / sh,
                 orders_with_a_fill=y.FilledOrderCnt.sum() / n,
                 market_traded_at_fillable_price=y.RegExctdOrderQty.sum() / sh,
                 of_which_on_exchange=y.RegExctdOrderOnXchngQty.sum() / sh,
                 fill_time_s_sw=wmean(e.FilledOrderWghtdAvgTime, e.exq) / 1000,
                 fill_time_s_med=e.FilledOrderWghtdAvgTime.median() / 1000,
                 exec_lt_1s=e.lt1s.sum() / max(e.exq.sum(), 1e-9),
                 exec_ge_5min=e.CvrdOrderQtyOthr.fillna(0).sum() / max(e.exq.sum(), 1e-9),
                 sym_quoted_hs_nw=(e.exq * e.mid * e.sym_hs).sum() / (e.exq * e.mid)[e.sym_hs.notna()].sum()
                 if e.sym_hs.notna().any() else np.nan)
        for k, c in RS:
            r[f"real_{k}_nw"] = (e.exq * e[c]).sum() / 2 / dol * 1e4 if dol else np.nan
        for k, c in RS:
            r[f"real_{k}_ow"] = wmean(e["rs_" + k], e.FilledOrderCnt.fillna(0))
        r["real_5m_med"] = e.rs_5m.median()
        r["thin"] = int(n < THIN_ORDERS or r["symbols"] < THIN_SYMS)
        rows.append(r)

    for series in SERIES:
        for otype in ["LNNNN", "LNYNN", "LNNYN", "LNYYN", "LNNNY"]:
            a = x[(x.RprtEntityCd == series) & (x.OrderType == otype)]
            if not len(a):
                continue
            whole = a[a.LotSizeFlag != "FRACT"] if series == "APCA" else a
            pop_all = "whole-share orders, all sizes" if series == "APCA" else "all orders"
            add(whole, series, otype, pop_all, "all", "all")
            for s, lab in SIZE.items():
                add(whole[whole.OrderSize == s], series, otype, pop_all, "order value", lab)
            b = whole[whole.OrderSize.isin([250, 1000])]
            pop = "$250-5k " + ("whole shares" if series == "APCA" else "all orders")
            add(b, series, otype, pop, "all", "all")
            for lab in HS_LABELS + ["no marketable orders"]:
                add(b[b.sym_band == lab], series, otype, pop, "symbol quoted half-spread bp", lab)
            for lab in PX_LABELS:
                add(b[b.px_band == lab], series, otype, pop, "price", lab)
            for m in sorted(b.month.unique()):
                add(b[b.month == m], series, otype, pop, "month", m)
    t = pd.DataFrame(rows)
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(4)
    t.to_csv(os.path.join(RES, "study222_limit_orders.csv"), index=False)
    return t


# ------------------------------------------------------------------------------------------------ model
def model_panel():
    """Per ticker and month (2026-08..11): the model's quoted half-spread at 09:35, 12:00 and 15:45 (mean over
    the month's trading days of core.half_spread_panel) and the auction charge of core.exec_cost_bps."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import core
    P = core.load_panel()
    out = []
    hs = {hm: core.half_spread_panel(P, hm).loc["2026-08-01":"2026-11-30"] for hm in ["09:35", "12:00", "15:45"]}
    auc = core.exec_cost_bps(P, "auction").loc["2026-08-01":"2026-11-30"]
    adv = P["dv"].rolling(20, min_periods=10).median().shift(1).loc["2026-08-01":"2026-11-30"]
    for m, idx in hs["15:45"].groupby(hs["15:45"].index.strftime("%Y%m")).groups.items():
        f = pd.DataFrame({"m_0935": hs["09:35"].loc[idx].mean(), "m_1200": hs["12:00"].loc[idx].mean(),
                          "m_1545": hs["15:45"].loc[idx].mean(), "m_auction": auc.loc[idx].mean(),
                          "adv": adv.loc[idx].median()})
        f["month"] = m
        out.append(f.rename_axis("Symbol").reset_index())
    return pd.concat(out, ignore_index=True).dropna(subset=["m_1545"])


def quote_sample(n_per_band=30, seed=222):
    """Read-only NBBO sample (Alpaca SIP quotes endpoint, as in src/cost_calib.py): for 30 symbols per file
    spread band (drawn with probability proportional to their market orders), one random trading day per
    month 2026-08..11 and seven times of day, the median and mean quoted half-spread of that minute."""
    fn = os.path.join(CACHE, "quote_sample.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    os.environ.setdefault("ALPACA_PER_MIN", "150")
    import alpaca_data as A
    import core
    P = core.load_panel()
    d = load()
    b = d[(d.RprtEntityCd == "APCA") & (d.OrderType == "MXXNN") & (d.LotSizeFlag != "FRACT")
          & d.OrderSize.isin([250, 1000]) & (d.exq > 0) & d.Symbol.isin(P["c"].columns)]
    g = b.assign(a=b.exq * b.ExctdOrderAvgQuotSprd, m=b.exq * b.mid).groupby("Symbol").agg(
        a=("a", "sum"), m=("m", "sum"), orders=("CvrdOrderCnt", "sum"))
    g["hs"] = g.a / 2 / g.m * 1e4
    g["band"] = pd.cut(g.hs, HS_EDGES, labels=HS_LABELS, right=False).astype(object)
    rng = np.random.default_rng(seed)
    syms = []
    for lab in HS_LABELS:
        x = g[g.band == lab]
        if len(x):
            syms += list(rng.choice(x.index, min(n_per_band, len(x)), replace=False, p=x.orders / x.orders.sum()))
    days = P["c"].loc["2026-08-01":"2026-11-30"].index
    pick = [rng.choice(days[days.strftime("%Y%m") == m]) for m in ["202608", "202609", "202610", "202611"]]
    times = ["09:31", "09:35", "10:30", "12:00", "14:00", "15:30", "15:45"]

    def one(job):
        day, t, hm = job
        st = pd.Timestamp(f"{pd.Timestamp(day).date()} {hm}").tz_localize("America/New_York").tz_convert("UTC")
        try:
            j = A.get("quotes", dict(symbols=t, start=st.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     end=(st + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     limit=1000, feed="sip"))
        except RuntimeError as e:
            print("err", t, day, str(e)[:100], flush=True)
            return None
        q = pd.DataFrame((j.get("quotes") or {}).get(t, []))
        if not len(q):
            return None
        q = q[(q.bp > 0) & (q.ap > q.bp)]
        if not len(q):
            return None
        mid = (q.ap + q.bp) / 2
        hs = (q.ap - q.bp) / 2 / mid * 1e4
        return dict(date=pd.Timestamp(day), Symbol=t, hm=hm, hs_med=hs.median(), hs_mean=hs.mean(), nq=len(q),
                    mid=mid.median())
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(dd, t, hm) for dd in pick for t in syms for hm in times]
    print(len(jobs), "requests", flush=True)
    with ThreadPoolExecutor(6) as ex:
        out = [r for r in ex.map(one, jobs) if r is not None]
    s = pd.DataFrame(out)
    s.to_parquet(fn, index=False)
    return s


# ------------------------------------------------------------------------------------------------ model vs measured
FEE_MODEL = 0.3        # core.exec_cost_bps fees per side
SLIP_MODEL = 2.0       # core.exec_cost_bps slippage per marketable side
FEE_MEAS = 0.1         # Alpaca fee schedule: SEC fee 0.206 bp of sells, TAF $0, CAT $0.000003 a share -> ~0.1 bp a side
K_EQ = 0.43            # effective / quoted for $250-5k whole-share market orders, price >= $5 (0.39-0.49 by band)
K_EQ_LOW = 0.62        # the same for price < $5 (0.58-0.69 by band)


def _nw(g, cols):
    w = g.exq * g.mid
    out = {c: (w * g[c]).sum() / w[g[c].notna()].sum() for c in cols}
    out["file_quoted_hs"] = (g.exq * g.ExctdOrderAvgQuotSprd).sum() / 2 / w.sum() * 1e4
    out["measured_eff_hs"] = (g.exq * g.AvgEffctvSprd).sum() / 2 / w.sum() * 1e4
    out["symbols"], out["orders"] = g.Symbol.nunique(), int(g.CvrdOrderCnt.sum())
    out["avg_mid"] = w.sum() / g.exq.sum()
    return pd.Series(out)


def model():
    """results/study222_model_vs_measured.csv: the model's charge, the file's quoted half-spread and the measured
    effective half-spread on the same symbol-months, and the decomposition of the gap."""
    d = load()
    mp = model_panel()
    b = d[(d.RprtEntityCd == "APCA") & (d.OrderType == "MXXNN") & (d.LotSizeFlag != "FRACT")
          & d.OrderSize.isin([250, 1000]) & (d.exq > 0) & (d.mid > 0)]
    x = b.merge(mp, on=["Symbol", "month"], how="left")
    cover = x.CvrdOrderCnt[x.m_1545.notna()].sum() / x.CvrdOrderCnt.sum()
    y = x[x.m_1545.notna()].copy()
    y["model_band"] = pd.cut(y.m_1545, HS_EDGES, labels=HS_LABELS, right=False).astype(object)
    y["model_band_1200"] = pd.cut(y.m_1200, HS_EDGES, labels=HS_LABELS, right=False).astype(object)
    cols = ["m_0935", "m_1200", "m_1545"]
    rows = []

    def add(g, section, band):
        if not len(g):
            return
        r = _nw(g, cols)
        o = dict(section=section, band=band, symbols=r.symbols, orders=r.orders, avg_mid=r.avg_mid,
                 model_hs_0935=r.m_0935, model_hs_1200=r.m_1200, model_hs_1545=r.m_1545,
                 model_charge_0935=r.m_0935 + SLIP_MODEL + FEE_MODEL, model_charge_1200=r.m_1200 + SLIP_MODEL + FEE_MODEL,
                 model_charge_1545=r.m_1545 + SLIP_MODEL + FEE_MODEL,
                 file_quoted_hs=r.file_quoted_hs, measured_eff_hs=r.measured_eff_hs,
                 measured_cost_with_fees=r.measured_eff_hs + FEE_MEAS, efq=r.measured_eff_hs / r.file_quoted_hs)
        for hm in ["0935", "1200", "1545"]:
            m = r["m_" + hm]
            o[f"gap_{hm}"] = m + SLIP_MODEL + FEE_MODEL - (r.measured_eff_hs + FEE_MEAS)
            o[f"gap_{hm}_a_quoted"] = m - r.file_quoted_hs
            o[f"gap_{hm}_b_price_improvement"] = r.file_quoted_hs - r.measured_eff_hs
            o[f"gap_{hm}_c_slippage"] = SLIP_MODEL
            o[f"gap_{hm}_fees"] = FEE_MODEL - FEE_MEAS
        o["thin"] = int(o["orders"] < THIN_ORDERS or o["symbols"] < THIN_SYMS)
        rows.append(o)

    add(y, "all matched symbol-months (%.0f%% of the file's $250-5k market orders)" % (100 * cover), "all")
    add(y[y.mid >= 5], "matched, price>=$5", "all")
    for lab in HS_LABELS:
        add(y[y.hs_band == lab], "by the file's quoted half-spread band", lab)
    for lab in HS_LABELS:
        add(y[y.model_band == lab], "by the model's 15:45 half-spread band", lab)
    for lab in HS_LABELS:
        add(y[(y.model_band == lab) & (y.mid >= 5)], "by the model's 15:45 half-spread band, price>=$5", lab)
    for lab in HS_LABELS:
        add(y[y.model_band_1200 == lab], "by the model's 12:00 half-spread band", lab)
    for m in sorted(y.month.unique()):
        add(y[y.month == m], "by month", m)
    # universes the project trades: top 500 by dollar volume with price > $5; $5M+ ADV and price > $5
    adv_rank = mp.groupby("month").adv.rank(ascending=False)
    top = mp[adv_rank <= 500][["Symbol", "month"]].assign(top500=1)
    y = y.merge(top, on=["Symbol", "month"], how="left")
    add(y[(y.top500 == 1) & (y.mid >= 5)], "project universe", "500 most traded stocks, price>=$5")
    add(y[(y.adv >= 2e7) & (y.mid >= 5) & (y.top500 != 1)], "project universe", "ADV $20M+ outside the top 500, price>=$5")
    add(y[(y.adv >= 5e6) & (y.adv < 2e7) & (y.mid >= 5)], "project universe", "ADV $5-20M, price>=$5")
    add(y[(y.adv >= 1e6) & (y.adv < 5e6) & (y.mid >= 2)], "project universe", "ADV $1-5M, price>=$2")
    t = pd.DataFrame(rows)

    # quote sample: actual NBBO half-spread by time of day against the model and the file.
    # The sample drew 30 symbols per file spread band with probability proportional to their market orders, so a
    # symbol's weight is (orders in its band) / (symbols sampled in its band): weighted means are then
    # order-weighted over Alpaca's $250-5k market orders, like the file itself, and are not distorted by the
    # stratification.
    qs = []
    fn = os.path.join(CACHE, "quote_sample.parquet")
    if os.path.exists(fn):
        q = pd.read_parquet(fn)
        q["month"] = q.date.dt.strftime("%Y%m")
        sys.path.insert(0, os.path.join(ROOT, "src"))
        import core
        import s6162_common as SC
        P = core.load_panel()
        fr = b[b.Symbol.isin(P["c"].columns)]
        g4 = fr.assign(a=fr.exq * fr.ExctdOrderAvgQuotSprd, m=fr.exq * fr.mid, e=fr.exq * fr.AvgEffctvSprd).groupby(
            "Symbol").agg(a=("a", "sum"), m=("m", "sum"), e=("e", "sum"), orders=("CvrdOrderCnt", "sum"))
        g4["file_q"], g4["file_e"] = g4.a / 2 / g4.m * 1e4, g4.e / 2 / g4.m * 1e4
        g4["band"] = pd.cut(g4.file_q, HS_EDGES, labels=HS_LABELS, right=False).astype(object)
        q = q.merge(g4[["file_q", "file_e", "band"]].reset_index(), on="Symbol", how="left")
        q["w"] = q.band.map(g4.groupby("band").orders.sum()) / q.band.map(q.groupby("band").Symbol.nunique())
        sm = {}
        for hm in sorted(q.hm.unique()):
            core.half_spread_model(1e8, 50.0, 0.02)
            core._SPREAD_MODEL.setdefault(f"t{hm}", SC.tod_offset(hm))
            sm[hm] = core.half_spread_panel(P, hm)
        q["model_hs"] = [sm[h].at[dd, s_] if s_ in sm[h].columns and dd in sm[h].index else np.nan
                         for h, dd, s_ in zip(q.hm, q.date, q.Symbol)]
        q["m1545_day"] = [sm["15:45"].at[dd, s_] if s_ in sm["15:45"].columns and dd in sm["15:45"].index else np.nan
                          for dd, s_ in zip(q.date, q.Symbol)]
        adv = mp.groupby("Symbol").adv.median()
        q["adv"], q["adv_rank"] = q.Symbol.map(adv), q.Symbol.map(adv.rank(ascending=False))
        q["actual"] = q.hs_med.clip(upper=300.0)                 # the model is capped at 300 bp as well
        q = q.dropna(subset=["model_hs", "actual", "w"])
        q.to_parquet(os.path.join(CACHE, "quote_sample_merged.parquet"), index=False)
        groups = [("model 15:45 half-spread <3 bp", q.m1545_day < 3), ("model 15:45 half-spread 3-8 bp", (q.m1545_day >= 3) & (q.m1545_day < 8)),
                  ("model 15:45 half-spread 8-20 bp", (q.m1545_day >= 8) & (q.m1545_day < 20)),
                  ("model 15:45 half-spread 20+ bp", q.m1545_day >= 20),
                  ("500 most traded stocks, price>=$5", (q.adv_rank <= 500) & (q.mid >= 5)),
                  ("ADV $20M+ outside the top 500, price>=$5", (q.adv_rank > 500) & (q.adv >= 2e7) & (q.mid >= 5)),
                  ("ADV $1-20M, price>=$2", (q.adv >= 1e6) & (q.adv < 2e7) & (q.mid >= 2)),
                  ("all sampled symbols", q.w > 0)]
        for lab, sel in groups:
            for hm, g in q[sel].groupby("hm"):
                wm = lambda c: float(np.average(g[c], weights=g.w))
                act, mod, fq, fe = wm("actual"), wm("model_hs"), wm("file_q"), wm("file_e")
                k = fe / fq
                o = dict(section="quote sample by time of day (order-weighted)", band=lab, hm=hm, n=len(g),
                         symbols=g.Symbol.nunique(), actual_quoted_hs=act, model_hs=mod, actual_over_model=act / mod,
                         file_quoted_hs=fq, measured_eff_hs=fe, efq=k, actual_over_file_quoted=act / fq,
                         model_charge=mod + SLIP_MODEL + FEE_MODEL, measured_cost_at_this_time=k * act + FEE_MEAS)
                o["gap"] = o["model_charge"] - o["measured_cost_at_this_time"]
                o["gap_a_model_quoted_minus_actual"] = mod - act
                o["gap_b_price_improvement"] = (1 - k) * act
                o["gap_c_slippage"] = SLIP_MODEL
                o["gap_fees"] = FEE_MODEL - FEE_MEAS
                o["thin"] = int(g.Symbol.nunique() < THIN_SYMS)
                qs.append(o)
    t = pd.concat([t, pd.DataFrame(qs)], ignore_index=True)
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(4)
    t.to_csv(os.path.join(RES, "study222_model_vs_measured.csv"), index=False)
    return t


# ------------------------------------------------------------------------------------------------ re-scoring
# Measured marketable side = K_EQ x quoted half-spread at the order's time + FEE_MEAS (no slippage term, no
# 2.5 bp margin). The quoted half-spread at the order's time is the study's own model value times the ratio of
# the actual NBBO half-spread in the 2026-08..11 quote sample to the model at that time of day (load_a_tod).
# Auction sides are left exactly as each study charged them: Rule 605 does not cover
# auction orders. "No price improvement" = full quoted half-spread + FEE_MEAS (a systematic account that gets none).
TIMES_TOD = ["09:31", "09:35", "09:45", "10:00", "10:30", "12:00", "15:00", "15:30", "15:45", "15:55"]
H_EDGES = [0.0, 3.0, 8.0, 20.0, np.inf]     # groups of the model's 15:45 half-spread (bp) for the time-of-day ratios


def load_a_tod():
    """Ratio of the actual NBBO half-spread (quote sample, 2026-08..11) to the model's half-spread at the same
    time of day: order-weighted mean of actual / order-weighted mean of model, in four groups by the model's
    15:45 half-spread. The model is a conditional mean, so a ratio of means is the matching comparison. Times
    not sampled are interpolated in minutes; 15:55 uses 15:45. Without the sample every ratio is 1."""
    fn = os.path.join(CACHE, "quote_sample_merged.parquet")
    out = {g: {t: 1.0 for t in TIMES_TOD} for g in range(len(H_EDGES) - 1)}
    if not os.path.exists(fn):
        return out
    q = pd.read_parquet(fn)
    mins = lambda hm: int(hm[:2]) * 60 + int(hm[3:])
    for gi in out:
        x = q[(q.m1545_day >= H_EDGES[gi]) & (q.m1545_day < H_EDGES[gi + 1])]
        r = x.groupby("hm").apply(lambda g: np.average(g.actual, weights=g.w) / np.average(g.model_hs, weights=g.w))
        xs = sorted(mins(h) for h in r.index)
        ys = [float(r[f"{m // 60:02d}:{m % 60:02d}"]) for m in xs]
        out[gi] = {hm: float(np.interp(mins(hm), xs, ys)) for hm in TIMES_TOD}
    return out


def a_of(a_tod, t, h):
    h = np.asarray(h, float)
    gi = np.clip(np.searchsorted(H_EDGES, h, side="right") - 1, 0, len(H_EDGES) - 2)
    return np.vectorize(lambda g: a_tod[int(g)][t])(gi)


def f_tod(hm):
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import s6162_common as SC
    return float(np.exp(SC.tod_offset(hm)))


def split_cost(C, cont, n_auc, margin, a_tod):
    """C: round-trip cost charged (bp). cont: list of clock times of the marketable sides. n_auc: number of auction
    sides. margin: extra bp per side the study added (0 or 2.5). Returns (h1545, charged marketable part, measured
    round trip, no-price-improvement round trip)."""
    fixed = len(cont) * (SLIP_MODEL + FEE_MODEL + margin) + n_auc * (1.3 + margin)
    slope = sum(f_tod(t) for t in cont) + 0.1 * n_auc
    h = np.clip((np.asarray(C, float) - fixed) / slope, 0, None)
    auc = n_auc * (1.3 + margin + 0.1 * h)
    q = sum(f_tod(t) * a_of(a_tod, t, h) for t in cont) * h        # quoted half-spreads paid, corrected for time of day
    meas = K_EQ * q + len(cont) * FEE_MEAS + auc
    nopi = q + len(cont) * FEE_MEAS + auc
    return h, np.asarray(C, float) - auc, meas, nopi


def _t(net_new, gross, net, t_net, t_gross=None):
    """t-statistic of the new net mean, assuming the day-to-day spread of returns is unchanged (costs are close
    to constant): standard error from the two reported t-statistics, or from the net t alone."""
    if t_gross is not None and np.isfinite(t_gross) and abs(t_gross - t_net) > 1e-6:
        se = (gross - net) / (t_gross - t_net)
    elif np.isfinite(t_net) and abs(t_net) > 0.3:
        se = net / t_net
    else:
        return np.nan
    return net_new / se if se > 0 else np.nan


def _flag(net, t, net_m, t_m):
    out = []
    if np.isfinite(net) and np.isfinite(net_m) and net <= 0 < net_m:
        out.append("sign turns positive")
    if np.isfinite(t) and np.isfinite(t_m) and t < 2 <= t_m:
        out.append("crosses t=2")
    return "; ".join(out) if out else "no change"


def rescore():
    a_tod = load_a_tod()
    R = []
    d605 = load()

    def row(study, verdict, variant, period, orders, gross, cost, net, t, cost_m, net_m, t_m, net_np, t_np,
            tmeth, note="", n=np.nan):
        R.append(dict(study=study, verdict=verdict, variant=variant, period=period, order_types=orders, n=n,
                      gross_bp=gross, cost_charged_bp=cost, net_charged_bp=net, t_charged=t,
                      cost_measured_bp=cost_m, net_measured_bp=net_m, t_measured=t_m,
                      net_no_price_improvement_bp=net_np, t_no_price_improvement=t_np, t_method=tmeth,
                      change=_flag(net, t, net_m, t_m), change_no_pi=_flag(net, t, net_np, t_np), note=note))

    def etf_cost(sym):
        b = d605[(d605.RprtEntityCd == "APCA") & (d605.OrderType == "MXXNN") & (d605.Symbol == sym)
                 & (d605.LotSizeFlag != "FRACT") & d605.OrderSize.isin([250, 1000, 5000]) & (d605.exq > 0)]
        dol = (b.exq * b.mid).sum()
        return ((b.exq * b.AvgEffctvSprd).sum() / 2 / dol * 1e4, (b.exq * b.ExctdOrderAvgQuotSprd).sum() / 2 / dol * 1e4)

    sys.path.insert(0, os.path.join(ROOT, "src"))
    import core
    P = core.load_panel()

    # ---- study 0: overnight-only index ETFs, 2 bp a side charged on both sides
    for sym in ["SPY", "QQQ", "IWM"]:
        e, q = etf_cost(sym)
        night = (P["o"][sym] / P["c"][sym].shift(1) - 1).dropna()
        cc = P["c"][sym].pct_change()
        for per, (a, b) in {"2020-23": (core.DEV_START, core.DEV_END), "2024-25H1": (core.VAL_START, core.VAL_END),
                            "2025H2-26": (core.OOS_START, core.OOS_END),
                            "2020-01..2026-09 (all)": (core.DEV_START, core.OOS_END)}.items():
            x = night.loc[a:b]
            st = lambda r: (1e4 * r.mean(), r.mean() / r.std() * np.sqrt(len(r)), r.mean() / r.std() * np.sqrt(252))
            g, n0, m, nn = st(x), st(x - 4e-4), st(x - 2 * (e + FEE_MEAS) / 1e4), st(x - 2 * (q + FEE_MEAS) / 1e4)
            bh = st(cc.loc[a:b].dropna())
            row("0", "Reject", f"{sym} overnight only", per, "buy near the close, sell near the open; both charged as marketable",
                g[0], 4.0, n0[0], n0[1], 2 * (e + FEE_MEAS), m[0], m[1], nn[0], nn[1], "exact (daily series)",
                f"Sharpe gross {g[2]:.2f}, charged {n0[2]:.2f}, measured {m[2]:.2f}; buy and hold {bh[2]:.2f} "
                f"({bh[0]:.1f} bp a day). Measured = {sym}'s own effective half-spread in the files ({e:.3f} bp; quoted {q:.3f}) "
                "+ 0.1 bp fees per side; all-day average, not the quote at 15:59 or 09:31", n=len(x))

    # ---- study 95: overnight ETFs, quoted half-spread (15:45 buy, 09:31 sell) + 1 bp per side
    f = os.path.join(RES, "study95_etf_overnight.csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        u = d[d.part == "a unconditional"]
        cst = d[d.part == "cost"].set_index(["etf", "period"]).mean_bp
        for sym in ["SPY", "QQQ", "SMH", "TQQQ", "SOXL"]:
            e, q = etf_cost(sym)
            for per in ["2020-23", "2024-25H1", "2025H2-26"]:
                g = u[(u.etf == sym) & (u.variant == "overnight gross") & (u.period == per)]
                n_ = u[(u.etf == sym) & (u.variant == "overnight net") & (u.period == per)]
                if not len(g) or not len(n_):
                    continue
                g, n_ = g.iloc[0], n_.iloc[0]
                C = cst.get((sym, per), g.mean_bp - n_.mean_bp)
                cm, cn = 2 * (e + FEE_MEAS), 2 * (q + FEE_MEAS)
                row("95", "Reject", f"{sym} overnight only", per, "marketable at 15:45 and 09:31 (quoted half-spread + 1 bp)",
                    g.mean_bp, C, n_.mean_bp, n_.t, cm, g.mean_bp - cm, _t(g.mean_bp - cm, g.mean_bp, n_.mean_bp, n_.t, g.t),
                    g.mean_bp - cn, _t(g.mean_bp - cn, g.mean_bp, n_.mean_bp, n_.t, g.t), "approx (from reported t)",
                    "rejected because 2020-23 is about zero and the filters failed on the holdout, not on cost", n=g.n)

    # ---- study 1: open-entry rules (buy after the open at the 09:35 spread, sell in the closing auction)
    d = pd.read_csv(os.path.join(RES, "study1_battery.csv"))
    d = d[d.strat.str.startswith("open:")]
    nper = {"dev": 1006, "val": 374, "oos": 312}
    cnt = 0
    best = []
    for r in d.itertuples():
        h, cmk, cm, cn = split_cost(r.cost_bps_day, ["09:35"], 1, 0.0, a_tod)
        net = r.gross_bps_day - r.cost_bps_day
        tn = r.net_sharpe * np.sqrt(nper[r.period] / 252)
        tg = r.gross_sharpe * np.sqrt(nper[r.period] / 252)
        nm, nn = r.gross_bps_day - cm, r.gross_bps_day - cn
        tm = _t(nm, r.gross_bps_day, net, tn, tg)
        best.append((r.tier, r.strat, r.period, r.gross_bps_day, r.cost_bps_day, net, tn, float(cm), nm, tm, nn,
                     _t(nn, r.gross_bps_day, net, tn, tg)))
    b = pd.DataFrame(best, columns=["tier", "strat", "period", "g", "c", "n", "t", "cm", "nm", "tm", "nn", "tnn"])
    piv = b.pivot_table(index=["tier", "strat"], columns="period", values="tm")
    n_all = int(((piv > 2).all(axis=1)).sum())
    n_pos = int((b.pivot_table(index=["tier", "strat"], columns="period", values="nm") > 0).all(axis=1).sum())
    top = b[b.strat == "open:gap_down_fade_volnorm"]
    for r in top.itertuples():
        row("1", "Leads only", f"tier {r.tier} {r.strat}", {"dev": "2020-23", "val": "2024-25H1", "oos": "2025H2-26"}[r.period],
            "marketable buy after the open (09:35 spread), closing-auction sell", r.g, r.c, r.n, r.t, r.cm, r.nm, r.tm,
            r.nn, r.tnn, "approx (from Sharpe)",
            f"all 18 open-entry rule x tier cells: {n_pos} have a positive measured net in all three periods, {n_all} have t>=2 in all three")

    # ---- study 3: next-day session and night models with a continuous-market leg at the open
    d = pd.read_csv(os.path.join(RES, "study3_eval.csv"))
    d = d[(d.cost == "model") & (d.k.astype(str) == "10") & d.target.isin(["day1", "night"])]
    np3 = {"dev": 500, "val": 374, "oos": 312}
    for r in d.itertuples():
        h, cmk, cm, cn = split_cost(r.cost_bps, ["09:35"], 1, 0.0, a_tod)
        net = r.gross_bps - r.cost_bps
        tn, tg = r.net_sharpe * np.sqrt(np3[r.period] / 252), r.gross_sharpe * np.sqrt(np3[r.period] / 252)
        nm, nn = r.gross_bps - cm, r.gross_bps - cn
        row("3", "Overnight only", f"ML top 10, {'day session (buy after the open)' if r.target == 'day1' else 'night with a sale after the open'}",
            {"dev": "2022-23", "val": "2024-25H1", "oos": "2025H2-26"}[r.period],
            "one marketable side at the 09:35 spread, one closing-auction side", r.gross_bps, r.cost_bps, net, tn,
            float(cm), nm, _t(nm, r.gross_bps, net, tn, tg), nn, _t(nn, r.gross_bps, net, tn, tg), "approx (from Sharpe)",
            "the adopted night version sells in the opening auction (cost 5-7 bp), so this row does not affect it")

    # ---- study 4: ETF rules at 2 bp a side
    d = pd.read_csv(os.path.join(RES, "study4_intraday.csv"))
    e4 = d[d.strat.str.match(r"^[AB]_")].copy()
    e4["sym"] = e4.strat.str.split("_").str[1]
    e4["always"] = e4.strat.str.contains("sign|always")
    out4 = []
    for r in e4.itertuples():
        e, q = etf_cost(r.sym)
        frac = 1.0 if r.always else 0.55
        if "big_" in r.strat:
            frac = 0.45
        C, cm, cn = 4.0 * frac, 2 * (e + FEE_MEAS) * frac, 2 * (q + FEE_MEAS) * frac
        g = r.bps_day + C
        out4.append((r.strat, r.period, g, C, r.bps_day, r.tstat, cm, g - cm, _t(g - cm, g, r.bps_day, r.tstat),
                     g - cn, _t(g - cn, g, r.bps_day, r.tstat)))
    b = pd.DataFrame(out4, columns=["strat", "period", "g", "c", "n", "t", "cm", "nm", "tm", "nn", "tnn"])
    pv = b.pivot_table(index="strat", columns="period", values="tm")
    both = int((pv > 2).all(axis=1).sum())
    anyp = int((pv > 2).any(axis=1).sum())
    for nm_ in ["A_SPY_last30_always_long", "B_SOXL_first_hr_sign->rest_LS", "A_IWM_first_hr_sign->last30_LS"]:
        for r in b[b.strat == nm_].itertuples():
            row("4", "Reject", r.strat, {"dev": "2024-09..2025-09", "test": "2025-09..2026-09"}[r.period],
                "ETF market orders, 2 bp a side charged", r.g, r.c, r.n, r.t, r.cm, r.nm, r.tm, r.nn, r.tnn,
                "approx (from reported t)",
                f"56 ETF rules: {both} reach t>=2 in both halves under measured cost, {anyp} in one half; the stock rules "
                "(parts C-E) have gross decile spreads of 0.8 to -10.9 bp and are not changed")

    # ---- study 5 and 7: ETF intraday rules that already carry a 0.5 bp sensitivity
    d = pd.read_csv(os.path.join(RES, "study5_noise_area.csv"))
    n5 = d[d.variant == "gross"].set_index(["ticker", "period"]).n
    for sym in ["SPY", "QQQ"]:
        e, q = etf_cost(sym)
        for per in ["dev", "val", "oos"]:
            x = d[(d.ticker == sym) & (d.period == per)].set_index("variant")
            sg, s05, s18 = x.sharpe["gross"], x.sharpe["ret1x_0.5bp"], x.sharpe["ret1x"]
            sm = sg - (sg - s05) * (e + FEE_MEAS) / 0.5
            sn = sg - (sg - s05) * (q + FEE_MEAS) / 0.5
            k_ = np.sqrt(n5[(sym, per)] / 252)
            ar = lambda v: 1e4 * x.ann_ret[v] / 252
            row("5", "Reject", f"{sym} noise-area momentum", {"dev": "2019-23", "val": "2024-25H1", "oos": "2025H2-26"}[per],
                "ETF market orders, 1.8 bp a side charged", ar("gross"), ar("gross") - ar("ret1x"), ar("ret1x"), s18 * k_,
                (ar("gross") - ar("ret1x_0.5bp")) * (e + FEE_MEAS) / 0.5,
                ar("gross") - (ar("gross") - ar("ret1x_0.5bp")) * (e + FEE_MEAS) / 0.5, sm * k_,
                ar("gross") - (ar("gross") - ar("ret1x_0.5bp")) * (q + FEE_MEAS) / 0.5, sn * k_,
                "approx (Sharpe interpolated between the 0 and 0.5 bp runs)",
                "bp are per day (annual return / 252); rejected because the gross effect is gone after 2023", n=n5[(sym, per)])
    d = pd.read_csv(os.path.join(RES, "study7_etf_lasthalf.csv"))
    pv = d.pivot_table(index=["ticker", "signal", "variant", "period"], columns="cost", values=["bps_day", "sharpe"])
    pv.columns = [a + "_" + b for a, b in pv.columns]
    pv = pv.reset_index()
    n7 = {"dev": 1134, "val": 374, "oos": 312}
    out7 = []
    for r in pv.itertuples():
        lev = r.ticker not in ("SPY", "QQQ", "IWM", "DIA")
        cb, cl = (3.0, 1.0) if lev else (1.8, 0.5)
        e, q = etf_cost(r.ticker) if r.ticker in d605.Symbol.values else (np.nan, np.nan)
        slope = (r.bps_day_low - r.bps_day_base) / (cb - cl)            # bp a day gained per bp of cost removed
        g = r.bps_day_low + slope * cl
        nm, nn = g - slope * (e + FEE_MEAS), g - slope * (q + FEE_MEAS)
        tl = r.sharpe_low * np.sqrt(n7[r.period] / 252)
        tb = r.sharpe_base * np.sqrt(n7[r.period] / 252)
        out7.append((r.ticker, r.signal, r.variant, r.period, g, g - r.bps_day_base, r.bps_day_base, tb, g - nm, nm,
                     _t(nm, r.bps_day_low, r.bps_day_base, tb, tl), nn, _t(nn, r.bps_day_low, r.bps_day_base, tb, tl)))
    b = pd.DataFrame(out7, columns=["ticker", "signal", "variant", "period", "g", "c", "n", "t", "cm", "nm", "tm", "nn", "tnn"])
    pvt = b.pivot_table(index=["ticker", "signal", "variant"], columns="period", values="tm")
    all3, val_oos = int((pvt > 2).all(axis=1).sum()), int((pvt[["val", "oos"]] > 2).all(axis=1).sum())
    for r in b[(b.ticker == "SPY") & (b.signal == "sofar") & (b.variant == "long_short")].itertuples():
        row("7", "Reject", "SPY day-so-far sign, last half hour, long-short",
            {"dev": "2019-23", "val": "2024-25H1", "oos": "2025H2-26"}[r.period], "ETF market orders, 1.8 bp a side charged",
            r.g, r.c, r.n, r.t, r.cm, r.nm, r.tm, r.nn, r.tnn, "approx (from Sharpe of the 1.8 and 0.5 bp runs)",
            f"81 ETF rule cells: {all3} reach t>=2 in all three periods under measured cost, {val_oos} in both 2024-26 periods")

    # ---- study 6: opening-range breakout (gross is negative with realistic fills)
    d = pd.read_csv(os.path.join(RES, "study6_orb_1min.csv"))
    for r in d[(d.k == 5) & (~d.long_only) & (d.sizing == "equal") & d.period.isin(["val", "oos"])].itertuples():
        h, cmk, cm, cn = split_cost(r.cost_bps_trade, ["09:35", "12:00"], 0, 0.0, a_tod)
        row("6", "Reject", "ORB top 5 stocks in play, 1-minute stops", {"val": "2024-25H1", "oos": "2025H2-26"}[r.period],
            "stop entry after the open and stop or 15:45 exit, all marketable", r.gross_bps_trade, r.cost_bps_trade,
            r.net_bps_trade, np.nan, float(cm), r.gross_bps_trade - float(cm), np.nan, r.gross_bps_trade - float(cn), np.nan,
            "none (no t in the file)", "gross is negative before any cost", n=r.trades)

    # ---- study 8: overnight leads with a sale in the continuous market after the open
    d = pd.read_csv(os.path.join(RES, "study8_exec_retest.csv"))
    # the open_auction rows charge c_auc on the buy and c_auc + 2.5 on the sale: c_auc = (round trip - 2.5) / 2
    auc = (d[d.exit == "open_auction"].set_index(["rule", "tier", "period"]).cost_bps - 2.5) / 2
    n8 = {"val": 374, "oos": 312}
    out8 = []
    for r in d[d.exit.isin(["p0935", "yahoo_open_cont", "vwap0930_0935", "entry_p0935", "entry_p1000"])].itertuples():
        t_ = "10:00" if r.exit == "entry_p1000" else "09:35"
        slip = 1.3 if r.exit == "vwap0930_0935" else 2.3
        ca = auc.get((r.rule, r.tier, r.period), np.nan)
        if not np.isfinite(ca):
            ca = 1.3 + 0.1 * (r.cost_bps - 3.6) / (f_tod("09:35") + 0.1)
        h8 = (ca - 1.3) / 0.1
        hq = max(r.cost_bps - ca - slip, 0) * float(a_of(a_tod, t_, h8)) * (f_tod(t_) / f_tod("09:35") if t_ == "10:00" else 1.0)
        cm, cn = ca + K_EQ * hq + FEE_MEAS, ca + hq + FEE_MEAS
        net = r.gross_bps - r.cost_bps
        tn = r.net_sharpe * np.sqrt(n8[r.period] / 252)
        out8.append((r.rule, r.tier, r.exit, r.period, r.gross_bps, r.cost_bps, net, tn, cm, r.gross_bps - cm,
                     _t(r.gross_bps - cm, r.gross_bps, net, tn), r.gross_bps - cn, _t(r.gross_bps - cn, r.gross_bps, net, tn)))
    b = pd.DataFrame(out8, columns=["rule", "tier", "exit", "period", "g", "c", "n", "t", "cm", "nm", "tm", "nn", "tnn"])
    pvt = b.pivot_table(index=["rule", "tier", "exit"], columns="period", values=["nm", "tm"])
    pos2 = int(((pvt["nm"] > 0).all(axis=1)).sum())
    t2 = int(((pvt["tm"] > 2).all(axis=1)).sum())
    lst = pvt[(pvt["tm"] > 2).all(axis=1)].index.tolist()
    for key in [("day_winner_overnight_1545", "L", "p0935"), ("day_loser_overnight_1545", "S", "p0935"),
                ("gap_down_fade", "S", "entry_p0935")]:
        for r in b[(b.rule == key[0]) & (b.tier == key[1]) & (b.exit == key[2])].itertuples():
            row("8", "Leads only", f"{r.rule}, tier {r.tier}, {r.exit}", {"val": "2024-25H1", "oos": "2025H2-26"}[r.period],
                "closing-auction buy, marketable sale at 09:35 (or marketable entry at 09:35, closing-auction exit)",
                r.g, r.c, r.n, r.t, r.cm, r.nm, r.tm, r.nn, r.tnn, "approx (from Sharpe)",
                f"{len(pvt)} rule x tier x continuous-leg cells: {pos2} positive in both periods under measured cost, {t2} with t>=2 in both"
                + (": " + "; ".join("/".join(x) for x in lst[:6]) if lst else ""))

    # ---- studies 61, 63, 64: variant scans (continuous entry + auction exit, 2.5 bp margin on every side)
    def scan(study, verdict, fn, part, legs, label, key_variants, per_main=("2020-23", "2024-26")):
        d = pd.read_csv(os.path.join(RES, fn))
        d = d[(d.part == part) & d.period.isin(per_main)]
        gcol = "gross_bps_active"
        ncol = "net_bps_active" if "net_bps_active" in d.columns else "mean_bps_active"
        out = []
        for r in d.itertuples():
            cont, na = legs(r.variant)
            g, n_ = getattr(r, gcol), getattr(r, ncol)
            if not (np.isfinite(g) and np.isfinite(n_)):
                continue
            if not cont:
                out.append((r.variant, r.period, "auction only", g, g - n_, n_, r.tstat, g - n_, n_, r.tstat, n_, r.tstat))
                continue
            h, cmk, cm, cn = split_cost(g - n_, cont, na, 2.5, a_tod)
            tg = getattr(r, "tstat_gross", None)
            out.append((r.variant, r.period, "+".join(cont) + f" marketable, {na} auction", g, g - n_, n_, r.tstat, float(cm),
                        g - float(cm), _t(g - float(cm), g, n_, r.tstat, tg), g - float(cn), _t(g - float(cn), g, n_, r.tstat, tg)))
        b = pd.DataFrame(out, columns=["variant", "period", "orders", "g", "c", "n", "t", "cm", "nm", "tm", "nn", "tnn"])
        bb = b[b.orders != "auction only"]
        pv = bb.pivot_table(index="variant", columns="period", values=["t", "tm", "nm", "tnn"])
        old = int((pv["t"] >= 2).all(axis=1).sum())
        new = pv[(pv["tm"] >= 2).all(axis=1)]
        new_np = int((pv["tnn"] >= 2).all(axis=1).sum())
        late = int((pv["tm"][per_main[1]] >= 2).sum())
        note = (f"{label}: {len(pv)} variants with a marketable leg; t>=2 in both {per_main[0]} and {per_main[1]}: {old} as charged, "
                f"{len(new)} under measured cost, {new_np} with no price improvement; t>=2 in {per_main[1]} alone under measured cost: {late}"
                + ("; pass both: " + ", ".join(new.index[:8]) if len(new) else ""))
        for v in key_variants:
            for r in b[b.variant == v].itertuples():
                row(study, verdict, r.variant, r.period, r.orders, r.g, r.c, r.n, r.t, r.cm, r.nm, r.tm, r.nn, r.tnn,
                    "approx (from reported t)", note)
        return b

    scan("61", "Reject", "study61_intraday_momentum.csv", "B_rule",
         lambda v: (["10:00"] if "->rod" in v else ["15:30"], 1), "cross-section rules",
         ["s_o->rod|news|mom_ls", "s_pc->rod|all|mom_long"])
    d = pd.read_csv(os.path.join(RES, "study61_intraday_momentum.csv"))
    lo = d[(d.part == "A_rule_lowcost") & d.period.isin(["2020-23", "2024-26"])]
    hi = d[(d.part == "A_rule") & d.period.isin(["2020-23", "2024-26"])]
    for v in ["QQQ|s_pc->rod|big_ls|all", "SPY|s_pc->rod|lo|all"]:
        for per in ["2020-23", "2024-26"]:
            a_, b_ = hi[(hi.variant == v) & (hi.period == per)].iloc[0], lo[(lo.variant == v) & (lo.period == per)].iloc[0]
            e, q = etf_cost(v[:3])
            cm = (e + FEE_MEAS) + 3.8 + 0.1 * q
            g = a_.gross_bps_active
            row("61", "Reject", v, per, "ETF: marketable entry at 10:00, closing-auction exit", g, g - a_.mean_bps_active,
                a_.mean_bps_active, a_.tstat, cm, g - cm, _t(g - cm, g, a_.mean_bps_active, a_.tstat, None), g - cm - (q - e),
                _t(g - cm - (q - e), g, a_.mean_bps_active, a_.tstat, None), "approx (from reported t)",
                f"the study's own 2 bp round-trip run gives t {b_.tstat:.2f}; no ETF rule reaches t 2 even at that cost "
                f"(max {lo.tstat.max():.2f})")
    scan("63", "Reject", "study63_leadlag.csv", "rule", lambda v: (["10:30"], 1), "lead-lag rules",
         ["adv3|r1|k0.5|thr0.01|ls"])

    def legs64(v):
        tgt = v.split("|")[-2]
        if "night_auction" in tgt or tgt == "night":
            return [], 2
        T = "15:45" if v.startswith("b|") else ("15:00" if "1500" in tgt else "15:30")
        return [T], 1
    scan("64", "Reject", "study64_last_hour.csv", "rule_a", legs64, "day-move rules (top 500)",
         ["a|pc1500->close+night|long_top", "a|day1500->close+night|long_top", "a|day1530->close|ls_rev"])
    scan("64", "Reject", "study64_last_hour.csv", "rule_b", legs64, "15:30-15:45 volume-surge rules",
         ["b|surge>=1.5|close+night|long_down_surges"])

    # ---- study 62: gap cells. The file's t is that of the daily book (the day's events equally weighted, zero on
    # days without events). Its standard error is rebuilt from the reported Sharpe, t and annual return; a cost
    # change moves the book's mean by the change times the share of days with an event.
    d = pd.read_csv(os.path.join(RES, "study62_gaps.csv"))
    d = d[(d.entry != "bench") & d.period.isin(["2020-23", "2024-26"]) & (d.n >= 200) & d.gross_bps.notna()]
    out = []
    for r in d.itertuples():
        cont = ([r.entry] if r.entry in ("09:35", "09:45") else []) + ([r.exit] if r.exit in ("10:30", "12:00") else [])
        na = 2 - len(cont)
        if not cont:
            continue
        h, cmk, cm, cn = split_cost(r.cost_bps, cont, na, 2.5, a_tod)
        N = 252 * (r.tstat / r.sharpe) ** 2 if abs(r.sharpe) > 1e-6 else np.nan
        mg = (1 + r.ann_ret) ** (1 / 252) - 1
        a_ = 126 / r.sharpe ** 2 if abs(r.sharpe) > 1e-6 else np.nan
        disc = 1 - 4 * a_ * mg
        m = (1 - np.sqrt(disc)) / (2 * a_) if np.isfinite(a_) and disc > 0 else np.nan     # arithmetic daily mean
        se = abs(m / r.tstat) * 1e4 if np.isfinite(m) and abs(r.tstat) > 0.3 else np.nan   # bp a day
        share = r.n_days / N if np.isfinite(N) else np.nan
        tm = r.tstat + (r.cost_bps - float(cm)) * share / se
        tnn = r.tstat + (r.cost_bps - float(cn)) * share / se
        out.append((f"{r.entry}->{r.exit}|{r.side}|gap {r.direction} {r.size}|{r.split}", r.period, r.entry,
                    "+".join(cont) + f" marketable, {na} auction", r.n, r.gross_bps, r.cost_bps, r.net_bps, r.tstat,
                    float(cm), r.gross_bps - float(cm), tm, r.gross_bps - float(cn), tnn))
    b = pd.DataFrame(out, columns=["variant", "period", "entry", "orders", "nobs", "g", "c", "n", "t", "cm", "nm", "tm", "nn", "tnn"])
    pv = b.pivot_table(index="variant", columns="period", values=["t", "tm", "nm", "tnn"]).dropna()
    old, new = pv[(pv["t"] >= 2).all(axis=1)], pv[(pv["tm"] >= 2).all(axis=1)]
    newonly = [v for v in new.index if v not in old.index]
    note62 = (f"{len(pv)} cells with a marketable leg and 200+ events in both periods; daily-book t>=2 in both periods: {len(old)} as "
              f"charged, {len(new)} under measured cost, {int((pv['tnn'] >= 2).all(axis=1).sum())} with no price improvement. "
              f"New under measured cost: {'; '.join(newonly[:12]) if newonly else 'none'}")
    keys = newonly[:4] + ["09:45->12:00|short|gap up >10%|none", "09:35->12:00|long|gap down 5-10%|all"]
    for v in dict.fromkeys(keys):
        for r in b[b.variant == v].itertuples():
            row("62", "Reject", r.variant, r.period, r.orders, r.g, r.c, r.n, r.t, r.cm, r.nm, r.tm, r.nn, r.tnn,
                "approx (daily-book t; net bp is per event)", note62, n=r.nobs)

    # ---- studies 85 and 87: timing around the open
    for study, fn, verdict in [("85", "study85_day_short_timing.csv", "Caveat"), ("87", "study87_long_exit_timing.csv", "Reject")]:
        d = pd.read_csv(os.path.join(RES, fn))
        d = d[~d.variant.str.contains("auction cost on all legs") & d.cost_bp.notna() & d.period.isin(["2024-25H1", "2025H2-26"])]
        base = d[d.variant.str.strip().isin(["short open_auction -> close_auction", "long sell at open_auction"])
                 ].set_index("period").cost_bp / 2
        for r in d.itertuples():
            import re
            tt = re.findall(r"\d\d:\d\d", r.variant)
            if not tt:
                continue
            ca = base.get(r.period, 4.7)
            n_auc = 2 - len(tt)
            tq = [t if t in TIMES_TOD else ("09:45" if t < "09:50" else "10:00") for t in tt]
            h85 = (ca - 3.8) / 0.1
            hq = r.cost_bp - n_auc * ca - len(tt) * 4.8                     # model quoted half-spreads paid
            if len(tt) == 2:                                               # split between the two legs by the model's time profile
                w0 = f_tod(tq[0]) / (f_tod(tq[0]) + f_tod("15:55"))
                hq_c = hq * (w0 * float(a_of(a_tod, tq[0], h85)) + (1 - w0) * float(a_of(a_tod, "15:55", h85)))
            else:
                hq_c = hq * float(a_of(a_tod, tq[0], h85))
            cm, cn = n_auc * ca + K_EQ * hq_c + len(tt) * FEE_MEAS, n_auc * ca + hq_c + len(tt) * FEE_MEAS
            if r.variant.strip() in ("short 09:31 -> close_auction", "short 09:35 -> close_auction", "short open_auction -> 15:55",
                                     "long sell at 09:31", "long sell at 09:35", "long sell at 10:00"):
                row(study, verdict, r.variant, r.period, f"{len(tt)} marketable side(s) at {', '.join(tt)}; {n_auc} auction",
                    r.gross_bp, r.cost_bp, r.per_name_net_bp, r.tstat, cm, r.gross_bp - cm,
                    _t(r.gross_bp - cm, r.gross_bp, r.per_name_net_bp, r.tstat), r.gross_bp - cn,
                    _t(r.gross_bp - cn, r.gross_bp, r.per_name_net_bp, r.tstat), "approx (from reported t)",
                    "compare with the auction version of the same trade: " + ("short open_auction -> close_auction net "
                    f"{d[d.variant.str.strip() == 'short open_auction -> close_auction'].set_index('period').per_name_net_bp[r.period]:.1f}"
                    if study == "85" else
                    f"sell at open_auction net {d[d.variant.str.strip() == 'long sell at open_auction'].set_index('period').per_name_net_bp[r.period]:.1f}")
                    + " bp a name; gross, cost and net are per name, t is that of the daily book")

    # ---- studies 201 and 202: daily series (exact t for 2024-26), summary for 2020-23
    x = pd.read_csv(os.path.join(RES, "study201_202_daily.csv"), parse_dates=["date"])
    hk = pd.read_csv(os.path.join(RES, "study201_202_hks.csv"))
    for trade, study, cont, fq, lab in [("r_close", "201", "15:30", f_tod("15:45"), "market buy at 15:30, closing-auction sale"),
                                        ("r_open", "202", "10:00", (f_tod("09:35") + f_tod("12:00")) / 2,
                                         "opening-auction buy, market sale at 10:00")]:
        y = x[x.trade == trade].set_index("date")
        h = ((y.cost - 6.1) / (fq + 0.1)).clip(lower=0)
        aq = a_of(a_tod, cont, h) * (f_tod(cont) / fq if study == "202" else 1.0)
        cm = K_EQ * fq * h * aq + FEE_MEAS + 3.8 + 0.1 * h
        cn = fq * h * aq + FEE_MEAS + 3.8 + 0.1 * h
        for per, sel in [("2024-26", slice(None)), ("2024", "2024"), ("2025", "2025"), ("2026", "2026")]:
            z = y.loc[sel] if isinstance(sel, str) else y
            tt = lambda s_: s_.mean() / s_.std() * np.sqrt(len(s_))
            nm, nn = z.gross - cm.loc[z.index], z.gross - cn.loc[z.index]
            row(study, "Reject", "frozen rule (top 10 of the 500 most traded)", per, lab, z.gross.mean(), z.cost.mean(),
                z.net.mean(), tt(z.net), cm.loc[z.index].mean(), nm.mean(), tt(nm), nn.mean(), tt(nn), "exact (daily series)",
                f"model half-spread at 15:45 for the picks {h.loc[z.index].mean():.1f} bp; the auction side stays at 3.8 + 0.1 x half-spread"
                + ("" if study == "202" else "; with the auction side at core's default (no 2.5 bp margin) the measured net is "
                   f"{nm.mean() + 2.5:.1f} bp (t {tt(nm + 2.5):.2f})"), n=len(z))
        g0 = hk[(hk.tag == "discover_2020_2023") & (hk.trade == trade)]
        g0 = g0[(g0.L == (10 if study == "201" else 40)) & (g0.N == 10)].iloc[0]
        h0 = max((g0.cost_bp - 6.1) / (fq + 0.1), 0)
        aq0 = float(a_of(a_tod, cont, h0)) * (f_tod(cont) / fq if study == "202" else 1.0)
        cm0 = K_EQ * fq * h0 * aq0 + FEE_MEAS + 3.8 + 0.1 * h0
        cn0 = fq * h0 * aq0 + FEE_MEAS + 3.8 + 0.1 * h0
        row(study, "Reject", "frozen rule (top 10 of the 500 most traded)", "2020-23", lab, g0.gross_mean_bp, g0.cost_bp,
            g0.net_mean_bp, g0.net_t, cm0, g0.gross_mean_bp - cm0,
            _t(g0.gross_mean_bp - cm0, g0.gross_mean_bp, g0.net_mean_bp, g0.net_t, g0.gross_t), g0.gross_mean_bp - cn0,
            _t(g0.gross_mean_bp - cn0, g0.gross_mean_bp, g0.net_mean_bp, g0.net_t, g0.gross_t), "approx (from reported t)",
            "selection period" + ("" if study == "202" else "; with the auction side at core's default the measured net is "
                                  f"{g0.gross_mean_bp - cm0 + 2.5:.1f} bp"), n=g0.net_n)

    # ---- study 203: resting limit at the bid (no marketable side)
    d = pd.read_csv(os.path.join(RES, "study203_limit_entry.csv"))
    for r in d[(d.rule == "fill") & d.period.isin(["2020_2023", "2024_2026"])].itertuples():
        row("203", "Reject", "limit buy at the 15:30 bid, closing-auction sale", r.period.replace("_", "-"),
            "resting limit (0.3 bp fee), closing-auction sale", r.gross_bp, r.gross_bp - r.net_bp, r.net_bp, r.net_t,
            r.gross_bp - r.net_bp - (FEE_MODEL - FEE_MEAS), r.net_bp + (FEE_MODEL - FEE_MEAS),
            _t(r.net_bp + 0.2, r.gross_bp, r.net_bp, r.net_t), r.net_bp + 0.2, _t(r.net_bp + 0.2, r.gross_bp, r.net_bp, r.net_t),
            "approx (from reported t)",
            "no marketable side: only the fee changes. The file's non-marketable limit orders support the study's finding "
            "(see study222_limit_orders.csv): fills are followed by a move against the order", n=r.days)

    # ---- studies whose cost was charged on auction orders only, or outside regular hours: not measured by Rule 605
    for study, verdict, what, gross, cost, why in [
        ("10", "Reject", "small caps that fall without news, overnight", "+10 to +14 bp vs the average small cap (t 3-8)", "auction 1.3 + 0.1 x hs + 2.5 per side", "auction"),
        ("19/101/206", "Reject", "SPY / QQQ / SMH overnight hedges of the blend", "hedge costs 2.2-10 bp a night incl. the ETF's own overnight gain", "auction + 2.5 per side on the ETF", "auction"),
        ("20", "Reject", "statistical arbitrage at the auctions", "best variant Sharpe 1.1 in 2024-26, 0 in 2020-23", "auction + 2.5 per side", "auction"),
        ("38", "Reject", "guidance, buyback, target-change event nights", "+1.6 to +21 bp", "auction + 2.5 per side", "auction"),
        ("52", "Reject", "cross-asset signals for sector ETFs", "5-38 bp per sd", "auction + 2.5 per side (8-16 bp round trip)", "auction"),
        ("57", "Reject", "fundamental pairs, 1-5 days", "4-16 bp a trade", "auction + 2.5 per side per leg (~17 bp)", "auction"),
        ("74", "Reject", "earnings-day session before the report", "-2 / +4 bp vs the universe", "9 bp round trip, auctions", "auction"),
        ("98", "Reject", "closing-auction share of volume, overnight", "top minus bottom decile -7 bp (t -2.6, -1.6)", "9 bp round trip, auctions", "auction"),
        ("128", "Leads only", "overnight-return persistence, top decile", "IC 0.03-0.05", "auction + 2.5 per side", "auction"),
        ("205", "Reject", "option-implied signals, 5-day holds", "+4.6 / -4.2 bp a day net excess", "auction 1.3 + 0.1 x hs + 2.5 per side", "auction"),
        ("215", "Reject", "insider buys above $250k, open to close", "+8.7 bp gross excess in 2026-04..12", "9.2 bp round trip, opening and closing auctions", "auction"),
        ("218", "Reject", "limit-on-close bids in small stocks", "17.2 bp a fill", "15.5 bp, closing and opening auctions", "auction"),
        ("34", "Reject", "selling picks in extended hours", "+60 bp give-back avoided", "real extended-hours bid, half-spread about 20 bp", "extended"),
        ("35", "Reject", "buying after-hours drops", "+1.4 to +2.9% on last trades", "real after-hours ask, half-spread 0.3-1.1%", "extended"),
        ("79", "Reject", "after-hours buys of insider filings", "-4% a trade at the ask", "real after-hours spread 2.5-3.2%", "extended"),
        ("96", "Leads only", "entering after the closing cross", "+4 to +26 bp gross", "after-hours spreads", "extended"),
        ("145", "Reject", "selling picks in the premarket", "last trades 25-52 bp above the cross", "premarket half-spread 29-49 bp", "extended"),
        ("214", "Caveat", "evening resting bids 2% below the close", "+120 bp net a fill on the tape", "opening-auction sale", "extended")]:
        R.append(dict(study=study, verdict=verdict, variant=what, period="as reported", order_types=cost, n=np.nan,
                      gross_bp=np.nan, cost_charged_bp=np.nan, net_charged_bp=np.nan, t_charged=np.nan,
                      cost_measured_bp=np.nan, net_measured_bp=np.nan, t_measured=np.nan,
                      net_no_price_improvement_bp=np.nan, t_no_price_improvement=np.nan, t_method="not re-scored",
                      change="not measurable", change_no_pi="not measurable",
                      note=("auction orders on both sides: excluded from Rule 605 as orders 'to be executed at a market opening "
                            "price or a market closing price'" if why == "auction" else
                            "orders received and executed outside regular trading hours are not covered orders") + "; reported: " + gross))
    t = pd.DataFrame(R)
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(3)
    rank = {"sign turns positive; crosses t=2": 0, "crosses t=2": 1, "sign turns positive": 2, "no change": 3, "not measurable": 4}
    t["_o"] = t.change.map(rank)
    first = t.groupby("study")._o.min()
    t["_s"] = t.study.map(first)
    t = t.sort_values(["_s", "study", "variant", "period"], kind="stable").drop(columns=["_o", "_s"])
    t.to_csv(os.path.join(RES, "study222_rescore.csv"), index=False)
    for g, a in a_tod.items():
        print(f"actual/model quoted half-spread, model 15:45 half-spread {H_EDGES[g]:g}-{H_EDGES[g + 1]:g} bp:",
              {k: round(v, 2) for k, v in a.items()})
    return t


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tables"
    if cmd == "fetch":
        fetch()
    elif cmd == "tables":
        tables()
    elif cmd == "model":
        model()
    elif cmd == "rescore":
        rescore()
    elif cmd == "quotes":
        print(quote_sample().groupby("hm").hs_med.describe())
