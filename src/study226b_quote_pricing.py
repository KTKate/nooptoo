"""Study 226B: the confirmation trades of study 226 re-priced against the quoted market shortly before the close.

Why: the audit (src/study226_audit.py, `auction`) found that a $2,000 order is more than 5% of the closing auction
on 92% of the book's entry and exit days, so a fill at the closing print is not a supported assumption. This script
measures what the same trades are worth when bought and sold against the national best bid and offer 10 minutes
before the close. It is a measurement on a period that has already been scored: it cannot change study 226's
verdict; it decides which execution the forward record should assume.
Trades: the 558 PRIMARY confirmation trades of results/study226_trades.csv (signals 2022-01 .. 2026-12) and,
  separately, the 262 of them the $10,000 book takes. Signal, entry and exit days are exactly the study's.
Quotes: Alpaca SIP quotes (national best bid and offer) through src/alpaca_data.py, one fund-day per request, sorted
  from the latest backwards from 5 minutes before the close. For each of 15, 10 and 5 minutes before the close
  (15:45, 15:50, 15:55; on the 11 half days, found from SPY hourly volume, 12:45, 12:50, 12:55): the last quote
  with a time stamp at least 5 seconds before that time, bid > 0, ask >= bid (not crossed). "At least 5 seconds
  old" is read as: stamped at or before 15:49:55. The quote stamped at or before 15:50:00 is stored too.
  Sizes: Alpaca gives round lots until 2025-10 and shares from 2025-11 (checked in `price`); both are put in shares.
Prices: (a) worst: buy at the ask, sell at the bid; (b) measured: buy at midpoint + 0.43 x half-spread, sell at
  midpoint - 0.43 x half-spread (0.43 = effective / quoted spread of $250-5k whole-share market orders at Alpaca's
  wholesalers, price >= $5, study 222; also shown with the ratio of the matching spread band of
  results/study222_cost_table.csv); (c) midpoint. Fees 0.1 bp a side in (a), (b), (c). No other cost.
  Return of a trade = (1 + the study's adjusted-close return, entry close to exit close)
                      x (sell price / raw close of the exit day) / (buy price / raw close of the entry day) - 1.
  The sibling benchmark and the fund-type average stay at closing prices (they are not traded). Control: the same
  excess with each sibling priced at its own midpoint of the same minute on both days (`quotes sibs` fetches them),
  and the siblings' drift from that midpoint to the close next to the fund's.
Book: the study's second book (262 trades). Dollars a year = sum(shares x buy price x return) / 4.997 years,
  shares = floor(2000 / buy price). Accounts as in the audit: S2 = $2,000 a position, $10,000 from 2022-01;
  S3 = a fifth of the account a position, one account from 2017 (its 2017-2021 trades keep the study's prices).
  Cash earns the BIL total return.

    python src/study226b_quote_pricing.py quotes        # the traded funds (cache: data/local/sib226_audit/quotes_226b.parquet)
    python src/study226b_quote_pricing.py quotes sibs   # their siblings on the same days
    python src/study226b_quote_pricing.py price         # all tables
Output: results/study226b_trades.csv, study226b_summary.csv, study226b_by_year.csv, study226b_sensitivity.csv,
        study226b_quotes.csv, study226b_account.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import alpaca_data as A
import study226_audit as Q

RES = Q.RES
K_EQ = 0.43
FEE = 0.1 / 1e4                                  # a side
YEARS = (pd.Timestamp("2026-12-31") - pd.Timestamp("2022-01-01")).days / 365.25
NY = "America/New_York"
MINS = [15, 10, 5]                               # minutes before the close -> labels 45, 50, 55
LAB = {15: 45, 10: 50, 5: 55}
QFN = Q.ap("quotes_226b.parquet")


def half_days():
    """Days on which SPY's 15:00-16:00 volume is below a fifth of its 10:00-11:00 volume (early close at 13:00)."""
    fn = Q.ap("spy_hourly.parquet")
    if os.path.exists(fn):
        b = pd.read_parquet(fn)
    else:
        b = A.bars(["SPY"], "1Hour", "2022-01-01T00:00:00Z", "2027-01-01T00:00:00Z", adjustment="raw")
        b.to_parquet(fn, index=False)
    p = b.assign(day=b.ts.dt.normalize(), h=b.ts.dt.hour).pivot_table(index="day", columns="h", values="v", aggfunc="sum")
    p = p[p[10].notna()]
    return set(p.index[(p[15].fillna(0) / p[10]) < 0.2])


def trades():
    T = Q.study_trades()
    T = T[T.period == "confirmation"].reset_index(drop=True)
    T["book"] = Q.take(T)
    return T


def one_day(t, day, half):
    close = pd.Timestamp(f"{day} {'13:00:00' if half else '16:00:00'}").tz_localize(NY)
    tgt = {m: close - pd.Timedelta(minutes=m) for m in MINS}
    f = lambda x: x.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    p = dict(symbols=t, start=f(pd.Timestamp(f"{day} 09:30:00").tz_localize(NY)), end=f(tgt[5]), limit=10000, feed="sip",
             sort="desc")
    rows = []
    for _ in range(15):
        j = A.get("quotes", p)
        q = (j.get("quotes") or {}).get(t, [])
        rows += q
        if not j.get("next_page_token") or (q and pd.Timestamp(q[-1]["t"]) <= tgt[15] - pd.Timedelta(seconds=5)):
            break
        p["page_token"] = j["next_page_token"]
    out = dict(ticker=t, day=day, half=half, n_quotes=len(rows))
    if not rows:
        return out
    d = pd.DataFrame(rows)
    d["ts"] = pd.to_datetime(d.t, utc=True, format="ISO8601")
    ok = (d.bp > 0) & (d.ap > 0) & (d.ap >= d.bp)
    for m in MINS:
        for lag in (5, 0):
            cut = tgt[m].tz_convert("UTC") - pd.Timedelta(seconds=lag)
            s = d[ok & (d.ts <= cut)]
            k = f"{LAB[m]}_{lag}"
            newer = d.ts > s.ts.iloc[0] if len(s) else True          # crossed or empty quotes passed over
            out[f"skipped_{k}"] = int((~ok & (d.ts <= cut) & newer).sum())
            if len(s):
                r = s.iloc[0]                                       # sorted from the latest backwards
                out.update({f"bp_{k}": r.bp, f"ap_{k}": r.ap, f"bs_{k}": r.bs, f"as_{k}": r["as"],
                            f"age_{k}": (tgt[m].tz_convert("UTC") - r.ts).total_seconds()})
    return out


def sibling_lists(T):
    """Siblings of each trade: from the audit's re-implementation (its 558 confirmation trades are the study's)."""
    M = pd.read_csv(os.path.join(RES, "study226_audit_trades_fresh.csv"))
    M = M[M.period == "confirmation"]
    sib = {(t, s_): x.split() for t, s_, x in zip(M.ticker, M.sig, M.sibs)}
    out = [sib[(t, s_.strftime("%Y-%m-%d"))] for t, s_ in zip(T.ticker, T.sig)]
    assert all(len(o) == n for o, n in zip(out, T.n_sib))
    return out


def cmd_quotes(which="funds"):
    """which = funds (the traded fund on its entry and exit day) or sibs (its siblings on the same two days)."""
    from concurrent.futures import ThreadPoolExecutor
    T = trades()
    hd = half_days()
    print("half days 2022-2026:", sorted(str(x.date()) for x in hd), flush=True)
    have = pd.read_parquet(QFN) if os.path.exists(QFN) else pd.DataFrame(columns=["ticker", "day"])
    got = set(zip(have.ticker, have.day))
    pairs = set(zip(T.ticker, T.entry.dt.strftime("%Y-%m-%d"))) | set(zip(T.ticker, T.exit.dt.strftime("%Y-%m-%d")))
    if which == "sibs":
        for sl, e, x in zip(sibling_lists(T), T.entry.dt.strftime("%Y-%m-%d"), T.exit.dt.strftime("%Y-%m-%d")):
            pairs |= {(m, e) for m in sl} | {(m, x) for m in sl}
    pairs = sorted(pairs - got)
    print("fund-days to fetch:", len(pairs), flush=True)

    def one(x):
        try:
            return one_day(x[0], x[1], pd.Timestamp(x[1]) in hd)
        except RuntimeError as e:
            print("failed", x, str(e)[:100], flush=True)
            return None
    for i in range(0, len(pairs), 100):
        with ThreadPoolExecutor(3) as ex:
            new = [r for r in ex.map(one, pairs[i:i + 100]) if r]
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
        have.to_parquet(QFN, index=False)
        print("quotes", min(i + 100, len(pairs)), "/", len(pairs), flush=True)


# ------------------------------------------------------------------ pricing
def band_ratio():
    """Effective / quoted (notional-weighted) by quoted half-spread band and price panel, study 222."""
    c = pd.read_csv(os.path.join(RES, "study222_cost_table.csv"))
    c = c[(c.series == "APCA") & (c.order_type == "market") & (c.cut == "quoted half-spread bp")]
    edges = [0, 1, 2, 5, 10, 20, 50, 100, np.inf]
    names = ["<1", "1-2", "2-5", "5-10", "10-20", "20-50", "50-100", "100+"]
    tab = {}
    for pop, key in [("$250-5k whole shares, price>=$5", True), ("$250-5k whole shares, price<$5", False)]:
        x = c[c.population == pop].set_index("band")
        tab[key] = [float(x.efq_nw.get(n, np.nan)) if not (n in x.index and x.thin.get(n, 0) == 1) else np.nan for n in names]
    allp = c[c.population == "$250-5k whole shares"].set_index("band").efq_nw

    def ratio(hs_bp, price):
        i = int(np.searchsorted(edges, hs_bp, side="right") - 1)
        i = min(max(i, 0), 7)
        r = tab[price >= 5][i]
        return float(r if np.isfinite(r) else allp.get(names[i], K_EQ))     # thin cells: the all-price band
    return ratio


def priced(T, Qd, lab="50_5", k=K_EQ, ratio=None):
    """One row per trade with buy and sell prices for the three cases at the quote `lab` (minute_lag)."""
    qi = Qd.set_index(["ticker", "day"])
    pa, pr, days = Q.fresh_prices()
    prf, paf = pr.ffill(), pa.ffill()
    sibs = sibling_lists(T)
    rows = []
    for r, sl in zip(T.itertuples(), sibs):
        e, x = qi.loc[(r.ticker, r.entry.strftime("%Y-%m-%d"))], qi.loc[(r.ticker, r.exit.strftime("%Y-%m-%d"))]
        ce, cx = prf.at[r.entry, r.ticker], prf.at[r.exit, r.ticker]
        be, ae, bx, ax = e.get(f"bp_{lab}", np.nan), e.get(f"ap_{lab}", np.nan), x.get(f"bp_{lab}", np.nan), x.get(f"ap_{lab}", np.nan)
        mult = lambda d, s: (100 if pd.Timestamp(d) < pd.Timestamp("2025-11-03") else 1) * s
        row = dict(ticker=r.ticker, sig=r.sig, entry=r.entry, exit=r.exit, close_entry=ce, close_exit=cx,
                   bid_entry=be, ask_entry=ae, bid_exit=bx, ask_exit=ax,
                   ask_size_entry=mult(r.entry, e.get(f"as_{lab}", np.nan)), bid_size_exit=mult(r.exit, x.get(f"bs_{lab}", np.nan)),
                   age_entry=e.get(f"age_{lab}", np.nan), age_exit=x.get(f"age_{lab}", np.nan),
                   usable=bool(np.isfinite(be) and np.isfinite(ae) and np.isfinite(bx) and np.isfinite(ax)))
        me, mx = (be + ae) / 2, (bx + ax) / 2
        he, hx = (ae - be) / 2, (ax - bx) / 2
        row.update(mid_entry=me, mid_exit=mx, hs_entry_bp=he / me * 1e4, hs_exit_bp=hx / mx * 1e4,
                   drift_entry_bp=(ce / me - 1) * 1e4, drift_exit_bp=(cx / mx - 1) * 1e4)
        ke = ratio(row["hs_entry_bp"], me) if ratio and row["usable"] else k
        kx = ratio(row["hs_exit_bp"], mx) if ratio and row["usable"] else k
        for case, buy, sell in [("a", ae, bx), ("b", me + ke * he, mx - kx * hx), ("c", me, mx)]:
            g = (1 + r.gross) * (sell / cx) / (buy / ce) - 1
            row.update({f"buy_{case}": buy, f"sell_{case}": sell, f"gross_{case}": g, f"net_{case}": g - r.bench - 2 * FEE,
                        f"type_{case}": g - r.bench_type - 2 * FEE, f"raw_{case}": g - 2 * FEE})
        # siblings at their own midpoints of the same minute (a sibling without a quote keeps its close)
        de, dx, rb, nq = [], [], [], 0
        for m in sl:
            ke_, kx_ = (m, r.entry.strftime("%Y-%m-%d")), (m, r.exit.strftime("%Y-%m-%d"))
            ce_m, cx_m = prf.at[r.entry, m], prf.at[r.exit, m]
            qe = qi.loc[ke_] if ke_ in qi.index else {}
            qx = qi.loc[kx_] if kx_ in qi.index else {}
            me_m = (qe.get(f"bp_{lab}", np.nan) + qe.get(f"ap_{lab}", np.nan)) / 2
            mx_m = (qx.get(f"bp_{lab}", np.nan) + qx.get(f"ap_{lab}", np.nan)) / 2
            nq += int(np.isfinite(me_m)) + int(np.isfinite(mx_m))
            me_m, mx_m = (me_m if np.isfinite(me_m) else ce_m), (mx_m if np.isfinite(mx_m) else cx_m)
            de.append((ce_m / me_m - 1) * 1e4)
            dx.append((cx_m / mx_m - 1) * 1e4)
            rb.append(paf.at[r.exit, m] / paf.at[r.entry, m] * (mx_m / cx_m) / (me_m / ce_m) - 1)
        row.update(sib_quotes=nq, sib_quotes_wanted=2 * len(sl), sib_drift_entry_bp=float(np.mean(de)),
                   sib_drift_exit_bp=float(np.mean(dx)), bench_mid=float(np.mean(rb)),
                   bench_close_check=float(np.mean([paf.at[r.exit, m] / paf.at[r.entry, m] - 1 for m in sl])))
        rows.append(row)
    P = pd.DataFrame(rows)
    return pd.concat([T.reset_index(drop=True)[["group", "kind", "why", "days", "z", "px_entry", "gross", "bench", "bench_type",
                                                "hs_bp", "cost", "net", "net_type", "nraw", "year", "month", "book"]], P], axis=1)


def summary(D, label, sample):
    """D has net, type, raw, buy columns for one pricing."""
    q = D.entry.dt.to_period("Q").astype(str)
    by = D.groupby("year").net.mean()
    b = D[D.book]
    usd = np.floor(Q.DES["per_position"] / b.buy) * b.buy
    return dict(sample=sample, pricing=label, n=len(D), net_mean=D.net.mean(), net_median=D.net.median(),
                t_month=Q.tstat(D.net, D.month), t_quarter=Q.tstat(D.net, q), net_vs_type=D.type.mean(),
                t_month_type=Q.tstat(D.type, D.month), raw_mean=D.raw.mean(), raw_median=D.raw.median(),
                t_month_raw=Q.tstat(D.raw, D.month), win=(D.net > 0).mean(), win_raw=(D.raw > 0).mean(),
                years_positive=int((by > 0).sum()), **{f"net_{y}": v for y, v in by.items()},
                book_trades=len(b), book_usd_year_after_benchmark=(usd * b.net).sum() / YEARS,
                book_usd_year_after_costs=(usd * b.raw).sum() / YEARS)


def cases(P, sib_mid=False):
    """{label: frame with net, type, raw, buy} for the study's prices and the three quote cases. sib_mid=True: the
    sibling benchmark runs between the siblings' own midpoints of the same minute instead of their closes."""
    base = P[["entry", "exit", "ticker", "year", "month", "book", "z", "bench"]]
    out = {} if sib_mid else {"study (closing prices, 2 x (3.8 + 0.1 x half-spread) bp)":
                              base.assign(net=P.net, type=P.net_type, raw=P.nraw, buy=P.px_entry)}
    for c, lab in [("a", "(a) buy at the ask, sell at the bid"), ("b", "(b) midpoint +/- 0.43 x half-spread"), ("c", "(c) midpoint")]:
        net = P[f"gross_{c}"] - P.bench_mid - 2 * FEE if sib_mid else P[f"net_{c}"]
        out[lab + (", siblings at their midpoints" if sib_mid else "")] = base.assign(net=net, type=P[f"type_{c}"], raw=P[f"raw_{c}"], buy=P[f"buy_{c}"])
    return out


def account(B, pa, days, bil, me, mx, fee, sizing, start):
    """Daily account value. B: trades taken; me, mx: buy price / close and sell price / close per trade (aligned
    with B); fee: cost per side per trade. A position is marked at total-return closes; cash earns BIL."""
    paf = pa.ffill()
    dd = days[(days >= start) & (days <= "2026-12-31")]
    B = B.assign(m_e=np.asarray(me), m_x=np.asarray(mx), fee_=np.asarray(fee))
    ent = {d: g for d, g in B.sort_values(["entry", "z", "ticker"]).groupby("entry")}
    cash, pos, rows = Q.DES["account"], [], []
    for d in dd:
        cash *= 1 + bil.get(d, 0.0)
        for q in pos:
            q["val"] = q["usd"] * paf.at[d, q["t"]] / q["p0"]
        for q in [q for q in pos if q["x"] <= d]:
            cash += q["val"] * q["mx"] * (1 - q["fee"])
            pos.remove(q)
        if d in ent:
            eq = cash + sum(q["val"] for q in pos)
            for r in ent[d].itertuples():
                want = Q.DES["per_position"] if sizing == "fixed" else eq / Q.DES["max_positions"]
                buy = r.px_entry * r.m_e
                sh = np.floor(min(want, cash / (1 + r.fee_)) / buy)
                if sh < 1:
                    continue
                cash -= sh * buy * (1 + r.fee_)
                pos.append(dict(t=r.ticker, x=r.exit, usd=sh * r.px_entry, val=sh * r.px_entry, p0=paf.at[d, r.ticker],
                                mx=r.m_x, fee=r.fee_))
        inv = sum(q["val"] for q in pos)
        rows.append((d, cash + inv, inv))
    a = pd.DataFrame(rows, columns=["date", "value", "invested"]).set_index("date")
    a["ret"] = a.value.pct_change()
    a.iloc[0, a.columns.get_loc("ret")] = a.value.iloc[0] / Q.DES["account"] - 1
    return a


def cmd_price():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    T = trades()
    Qd = pd.read_parquet(QFN)
    print("trades", len(T), " book trades", int(T.book.sum()), " fund-days with quotes fetched", len(Qd),
          " half-day fund-days", int(Qd.half.sum()), " fund-days with no quote at all", int((Qd.n_quotes == 0).sum()))
    # size units: lots before 2025-11-03, shares after
    s = pd.concat([Qd[["day", "as_50_5"]].rename(columns={"as_50_5": "s"}), Qd[["day", "bs_50_5"]].rename(columns={"bs_50_5": "s"})]).dropna()
    early, late = s[s.day < "2025-11-03"].s, s[s.day >= "2025-11-03"].s
    print("quote sizes before 2025-11-03: median %.0f, share that are multiples of 100: %.3f; from 2025-11-03: median %.0f, "
          "multiples of 100: %.3f" % (early.median(), (early % 100 == 0).mean(), late.median(), (late % 100 == 0).mean()))
    P = priced(T, Qd)
    P.round(6).to_csv(os.path.join(RES, "study226b_trades.csv"), index=False)
    nu = int((~P.usable).sum())
    print("trades without a usable quote on the entry or the exit day:", nu)
    P = P[P.usable].reset_index(drop=True)

    # ---- quotes
    rowsq = []
    for lab, d in [("all 558 trades", P), ("262 book trades", P[P.book])]:
        hs = pd.concat([d.hs_entry_bp, d.hs_exit_bp])
        age = pd.concat([d.age_entry, d.age_exit])
        sh = np.floor(Q.DES["per_position"] / d.ask_entry)
        rowsq.append(dict(sample=lab, trade_days=len(hs), spread_bp_median=2 * hs.median(), spread_bp_mean=2 * hs.mean(),
                          spread_bp_p90=2 * hs.quantile(.9), spread_bp_p99=2 * hs.quantile(.99), spread_bp_max=2 * hs.max(),
                          half_spread_bp_median=hs.median(), half_spread_bp_mean=hs.mean(),
                          study_half_spread_bp_median=d.hs_bp.median(), study_half_spread_bp_mean=d.hs_bp.mean(),
                          locked_quotes=int((hs == 0).sum()), spread_above_100bp=int((2 * hs > 100).sum()),
                          quote_age_s_median=age.median(), quote_age_s_p90=age.quantile(.9), quote_older_than_5min=int((age > 300).sum()),
                          order_shares_median=sh.median(), ask_size_entry_median=d.ask_size_entry.median(),
                          bid_size_exit_median=d.bid_size_exit.median(),
                          ask_covers_order_on_entry=(d.ask_size_entry >= sh).mean(), bid_covers_order_on_exit=(d.bid_size_exit >= sh).mean(),
                          both_cover=((d.ask_size_entry >= sh) & (d.bid_size_exit >= sh)).mean(),
                          ask_dollars_entry_median=(d.ask_size_entry * d.ask_entry).median(),
                          bid_dollars_exit_median=(d.bid_size_exit * d.bid_exit).median()))
    for lab, d in [("all 558 trades", P), ("262 book trades", P[P.book])]:
        for side in ["entry", "exit"]:
            x = d[f"drift_{side}_bp"]
            rowsq.append(dict(sample=lab, measure=f"drift from the 15:50 midpoint to the official close, {side} days, bp",
                              n=len(x), mean=x.mean(), median=x.median(), t_month=Q.tstat(x, d.month), share_up=(x > 0).mean(),
                              share_down=(x < 0).mean(), p10=x.quantile(.1), p90=x.quantile(.9)))
    print("sibling quotes found: %d of %d sibling fund-days; bench at closes recomputed equals the file: max |diff| %.1e"
          % (P.sib_quotes.sum(), P.sib_quotes_wanted.sum(), (P.bench_close_check - P.bench).abs().max()))
    for lab, d in [("all 558 trades", P), ("262 book trades", P[P.book])]:
        for side in ["entry", "exit"]:
            for nm, x in [(f"siblings' drift from their 15:50 midpoint to the close, {side} days, bp", d[f"sib_drift_{side}_bp"]),
                          (f"fund drift minus siblings' drift, {side} days, bp", d[f"drift_{side}_bp"] - d[f"sib_drift_{side}_bp"])]:
                rowsq.append(dict(sample=lab, measure=nm, n=len(x), mean=x.mean(), median=x.median(), t_month=Q.tstat(x, d.month),
                                  share_up=(x > 0).mean(), share_down=(x < 0).mean(), p10=x.quantile(.1), p90=x.quantile(.9)))
    QS = pd.DataFrame(rowsq)
    QS.to_csv(os.path.join(RES, "study226b_quotes.csv"), index=False)
    print(QS[QS.trade_days.notna()].dropna(axis=1, how="all").set_index("sample").T.round(3).to_string())
    print(QS[QS.measure.notna()].dropna(axis=1, how="all").round(3).to_string(index=False))

    # ---- results
    C = cases(P)
    C2 = {**C, **cases(P, sib_mid=True)}
    shares = np.floor(Q.DES["per_position"] / P.ask_entry)
    cover = ((P.ask_size_entry >= shares) & (P.bid_size_exit >= shares)).values
    rows = []
    for samp, m in [("all 558 trades", np.ones(len(P), bool)), ("262 book trades", P.book.values),
                    ("trades whose order is covered by the displayed size on both days", cover),
                    ("trades whose order is not covered on one of the days", ~cover)]:
        for lab, D in C2.items():
            rows.append(summary(D[m], lab, samp))
    S = pd.DataFrame(rows)
    S["pass_t_month_above_2"] = S.t_month > 2
    S["pass_4_of_5_years"] = S.years_positive >= 4
    S["pass_book_200_a_year"] = S.book_usd_year_after_benchmark >= 200
    S.to_csv(os.path.join(RES, "study226b_summary.csv"), index=False)
    show = S.copy()
    for c in [c for c in show.columns if c.startswith("net_") or c in ("raw_mean", "raw_median", "win", "win_raw")]:
        show[c] = (100 * show[c]).round(3)
    for samp in show["sample"].unique():
        print("==", samp)
        print(show[show["sample"] == samp].drop(columns="sample").set_index("pricing").T.round(2).to_string())
    by = pd.concat([D.assign(pricing=lab).groupby(["pricing", "year"]).agg(n=("net", "size"), net=("net", "mean"), net_median=("net", "median"),
                                                                            vs_type=("type", "mean"), raw=("raw", "mean"), win=("net", lambda v: (v > 0).mean()))
                    for lab, D in C.items()]).reset_index()
    by.to_csv(os.path.join(RES, "study226b_by_year.csv"), index=False)

    # ---- sensitivity: other minutes, no 5-second lag, band ratio
    sens = []
    ratio = band_ratio()
    for lab, kw in [("15:45, quote 5 s old", dict(lab="45_5")), ("15:50, quote 5 s old (main)", dict(lab="50_5")),
                    ("15:50, latest quote", dict(lab="50_0")), ("15:55, quote 5 s old", dict(lab="55_5")),
                    ("15:50, effective/quoted ratio of the spread band", dict(lab="50_5", ratio=ratio))]:
        X = priced(T, Qd, **kw)
        X = X[X.usable]
        for cse, D in cases(X).items():
            if cse.startswith("study") or (kw.get("ratio") and not cse.startswith("(b)")):
                continue
            r = summary(D, cse, "all 558 trades")
            sens.append(dict(quote=lab, pricing=cse, n=r["n"], net_mean=r["net_mean"], t_month=r["t_month"], raw_mean=r["raw_mean"],
                             win=r["win"], years_positive=r["years_positive"], book_usd_year_after_benchmark=r["book_usd_year_after_benchmark"],
                             book_usd_year_after_costs=r["book_usd_year_after_costs"],
                             half_spread_bp_median=pd.concat([X.hs_entry_bp, X.hs_exit_bp]).median(),
                             drift_entry_bp=X.drift_entry_bp.mean(), drift_exit_bp=X.drift_exit_bp.mean()))
    SE = pd.DataFrame(sens)
    SE.to_csv(os.path.join(RES, "study226b_sensitivity.csv"), index=False)
    print(SE.round(4).to_string(index=False))

    # ---- accounts
    pa, pr, days = Q.fresh_prices()
    bil = pa.pct_change(fill_method=None)["BIL"].fillna(0.0)
    allT = Q.study_trades()
    k = Q.take(allT)
    cont = allT[k].reset_index(drop=True)                              # the audit's continuous book 2017-2026
    key = {(t, s): i for i, (t, s) in enumerate(zip(P.ticker, P.sig))}
    book2 = P[P.book].reset_index(drop=True)
    acc_rows = []
    for lab, c in [("study (closing prices)", None), ("(a) ask / bid", "a"), ("(b) midpoint +/- 0.43 x half-spread", "b"), ("(c) midpoint", "c")]:
        if c is None:
            me2, mx2, fee2 = np.ones(len(book2)), np.ones(len(book2)), book2.cost.values / 2
        else:
            me2, mx2, fee2 = (book2[f"buy_{c}"] / book2.close_entry).values, (book2[f"sell_{c}"] / book2.close_exit).values, np.full(len(book2), FEE)
        a2 = account(book2, pa, days, bil, me2, mx2, fee2, "fixed", "2022-01-01")
        me3, mx3, fee3 = np.ones(len(cont)), np.ones(len(cont)), cont.cost.values / 2
        if c is not None:
            for i, (t, s, per) in enumerate(zip(cont.ticker, cont.sig, cont.period)):
                if per == "confirmation" and (t, s) in key:
                    j = key[(t, s)]
                    me3[i], mx3[i], fee3[i] = P[f"buy_{c}"].iat[j] / P.close_entry.iat[j], P[f"sell_{c}"].iat[j] / P.close_exit.iat[j], FEE
        a3 = account(cont, pa, days, bil, me3, mx3, fee3, "fifth", "2017-01-01")
        for nm, a in [("S2: $2,000 a position, $10,000 from 2022-01", a2), ("S3: a fifth of the account a position, one account from 2017", a3)]:
            x = a[a.index >= "2022-01-01"]
            rf = bil.reindex(x.index)
            p_ = Q.perf(x.ret, rf, nm, "2022-2026", x.invested / x.value)
            p_["pricing"] = lab
            p_["t_excess_over_tbills"] = (x.ret - rf).mean() / (x.ret - rf).std() * np.sqrt(len(x))
            acc_rows.append(p_)
            for y in range(2022, 2027):
                xx = x[x.index.year == y]
                acc_rows.append(dict(Q.perf(xx.ret, rf.reindex(xx.index), nm, str(y), xx.invested / xx.value), pricing=lab))
    AC = pd.DataFrame(acc_rows)
    ref = pd.read_csv(os.path.join(RES, "study226_audit_account.csv"))
    ref = ref[ref.window.isin(["2022-2026"] + [str(y) for y in range(2022, 2027)]) & ref.portfolio.str.match(r"\(a\)|\(b\)|\(c\)")].assign(pricing="")
    AC = pd.concat([AC, ref], ignore_index=True)
    AC.to_csv(os.path.join(RES, "study226b_account.csv"), index=False)
    m5 = AC[AC.window == "2022-2026"].copy()
    for c in ["ret", "ret_ann", "vol", "max_dd", "invested"]:
        m5[c] = (100 * m5[c]).round(1)
    print(m5[["portfolio", "pricing", "ret_ann", "vol", "sharpe", "max_dd", "invested", "t_excess_over_tbills"]].round(2).to_string(index=False))
    yr = AC[AC.window != "2022-2026"].assign(p=lambda d: d.portfolio.str[:3] + " " + d.pricing.str[:12])
    print((100 * yr.pivot(index="window", columns="p", values="ret")).round(1).to_string())


if __name__ == "__main__":
    globals()["cmd_" + sys.argv[1]](*sys.argv[2:])
