"""Study 214: can a small account earn the after-hours rebound by resting low limit bids?

Question: study 35 found that liquid non-earnings stocks whose last trade at 17:00 was 2-10% below the 16:00 close
opened the next morning 2-3% above that trade, but buying at the ask lost money. The gain went to whoever owned the
bid that was hit. Would a resting limit buy at X% below the close (placed 16:05, cancelled 19:55, extended hours on;
variant placed 04:00, cancelled 09:25) have been filled by real trades a resting order could receive, and what do the
filled orders earn to the next opening auction?

Data (all Alpaca SIP, read-only GET on data endpoints; caches under data/local/ahticks/):
  d1.parquet        daily bars 2023-10 .. 2026-12, raw and adjustment=all (official close, open, split/dividend factor)
                    for the panel's common stocks; universe of a day = raw close > $5, 20-day median dollar volume
                    before the day > $5M
  bars30/<day>      30-minute raw bars 16:00 (day) .. 09:30 (next day) for the universe (all trading days)
  trades/, tsum/    step 1a: every SIP trade at least 2% below the close in the order windows for the symbol-sessions
                    whose 30-minute bar low is at least 2% below the close (18 sample days)
  check/            step 1b: full order-window trades for 150 random universe names on the same days (bar lows ignore
                    odd lots, so the bar screen misses most small prints; this sample is unbiased)
  pool/<day>        step 2: full order-window trades for the names a book could hold that night (pools below)
  open/<day>        primary-exchange opening cross for filled names (alpaca_data._official)
Design:
  Step 1 (feasibility): 18 sample days (14 from 2024-01..2026-09, 4 from 2026-10..12, seed 214). Every print at least
  2% below the close is classified: "reachable" = executed on an exchange (not FINRA ADF/TRF code D) with conditions
  only from {regular settlement, T extended hours, I odd lot, F intermarket sweep}; everything else (off-exchange,
  average price W, derivatively priced 4, prior reference price P, late / out of sequence U Z L, contingent V 7,
  crosses and official prints) cannot be received by a resting bid.
  Step 2 (fill model): bid = close x (1 - X) rounded down to a cent, X in {2, 3, 5}%. Filled only if a reachable
  trade prints strictly below the bid inside the window (evening 16:05-19:55, premarket 04:00-09:25); filled at the
  bid, for at most the printed size (order = floor($400 / bid) shares). Excluded before the order: names reporting
  earnings that evening or next morning, names with a split or a dividend above 0.3% effective next morning, price
  above $400. Exit at the next official opening cross; cost 1.3 + 0.1 x half-spread + 2.5 bp.
  Names per night (all known at order time): rand = 200 random eligible names (the unbiased estimate for any bid);
  thin = 40 lowest dollar volume; volt = 40 highest 20-day volatility; freq = 40 with the most nights in the past 60
  whose 30-minute bar low was 2% below the close in that session (ties to the lower dollar volume).
  The book is the top 20 of a rule (20 bids of $400). Names with more than 5,000 session trades are fetched only around
  their flagged bars, stopping once the order is filled at every X (no fetch and "not filled" when no bar is flagged).
  Nights are fetched in three interleaved thirds (every third trading day); only complete thirds are analysed
  (run of 2026-12-20: third 0 only, 246 nights = 124 choice + 122 confirmation, about 6,500 requests).
  Protocol: X, session and rule chosen on 2024-01..2025-06 (among settings meeting the pass tests, the highest dollars
  per night), frozen in results/study214_frozen.json, confirmed once on 2025-07..2026-12.
  Pass: net gain per fill > 3 x cost, t > 2 (clustered by day), >= 2 fills a week for the book, positive in each
  confirmation half-year. The choice table and the all-settings confirmation table use the Alpaca daily-bar open as
  the exit; the frozen book is re-priced at the official opening cross. For the frozen book the last NBBO quote
  before the first print below the bid shows whether the print was at the bid, at the ask or inside the spread.
  replicate35 rebuilds study 35's 17:00 event from the 30-minute bars to cover 2026-10..12.
Not knowable from the tape: queue position, whether the venue holding an Alpaca order would have seen the trade
(Alpaca sends orders to wholesalers, and there is no trade-through protection outside regular hours), and Alpaca's
paper account does not simulate these fills.

    python src/study214_ah_bids.py daily | screen sample|all | trades sample | check | step1
                                   pools [thirds, e.g. 0 or 0,1,2] | step2 | confirm | replicate35
Output: results/study214_step1_classes.csv, _step1_exchange_cond.csv (screened sessions), _step1_random.csv,
        _step1_random_classes.csv (random names), study214_step2.csv (choice period), study214_frozen.json,
        study214_confirm.csv (all settings, all periods), study214_confirm_frozen.csv (frozen book, official cross),
        study214_book.csv (frozen-book fills), study214_quote_side.csv, study214_fills.parquet,
        study214_study35_check.csv
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import alpaca_data as A

RES = os.path.join(A.ROOT, "results")
DIR = os.path.join(A.LOCAL, "ahticks")
for sub in ["bars30", "trades", "tsum", "check", "open", "pool"]:
    os.makedirs(os.path.join(DIR, sub), exist_ok=True)
D1 = os.path.join(DIR, "d1.parquet")
HALF_DAYS = {"2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27",
             "2026-12-24"}
START, SPLIT, END = "2024-01-02", "2025-07-01", "2026-12-17"
XS = [0.02, 0.03, 0.05]
SESS = {"eve": ("16:05", "19:55"), "pre": ("04:00", "09:25")}
VARS = {"eve": "eve", "pre": "pre", "pre5": "pre"}             # pre5: premarket prints from 04:05 only (sensitivity)
HEAVY = 5000
OK_COND = {"@", "T", "I", "F"}
NOTIONAL, BOOK = 400.0, 20
PAGE_CAP = 12


def utc(ts):
    return pd.Timestamp(ts).tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def et(s):
    return pd.to_datetime(s, utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)


# ------------------------------------------------------------------ daily bars and universe
def fetch_daily():
    from core import load_panel, stock_cols
    P = load_panel()
    cols = stock_cols(P)
    mx = P["dv"][cols].loc["2023-10":].rolling(20, min_periods=5).median().max()
    cand = sorted(set(mx[mx > 3e6].index) | {"SPY"})
    del P
    print("candidates", len(cand), flush=True)

    def one(job):
        syms, adj = job
        p = dict(symbols=",".join(syms), timeframe="1Day", start="2023-10-01", end="2026-12-18T23:00:00Z", limit=10000,
                 adjustment=adj, feed="sip", sort="asc")
        rows = []
        while True:
            j = A.get("bars", p)
            for s, bl in (j.get("bars") or {}).items():
                rows += [(s, b["t"][:10], b["o"], b["c"], b["v"]) for b in bl]
            if not j.get("next_page_token"):
                return pd.DataFrame(rows, columns=["ticker", "date", "o", "c", "v"])
            p["page_token"] = j["next_page_token"]
    groups = [cand[i:i + 100] for i in range(0, len(cand), 100)]
    with ThreadPoolExecutor(6) as ex:
        raw = pd.concat(ex.map(one, [(g, "raw") for g in groups]), ignore_index=True)
        adj = pd.concat(ex.map(one, [(g, "all") for g in groups]), ignore_index=True)
    d = raw.merge(adj[["ticker", "date", "o", "c"]], on=["ticker", "date"], suffixes=("", "_adj"))
    d["date"] = pd.to_datetime(d.date)
    d.sort_values(["ticker", "date"]).to_parquet(D1, index=False)
    print("daily rows", len(d), "tickers", d.ticker.nunique(), d.date.min(), d.date.max())


_D = None


def daily():
    """Long daily table with the universe flag and next-day fields."""
    global _D
    if _D is not None:
        return _D
    d = pd.read_parquet(D1).sort_values(["ticker", "date"]).reset_index(drop=True)
    days = np.sort(d.date[d.ticker == "SPY"].unique())
    d = d[d.date.isin(days)]
    g = d.groupby("ticker", sort=False)
    d["dv"] = d.c * d.v
    d["adv"] = g.dv.transform(lambda x: x.rolling(20, min_periods=10).median().shift(1))
    d["vol20"] = g.c_adj.transform(lambda x: np.log(x / x.shift(1)).rolling(20, min_periods=10).std().shift(1))
    nxt = pd.Series(days[1:], index=days[:-1])
    d["d1"] = d.date.map(nxt)
    d["date_next"] = g.date.shift(-1)
    for k in ["o", "o_adj", "c", "c_adj"]:
        d[k + "1"] = g[k].shift(-1)
    ok = d.date_next == d.d1                                   # the stock traded on the next market day
    for k in ["o1", "o_adj1", "c1", "c_adj1"]:
        d.loc[~ok, k] = np.nan
    d["f"] = d.c_adj / d.c                                      # cumulative split and dividend factor
    d["f1"] = d.c_adj1 / d.c1
    d["ca"] = d.f1 / d.f - 1                                    # corporate action between close(d) and open(d+1)
    d["r_co"] = d.o_adj1 / d.c_adj - 1                          # close -> next open, total return
    d["univ"] = (d.c > 5) & (d.adv > 5e6) & (d.ticker != "SPY")
    _D = d
    return d


def trading_days(mode="all"):
    d = daily()
    days = [x for x in np.sort(d.date.unique()) if pd.Timestamp(START) <= x <= pd.Timestamp(END)
            and str(x)[:10] not in HALF_DAYS]
    days = [pd.Timestamp(x) for x in days]
    if mode == "all":
        return days
    if mode == "third":                                         # systematic 1-in-3 sample (request budget)
        return days[::3]
    rng = np.random.default_rng(214)
    old = [x for x in days if x < pd.Timestamp("2026-10-01")]
    new = [x for x in days if x >= pd.Timestamp("2026-10-01")]
    pick = sorted([old[i] for i in rng.choice(len(old), 14, replace=False)] +
                  [new[i] for i in rng.choice(len(new), 4, replace=False)])
    return pick


def earnings_pairs():
    """(ticker, day) pairs where the name reports on the evening of day or the morning after."""
    import store
    E = store.read("earnings")[["symbol", "date"]].dropna()
    E["date"] = pd.to_datetime(E.date)
    d = daily()
    days = np.sort(d.date.unique())
    i = np.searchsorted(days, E.date.values)
    out = set()
    for s, k, dt in zip(E.symbol, i, E.date.values):
        if k < len(days):
            out.add((s, days[k]))                 # report on day k (or the next market day after a weekend date)
            if k > 0:
                out.add((s, days[k - 1]))         # report before the open of day k
    return out


# ------------------------------------------------------------------ 30-minute screen
def screen_day(day):
    fn = os.path.join(DIR, "bars30", f"{day.date()}.parquet")
    if os.path.exists(fn):
        return 0
    d = daily()
    x = d[(d.date == day) & d.univ]
    d1 = x.d1.iloc[0]
    syms = sorted(x.ticker)
    p0 = dict(timeframe="30Min", start=utc(f"{day.date()} 16:00"), end=utc(f"{pd.Timestamp(d1).date()} 09:29"),
              limit=10000, adjustment="raw", feed="sip", sort="asc")
    rows, nreq = [], 0
    for i in range(0, len(syms), 500):
        p = dict(p0, symbols=",".join(syms[i:i + 500]))
        while True:
            j = A.get("bars", p)
            nreq += 1
            for s, bl in (j.get("bars") or {}).items():
                rows += [(s, b["t"], b["l"], b["c"], b["v"], b["n"]) for b in bl]
            if not j.get("next_page_token"):
                break
            p["page_token"] = j["next_page_token"]
    b = pd.DataFrame(rows, columns=["ticker", "t", "l", "c", "v", "n"])
    b["ts"] = et(b.t)
    hm = b.ts.dt.hour * 100 + b.ts.dt.minute
    b["sess"] = np.where((b.ts.dt.normalize() == day) & (hm >= 1600) & (hm < 2000), "eve",
                         np.where((b.ts.dt.normalize() == pd.Timestamp(d1)) & (hm >= 400) & (hm < 930), "pre", ""))
    b = b[b.sess != ""].drop(columns="t")
    b["day"] = day
    b.to_parquet(fn, index=False)
    return nreq


def run_screen(mode):
    days = trading_days(mode)
    todo = [x for x in days if not os.path.exists(os.path.join(DIR, "bars30", f"{x.date()}.parquet"))]
    print("screen days", len(todo), flush=True)
    for i in range(0, len(todo), 20):
        with ThreadPoolExecutor(5) as ex:
            n = sum(ex.map(screen_day, todo[i:i + 20]))
        print("screen", min(i + 20, len(todo)), "/", len(todo), "requests", n, flush=True)


def flagged(day, earn=None):
    """Symbol-sessions of the day with a 30-minute bar low at least 2% below the close inside the order window."""
    d = daily()
    b = pd.read_parquet(os.path.join(DIR, "bars30", f"{day.date()}.parquet"))
    x = d[(d.date == day) & d.univ][["ticker", "c", "d1", "ca", "o1"]].rename(columns={"c": "close"})
    b = b.merge(x, on="ticker")
    b = b[b.l <= b.close * 0.98]
    hm = b.ts.dt.hour * 100 + b.ts.dt.minute
    b = b[~((b.sess == "pre") & (hm >= 930))]
    g = b.groupby(["ticker", "sess"]).agg(t0=("ts", "min"), t1=("ts", "max"), low=("l", "min"), close=("close", "first"),
                                          d1=("d1", "first"), ca=("ca", "first")).reset_index()
    g["t1"] = g.t1 + pd.Timedelta(minutes=30)
    g["ca"] = g.ca.fillna(0)
    g = g[g.ca.abs() < 0.2]                                           # splits: prices not comparable
    g = g[~((g.sess == "pre") & (g.ca.abs() > 0.003))]                # ex-dividend mornings
    g = g[g.low > 0.5 * g.close]                                      # bad prints / unknown splits
    if earn is not None:
        g = g[[(t, np.datetime64(day)) not in earn for t in g.ticker]]
    return g


# ------------------------------------------------------------------ trades
def classify(x, c):
    c = set(c) - {" "}
    if x == "D":
        return "off-exchange (FINRA/TRF)"
    if c <= OK_COND and "T" in c:
        return "reachable"
    if c & {"W"}:
        return "average price"
    if c & {"4"}:
        return "derivatively priced"
    if c & {"P"}:
        return "prior reference price"
    if c & {"U", "Z", "L", "G"}:
        return "late / out of sequence"
    if c & {"V", "7"}:
        return "contingent"
    if c & {"X", "6", "O", "5", "M", "Q", "9"}:
        return "cross / official print"
    return "other condition"


def fetch_trades(syms, a, b, thr, cap=PAGE_CAP, stop=None):
    """All trades of the symbols in [a, b) (ET, naive), one paginated multi-symbol request.
    thr: dict symbol -> price; only trades at or below it are kept. stop(rows): optional early stop (one symbol).
    Returns (rows per symbol, trade count per symbol, pages, set of symbols that may be incomplete)."""
    syms = sorted(syms)
    p = dict(symbols=",".join(syms), start=utc(a), end=utc(b - pd.Timedelta(microseconds=1)), limit=10000, feed="sip",
             sort="asc")
    rows, n, pages, last = {s: [] for s in syms}, {s: 0 for s in syms}, 0, ""
    while True:
        j = A.get("trades", p)
        pages += 1
        for s, tr in (j.get("trades") or {}).items():
            n[s] += len(tr)
            last = max(last, s)
            rows[s] += [(z["t"], z["x"], z["p"], z["s"], "".join(z.get("c") or []), z.get("u", "")) for z in tr
                        if z["p"] <= thr[s]]
        if not j.get("next_page_token") or (stop is not None and stop(rows[syms[0]])):
            return rows, n, pages, set()
        if pages >= cap:
            return rows, n, pages, {s for s in syms if s >= last}
        p["page_token"] = j["next_page_token"]


def bid_px(close, X):
    return np.floor(close * (1 - X) * 100 + 1e-6) / 100


def stop_rule(close, bar_low, t_min):
    """Early stop for a busy name: every bid level a bar-eligible print went through is filled in full by reachable
    prints at or after t_min (UTC string)."""
    lv = [(bid_px(close, X), np.floor(NOTIONAL / bid_px(close, X))) for X in XS]
    lv = [(b, q) for b, q in lv if bar_low < b - 1e-9]

    def stop(rows):
        for b, q in lv:
            got = sum(z[3] for z in rows if z[0] >= t_min and z[2] < b - 1e-9 and classify(z[1], z[4]) == "reachable")
            if got < q:
                return False
        return True
    return stop


def session_window(day, d1, sess):
    base = day if sess == "eve" else pd.Timestamp(d1)
    return [pd.Timestamp(f"{base.date()} {h}") for h in SESS[sess]]


def bar_counts(day):
    """Trades per (ticker, session) according to the 30-minute bars (used to pack symbols into requests)."""
    b = pd.read_parquet(os.path.join(DIR, "bars30", f"{day.date()}.parquet"), columns=["ticker", "sess", "n"])
    return b.groupby(["ticker", "sess"]).n.sum()


def pack(names, est, big=7000, max_names=150):
    """Group symbols so that each request batch holds about `big` trades; larger names go alone."""
    groups, cur, tot = [], [], 0
    for s in sorted(names, key=lambda z: est.get(z, 0)):
        e = est.get(s, 0)
        if e > big:
            groups.append([s])
            continue
        if cur and (tot + e > big or len(cur) >= max_names):
            groups.append(cur)
            cur, tot = [], 0
        cur.append(s)
        tot += e
    if cur:
        groups.append(cur)
    return groups


def fetch_sessions(day, d1, names_by_sess, close, tight=None, lean=False):
    """Order-window trades for the named symbols of each session, packed into multi-symbol requests.
    close: dict ticker -> official close. tight: dict (ticker, sess) -> (t0, t1, bar_low) from the bar screen.
    lean=False: full windows, except names with more than 7,000 trades and a flagged bar (flagged bars only).
    lean=True (step 2): names above HEAVY session trades are fetched around their flagged bars with an early stop,
    and not at all when no bar is flagged.
    Returns (trade rows, summary rows, number of requests)."""
    bc = bar_counts(day)
    tight = tight or {}
    jobs, skipped = [], []
    for sess, names in names_by_sess.items():
        wa, wb = session_window(day, d1, sess)
        est = {s: int(bc.get((s, sess), 0)) for s in names}
        if lean:
            heavy = [s for s in names if est[s] > HEAVY]
            for s in heavy:
                if (s, sess) in tight:
                    t0, t1, low = tight[(s, sess)]
                    tm = (wa + pd.Timedelta(minutes=5)) if sess == "pre" else wa
                    if max(wa, t0) < min(wb, t1):
                        jobs.append((sess, [s], max(wa, t0), min(wb, t1), "tight", stop_rule(close[s], low, utc(tm)[:19])))
                        continue
                skipped.append((s, sess))
            names = [s for s in names if est[s] <= HEAVY]
        for g in pack(names, est):
            a, b, mode = wa, wb, "full"
            if not lean and len(g) == 1 and est[g[0]] > 7000 and (g[0], sess) in tight:
                a, b, mode = max(wa, tight[(g[0], sess)][0]), min(wb, tight[(g[0], sess)][1]), "tight"
            if a < b:
                jobs.append((sess, g, a, b, mode, None))

    def one(job):
        sess, g, a, b, mode, stop = job
        try:
            return (job,) + fetch_trades(g, a, b, {s: close[s] * 0.98 for s in g}, stop=stop)
        except RuntimeError as e:
            print("trade err", day.date(), g[:3], e, flush=True)
            return job, {s: [] for s in g}, {s: -1 for s in g}, 0, set(g)
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, jobs))
    out, summ, nreq = [], [(s, sess, close[s], 0, False, 0, "nofetch") for s, sess in skipped], 0
    for (sess, g, a, b, mode, stop), rows, n, pages, trunc in res:
        nreq += pages
        for s in g:
            summ.append((s, sess, close[s], n[s], s in trunc, len(rows[s]), mode))
            out += [(s, sess) + z for z in rows[s]]
    t = pd.DataFrame(out, columns=["ticker", "sess", "t", "x", "p", "s", "cond", "u"])
    t["ts"] = et(t.t) if len(t) else pd.Series(dtype="datetime64[ns]")
    t["day"] = day
    sm = pd.DataFrame(summ, columns=["ticker", "sess", "close", "n_trades", "truncated", "n_sub", "mode"])
    sm["day"] = day
    return t.drop(columns="t"), sm, nreq


def trades_day(day, earn):
    fn = os.path.join(DIR, "trades", f"{day.date()}.parquet")
    if os.path.exists(fn):
        return 0
    g = flagged(day, earn)
    names = {sess: sorted(x.ticker) for sess, x in g.groupby("sess")}
    tight = {(r.ticker, r.sess): (r.t0, r.t1, r.low) for r in g.itertuples(index=False)}
    t, sm, nreq = fetch_sessions(day, g.d1.iloc[0], names, dict(zip(g.ticker, g.close)), tight)
    sm = sm.merge(g[["ticker", "sess", "low"]].rename(columns={"low": "bar_low"}), on=["ticker", "sess"])
    sm.to_parquet(os.path.join(DIR, "tsum", f"{day.date()}.parquet"), index=False)
    t.to_parquet(fn, index=False)
    return nreq


def run_trades(mode, order="time"):
    earn = earnings_pairs()
    days = [x for x in trading_days(mode) if os.path.exists(os.path.join(DIR, "bars30", f"{x.date()}.parquet"))]
    todo = [x for x in days if not os.path.exists(os.path.join(DIR, "trades", f"{x.date()}.parquet"))]
    if order == "shuffle":
        todo = [todo[i] for i in np.random.default_rng(2140).permutation(len(todo))]
    print("trade days", len(todo), flush=True)
    tot = 0
    for k, day in enumerate(todo):
        tot += trades_day(day, earn)
        if k % 10 == 9 or k == len(todo) - 1:
            print("trades", k + 1, "/", len(todo), "requests", tot, flush=True)


def run_check(n_names=150):
    """Full-session trades for random universe names on the sample days: how many sub-close reachable prints does
    the 30-minute bar screen miss (bar lows ignore odd lots)? Names with more than 20,000 session trades are skipped."""
    earn = earnings_pairs()
    d = daily()
    rng = np.random.default_rng(215)
    for day in trading_days("sample"):
        fn = os.path.join(DIR, "check", f"{day.date()}.parquet")
        if os.path.exists(fn):
            continue
        x = d[(d.date == day) & d.univ & (d.ca.abs() < 0.003) & d.o1.notna()]
        x = x[[(t, np.datetime64(day)) not in earn for t in x.ticker]]
        x = x.iloc[np.sort(rng.choice(len(x), n_names, replace=False))]
        bc = bar_counts(day)
        names = {s: [t for t in x.ticker if bc.get((t, s), 0) <= 20000] for s in SESS}
        t, sm, nreq = fetch_sessions(day, x.d1.iloc[0], names, dict(zip(x.ticker, x.c)))
        t.to_parquet(fn, index=False)
        sm.to_parquet(fn.replace(".parquet", "_sum.parquet"), index=False)
        print("check", day.date(), len(sm), "symbol-sessions", len(t), "sub-close prints", nreq, "requests", flush=True)


def load_trades(days):
    parts, sums = [], []
    for x in days:
        fn = os.path.join(DIR, "trades", f"{x.date()}.parquet")
        if os.path.exists(fn):
            parts.append(pd.read_parquet(fn))
            sums.append(pd.read_parquet(os.path.join(DIR, "tsum", f"{x.date()}.parquet")))
    t = pd.concat([p for p in parts if len(p)], ignore_index=True)
    t = t[t.u.fillna("") == ""]                                        # drop cancelled / corrected records
    t["cls"] = [classify(x, c) for x, c in zip(t.x, t.cond)]
    t["reach"] = t.cls == "reachable"
    return t, pd.concat(sums, ignore_index=True)


# ------------------------------------------------------------------ step 1
PERIODS = [("all", "2024-01-01", "2026-12-31"), ("2024", "2024-01-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"),
           ("2026 Jan-Sep", "2026-01-01", "2026-09-30"), ("2026 Oct-Dec", "2026-10-01", "2026-12-31")]


def step1():
    days = trading_days("sample")
    pd.set_option("display.width", 250)
    # (a) screened symbol-sessions: every print at least 2% below the close
    t, s = load_trades(days)
    t = t.merge(s[["day", "ticker", "sess", "close"]], on=["day", "ticker", "sess"])
    t["depth"] = t.p / t.close - 1
    t["odd"] = t.cond.str.contains("I")
    print("sample days", len(days), [str(x.date()) for x in days])
    print("screened symbol-sessions", len(s), "truncated", int(s.truncated.sum()), "with a sub-close print", int((s.n_sub > 0).sum()))
    c = t.groupby("cls").agg(prints=("p", "size"), shares=("s", "sum"), median_size=("s", "median"),
                             median_depth=("depth", "median")).sort_values("prints", ascending=False)
    c["share_prints"] = c.prints / c.prints.sum()
    c["share_shares"] = c.shares / c.shares.sum()
    c.to_csv(os.path.join(RES, "study214_step1_classes.csv"))
    print(c.round(3).to_string())
    e = t.groupby(["x", "cond"]).agg(prints=("p", "size"), shares=("s", "sum"), reach=("reach", "first")).sort_values(
        "prints", ascending=False)
    e.to_csv(os.path.join(RES, "study214_step1_exchange_cond.csv"))
    # (b) random names, full order windows: unbiased by name
    cf = sorted(os.listdir(os.path.join(DIR, "check")))
    k = pd.concat([pd.read_parquet(os.path.join(DIR, "check", f)) for f in cf if not f.endswith("_sum.parquet")])
    ks = pd.concat([pd.read_parquet(os.path.join(DIR, "check", f)) for f in cf if f.endswith("_sum.parquet")])
    k = k[k.u.fillna("") == ""].merge(ks[["day", "ticker", "sess", "close"]], on=["day", "ticker", "sess"])
    k["cls"] = [classify(x, c) for x, c in zip(k.x, k.cond)]
    k["reach"] = k.cls == "reachable"
    k["odd"] = k.cond.str.contains("I")
    k["usd"] = k.p * k.s
    k["below_bid2"] = k.reach & (k.p < bid_px(k.close, 0.02) - 1e-9)
    ev = k.groupby(["day", "ticker", "sess"]).agg(
        sub=("p", "size"), reach=("reach", "sum"), fill2=("below_bid2", "sum"),
        reach_sh=("s", lambda v: v[k.loc[v.index, "reach"]].sum())).reset_index()
    ev = ks.merge(ev, on=["day", "ticker", "sess"], how="left").fillna({"sub": 0, "reach": 0, "fill2": 0, "reach_sh": 0})
    fl = pd.concat([flagged(x).assign(day=x) for x in days])[["day", "ticker", "sess"]].assign(flag=True)
    ev = ev.merge(fl, on=["day", "ticker", "sess"], how="left")
    ev["flag"] = ev.flag.fillna(False).astype(bool)
    rows = []
    for tag, lo, hi in PERIODS:
        for sess in SESS:
            x = ev[(ev.day >= lo) & (ev.day <= hi) & (ev.sess == sess)]
            kk = k[(k.day >= lo) & (k.day <= hi) & (k.sess == sess)]
            r = kk[kk.reach]
            sub = x[x["sub"] > 0]
            rows.append(dict(period=tag, sess=sess, days=x.day.nunique(), name_sessions=len(x),
                             with_sub_close_print=len(sub), with_reachable_print=int((sub.reach > 0).sum()),
                             reachable_share_events=(sub.reach > 0).mean(), share_of_all_name_sessions=(x.reach > 0).mean(),
                             fill_2pct_share_of_name_sessions=(x.fill2 > 0).mean(),
                             prints=len(kk), reachable_share_prints=kk.reach.mean(),
                             reachable_share_shares=r.s.sum() / max(kk.s.sum(), 1),
                             reach_median_size=r.s.median(), reach_odd_lot_share=r.odd.mean(), reach_median_usd=r.usd.median(),
                             event_median_reach_shares=sub.reach_sh[sub.reach > 0].median(),
                             event_median_reach_prints=sub.reach[sub.reach > 0].median(),
                             bar_screen_catches=((x.reach > 0) & x.flag).sum() / max((x.reach > 0).sum(), 1)))
    o = pd.DataFrame(rows)
    o.to_csv(os.path.join(RES, "study214_step1_random.csv"), index=False)
    print(o.round(3).to_string(index=False))
    kc = k.groupby(["sess", "cls"]).agg(prints=("p", "size"), shares=("s", "sum"), median_size=("s", "median"))
    kc["share_prints"] = kc.prints / kc.groupby("sess").prints.transform("sum")
    kc.to_csv(os.path.join(RES, "study214_step1_random_classes.csv"))
    print(kc.round(3).to_string())
    print(k[k.reach].groupby("x").agg(prints=("p", "size"), shares=("s", "sum")).sort_values("prints", ascending=False).head(10).T.to_string())
    f = k[k.below_bid2].sort_values("ts").groupby(["day", "ticker", "sess"]).first()
    print("venue of the first print below the 2% bid:", f.x.value_counts().head(8).to_dict())


# ------------------------------------------------------------------ step 2: pools
def hit_counts():
    """Per session: nights in the previous 60 (before the order day) on which the name's 30-minute bar low was at
    least 2% below the close. Index day, columns ticker."""
    days = [x for x in trading_days("all") if os.path.exists(os.path.join(DIR, "bars30", f"{x.date()}.parquet"))]
    parts = []
    for x in days:
        b = pd.read_parquet(os.path.join(DIR, "bars30", f"{x.date()}.parquet"), columns=["ticker", "sess", "l"])
        g = b.groupby(["ticker", "sess"], as_index=False).l.min()
        g["day"] = x
        parts.append(g)
    b = pd.concat(parts, ignore_index=True)
    d = daily()
    b = b.merge(d[["date", "ticker", "c"]].rename(columns={"date": "day"}), on=["day", "ticker"])
    b = b[b.l <= 0.98 * b.c]
    out = {}
    for sess in SESS:
        w = b[b.sess == sess].assign(h=1.0).pivot(index="day", columns="ticker", values="h").reindex(days).fillna(0.0)
        out[sess] = w.rolling(60, min_periods=20).sum().shift(1)
    return out


def pool_members(day, cnt, earn):
    d = daily()
    x = d[(d.date == day) & d.univ & (d.ca.fillna(0).abs() <= 0.003) & (d.c <= 400)]
    x = x[[(t, np.datetime64(day)) not in earn for t in x.ticker]].sort_values("ticker")
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    parts = [x.iloc[rng.permutation(len(x))[:200]].assign(pool="rand"), x.sort_values("adv").head(40).assign(pool="thin"),
             x.sort_values("vol20", ascending=False).head(40).assign(pool="volt")]
    for sess in SESS:
        if day in cnt[sess].index and cnt[sess].loc[day].notna().any():
            y = x.assign(cnt=cnt[sess].loc[day].reindex(x.ticker).fillna(0).values)
            parts.append(y.sort_values(["cnt", "adv"], ascending=[False, True]).head(40).assign(pool=f"freq_{sess}"))
    m = pd.concat(parts, ignore_index=True)
    m["rank"] = m.groupby("pool").cumcount()
    m["day"] = day
    return m[["day", "ticker", "pool", "rank", "c", "d1"]]


def pool_day(day, cnt, earn):
    fn = os.path.join(DIR, "pool", f"{day.date()}.parquet")
    if os.path.exists(fn):
        return 0
    m = pool_members(day, cnt, earn)
    names = {sess: sorted(set(m.ticker[m.pool.isin(["rand", "thin", "volt", f"freq_{sess}"])])) for sess in SESS}
    g = flagged(day)
    tight = {(r.ticker, r.sess): (r.t0, r.t1, r.low) for r in g.itertuples(index=False)}
    t, sm, nreq = fetch_sessions(day, m.d1.iloc[0], names, dict(zip(m.ticker, m.c)), tight, lean=True)
    sm.to_parquet(fn.replace(".parquet", "_sum.parquet"), index=False)
    m.drop(columns=["c", "d1"]).to_parquet(fn.replace(".parquet", "_members.parquet"), index=False)
    t.to_parquet(fn, index=False)
    return nreq


def third_days(k):
    return trading_days("all")[k::3]


def run_pools(thirds="0"):
    earn = earnings_pairs()
    cnt = hit_counts()
    for k in [int(z) for z in thirds.split(",")]:
        todo = [x for x in third_days(k) if not os.path.exists(os.path.join(DIR, "pool", f"{x.date()}.parquet"))]
        print("third", k, "nights to fetch", len(todo), flush=True)
        tot = 0
        for i, day in enumerate(todo):
            if not os.path.exists(os.path.join(DIR, "bars30", f"{day.date()}.parquet")):
                print("no screen for", day.date(), flush=True)
                continue
            tot += pool_day(day, cnt, earn)
            if i % 10 == 9 or i == len(todo) - 1:
                print("pools third", k, i + 1, "/", len(todo), "requests", tot, flush=True)


def complete_thirds():
    return [k for k in range(3) if all(os.path.exists(os.path.join(DIR, "pool", f"{x.date()}.parquet")) for x in third_days(k))]


# ------------------------------------------------------------------ step 2: fills and returns
def cl_t(x, day):
    """Mean and t-statistic with errors clustered by day."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return (x.mean() if len(x) else np.nan), np.nan
    m = x.mean()
    e = pd.Series(x - m).groupby(np.asarray(day)).sum()
    se = np.sqrt((e ** 2).sum()) / len(x)
    return m, (m / se if se > 0 else np.nan)


def build(days):
    """cand: one row per (day, ticker, variant) that could hold a bid; fills: one row per (day, ticker, variant, X)
    with a reachable print strictly below the bid."""
    from core import half_spread_model
    rd = lambda suf: pd.concat([pd.read_parquet(os.path.join(DIR, "pool", f"{x.date()}{suf}.parquet")) for x in days],
                               ignore_index=True)
    t, sm, mem = rd(""), rd("_sum"), rd("_members")
    t = t[t.u.fillna("") == ""]
    t = t[[classify(x, c) == "reachable" for x, c in zip(t.x, t.cond)]]
    t = t.merge(sm[["day", "ticker", "sess", "close"]], on=["day", "ticker", "sess"]).sort_values("ts")
    d = daily()
    g = d.groupby("ticker", sort=False)
    d = d.assign(o_any=g.o.shift(-1), o_adj_any=g.o_adj.shift(-1))
    dd = d[["date", "ticker", "c", "c_adj", "o1", "o_adj1", "o_any", "o_adj_any", "adv", "vol20", "d1", "ca"]].rename(
        columns={"date": "day"})
    dd["hs"] = half_spread_model(dd.adv, dd.c, dd.vol20.clip(lower=1e-3), "15:45")
    dd["cost_bp"] = 1.3 + 0.1 * dd.hs + 2.5
    # exit price on the scale of the fill: evening fills are bought before any split or dividend (total return);
    # premarket fills are already on the next day's scale (names with an action that morning are not in the pools)
    dd["exit_eve"] = np.where(dd.o1.notna(), dd.o_adj1 / dd.c_adj * dd.c, dd.o_adj_any / dd.c_adj * dd.c)
    dd["exit_pre"] = np.where(dd.o1.notna(), dd.o1, dd.o_adj_any / dd.c_adj * dd.c)
    dd["r_co_bp"] = 1e4 * (dd.exit_eve / dd.c - 1)
    out = []
    for X in XS:
        bid = bid_px(t.close, X)
        hit = t[t.p < bid - 1e-9].assign(bid=bid[t.p < bid - 1e-9])
        for var, sess in VARS.items():
            h = hit[hit.sess == sess]
            if var == "pre5":
                h = h[h.ts.dt.hour * 60 + h.ts.dt.minute >= 245]
            f = h.groupby(["day", "ticker"]).agg(bid=("bid", "first"), first_ts=("ts", "first"), n_prints=("p", "size"),
                                                 sh_prints=("s", "sum"), p_min=("p", "min"), p_first=("p", "first"),
                                                 x_first=("x", "first")).reset_index()
            f["X"], f["var"] = X, var
            out.append(f)
    f = pd.concat(out, ignore_index=True).merge(dd, on=["day", "ticker"])
    f["order_sh"] = np.floor(NOTIONAL / f.bid)
    f["fill_sh"] = np.minimum(f.order_sh, f.sh_prints)
    f["usd"] = f.fill_sh * f.bid
    f["exit_px"] = np.where(f["var"] == "eve", f.exit_eve, f.exit_pre)
    f["gross_bp"] = 1e4 * (f.exit_px / f.bid - 1)
    f["net_bp"] = f.gross_bp - f.cost_bp
    cand = pd.concat([sm.assign(var=v)[sm.sess == s] for v, s in VARS.items()], ignore_index=True)
    cand = cand.merge(dd[["day", "ticker", "r_co_bp", "cost_bp"]], on=["day", "ticker"])
    return cand, f, mem


def rule_members(mem, rule, var):
    if rule == "rand200":
        return mem[mem.pool == "rand"]
    pool = f"freq_{VARS[var]}" if rule == "freq" else rule
    return mem[(mem.pool == pool) & (mem["rank"] < BOOK)]


RULES = ["rand200", "rand", "thin", "volt", "freq"]


def summarize(cand, f, mem, lo, hi, tag, net="net_bp"):
    rows = []
    for X in XS:
        for var in VARS:
            c0 = cand[(cand["var"] == var) & (cand.day >= lo) & (cand.day <= hi)]
            f0 = f[(f.X == X) & (f["var"] == var)]
            for rule in RULES:
                m = rule_members(mem, rule, var)[["day", "ticker"]]
                c = c0.merge(m, on=["day", "ticker"]).merge(f0[["day", "ticker", net, "usd", "p_min", "bid", "cost_bp"]].rename(
                    columns={"cost_bp": "cost_f"}), on=["day", "ticker"], how="left")
                fl = c[c[net].notna()]
                nights = c.day.nunique()
                mean, t = cl_t(fl[net], fl.day)
                scale = BOOK * nights / max(len(c), 1)             # fills of a 20-bid book per fill observed
                rows.append(dict(period=tag, X=X, var=var, rule=rule, nights=nights, name_nights=len(c), fills=len(fl),
                                 fill_rate=len(fl) / max(len(c), 1), book_fills_per_week=5 * scale * len(fl) / max(nights, 1),
                                 net_bp=mean, t=t, median_bp=fl[net].median(), win=(fl[net] > 0).mean(),
                                 cost_bp=fl.cost_f.mean(), mean_fill_usd=fl.usd.mean(), half_filled_share=(fl.usd >= 0.5 * fl.bid * np.floor(NOTIONAL / fl.bid)).mean(),
                                 usd_weighted_net_bp=(fl[net] * fl.usd).sum() / max(fl.usd.sum(), 1e-9),
                                 book_usd_per_night=scale * (fl[net] / 1e4 * fl.usd).sum() / max(nights, 1),
                                 through_bp=1e4 * (fl.p_min / fl.bid - 1).median(),
                                 filled_close_to_open_bp=fl.r_co_bp.mean(), unfilled_close_to_open_bp=c[c[net].isna()].r_co_bp.mean()))
    return pd.DataFrame(rows)


def passes(r):
    return (r.book_fills_per_week >= 2) & (r.t > 2) & (r.net_bp > 3 * r.cost_bp)


def step2():
    """Choice period only: table of settings and the frozen choice."""
    ks = complete_thirds()
    cut = pd.Timestamp(SPLIT) - pd.Timedelta(days=1)
    days = sorted(x for k in ks for x in third_days(k) if x <= cut)
    print("complete thirds", ks, "choice nights", len(days))
    cand, f, mem = build(days)
    val = summarize(cand, f, mem, START, str(cut.date()), "2024-01..2025-06")
    val.to_csv(os.path.join(RES, "study214_step2.csv"), index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_rows", 200)
    print(val.drop(columns=["period", "nights"]).round(2).to_string(index=False))
    opt = val[val["var"].isin(["eve", "pre"]) & (val.rule != "rand200")]
    ok = opt[passes(opt)]
    pick = (ok if len(ok) else opt).sort_values("book_usd_per_night", ascending=False).iloc[0]
    fz = dict(X=float(pick.X), session=pick["var"], rule=pick.rule, chosen_on="2024-01..2025-06", thirds=ks, nights=int(pick.nights),
              criterion="highest book dollars per night among settings meeting the pass tests on the choice period"
              if len(ok) else "no setting met the pass tests on the choice period; highest book dollars per night",
              met_pass_tests_in_choice_period=bool(len(ok)), net_bp=float(pick.net_bp), t=float(pick.t),
              book_fills_per_week=float(pick.book_fills_per_week), exit_price="Alpaca daily-bar open (choice period)")
    fz_fn = os.path.join(RES, "study214_frozen.json")
    if os.path.exists(fz_fn):
        print("frozen file exists, not overwritten:", json.load(open(fz_fn)))
    else:
        json.dump(fz, open(fz_fn, "w"), indent=1)
        print("frozen", fz)


def official_opens(pairs):
    """Primary-exchange opening cross for (ticker, exit day) pairs; cached per exit day."""
    want = pd.DataFrame(list(pairs), columns=["ticker", "d1"]).drop_duplicates()
    parts = []
    for d1, w in want.groupby("d1"):
        fn = os.path.join(DIR, "open", f"{pd.Timestamp(d1).date()}.parquet")
        have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "open_off", "first_trade"])
        todo = sorted(set(w.ticker) - set(have.ticker))
        if todo:
            def one(tk):
                try:
                    o, ft = A._official(tk, str(pd.Timestamp(d1).date()), "open")
                except RuntimeError:
                    o = ft = np.nan
                return tk, o, ft
            with ThreadPoolExecutor(6) as ex:
                new = pd.DataFrame(list(ex.map(one, todo)), columns=["ticker", "open_off", "first_trade"])
            have = pd.concat([have, new], ignore_index=True) if len(have) else new
            have.to_parquet(fn, index=False)
        parts.append(have[have.ticker.isin(w.ticker)].assign(d1=d1))
    return pd.concat(parts, ignore_index=True)


def quote_side(fl):
    """Last NBBO quote before the first print below the bid: was the print at the bid (a seller hit a resting bid),
    at the ask (a buyer lifted a low offer), or inside?"""
    def one(r):
        ts = pd.Timestamp(r.first_ts)
        p = dict(symbols=r.ticker, start=utc(ts - pd.Timedelta(minutes=30)), end=utc(ts - pd.Timedelta(microseconds=1)),
                 limit=1, feed="sip", sort="desc")
        try:
            q = (A.get("quotes", p).get("quotes") or {}).get(r.ticker, [])
        except RuntimeError:
            q = []
        return (q[0]["bp"], q[0]["ap"]) if q else (np.nan, np.nan)
    with ThreadPoolExecutor(6) as ex:
        q = list(ex.map(one, list(fl.itertuples(index=False))))
    fl = fl.assign(nbb=[z[0] for z in q], nbo=[z[1] for z in q])
    fl["side"] = np.select([fl.nbb.isna() | (fl.nbb <= 0), fl.p_first <= fl.nbb + 1e-9, (fl.nbo > 0) & (fl.p_first >= fl.nbo - 1e-9)],
                           ["no quote", "at or below the bid", "at or above the ask"], "inside the spread")
    return fl


def confirm():
    """Run once: all periods for every setting (daily-bar open), the frozen setting at the official opening cross."""
    fz = json.load(open(os.path.join(RES, "study214_frozen.json")))
    ks = fz["thirds"]
    days = sorted(x for k in ks for x in third_days(k))
    cand, f, mem = build(days)
    pers = [("2024-01..2025-06", START, "2025-06-30"), ("2025-07..2026-12", SPLIT, END), ("2025H2", "2025-07-01", "2025-12-31"),
            ("2026H1", "2026-01-01", "2026-06-30"), ("2026H2", "2026-07-01", "2026-12-31")]
    o = pd.concat([summarize(cand, f, mem, lo, hi, tag) for tag, lo, hi in pers], ignore_index=True)
    o["frozen"] = (o.X == fz["X"]) & (o["var"] == fz["session"]) & (o.rule == fz["rule"])
    o.to_csv(os.path.join(RES, "study214_confirm.csv"), index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_rows", 300)
    print("frozen", fz)
    print(o[o.period == "2025-07..2026-12"].drop(columns=["period", "nights", "frozen"]).round(2).to_string(index=False))
    # frozen book at the official opening cross (all other rows use the daily-bar open)
    ff = f[(f.X == fz["X"]) & (f["var"].isin([fz["session"], "pre5" if fz["session"] == "pre" else fz["session"]]))]
    keep = rule_members(mem, fz["rule"], fz["session"])[["day", "ticker"]].drop_duplicates()
    ff = ff.merge(keep, on=["day", "ticker"])
    op = official_opens(zip(ff.ticker, ff.d1))
    ff = ff.merge(op, on=["ticker", "d1"], how="left")
    adj = np.where(ff.open_off.notna() & ff.o1.notna(), ff.open_off / ff.o1, 1.0)     # cross relative to the daily-bar open
    ff["net_cross_bp"] = 1e4 * (ff.exit_px * adj / ff.bid - 1) - ff.cost_bp
    print("official cross found for", round(ff.open_off.notna().mean(), 3), "of fills; cross vs daily open differs by more than 1 bp in",
          round((np.abs(adj - 1) > 1e-4).mean(), 3))
    f2 = f.merge(ff[["day", "ticker", "X", "var", "net_cross_bp", "open_off"]], on=["day", "ticker", "X", "var"], how="left")
    oc = pd.concat([summarize(cand, f2, mem, lo, hi, tag, net="net_cross_bp") for tag, lo, hi in pers], ignore_index=True)
    oc = oc[(oc.X == fz["X"]) & oc["var"].isin(set(ff["var"])) & (oc.rule == fz["rule"])]
    oc.to_csv(os.path.join(RES, "study214_confirm_frozen.csv"), index=False)
    print(oc.drop(columns=["nights"]).round(2).to_string(index=False))
    bk = f2.merge(rule_members(mem, fz["rule"], fz["session"])[["day", "ticker"]], on=["day", "ticker"])
    bk = bk[(bk.X == fz["X"]) & (bk["var"] == fz["session"])]
    bk = quote_side(bk)
    bk.to_csv(os.path.join(RES, "study214_book.csv"), index=False)
    f2.to_parquet(os.path.join(RES, "study214_fills.parquet"), index=False)
    q = bk.groupby("side").agg(fills=("net_cross_bp", "size"), net_bp=("net_cross_bp", "mean"), median_bp=("net_cross_bp", "median"),
                               mean_usd=("usd", "mean"))
    q["share"] = q.fills / q.fills.sum()
    q.to_csv(os.path.join(RES, "study214_quote_side.csv"))
    print(q.round(2).to_string())
    print("venue of first print:", bk.x_first.value_counts().head(8).to_dict())
    hour = bk.groupby(bk.first_ts.dt.hour).net_cross_bp.agg(["size", "mean", "median"])
    print(hour.round(1).to_string())
    r = oc[(oc.rule == fz["rule"]) & (oc["var"] == fz["session"])].set_index("period")
    c = r.loc["2025-07..2026-12"]
    halves = r.loc[["2025H2", "2026H1", "2026H2"], "net_bp"]
    print("PASS TESTS (confirmation, frozen book, official cross): net/fill %.1f bp vs 3 x cost %.1f | t %.2f | fills a week %.2f | "
          "half-years %s" % (c.net_bp, 3 * c.cost_bp, c.t, c.book_fills_per_week, halves.round(1).to_dict()))
    print("VERDICT TESTS MET:", bool(c.net_bp > 3 * c.cost_bp and c.t > 2 and c.book_fills_per_week >= 2 and (halves > 0).all()))


def replicate35():
    """Study 35's 17:00 event rebuilt from the 30-minute bars, to see the months it never saw (2026-10..12):
    last bar-eligible trade between 16:30 and 17:00 at least 2% below the close, no earnings, return to the next
    daily-bar open."""
    earn = earnings_pairs()
    d = daily()
    dd = d[d.univ & (d.ca.fillna(0).abs() < 0.2)][["date", "ticker", "c", "c_adj", "o_adj1"]].rename(columns={"date": "day"})
    parts = []
    for x in trading_days("all"):
        fn = os.path.join(DIR, "bars30", f"{x.date()}.parquet")
        if os.path.exists(fn):
            b = pd.read_parquet(fn, columns=["ticker", "sess", "ts", "c", "day"])
            parts.append(b[(b.sess == "eve") & (b.ts.dt.hour == 16) & (b.ts.dt.minute == 30)])
    b = pd.concat(parts, ignore_index=True).rename(columns={"c": "pT"}).merge(dd, on=["day", "ticker"])
    b = b[[(t, np.datetime64(x)) not in earn for t, x in zip(b.ticker, b.day)]]
    b["rT"] = b.pT / b.c - 1
    b["fwd_bp"] = 1e4 * (b.o_adj1 / b.c_adj * b.c / b.pT - 1)
    b = b[b.fwd_bp.notna() & (b.rT < -0.02)]
    rows = []
    for lo, hi in [(-0.03, -0.02), (-0.05, -0.03), (-0.1, -0.05)]:
        for tag, a, z in PERIODS:
            x = b[(b.rT > lo) & (b.rT <= hi) & (b.day >= a) & (b.day <= z)]
            m, t = cl_t(x.fwd_bp, x.day)
            rows.append(dict(lo=lo, hi=hi, period=tag, n=len(x), days=x.day.nunique(), mean_fwd_bp=m, median_fwd_bp=x.fwd_bp.median(), t=t))
    o = pd.DataFrame(rows)
    o.to_csv(os.path.join(RES, "study214_study35_check.csv"), index=False)
    print(o.round(1).to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "step1"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if what == "daily":
        fetch_daily()
    elif what == "screen":
        run_screen(arg or "sample")
    elif what == "trades":
        run_trades(arg or "sample")
    elif what == "check":
        run_check()
    elif what == "step1":
        step1()
    elif what == "pools":
        run_pools(arg or "0")
    elif what == "step2":
        step2()
    elif what == "confirm":
        confirm()
    elif what == "replicate35":
        replicate35()
