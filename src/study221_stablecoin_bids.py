"""Study 221: resting limit bids below $1 for USDC/USD and USDT/USD on Alpaca's own crypto order book.

QUESTION
  Would resting limit buy orders a little below $1 have been filled by large market sell orders on
  Alpaca's own crypto book, and sold back near $1 soon after, at a profit after Alpaca's fees
  (maker 0.15%, taker 0.25%), for a $10,000 account?

DATA (all read-only; caches in data/local/stable221/, not committed)
  Alpaca v1beta3/crypto/us   every trade (price, size, taker side) of USDC/USD from 2023-08-18 and of USDT/USD
                             from 2023-06-14; for USDT/USD before that (feed from another venue) every trade on
                             days whose daily low was under 0.998. Top-of-book quotes around each event and at
                             each exit time (the API has no historical depth).
  Kraken public Trades       USDCUSD / USDTUSD ticks from one hour before to one hour after each candidate print:
                             the outside reference value.
  Coinbase Exchange candles  USDT-USD 1-minute, and Bitstamp USDC/USD 1-minute: second outside source.
  Alpaca v1beta3/crypto/us-1 (Kraken) 1-minute USDC/USD bars for 2023-03-10..13, for the loss-of-peg stress test.

DESIGN
  Own-book period: USDT/USD from 2023-06-15 (trade count drops from thousands to about ten a day and trade ids
  change format), USDC/USD from its listing 2023-08-18, both to 2026-12-25.
  Event: a run of trades (gap under 60 s) printed at or below 0.995 x the last Kraken trade before the print.
  Local event: Kraken (and the second source) stayed at or above 0.995 within one hour either side; otherwise
  the event is a real loss of the peg.
  Fill model: a bid of D dollars at price B rests before the event (quantity D/B). Strict count: only sell-taker
  volume printed strictly below B fills it, at B (we are the maker; price priority puts a higher bid in front of
  the bids that did trade). Reported separately: volume printed at exactly B (queue position unknown), and
  buyer-taker volume below B (the unfilled rest of the sell order that rested as an offer below our bid; it
  would also have matched our bid on arrival).
  Exit: sell the filled quantity at the best bid as a taker 1 minute, 10 minutes, 1 hour after the first fill or
  at the next 00:00 UTC; any quantity above the displayed best-bid size is sold 0.002 lower (depth is not in the
  data). Variant: a resting sell at 0.999 placed one minute after the fill (maker fee), filled only by buyer-taker
  volume printed strictly above 0.999; unfilled quantity after 7 days is sold at the bid as a taker.
  Fees: 0.15% of the coins received on the buy, 0.25% (taker) or 0.15% (maker) of the dollars received on the sale.
  The bid is re-placed after the exit; while a position is open the same coin has no second bid.
  Cancel rule: no bid rests while the last Kraken trade seen with a 60-second delay is below 0.995.
  Frozen rule (written to results/study221_frozen.json before any total was computed): bid 0.985, $5,000 per
  coin, exit at the best bid 10 minutes after the first fill, cancel rule as above, strict fill count.

  Added after the first run (not part of the frozen rule): exit "10m_guard" = as "10m", but if the best bid is
  under 0.995 at the exit time (the market maker's quotes were absent for up to 100 minutes on some days in late
  2025) the sale waits for the first quote with a bid of at least 0.995.

DOCUMENTED FACTS (docs.alpaca.markets, read 2026-12-26)
  Orders: "The following time_in_force values are supported: gtc, and ioc"; market, limit and stop_limit types.
  Asset entities today: USDC/USD min_order_size 1, USDT/USD 1.0013, min_trade_increment and price_increment 1e-9.
  Fees: "A maker is someone who adds liquidity, and the order gets placed on the order book"; tier 1 (under
  $100,000 of 30-day volume) maker 0.15%, taker 0.25%, "charged on the credited crypto asset/fiat (what you
  receive) per trade". Venue: "Since Alpaca now executes all crypto orders in its own exchange, the v1beta3
  crypto market data endpoints no longer distribute data from other providers, but from Alpaca itself"; the
  real-time page adds locations us (Alpaca US), us-1 (Kraken US, 20 listed states) and eu-1 (Kraken EU).
  Price band: "will prevent trades from executing outside a predefined percentage range around an external
  reference price ... derived as a weighted average from Coinbase, FalconX, and StillmanDigital"; the percentage
  is not published. Wash-trade check applies to crypto: a limit sell is rejected while a limit buy with a price
  at or above it is open, and a market sell is always rejected while a limit buy is open.
  Not documented: matching priority; how long a crypto GTC order rests (the general orders page cancels GTC
  orders after 90 days); whether dollars reserved for an open crypto buy order stay in the interest sweep;
  which book the orders of an account in a us-1 state rest on.

RESULTS (own book: USDT/USD 2023-06-14 .. 2026-12-25, USDC/USD 2023-08-18 .. 2026-12-25)
  Events: 98 runs (97 at least 0.5% under the Kraken price), 67 of them over $1,000, on 72 days; all local
  (Kraken never under 0.995 within an hour of any of them; the cancel rule never applied).
  Mechanism: a market sell larger than the market maker's ladder trades down the ladder (2023-24: about 0.999,
  0.992, 0.979 with 3.7k, 7.5k, 11.2k coins; 2025: eight levels from 0.9989 to 0.970 with 3.1k to 25k coins);
  what is left rests as an offer at 98% of its first fill price (23 of 29 events) and the re-posted market-maker
  bids buy it within about 0.3 seconds.
  Frozen rule: 19 fills, 7 over $100, 6 full; +$317 in total, +$92 a year = 0.92% a year on the $10,000 reserved
  (2023 +$93, 2024 +$183, 2025 -$6, 2026 +$47). Cash interest on $10,000 at 3.82% is $382, T-bills at 4.2% $420.
  Same bid and size with the wider fill count (adds the rested remainder of the sell order): +$214 a year with
  the frozen exit (one fill lost $348 because the book had no bid 10 minutes later), +$331 with 10m_guard.
  Best cell of the grid (bid 0.980, exit after 1 minute, wider fill count): +$536 a year = 5.4%; with the strict
  count no cell is above 2.2% a year.
  Stability: top-of-book bid size rose from about 3,100 coins to 833,000 (USDC, from 2025-07) and 10 million
  (2026), and from about 6,900 to 166,000 or more (USDT, from 2026-01). Last ladder sweep below 0.985: USDC
  2025-06-26, USDT 2026-01-02; after that only two block prints (2026-06-03, 2026-06-19) and nothing over $100
  after 2026-06.
  Stress (no Alpaca tape exists): bid 0.985, $5,000, no cancel rule: USDC 2023-03 -$175 (10-minute exit),
  -$414 (1 hour), -$61 (next day); USDT 2022-05 -$133, -$234, +$43. With the cancel rule no fill: the outside
  price took 247 to 310 minutes (USDC) and 40 to 574 minutes (USDT, by venue) from 0.995 to the bid prices.
  Verdict: Reject.

    python src/study221_stablecoin_bids.py fetch     # trades, reference prices, quotes (resumable)
    python src/study221_stablecoin_bids.py run       # events, frozen rule, grid, by year
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

os.environ.setdefault("ALPACA_PER_MIN", "60")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alpaca_data as AD  # noqa: E402

ROOT = AD.ROOT
CACHE = os.path.join(ROOT, "data", "local", "stable221")
RES = os.path.join(ROOT, "results")
C = "https://data.alpaca.markets/v1beta3/crypto"
UA = {"User-Agent": "nooptoo-research/1.0 (stock research script)"}
SYMS = ["USDC/USD", "USDT/USD"]
OWN_START = {"USDC/USD": "2023-08-18", "USDT/USD": "2023-06-15"}   # first day of Alpaca's own book in the feed
END = "2026-12-26"                                                  # exclusive
KRAKEN = {"USDC/USD": "USDCUSD", "USDT/USD": "USDTUSD"}
MAKER, TAKER = 0.0015, 0.0025
BIDS = [0.995, 0.990, 0.985, 0.980]
SIZES = [2500.0, 5000.0]
EXITS = ["1m", "10m", "1h", "nextday", "maker999", "10m_guard"]   # 10m_guard was added after the first run
FROZEN = dict(bid=0.985, size_usd_per_coin=5000.0, exit="10m", cancel_rule="no bid while the last Kraken trade, "
              "seen with a 60 second delay, is below 0.995", fill_count="strict: sell-taker volume printed strictly "
              "below the bid price", coins=SYMS, fees=dict(maker=MAKER, taker=TAKER),
              own_book_start=OWN_START, end_exclusive=END, written_before_totals=True)
os.makedirs(CACHE, exist_ok=True)


# ------------------------------------------------------------------ fetch helpers
def aget(loc, path, params, tries=8):
    """One Alpaca crypto market-data request through the shared rate limiter."""
    for k in range(tries):
        AD.RL.wait()
        try:
            r = AD._sess().get(f"{C}/{loc}/{path}", params=params, timeout=60)
        except requests.RequestException as e:
            print("net err", e, flush=True)
            time.sleep(2 ** min(k, 5))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** min(k, 5))
            continue
        raise RuntimeError(f"{r.status_code} {r.text[:300]}")
    raise RuntimeError("too many retries")


def apages(loc, path, key, sym, params):
    out, tok = [], None
    while True:
        q = dict(params)
        if tok:
            q["page_token"] = tok
        j = aget(loc, path, q)
        out += (j.get(key) or {}).get(sym, [])
        tok = j.get("next_page_token")
        if not tok:
            return out


def ts(x):
    return pd.to_datetime(x, utc=True, format="ISO8601")


def iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def tag(sym):
    return sym[:4]


_last_pub = [0.0]


def pub(url, params=None, gap=1.1, tries=6):
    """Public (keyless) request to Kraken / Coinbase / Bitstamp, at most one a second."""
    for k in range(tries):
        w = _last_pub[0] + gap - time.time()
        if w > 0:
            time.sleep(w)
        _last_pub[0] = time.time()
        try:
            r = requests.get(url, params=params, headers=UA, timeout=40)
        except requests.RequestException as e:
            print("net err", e, flush=True)
            time.sleep(3 * (k + 1))
            continue
        if r.status_code == 200:
            j = r.json()
            if isinstance(j, dict) and j.get("error"):
                print("kraken error", j["error"], flush=True)
                time.sleep(5 * (k + 1))
                continue
            return j
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"public request failed {url}")


# ------------------------------------------------------------------ step 1: Alpaca trades
def fetch_trades():
    for sym in SYMS:
        fn = os.path.join(CACHE, f"trades_own_{tag(sym)}.parquet")
        if os.path.exists(fn):
            continue
        st = "2023-06-14" if sym == "USDT/USD" else OWN_START[sym]
        tr = apages("us", "trades", "trades", sym, dict(symbols=sym, start=st + "T00:00:00Z", end=END + "T00:00:00Z",
                                                        limit=10000, sort="asc"))
        d = pd.DataFrame(tr)
        d["t"] = ts(d.t)
        d["i"] = d.i.astype(str)
        d.to_parquet(fn)
        print(sym, "own-book trades", len(d), d.t.min(), d.t.max(), flush=True)
    # daily bars (candidate days before the own-book period, and a completeness check)
    for sym in SYMS:
        fn = os.path.join(CACHE, f"bars1d_{tag(sym)}.parquet")
        if not os.path.exists(fn):
            b = apages("us", "bars", "bars", sym, dict(symbols=sym, timeframe="1Day", start="2015-01-01T00:00:00Z",
                                                       end=END + "T00:00:00Z", limit=10000))
            pd.DataFrame(b).to_parquet(fn)
    fn = os.path.join(CACHE, "trades_pre_USDT.parquet")
    if not os.path.exists(fn):
        b = pd.read_parquet(os.path.join(CACHE, "bars1d_USDT.parquet"))
        days = b[(b.t < "2023-06-14") & (b.l < 0.998)].t.str[:10].tolist()
        # the two known losses of the peg are fetched whole, whatever the daily low
        days = sorted(set(days) | {f"2022-05-{k:02d}" for k in range(9, 17)})
        parts = []
        for k, day in enumerate(days):
            nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            tr = apages("us", "trades", "trades", "USDT/USD", dict(symbols="USDT/USD", start=day + "T00:00:00Z",
                                                                    end=nxt + "T00:00:00Z", limit=10000, sort="asc"))
            d = pd.DataFrame(tr)
            if len(d):
                d["t"] = ts(d.t)
                d["i"] = d.i.astype(str)
                d["p"] = d.p.astype("float64")
                d["s"] = d.s.astype("float64")
                parts.append(d)
            print("pre", day, len(d), f"{k + 1}/{len(days)}", flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(fn)


def own_trades(sym):
    """Trades of Alpaca's own book: for USDT/USD the earlier venue's trades (7-digit ids) are dropped."""
    d = pd.read_parquet(os.path.join(CACHE, f"trades_own_{tag(sym)}.parquet"))
    d = d[d.i.str.len() >= 14].sort_values("t", kind="stable").reset_index(drop=True)
    d["usd"] = d.p * d.s
    return d


def pre_trades():
    d = pd.read_parquet(os.path.join(CACHE, "trades_pre_USDT.parquet"))
    o = pd.read_parquet(os.path.join(CACHE, "trades_own_USDT.parquet"))
    o = o[o.i.str.len() < 14]                                      # 2023-06-14 before the switch
    d = pd.concat([d, o], ignore_index=True).drop_duplicates(["i", "t"]).sort_values("t", kind="stable")
    d["usd"] = d.p * d.s
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ step 2: outside reference
def merge_windows(times, before, after):
    """Merged [t-before, t+after] windows for a sorted list of timestamps."""
    out = []
    for t in sorted(times):
        a, b = t - before, t + after
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _load(fn, cols):
    return pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=cols)


def kraken_fetch(sym, windows):
    """Kraken public Trades for each [a, b] window (ticks). Cached; covered windows are skipped."""
    fn = os.path.join(CACHE, f"kraken_{tag(sym)}.parquet")
    cf = os.path.join(CACHE, f"kraken_{tag(sym)}_cover.json")
    cover = json.load(open(cf)) if os.path.exists(cf) else []
    have = _load(fn, ["t", "p", "s", "side", "id"])
    new = []
    for k, (a, b) in enumerate(windows):
        if any(c[0] <= a.value and b.value <= c[1] for c in cover):
            continue
        since, rows = a.value, []
        while True:
            j = pub("https://api.kraken.com/0/public/Trades", dict(pair=KRAKEN[sym], since=str(since), count=1000))
            key = [x for x in j["result"] if x != "last"][0]
            tr = j["result"][key]
            rows += tr
            last = int(j["result"]["last"])
            if len(tr) < 1000 or last >= b.value or last <= since:
                break
            since = last
        if rows:
            d = pd.DataFrame(rows, columns=["p", "s", "ts", "side", "ot", "misc", "id"])
            d = pd.DataFrame(dict(t=pd.to_datetime((d.ts.astype(float) * 1e9).round().astype("int64"), utc=True),
                                  p=d.p.astype(float), s=d.s.astype(float), side=d.side, id=d.id.astype("int64")))
            new.append(d)
        cover.append([int(a.value), int(b.value)])
        if (k + 1) % 20 == 0 or k + 1 == len(windows):
            have = pd.concat([have] + new, ignore_index=True).drop_duplicates("id").sort_values("t")
            new = []
            have.to_parquet(fn)
            json.dump(cover, open(cf, "w"))
            print("kraken", sym, f"{k + 1}/{len(windows)}", len(have), flush=True)
    if new:
        have = pd.concat([have] + new, ignore_index=True).drop_duplicates("id").sort_values("t")
        have.to_parquet(fn)
    json.dump(cover, open(cf, "w"))


def second_fetch(sym, windows):
    """Second outside source, 1-minute candles: Coinbase USDT-USD, Bitstamp USDC/USD."""
    fn = os.path.join(CACHE, f"second_{tag(sym)}.parquet")
    cf = os.path.join(CACHE, f"second_{tag(sym)}_cover.json")
    cover = json.load(open(cf)) if os.path.exists(cf) else []
    have = _load(fn, ["t", "o", "h", "l", "c", "v"])
    new = []
    for k, (a, b) in enumerate(windows):
        if any(c[0] <= a.value and b.value <= c[1] for c in cover):
            continue
        x = a.floor("min")
        while x < b:
            y = min(x + pd.Timedelta(minutes=290), b.ceil("min"))
            if sym == "USDT/USD":
                j = pub("https://api.exchange.coinbase.com/products/USDT-USD/candles",
                        dict(granularity=60, start=x.strftime("%Y-%m-%dT%H:%M:%SZ"), end=y.strftime("%Y-%m-%dT%H:%M:%SZ")),
                        gap=0.4)
                d = pd.DataFrame(j, columns=["ts", "l", "h", "o", "c", "v"])
            else:
                j = pub("https://www.bitstamp.net/api/v2/ohlc/usdcusd/",
                        dict(step=60, limit=int((y - x).total_seconds() // 60) + 1, start=int(x.timestamp())), gap=0.4)
                d = pd.DataFrame(j["data"]["ohlc"]).rename(columns=dict(timestamp="ts", open="o", high="h", low="l",
                                                                         close="c", volume="v"))
            if len(d):
                d = d.astype(float)
                d["t"] = pd.to_datetime(d.ts.astype("int64"), unit="s", utc=True)
                new.append(d[["t", "o", "h", "l", "c", "v"]])
            x = y
        cover.append([int(a.value), int(b.value)])
        if (k + 1) % 50 == 0:
            print("second", sym, f"{k + 1}/{len(windows)}", flush=True)
    have = pd.concat([have] + new, ignore_index=True).drop_duplicates("t").sort_values("t")
    have.to_parquet(fn)
    json.dump(cover, open(cf, "w"))


CAND = 0.9975      # prints under this price are candidates (an event needs <= 0.995 x reference)


def fetch_reference():
    for sym in SYMS:
        d = own_trades(sym)
        tt = d[d.p < CAND].t.tolist()
        kraken_fetch(sym, [(a, b) for a, b in merge_windows(tt, pd.Timedelta(minutes=60), pd.Timedelta(minutes=60))])
        second_fetch(sym, [(a, b) for a, b in merge_windows(tt, pd.Timedelta(minutes=120), pd.Timedelta(minutes=120))])



def fetch_reference_pre():
    """Outside prices for the period before the own book (USDT/USD only) and for the stress tests."""
    p = pre_trades()
    days = sorted(p[p.p < 0.995].t.dt.floor("D").unique())
    stress = [pd.Timestamp("2022-05-09", tz="UTC") + pd.Timedelta(days=k) for k in range(9)]
    second_fetch("USDT/USD", [(pd.Timestamp(x), pd.Timestamp(x) + pd.Timedelta(days=1))
                              for x in sorted(set(days) | set(stress))])
    early = p[(p.p < 0.995) & (p.t < "2021-05-05")].t.tolist()      # Coinbase listed USDT-USD in May 2021
    kraken_fetch("USDT/USD", merge_windows(early, pd.Timedelta(minutes=60), pd.Timedelta(minutes=60)))
    fn = os.path.join(CACHE, "kraken1m_USDC_202303.parquet")
    if not os.path.exists(fn):
        b = apages("us-1", "bars", "bars", "USDC/USD", dict(symbols="USDC/USD", timeframe="1Min",
                                                            start="2023-03-10T00:00:00Z", end="2023-03-15T00:00:00Z",
                                                            limit=10000))
        b = pd.DataFrame(b)
        b["t"] = ts(b.t)
        b[["t", "o", "h", "l", "c", "v"]].to_parquet(fn)


# ------------------------------------------------------------------ quotes (lazy, cached)
_QC = {}
_QF = os.path.join(CACHE, "quotes_cache.json")


def _qc():
    if not _QC and os.path.exists(_QF):
        _QC.update(json.load(open(_QF)))
    return _QC


def _qsave():
    json.dump(_QC, open(_QF + ".tmp", "w"))
    os.replace(_QF + ".tmp", _QF)


def quote_at(sym, T):
    """Last top-of-book quote at or before T (dict bp, bs, ap, as, t) or None."""
    key = f"{sym}|at|{iso(T)}"
    c = _qc()
    if key not in c:
        j = aget("us", "quotes", dict(symbols=sym, start=iso(T - pd.Timedelta(days=5)), end=iso(T), limit=1, sort="desc"))
        q = (j.get("quotes") or {}).get(sym, [])
        c[key] = q[0] if q else None
        _qsave()
    return c[key]


def quote_next_bid(sym, T, minbid=0.0):
    """First quote after T that shows a bid (of at least minbid), searched for up to 7 days."""
    key = f"{sym}|next|{iso(T)}" + (f"|{minbid}" if minbid else "")
    c = _qc()
    if key not in c:
        found, tok, n = None, None, 0
        while found is None and n < 30:
            p = dict(symbols=sym, start=iso(T), end=iso(T + pd.Timedelta(days=7)), limit=10000, sort="asc")
            if tok:
                p["page_token"] = tok
            j = aget("us", "quotes", p)
            q = [x for x in (j.get("quotes") or {}).get(sym, []) if x["bp"] > 0 and x["bp"] >= minbid]
            found = q[0] if q else None
            tok = j.get("next_page_token")
            n += 1
            if not tok:
                break
        c[key] = found
        _qsave()
    return c[key]


def quotes_window(sym, a, b):
    """Up to 1,000 quotes in [a, b] (ascending)."""
    key = f"{sym}|win|{iso(a)}|{iso(b)}"
    c = _qc()
    if key not in c:
        j = aget("us", "quotes", dict(symbols=sym, start=iso(a), end=iso(b), limit=1000, sort="asc"))
        c[key] = [[x["t"], x["bp"], x["bs"], x["ap"], x["as"]] for x in (j.get("quotes") or {}).get(sym, [])]
        _qsave()
    return c[key]


# ------------------------------------------------------------------ reference lookups
class Ref:
    def __init__(self, sym):
        k = pd.read_parquet(os.path.join(CACHE, f"kraken_{tag(sym)}.parquet")).sort_values("t")
        self.kt = k.t.values.astype("datetime64[ns]").astype("int64")
        self.kp = k.p.values
        s = pd.read_parquet(os.path.join(CACHE, f"second_{tag(sym)}.parquet")).sort_values("t")
        self.st = s.t.values.astype("datetime64[ns]").astype("int64")
        self.sl, self.sc = s.l.values, s.c.values

    def last(self, t, lag_s=0.0, tol_h=6):
        """Last Kraken trade price strictly before t - lag (NaN if none within tol_h hours)."""
        x = pd.Timestamp(t).value - int(lag_s * 1e9)
        i = np.searchsorted(self.kt, x, side="left") - 1
        if i < 0 or x - self.kt[i] > tol_h * 3600e9:
            return np.nan
        return float(self.kp[i])

    def second_last(self, t, tol_min=15):
        """Close of the last complete 1-minute candle of the second source before t."""
        x = pd.Timestamp(t).value - int(60e9)
        i = np.searchsorted(self.st, x, side="right") - 1
        if i < 0 or x - self.st[i] > tol_min * 60e9:
            return np.nan
        return float(self.sc[i])

    def kmin(self, a, b):
        i, j = np.searchsorted(self.kt, [pd.Timestamp(a).value, pd.Timestamp(b).value])
        return float(self.kp[i:j].min()) if j > i else np.nan

    def smin(self, a, b):
        i, j = np.searchsorted(self.st, [pd.Timestamp(a).value, pd.Timestamp(b).value])
        return float(self.sl[i:j].min()) if j > i else np.nan


# ------------------------------------------------------------------ events
H1 = pd.Timedelta(minutes=60)


def build_runs(d, gap_s, thr=CAND):
    lo = d[d.p < thr].copy()
    lo["run"] = (lo.t.diff() >= pd.Timedelta(seconds=gap_s)).cumsum()
    return lo


def event_rows(sym, period, lo, ref):
    rows = []
    for rid, g in lo.groupby("run"):
        t0, t1 = g.t.iloc[0], g.t.iloc[-1]
        r = ref.last(t0)
        src = "kraken"
        if np.isnan(r):
            r, src = ref.second_last(t0), ("coinbase" if sym == "USDT/USD" else "bitstamp")
        if np.isnan(r):
            r, src = 1.0, "none (1.0 assumed)"
        minp = g.p.min()
        if not (minp <= 0.995 * r or minp < 0.995):
            continue
        km, sm = ref.kmin(t0 - H1, t1 + H1), ref.smin(t0 - H1, t1 + H1)
        om = np.nanmin([km, sm]) if not (np.isnan(km) and np.isnan(sm)) else np.nan
        S_, B_ = g[g.tks == "S"], g[g.tks == "B"]
        row = dict(coin=sym, period=period, run=int(rid), t_first=t0, t_last=t1, n_prints=len(g), lowest_print=minp,
                   usd_printed_below_0995=float(g[g.p < 0.995].usd.sum()),
                   outside_ref=r, ref_source=src, dev_pct=100 * (minp / r - 1),
                   kraken_min_1h=km, second_min_1h=sm,
                   kind=("real" if (not np.isnan(om) and om < 0.995) else "local"),
                   is_event_05pct=bool(minp <= 0.995 * r))
        for b in BIDS:
            k = f"{b:.3f}"
            row[f"sellvol_below_{k}"] = float(S_[S_.p < b].s.sum())          # sell-taker coins printed strictly below
            row[f"sellvol_at_{k}"] = float(S_[S_.p == b].s.sum())            # sell-taker coins printed exactly at
            row[f"restvol_below_{k}"] = float(B_[B_.p < b].s.sum())          # buyer-taker coins printed strictly below
        rows.append(row)
    return rows


def add_book(ev, data):
    """Top-of-book before the sell order of each own-book event arrived (before the first trade of the burst,
    which may be above the candidate price), the bid levels shown while it traded, the price at which the rest
    of the sell order rested relative to the first trade of the burst, and the time the best bid needed to come
    back to 0.998."""
    out = []
    for e in ev.itertuples():
        if e.period != "own":
            out.append({})
            continue
        d = data[e.coin][0]
        i = int(np.searchsorted(d.t.values, e.t_first.to_datetime64()))
        while i > 0 and (d.t.iloc[i] - d.t.iloc[i - 1]) < pd.Timedelta(seconds=1):
            i -= 1
        t_start, p_start = d.t.iloc[i], float(d.p.iloc[i])
        q0 = quote_at(e.coin, t_start - pd.Timedelta(microseconds=1))
        w = quotes_window(e.coin, t_start - pd.Timedelta(microseconds=1), e.t_last + pd.Timedelta(minutes=10))
        lv, seen = [], set()
        t1 = e.t_last.value
        back = np.nan
        for t, bp, bs, ap, a_s in w:
            tv = ts(t).value
            if tv <= t1 + 1000 and bp > 0 and (bp, round(bs, 3)) not in seen:
                seen.add((bp, round(bs, 3)))
                lv.append((bp, bs))
            if tv > t1 and bp >= 0.998 and np.isnan(back):
                back = (tv - t1) / 1e9
        small = [(p, s) for p, s in lv if p * s < 1000 and p < 0.9965]
        g = data[e.coin][1]
        g = g[(g.run == e.run) & (g.tks == "B")]
        rest = float(g.p.min()) if len(g) else np.nan
        out.append(dict(sweep_start=t_start.strftime("%Y-%m-%d %H:%M:%S.%f"), sweep_first_price=p_start,
                        bid_before=q0["bp"] if q0 else np.nan, bid_size_before=q0["bs"] if q0 else np.nan,
                        ask_before=q0["ap"] if q0 else np.nan,
                        rest_price=rest, rest_over_first_price=rest / p_start if p_start else np.nan,
                        bid_levels_shown=" ".join(f"{p:.4f}x{s:.0f}" for p, s in lv[:14]),
                        n_small_bids_shown=len({p for p, s in small}),
                        secs_until_bid_0998=back))
    return pd.concat([ev.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def book_sample():
    """Best bid and ask on Alpaca's book at 12:00 UTC on the 1st and 15th of each month (how thick is the top)."""
    rows = []
    for sym in SYMS:
        for m in pd.date_range(OWN_START[sym][:7] + "-01", END, freq="MS", tz="UTC"):
            for dd in (1, 15):
                T = m + pd.Timedelta(days=dd - 1, hours=12)
                if T < pd.Timestamp(OWN_START[sym], tz="UTC") + pd.Timedelta(days=1) or T >= pd.Timestamp(END, tz="UTC"):
                    continue
                q = quote_at(sym, T)
                if q:
                    rows.append(dict(coin=sym, t=T.strftime("%Y-%m-%d %H:%M"), bid=q["bp"], bid_size=q["bs"], ask=q["ap"],
                                     ask_size=q["as"], quote_age_min=(T - ts(q["t"])).total_seconds() / 60))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ fills and exits
def sell_at_bid(q, qty):
    """Dollars from selling qty at the displayed best bid; quantity above the displayed size 0.002 lower."""
    bp, bs = q["bp"], q["bs"]
    return (min(qty, bs) * bp + max(0.0, qty - bs) * (bp - 0.002)) * (1 - TAKER)


def bid_quote(sym, T):
    q = quote_at(sym, T)
    flag = ""
    if q is None or q["bp"] <= 0:
        q = quote_next_bid(sym, T)
        flag = "no bid at exit time; next quote with a bid used"
    return q, flag


def exit_result(sym, tf, qty, exit_rule, trades):
    """(dollars received, time the position is closed, note). qty is the coin amount after the buy fee."""
    if exit_rule in ("1m", "10m", "1h", "nextday", "10m_guard"):
        T = {"1m": tf + pd.Timedelta(minutes=1), "10m": tf + pd.Timedelta(minutes=10), "1h": tf + pd.Timedelta(hours=1),
             "nextday": tf.floor("D") + pd.Timedelta(days=1), "10m_guard": tf + pd.Timedelta(minutes=10)}[exit_rule]
        T = T.floor("s")
        q, flag = bid_quote(sym, T)
        if exit_rule == "10m_guard" and (q is None or q["bp"] < 0.995):
            q, flag = quote_next_bid(sym, T, 0.995), "bid under 0.995 at the exit time; waited for a bid of 0.995:"
        if q is None:
            return np.nan, T, "no quote"
        return sell_at_bid(q, qty), max(T, ts(q["t"])), (flag + f" bid {q['bp']:.5f} x {q['bs']:.0f}").strip()
    # maker999: resting sell at 0.999 placed one minute after the fill
    T1 = (tf + pd.Timedelta(minutes=1)).floor("s")
    q, flag = bid_quote(sym, T1)
    if q is not None and q["bp"] >= 0.999 and not flag:
        return sell_at_bid(q, qty), T1, f"bid already {q['bp']:.5f}: sold as taker"
    T7 = T1 + pd.Timedelta(days=7)
    x = trades[(trades.t > T1) & (trades.t <= T7) & (trades.tks == "B") & (trades.p > 0.999)]
    cum = x.s.cumsum()
    if len(x) and cum.iloc[-1] >= qty:
        tdone = x.t[cum >= qty].iloc[0]
        return qty * 0.999 * (1 - MAKER), tdone, f"rested {(tdone - T1).total_seconds() / 3600:.1f} h"
    part = float(cum.iloc[-1]) if len(x) else 0.0
    q7, flag = bid_quote(sym, T7)
    if q7 is None:
        return np.nan, T7, "no quote"
    return part * 0.999 * (1 - MAKER) + sell_at_bid(q7, qty - part), T7, f"only {part:.0f} filled in 7 days; rest at bid {q7['bp']:.5f}"


def fill_of_run(g, bid, size, model):
    """(time of first fill, coins filled) of a resting bid in one run of low prints, or (None, 0).
    strict: sell-taker prints strictly below the bid. any: prints of either taker side strictly below the bid
    (adds the rest of a sell order that rested as an offer below our bid and was then bought by others)."""
    x = g[(g.p < bid) & (g.tks == "S")] if model == "strict" else g[g.p < bid]
    if not len(x):
        return None, 0.0
    return x.t.iloc[0], min(size / bid, float(x.s.sum()))


def simulate(sym, lo, trades, ref, bid, size, exit_rule, model, cancel):
    """One coin, one rule. Returns a list of fills (dicts)."""
    Q = size / bid
    busy = pd.Timestamp("2000-01-01", tz="UTC")
    out = []
    for rid, g in lo.groupby("run"):
        tf, qty = fill_of_run(g, bid, size, model)
        if tf is None or tf < busy:
            continue
        r60 = ref.last(tf, lag_s=60)
        if cancel and not np.isnan(r60) and r60 < 0.995:
            continue
        cost = qty * bid
        got, tdone, note = exit_result(sym, tf, qty * (1 - MAKER), exit_rule, trades)
        busy = tdone
        out.append(dict(coin=sym, run=int(rid), t_fill=tf, fill_qty=qty, fill_frac=qty / Q, cost=cost, proceeds=got,
                        pnl=got - cost, t_exit=tdone, note=note))
    return out


def years_of(sym):
    return (pd.Timestamp(END) - pd.Timestamp(OWN_START[sym])).days / 365.25


def summarize(fills, size):
    f = pd.DataFrame(fills)
    yrs = {s: years_of(s) for s in SYMS}
    res = dict(n_fills=len(f), n_fills_over_100usd=0, n_full=0, n_partial=0, usd_filled=0.0, pnl_total=0.0, pnl_per_year=0.0,
               pct_per_year_on_reserved=0.0, worst_fill=np.nan, best_fill=np.nan, top2_days_share=np.nan,
               n_fill_days=0)
    for y in range(2023, 2027):
        res[f"pnl_{y}"] = 0.0
        res[f"fills_{y}"] = 0
    if not len(f):
        return res
    f["day"] = f.t_fill.dt.strftime("%Y-%m-%d")
    res.update(n_fills_over_100usd=int((f.cost >= 100).sum()), n_full=int((f.fill_frac >= 0.999999).sum()), n_partial=int((f.fill_frac < 0.999999).sum()),
               usd_filled=float(f.cost.sum()), pnl_total=float(f.pnl.sum()),
               pnl_per_year=float(sum(f[f.coin == s].pnl.sum() / yrs[s] for s in SYMS)),
               worst_fill=float(f.pnl.min()), best_fill=float(f.pnl.max()), n_fill_days=int(f.day.nunique()))
    res["pct_per_year_on_reserved"] = 100 * res["pnl_per_year"] / (size * len(SYMS))
    byday = f.groupby("day").pnl.sum().sort_values(ascending=False)
    res["top2_days_share"] = float(byday.head(2).sum() / byday.sum()) if byday.sum() != 0 else np.nan
    for y, g in f.groupby(f.t_fill.dt.year):
        res[f"pnl_{y}"] = float(g.pnl.sum())
        res[f"fills_{y}"] = int(len(g))
    return res


# ------------------------------------------------------------------ stress test on minute bars
def stress(bars, label, size=5000.0):
    """Fixed bids during a real loss of the peg, on 1-minute bars of an outside venue (no Alpaca tape exists for
    these episodes). Fill at the bid when a minute's low is strictly below it and the previous close was above
    it; sale at the minute close at the exit time less 0.0005, taker fee. Cancel rule: no bid if the close two
    minutes earlier (information 60 to 120 seconds old) is below 0.995."""
    b = bars.sort_values("t").reset_index(drop=True)
    t, lo_, c = b.t.values, b.l.values, b.c.values
    n = len(b)
    rows = []
    first995 = b.t[b.l < 0.995].min()
    for bid in BIDS:
        firstB = b.t[b.l < bid].min()
        for cancel in (False, True):
            for ex, k in (("10m", 10), ("1h", 60), ("nextday", None), ("hold_to_0.999", -1)):
                i, pnl, nf, worst, last_exit = 2, 0.0, 0, 0.0, None
                while i < n:
                    live = (not cancel) or c[i - 2] >= 0.995
                    if live and c[i - 1] > bid and lo_[i] < bid:
                        qty = size / bid * (1 - MAKER)
                        if k is None:
                            T = pd.Timestamp(t[i]).floor("D") + pd.Timedelta(days=1)
                            j = int(np.searchsorted(t, np.datetime64(T.tz_localize(None) if T.tzinfo else T)))
                        elif k == -1:
                            jj = np.where(c[i + 1:] >= 0.9995)[0]
                            j = i + 1 + int(jj[0]) if len(jj) else n - 1
                        else:
                            j = i + k
                        j = min(j, n - 1)
                        got = qty * (c[j] - 0.0005) * (1 - TAKER)
                        pnl += got - size
                        worst = min(worst, got - size)
                        nf += 1
                        last_exit = pd.Timestamp(t[j])
                        i = j + 1
                    else:
                        i += 1
                rows.append(dict(episode=label, bid=bid, cancel_rule=cancel, exit=ex, n_fills=nf, pnl=pnl, worst_fill=worst,
                                 first_outside_below_0995=first995, first_below_bid=firstB,
                                 lead_minutes=(firstB - first995).total_seconds() / 60 if pd.notna(firstB) else np.nan,
                                 lowest=float(b.l.min()), last_exit=last_exit))
    return rows




def run():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_columns", 60)
    refs = {s: Ref(s) for s in SYMS}
    data, evs = {}, []
    for sym in SYMS:
        d = own_trades(sym)
        lo = build_runs(d, 60)
        data[sym] = (d, lo)
        evs += event_rows(sym, "own", lo, refs[sym])
        print(sym, "own-book trades", len(d), "from", d.t.min(), "to", d.t.max(), "| runs of prints under", CAND, ":",
              lo.run.nunique(), flush=True)
    pre = pre_trades()
    evs += event_rows("USDT/USD", "other venue feed", build_runs(pre, 3600, thr=0.995), refs["USDT/USD"])
    ev = pd.DataFrame(evs).sort_values("t_first").reset_index(drop=True)
    ev = add_book(ev, data)

    # ---- per-event result of the frozen bid and size, every exit, both fill counts (each event on its own)
    fb, fs = FROZEN["bid"], FROZEN["size_usd_per_coin"]
    extra = []
    for e in ev.itertuples():
        row = {}
        if e.period == "own":
            d, lo = data[e.coin]
            g = lo[lo.run == e.run]
            for model in ("strict", "any"):
                tf, qty = fill_of_run(g, fb, fs, model)
                row[f"frozen_{model}_fill_usd"] = qty * fb
                for ex in EXITS:
                    if tf is None:
                        row[f"frozen_{model}_pnl_{ex}"] = np.nan
                    else:
                        got, _, note = exit_result(e.coin, tf, qty * (1 - MAKER), ex, d)
                        row[f"frozen_{model}_pnl_{ex}"] = got - qty * fb
                        if ex == "10m":
                            row[f"frozen_{model}_exit10m_note"] = note
            r60 = refs[e.coin].last(e.t_first, lag_s=60)
            row["kraken_60s_before"] = r60
            row["cancel_rule_blocks"] = bool(r60 < 0.995) if not np.isnan(r60) else False
        extra.append(row)
    ev = pd.concat([ev, pd.DataFrame(extra)], axis=1)
    out = ev.copy()
    for c in ("t_first", "t_last"):
        out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    out.drop(columns=["run"]).to_csv(os.path.join(RES, "study221_events.csv"), index=False, float_format="%.6g")

    # ---- grid (bids are blocked while a position of the same coin is open)
    rows, fills_frozen = [], {}
    for bid in BIDS:
        for size in SIZES:
            for ex in EXITS:
                for model in ("strict", "any"):
                    for cancel in (True, False):
                        fills = []
                        for sym in SYMS:
                            d, lo = data[sym]
                            fills += simulate(sym, lo, d, refs[sym], bid, size, ex, model, cancel)
                        r = dict(bid=bid, size_usd_per_coin=size, exit=ex, fill_count=model, cancel_rule=cancel,
                                 frozen=bool(bid == fb and size == fs and ex == FROZEN["exit"] and model == "strict" and cancel))
                        r.update(summarize(fills, size))
                        rows.append(r)
                        if bid == fb and size == fs and ex == FROZEN["exit"] and cancel:
                            fills_frozen[model] = pd.DataFrame(fills)
                        if bid == fb and size == fs and ex == "10m_guard" and cancel and model == "any":
                            fills_frozen["any_guard"] = pd.DataFrame(fills)
        print("grid bid", bid, "done", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(RES, "study221_grid.csv"), index=False, float_format="%.6g")

    # ---- by year
    own = ev[ev.period == "own"].copy()
    own["year"] = own.t_first.dt.year
    by = []
    for (y, coin), g in own.groupby(["year", "coin"]):
        r = dict(year=y, coin=coin, runs_listed=len(g), events_05pct_below_ref=int(g.is_event_05pct.sum()),
                 local=int((g.is_event_05pct & (g.kind == "local")).sum()),
                 real=int((g.is_event_05pct & (g.kind == "real")).sum()),
                 event_days=int(g[g.is_event_05pct].t_first.dt.date.nunique()),
                 events_over_1000usd=int((g.is_event_05pct & (g.usd_printed_below_0995 >= 1000)).sum()),
                 usd_printed_below_0995=float(g.usd_printed_below_0995.sum()))
        for model in ("strict", "any", "any_guard"):
            f = fills_frozen[model]
            f = f[(f.coin == coin) & (f.t_fill.dt.year == y)] if len(f) else f
            r[f"frozen_{model}_fills"] = len(f)
            r[f"frozen_{model}_fills_over_100usd"] = int((f.cost >= 100).sum()) if len(f) else 0
            r[f"frozen_{model}_pnl"] = float(f.pnl.sum()) if len(f) else 0.0
        by.append(r)
    by = pd.DataFrame(by)
    by.to_csv(os.path.join(RES, "study221_by_year.csv"), index=False, float_format="%.6g")

    # ---- thickness of the top of the book over time
    bs = book_sample()
    bs.to_csv(os.path.join(RES, "study221_book_sample.csv"), index=False, float_format="%.6g")
    bs["half"] = bs.t.str[:4] + "H" + np.where(bs.t.str[5:7].astype(int) <= 6, "1", "2")
    print("\n==== best bid at 12:00 UTC on the 1st and 15th of each month, by half-year")
    print(bs.groupby(["coin", "half"]).agg(n=("bid", "size"), median_bid=("bid", "median"), median_bid_size=("bid_size", "median"),
                                           max_bid_size=("bid_size", "max"), median_ask=("ask", "median")).round(4).to_string())

    # ---- stress tests
    cb = pd.read_parquet(os.path.join(CACHE, "second_USDT.parquet"))
    cb = cb[(cb.t >= "2022-05-09") & (cb.t < "2022-05-18")]
    kr = pd.read_parquet(os.path.join(CACHE, "kraken1m_USDC_202303.parquet"))
    st = pd.DataFrame(stress(cb, "USDT 2022-05 (Coinbase 1-minute)") + stress(kr, "USDC 2023-03 (Kraken 1-minute)"))
    st.to_csv(os.path.join(RES, "study221_stress.csv"), index=False, float_format="%.6g")

    # ---- print
    ecols = ["coin", "t_first", "n_prints", "lowest_print", "outside_ref", "dev_pct", "kraken_min_1h", "second_min_1h",
             "kind", "usd_printed_below_0995", "sellvol_below_0.995", "sellvol_below_0.990", "sellvol_below_0.985",
             "sellvol_below_0.980", "restvol_below_0.985", "restvol_below_0.980", "bid_before", "secs_until_bid_0998",
             "n_small_bids_shown"]
    print("\n==== own-book events (min print at least 0.5% under the outside reference, or under 0.995)")
    print(own[ecols].round(4).to_string(index=False))
    print("\n==== events in the feed before the own book (USDT/USD, another venue)")
    print(ev[ev.period != "own"][ecols[:10]].round(4).to_string(index=False))
    print("\n==== fills of the frozen bid, size and cancel rule (strict = frozen rule; any, any_guard = variants)")
    for model in ("strict", "any", "any_guard"):
        print("fill count:", model)
        f = fills_frozen[model].copy()
        for c in ("t_fill", "t_exit"):
            f[c] = f[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        print(f.drop(columns=["run"]).round(3).to_string(index=False) if len(f) else "none")
    print("\n==== frozen rule and neighbours")
    gc = ["bid", "size_usd_per_coin", "exit", "fill_count", "cancel_rule", "n_fills", "n_fills_over_100usd", "n_full", "n_partial", "n_fill_days",
          "usd_filled", "pnl_total", "pnl_per_year", "pct_per_year_on_reserved", "worst_fill", "top2_days_share",
          "pnl_2023", "pnl_2024", "pnl_2025", "pnl_2026"]
    fmt = dict(float_format=lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.0f}")
    print(grid[grid.frozen][gc].to_string(index=False, **fmt))
    print("\n==== grid, cancel rule on")
    print(grid[grid.cancel_rule][gc].to_string(index=False, **fmt))
    print("\n==== cancel rule: rows where it changes the result")
    a = grid[grid.cancel_rule].reset_index(drop=True)
    b = grid[~grid.cancel_rule].reset_index(drop=True)
    print("rows that differ:", int((a.pnl_total.round(6) != b.pnl_total.round(6)).sum()), "of", len(a))
    print("\n==== own-book events: sell-taker volume printed exactly at a grid bid price (queue position unknown)")
    for b in BIDS:
        x = own[own[f"sellvol_at_{b:.3f}"] > 0]
        print(f"  bid {b:.3f}: {len(x)} events, coins {x[f'sellvol_at_{b:.3f}'].sum():.0f}")
    print("\n==== own-book events in which bids of under $1,000 were shown below 0.9965 while the sell order traded")
    x = own[own.n_small_bids_shown > 0]
    print(x.groupby([x.t_first.dt.year, "coin"]).agg(events=("coin", "size"), days=("t_first", lambda v: v.dt.date.nunique())).to_string())
    print("\n==== price at which the rest of the sell order rested, as a ratio of the first trade of the same burst")
    x = own[own.rest_price.notna() & (own.usd_printed_below_0995 >= 1000)]
    print(x.rest_over_first_price.round(4).value_counts().sort_index().to_string())
    print("\n==== seconds until the best bid was back at 0.998 after the last print (events over $1,000)")
    x = own[own.usd_printed_below_0995 >= 1000]
    print(x.groupby("coin").secs_until_bid_0998.describe(percentiles=[0.5, 0.9]).round(2).to_string())
    print("events with no bid of 0.998 within 10 minutes:", int(x.secs_until_bid_0998.isna().sum()))
    print("\n==== by year")
    print(by.round(2).to_string(index=False))
    print("\n==== stress")
    print(st.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "fetch_trades":
        fetch_trades()
    if cmd == "fetch_reference":
        fetch_reference()
        fetch_reference_pre()
    if cmd == "fetch":
        fetch_trades()
        fetch_reference()
        fetch_reference_pre()
    if cmd == "run":
        run()
