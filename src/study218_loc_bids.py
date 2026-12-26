"""Study 218: limit-on-close buy orders below the 15:30 price in small stocks, sold at the next opening auction.

Question
  Does a book of limit-on-close (LOC) buy orders placed X% below the afternoon price in small stocks, sold at the
  next opening auction, earn money after costs for a $10,000 Alpaca account? A LOC buy fills in the exchange
  closing auction only when the official closing price is at or below the limit, and it fills at the closing price,
  so the order buys only on days when the stock falls between the order time and the close. Hypothesis: such late
  falls in small stocks come from sellers who must trade at the close and partly reverse by the next open.

Data (Alpaca SIP, read-only GET on the data endpoints through alpaca_data.get; caches in data/local/loc218/)
  d1_raw, d1_all   daily bars 2016-01-04..2026-12-24, raw and adjusted for splits and dividends, requested with
                   asof="-" (the ticker as it traded on the day) for every ticker string in the Alpaca asset lists
                   (active and inactive) on NYSE, NASDAQ, NYSE American, plus OTC symbols of up to 4 letters and
                   5-letter OTC symbols ending in Q without the Q (names that left an exchange), whose name does not
                   match BAD_NAME (ETFs, funds, preferreds, warrants, units, rights, notes).
  b30/ref_*        per day, every universe name: the 30-minute bar 15:00-15:30 ET.
  b30/auc_*        per day, every universe name: the 1-minute bars 16:00-16:09 ET (the closing cross prints there).
  spread_sample    last NBBO quote before 15:45 and before 09:31 for 770 random universe stock-days (70 a year).
  prints_close/open  frozen book only: the primary-exchange closing cross print ('6') with its size on the order day
                   and the opening cross print ('O') with its size on the exit day, from SIP trades.
  m1/              frozen book only: 1-minute bars 15:30-15:47 (the 15:48 reference arm, 2022-01 onward).
  No day sampling: every trading day is used (about 5 requests a day).

Design (written before any return was computed)
  Universe of day D (information before D only): raw close of the last traded day (within 5 sessions) at least $2;
    median dollar volume of the 20 sessions before D between $0.3M and $20M (sessions without a trade count as
    zero; at least 20 sessions since the first bar).
  Order on day D for a universe name: D is not a half day; the stock traded in the 15:00-15:30 bar. Reference =
    close of that bar (the last consolidated trade before 15:30 that updates the last sale; the free delayed SIP
    feed shows it by 15:46). A name with no trade in that bar gets no order (the full "last trade at or before
    15:30" would need about four times the requests). Reference between $1 and $500. No order when a split or
    another corporate action above 5% takes effect at the next session (known in advance).
    Limit L = reference x (1 - X) rounded down to a cent, X in {1.0, 1.5, 2.0, 3.0}%. Shares = floor($500 / L).
  Fill: the official close C (Alpaca daily bar close) is strictly below L and a closing cross happened. C equal to
    L is reported separately and is not a fill. In the grid the cross is a proxy: a 1-minute bar 16:00-16:09 that
    trades at C (its volume = cross size). For the frozen book the cross is the '6' print itself.
  Fill price: (a) the official close C; (b) the limit L (the worst price our own order could cause).
  Exit: the next session with a trade (within 10 sessions; later than the next session is flagged). Grid: Alpaca
    daily bar open (first trade), adjusted for splits and dividends. Frozen book: the official opening cross print;
    without one, the first regular trade (else the bar open), and that leg is charged the full 09:31 half-spread
    + 2.3 bp instead of the auction cost. A fill with no trade in the next 10 sessions (ticker change, merger,
    halt) is valued at a zero gross return, counted and listed; a second line values it at a total loss.
  Cost per side: 1.3 + 0.1 x half-spread + 2.5 bp. Half-spread = core.half_spread_model (lagged 20-day dollar
    volume, price, volatility) at 15:45 for the closing leg and at 09:31 for the opening leg, each multiplied by
    max(1, mean quoted half-spread of the universe sample / mean model value) (spread_calib).
  Book: 20 names a day, chosen among the names with an order by a score from data before D:
    rand       random
    freq       most days in the past 60 sessions with a cross and C at or below reference x (1 - X); ties to the
               higher 20-day volatility
    aucshare   highest 60-session mean of cross volume / day volume
    aucdollar  highest 60-session median of cross dollars
    vol        highest 20-day volatility of daily log returns
    thin       lowest 20-day median dollar volume
    liq        highest 20-day median dollar volume
    No index or ETF ownership data is available; aucshare is the nearest proxy.
  Statistics: fills a week, net bp per fill for (a) and (b), t-statistic with standard errors clustered by day, win
    rate, dollars a year on the $10,000 book (shares x fill price x net return), worst fill, by year.
  Controls: the close-to-next-open return of every eligible stock-day (base rate); fills on days when SPY fell
    more than 1% from its 15:00-15:30 bar close to its close against other days; filled against unfilled orders of
    the same book; fills with an earnings report dated D or D+1 against the others (Nasdaq calendar, from 2019-06,
    a split and not a filter); cross size against the order.
  Protocol: choice period 2016-01..2023-12, 28 settings (7 rules x 4 X), exit at the daily bar open. Chosen
    setting: among those with net (b) > 0, t (b) > 2, a positive (b) mean in at least 6 of 8 years and at least
    $200 a year (b), the highest dollars a year (b); if none qualifies, the highest net bp per fill (b) among
    settings with at least one fill a week. Frozen in results/study218_frozen.json and committed. Then the frozen
    book is scored once on 2024-01..2026-12 with official prints.
  Pass rule (confirmation period, frozen book, official prints): mean net gain per fill at fill version (b) above
    zero with t > 2 clustered by day; the (b) mean positive in at least 2 of 2024, 2025, 2026; at least $200 a year
    on the $10,000 book at (b). Pass: all three. Caveat: (b) fails and all three hold at fill version (a). Reject:
    otherwise.

    python src/study218_loc_bids.py daily | panels | days | spread | choice | confirm | sizes
    python src/study218_loc_bids.py forward 2027-01-04 END    (study 218L, the forward test of the lead frozen in
        results/study218L_frozen.json; cumulative from the first forward day; own caches in data/local/loc218/fwd/)
Output: results/study218_choice.csv (all settings, choice period), study218_frozen.json, study218_confirm.csv,
        study218_confirm_all_settings.csv (bar proxy, context), study218_fills.csv (frozen book, official prints),
        study218_by_year.csv, study218_controls.csv, study218_verdict.json

Results (run 2026-12-26; about 21,000 requests: daily bars 2,500, intraday bars 10,900, quotes 1,540, prints and
  15:48 bars 6,000)
  Universe: 5,598 tickers qualify on at least one day; 1,355 names a day in 2016 to 1,866 in 2021, mean 1,619 in
    2016-2023 and 1,757 in 2024-2026; 98% of them trade in the 15:00-15:30 bar. A closing cross exists on 98%
    (2016-23) and 99% (2024-26) of eligible stock-days, median size $216k and $358k; a $500 order is above 5% of the
    cross on 9% and 7% of them, and on 14-29% of the days that close below a limit (study218_auction_size.csv).
  Cost model: quoted half-spread in the sample 22 bp at 15:45 and 129 bp at 09:31 against 23 and 139 from
    core.half_spread_model, so the model is used unchanged (factor 1.0); round trip 15-43 bp depending on the book.
  Base rate, every eligible stock-day, close to next open: +8.3 bp gross (2016-23), +9.2 bp (2024-26). Every
    eligible name that closes below the limit: +37 / +48 / +61 / +85 bp gross at X = 1 / 1.5 / 2 / 3% in 2016-23
    and +36 / +45 / +60 / +85 bp in 2024-26 (t above 7).
  Choice period, 28 settings (16:00-bar fill proxy, daily bar open; study218_choice.csv): fill version (a) +4 to
    +60 bp net per fill for settings with at least one fill a week (t above 2 for freq at every X and thin at
    1.5-3%). Fill version (b) -35 to -199 bp (t -2.5 to -17.9): the close is on average 60-240 bp below the limit,
    and (b) gives that up. No setting passes at (b). Frozen by the fallback: aucdollar, X = 1% (2.3 fills a week;
    (a) +24.9 bp, t 1.8, +$141 a year; (b) -35.4 bp, t -2.5, -$194 a year; (b) positive in 1 of 8 years).
  Confirmation 2024-01..2026-12, frozen book, official prints (the test; study218_confirm.csv): 295 fills, 2.0 a
    week. (a): gross +17.2 bp, cost 15.5, net +1.8 bp (t 0.13), win rate 53%, +$5 a year, worst fill -14.9%.
    (b): net -29.1 bp (t -2.22), win rate 45%, -$143 a year, worst fill -15.2%. By year (a) / (b): 2024 +30.4 /
    -0.8, 2025 -16.4 / -43.8, 2026 -5.1 / -38.7 bp. Closes equal to the limit (not fills): 28, +3.0 bp.
  Verdict: Reject. The frozen rule fails all three tests at (b) and also at (a). At (b) every one of the 28
    settings with at least one fill a week loses in both periods (2024-26, bar proxy: -29 to -208 bp).
  Controls for the frozen book 2024-26: filled orders +15.9 bp gross to the next open, unfilled orders of the same
    book +3.9 bp, filled minus the same day's universe mean -9.4 bp (t -1.1; 2016-23: +4.3, t 0.6). Days when SPY
    fell more than 1% from 15:30 to the close (3 days, 31 fills): net (a) +52.8, (b) +0.1 bp; other days (a) -5.7,
    (b) -33.6 bp (2016-23: 12 days, 161 fills, (a) -5.7, (b) -133.7; other days (a) +31.5, (b) -14.3). Fills with
    an earnings report dated D or D+1 (30): (a) +5.7, (b) -27.4 bp; others (a) -0.2, (b) -30.3 bp.
  Prints for the frozen book: every candidate order had a closing cross print; it equals the daily bar close in
    98% (2024-26) and 99% (sample of 600, 2016-23); the differences are odd-lot crosses, which do not set the bar
    close. Exit at the opening cross in 100% / 99.8%; the cross is 0.6 bp above the bar open. Median closing cross
    of the fills $4.4M (2024-26) and $2.4M (2016-23); a $500 order is above 5% of it in 2.0% and 1.1% of fills;
    above 5% of the opening cross (median $127k) in 2.0%.
  15:48 reference (needs paid real-time data; bar proxy): 2024-26 66 fills (0.45 a week), (a) +23.1 bp (t 0.9),
    (b) +0.8 bp (t 0.03), +$25 / +$1 a year; 2022-23 95 fills, (a) +50.8 (t 1.3), (b) +18.8 bp (t 0.5).
  Not pre-registered, seen after the confirmation result (study218_context_freq.csv, study218_confirm_all_settings.csv):
    the freq book at X = 3% earns at fill version (a) +59.8 bp (t 3.6, +$478 a year) in 2016-23 and, with official
    prints, +119 bp (t 3.9, +$2,177 a year, 7.5 fills a week) in 2024-26; at (b) -139 and -115 bp. The median fill
    earns +4 bp, the win rate is 51%, the 10 best fills hold 57% of the dollars, the worst fill loses 82%. The
    closing cross of these fills has a median of $19k and the opening cross $9k; a $500 order is above 5% of the
    closing cross in 36% of fills and above 5% of the opening cross in 51%. Whether a real order is filled near
    (a) or near (b) in such crosses cannot be read from the tape. This is a lead for a separate frozen test, not
    a result.
  Limits: (1) the Alpaca asset lists miss many delisted and renamed tickers. Alpaca corporate-action records
    (2020 on) name 3,538 further tickers of 1-4 letters; 2,824 of them would have been in the universe on some
    day, 480-990 names a day in 2016-2023, 447 in 2024, 327 in 2025, 121 in 2026, against 1,355-1,866 in the
    tested universe. Their type (stock, fund, SPAC) is unknown, so they were not added. Of the tested universe
    24% (2016) falling to 2% (2026) of names have since stopped trading under their ticker. (2) Names are filtered
    by the current name of the ticker; a reused ticker carries the newest company's name. (3) Bar closes and the
    reference exclude odd-lot trades; an odd-lot closing cross does not set the daily close. (4) The grid uses the
    daily bar open (first trade) and a bar proxy for the cross; only the frozen book and the freq context book
    were scored with official prints, the choice period only on a sample of 600 orders. (5) The 16:00-16:09 bar
    volume counts the cross twice until 2023; sizes are corrected by the measured ratio (2.07, then 1.10).
  Not knowable from the tape: whether Alpaca routes a time_in_force=cls limit order to the listing exchange's
    closing cross in time, how the cross price and the paired quantity change when our order is added (the order
    is published in the imbalance feed and others can react), partial fills when the cross prices at our limit,
    the price a market-on-open sell gets in a thin opening cross, and what happens when no opening cross occurs
    (the order is cancelled and must be sold at the bid). Alpaca's paper account does not simulate auctions.
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import alpaca_data as A

RES = os.path.join(A.ROOT, "results")
DIR = os.path.join(A.LOCAL, "loc218")
for _sub in ["b30", "trades", "m1"]:
    os.makedirs(os.path.join(DIR, _sub), exist_ok=True)

START, END = "2016-01-01", "2026-12-25"          # bars start 2016-01-04; last complete session 2026-12-24
CHOICE_END, CONF_START = "2023-12-31", "2024-01-01"
HALF_DAYS = {"2016-11-25", "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23", "2018-12-24", "2019-07-03",
             "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26", "2022-11-25", "2023-07-03",
             "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24",
             "2026-11-27", "2026-12-24", "2027-11-26", "2028-07-03", "2028-11-24"}
MIN_PX, ADV_LO, ADV_HI, MAX_PX = 2.0, 0.3e6, 20e6, 500.0
XS = [0.010, 0.015, 0.020, 0.030]
M1_RANGES = [("2022-01-01", "2023-12-31"), ("2024-01-01", END)]      # days of the 15:48 arm
NOTIONAL, BOOK = 500.0, 20

# names that are not common stock (ETFs, funds, preferreds, warrants, units, rights, notes)
BAD_NAME = (
    r"\bETFs?\b|\bETNs?\b|\bFunds?\b|\bUnits?\b|\bRights?\b|\bWarrants?\b|\bWts?\b|Preferred|\bPfd\b|Perpetual|"
    r"Depositary Shares?,? each representing (a |an )?1/|Interest in a Share|\bNotes?\b|Debentures?|%|\bBonds?\b|"
    r"\bIndex\b|Portfolio(?! Services| Recovery)|Municipal|\bMuni\b|iShares|SPDR|ProShares|Direxion|PowerShares|WisdomTree(?!,? Inc)|VanEck|"
    r"(?<!Properties )Income Trust|Opportunit(?:y|ies) Trust|Equity Trust|Strategy Shares|Exchange[- ]Traded|\bTrust [IVX]+\b|"
    r"Capital Trust|Term Trust|Dividend Trust|Return Trust|Credit Trust|Securities Trust|Bitcoin|Ethereum|"
    r"\bEther\b|Gold Trust|Silver Trust|Currency|Convertible|Senior|Subordinated|Cumulative|Series [A-Z] (?!Common)|"
    r"Contingent Value|\bCVR\b|When[- ]Issued|Subscription|Stock Purchase|NextShares|AlphaDex|STRATS|CABCO|"
    r"Asset[- ]Backed|Tax[- ](?:Exempt|Free|Advantaged)|High Yield|Total Return|Floating Rate|Duration|"
    r"First Trust|Global X|VictoryShares|Vanguard|Invesco (?!Ltd|Mortgage)|Fidelity (?:Covington|Nasdaq|MSCI)|"
    r"Schwab (?:U\.S\.|Strategic|Fundamental)|AdvisorShares|Innovator|Pacer|"
    r"Daily Target|Daily (?:Long|Short|Inverse)|\b[1-3](?:\.\d+)?X\b|UltraPro|UltraShort|Leveraged|"
    r"(?:Gabelli|BlackRock|Nuveen|Eaton Vance|John Hancock|Royce|Sprott|Franklin|Templeton|PIMCO|Putnam|"
    r"Western Asset|abrdn|Aberdeen|Neuberger|MFS|Pioneer|Virtus|DWS|Kayne|Tortoise|Calamos|Cohen & Steers|"
    r"Liberty All|Adams|Allspring|Wells Fargo|Morgan Stanley|Clough|Flaherty|Saba|Voya|Delaware|Dreyfus|BNY|"
    r"Angel Oak|DoubleLine|Guggenheim|Highland|Lazard|Madison|Miller|Barings|Apollo|Ares|KKR|Carlyle|Oxford|"
    r"XAI|RiverNorth|Special Opportunities|Source Capital|Central Securities|General American|Tri-Continental)"
    r".*\b(?:Trust|Securities|Shares of Beneficial Interest)\b")


def utc(ts):
    return pd.Timestamp(ts).tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def p(*a):
    return os.path.join(DIR, *a)


# ------------------------------------------------------------------ candidates and daily bars
def candidates():
    """Ticker strings to try: every symbol of the Alpaca asset lists (active and inactive) on NYSE, NASDAQ, NYSE
    American, plus OTC symbols of up to 4 letters and 5-letter OTC symbols ending in Q with the Q removed (names
    that left an exchange), whose name does not match BAD_NAME. Bars are requested with asof='-' (the ticker as it
    traded on the day), so only days on which the ticker traded on the consolidated tape come back."""
    a = pd.concat([pd.read_parquet(os.path.join(A.LOCAL, f"alpaca_assets_{k}.parquet")) for k in ("active", "inactive")],
                  ignore_index=True)
    a = a[a.exchange.isin(["NYSE", "NASDAQ", "AMEX", "OTC"]) & a.symbol.str.fullmatch(r"[A-Z]{1,5}(?:\.[A-Z])?")]
    q = a[(a.exchange == "OTC") & (a.symbol.str.len() == 5) & a.symbol.str.endswith("Q")].copy()
    q["symbol"] = q.symbol.str[:4]
    a = pd.concat([a[~((a.exchange == "OTC") & (a.symbol.str.len() > 4))], q], ignore_index=True)
    a["bad"] = a.name.str.contains(BAD_NAME, case=False, regex=True, na=False)
    a["listed"] = a.exchange != "OTC"
    a["active"] = a.status == "active"
    # one row per ticker string: a listed, active entry decides the name (a reused ticker shows the newest company)
    a = a.sort_values(["symbol", "listed", "active"], ascending=[True, False, False]).drop_duplicates("symbol")
    return a[["symbol", "name", "exchange", "status", "bad"]].reset_index(drop=True)


def _daily_one(job):
    g, adj = job
    prm = dict(symbols=",".join(g), timeframe="1Day", start=START + "T00:00:00Z", end=END + "T00:00:00Z", limit=10000,
               adjustment=adj, feed="sip", sort="asc", asof="-")
    rows = []
    while True:
        try:
            j = A.get("bars", prm)
        except RuntimeError as e:
            print("daily err", g[:3], str(e)[:150], flush=True)
            return None
        for s, bl in (j.get("bars") or {}).items():
            rows.extend((s, x["t"][:10], x["o"], x["c"], x["v"]) for x in bl)
        if not j.get("next_page_token"):
            break
        prm["page_token"] = j["next_page_token"]
    return pd.DataFrame(rows, columns=["ticker", "date", "o", "c", "v"])


def fetch_daily(adjs=("raw", "all")):
    c = candidates()
    syms = sorted(c.symbol[~c.bad]) + ["SPY"]
    print("candidate tickers", len(syms), flush=True)
    for adj in adjs:
        fn = p(f"d1_{adj}.parquet")
        if os.path.exists(fn):
            continue
        groups = [syms[i:i + 100] for i in range(0, len(syms), 100)]
        parts = []
        for i in range(0, len(groups), 16):
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(_daily_one, [(g, adj) for g in groups[i:i + 16]]))
            for g, x in zip(groups[i:i + 16], res):
                if x is None:
                    for s in g:
                        y = _daily_one(([s], adj))
                        if y is not None and len(y):
                            parts.append(y)
                elif len(x):
                    parts.append(x)
            print("daily", adj, min(i + 16, len(groups)), "/", len(groups), "rows", sum(len(x) for x in parts), flush=True)
        d = pd.concat(parts, ignore_index=True)
        d["date"] = pd.to_datetime(d.date)
        for k in ("o", "c"):
            d[k] = d[k].astype("float64")
        d.sort_values(["ticker", "date"]).to_parquet(fn, index=False)
        print("daily", adj, "rows", len(d), "tickers", d.ticker.nunique(), flush=True)


# ------------------------------------------------------------------ daily panels and the point-in-time universe
_P = None


def panels():
    """Wide panels on the trading days (SPY sessions), columns = tickers that are in the universe on at least one
    day. C, O raw (as traded); CA, OA adjusted for splits and dividends; V raw shares.
    U[d, t]: on day d, ticker t had a raw close of at least $2 on its last traded day (within 5 sessions before d)
    and a median dollar volume over the 20 sessions before d between $0.3M and $20M (sessions without a trade count
    as zero; the ticker must have had its first bar at least 20 sessions before d)."""
    global _P
    if _P is not None:
        return _P
    fn = p("panels.npz")
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=True)
        _P = {k: z[k] for k in z.files}
        _P["days"] = pd.DatetimeIndex(_P["days"])
        _P["cols"] = pd.Index(_P["cols"])
        return _P
    raw = pd.read_parquet(p("d1_raw.parquet"))
    raw = raw[(raw.c > 0) & (raw.o > 0)].drop_duplicates(["date", "ticker"])
    days = pd.DatetimeIndex(sorted(raw.date[raw.ticker == "SPY"].unique()))
    raw = raw[raw.date.isin(days)]
    C = raw.pivot(index="date", columns="ticker", values="c").reindex(days)
    V = raw.pivot(index="date", columns="ticker", values="v").reindex(days)
    seen = C.notna().cumsum()
    DV = (C * V).fillna(0.0)
    adv = DV.rolling(20, min_periods=20).median().shift(1).where(seen.shift(1) >= 20)
    pxl = C.ffill(limit=5).shift(1)
    U = (pxl >= MIN_PX) & (adv >= ADV_LO) & (adv <= ADV_HI)
    U["SPY"] = False
    keep = U.columns[U.any()]
    print("tickers with bars", C.shape[1], "ever in universe", len(keep), flush=True)
    lr = np.log(C / C.shift(1))
    lr = lr.where(lr.abs() < 0.7)                                   # raw prices: split days out of the volatility
    vol = lr.rolling(20, min_periods=10).std().shift(1)
    O = raw.pivot(index="date", columns="ticker", values="o").reindex(days)
    adj = pd.read_parquet(p("d1_all.parquet")).drop_duplicates(["date", "ticker"])
    adj = adj[adj.date.isin(days) & adj.ticker.isin(set(keep) | {"SPY"})]
    CA = adj.pivot(index="date", columns="ticker", values="c").reindex(days)
    OA = adj.pivot(index="date", columns="ticker", values="o").reindex(days)
    cols = pd.Index(sorted(set(keep) | {"SPY"}))
    f32 = lambda x: x.reindex(columns=cols).values.astype("float32")
    f64 = lambda x: x.reindex(columns=cols).values.astype("float64")
    _P = dict(days=days.values, cols=cols.values.astype(object), C=f64(C), O=f64(O), V=f32(V), CA=f64(CA), OA=f64(OA),
              ADV=f32(adv), PXL=f32(pxl), VOL=f32(vol), U=U.reindex(columns=cols).values.astype(bool))
    np.savez(fn, **_P)
    _P["days"] = pd.DatetimeIndex(_P["days"])
    _P["cols"] = pd.Index(_P["cols"])
    return _P


# ------------------------------------------------------------------ intraday bars, one request batch per day
def _bars_day(syms, d, tf, a, b):
    prm = dict(symbols=",".join(syms), timeframe=tf, start=utc(f"{d} {a}"), end=utc(f"{d} {b}"), limit=10000,
               adjustment="raw", feed="sip", sort="asc", asof="-")
    rows = []
    while True:
        j = A.get("bars", prm)
        for s_, bl in (j.get("bars") or {}).items():
            rows.extend((s_, x["t"], x["o"], x["h"], x["l"], x["c"], x["v"], x["n"]) for x in bl)
        if not j.get("next_page_token"):
            break
        prm["page_token"] = j["next_page_token"]
    return rows


def _day_one(job):
    """One day, every universe name: the 15:00-15:30 thirty-minute bar (reference = its close, the last
    consolidated trade before 15:30 that updates the last sale) and the 1-minute bars 16:00-16:09 (the closing
    cross is the print at the daily close in these bars)."""
    d, syms = job
    for k in range(4):
        try:
            r = _bars_day(syms, d, "30Min", "15:00:00", "15:29:59")
            c = _bars_day(syms, d, "1Min", "16:00:00", "16:09:59")
            break
        except RuntimeError as e:
            print("day err", d, str(e)[:150], flush=True)
            r = c = None
            time.sleep(5)
    if r is None:
        return None
    r = pd.DataFrame(r, columns=["ticker", "t", "o", "h", "l", "c", "v", "n"])
    r = r[r.t.str[11:16].isin(["19:00", "20:00"])]                 # the 15:00 ET bar (UTC 19:00 in summer, 20:00 in winter)
    c = pd.DataFrame(c, columns=["ticker", "t", "o", "h", "l", "c", "v", "n"])
    c["mm"] = c.t.str[14:16].astype(int) if len(c) else 0
    r["date"] = pd.Timestamp(d)
    c["date"] = pd.Timestamp(d)
    return r[["ticker", "date", "c", "l", "v", "n"]], c[["ticker", "date", "mm", "o", "h", "l", "v", "n"]]


def fetch_days(part=0, nparts=1, batch=20, workers=10):
    """Resumable: one pair of parquet files per batch of `batch` days."""
    P = panels()
    days, cols, U = P["days"], P["cols"], P["U"]
    half = np.isin(days.strftime("%Y-%m-%d"), list(HALF_DAYS))
    idx = [i for i in range(len(days)) if U[i].any() and not half[i]]
    t0 = time.time()
    for b_, k in enumerate(range(0, len(idx), batch)):
        if b_ % nparts != part:
            continue
        fr, fc = p("b30", f"ref_{k:05d}.parquet"), p("b30", f"auc_{k:05d}.parquet")
        if os.path.exists(fr) and os.path.exists(fc):
            continue
        jobs = [(days[i].strftime("%Y-%m-%d"), list(cols[U[i]]) + ["SPY"]) for i in idx[k:k + batch]]
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(_day_one, jobs))
        if any(x is None for x in res):
            print("batch failed, not saved", k, flush=True)
            continue
        pd.concat([x[0] for x in res], ignore_index=True).to_parquet(fr, index=False)
        pd.concat([x[1] for x in res], ignore_index=True).to_parquet(fc, index=False)
        print("days", k + batch, "/", len(idx), jobs[-1][0], f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ quoted spread sample (cost calibration)
def fetch_spread(per_year=70, seed=218):
    """Last NBBO quote at or before 15:45:00 and at or before 09:31:00 for random universe stock-days (per_year per
    calendar year, 2016-2026). Used only to check core.half_spread_model on these names (no returns involved)."""
    fn = p("spread_sample.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    P = panels()
    days, cols, U = P["days"], P["cols"], P["U"]
    half = np.isin(days.strftime("%Y-%m-%d"), list(HALF_DAYS))
    rng = np.random.default_rng(seed)
    jobs = []
    for y in range(2016, 2027):
        di = np.flatnonzero((days.year == y) & ~half)
        ii, jj = np.nonzero(U[di])
        k = rng.choice(len(ii), per_year, replace=False)
        jobs += [(di[ii[x]], jj[x]) for x in k]

    def one(job):
        i, j = job
        t, d = cols[j], days[i].strftime("%Y-%m-%d")
        out = dict(ticker=t, date=days[i], adv=float(P["ADV"][i, j]), pxl=float(P["PXL"][i, j]), vol=float(P["VOL"][i, j]))
        for hm, a, b in (("1545", "09:30:00", "15:45:00"), ("0931", "04:00:00", "09:31:00")):
            prm = dict(symbols=t, start=utc(f"{d} {a}"), end=utc(f"{d} {b}"), limit=5, feed="sip", sort="desc", asof="-")
            try:
                q = (A.get("quotes", prm).get("quotes") or {}).get(t, [])
            except RuntimeError as e:
                print("quote err", t, d, str(e)[:100], flush=True)
                q = []
            q = [x for x in q if x["bp"] > 0 and x["ap"] > x["bp"]]
            out["hs" + hm] = (q[0]["ap"] - q[0]["bp"]) / (q[0]["ap"] + q[0]["bp"]) * 1e4 if q else np.nan
            out["qt" + hm] = q[0]["t"] if q else None
        return out
    with ThreadPoolExecutor(8) as ex:
        d = pd.DataFrame(list(ex.map(one, jobs)))
    d.to_parquet(fn, index=False)
    return d


def spread_calib():
    """Scale factors for core.half_spread_model in this universe: mean quoted half-spread of the sample (each
    observation capped at 300 bp, the model's own cap) over the mean model value, never below 1."""
    from core import half_spread_model
    fn = p("spread_calib.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    d = fetch_spread()
    out = {"n": int(len(d))}
    for hm, key in (("15:45", "hs1545"), ("09:31", "hs0931")):
        m = half_spread_model(d.adv.values, d.pxl.values, np.nan_to_num(d.vol.values, nan=0.03), hm)
        ok = d[key].notna().values
        act = np.minimum(d[key].values[ok], 300.0)
        out[key] = dict(n=int(ok.sum()), sample_mean=float(act.mean()), sample_median=float(np.median(d[key].values[ok])),
                        model_mean=float(m[ok].mean()), model_median=float(np.median(m[ok])),
                        factor=float(max(1.0, act.mean() / m[ok].mean())))
    json.dump(out, open(fn, "w"), indent=1)
    return out


# ------------------------------------------------------------------ wide data set
_W = None


def limit_px(ref, x):
    """Buy limit: reference x (1 - X), rounded down to a cent."""
    return np.floor(ref * (1.0 - x) * 100.0 + 1e-6) / 100.0


def wide():
    global _W
    if _W is not None:
        return _W
    from core import half_spread_model
    P = panels()
    days, cols = P["days"], P["cols"]
    T, N = P["C"].shape
    W = dict(P)
    C = P["C"]
    rd = lambda pre: pd.concat([pd.read_parquet(p("b30", f)) for f in sorted(os.listdir(p("b30"))) if f.startswith(pre)],
                               ignore_index=True)
    b = rd("ref_").drop_duplicates(["ticker", "date"])
    ii, jj = days.get_indexer(b.date), cols.get_indexer(b.ticker)
    ok = (ii >= 0) & (jj >= 0)
    W["REF"] = np.full((T, N), np.nan)
    W["REF"][ii[ok], jj[ok]] = b.c.values[ok]
    W["HAVE"] = np.zeros(T, bool)                                    # days with intraday data
    W["HAVE"][np.unique(ii[ok])] = True
    a = rd("auc_")
    ii, jj = days.get_indexer(a.date), cols.get_indexer(a.ticker)
    ok = (ii >= 0) & (jj >= 0)
    a, ii, jj = a[ok], ii[ok], jj[ok]
    cl = C[ii, jj]
    at = (a.l.values - 1e-9 <= cl) & (cl <= a.h.values + 1e-9)       # a 16:00-16:09 minute bar that trades at the daily close
    a, ii, jj = a[at], ii[at], jj[at]
    o = np.argsort(a.v.values, kind="stable")                         # the largest such bar is written last
    W["V1600"] = np.full((T, N), np.nan, "float32")
    W["V1600"][ii[o], jj[o]] = a.v.values[o]
    del a, b
    W["AUC"] = np.nan_to_num(W["V1600"]) > 0                        # closing-cross proxy
    CA, OA = P["CA"], P["OA"]
    NXO, FACN, GAP = np.full((T, N), np.nan), np.full((T, N), np.nan), np.zeros((T, N), "int8")
    FAC = C / CA
    for k in range(10, 0, -1):                                      # the nearest later session with an open wins
        m = ~np.isnan(OA[k:])
        NXO[:-k][m] = OA[k:][m]
        FACN[:-k][m] = FAC[k:][m]
        GAP[:-k][m] = k
    W["RET"] = NXO / CA - 1.0                                       # close of D -> next open, split and dividend adjusted
    W["GAP"] = GAP
    W["SPLIT"] = np.abs(FACN / FAC - 1.0) > 0.05                    # corporate action above 5% effective at the exit day
    del NXO, FACN, FAC
    half = np.isin(days.strftime("%Y-%m-%d"), list(HALF_DAYS))
    last = np.zeros(T, bool)
    last[-1] = True
    W["ELIG"] = (P["U"] & ~half[:, None] & ~last[:, None] & W["HAVE"][:, None] & (W["REF"] >= 1.0) & (W["REF"] <= MAX_PX) & ~W["SPLIT"]
                 & (cols.values != "SPY")[None, :])
    k = spread_calib()
    vol = np.nan_to_num(P["VOL"], nan=0.03)
    adv, pxl = np.nan_to_num(P["ADV"], nan=ADV_LO), np.nan_to_num(P["PXL"], nan=MIN_PX)
    W["HS_C"] = (k["hs1545"]["factor"] * half_spread_model(adv, pxl, vol, "15:45")).astype("float32")
    W["HS_O"] = (k["hs0931"]["factor"] * half_spread_model(adv, pxl, vol, "09:31")).astype("float32")
    W["COST"] = ((1.3 + 2.5 + 0.1 * W["HS_C"]) + (1.3 + 2.5 + 0.1 * W["HS_O"])) / 1e4     # round trip, fraction
    W["half"] = half
    _W = W
    return W


RULES = ["rand", "freq", "aucshare", "aucdollar", "vol", "thin", "liq"]


def score(W, rule, x):
    """Ranking score of one rule, from data of the days before D only (higher = chosen first)."""
    T, N = W["C"].shape
    C = W["C"]
    if rule == "rand":
        return np.random.default_rng(218).random((T, N), dtype="float32")
    if rule == "freq":                                               # late falls of size X with a cross, past 60 sessions
        fall = (W["U"] & W["AUC"] & (C <= limit_px(W["REF"], x) + 1e-9)).astype("float32")
        cnt = pd.DataFrame(fall).rolling(60, min_periods=1).sum().shift(1).values
        volr = pd.DataFrame(np.nan_to_num(W["VOL"], nan=0.0)).rank(axis=1, pct=True).values.astype("float32")
        return cnt + 0.5 * volr                                      # ties: the more volatile name
    traded = ~np.isnan(C)
    if rule == "aucshare":                                           # 16:00 bar volume / day volume, 60-session mean
        sh = np.where(traded, np.nan_to_num(W["V1600"]) / np.maximum(W["V"], 1.0), np.nan).astype("float32")
        return pd.DataFrame(np.minimum(sh, 1.0)).rolling(60, min_periods=20).mean().shift(1).values
    if rule == "aucdollar":                                          # 16:00 bar dollars, 60-session median
        ad = np.where(traded, np.nan_to_num(W["V1600"]) * C, np.nan).astype("float32")
        return pd.DataFrame(ad).rolling(60, min_periods=20).median().shift(1).values
    if rule == "vol":
        return W["VOL"]
    if rule == "thin":
        return -W["ADV"]
    if rule == "liq":
        return W["ADV"]
    raise ValueError(rule)


def book_of(score, elig, k=BOOK):
    """Boolean matrix: the k highest scores among the eligible names of each day."""
    T, N = score.shape
    s = np.where(elig & ~np.isnan(score), score, -np.inf)
    bk = np.zeros((T, N), bool)
    for i in range(T):
        n = int(np.isfinite(s[i]).sum())
        if n == 0:
            continue
        top = np.argpartition(-s[i], min(k, n) - 1)[:min(k, n)]
        bk[i, top[np.isfinite(s[i, top])]] = True
    return bk


def fills_of(W, book, x, ref=None, touch=False, need_auc=True):
    """Orders of `book` whose official close is below the limit (touch=True: equal to it)."""
    days, cols = W["days"], W["cols"]
    R = W["REF"] if ref is None else ref
    L = limit_px(R, x)
    C = W["C"]
    hit = (np.abs(C - L) < 1e-9) if touch else (C < L - 1e-9)
    m = book & hit & (W["AUC"] if need_auc else True)
    ii, jj = np.nonzero(m)
    f = pd.DataFrame(dict(date=days[ii], ticker=cols[jj], ref=R[ii, jj], L=L[ii, jj],
                          C=C[ii, jj], ret_bar=W["RET"][ii, jj], gap=W["GAP"][ii, jj], cost=W["COST"][ii, jj],
                          hs_c=W["HS_C"][ii, jj], hs_o=W["HS_O"][ii, jj], v1600=W["V1600"][ii, jj],
                          auc=W["AUC"][ii, jj], adv=W["ADV"][ii, jj], pxl=W["PXL"][ii, jj], o_next_raw=np.nan))
    nx = np.minimum(ii + 1, len(days) - 1)
    f["o_next_raw"] = W["O"][nx, jj]
    return finish(f)


def finish(f, ret_col="ret_bar", noexit=0.0):
    """Returns and dollars per fill. No exit price within 10 sessions: gross return `noexit` (0 = flat, -1 = total
    loss), flagged in no_exit."""
    f = f.copy()
    f["no_exit"] = f[ret_col].isna()
    r = f[ret_col].fillna(noexit)
    f["sh"] = np.floor(NOTIONAL / f.L)
    f["ret_a"] = r                                                   # (a) filled at the official close
    f["ret_b"] = (1.0 + r) * f.C / f.L - 1.0                         # (b) filled at the limit
    f["net_a"], f["net_b"] = f.ret_a - f.cost, f.ret_b - f.cost
    f["usd_a"] = f.sh * f.C * f.net_a
    f["usd_b"] = f.sh * f.L * f.net_b
    f["year"] = pd.to_datetime(f.date).dt.year
    return f


def cl_t(x, day):
    """Mean and t-statistic with standard errors clustered by day."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, day = x[ok], np.asarray(day)[ok]
    n = len(x)
    if n < 5:
        return (x.mean() if n else np.nan), np.nan
    m = x.mean()
    s = pd.Series(x - m).groupby(pd.Series(day).values).sum().values
    g = len(s)
    if g < 3:
        return m, np.nan
    se = np.sqrt((s ** 2).sum() * g / (g - 1)) / n
    return m, (m / se if se > 0 else np.nan)


def stats(f, ndays):
    """Summary of a set of fills over a period of ndays order days."""
    yrs = ndays / 252.0
    out = dict(fills=len(f), fills_wk=len(f) / (ndays / 5.0) if ndays else np.nan)
    if not len(f):
        return out
    out["gross_a_bp"] = f.ret_a.mean() * 1e4
    out["cost_bp"] = f.cost.mean() * 1e4
    for v in ("a", "b"):
        m, t = cl_t(f["net_" + v].values, f.date.values)
        out[f"net_{v}_bp"], out[f"t_{v}"] = m * 1e4, t
        out[f"win_{v}"] = (f["net_" + v] > 0).mean()
        out[f"usd_yr_{v}"] = f["usd_" + v].sum() / yrs
        out[f"worst_{v}_bp"] = f["net_" + v].min() * 1e4
        out[f"med_{v}_bp"] = f["net_" + v].median() * 1e4
        by = f.groupby("year")["net_" + v].mean()
        out[f"pos_years_{v}"] = f"{int((by > 0).sum())}/{len(by)}"
    out["no_exit"] = int(f.no_exit.sum())
    out["net_b_bp_noexit_total_loss"] = (f.net_b - f.no_exit * (f.C / f.L)).mean() * 1e4
    out["fall_bp"] = (f.C / f.ref - 1).mean() * 1e4
    out["c_below_l_bp"] = (f.C / f.L - 1).mean() * 1e4
    return out


def period_mask(W, a, b):
    d = W["days"]
    return (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))


def order_days(W, a, b):
    m = period_mask(W, a, b) & ~W["half"]
    m[-1] = False
    return int(m.sum())




# ------------------------------------------------------------------ choice period
def grid(W, a, b):
    """Every rule and X on the order days in [a, b]: fills at the daily bar open exit."""
    pm = period_mask(W, a, b)[:, None]
    nd = order_days(W, a, b)
    rows, books = [], {}
    for x in XS:
        for rule in RULES:
            key = (rule, x) if rule == "freq" else rule
            if key not in books:
                books[key] = book_of(score(W, rule, x), W["ELIG"])
            bk = books[key] & pm
            f = fills_of(W, bk, x)
            r = dict(rule=rule, X=x, orders_day=bk.sum() / nd, **stats(f, nd))
            r["touch_fills"] = len(fills_of(W, bk, x, touch=True))
            r["below_no_auction"] = int((bk & ~W["AUC"] & (W["C"] < limit_px(W["REF"], x) - 1e-9)).sum())
            rows.append(r)
    return pd.DataFrame(rows), books


def choose(g):
    """Among settings that pass the tests on the choice period, the highest dollars a year at fill version (b);
    if none passes, the highest net bp per fill (b) among settings with at least one fill a week."""
    yrs_ok = g.pos_years_b.fillna("0/1").map(lambda s: int(s.split("/")[0]) >= 0.75 * int(s.split("/")[1]))
    ok = g[(g.net_b_bp > 0) & (g.t_b > 2) & yrs_ok & (g.usd_yr_b >= 200)]
    if len(ok):
        return ok.sort_values("usd_yr_b", ascending=False).iloc[0], True
    return g[g.fills_wk >= 1].sort_values("net_b_bp", ascending=False).iloc[0], False


def controls(W, bk, x, a, b, label):
    """Base rate, filled against unfilled, SPY late-fall days, earnings split, auction size: for one book."""
    pm = period_mask(W, a, b)
    nd = order_days(W, a, b)
    days = W["days"]
    rows = []
    el = W["ELIG"] & pm[:, None]
    ii, jj = np.nonzero(el)
    base = pd.DataFrame(dict(date=days[ii], ret=W["RET"][ii, jj], auc=W["AUC"][ii, jj], cost=W["COST"][ii, jj],
                             v1600=np.nan_to_num(W["V1600"][ii, jj]), c=W["C"][ii, jj], ref=W["REF"][ii, jj]))
    m, t = cl_t(base.ret.values, base.date.values)
    rows.append(dict(period=label, item="all eligible stock-days: close to next open, gross", n=len(base), bp=m * 1e4, t=t))
    rows.append(dict(period=label, item="all eligible stock-days: round-trip cost model", n=len(base), bp=base.cost.mean() * 1e4))
    rows.append(dict(period=label, item="eligible names a day (universe with a 15:30 reference)", n=nd, value=len(base) / nd))
    rows.append(dict(period=label, item="universe names a day (before the reference test)", n=nd,
                     value=(W["U"] & pm[:, None] & ~W["half"][:, None]).sum() / nd))
    rows.append(dict(period=label, item="share of eligible stock-days with a 16:00 bar (closing cross proxy)", n=len(base),
                     value=base.auc.mean()))
    au = base[base.auc]
    usd = au.v1600 * au.c
    rows.append(dict(period=label, item="closing cross dollars, median over eligible stock-days with a cross", n=len(au),
                     value=usd.median()))
    rows.append(dict(period=label, item="share of crosses where a $500 order is above 5% of the cross", n=len(au),
                     value=(NOTIONAL > 0.05 * usd).mean()))
    rows.append(dict(period=label, item="share of crosses where a $500 order is above 20% of the cross", n=len(au),
                     value=(NOTIONAL > 0.20 * usd).mean()))
    un_ = W["U"] & pm[:, None] & ~W["half"][:, None] & W["HAVE"][:, None]
    rows.append(dict(period=label, item="share of universe stock-days with a trade in the 15:00-15:30 bar", n=int(un_.sum()),
                     value=(un_ & ~np.isnan(W["REF"])).sum() / un_.sum()))
    for xx in XS:
        lf = base.c < limit_px(base.ref.values, xx) - 1e-9
        rows.append(dict(period=label, item=f"X={xx:.3f}: share of eligible stock-days closing below the limit", n=len(base),
                         value=lf.mean()))
        rows.append(dict(period=label, item=f"X={xx:.3f}: of those, share with a closing cross", n=int(lf.sum()),
                         value=base.auc[lf].mean()))
        m, t = cl_t(base.ret[lf & base.auc].values, base.date[lf & base.auc].values)
        rows.append(dict(period=label, item=f"X={xx:.3f}: every eligible name filled (any book): close to next open, gross",
                         n=int((lf & base.auc).sum()), bp=m * 1e4, t=t))
    # the book: filled against unfilled orders of the same days
    bkp = bk & pm[:, None]
    f = fills_of(W, bkp, x)
    fm = np.zeros(bk.shape, bool)
    fm[days.get_indexer(f.date), W["cols"].get_indexer(f.ticker)] = True
    ui, uj = np.nonzero(bkp & ~fm)
    un = pd.DataFrame(dict(date=days[ui], ret=W["RET"][ui, uj]))
    m, t = cl_t(f.ret_a.values, f.date.values)
    rows.append(dict(period=label, item="book: filled orders, close to next open, gross (a)", n=len(f), bp=m * 1e4, t=t))
    m, t = cl_t(un.ret.values, un.date.values)
    rows.append(dict(period=label, item="book: unfilled orders, close to next open, gross", n=len(un), bp=m * 1e4, t=t))
    dm = base.groupby("date").ret.mean()
    ex = f.ret_a.values - dm.reindex(f.date).values
    m, t = cl_t(ex, f.date.values)
    rows.append(dict(period=label, item="book: filled orders minus the same day's eligible-universe mean, gross (a)", n=len(f),
                     bp=m * 1e4, t=t))
    # SPY from 15:30 to the close
    sj = W["cols"].get_loc("SPY")
    spy = pd.Series(W["C"][:, sj] / W["REF"][:, sj] - 1.0, index=days)
    f["spy_late"] = spy.reindex(f.date).values
    for nm, sub in (("SPY fell more than 1% from 15:30 to the close", f[f.spy_late < -0.01]),
                    ("other days", f[~(f.spy_late < -0.01)])):
        for v in ("a", "b"):
            m, t = cl_t(sub["net_" + v].values, sub.date.values)
            rows.append(dict(period=label, item=f"book fills, {nm}: net ({v})", n=len(sub), bp=m * 1e4, t=t,
                             value=sub.date.nunique()))
    # earnings (Nasdaq calendar from 2019-06; a report dated D or the next session)
    try:
        import store
        e = store.read("earnings")[["symbol", "date"]].drop_duplicates()
        e["date"] = pd.to_datetime(e.date).dt.normalize()
        ek = set(zip(e.symbol, e.date))
        nxt = pd.Series(days[1:], index=days[:-1])
        f["earn"] = [((t_, d_) in ek) or ((t_, nxt.get(d_)) in ek) for t_, d_ in zip(f.ticker, f.date)]
        cov = f[f.date >= "2019-06-01"]
        for nm, sub in (("report dated D or D+1", cov[cov.earn]), ("no report", cov[~cov.earn])):
            for v in ("a", "b"):
                m, t = cl_t(sub["net_" + v].values, sub.date.values)
                rows.append(dict(period=label, item=f"book fills from 2019-06, {nm}: net ({v})", n=len(sub), bp=m * 1e4, t=t))
    except Exception as err:                                           # the calendar is optional
        print("earnings split skipped:", err)
    # exit delay, auction size of the fills
    rows.append(dict(period=label, item="book fills with no trade on the next session (exit later or total loss)", n=len(f),
                     value=(f.gap != 1).mean()))
    fr = f.sh / f.v1600
    for q in (0.05, 0.20, 1.0):
        rows.append(dict(period=label, item=f"book fills: order shares above {q:.0%} of the 16:00 bar volume", n=len(f),
                         value=(fr > q).mean()))
    rows.append(dict(period=label, item="book fills: median 16:00 bar dollars", n=len(f), value=(f.v1600 * f.C).median()))
    return pd.DataFrame(rows), f


def run_choice():
    W = wide()
    g, books = grid(W, START, CHOICE_END)
    g.to_csv(os.path.join(RES, "study218_choice.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    cols = ["rule", "X", "orders_day", "fills", "fills_wk", "gross_a_bp", "cost_bp", "net_a_bp", "t_a", "win_a", "usd_yr_a",
            "net_b_bp", "t_b", "win_b", "usd_yr_b", "pos_years_b", "worst_b_bp", "touch_fills", "below_no_auction"]
    print(g[cols].round(2).to_string(index=False))
    best, passed = choose(g)
    print("\nchosen:", best.rule, best.X, "passes the choice-period tests:", passed)
    key = (best.rule, best.X) if best.rule == "freq" else best.rule
    c, f = controls(W, books[key], best.X, START, CHOICE_END, "choice 2016-01..2023-12")
    c.to_csv(os.path.join(RES, "study218_controls.csv"), index=False, float_format="%.4f")
    print(c.round(3).to_string(index=False))
    by = pd.DataFrame([dict(period="choice", year=y, **stats(s_, order_days(W, f"{y}-01-01", f"{y}-12-31")))
                       for y, s_ in f.groupby("year")])
    print(by[["year", "fills", "fills_wk", "net_a_bp", "t_a", "net_b_bp", "t_b", "usd_yr_a", "usd_yr_b"]].round(2).to_string(index=False))
    by.to_csv(p("by_year_choice.csv"), index=False)
    fz = os.path.join(RES, "study218_frozen.json")
    if os.path.exists(fz):
        print("frozen file exists; not rewritten")
        return
    k = spread_calib()
    json.dump(dict(
        study=218, frozen_utc=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
        choice_period=[START, CHOICE_END], confirmation_period=[CONF_START, END],
        rule=best.rule, X=float(best.X), judged_fill_version="b (filled at the limit price)",
        passes_choice_period_tests=bool(passed),
        choice_row={k_: (None if isinstance(v, float) and not np.isfinite(v) else (v.item() if hasattr(v, "item") else v))
                    for k_, v in best.items()},
        universe=dict(min_prior_close=MIN_PX, adv20_median_low=ADV_LO, adv20_median_high=ADV_HI, max_ref=MAX_PX, min_ref=1.0,
                      half_days_excluded=True, skip_if_corporate_action_above_5pct_next_session=True),
        order=dict(reference="close of the 30-minute SIP bar 15:00-15:30 ET on day D; no order without a trade in that bar",
                   limit="reference x (1 - X) rounded down to a cent", size_usd=NOTIONAL, book=BOOK,
                   fill="official closing cross print exists and its price is strictly below the limit",
                   exit="official opening cross print of the next session; without one, the first regular trade, "
                        "charged the full 09:31 half-spread + 2.3 bp instead of the auction cost; no trade within "
                        "10 sessions: zero gross return, counted, with a total-loss line beside it"),
        cost=dict(per_side_bp="1.3 + 0.1 x half-spread + 2.5", close_leg_half_spread="core.half_spread_model 15:45 x factor",
                  open_leg_half_spread="core.half_spread_model 09:31 x factor", calibration=k),
        pass_rule=dict(period="2024-01-02..2026-12-23, frozen book, official prints",
                       tests=["mean net gain per fill at fill version (b) > 0 with t > 2 (clustered by day)",
                              "mean net (b) positive in at least 2 of the years 2024, 2025, 2026",
                              "at least $200 a year on the $10,000 book at fill version (b)"],
                       verdict="Pass: all three. Caveat: (b) fails but all three hold at fill version (a). Reject: otherwise.")),
        open(fz, "w"), indent=1)
    print("written", fz)




# ------------------------------------------------------------------ official prints (frozen book only)
def _print(t, day, kind):
    """Primary-exchange opening cross ('O') or closing cross ('6') of ticker t (as traded) on day: price, size,
    and the first regular trade seen before it (not odd lot, extended hours, late or out of sequence)."""
    if kind == "open":
        wins, cond = [("09:30:00", "09:33:00"), ("09:33:00", "10:00:00")], "O"
    else:
        wins, cond = [("15:59:59", "16:00:30"), ("16:00:30", "16:20:00")], "6"
    first = np.nan
    for wa, wb in wins:
        prm = dict(symbols=t, start=utc(f"{day} {wa}"), end=utc(f"{day} {wb}"), limit=10000, feed="sip", asof="-")
        for _ in range(3):
            j = A.get("trades", prm)
            for x in (j.get("trades") or {}).get(t, []):
                c = x.get("c", [])
                if np.isnan(first) and not set(c) & {"I", "T", "U", "Z"}:
                    first = x["p"]
                if cond in c:
                    return x["p"], x["s"], first
            if not j.get("next_page_token"):
                break
            prm["page_token"] = j["next_page_token"]
    return np.nan, np.nan, first


def fetch_prints(pairs, kind, workers=8):
    """pairs: (ticker, date). Cached in data/local/loc218/prints_<kind>.parquet."""
    fn = p(f"prints_{kind}.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "date", "px", "size", "first"])
    done = set(zip(have.ticker, pd.to_datetime(have.date)))
    todo = sorted({(t, pd.Timestamp(d)) for t, d in pairs} - done)
    print("prints", kind, "to fetch", len(todo), flush=True)

    def one(r):
        try:
            px, sz, fst = _print(r[0], r[1].strftime("%Y-%m-%d"), kind)
        except RuntimeError as e:
            print("print err", r, str(e)[:100], flush=True)
            return None
        return dict(ticker=r[0], date=r[1], px=px, size=sz, first=fst)
    for k in range(0, len(todo), 400):
        with ThreadPoolExecutor(workers) as ex:
            rows = [x for x in ex.map(one, todo[k:k + 400]) if x is not None]
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_parquet(fn, index=False)
        print("prints", kind, min(k + 400, len(todo)), "/", len(todo), flush=True)
    have["date"] = pd.to_datetime(have.date)
    for k in ("px", "size", "first"):
        have[k] = pd.to_numeric(have[k], errors="coerce")
    return have


def fetch_m1(W, bk, tag, a, b, workers=8):
    """Close of the last 1-minute bar starting 15:30..15:47 for the book names of each day in [a, b] (the 15:48
    arm; a name without a trade in those minutes keeps the 15:30 reference)."""
    fn = p("m1", f"{tag}_{a[:7]}_{b[:7]}.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    days, cols = W["days"], W["cols"]

    def one(i):
        syms = list(cols[bk[i]])
        d = days[i].strftime("%Y-%m-%d")
        prm = dict(symbols=",".join(syms), timeframe="1Min", start=utc(f"{d} 15:30:00"), end=utc(f"{d} 15:47:30"),
                   limit=10000, adjustment="raw", feed="sip", sort="asc", asof="-")
        out = {}
        while True:
            try:
                j = A.get("bars", prm)
            except RuntimeError as e:
                print("m1 err", d, str(e)[:100], flush=True)
                break
            for s_, bl in (j.get("bars") or {}).items():
                if bl:
                    out[s_] = bl[-1]["c"]
            if not j.get("next_page_token"):
                break
            prm["page_token"] = j["next_page_token"]
        return [(days[i], s_, c) for s_, c in out.items()]
    pm = period_mask(W, a, b)
    idx = [i for i in range(len(days)) if bk[i].any() and pm[i]]
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for rr in ex.map(one, idx) for r in rr]
    d = pd.DataFrame(rows, columns=["date", "ticker", "c1548"])
    d.to_parquet(fn, index=False)
    return d


def official_fills(W, bk, x, sample=None):
    """The frozen book scored with official prints (sample: at most that many random candidate orders): an order is filled when the closing cross print exists and its
    price is strictly below the limit. Exit at the opening cross of the exit session; without one, at the first
    regular trade (else the daily bar open), charged the full 09:31 half-spread + 2.3 bp for that leg."""
    days = W["days"]
    cand = pd.concat([fills_of(W, bk, x, need_auc=False), fills_of(W, bk, x, touch=True, need_auc=False)], ignore_index=True)
    if sample is not None and len(cand) > sample:
        cand = cand.sample(sample, random_state=218).sort_values(["date", "ticker"]).reset_index(drop=True)
    di = days.get_indexer(cand.date)
    cand["exit_date"] = days[np.minimum(di + np.maximum(cand.gap.values, 1), len(days) - 1)]
    cand["has_exit"] = cand.gap.values > 0
    jj = W["cols"].get_indexer(cand.ticker)
    cand["o_exit_raw"] = W["O"][days.get_indexer(cand.exit_date), jj]
    pc = fetch_prints(zip(cand.ticker, cand.date), "close")
    cand = cand.merge(pc.rename(columns={"px": "c_print", "size": "c_size", "first": "c_first"}), on=["ticker", "date"], how="left")
    cand["filled"] = cand.c_print.notna() & (cand.c_print < cand.L - 1e-9)
    cand["touch"] = cand.c_print.notna() & ((cand.c_print - cand.L).abs() < 1e-9)
    need = cand[(cand.filled | cand.touch) & cand.has_exit]
    po = fetch_prints(zip(need.ticker, need.exit_date), "open")
    cand = cand.merge(po.rename(columns={"date": "exit_date", "px": "o_print", "size": "o_size", "first": "o_first"}),
                      on=["ticker", "exit_date"], how="left")
    ex = cand.o_print.fillna(cand.o_first).fillna(cand.o_exit_raw)
    cand["exit_src"] = np.where(cand.o_print.notna(), "cross", np.where(cand.o_first.notna(), "first trade", "bar open"))
    cand["ret_off"] = (1.0 + cand.ret_bar) * (ex / cand.o_exit_raw) * (cand.C / cand.c_print.fillna(cand.C)) - 1.0
    cand.loc[~cand.has_exit, "ret_off"] = np.nan                     # no exit within 10 sessions: see finish()
    cand["cost_auction"] = cand.cost
    nocross = cand.o_print.isna()
    cand.loc[nocross, "cost"] = (3.8 + 0.1 * cand.hs_c[nocross] + cand.hs_o[nocross] + 2.3) / 1e4
    cand["C_bar"] = cand.C
    cand["C"] = cand.c_print.fillna(cand.C)
    return finish(cand, "ret_off")


def frozen():
    fz = os.path.join(RES, "study218_frozen.json")
    import subprocess
    st = subprocess.run(["git", "-C", A.ROOT, "status", "--porcelain", "--", fz], capture_output=True, text=True).stdout
    lg = subprocess.run(["git", "-C", A.ROOT, "log", "--oneline", "--", fz], capture_output=True, text=True).stdout
    if st.strip() or not lg.strip():
        raise SystemExit("results/study218_frozen.json must be committed before the confirmation is scored")
    return json.load(open(fz))


def run_confirm(choice_sample=600):
    Z = frozen()
    W = wide()
    rule, x = Z["rule"], Z["X"]
    days = W["days"]
    bk = book_of(score(W, rule, x), W["ELIG"])
    out, by = [], []
    periods = (("choice 2016-01..2023-12", START, CHOICE_END, choice_sample), ("confirmation 2024-01..2026-12", CONF_START, END, None))
    m1 = pd.concat([fetch_m1(W, bk, f"{rule}_{x}", a_, b_) for a_, b_ in M1_RANGES], ignore_index=True)
    R48 = W["REF"].copy()
    R48[days.get_indexer(m1.date), W["cols"].get_indexer(m1.ticker)] = m1.c1548.values
    m1_days = np.zeros(len(days), bool)
    for a_, b_ in M1_RANGES:
        m1_days |= period_mask(W, a_, b_)
    fills_all = []
    for lab, a, b, smp in periods:
        pm = period_mask(W, a, b)
        nd = order_days(W, a, b)
        ofp = official_fills(W, bk & pm[:, None], x, smp)
        ofp.to_parquet(p(f"official_{lab[:6]}.parquet"), index=False)
        fo = ofp[ofp.filled]
        fb = fills_of(W, bk & pm[:, None], x)
        pm48 = pm & m1_days
        f48 = fills_of(W, bk & pm48[:, None], x, ref=R48)
        fb48 = fills_of(W, bk & pm48[:, None], x)
        nd48 = int((pm48 & ~W["half"]).sum())
        if smp is None:
            out.append(dict(period=lab, version="frozen book, official prints (the test)", **stats(fo, nd),
                            touch_fills=int(ofp.touch.sum())))
            out.append(dict(period=lab, version="frozen book, official prints, fills without an exit as a total loss",
                            **stats(finish(fo.drop(columns=["no_exit"]), "ret_off", noexit=-1.0), nd)))
            out.append(dict(period=lab, version="frozen book, close equal to the limit (not counted as fills), official prints",
                            **stats(ofp[ofp.touch], nd)))
            for y, s_ in fo.groupby("year"):
                by.append(dict(period=lab, version="official prints", year=y,
                               **stats(s_, order_days(W, f"{y}-01-01", f"{y}-12-31"))))
        else:
            out.append(dict(period=lab, version=f"frozen book, official prints, random sample of {smp} candidate orders "
                                                "(per-fill figures only)", **stats(fo, nd)))
        out.append(dict(period=lab, version="frozen book, 16:00-bar fill proxy and daily bar open", **stats(fb, nd)))
        if nd48:
            out.append(dict(period=lab, version="frozen book, 15:48 reference (needs paid real-time data), bar proxy, "
                                                f"{nd48} days", **stats(f48, nd48)))
            out.append(dict(period=lab, version=f"frozen book, 15:30 reference on the same {nd48} days, bar proxy",
                            **stats(fb48, nd48)))
        for y, s_ in fb.groupby("year"):
            by.append(dict(period=lab, version="bar proxy", year=y, **stats(s_, order_days(W, f"{y}-01-01", f"{y}-12-31"))))
        fills_all.append(fo.assign(period=lab))
        # print checks
        hp = ofp.c_print.notna()
        out.append(dict(period=lab, version="check: candidate orders (bar close at or below the limit)", fills=len(ofp),
                        share_with_close_print=hp.mean(),
                        share_print_equals_bar_close=(ofp.c_print - ofp.C_bar).abs().lt(1e-9)[hp].mean(),
                        share_proxy_when_print=ofp.auc[hp].mean(), share_print_when_proxy=hp[ofp.auc].mean(),
                        proxy_volume_over_print_size_median=(ofp.v1600 / ofp.c_size)[hp & ofp.auc].median()))
        if len(fo):
            fr = fo.sh / fo.c_size
            out.append(dict(period=lab, version="check: official fills", fills=len(fo),
                            exit_at_cross=(fo.exit_src == "cross").mean(), exit_first_trade=(fo.exit_src == "first trade").mean(),
                            exit_bar_open=(fo.exit_src == "bar open").mean(), no_exit_10_sessions=(~fo.has_exit).mean(),
                            exit_later_than_next_session=(fo.gap > 1).mean(),
                            order_above_5pct_of_close_cross=(fr > 0.05).mean(), order_above_20pct_of_close_cross=(fr > 0.20).mean(),
                            order_above_100pct_of_close_cross=(fr > 1.0).mean(), median_close_cross_usd=(fo.c_size * fo.C).median(),
                            order_above_5pct_of_open_cross=(fo.sh / fo.o_size > 0.05)[fo.o_size.notna()].mean(),
                            order_above_20pct_of_open_cross=(fo.sh / fo.o_size > 0.20)[fo.o_size.notna()].mean(),
                            median_open_cross_usd=(fo.o_size * fo.o_print).median(),
                            cross_minus_bar_open_bp=((fo.o_print / fo.o_exit_raw - 1)[fo.o_print.notna()]).mean() * 1e4))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(RES, "study218_confirm.csv"), index=False, float_format="%.4f")
    pd.DataFrame(by).to_csv(os.path.join(RES, "study218_by_year.csv"), index=False, float_format="%.4f")
    fa = pd.concat(fills_all, ignore_index=True)
    keep = ["period", "date", "ticker", "ref", "L", "C", "C_bar", "c_size", "sh", "exit_date", "exit_src", "o_print",
            "o_size", "o_first", "o_exit_raw", "gap", "no_exit", "ret_bar", "ret_a", "ret_b", "cost", "net_a", "net_b", "usd_a", "usd_b",
            "adv", "pxl", "hs_c", "hs_o", "v1600"]
    fa[keep].to_csv(os.path.join(RES, "study218_fills.csv"), index=False, float_format="%.6f")
    # all settings on the confirmation period (context only: bar proxy; the test is the frozen row above)
    g, _ = grid(W, CONF_START, END)
    g.insert(0, "period", "confirmation, bar proxy (context)")
    g.to_csv(os.path.join(RES, "study218_confirm_all_settings.csv"), index=False, float_format="%.4f")
    c2, _ = controls(W, bk, x, CONF_START, END, "confirmation 2024-01..2026-12")
    c1 = pd.read_csv(os.path.join(RES, "study218_controls.csv"))
    c1 = c1[c1.period.str.startswith("choice")]
    pd.concat([c1, c2], ignore_index=True).to_csv(os.path.join(RES, "study218_controls.csv"), index=False, float_format="%.4f")
    # verdict
    t = res[(res.period.str.startswith("confirmation")) & (res.version.str.contains("the test"))].iloc[0]
    yy = pd.DataFrame(by)
    yy = yy[(yy.period.str.startswith("confirmation")) & (yy.version == "official prints")]

    def passes(v):
        return bool(t.get(f"net_{v}_bp", -1) > 0 and t.get(f"t_{v}", 0) > 2 and (yy[f"net_{v}_bp"] > 0).sum() >= 2
                    and t.get(f"usd_yr_{v}", 0) >= 200)
    verdict = "Pass" if passes("b") else ("Caveat" if passes("a") else "Reject")
    json.dump(dict(verdict=verdict, pass_b=passes("b"), pass_a=passes("a"),
                   test_row={k: (None if isinstance(v, float) and not np.isfinite(v) else (v.item() if hasattr(v, "item") else v))
                             for k, v in t.dropna().items()}),
              open(os.path.join(RES, "study218_verdict.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(res.dropna(axis=1, how="all").round(3).to_string(index=False))
    print(yy.round(2).to_string(index=False))
    print(c2.round(3).to_string(index=False))
    print("VERDICT", verdict)




def run_sizes():
    """Closing-cross size against a $500 order for every eligible stock-day and for every close below the limit.
    The 16:00-16:09 bar volume counts the cross twice until 2023 (median bar volume / print size 2.07 in the frozen
    book's prints for 2016-2023, 1.10 for 2024-2026), so it is divided by that ratio."""
    W = wide()
    rows = []
    for lab, a, b, k in (("choice 2016-01..2023-12", START, CHOICE_END, 2.07), ("confirmation 2024-01..2026-12", CONF_START, END, 1.10)):
        el = W["ELIG"] & period_mask(W, a, b)[:, None]
        sets = [("all eligible stock-days", el & W["AUC"], int(el.sum()))]
        for x in XS:
            below = el & (W["C"] < limit_px(W["REF"], x) - 1e-9)
            sets.append((f"closes below the limit, X={x:.3f}", below & W["AUC"], int(below.sum())))
        for nm, m, n_all in sets:
            usd = W["V1600"][m] / k * W["C"][m]
            rows.append(dict(period=lab, set=nm, stock_days=n_all, share_with_cross=m.sum() / n_all, median_cross_usd=np.median(usd),
                             p10_cross_usd=np.percentile(usd, 10), order_above_5pct=(NOTIONAL > 0.05 * usd).mean(),
                             order_above_20pct=(NOTIONAL > 0.20 * usd).mean(), order_above_100pct=(NOTIONAL > usd).mean()))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RES, "study218_auction_size.csv"), index=False, float_format="%.4f")
    print(r.round(3).to_string(index=False))




# ------------------------------------------------------------------ forward test of the unregistered lead (study 218L)
LEAD_FROZEN = os.path.join(RES, "study218L_frozen.json")


def lead_stats(f, ndays, min_cross):
    """Summary of official fills for the forward test. Fill version (a) = official close, (b) = limit; "small
    cross at the limit" prices every fill whose closing cross (print size x print price) is below min_cross at the
    limit and the others at the close. Best fills are ranked by dollars at (a)."""
    out = stats(f, ndays)
    if not len(f):
        return out
    small = (f.c_size * f.C < min_cross).values
    net_h = np.where(small, f.net_b, f.net_a)
    m, t = cl_t(net_h, f.date.values)
    out.update(small_cross_share=small.mean(), net_small_at_limit_bp=m * 1e4, t_small_at_limit=t,
               usd_yr_small_at_limit=np.where(small, f.usd_b, f.usd_a).sum() / (ndays / 252.0),
               usd_total_a=f.usd_a.sum(),
               top10_share_of_usd_a=f.usd_a.nlargest(10).sum() / f.usd_a.sum() if f.usd_a.sum() > 0 else np.nan,
               median_close_cross_usd=(f.c_size * f.C).median(),
               exit_at_cross=(f.exit_src == "cross").mean())
    g = f.drop(f.usd_a.nlargest(5).index)
    m, t = cl_t(g.net_a.values, g.date.values)
    out.update(ex5_fills=len(g), ex5_net_a_bp=m * 1e4, ex5_t_a=t, ex5_usd_yr_a=g.usd_a.sum() / (ndays / 252.0))
    return out


def run_forward(start, end, lookback_days=190):
    """Forward test of the lead frozen in results/study218L_frozen.json: rebuild the book of every order day in
    [start, end] from data before that day, score it with official prints, write results/study218L_forward.csv
    (one row per fill) and results/study218L_forward_summary.csv. Uses its own caches in data/local/loc218/fwd/
    (daily bars are fetched again on every run; intraday day files and prints are kept) and reads no result file
    other than the frozen rule."""
    global DIR, START, END, _P, _W
    Z = json.load(open(LEAD_FROZEN))
    x, rule = Z["X"], Z["rule"]
    assert rule == "freq" and Z["order"]["size_usd"] == NOTIONAL and Z["order"]["book"] == BOOK
    t0 = time.time()
    nreq = [0]
    get0 = A.get

    def counted(path, params, tries=8):
        nreq[0] += 1
        return get0(path, params, tries)
    A.get = counted
    DIR = os.path.join(A.LOCAL, "loc218", "fwd")
    os.makedirs(p("b30"), exist_ok=True)
    _P = _W = None
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    START = (pd.Timestamp(start) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    END = min(pd.Timestamp(end) + pd.Timedelta(days=16), today).strftime("%Y-%m-%d")
    for f in ("d1_raw.parquet", "d1_all.parquet", "panels.npz"):      # the daily window is fetched again on every run
        if os.path.exists(p(f)):
            os.remove(p(f))
    json.dump({"n": 0, "hs1545": {"factor": Z["cost"]["half_spread_factor"]}, "hs0931": {"factor": Z["cost"]["half_spread_factor"]}},
              open(p("spread_calib.json"), "w"))
    fetch_daily()
    P = panels()
    days, cols, U = P["days"], P["cols"], P["U"]
    half = np.isin(days.strftime("%Y-%m-%d"), list(HALF_DAYS))
    i0 = int(np.searchsorted(days, pd.Timestamp(start)))
    i1 = int(np.searchsorted(days, pd.Timestamp(end), side="right"))
    if i0 < 81:
        raise SystemExit("not enough daily history before the start")
    todo = [i for i in range(i0 - 60, i1) if U[i].any() and not half[i]
            and not os.path.exists(p("b30", f"auc_{days[i].date()}.parquet"))]
    print("forward: sessions", len(days), "order days", i1 - i0, "intraday days to fetch", len(todo), flush=True)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(_day_one, [(days[i].strftime("%Y-%m-%d"), list(cols[U[i]]) + ["SPY"]) for i in todo]))
    for i, r in zip(todo, res):
        if r is None:
            raise SystemExit(f"intraday bars failed for {days[i].date()}; run again")
        r[0].to_parquet(p("b30", f"ref_{days[i].date()}.parquet"), index=False)
        r[1].to_parquet(p("b30", f"auc_{days[i].date()}.parquet"), index=False)
    W = wide()
    cover = (~np.isnan(W["REF"]) & U).sum(1) / np.maximum(U.sum(1), 1)
    odd = (cover < 0.5) & ~half & (np.arange(len(days)) >= i0 - 60) & (np.arange(len(days)) < i1)
    if odd.any():                                                       # an unlisted early close: no orders
        print("days with under half of the universe trading 15:00-15:30, no orders:", [str(d.date()) for d in days[odd]])
        W["ELIG"][odd] = False
    pm = period_mask(W, start, end) & ~W["half"] & ~odd
    pm[-1] = False                                                      # the last session has no exit yet
    nd = int(pm.sum())
    sc = score(W, rule, x)
    books = {"lead": book_of(sc, W["ELIG"])}
    v = Z["variant_for_information"]
    books["variant"] = book_of(sc, W["ELIG"] & (score(W, "aucdollar", x) >= v["min_median_cross_usd"]))
    fills, rows = [], []
    for nm, bk in books.items():
        of = official_fills(W, bk & pm[:, None], x)
        fo = of[of.filled].copy()
        fo.insert(0, "book", nm)
        fills.append(fo)
        r = dict(book=nm, first_order_day=str(days[pm][0].date()) if nd else None,
                 last_order_day=str(days[pm][-1].date()) if nd else None, order_days=nd,
                 orders_day=(bk & pm[:, None]).sum() / max(nd, 1), touch_not_filled=int(of.touch.sum()),
                 **lead_stats(fo, nd, Z["pass_rule"]["small_cross_usd"]))
        rows.append(r)
    fa = pd.concat(fills, ignore_index=True)
    keep = ["book", "date", "ticker", "ref", "L", "C", "C_bar", "c_size", "sh", "exit_date", "exit_src", "o_print", "o_size",
            "o_first", "o_exit_raw", "gap", "no_exit", "ret_a", "ret_b", "cost", "net_a", "net_b", "usd_a", "usd_b", "adv", "pxl",
            "hs_c", "hs_o"]
    fa[keep].to_csv(os.path.join(RES, "study218L_forward.csv"), index=False, float_format="%.6f")
    sm = pd.DataFrame(rows)
    lead = sm.iloc[0]
    n = int(lead.fills)
    ready = n >= Z["pass_rule"]["min_fills"]
    ok = bool(ready and lead.get("t_a", 0) > 2 and lead.get("net_a_bp", 0) > 0 and lead.get("net_small_at_limit_bp", 0) > 0)
    sm["status"] = ["Pass" if ok else ("Fail" if ready else f"not scorable yet ({n} of {Z['pass_rule']['min_fills']} fills)"),
                    "information only"]
    sm.to_csv(os.path.join(RES, "study218L_forward_summary.csv"), index=False, float_format="%.4f")
    A.get = get0
    pd.set_option("display.width", 250)
    for _, r in sm.iterrows():
        print(f"\n{r.book}: {r.status}; order days {r.order_days} ({r.first_order_day}..{r.last_order_day}), "
              f"orders a day {r.orders_day:.1f}, fills {int(r.fills)} ({r.fills_wk:.1f} a week), close equal to limit {r.touch_not_filled}")
        if r.fills:
            print(f"  (a) filled at the official close: net {r.net_a_bp:+.1f} bp, t {r.t_a:.2f}, win {r.win_a:.0%}, median {r.med_a_bp:+.1f} bp, "
                  f"${r.usd_yr_a:+,.0f} a year, worst fill {r.worst_a_bp / 100:+.1f}%")
            print(f"  (b) filled at the limit: net {r.net_b_bp:+.1f} bp, t {r.t_b:.2f}, ${r.usd_yr_b:+,.0f} a year")
            print(f"  crosses under ${Z['pass_rule']['small_cross_usd']:,.0f} at the limit, others at the close ({r.small_cross_share:.0%} of fills): "
                  f"net {r.net_small_at_limit_bp:+.1f} bp, t {r.t_small_at_limit:.2f}, ${r.usd_yr_small_at_limit:+,.0f} a year")
            top = "more than all" if not np.isfinite(r.top10_share_of_usd_a) else f"{r.top10_share_of_usd_a:.0%}"
            print(f"  10 best fills hold {top} of the dollars at (a) (total ${r.usd_total_a:+,.0f}); without the 5 best fills: net {r.ex5_net_a_bp:+.1f} bp, "
                  f"t {r.ex5_t_a:.2f}, ${r.ex5_usd_yr_a:+,.0f} a year; median closing cross ${r.median_close_cross_usd:,.0f}; "
                  f"exit at the opening cross {r.exit_at_cross:.0%}; fills without an exit {int(r.no_exit)}")
    print(f"\nrequests {nreq[0]}, run time {time.time() - t0:.0f}s")




if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "daily":
        fetch_daily(tuple(sys.argv[2:]) or ("raw", "all"))
    elif cmd == "panels":
        P = panels()
        print(P["U"].shape, "universe names a day: mean", P["U"].sum(1)[25:].mean())
    elif cmd == "days":
        fetch_days(*(int(x) for x in sys.argv[2:4]))
    elif cmd == "spread":
        print(json.dumps(spread_calib(), indent=1))
    elif cmd == "choice":
        run_choice()
    elif cmd == "confirm":
        run_confirm()
    elif cmd == "sizes":
        run_sizes()
    elif cmd == "forward":
        run_forward(sys.argv[2], sys.argv[3])
