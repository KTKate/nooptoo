"""Study 219: S&P SmallCap 600 deletions that leave the S&P 1500: buy the last closing auction in the index.

Question
  When a stock is removed from the S&P SmallCap 600 and leaves the S&P 1500 entirely (not moved up to the S&P 400 or
  500, not acquired), index funds must sell it by the effective date. Does buying it in the closing auction of its
  last day in the index and holding 5 to 40 trading days beat IJR after costs, for a $10,000 Alpaca account?
  Background: study 17 rejected S&P 500 additions and deletions; Greenwood and Sammon (2022) found the S&P 500
  index effect near zero. S&P 600 deletions had not been tested here.

Data (caches in data/local/sp600_219/, not committed)
  events  Wikipedia "List of S&P 600 companies", table of changes (502 rows, effective dates 2019-12-17 ..
          2026-11-17), with the date of the cited S&P release (announcement date, 98.6% of rows). The same tables
          of "List of S&P 400 companies" and "Historical components of the S&P 500" (the S&P 500 list page no
          longer carries a changes table) are used to find removals that moved up. User-Agent
          "nooptoo-research/1.0 (stock research script)".
  check   Monthly snapshots of the constituent table (page revision current at the start of each month, 2019-11 ..
          2026-12) to check removed tickers and how complete the table is. Before 2021-04 the constituent table
          was not maintained (about 1,000 rows), so the check starts in 2021-04.
  prices  Alpaca daily bars (read-only market data, SIP), adjustment=all (splits, dividends: total return) and raw,
          with asof = the last day in the index, so that the ticker is resolved to the company that had it on that
          day and later renames are followed. 140 calendar days before to 80 after each event. IJR the same way.
          The daily close is the official closing auction price. Opening crosses ('O' print of the primary
          exchange, SIP trades) on the first day out for the event set and IJR (entry variant).
  Cleaning rules (fixed before any return was looked at; see load_bars and trim): bars with zero volume are
          dropped (Alpaca carries the last price forward after a halt or delisting); a day on which the adjusted
          move is larger than the raw move by more than 0.25 in logs uses the raw return (bad adjustment); bars
          after a gap of more than 5 trading days following the event are dropped (a returning ticker is a new
          security).

Classification (see classify): each removal is, first match wins, rename (ticker or name change, not an index
  change); a_up400 / a_up500 (the ticker is in the Added column of the S&P 400 / 500 table within 7 days, or the
  text says it moved up); b_bankrupt (Chapter 11, bankruptcy, liquidation, suspended, delist); b_acq (acquired,
  merged, taken private); c (everything else: "no longer representative of the small-cap market space", "Market
  capitalization change"). Class c is the event set. Additions: add_from400 / add_from500 / add_spin / add_new
  (from outside the S&P 1500). One ticker corrected by hand (UNIT -> UNT, Unit Corp) and one class (CMO, a merger).

Design (fixed before the confirmation period was scored)
  * The date in the table is the effective date (the change applies before the open). L = the last trading day
    before it. Entry: official close of L (market-on-close order). Exit: official close of L + H trading days,
    H in {5, 10, 20, 40}. A stock without a trade on L is not tradable and is left out (counted).
  * If the stock stops trading before the exit day its last traded close is used (status "stopped"); a second
    figure sets these cases to -100%.
  * Return per trade: stock total return minus IJR total return over the same days, minus costs. Cost per side:
    1.3 + 0.1 x half-spread + 2.5 bp, half-spread from core.half_spread_model (20-day median dollar volume, raw
    price and 20-day volatility through the day before, "15:45"). A second figure charges the full half-spread.
  * Variant: entry at the opening cross of the first day out (cost with the "09:31" half-spread).
  * t: mean / standard error clustered by entry day (many deletions share a rebalance day). The plain t is also
    reported.
  * Book: $10,000, $2,000 a position in whole shares, at most 5 open; a slot freed at a close can be reused at
    that close; surplus events of a day are taken in alphabetical ticker order; idle cash earns nothing. Dollars a
    year = position P&L net of costs / years of the period; also the same minus IJR over the same days.
  * Choice period: effective dates 2019-12-01 .. 2023-12-31. Settings: H x {all, price >= $5, price < $5, 60-day
    excess return <= -20%, > -20%, 20-day median dollar volume >= $5M, < $5M} = 28 (price = raw close of the day
    before L; the 60-day return ends the day before L). Chosen mechanically: the highest clustered t of the net
    excess among settings with at least 30 events.
  * Confirmation: effective dates from 2024-01-01 to the last event whose exit day has passed, scored once after
    results/study219_frozen.json and this script were committed. Pass: clustered t > 2, mean net excess positive
    in at least 2 of the 3 years 2024-2026, and at least $200 a year on the book (both the P&L and the P&L minus
    IJR).
  * Controls (gross excess over IJR from the close of L): additions from outside the S&P 1500, additions moved
    down from the 400 / 500, spin-off additions, removals moved up to the 400 / 500. Splits (reported, not
    filters): year, 60-day return before the event, price, dollar volume.

Output
  results/study219_events.csv    every change with its classification
  results/study219_frozen.json   the chosen rule and the pass rule (committed before the confirmation)
  results/study219_choice.csv    choice period: every setting, splits, controls
  results/study219_confirm.csv   confirmation period: the frozen rule (frozen = True), every setting, splits, controls
  results/study219_trades.csv    every class c event of both periods with its returns
  results/study219_by_year.csv   net excess by year, all events and the frozen condition, each H

Results (run 2026-12-26, prices to 2026-12-24; the text below was added after the confirmation was scored, the
code and the design above are as committed in 6cf7e04)
  Events: 502 changes. By year (rows / class c): 2019 4/2, 2020 51/20, 2021 58/12, 2022 60/24, 2023 94/65,
    2024 77/44, 2025 73/30, 2026 85/29. Classes of the removals: c 226, acquired 159, moved up 98, bankrupt or
    suspended 9, renames 10. From 2021-04 to 2026-12 the monthly constituent snapshots show 461 departures, 419 of
    them in the table. Of the 42 others most are ticker changes; at least two are removals missing from the table
    (ANIK and ENTA, 2023-09) and three 2026 cases (IAC, VSCO, MSGS) were not identified. 2019-12 .. 2021-03 cannot
    be checked and has fewer rows a year (51, 58) than later years, so it is probably incomplete.
  Data checks: 225 of 226 class c removals traded on their last day in the index (GTX was halted); volume that
    day was 12.6 times the 20-day median (above 2 times for 96%), which confirms tickers and dates. Opening cross
    found for all 224 first days out. One bad adjustment replaced by rule 2 in the event set (DOUG 2023-06-21).
  Choice period (2019-12 .. 2023-12): 123 class c removals, 122 tradable.
    All events, net excess over IJR: H5 +3.10% (clustered t 1.73), H10 +3.16% (1.21), H20 +0.79% (0.33),
    H40 -0.77% (-0.26). Chosen: H = 5, price >= $5: 67 events, +4.08% a trade (median +2.08%, clustered t 2.37,
    plain t 3.07, win 63%), positive in 4 of 4 years, book +$1,012 a year (+$981 over IJR), 48 taken, 19 skipped.
    It was the only one of 28 settings that passed the rule on the choice period. Stopped before the exit (last
    exchange price used; all moved to OTC after bankruptcy): VAL, OAS, GPOR, BGG, TLRD, BBBY; none of them is in
    the chosen setting.
  Confirmation (2024-01-02 .. 2026-11-17, 103 class c removals, all tradable, every exit day reached):
    Frozen rule H = 5, price >= $5: 79 events on 19 entry days, gross +0.88%, cost 0.10%, net excess +0.78% a
    trade (median +0.89%, clustered t 0.53, plain t 0.83, win 57%); 2024 +1.24% (36), 2025 -1.10% (23), 2026
    +2.13% (20); book +$333 a year, +$203 over IJR (54 taken, 25 skipped). Entry at the next open: +0.42%
    (t 0.29). All events: H5 +0.55% (t 0.37), H10 -0.35% (-0.24), H20 -0.14% (-0.07), H40 -1.14% (-0.61).
    One stock stopped before the exit (NVRI, bars end 2026-05-29; H >= 10 only).
  Context: from the announcement close to the last close in the index the event stocks lost 9.7% against IJR in
    the choice period (3.7% from the next open) and 2.5% in the confirmation period (0.7% from the next open, not
    significant). From the last close in the index to the next open they gained +0.99% (t 3.7) and +0.26% (t 3.0).
  Controls, gross excess over IJR after the close of L, choice / confirmation: additions from outside the S&P
    1500 H5 -0.32% / +0.10%, H40 -3.32% (t -2.1) / +0.99% (t 0.7); removals moved up to the 400 H5 +1.47% (t 2.0)
    / -1.95% (t -2.4); additions moved down from the 400 H5 -0.38% / +0.58%.
  Verdict: Reject. Two of the three conditions hold (2 of 3 years positive, $333 and $203 a year), but the net
    excess per trade is +0.78% with clustered t 0.53 against the required t above 2. The rebound after the forced
    selling that the choice period showed (+4.1% in five days) is about one fifth as large in 2024-2026 and not
    distinguishable from zero; the drop before the deletion that it reversed also shrank (9.7% to 2.5%).
  Limits: Wikipedia is the only event source (two known missing removals, early years unverified); Alpaca has no
    OTC prices, so stocks that moved to OTC keep their last exchange price (a -100% figure is in the result
    files); 79 confirmation trades on 19 days give a standard error of about 1.5%, so an edge below about 3% a
    trade cannot be confirmed with this sample. No orders are placed by this script.

    python src/study219_sp600_deletions.py events | prices | check | choice | freeze | dryrun | confirm | sample
"""
import difflib
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

os.environ.setdefault("OMP_NUM_THREADS", "2")
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
CACHE = os.path.join(ROOT, "data", "local", "sp600_219")
RES = os.path.join(ROOT, "results")
UA = {"User-Agent": "nooptoo-research/1.0 (stock research script)"}
WIKI = "https://en.wikipedia.org/w/api.php"
PAGES = {"600": "List of S&P 600 companies", "400": "List of S&P 400 companies",
         "500": "List of S&P 500 companies", "500h": "Historical components of the S&P 500"}

CHOICE = ("2019-12-01", "2023-12-31")            # effective dates used to choose the rule
CONFIRM_START = "2024-01-01"                     # effective dates scored once after the freeze
HS = [5, 10, 20, 40]
PER_NAME, MAX_POS, BOOK = 2000.0, 5, 10000.0
FEE_BP, SLIP_BP, AUCTION_FRAC = 1.3, 2.5, 0.1    # per side: 1.3 + 0.1 x half-spread + 2.5 bp
MIN_N = 30                                       # a setting needs this many choice-period events to be chosen
FROZEN = os.path.join(RES, "study219_frozen.json")
# The conditioning rules that may be chosen (fixed before any return was computed). Each uses only data known at
# the close of the day before the last day in the index (price: raw close of that day).
CONDS = {
    "all": lambda d: pd.Series(True, index=d.index),
    "px_ge5": lambda d: d.px_prev >= 5,
    "px_lt5": lambda d: d.px_prev < 5,
    "r60_le_m20": lambda d: d.r60x <= -0.20,
    "r60_gt_m20": lambda d: d.r60x > -0.20,
    "adv_ge5m": lambda d: d.adv >= 5e6,
    "adv_lt5m": lambda d: d.adv < 5e6,
}


def cpath(*a):
    p = os.path.join(CACHE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ------------------------------------------------------------------ Wikipedia
def _http(url, params, tries=8):
    """GET with the study's User-Agent; waits for Retry-After on 429 (the Wikimedia limit is per address)."""
    for k in range(tries):
        time.sleep(1.5)
        try:
            r = requests.get(url, params=params, headers=UA, timeout=90)
        except requests.RequestException as e:
            print("wiki net err", e, flush=True)
            time.sleep(5 * (k + 1))
            continue
        if r.status_code == 200:
            return r
        wait = float(r.headers.get("retry-after") or 10 * (k + 1))
        print("wiki", r.status_code, "wait", wait, flush=True)
        time.sleep(min(wait, 120) + 2)
    raise RuntimeError(f"wikipedia {r.status_code}")


def revisions(title):
    """(timestamp, revid) of every revision of the page since 2019-09 (cached)."""
    fn = cpath("wiki", re.sub(r"[^A-Za-z0-9]+", "_", title) + "_revisions.csv")
    if os.path.exists(fn):
        return pd.read_csv(fn, parse_dates=["ts"])
    rows, cont = [], {}
    while True:
        p = dict(action="query", prop="revisions", titles=title, rvlimit=500, rvprop="ids|timestamp",
                 rvend="2019-09-01T00:00:00Z", format="json", **cont)
        j = _http(WIKI, p).json()
        pg = list(j["query"]["pages"].values())[0]
        rows += [(x["timestamp"], x["revid"]) for x in pg.get("revisions", [])]
        if "continue" not in j:
            break
        cont = j["continue"]
    d = pd.DataFrame(rows, columns=["ts", "revid"])
    d["ts"] = pd.to_datetime(d.ts).dt.tz_localize(None)
    d.sort_values("ts").to_csv(fn, index=False)
    return d.sort_values("ts")


def wiki_html(title, at=None):
    """HTML of the page's revision that was current at `at` (timestamp), or the latest. Cached."""
    key = re.sub(r"[^A-Za-z0-9]+", "_", title) + ("_" + str(at)[:10] if at is not None else "_latest")
    fn = cpath("wiki", key + ".html")
    if os.path.exists(fn):
        return open(fn, encoding="utf-8").read()
    p = dict(title=title.replace(" ", "_"))
    if at is not None:
        rv = revisions(title)
        rv = rv[rv.ts <= pd.Timestamp(at)]
        if not len(rv):
            return ""
        p["oldid"] = int(rv.revid.iloc[-1])
    h = _http("https://en.wikipedia.org/w/index.php", p).text
    open(fn, "w", encoding="utf-8").write(h)
    return h


def _clean(x):
    return re.sub(r"\s+", " ", re.sub(r"\[\s*\w*\s*\d*\s*\]", "", x.replace("\xa0", " "))).strip()


def changes_table(h, min_rows=100):
    """The changes table (date, added ticker / name, removed ticker / name, reason) with the date of the cited
    source (S&P press release date as written in the citation) when the row has one."""
    from bs4 import BeautifulSoup
    s = BeautifulSoup(h, "lxml")
    best = None
    for t in s.find_all("table"):
        head = t.find("tr").get_text(" ", strip=True) if t.find("tr") else ""
        if "Added" in head and "Removed" in head and len(t.find_all("tr")) > min_rows:
            best = t
    if best is None:
        return pd.DataFrame()
    rows, span = [], {}
    for tr in best.find_all("tr"):
        cells = tr.find_all(["td"])
        if not cells:
            continue
        vals, ci = [], 0
        cells = list(cells)
        col = 0
        while col < 6:
            if col in span and span[col][0] > 0:
                vals.append(span[col][1])
                span[col] = (span[col][0] - 1, span[col][1])
                col += 1
                continue
            if ci >= len(cells):
                vals.append("")
                col += 1
                continue
            c = cells[ci]
            ci += 1
            v = _clean(c.get_text(" ", strip=True))
            if col == 5:
                cites = [a.get("href")[1:] for a in c.find_all("a") if (a.get("href") or "").startswith("#cite_note")]
                v = (v, cites)
            rs = int(c.get("rowspan") or 1)
            if rs > 1:
                span[col] = (rs - 1, v)
            vals.append(v)
            col += 1
        cites = vals[5][1] if isinstance(vals[5], tuple) else []
        if ci < len(cells):                                  # a separate reference column (S&P 500 page)
            cites = cites + [a.get("href")[1:] for a in cells[ci].find_all("a")
                             if (a.get("href") or "").startswith("#cite_note")]
        reason = vals[5][0] if isinstance(vals[5], tuple) else vals[5]
        src = pd.NaT
        for cid in cites:
            li = s.find(id=cid)
            if li is None:
                continue
            txt = li.get_text(" ", strip=True)
            m = re.search(r"((January|February|March|April|May|June|July|August|September|October|November|December)"
                          r" \d{1,2}, \d{4})\s*\.\s*Retrieved", txt) or \
                re.search(r"\.\s*((January|February|March|April|May|June|July|August|September|October|November|"
                          r"December) \d{1,2}, \d{4})\s*\.", txt)
            if not m:
                m = re.search(r"(\d{4}-\d{2}-\d{2})\s*\.\s*Retrieved", txt)
            if m:
                src = pd.to_datetime(m.group(1), errors="coerce")
                break
        rows.append(dict(date=pd.to_datetime(vals[0], errors="coerce"), add_t=vals[1], add_n=vals[2],
                         rem_t=vals[3], rem_n=vals[4], reason=reason, src_date=src))
    d = pd.DataFrame(rows)
    for k in ["add_t", "rem_t"]:
        d[k] = d[k].str.strip().str.upper().replace({"": None, "—": None, "-": None})
    return d[d.date.notna()].reset_index(drop=True)


def constituents(h):
    """Symbol and name of the constituent table of one page revision."""
    if not h:
        return pd.DataFrame(columns=["sym", "name"])
    for t in pd.read_html(io.StringIO(h)):
        cols = [str(c[-1] if isinstance(c, tuple) else c) for c in t.columns]
        sc = [c for c in cols if re.search(r"symbol|ticker", c, re.I)]
        nc = [c for c in cols if re.search(r"security|company|name", c, re.I)]
        if sc and nc and len(t) > 300:
            t.columns = cols
            return pd.DataFrame({"sym": t[sc[0]].astype(str).str.strip().str.upper(),
                                 "name": t[nc[0]].astype(str).str.strip()})
    return pd.DataFrame(columns=["sym", "name"])


def _norm(n):
    n = re.sub(r"[^a-z0-9 ]", " ", str(n).lower())
    n = re.sub(r"\b(inc|incorporated|corp|corporation|company|co|holdings|holding|group|ltd|plc|the|trust|"
               r"class a|class b|lp|llc|sa|nv)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


RENAME_RE = re.compile(r"under (the ticker |new )?symbol|rebrand|being renamed|Ticker symbol .* changed|"
                       r"ticker change to|will trade on the NYSE under", re.I)
UP_RE = re.compile(r"which replaced .* in the S&P (400|500)|moved to the S&P (400|500)|moved up|"
                   r"to the S&P 400 replacing|mid-cap market space", re.I)
BK_RE = re.compile(r"Chapter 11|bankruptcy|liquidation|suspended from|delist", re.I)
ACQ_RE = re.compile(r"acquired|merged with|merger|ceased to be publicly traded|taken private", re.I)
A400_RE = re.compile(r"(moved|moved down) from the S&P (MidCap )?400|moved down from the S&P 400", re.I)
A500_RE = re.compile(r"moved from the S&P 500", re.I)
SPIN_RE = re.compile(r"spun off|spin-off|spin off", re.I)


def classify(ev, t400, t500):
    """Classification rule (text of the reason with the removed ticker written <R> and the added ticker <A>;
    first match wins):
      removal side
        rename   the reason says the ticker or name changed (RENAME_RE) and does not say '<R> was removed' or
                 '<R> was acquired': not an index change.
        a_up400 / a_up500  the removed ticker is in the Added column of the S&P 400 / S&P 500 changes table with a
                 date within 7 calendar days, or the reason matches UP_RE ('which replaced X in the S&P 400',
                 'moved to the S&P 400', 'moved up', 'mid-cap market space').
        b_bankrupt  the reason matches BK_RE (Chapter 11, bankruptcy, liquidation, suspended, delist).
        b_acq    the reason matches ACQ_RE (acquired, merged, merger, ceased to be publicly traded, taken private).
        c        everything else ('no longer representative of the small-cap market space', 'Market
                 capitalization change.' and the like): the event set. c_flag notes rows whose text has neither
                 phrase.
      addition side
        rename (as above); add_from400 / add_from500 (the added ticker is in the Removed column of that table
        within 7 days, or the text says 'moved (down) from the S&P 400 / 500'); add_spin (text says spun off);
        add_new (everything else: from outside the S&P 1500)."""
    def near(tab, col, tick, d):
        if tab is None or not len(tab) or not isinstance(tick, str):
            return False
        x = tab[(tab[col] == tick) & ((tab.date - d).abs() <= pd.Timedelta(days=7))]
        return len(x) > 0
    out = []
    for r in ev.itertuples():
        txt = r.reason or ""
        t = txt
        for tick, tag in ((r.rem_t_wiki, "<R>"), (r.add_t, "<A>")):
            if isinstance(tick, str) and tick:
                t = re.sub(r"\b" + re.escape(tick) + r"\b", tag, t)
        up400 = near(t400, "add_t", r.rem_t, r.date) or near(t400, "add_t", r.rem_t_wiki, r.date)
        up500 = near(t500, "add_t", r.rem_t, r.date) or near(t500, "add_t", r.rem_t_wiki, r.date)
        ren = bool(RENAME_RE.search(t)) and not re.search(r"<R> was (removed|acquired)", t)
        if not isinstance(r.rem_t, str):
            rc = "none"
        elif ren:
            rc = "rename"
        elif up500:
            rc = "a_up500"
        elif up400:
            rc = "a_up400"
        elif UP_RE.search(t):
            rc = "a_up500" if re.search(r"moved to the S&P 500", t) else "a_up400"
        elif BK_RE.search(t):
            rc = "b_bankrupt"
        elif ACQ_RE.search(t):
            rc = "b_acq"
        else:
            rc = "c"
        flag = ""
        if rc == "c" and not re.search(r"no longer representative|Market capitalization change|"
                                       r"not representative", t, re.I):
            flag = "c_text_other"
        if rc.startswith("a_up") and not (up400 or up500):
            flag = "up_by_text_only"
        dn400 = near(t400, "rem_t", r.add_t, r.date)
        dn500 = near(t500, "rem_t", r.add_t, r.date)
        if not isinstance(r.add_t, str):
            ac = "none"
        elif ren:
            ac = "rename"
        elif dn500 or A500_RE.search(t):
            ac = "add_from500"
        elif dn400 or A400_RE.search(t):
            ac = "add_from400"
        elif SPIN_RE.search(t) and re.search(r"<A>[^.]*(spun off|spin)", t):
            ac = "add_spin"
        else:
            ac = "add_new"
        out.append((rc, ac, flag))
    ev["rem_class"], ev["add_class"], ev["flag"] = zip(*out)
    return ev


# Rows corrected by hand after reading the classified table (facts about the event only; no price or return was
# used). Key: (effective date, removed ticker as written on Wikipedia).
OVERRIDES = {("2021-10-19", "CMO"): ("b_acq", "Capstead Mortgage was merged into Benefit Street Partners Realty Trust")}
# Wrong removed tickers on Wikipedia that the snapshot check cannot catch (the constituent list before 2021-04 was
# not maintained: about 1,000 rows).
TICKER_FIX = {("2019-12-23", "UNIT"): "UNT"}          # Unit Corp is UNT; UNIT is Uniti Group, added the same day


def build_events():
    ev = changes_table(wiki_html(PAGES["600"]))
    t400 = changes_table(wiki_html(PAGES["400"]))
    t500 = changes_table(wiki_html(PAGES["500h"]))
    print("changes rows: 600", len(ev), "400", len(t400), "500", len(t500), flush=True)
    # monthly snapshots of the constituent table (revision current at the start of each month)
    snaps = {}
    for m in pd.period_range("2019-10", pd.Timestamp.today().strftime("%Y-%m"), freq="M"):
        at = m.start_time
        fn = cpath("snap", f"{m}.csv")
        if not os.path.exists(fn):
            constituents(wiki_html(PAGES["600"], at)).to_csv(fn, index=False)
            print("snapshot", m, flush=True)
        snaps[m.start_time] = pd.read_csv(fn, dtype=str)
    sk = sorted(snaps)
    ev["rem_t_wiki"] = ev.rem_t
    fix = []
    for i, r in ev.iterrows():
        if not isinstance(r.rem_t, str):
            fix.append("")
            continue
        prior = [k for k in sk if k < r.date][-3:]
        u = pd.concat([snaps[k] for k in prior]).drop_duplicates("sym") if prior else pd.DataFrame(columns=["sym", "name"])
        nm = _norm(r.rem_n)
        sim = lambda n: difflib.SequenceMatcher(None, nm, _norm(n)).ratio()
        names = dict(zip(u.sym, u.name))
        if r.rem_t in names and (sim(names[r.rem_t]) >= 0.5 or nm in _norm(names[r.rem_t])
                                 or _norm(names[r.rem_t]) in nm):
            fix.append("")
            continue
        sc = sorted(((sim(n), s) for s, n in names.items()), reverse=True)
        if sc and sc[0][0] >= 0.9 and (len(sc) < 2 or sc[1][0] < sc[0][0] - 0.05):
            ev.at[i, "rem_t"] = sc[0][1]
            fix.append(f"ticker {r.rem_t}->{sc[0][1]} by name in constituent snapshot")
        elif r.rem_t in names:
            fix.append(f"name differs from the snapshot name of this ticker ({names[r.rem_t]})")
        else:
            fix.append("removed ticker not in the 3 monthly constituent snapshots before the date")
    for (d, t), new in TICKER_FIX.items():
        m = (ev.date == pd.Timestamp(d)) & (ev.rem_t_wiki == t)
        assert m.sum() == 1, (d, t)
        ev.loc[m, "rem_t"] = new
        fix[int(np.flatnonzero(m.values)[0])] = f"ticker {t}->{new} by hand"
    ev["ticker_note"] = fix
    ev = classify(ev, t400, t500)
    for (d, t), (rc, why) in OVERRIDES.items():
        m = (ev.date == pd.Timestamp(d)) & (ev.rem_t_wiki == t)
        assert m.sum() == 1, (d, t, m.sum())
        ev.loc[m, "rem_class"] = rc
        ev.loc[m, "flag"] = "override: " + why
    ev = ev.sort_values(["date", "rem_t_wiki"], kind="stable").reset_index(drop=True)
    ev["event_id"] = np.arange(len(ev))
    ev["period"] = np.where(ev.date <= CHOICE[1], "choice", "confirm")
    cols = ["event_id", "date", "period", "rem_t", "rem_n", "rem_class", "add_t", "add_n", "add_class", "flag",
            "ticker_note", "rem_t_wiki", "src_date", "reason"]
    ev[cols].to_csv(os.path.join(RES, "study219_events.csv"), index=False)
    # completeness: removals implied by consecutive monthly snapshots against the table
    rows = []
    for a, b in zip(sk[:-1], sk[1:]):
        sa, sb = set(snaps[a].sym), set(snaps[b].sym)
        if len(sa) < 500 or len(sb) < 500:
            rows.append(dict(month=a, n_a=len(sa), gone=np.nan, gone_in_table=np.nan))
            continue
        gone = sa - sb
        win = ev[(ev.date >= a - pd.Timedelta(days=75)) & (ev.date <= b + pd.Timedelta(days=75))]
        known = set(win.rem_t.dropna()) | set(win.rem_t_wiki.dropna())
        rows.append(dict(month=a, n_a=len(sa), gone=len(gone), gone_in_table=len(gone & known),
                         missing=" ".join(sorted(gone - known))))
    comp = pd.DataFrame(rows)
    comp.to_csv(cpath("completeness.csv"), index=False)
    return ev, comp


def cmd_events():
    ev, comp = build_events()
    print(ev.groupby([ev.date.dt.year, "rem_class"]).size().unstack(fill_value=0).to_string())
    print(ev.groupby([ev.date.dt.year, "add_class"]).size().unstack(fill_value=0).to_string())
    print("flags:", ev.flag.value_counts().to_dict())
    print("ticker notes:", (ev.ticker_note != "").sum())
    print(ev[ev.ticker_note != ""][["date", "rem_t_wiki", "rem_t", "rem_n", "rem_class", "ticker_note"]].to_string())
    c = comp.copy()
    c["year"] = c.month.dt.year
    print(c.groupby("year")[["gone", "gone_in_table"]].sum().to_string())
    print(c[c.missing.fillna("") != ""][["month", "gone", "gone_in_table", "missing"]].to_string())


# ------------------------------------------------------------------ prices (Alpaca, read-only market data)
def _bars(symbols, start, end, adj, asof=None):
    """Daily bars for symbols in [start, end) with the symbol resolved as of `asof` (the company that had the
    ticker on that date; later renames are followed). Returns None when the request is refused."""
    import alpaca_data as A
    p = dict(symbols=",".join(symbols), timeframe="1Day", start=start + "T00:00:00Z", end=end, limit=10000,
             adjustment=adj, feed="sip", sort="asc")
    if asof:
        p["asof"] = asof
    rows = []
    while True:
        try:
            j = A.get("bars", p)
        except RuntimeError as e:
            print("bars err", symbols[:4], str(e)[:120], flush=True)
            return None
        for s, bl in (j.get("bars") or {}).items():
            rows.extend((s, x["t"][:10], x["o"], x["h"], x["l"], x["c"], x["v"]) for x in bl)
        if not j.get("next_page_token"):
            break
        p["page_token"] = j["next_page_token"]
    d = pd.DataFrame(rows, columns=["ticker", "date", "o", "h", "l", "c", "v"])
    d["date"] = pd.to_datetime(d.date)
    return d


def _now_end():
    return (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_events():
    ev = pd.read_csv(os.path.join(RES, "study219_events.csv"), parse_dates=["date", "src_date"])
    return ev


_IJR = None


def ijr():
    """IJR daily bars: total-return adjusted (o, c) and raw (o_raw, c_raw). The index is the trading calendar."""
    global _IJR
    if _IJR is not None:
        return _IJR
    fn = cpath("ijr.parquet")
    if not os.path.exists(fn):
        a = _bars(["IJR"], "2019-06-01", _now_end(), "all")
        r = _bars(["IJR"], "2019-06-01", _now_end(), "raw")
        d = a.merge(r[["date", "o", "c"]].rename(columns={"o": "o_raw", "c": "c_raw"}), on="date")
        d.to_parquet(fn, index=False)
    _IJR = pd.read_parquet(fn).set_index("date").sort_index()
    return _IJR


def legs(ev, cal):
    """One row per (event, side): ticker, last day in the index L (last trading day before the effective date),
    first day out E0, and the symbol as-of date used for Alpaca (L for removals, E0 for additions)."""
    rows = []
    for r in ev.itertuples():
        i = cal.searchsorted(r.date)                 # first trading day >= effective date
        if i == 0 or i >= len(cal):
            continue
        L, E0 = cal[i - 1], cal[i]
        if isinstance(r.rem_t, str) and r.rem_class != "none":
            rows.append(dict(event_id=r.event_id, side="rem", ticker=r.rem_t, cls=r.rem_class, eff=r.date, L=L,
                             E0=E0, asof=L))
        if isinstance(r.add_t, str) and r.add_class != "none":
            rows.append(dict(event_id=r.event_id, side="add", ticker=r.add_t, cls=r.add_class, eff=r.date, L=L,
                             E0=E0, asof=E0))
    return pd.DataFrame(rows)


def cmd_prices():
    ev = load_events()
    cal = ijr().index
    lg = legs(ev, cal)
    fn = cpath("bars.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame()
    done = set(zip(have.event_id, have.side)) if len(have) else set()
    dfn = cpath("bars_done.parquet")
    if os.path.exists(dfn):
        dd = pd.read_parquet(dfn)
        done |= set(zip(dd.event_id, dd.side))
    todo = lg[[(e, s) not in done for e, s in zip(lg.event_id, lg.side)]]
    print("legs", len(lg), "to fetch", len(todo), flush=True)
    end_all = _now_end()

    def one(job):
        (asof, L), g = job
        a = (L - pd.Timedelta(days=140)).strftime("%Y-%m-%d")
        b = min(pd.Timestamp(L + pd.Timedelta(days=80)).strftime("%Y-%m-%dT00:00:00Z"), end_all)
        out = []
        for part in [g.iloc[i:i + 50] for i in range(0, len(g), 50)]:
            sy = sorted(set(part.ticker))
            res = {}
            for adj in ("all", "raw"):
                d = _bars(sy, a, b, adj, asof.strftime("%Y-%m-%d"))
                if d is None:                                   # a refused symbol in the batch: one by one
                    ds = [_bars([s], a, b, adj, asof.strftime("%Y-%m-%d")) for s in sy]
                    ds = [x for x in ds if x is not None and len(x)]
                    d = pd.concat(ds) if ds else pd.DataFrame(columns=["ticker", "date", "o", "h", "l", "c", "v"])
                res[adj] = d
            m = res["all"].merge(res["raw"][["ticker", "date", "o", "c", "v"]].rename(
                columns={"o": "o_raw", "c": "c_raw", "v": "v_raw"}), on=["ticker", "date"], how="outer")
            m = part[["event_id", "side", "ticker"]].merge(m, on="ticker", how="inner")
            out.append(m)
        return pd.concat(out) if out else pd.DataFrame()

    jobs = list(todo.groupby(["asof", "L"]))
    parts = [have] if len(have) else []
    for i in range(0, len(jobs), 40):
        with ThreadPoolExecutor(4) as ex:
            parts += [x for x in ex.map(one, jobs[i:i + 40]) if len(x)]
        pd.concat(parts, ignore_index=True).to_parquet(fn, index=False)
        dn = pd.concat([g[["event_id", "side"]] for _, g in jobs[:i + 40]])
        if os.path.exists(dfn):
            dn = pd.concat([pd.read_parquet(dfn), dn]).drop_duplicates()
        dn.to_parquet(dfn, index=False)
        print("bars jobs", min(i + 40, len(jobs)), "/", len(jobs), flush=True)
    # official opening cross on the first day out, class c removals and IJR (entry variant)
    cfn = cpath("open_cross.parquet")
    hc = pd.read_parquet(cfn) if os.path.exists(cfn) else pd.DataFrame(columns=["ticker", "date", "asof", "open_off", "first"])
    want = lg[(lg.side == "rem") & (lg.cls == "c")][["ticker", "E0", "asof"]].rename(columns={"E0": "date"})
    want = pd.concat([want, pd.DataFrame({"ticker": "IJR", "date": sorted(want.date.unique()), "asof": pd.NaT})])
    want = want[want.date < pd.Timestamp(end_all[:10])]
    got = set(zip(hc.ticker, pd.to_datetime(hc.date)))
    want = want[[(t, d) not in got for t, d in zip(want.ticker, want.date)]]
    print("open crosses to fetch", len(want), flush=True)

    def cross(r):
        t, d, asof = r
        try:
            o, f = official_open(t, d.strftime("%Y-%m-%d"), None if pd.isna(asof) else asof.strftime("%Y-%m-%d"))
        except RuntimeError as e:
            print("cross err", t, d, str(e)[:100], flush=True)
            o = f = np.nan
        return dict(ticker=t, date=d, asof=asof, open_off=o, first=f)
    if len(want):
        with ThreadPoolExecutor(6) as ex:
            new = list(ex.map(cross, want.itertuples(index=False, name=None)))
        hc = pd.concat([hc, pd.DataFrame(new)], ignore_index=True)
        hc["date"] = pd.to_datetime(hc.date)
        hc["asof"] = pd.to_datetime(hc["asof"])
        hc.to_parquet(cfn, index=False)
    print("open crosses", len(hc), "found", hc.open_off.notna().sum(), flush=True)


def official_open(t, day, asof=None):
    """Primary-exchange opening cross ('O' print) from SIP trades, symbol resolved as of `asof`; also the first
    regular trade. Same logic as alpaca_data._official."""
    import alpaca_data as A
    first = np.nan
    for wa, wb in [("09:30:00", "09:30:20"), ("09:30:20", "09:32:00"), ("09:32:00", "09:45:00"), ("09:45:00", "10:30:00")]:
        a = pd.Timestamp(f"{day} {wa}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        b = pd.Timestamp(f"{day} {wb}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        p = dict(symbols=t, start=a, end=b, limit=10000, feed="sip")
        if asof:
            p["asof"] = asof
        for _ in range(3):
            j = A.get("trades", p)
            for x in (j.get("trades") or {}).get(t, []):
                c = x.get("c", [])
                if np.isnan(first) and not set(c) & {"I", "T", "U", "Z"}:
                    first = x["p"]
                if "O" in c:
                    return x["p"], first
            if not j.get("next_page_token"):
                break
            p["page_token"] = j["next_page_token"]
    return np.nan, first


# ------------------------------------------------------------------ returns
_BARS = None


def trim(b, L, cal):
    """Rule 3 of load_bars: cut the leg at the first gap of more than 5 trading days after L."""
    after = b.index[b.index >= L]
    if len(after) < 2:
        return b
    p = cal.searchsorted(after)
    g = np.flatnonzero(np.diff(p) > 6)
    return b[b.index <= after[g[0]]] if len(g) else b


def load_bars():
    """Daily bars of every leg as {(event_id, side): frame indexed by date}, cleaned by two fixed rules:
      1. Bars with zero volume are dropped. Alpaca carries the last price forward with volume 0 after a halt or a
         delisting; such a day has no closing auction.
      2. Bad adjustment: on a day where the adjusted and the raw close-to-close log returns differ by more than
         0.25 and the adjusted move is the LARGER one in absolute size (a real split or large distribution makes
         the adjusted move smaller), the raw return is used for that day. The adjusted series is rebuilt from the daily
         returns and the adjusted open is the raw open times that day's adjusted / raw close.
    The legs changed by rule 2 are kept in load_bars.fixed. Rule 3 is applied by trim(): when no bar exists for
    more than 5 trading days in a row after the last day in the index, everything after that gap is dropped (a
    ticker that comes back after a long gap is a new security, for example the shares issued after a bankruptcy),
    so the stock counts as stopped at its last price before the gap."""
    global _BARS
    if _BARS is not None:
        return _BARS
    B = pd.read_parquet(cpath("bars.parquet"))
    B = B[(B.v_raw > 0) & B.c.notna() & B.c_raw.notna()].sort_values(["event_id", "side", "date"])
    out, fixed = {}, []
    for k, g in B.groupby(["event_id", "side"]):
        g = g.set_index("date")
        da, dr = np.log(g.c).diff(), np.log(g.c_raw).diff()
        bad = ((da - dr).abs() > 0.25) & (da.abs() > dr.abs())
        if bad.any():
            d = da.where(~bad, dr).fillna(0.0)
            c = np.exp(d.cumsum())
            g = g.assign(c=(c * g.c.iloc[-1] / c.iloc[-1]).values)
            g["o"] = g.o_raw * g.c / g.c_raw
            fixed.append((k[0], k[1], g.ticker.iloc[0], [str(x.date()) for x in bad[bad].index]))
        out[k] = g
    load_bars.fixed = fixed
    _BARS = out
    return out


def panel(period=None, sides=("rem",), classes=None):
    """One row per (event, side) with entry data and, for each H, the gross and net return.
    period: 'choice', 'confirm' or None (all). Nothing outside the requested period is computed, so the choice
    stage never touches a confirmation-period return."""
    from core import half_spread_model
    ev = load_events()
    I = ijr()
    cal = I.index
    data_end = cal[-1]
    lg = legs(ev, cal)
    lg = lg.merge(ev[["event_id", "period", "src_date", "rem_n", "add_n", "flag"]], on="event_id")
    if period:
        lg = lg[lg.period == period]
    lg = lg[lg.side.isin(sides)]
    if classes:
        lg = lg[lg.cls.isin(classes)]
    grp = load_bars()
    cfn = cpath("open_cross.parquet")
    oc = pd.read_parquet(cfn) if os.path.exists(cfn) else pd.DataFrame(columns=["ticker", "date", "open_off"])
    ocd = {(t, pd.Timestamp(d)): o for t, d, o in zip(oc.ticker, oc.date, oc.open_off)}
    pos = {d: i for i, d in enumerate(cal)}
    rows = []
    for r in lg.itertuples():
        o = dict(event_id=r.event_id, side=r.side, ticker=r.ticker, name=r.rem_n if r.side == "rem" else r.add_n,
                 cls=r.cls, period=r.period, eff=r.eff, L=r.L, E0=r.E0, year=max(r.eff.year, 2020), status="ok")
        b = grp.get((r.event_id, r.side))
        if b is not None:
            b = trim(b, r.L, cal)
        if b is None or r.L not in b.index or not np.isfinite(b.c.get(r.L, np.nan)):
            o["status"] = "no_trade_on_L" if b is not None else "no_bars"
            rows.append(o)
            continue
        iL = pos[r.L]
        pre = b[b.index < r.L]
        o["px_L"] = float(b.c_raw[r.L])
        o["px_prev"] = float(pre.c_raw.iloc[-1]) if len(pre) else np.nan
        p20 = pre.iloc[-20:]
        o["adv"] = float((p20.c_raw * p20.v_raw).median()) if len(p20) >= 10 else np.nan
        lr = np.log(pre.c).diff().iloc[-20:]
        o["vol20"] = float(lr.std()) if lr.notna().sum() >= 10 else np.nan
        o["volx"] = float(b.v_raw[r.L] / p20.v_raw.median()) if len(p20) >= 10 and p20.v_raw.median() > 0 else np.nan
        # return over the 60 trading days before the last day in the index (through L-1), minus IJR
        d0, d1 = cal[iL - 61] if iL >= 61 else None, cal[iL - 1]
        if d0 is not None and d0 in b.index and d1 in b.index:
            o["r60"] = float(b.c[d1] / b.c[d0] - 1)
            o["r60x"] = o["r60"] - float(I.c[d1] / I.c[d0] - 1)
        else:
            o["r60"] = o["r60x"] = np.nan
        hs_in = float(half_spread_model(np.nan_to_num(o["adv"], nan=2e5), np.nan_to_num(o["px_prev"], nan=o["px_L"]),
                                        np.nan_to_num(o["vol20"], nan=0.05), "15:45"))
        hs_open = float(half_spread_model(np.nan_to_num(o["adv"], nan=2e5), o["px_L"],
                                          np.nan_to_num(o["vol20"], nan=0.05), "09:31"))
        o["hs_in"] = hs_in
        c_in = FEE_BP + AUCTION_FRAC * hs_in + SLIP_BP
        c_in_open = FEE_BP + AUCTION_FRAC * hs_open + SLIP_BP
        # announcement (date of the cited S&P release; releases come out after the close)
        if r.side == "rem" and pd.notna(r.src_date) and r.src_date < r.L and (r.eff - r.src_date).days <= 21:
            ia = cal.searchsorted(r.src_date, side="right") - 1
            A0 = cal[ia]
            if A0 in b.index and A0 < r.L:
                o["ann"] = A0
                o["ann_days"] = iL - ia
                o["ann_to_L_x"] = float(b.c[r.L] / b.c[A0] - 1) - float(I.c[r.L] / I.c[A0] - 1)
                A1 = cal[ia + 1]
                if A1 in b.index and A1 <= r.L:
                    o["annopen_to_L_x"] = float(b.c[r.L] / b.o[A1] - 1) - float(I.c[r.L] / I.o[A1] - 1)
        after = b[b.index > r.L]
        o["last_bar"] = b.index[-1]
        # entry at the next day's opening cross (adjusted with that day's close factor)
        px_open = I_open = np.nan
        if r.E0 in b.index:
            raw_o = ocd.get((r.ticker, r.E0), np.nan)
            o["open_src"] = "cross" if np.isfinite(raw_o) else "bar_open"
            if not np.isfinite(raw_o):
                raw_o = b.o_raw[r.E0]
            px_open = raw_o * b.c[r.E0] / b.c_raw[r.E0]
            io = ocd.get(("IJR", r.E0), np.nan)
            io = io if np.isfinite(io) else I.o_raw[r.E0]
            I_open = io * I.c[r.E0] / I.c_raw[r.E0]
            o["gap_x"] = float(px_open / b.c[r.L] - 1) - float(I_open / I.c[r.L] - 1)
        for H in HS:
            if iL + H >= len(cal):
                o[f"st{H}"] = "exit_not_reached"
                continue
            X = cal[iL + H]
            if X in b.index:
                xd, st = X, "ok"
            else:
                held = after[after.index <= X]
                xd = held.index[-1] if len(held) else r.L
                st = "gap" if (after.index > X).any() else "stopped"
            xp = float(b.c[xd])
            sr = xp / float(b.c[r.L]) - 1
            ir = float(I.c[xd] / I.c[r.L] - 1)
            pre_x = b[b.index < xd].iloc[-20:]
            if len(pre_x) >= 10:
                hs_out = float(half_spread_model(float((pre_x.c_raw * pre_x.v_raw).median()), float(pre_x.c_raw.iloc[-1]),
                                                 float(np.nan_to_num(np.log(pre_x.c).diff().std(), nan=0.05)), "15:45"))
            else:
                hs_out = hs_in
            c_out = FEE_BP + AUCTION_FRAC * hs_out + SLIP_BP
            o[f"st{H}"], o[f"xd{H}"] = st, xd
            o[f"raw{H}"] = sr
            o[f"g{H}"] = sr - ir                                   # gross excess over IJR
            o[f"cost{H}"] = (c_in + c_out) / 1e4
            o[f"n{H}"] = sr - ir - (c_in + c_out) / 1e4             # net excess over IJR
            o[f"nraw{H}"] = sr - (c_in + c_out) / 1e4               # net return of the position
            o[f"nfull{H}"] = sr - ir - (2 * (FEE_BP + SLIP_BP) + hs_in + hs_out) / 1e4   # full half-spread a side
            o[f"n100_{H}"] = (-1.0 - ir - (c_in + c_out) / 1e4) if st == "stopped" else o[f"n{H}"]
            if np.isfinite(px_open) and xd > r.L:
                o[f"on{H}"] = (xp / px_open - 1) - float(I.c[xd] / I_open - 1) - (c_in_open + c_out) / 1e4
        # data check: largest one-day move of the adjusted close inside the holding window
        w = b[(b.index >= r.L) & (b.index <= cal[min(iL + 40, len(cal) - 1)])].c
        o["max_abs_dlog"] = float(np.abs(np.log(w).diff()).max()) if len(w) > 1 else np.nan
        rows.append(o)
    d = pd.DataFrame(rows)
    d.attrs["data_end"] = data_end
    return d


def stats(x, clusters):
    """n, mean, median, plain t, t with standard errors clustered by `clusters` (the last day in the index), hit."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, cl = x[ok], np.asarray(clusters)[ok]
    n = len(x)
    if n < 2:
        return dict(n=n, mean=x.mean() if n else np.nan, median=np.nan, t=np.nan, t_cl=np.nan, win=np.nan)
    m = x.mean()
    s = pd.Series(x - m).groupby(pd.Series(cl).values).sum()
    G = len(s)
    se = np.sqrt((s ** 2).sum() * G / max(G - 1, 1)) / n
    return dict(n=n, mean=m, median=float(np.median(x)), t=m / (x.std(ddof=1) / np.sqrt(n)),
                t_cl=m / se if se > 0 else np.nan, win=float((x > 0).mean()))


def book(d, H, start, end):
    """$10,000 book: $2,000 a position in whole shares, at most 5 open at once, idle cash earns nothing. A
    position bought at the close of L occupies a slot until the close of its exit day; a slot freed at a close can
    be reused at the same close. When more events arrive than free slots, tickers are taken in alphabetical order.
    Returns dollars a year (position P&L net of costs), the same minus IJR over the same days, taken, skipped."""
    d = d[d[f"n{H}"].notna()].sort_values(["L", "ticker"])
    open_x, pnl, pnl_x, taken, skipped = [], 0.0, 0.0, 0, 0
    for r in d.itertuples():
        open_x = [x for x in open_x if x > r.L]
        if len(open_x) >= MAX_POS:
            skipped += 1
            continue
        sh = np.floor(PER_NAME / r.px_L)
        if sh < 1:
            skipped += 1
            continue
        usd = sh * r.px_L
        pnl += usd * getattr(r, f"nraw{H}")
        pnl_x += usd * getattr(r, f"n{H}")
        open_x.append(cal_exit(r, H))
        taken += 1
    yrs = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
    return dict(usd_yr=pnl / yrs, usd_x_yr=pnl_x / yrs, taken=taken, skipped=skipped, years=yrs)


def cal_exit(r, H):
    """Planned exit day (L + H trading days) of a trade row."""
    cal = ijr().index
    return cal[cal.searchsorted(r.L) + H]


def summarize(d, period_start, period_end, label):
    """All H x conditioning rules for the class c trades in d (one period)."""
    rows = []
    for H in HS:
        for cn, cf in CONDS.items():
            m = cf(d).fillna(False) & d[f"n{H}"].notna()
            x = d[m]
            s = stats(x[f"n{H}"], x.L)
            g = stats(x[f"g{H}"], x.L)
            by = x.groupby("year")[f"n{H}"].mean()
            bk = book(x, H, period_start, period_end)
            so = stats(x.get(f"on{H}", pd.Series(dtype=float)), x.L) if f"on{H}" in x else dict(n=0, mean=np.nan, t_cl=np.nan)
            rows.append(dict(table=label, H=H, cond=cn, n=s["n"], gross_mean=g["mean"], cost=x[f"cost{H}"].mean(),
                             net_mean=s["mean"], net_median=s["median"], t=s["t"], t_cl=s["t_cl"], win=s["win"],
                             net_fullspread_mean=x[f"nfull{H}"].mean(), raw_net_mean=x[f"nraw{H}"].mean(),
                             net_mean_stopped_m100=x[f"n100_{H}"].mean(),
                             years_pos=int((by > 0).sum()), years_n=len(by),
                             by_year=" ".join(f"{int(y)}:{v * 100:+.2f}%({int((x.year == y).sum())})" for y, v in by.items()),
                             usd_yr=bk["usd_yr"], usd_excess_yr=bk["usd_x_yr"], taken=bk["taken"], skipped=bk["skipped"],
                             open_n=so["n"], open_net_mean=so["mean"], open_t_cl=so["t_cl"],
                             stopped=int((x[f"st{H}"] == "stopped").sum()), gaps=int((x[f"st{H}"] == "gap").sum())))
    return pd.DataFrame(rows)


def splits(d, label):
    """Report-only splits of the class c trades: year, 60-day return before the event, price, dollar volume."""
    d = d.copy()
    d["s_year"] = d.year.astype(str)
    d["s_r60x"] = pd.cut(d.r60x, [-np.inf, -0.4, -0.2, 0, np.inf], labels=["<=-40%", "-40..-20%", "-20..0%", ">0%"]).astype(str)
    d["s_price"] = np.where(d.px_prev < 5, "<$5", ">=$5")
    d["s_adv"] = pd.cut(d.adv, [-np.inf, 2e6, 5e6, 2e7, np.inf], labels=["<$2M", "$2-5M", "$5-20M", ">$20M"]).astype(str)
    rows = []
    for k in ["s_year", "s_r60x", "s_price", "s_adv"]:
        for v, x in d.groupby(k):
            for H in HS:
                s = stats(x[f"n{H}"], x.L)
                rows.append(dict(table=label, split=k[2:], value=v, H=H, n=s["n"], net_mean=s["mean"],
                                 net_median=s["median"], t_cl=s["t_cl"], win=s["win"]))
    return pd.DataFrame(rows)


def controls(period, label):
    """Gross excess over IJR (no costs) from the close of the last day before the effective date, for the other
    groups: additions from outside the S&P 1500, additions moved down from the 400 / 500, spin-off additions,
    removals moved up to the 400 / 500, and removals for bankruptcy, liquidation or suspension."""
    d = panel(period, sides=("rem", "add"),
              classes=["add_new", "add_from400", "add_from500", "add_spin", "a_up400", "a_up500", "b_bankrupt"])
    rows = []
    for c, x in d.groupby("cls"):
        for H in HS:
            if f"g{H}" not in x:
                continue
            s = stats(x[f"g{H}"], x.L)
            rows.append(dict(table=label, group=c, H=H, n=s["n"], events=len(x), gross_mean=s["mean"],
                             gross_median=s["median"], t_cl=s["t_cl"], win=s["win"],
                             no_price=int((x.status != "ok").sum())))
    return pd.DataFrame(rows)


def good(d):
    """Class c removals with a price on the last day in the index (the tradable event set)."""
    return d[d.status == "ok"].copy()


def _split_like(w):
    """Days in the window where the adjusted close moves by more than 60% in log terms and the ratio is within
    1.5% of an integer N or 1/N (N = 2..100): a split that the adjustment may have missed."""
    out = []
    r = (w.c / w.c.shift(1)).dropna()
    for d, x in r.items():
        if abs(np.log(x)) > 0.6:
            y = x if x > 1 else 1 / x
            if abs(y / round(y) - 1) < 0.015 and 2 <= round(y) <= 100:
                out.append(str(d.date()))
    return " ".join(out)


def cmd_check():
    """Data checks on every period, without printing any return: price coverage of each leg, the volume on the
    last day in the index against the 20-day median, days on which the adjusted and raw closes move apart
    (splits, large distributions) and the tickers whose bars end inside 40 trading days."""
    ev = load_events()
    I = ijr()
    cal = I.index
    lg = legs(ev, cal).merge(ev[["event_id", "period"]], on="event_id")
    grp = load_bars()
    print("legs with a bad adjustment replaced by the raw return (rule 2):", load_bars.fixed)
    rows = []
    for r in lg.itertuples():
        b = grp.get((r.event_id, r.side))
        o = dict(event_id=r.event_id, side=r.side, ticker=r.ticker, cls=r.cls, period=r.period, L=r.L, bars=0)
        if b is not None:
            nb = len(b)
            b = trim(b, r.L, cal)
            o["trimmed"] = nb - len(b)
            iL = cal.searchsorted(r.L)
            end = cal[min(iL + 40, len(cal) - 1)]
            w = b[(b.index >= r.L) & (b.index <= end)]
            pre = b[b.index < r.L].iloc[-20:]
            o.update(bars=len(b), on_L=r.L in b.index, first=b.index[0], last=b.index[-1],
                     n_after=int((w.index > r.L).sum()), n_cal=int(((cal > r.L) & (cal <= end)).sum()),
                     px_L=float(b.c_raw.get(r.L, np.nan)),
                     volx=float(b.v_raw.get(r.L, np.nan) / pre.v_raw.median())
                     if len(pre) >= 10 and pre.v_raw.median() > 0 else np.nan,
                     adj_gap=float(np.abs(np.log(w.c).diff() - np.log(w.c_raw).diff()).max()) if len(w) > 1 else 0.0,
                     split_like=_split_like(w),
                     ended=bool(b.index[-1] < end))
        rows.append(o)
    q = pd.DataFrame(rows)
    q["on_L"] = q.on_L.fillna(False).astype(bool)
    q["ended"] = q.ended.fillna(True).astype(bool)
    q.to_csv(cpath("check.csv"), index=False)
    print("legs", len(q), "with bars", int((q.bars > 0).sum()), "with a bar on L", int(q.on_L.sum()))
    print(q.assign(ok=q.on_L).groupby(["side", "cls"]).ok.agg(["size", "sum"]).to_string())
    c = q[(q.side == "rem") & (q.cls == "c")]
    print("class c without a bar on L:")
    print(c[~c.on_L][["event_id", "ticker", "period", "L", "bars", "first", "last"]].to_string())
    print("class c, volume on L / 20-day median: median %.1f, share above 2: %.2f" % (c.volx.median(), (c.volx > 2).mean()))
    print("class c with volume ratio below 1.5:")
    print(c[c.volx < 1.5][["event_id", "ticker", "period", "L", "px_L", "volx"]].to_string())
    print("class c whose bars end inside 40 trading days (count by period):", c[c.ended].groupby("period").size().to_dict())
    print(c[c.ended][["event_id", "ticker", "period", "L", "last", "n_after", "px_L"]].to_string())
    print("legs cut by rule 3 (long gap after L):")
    print(q[q.trimmed.fillna(0) > 0][["event_id", "side", "ticker", "cls", "period", "L", "last", "trimmed"]].to_string())
    print("class c with missing days after L (bars continue):")
    print(c[(~c.ended) & (c.n_after < c.n_cal)][["event_id", "ticker", "period", "L", "n_after", "n_cal"]].to_string())
    print("class c where adjusted and raw closes move apart by more than 5% on a day (split or distribution):")
    print(c[c.adj_gap > 0.05][["event_id", "ticker", "period", "L", "adj_gap"]].to_string())
    print("legs (all classes) with a possible unadjusted split inside the window:")
    print(q[q.split_like.fillna("") != ""][["event_id", "side", "ticker", "cls", "period", "L", "split_like"]].to_string())


def fmt(T, cols):
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format):
        print(T[cols].to_string(index=False))


MAIN_COLS = ["H", "cond", "n", "gross_mean", "cost", "net_mean", "net_median", "t", "t_cl", "win", "years_pos",
             "usd_yr", "usd_excess_yr", "taken", "skipped", "open_net_mean", "open_t_cl", "stopped", "gaps"]


def cmd_choice():
    """Choice period only (effective dates to 2023-12-31): every H x conditioning rule, splits and controls."""
    d0 = panel("choice", ("rem",), ["c"])
    print("class c removals in the choice period:", len(d0), "status:", d0.status.value_counts().to_dict())
    d = good(d0)
    T = summarize(d, CHOICE[0], CHOICE[1], "choice_main")
    S = splits(d, "choice_split")
    C = controls("choice", "choice_control")
    pd.concat([T, S, C], ignore_index=True).to_csv(os.path.join(RES, "study219_choice.csv"), index=False)
    fmt(T, MAIN_COLS)
    print(T[["H", "cond", "by_year", "net_fullspread_mean", "net_mean_stopped_m100", "raw_net_mean"]].to_string(index=False))
    fmt(S, ["split", "value", "H", "n", "net_mean", "net_median", "t_cl", "win"])
    fmt(C, ["group", "H", "n", "events", "gross_mean", "gross_median", "t_cl", "win", "no_price"])
    for H in HS:
        x = d[d[f"st{H}"].isin(["stopped", "gap"])]
        print(f"H={H}: stopped or gap:", [(t, str(L.date()), s, str(pd.Timestamp(xd).date()), round(v, 3))
                                         for t, L, s, xd, v in zip(x.ticker, x.L, x[f"st{H}"], x[f"xd{H}"], x[f"raw{H}"])])
    a = d[d.get("ann_to_L_x", pd.Series(index=d.index, dtype=float)).notna()]
    if len(a):
        s1, s2 = stats(a.ann_to_L_x, a.L), stats(a.annopen_to_L_x, a.L)
        print("announcement close to last close in the index, excess over IJR: n %d mean %.4f median %.4f t_cl %.2f; "
              "from the next open: n %d mean %.4f median %.4f t_cl %.2f; median trading days %.0f"
              % (s1["n"], s1["mean"], s1["median"], s1["t_cl"], s2["n"], s2["mean"], s2["median"], s2["t_cl"],
                 a.ann_days.median()))
    g = stats(d.gap_x, d.L)
    print("close of L to next open, excess over IJR: n %d mean %.4f median %.4f t_cl %.2f; opening cross found %d of %d"
          % (g["n"], g["mean"], g["median"], g["t_cl"], int((d.open_src == "cross").sum()), int(d.open_src.notna().sum())))


def passes_choice(r):
    return bool(r.t_cl > 2 and r.years_pos >= 3 and r.usd_yr >= 200 and r.usd_excess_yr >= 200)


def cmd_freeze():
    """Mechanical choice: among the H x conditioning rules with at least MIN_N choice-period events, the one with
    the highest clustered t of the net excess over IJR (entry at the close of the last day in the index).
    Ties: the shorter H. Written to results/study219_frozen.json; the confirmation is scored only afterwards."""
    import hashlib
    T = pd.read_csv(os.path.join(RES, "study219_choice.csv"))
    T = T[T.table == "choice_main"]
    ok = T[T.n >= MIN_N].sort_values(["t_cl", "H"], ascending=[False, True])
    best = ok.iloc[0]
    n_pass = int(sum(passes_choice(r) for r in ok.itertuples()))
    fr = dict(
        study=219, frozen_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        H=int(best.H), cond=str(best.cond), entry="official close of the last day in the index (market-on-close)",
        exit="official close H trading days later; last available close if the stock has stopped trading",
        benchmark="IJR total return (Alpaca adjustment=all) over the same days",
        cost_per_side_bp="1.3 + 0.1 x half_spread_model(adv20, price, vol20, 15:45) + 2.5",
        choice_period=list(CHOICE), confirm_period=[CONFIRM_START, "last event whose exit day has passed"],
        selection_rule=f"highest clustered t of net excess among H in {HS} x {list(CONDS)} with n >= {MIN_N}",
        settings_tried=int(len(T)), settings_eligible=int(len(ok)), settings_passing_choice=n_pass,
        chosen_passes_choice=passes_choice(best),
        choice_stats={k: (float(best[k]) if isinstance(best[k], (int, float, np.floating, np.integer)) else str(best[k]))
                      for k in ["n", "gross_mean", "cost", "net_mean", "net_median", "t", "t_cl", "win", "years_pos",
                                "usd_yr", "usd_excess_yr", "taken", "skipped", "by_year"]},
        pass_rule=dict(
            t_clustered_min=2.0, years_positive_min="2 of 3 (2024, 2025, 2026 by entry year; mean net excess > 0)",
            usd_per_year_min=200.0,
            usd_definition="book of $10,000, $2,000 a position in whole shares, at most 5 open, idle cash earns "
                           "nothing, a slot freed at a close can be reused at the same close, surplus events on a "
                           "day are taken in alphabetical ticker order: BOTH the position P&L net of costs AND the "
                           "same P&L minus IJR over the same days must reach $200 a year",
            t_definition="mean net excess over IJR per trade / standard error clustered by entry day"),
        events_sha256=hashlib.sha256(open(os.path.join(RES, "study219_events.csv"), "rb").read()).hexdigest(),
        data_end=str(ijr().index[-1].date()))
    json.dump(fr, open(FROZEN, "w"), indent=1)
    print(json.dumps(fr, indent=1))


def score(period, start, out_main, out_trades, out_year, trades_period=None):
    """Scores one period with the frozen rule and writes the three result files."""
    fr = json.load(open(FROZEN))
    H, cond = fr["H"], fr["cond"]
    d0 = panel(period, ("rem",), ["c"])
    data_end = d0.attrs["data_end"] if period == "confirm" else pd.Timestamp(CHOICE[1])
    print(f"class c removals in the {period} period:", len(d0), "status:", d0.status.value_counts().to_dict())
    d = good(d0)
    T = summarize(d, start, data_end, f"{period}_main")
    T["frozen"] = (T.H == H) & (T.cond == cond)
    S = splits(d, f"{period}_split")
    C = controls(period, f"{period}_control")
    f = T[T.frozen].iloc[0]
    x = d[CONDS[cond](d).fillna(False) & d[f"n{H}"].notna()]
    by = x.groupby("year")[f"n{H}"].mean()
    verdict = bool(f.t_cl > 2 and (by > 0).sum() >= 2 and f.usd_yr >= 200 and f.usd_excess_yr >= 200)
    T["verdict_pass"] = np.where(T.frozen, verdict, np.nan)
    pd.concat([T, S, C], ignore_index=True).to_csv(out_main, index=False)
    fmt(T, MAIN_COLS + ["frozen"])
    print(T[["H", "cond", "by_year", "net_fullspread_mean", "net_mean_stopped_m100", "raw_net_mean"]].to_string(index=False))
    fmt(S, ["split", "value", "H", "n", "net_mean", "net_median", "t_cl", "win"])
    fmt(C, ["group", "H", "n", "events", "gross_mean", "gross_median", "t_cl", "win", "no_price"])
    print("FROZEN RULE H=%d cond=%s: n %d net mean %.4f median %.4f t %.2f t_cl %.2f win %.2f usd/yr %.0f excess usd/yr "
          "%.0f taken %d skipped %d years positive %d of %d (%s) -> %s"
          % (H, cond, f.n, f.net_mean, f.net_median, f.t, f.t_cl, f.win, f.usd_yr, f.usd_excess_yr, f.taken, f.skipped,
             (by > 0).sum(), len(by), f.by_year, "PASS" if verdict else "REJECT"))
    for HH in HS:
        z = d[d[f"st{HH}"].isin(["stopped", "gap"])]
        print(f"H={HH}: stopped or gap:", [(t, str(L.date()), s_, str(pd.Timestamp(xd).date()), round(v, 3))
                                          for t, L, s_, xd, v in zip(z.ticker, z.L, z[f"st{HH}"], z[f"xd{HH}"], z[f"raw{HH}"])])
        print(f"H={HH}: exit day not reached:", int((d[f"st{HH}"] == "exit_not_reached").sum()))
    a = d[d.get("ann_to_L_x", pd.Series(index=d.index, dtype=float)).notna()]
    if len(a):
        s1, s2 = stats(a.ann_to_L_x, a.L), stats(a.annopen_to_L_x, a.L)
        print("announcement close to last close in the index, excess over IJR: n %d mean %.4f median %.4f t_cl %.2f; "
              "from the next open: n %d mean %.4f median %.4f t_cl %.2f; median trading days %.0f"
              % (s1["n"], s1["mean"], s1["median"], s1["t_cl"], s2["n"], s2["mean"], s2["median"], s2["t_cl"],
                 a.ann_days.median()))
    g = stats(d.gap_x, d.L)
    print("close of L to next open, excess over IJR: n %d mean %.4f median %.4f t_cl %.2f; opening cross found %d of %d"
          % (g["n"], g["mean"], g["median"], g["t_cl"], int((d.open_src == "cross").sum()), int(d.open_src.notna().sum())))
    # every class c event (both periods in the real run), and the by-year table
    allc = panel(trades_period, ("rem",), ["c"])
    allc["in_frozen_rule"] = (CONDS[cond](allc).fillna(False) & (allc.status == "ok")).values
    allc.to_csv(out_trades, index=False)
    g2 = good(allc)
    rows = []
    for HH in HS:
        for cn in dict.fromkeys(["all", cond]):
            m = CONDS[cn](g2).fillna(False) & g2[f"n{HH}"].notna()
            for (per, y), z in g2[m].groupby(["period", "year"]):
                s_ = stats(z[f"n{HH}"], z.L)
                rows.append(dict(H=HH, cond=cn, period=per, year=y, n=s_["n"], gross_mean=z[f"g{HH}"].mean(),
                                 net_mean=s_["mean"], net_median=s_["median"], t_cl=s_["t_cl"], win=s_["win"],
                                 raw_net_mean=z[f"nraw{HH}"].mean(), frozen=(HH == H and cn == cond)))
    Y = pd.DataFrame(rows)
    Y.to_csv(out_year, index=False)
    fmt(Y, list(Y.columns))


def cmd_dryrun():
    """Runs the scoring code on the CHOICE period into the cache folder (a test that the code path works; no
    confirmation-period return is computed)."""
    score("choice", CHOICE[0], cpath("dry_main.csv"), cpath("dry_trades.csv"), cpath("dry_year.csv"), "choice")


def cmd_confirm():
    """Scores the confirmation period once with the frozen rule. Refuses to run without the committed frozen file,
    with a changed event file or script, or a second time."""
    import hashlib
    import subprocess
    fr = json.load(open(FROZEN))
    out = os.path.join(RES, "study219_confirm.csv")
    if os.path.exists(out):
        raise SystemExit("confirmation already scored; not run again")
    h = hashlib.sha256(open(os.path.join(RES, "study219_events.csv"), "rb").read()).hexdigest()
    if h != fr["events_sha256"]:
        raise SystemExit("event file changed after the freeze")
    paths = ["results/study219_frozen.json", "src/study219_sp600_deletions.py"]
    log = subprocess.run(["git", "log", "--oneline", "--"] + paths, cwd=ROOT, capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--"] + paths, cwd=ROOT, capture_output=True, text=True).stdout
    if not log.strip() or dirty.strip():
        raise SystemExit("the frozen file and the script must be committed and unchanged before the confirmation")
    print("frozen commit:", log.strip().splitlines()[0])
    score("confirm", CONFIRM_START, out, os.path.join(RES, "study219_trades.csv"),
          os.path.join(RES, "study219_by_year.csv"), None)


def cmd_sample():
    """20 random classified rows (seed 219) so that the classification can be checked by hand."""
    ev = load_events().sample(20, random_state=219).sort_values("date")
    with pd.option_context("display.width", 300, "display.max_colwidth", 150):
        print(ev[["date", "rem_t", "rem_n", "rem_class", "add_t", "add_class", "reason"]].to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"events": cmd_events, "prices": cmd_prices, "check": cmd_check, "choice": cmd_choice, "freeze": cmd_freeze,
     "dryrun": cmd_dryrun, "confirm": cmd_confirm, "sample": cmd_sample}[cmd]()
