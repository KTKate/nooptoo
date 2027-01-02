"""Study 225: closed-end funds removed from (and added to) the index tracked by the Amplify High Income ETF (YYY).

Question:
  YYY (about $600M) tracks the Nasdaq CEF High Income Index (index code YLDA; "ISE High Income Index" until
  2025-09), 30 / 45 / 60 closed-end funds. Funds removed at a reconstitution must be sold by the ETF; its position
  in one fund is typically 2 to 6 days of that fund's median dollar volume. (A) Does buying the removed funds at
  the end of the ETF's selling and holding 5 to 20 trading days beat comparable closed-end funds after costs, on a
  $10,000 account? (B) Do added funds rise between the announcement and the reconstitution?
Data:
  Index members by day: POST https://indexes.nasdaq.com/Index/WeightingData (id=YLDA, end of day), 1,019 days
    2014-06-30..2026-12-31: the weeks around the third Friday of every January and July, 15 December to 15 January
    of every year, the first and last weekday of every month, then every weekday between two fetched days whose
    lists differ. The public response has names and symbols only, NO weights. A holiday returns an empty list.
  What the member lists show (the schedule was not assumed):
    2016-2021: one reconstitution a year, in the first week of January, spread over three closes. Added funds appear
      in the list on the 2nd trading day of January, removed funds are absent from the 4th; on the 2nd and 3rd
      day the list is the union (33, 43, 40, 40, 39, 43 names for a 30-fund index). No change in any July before
      2021 (YYY's 2018 annual report: "The Index reconstitutes once a year").
    2021-07 onward: January and July, one day: removed funds are absent and added funds present on the first
      trading day after the third Friday (2021-07-19, 2022-01-24, 2022-07-18, 2023-01-23, 2023-07-24, 2024-01-22,
      2024-07-22, 2025-01-21, 2025-07-21, 2026-01-20, 2026-07-20). 30 funds until 2021-01, 45 from 2021-07, 60 from
      2024-07.
    Off-cycle changes (not traded): ESD renamed EMD 2016-12, NHF renamed NXDT 2021-11, PCI merged 2021-12, JPS merged
      2023-11, BIGZ renamed BTX 2025-02.
  Methodology (Nasdaq PDF, 2026 version, read from indexes.nasdaq.com/docs/methodology_YLDA.pdf): reference date
    third Friday of December and June; announcement "after the close on the sixth trading day prior to the
    Reconstitution Effective Date"; effective at the open of the first trading day after the third Friday of
    January and July; selection by rank on yield (weight 2), discount, 6-month dollar volume; weights by yield with
    caps, one cap being 10 days of the fund's average dollar volume / 110% of YYY's net assets. The change log in
    the PDF starts 2024-01; the announcement rule and the three-day rule of 2016-2021 are NOT documented there, so
    the announcement day before 2024 is an assumption (the same six trading days). The index rebalance schedule PDF
    and the fact sheet returned HTTP 403.
  YYY's positions: SEC Form N-PORT (27 quarter-end reports 2020-04..2026-09, ticker and shares per holding) and the
    schedules of investments in Form N-CSR / N-CSRS (2016-06..2019-10, fund names matched to the index members of the
    report date; 30 of 30 matched in each). The report used for a reconstitution is the last one dated before it
    (for the January reconstitutions 2017-2019 it is dated 31 December, i.e. 3 trading days before the last sale;
    otherwise 3 weeks to 12 weeks before). Creations and redemptions of YYY after the report date are not known.
  Prices: Alpaca daily SIP bars from 2016-01-04, adjustment="all" (total return) and "raw". Index members are
    requested as the symbol traded on each day (asof="-"); EMD, NXDT and BTX with the default mapping (see REMAP).
    Fund-type average: study 212's fund list (SEC lists of registered closed-end funds, dead funds kept, 585
    tickers with bars) with study 212's ticker-reuse guards.
  Quotes: SIP quotes 15:50-15:59 on day L for every removed fund (one request each): quoted half-spread.
Design (fixed before any return of 2022-2026 was computed):
  E = first day a removed fund is absent from the end-of-day list; L = the trading day before E. The list of day D
  is what the index holds during D (on 2026-07-20 the start-of-day and end-of-day lists are both the new list), so
  the index's last sale is at the close of L; in a three-day transition the sales are at the closes of L-2, L-1, L.
  Volume confirms it: removed funds trade 5.7, 5.6 and 6.9 times their normal volume on L-2, L-1, L in 2017-2021.
  A. Removed funds. Entry at the close of L-k, k in {0, 1, 2}; exit at the close H trading days after the entry,
     H in {5, 10, 20} (last close if the fund stops trading). Return = fund total return - benchmark - costs.
     Benchmark (primary): equal-weight total return over the same days of the funds that are in the index before
     and after the reconstitution. Secondary: YYY; the equal-weight average of all taxable (municipal) closed-end
     funds. Cost per side: 1.3 + 0.1 x quoted half-spread + 2.5 bp (closing-auction order).
     Pressure ratio = shares YYY held at the last report x raw close of L-3 / median daily dollar volume of the 20
     days ending L-3 (all known before the earliest entry; YYY publishes its holdings daily, the SEC report stands
     in for that).
     Conditioning rules that may be chosen: all removed funds; press_hi = pressure above the median of the funds
     removed at the same reconstitution; fell = fund minus kept funds from the close of L-5 to the close of the day
     before the entry below zero. Their complements (press_lo, rose) are reported, not eligible.
     Book: $10,000, $2,000 a position in whole shares, at most 5 per reconstitution, highest pressure first.
  B. Added funds (no choice): A = first day in the list. Entry at the close of A-5 and of A-3, exit at the close of
     A-1 and at the close of the last transition day. Same benchmark and costs (half-spread: the reconstitution's
     median of the removed-fund sample). Book: the first 5 in alphabetical order.
  Splits reported: pressure above / below the median, each reconstitution, reason for removal (liquidity: 6-month
     average dollar volume below the index floor; corporate: bars end within 30 days; otherwise not identified,
     because rank needs net asset values), fund beat / lagged the kept funds over the 6 months before.
Protocol (pre-registered 2027-01-02):
  Choice period: the 6 reconstitutions 2017-01 .. 2021-07 (Alpaca bars start 2016-01, and there was no July
  reconstitution before 2021). Mechanical choice among the 27 settings k x H x rule with at least 20 trades on at
  least 5 dates: the highest t of the mean net excess, standard errors clustered by reconstitution date; ties:
  smaller k, shorter H. results/study225_frozen.json is written and committed, then the 10 reconstitutions 2022-01
  .. 2026-07 are scored once. Pass: t above 2 (clustered by date), mean net excess positive on at least 8 of 10
  dates, and at least $200 a year on the $10,000 book both net of costs and net of costs minus the benchmark.
  The frozen setting is scored with the primary exchange's closing-cross price where one exists (the choice grid
  used bar closes; for the choice-period trades of the chosen setting the two are identical).
  Known weakness before the confirmation: 5 of the 6 choice dates are three-day transitions in the first week of
  January (which is also when closed-end funds recover from tax-loss selling, study 212); all 10 confirmation
  dates are one-day changes after the third Friday. "k days before L" therefore means a day inside the selling
  window in the choice period and a day before the single sale in the confirmation period. The same rule with
  k = 0 is reported as a secondary check that cannot change the verdict.
Results, choice period (64 removed funds, 79 added funds, 6 dates):
  Path of removed funds minus kept funds: -2.4% from day -15 to the close of L-2 (day -3), then +0.4%, +0.5%
  (L-1, L), +0.2%, +0.1%, +0.3% ... ; +1.9% from the close of L-2 to day +5, about +0.9% kept to day +30.
  Volume 2.1 to 2.2 times normal on days -6..-4 and 5.6 to 6.9 times on the three transition days.
  Grid: net excess is positive in all 27 settings; highest clustered t: k = 2, H = 10, press_hi (30 trades, mean
  net +1.72%, t 5.28, 6 of 6 dates, book $354 a year net, $175 a year net minus the benchmark: below $200 because
  the period has 6 reconstitutions in 5.5 years). k = 0, H = 10, press_hi: +1.32%, t 4.73, 6 of 6.
  Added funds: close of A-5 to close of A-1 +0.87% net of the kept funds and costs, t 3.03, 5 of 6 dates; the
  largest single day is A-5 itself (+0.68%), before the entry.
Results, confirmation (scored once, 2027-01-02, after commit a7c78c1 froze k = 2, H = 10, press_hi): REJECT.
  Frozen rule, 10 reconstitutions 2022-01..2026-07, 66 trades: gross +1.33%, kept funds +1.12%, costs 0.10%, mean
  net excess +0.11%, t 0.20 clustered by date (needed above 2), positive on 5 of 10 dates (needed 8), book $249 a
  year net of costs but $12 a year after the kept funds' return (needed $200 on both). All three tests fail.
  Per date (net excess, %): 2022-01 +2.38, 2022-07 +1.07, 2023-01 -0.10, 2023-07 +0.23, 2024-01 -0.27, 2024-07
  -0.80, 2025-01 -0.94, 2025-07 -3.29, 2026-01 +2.92, 2026-07 +0.76.
  Secondary (k = 0, same hold and rule; not the verdict): +0.47%, t 1.34, 4 of 10 dates, $348 / $78 a year.
  Description only, all 138 removed funds bought at the close of L: +0.31% (t 1.36, 6 of 10) after 5 days, +0.47%
  (t 2.24, 5 of 10) after 10, +0.77% (t 1.50, 8 of 10) after 20; no cell of the 45-cell confirmation grid meets
  the three tests together.
  Path 2022-2026: removed funds -0.45% on the first day after the announcement (day -5, volume 1.8x), -1.35% by
  the close of L (volume 6.2x on L only: one selling day), +0.45% over the next three days, +0.8% by day +10,
  then no further recovery (-0.5% to -0.75% to day +30). In 2017-2021 the fall before the first sale was -2.4%.
  Added funds: +0.90% on day -5 (before the entry), +1.47% by the close of A-1, then -0.9% over the next five days
  and back to zero by day +22. Entry at the close of A-5, exit at the close of A-1: gross +0.14%, +0.31% net of
  the kept funds and costs (t 2.14, 8 of 10 dates), book $71 a year net of costs: the rise happens on the day
  after the announcement, before an order at the close of A-5 can be filled. Entry at A-3: +0.01%.
  Prices: the closing-cross price was found for 126 of 138 confirmation trades and equals the bar close in all of
  them. Quoted half-spread of removed funds on L: median 7.2 bp (2022-2026), cost per side about 4.5 bp.
  January 2027: third Friday 2027-01-15, Monday 2027-01-18 is a holiday, so E = 2027-01-19, L = 2027-01-15, and the
  list is due after the close of 2027-01-08. It is not published yet; nothing is scored. Under the frozen rule the
  buys would be the removed funds with a pressure ratio above the median of that list, at the close of 2027-01-13.
    python src/study225_yyy_deletions.py members | holdings | fetch | events | spread choice | choice | freeze |
                                         confirm
Output: results/study225_events.csv (every addition and removal: dates, weight, trade size, pressure ratio),
        study225_choice.csv (grid, per date, additions), study225_frozen.json, study225_confirm.csv,
        study225_by_event.csv, study225_path.csv; caches in data/local/yyy225/
"""
import glob
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

import alpaca_data as A
import study212_cef_taxloss as S
from core import RES

CACHE = os.path.join(A.LOCAL, "yyy225")
MEMDIR = os.path.join(CACHE, "members")
SECDIR = os.path.join(CACHE, "sec")
S.CEF = CACHE                                    # study 212's fetch() and panel() read and write this directory
S.BENCH = ["MUB", "HYG", "SPY", "IWM", "YYY", "PCEF"]
NASDAQ_UA = "nooptoo-research/1.0 (stock research script)"
SEC_UA = S.SEC_UA["User-Agent"]                  # sec.gov only
FROZEN = os.path.join(RES, "study225_frozen.json")

CHOICE = ("2016-07-01", "2021-12-31")            # reconstitutions (first day the removed funds are absent) used to choose
CONFIRM = ("2022-01-01", "2026-12-31")           # scored once after the freeze
KS, HS = [0, 1, 2], [5, 10, 20]                  # entry = close of L - k (L = last day in the index); hold H trading days
CONDS_ELIGIBLE = ["all", "press_hi", "fell"]     # a rule may be chosen from these
CONDS_REPORT = ["press_lo", "rose"]              # complements, reported only
MIN_N, MIN_DATES = 20, 5                         # a setting needs this many choice-period trades and dates to be chosen
PER_NAME, MAX_POS, ACCOUNT = 2000.0, 5, 10000.0
COST_FIXED_BP, COST_HS_MULT = 1.3 + 2.5, 0.1     # per side: 1.3 + 0.1 x quoted half-spread + 2.5 bp
MIN_RECON = 5                                    # a change of at least this many funds is a reconstitution
PASS_RULE = dict(
    period="reconstitutions 2022-01 .. 2026-07 (10 dates), frozen entry day, hold and conditioning rule",
    t_clustered_min=2.0, dates_positive_min="8 of 10 (mean net excess per date > 0)", usd_per_year_min=200.0,
    t_definition="mean net excess over the primary benchmark per trade (all funds that meet the frozen rule) / "
                 "standard error clustered by reconstitution date",
    usd_definition="book of $10,000, $2,000 a position in whole shares, at most 5 positions per reconstitution (the "
                   "5 with the highest pressure ratio among the funds that meet the frozen rule), idle cash earns "
                   "nothing; BOTH the position P&L net of costs AND the same P&L minus the primary benchmark must "
                   "reach $200 a year over 5.0 years (2022-2026)")


def cpath(*a):
    p = os.path.join(CACHE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ------------------------------------------------------------------ index members by date (Nasdaq Global Index Watch)
def _members_get(d):
    """Members on day d ('YYYY-MM-DD'), end of day: list of (symbol, name). Cached; one request a second."""
    fn = os.path.join(MEMDIR, d + ".json")
    if os.path.exists(fn):
        return json.load(open(fn))
    os.makedirs(MEMDIR, exist_ok=True)
    for k in range(4):
        t0 = time.time()
        r = subprocess.run(["curl", "-sS", "-m", "60", "-A", NASDAQ_UA, "-X", "POST", "--data",
                            f"id=YLDA&tradeDate={d}T00%3A00%3A00.000&timeOfDay=EOD",
                            "https://indexes.nasdaq.com/Index/WeightingData"], capture_output=True, text=True)
        time.sleep(max(0.0, 1.05 - (time.time() - t0)))
        try:
            rows = [(x["Symbol"], x["Name"].strip()) for x in json.loads(r.stdout)["aaData"]]
            json.dump(rows, open(fn, "w"))
            return rows
        except Exception as e:
            print(d, "ERR", repr(e)[:80], r.stdout[:80], flush=True)
            time.sleep(5 * (k + 1))
    return None


def _sym(x):
    return x.split(" ")[0]                       # "AWP UN Equity" (the format before 2017-07) -> "AWP"


def members():
    """{date: set of tickers} for every fetched day with a non-empty list (holidays return an empty list)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(MEMDIR, "*.json"))):
        r = json.load(open(f))
        if r:
            out[pd.Timestamp(os.path.basename(f)[:10])] = set(_sym(x[0]) for x in r)
    return out


def member_names():
    """{ticker: set of index names (20 characters, upper case)}."""
    out = {}
    for f in glob.glob(os.path.join(MEMDIR, "*.json")):
        for s, n in json.load(open(f)):
            out.setdefault(_sym(s), set()).add(n.upper())
    return out


def cmd_members():
    """Weekdays in the four weeks around the third Friday of every January and July 2014-07..2026-07, 15 December to
    15 January of every year, the first and last weekday of every month; then every weekday between two fetched
    days whose lists differ, until each change lies between two consecutive weekdays (or a holiday)."""
    days = set()
    for y in range(2014, 2027):
        for m in (1, 7):
            if (y, m) == (2014, 1):
                continue
            fr = pd.date_range(f"{y}-{m:02d}-01", f"{y}-{m:02d}-28", freq="W-FRI")[2]
            days |= set(pd.bdate_range(fr - pd.Timedelta(days=14), fr + pd.Timedelta(days=13)))
        days |= set(pd.bdate_range(f"{y}-12-15", f"{y + 1}-01-15"))
    for p in pd.period_range("2014-07", "2026-12", freq="M"):
        b = pd.bdate_range(p.start_time, p.end_time)
        days |= {b[0], b[-1]}
    today = pd.Timestamp.today().normalize()
    days = sorted(d for d in days if pd.Timestamp("2014-06-30") <= d < today)
    print(len(days), "dates in the first pass", flush=True)
    for d in days:
        _members_get(d.strftime("%Y-%m-%d"))
    for it in range(8):
        M = members()
        ds = sorted(M)
        have = set(pd.Timestamp(os.path.basename(f)[:10]) for f in glob.glob(os.path.join(MEMDIR, "*.json")))
        todo = []
        for a, b in zip(ds[:-1], ds[1:]):
            if M[a] != M[b]:
                todo += [d for d in pd.bdate_range(a, b)[1:-1] if d not in have]
        print("refinement pass", it, "dates to fetch", len(todo), flush=True)
        if not todo:
            break
        for d in todo:
            _members_get(d.strftime("%Y-%m-%d"))
    M = members()
    ds = sorted(M)
    for a, b in zip(ds[:-1], ds[1:]):
        if M[a] != M[b]:
            print(a.date(), "->", b.date(), len(M[b]), "adds", sorted(M[b] - M[a]), "dels", sorted(M[a] - M[b]))


def recons():
    """Membership changes grouped into reconstitutions. A group = changes at most 7 calendar days apart. It is a
    reconstitution if at least MIN_RECON funds leave or enter, otherwise an off-cycle change (merger, conversion).
    Returns a list of dicts: E (first day the removed funds are absent), A (first day the added funds are present),
    L (last day before E on which the list was published = last day of the index's, hence the ETF's, selling),
    before / after (member sets), dels / adds ({ticker: its own first day absent / present}), kept, kind."""
    M = members()
    ds = sorted(M)
    ch = [(a, b) for a, b in zip(ds[:-1], ds[1:]) if M[a] != M[b]]
    groups = []
    for a, b in ch:
        if groups and (b - groups[-1][-1][1]).days <= 7:
            groups[-1].append((a, b))
        else:
            groups.append([(a, b)])
    out = []
    for g in groups:
        before, after = M[g[0][0]], M[g[-1][1]]
        dels, adds = {}, {}
        for a, b in g:
            for t in M[a] - M[b]:
                dels[t] = b
            for t in M[b] - M[a]:
                adds.setdefault(t, b)
        dels = {t: d for t, d in dels.items() if t in before and t not in after}
        adds = {t: d for t, d in adds.items() if t in after and t not in before}
        if not dels and not adds:
            continue
        E = max(dels.values()) if dels else max(adds.values())
        Aday = min(adds.values()) if adds else E
        kind = "reconstitution" if max(len(dels), len(adds)) >= MIN_RECON else "off_cycle"
        out.append(dict(E=E, A=Aday, first_change=g[0][1], prev_day=g[0][0], before=before, after=after, dels=dels,
                        adds=adds, kept=before & after, kind=kind, gap_days=max((b - a).days for a, b in g),
                        days=[b for a, b in g]))
    return out


# ------------------------------------------------------------------ YYY holdings (SEC filings)
NCSR = [("2016-06-30", "1452937/000139834416018148/fp0021345_ncsrs.htm"),
        ("2016-12-31", "1452937/000139834417003254/fp0024463_ncsr.htm"),
        ("2017-06-30", "1452937/000139834417011673/fp0027869_ncsrs.htm"),
        ("2017-12-31", "1452937/000139834418003862/fp0031797_ncsr.htm"),
        ("2018-06-30", "1452937/000161577418009282/s112378_ncsrs.htm"),
        ("2018-12-31", "1452937/000161577419003904/s116372_ncsr.htm"),
        ("2019-06-30", "1452937/000161577419012070/s119987_ncsrs.htm"),
        ("2019-10-31", "1633061/000161577420000124/s121365_ncsr.htm")]
YYY_SERIES = "S000065408"                        # Amplify ETF Trust (CIK 1633061), series of YYY


def _sec(url, fn):
    if os.path.exists(fn) and os.path.getsize(fn) > 2000:
        return open(fn, errors="ignore").read()
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    for k in range(5):
        r = subprocess.run(["curl", "-sS", "-m", "90", "-A", SEC_UA, "--compressed", url, "-o", fn, "-w", "%{http_code}"],
                           capture_output=True, text=True)
        time.sleep(0.5)
        if r.stdout.strip() == "200" and os.path.getsize(fn) > 2000:
            return open(fn, errors="ignore").read()
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"sec.gov {url} {r.stdout} {r.stderr[:100]}")


def _norm_name(s):
    s = s.upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\b(INC|INCORPORATED|FUND|TRUST|THE|OF|CO|COMPANY|LLC|CORP|CORPORATION|II)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _ncsr_rows(txt):
    """(name, shares, value) rows of the schedule of investments: a text cell followed by two integer cells whose
    ratio is a plausible price. Rows of other tables are removed later by the name match."""
    out = []
    for tr in re.split(r"(?i)</tr>", txt):
        cells = [re.sub(r"[ \t\xa0\n\r]+", " ", html.unescape(re.sub(r"<[^>]+>", "", c))).strip()
                 for c in re.split(r"(?i)</t[dh]>", tr)]
        cells = [c for c in cells if c and c != "$"]
        if len(cells) == 3 and re.fullmatch(r"[\d,]+", cells[1]) and re.fullmatch(r"[\d,]+", cells[2]) \
                and not re.fullmatch(r"[\d,]+", cells[0]):
            sh, v = int(cells[1].replace(",", "")), int(cells[2].replace(",", ""))
            if sh > 1000 and 1 < v / sh < 200:
                out.append((cells[0], sh, v))
    return out


def cmd_holdings():
    """YYY's positions (shares, value) on each report date: Form N-PORT from 2020-04 (ticker given), the schedule of
    investments in Form N-CSR / N-CSRS for 2016-06 .. 2019-10 (fund names matched to the index members of the
    report date). Writes data/local/yyy225/holdings.parquet."""
    lst = _sec(f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={YYY_SERIES}&type=NPORT-P&dateb=&"
               "owner=include&count=100&output=atom", os.path.join(SECDIR, "nport_list.xml"))
    rows, names = [], {}
    for acc in re.findall(r"<accession-number>([^<]+)</accession-number>", lst):
        x = _sec(f"https://www.sec.gov/Archives/edgar/data/1633061/{acc.replace('-', '')}/primary_doc.xml",
                 os.path.join(SECDIR, f"nport_{acc}.xml"))
        rep = re.search(r"<repPdDate>([^<]+)", x).group(1)
        na = float(re.search(r"<netAssets>([^<]+)", x).group(1))
        for blk in re.findall(r"<invstOrSec>(.*?)</invstOrSec>", x, flags=re.S):
            g = lambda k: (re.search(rf"<{k}>([^<]*)", blk) or [None, ""])[1]
            tk = re.search(r'<ticker value="([^"]+)"', blk)
            if g("assetCat") != "EC" or g("issuerCat") != "RF" or g("units") != "NS":
                continue                                            # cash funds and lending collateral
            tk = tk.group(1).strip().upper() if tk else None
            title = html.unescape(g("title"))
            if tk:
                names.setdefault(tk, set()).add(title)
            rows.append(dict(report=rep, ticker=tk, name=title, shares=float(g("balance")), value=float(g("valUSD")),
                             pct=float(g("pctVal")), net_assets=na, source="N-PORT"))
    # names known for a ticker: N-PORT titles, the SEC fund list of study 212, the index's 20-character names
    u = S._universe()
    for t, n, an in zip(u.ticker, u.name, u.all_names):
        names.setdefault(t, set()).update([n] + str(an).split("|"))
    idx_names = member_names()
    M = members()
    mdays = sorted(M)
    for rep, path in NCSR:
        txt = _sec("https://www.sec.gov/Archives/edgar/data/" + path, os.path.join(SECDIR, os.path.basename(path)))
        R = _ncsr_rows(txt)
        near = [d for d in mdays if abs((d - pd.Timestamp(rep)).days) <= 7]
        cand = set().union(*[M[d] for d in near])
        used, got = set(), []
        for nm, sh, v in R:
            n0 = _norm_name(nm)
            best, bt = 0.0, None
            for t in cand:
                sc = max([SequenceMatcher(None, n0, _norm_name(x)).ratio() for x in names.get(t, [])] + [0.0])
                for x in idx_names.get(t, []):               # the index name is the first 20 characters, abbreviated
                    if len(x) >= 12 and nm.upper().replace("&", "AND")[:len(x)] == x.replace("&", "AND"):
                        sc = max(sc, 0.9)
                if sc > best:
                    best, bt = sc, t
            if best >= 0.8 and bt not in used:
                used.add(bt)
                got.append(dict(report=rep, ticker=bt, name=nm, shares=float(sh), value=float(v), source="N-CSR",
                                score=round(best, 2)))
            elif best >= 0.6:
                print("   weak match not used:", rep, nm, "->", bt, round(best, 2))
        tot = sum(g["value"] for g in got)
        for g in got:
            g["pct"], g["net_assets"] = 100 * g["value"] / tot, tot
        rows += got
        print(rep, "N-CSR rows", len(R), "matched", len(got), "of", len(cand), "members; unmatched members:",
              sorted(cand - used), flush=True)
    H = pd.DataFrame(rows)
    H["report"] = pd.to_datetime(H.report)
    H = H[H.ticker.notna()].sort_values(["report", "ticker"])
    H.to_parquet(cpath("holdings.parquet"), index=False)
    print(H.groupby("report").agg(n=("ticker", "size"), value=("value", "sum"), net_assets=("net_assets", "first"),
                                  src=("source", "first")).to_string())



# ------------------------------------------------------------------ prices
# Index tickers whose bars are taken with Alpaca's default symbol mapping (the whole history of the fund that owns
# the symbol today) instead of "the symbol as it traded on the day": funds renamed while in or near the index.
# ESD was renamed EMD on 2016-12-19 (the old EMD was merged into it), NHF became NXDT on 2021-11-08, BIGZ became BTX
# on 2025-02-20.
OLD_SYMBOL = {"EMD": "ESD", "NXDT": "NHF", "BTX": "BIGZ"}      # symbol in a holdings report dated before the rename
REMAP = {"EMD": "EMD", "ESD": "EMD", "NXDT": "NXDT", "NHF": "NXDT", "BTX": "BTX", "BIGZ": "BTX"}


def cmd_fetch():
    """(1) Study 212's fund list (SEC lists of closed-end funds, dead funds kept) + YYY, PCEF, with study 212's
    ticker-reuse guards: used for the fund-type average. (2) Every ticker that was an index member since 2015-12,
    requested as the symbol traded on each day (asof='-'), total return and raw. (3) The REMAP symbols, default
    mapping."""
    if not os.path.exists(cpath("bars_raw.parquet")):
        S.fetch()
    M = members()
    tick = sorted(set().union(*[s for d, s in M.items() if d >= pd.Timestamp("2015-12-01")]))
    for adj in ["all", "raw"]:
        d = S._bars(tick, "2016-01-01", adj, asof="-")
        d.to_parquet(cpath(f"bars_members_{adj}.parquet"), index=False)
        d2 = S._bars(sorted(set(REMAP.values())), "2016-01-01", adj)
        d2.to_parquet(cpath(f"bars_remap_{adj}.parquet"), index=False)
        print("member bars", adj, len(d), "rows", d.ticker.nunique(), "of", len(tick), "tickers; missing:",
              sorted(set(tick) - set(d.ticker)), flush=True)


_P = None


def panel():
    """days; pa / pr / v: total-return close, raw close, raw share volume of index members (days x ticker);
    typ: equal-weight average daily total return of all taxable / all municipal closed-end funds of study 212's list
    (study 217's fund-type average; here municipal funds also get a fund average instead of MUB); yyy: YYY total
    return close; muni: set of municipal fund tickers."""
    global _P
    if _P is not None:
        return _P
    P2 = S.panel()
    days = P2["days"]
    out = dict(days=days)
    for adj, key in [("all", "pa"), ("raw", "pr")]:
        a = pd.read_parquet(cpath(f"bars_members_{adj}.parquet"))
        w = a.pivot(index="date", columns="ticker", values="c").reindex(days).astype("float64")
        r = pd.read_parquet(cpath(f"bars_remap_{adj}.parquet"))
        wr = r.pivot(index="date", columns="ticker", values="c").reindex(days).astype("float64")
        for t, src in REMAP.items():
            w[t] = wr[src]
        out[key] = w
        if adj == "raw":
            v = a.pivot(index="date", columns="ticker", values="v").reindex(days).astype("float64")
            vr = r.pivot(index="date", columns="ticker", values="v").reindex(days).astype("float64")
            for t, src in REMAP.items():
                v[t] = vr[src]
            out["v"] = v
    out["dv"] = out["pr"] * out["v"]
    r2 = P2["pa"].pct_change(fill_method=None)
    r2 = r2.where(r2.abs() < 0.4)
    out["typ"] = pd.DataFrame({"taxable": r2[P2["kind"]["taxable"]].mean(axis=1),
                               "muni": r2[P2["kind"]["muni"]].mean(axis=1)})
    out["typ_n"] = {k: int(r2[P2["kind"][k]].notna().sum(axis=1).median()) for k in ["taxable", "muni"]}
    out["muni"] = set(P2["kind"]["muni"])
    out["yyy"] = P2["pa"]["YYY"]
    _P = out
    return out


def _ret(x, a, b):
    """Total return of series x from the close of day a to the close of day b (NaN if either is missing)."""
    pa, pb = x.get(a, np.nan), x.get(b, np.nan)
    return pb / pa - 1 if pa and pb and np.isfinite(pa) and np.isfinite(pb) else np.nan


def _bench_kept(P, kept, a, b):
    """Equal-weight average total return, close of a to close of b, of the funds that stay in the index."""
    cols = [t for t in kept if t in P["pa"].columns]
    x = P["pa"].loc[b, cols] / P["pa"].loc[a, cols] - 1
    x = x[x.abs() < 0.4]
    return float(x.mean()), int(x.notna().sum())


def _bench_type(P, t, a, b):
    k = "muni" if t in P["muni"] else "taxable"
    d = P["days"]
    r = P["typ"][k].iloc[d.searchsorted(a) + 1: d.searchsorted(b) + 1]
    return float((1 + r).prod() - 1)


# ------------------------------------------------------------------ events
def _report_before(H, day):
    reps = sorted(H.report.unique())
    reps = [r for r in reps if r < day]
    return reps[-1] if reps else None


def _report_after(H, day):
    reps = [r for r in sorted(H.report.unique()) if r >= day]
    return reps[0] if reps else None


def build_events():
    """One row per fund removed or added at every membership change since 2016-07 (reconstitutions and off-cycle
    changes). No returns after the entry are used here.
    Day numbering: E = the fund's first day absent from the list (for an addition: A = first day present), L = the
    trading day before E = last day of the index's selling. Everything measured for the pressure ratio uses data up
    to L-3, the day before the earliest entry variant:
      pos_usd   = shares YYY held in the fund on its last report date before the reconstitution x raw close of L-3
      med20_usd = median daily dollar volume of the 20 trading days ending L-3
      pressure  = pos_usd / med20_usd (for a three-day transition the sale is spread over three closes)
    For an addition the ETF's purchase is estimated afterwards: weight in the first report after the
    reconstitution x the value of the previous report's portfolio at L-3 prices (not known at the entry).
    reason: 'corporate' if the fund's bars end within 30 trading days after E; 'liquidity' if its average daily
    dollar volume over the 126 trading days ending L-10 was below $1M ($0.8M from 2024-07, the Tier 2 floor);
    otherwise 'not_identified' (rank on yield, discount and volume: needs net asset values as of the reference date)."""
    P, H = panel(), pd.read_parquet(cpath("holdings.parquet"))
    days, names = P["days"], member_names()
    rows = []
    for rc in recons():
        if rc["E"] < pd.Timestamp("2016-07-01") or rc["E"] > days[-1]:
            continue
        iE, iA = days.searchsorted(rc["E"]), days.searchsorted(rc["A"])
        assert days[iE] == rc["E"] and days[iA] == rc["A"], rc["E"]
        three = rc["A"] != rc["E"] and bool(rc["adds"]) and bool(rc["dels"])
        rep0, rep1 = _report_before(H, rc["first_change"]), _report_after(H, rc["E"])
        h0 = H[H.report == rep0].set_index("ticker") if rep0 is not None else pd.DataFrame()
        h1 = H[H.report == rep1].set_index("ticker") if rep1 is not None else pd.DataFrame()
        kept_ok = [t for t in rc["kept"] if t in P["pa"].columns]
        for side, lst in [("del", rc["dels"]), ("add", rc["adds"])]:
            for t, d0 in sorted(lst.items()):
                i0 = days.searchsorted(d0)
                iL = i0 - 1
                ref = days[iL - 3]
                have = t in P["pa"].columns
                px = P["pr"][t].get(ref, np.nan) if have else np.nan
                med = P["dv"][t].iloc[iL - 22: iL - 2].median() if have else np.nan
                # value of the previous report's portfolio at L-3 prices = YYY's assets without flows since the report
                est = np.nan
                if len(h0):
                    pxs = P["pr"].reindex(columns=h0.index).loc[ref]
                    est = float((h0.shares * pxs).sum() / max((h0.value * pxs.notna()).sum() / h0.value.sum(), 1e-9))
                sh = float(h0.shares.get(t, h0.shares.get(OLD_SYMBOL.get(t, ""), np.nan))) if len(h0) else np.nan
                pos = sh * px if side == "del" else np.nan
                w1 = float(h1.pct.get(t, np.nan)) if len(h1) else np.nan
                if side == "add":
                    pos = w1 / 100 * est
                adv6 = P["dv"][t].iloc[iL - 135: iL - 9].mean() if have else np.nan
                r6 = _ret(P["pa"][t], days[iL - 131], days[iL - 5]) if have else np.nan
                r6k = _bench_kept(P, kept_ok, days[iL - 131], days[iL - 5])[0] if kept_ok else np.nan
                last = P["pa"][t].last_valid_index() if have else None
                floor = 0.8e6 if rc["E"] >= pd.Timestamp("2024-07-01") else 1e6
                reason = ("no_bars" if last is None else "corporate" if last < days[min(iE + 30, len(days) - 1)]
                          else "liquidity" if adv6 < floor else "not_identified") if side == "del" else ""
                rows.append(dict(
                    recon=rc["E"].date(), kind=rc["kind"], side=side, ticker=t,
                    name=sorted(names.get(t, [""]))[0], day0=d0.date(), L=days[iL].date(),
                    three_day=three, n_del=len(rc["dels"]), n_add=len(rc["adds"]), n_kept=len(rc["kept"]),
                    report_before=None if rep0 is None else pd.Timestamp(rep0).date(),
                    shares_before=sh, weight_before_pct=float(h0.pct.get(t, np.nan)) if len(h0) else np.nan,
                    report_after=None if rep1 is None else pd.Timestamp(rep1).date(), weight_after_pct=w1,
                    yyy_assets_report=float(h0.net_assets.iloc[0]) if len(h0) else np.nan, yyy_assets_est=est,
                    px_ref=px, med20_usd=med, trade_usd=pos, pressure=pos / med if med and med > 0 else np.nan,
                    adv6m_usd=adv6, r6m_excess=r6 - r6k, reason=reason, muni=t in P["muni"]))
    ev = pd.DataFrame(rows)
    ev["period"] = np.where(ev.recon.astype(str) <= CHOICE[1], "choice", "confirm")
    g = ev[(ev.side == "del") & (ev.kind == "reconstitution")].groupby("recon").pressure
    ev["press_med"] = ev.recon.map(g.median())
    return ev


def cmd_events():
    ev = build_events()
    ev.to_csv(os.path.join(RES, "study225_events.csv"), index=False)
    x = ev[ev.kind == "reconstitution"]
    t = x.groupby(["recon", "side"]).agg(n=("ticker", "size"), three_day=("three_day", "first"),
                                         report=("report_before", "first"), assets_m=("yyy_assets_est", lambda s: s.iloc[0] / 1e6),
                                         shares_known=("trade_usd", lambda s: s.notna().sum()),
                                         trade_usd_med=("trade_usd", "median"), med20_med=("med20_usd", "median"),
                                         pressure_med=("pressure", "median"), pressure_max=("pressure", "max"))
    print(t.round(2).to_string())
    print("off-cycle changes:", ev[ev.kind != "reconstitution"][["recon", "side", "ticker"]].values.tolist())
    print("reasons:", ev[(ev.side == "del") & (ev.kind == "reconstitution")].groupby(["period", "reason"]).size().to_dict())
    print("no bars:", ev[ev.px_ref.isna()][["recon", "side", "ticker"]].values.tolist())



def load_events(period=None, side="del"):
    ev = pd.read_csv(os.path.join(RES, "study225_events.csv"), parse_dates=["recon", "day0", "L"])
    ev = ev[(ev.kind == "reconstitution") & (ev.side == side)]
    return ev[ev.period == period] if period else ev


# ------------------------------------------------------------------ quoted spreads and official closing prices
def _utc(day, hms):
    return pd.Timestamp(f"{day} {hms}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def cmd_spread(period="choice"):
    """Quoted half-spread (bp of the mid, median over SIP quotes 15:50-15:59) of every removed fund on day L, one
    request per fund. Cached in data/local/yyy225/spread.parquet."""
    fn = cpath("spread.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "day", "quotes", "hs_bp"])
    got = set(zip(have.ticker, have.day))
    rows = []
    for r in load_events(period).itertuples():
        day = str(r.L.date())
        if (r.ticker, day) in got:
            continue
        try:
            q = pd.DataFrame(A.get("quotes", dict(symbols=r.ticker, start=_utc(day, "15:50:00"), end=_utc(day, "15:59:00"),
                                                   limit=10000, feed="sip", asof="-"))["quotes"].get(r.ticker, []))
        except RuntimeError as e:
            print("quotes failed", r.ticker, day, e)
            q = pd.DataFrame()
        hs = np.nan
        if len(q):
            q = q[(q.bp > 0) & (q.ap > q.bp)]
            hs = float(((q.ap - q.bp) / (q.ap + q.bp) * 1e4).median()) if len(q) else np.nan
        rows.append(dict(ticker=r.ticker, day=day, quotes=len(q), hs_bp=hs))
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_parquet(fn, index=False)
    have["hs_bp"] = have.hs_bp.astype(float)
    x = have.merge(load_events(period).assign(day=lambda d: d.L.dt.strftime("%Y-%m-%d"))[["ticker", "day", "recon"]])
    print(period, "half-spread bp by reconstitution:")
    print(x.groupby("recon").hs_bp.agg(["count", "median", "mean", "max"]).round(1).to_string())
    print("all:", x.hs_bp.describe().round(1).to_dict())


def half_spreads():
    fn = cpath("spread.parquet")
    if not os.path.exists(fn):
        return {}, 15.0
    s = pd.read_parquet(fn).dropna(subset=["hs_bp"])
    return dict(zip(zip(s.ticker, s.day), s.hs_bp)), float(s.hs_bp.median()) if len(s) else 15.0


def official_close(t, day):
    """Primary-exchange closing cross (condition '6') from SIP trades, the symbol as it traded on the day."""
    for wa, wb in [("15:59:59", "16:00:30"), ("16:00:30", "16:15:00")]:
        p = dict(symbols=t, start=_utc(day, wa), end=_utc(day, wb), limit=10000, feed="sip", asof="-")
        for _ in range(3):
            j = A.get("trades", p)
            for x in (j.get("trades") or {}).get(t, []):
                if "6" in x.get("c", []):
                    return x["p"]
            if not j.get("next_page_token"):
                break
            p["page_token"] = j["next_page_token"]
    return np.nan


def officials(pairs):
    """{(ticker, 'YYYY-MM-DD'): closing-cross price}; cached in data/local/yyy225/official.parquet."""
    from concurrent.futures import ThreadPoolExecutor
    fn = cpath("official.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "day", "px"])
    got = set(zip(have.ticker, have.day))
    todo = sorted(set(pairs) - got)
    if todo:
        def one(x):
            try:
                return dict(ticker=x[0], day=x[1], px=official_close(*x))
            except RuntimeError as e:
                print("trades failed", x, e)
                return dict(ticker=x[0], day=x[1], px=np.nan)
        with ThreadPoolExecutor(4) as ex:
            new = list(ex.map(one, todo))
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
        have.to_parquet(fn, index=False)
        print("official closes requested", len(todo), "found", int(pd.DataFrame(new).px.notna().sum()), flush=True)
    return dict(zip(zip(have.ticker, have.day), have.px))


# ------------------------------------------------------------------ deletions: trades, statistics, book
def trades(period, ks=KS, hs_=HS, use_official=False):
    """One row per removed fund, entry variant k and hold H. Entry = close of L-k, exit = close H trading days
    later (last close if the fund stopped trading before that). gross = total return; bench = equal-weight total
    return of the funds that stay in the index over the same days; net = gross - bench - 2 x cost per side;
    nraw = gross - costs. pre = fund minus kept funds from the close of L-5 (the announcement is after the close of
    the sixth trading day before E under the current methodology) to the close of the day before the entry."""
    P = panel()
    days = P["days"]
    ev = load_events(period)
    kept = {pd.Timestamp(rc["E"]): [t for t in rc["kept"] if t in P["pa"].columns] for rc in recons()}
    hsd, hs_med = half_spreads()
    rows = []
    for r in ev.itertuples():
        x, iL = P["pa"][r.ticker], days.searchsorted(r.L)
        hs = hsd.get((r.ticker, str(r.L.date())), hs_med)
        cost = 2 * (COST_FIXED_BP + COST_HS_MULT * hs) / 1e4
        K = kept[r.recon]
        for k in ks:
            ie = iL - k
            pre = _ret(x, days[iL - 5], days[ie - 1]) - _bench_kept(P, K, days[iL - 5], days[ie - 1])[0]
            for H in hs_:
                if ie + H >= len(days):
                    continue
                a, b = days[ie], days[ie + H]
                g, stopped = _ret(x, a, b), False
                if not np.isfinite(g) and np.isfinite(x.get(a, np.nan)):
                    last = x.loc[a:b].last_valid_index()
                    g, stopped = _ret(x, a, last), True
                bk, nk = _bench_kept(P, K, a, b)
                rows.append(dict(recon=r.recon, ticker=r.ticker, k=k, H=H, entry=a, exit=b, px_entry=P["pr"][r.ticker].get(a, np.nan),
                                 gross=g, bench=bk, n_kept=nk, bench_yyy=_ret(P["yyy"], a, b),
                                 bench_type=_bench_type(P, r.ticker, a, b), hs_bp=hs, cost=cost, pre=pre, stopped=stopped,
                                 pressure=r.pressure, press_med=r.press_med, reason=r.reason, r6m_excess=r.r6m_excess,
                                 three_day=r.three_day, muni=r.muni, trade_usd=r.trade_usd))
    T = pd.DataFrame(rows)
    bad = T[T.gross.abs() > 0.4]
    if len(bad):
        print("returns beyond +-40% dropped as data errors:", bad[["recon", "ticker", "k", "H", "gross"]].values.tolist())
        T.loc[T.gross.abs() > 0.4, "gross"] = np.nan
    T["gross_bar"] = T.gross
    if use_official:
        off = officials([(t, str(d.date())) for t, d in zip(T.ticker, T.entry)] + [(t, str(d.date())) for t, d in zip(T.ticker, T.exit)])
        f = P["pa"] / P["pr"]
        g2 = []
        for r in T.itertuples():
            oa, ob = off.get((r.ticker, str(r.entry.date())), np.nan), off.get((r.ticker, str(r.exit.date())), np.nan)
            fa, fb = f[r.ticker].get(r.entry, np.nan), f[r.ticker].get(r.exit, np.nan)
            ok = np.isfinite([oa, ob, fa, fb]).all() and not r.stopped
            g2.append(ob / oa * fb / fa - 1 if ok else np.nan)
        T["gross_off"] = g2
        T["gross"] = T.gross_off.where(T.gross_off.notna() & (T.gross_off.abs() < 0.4), T.gross_bar)
    T["net"] = T.gross - T.bench - T.cost
    T["nraw"] = T.gross - T.cost
    T["c_all"] = T.gross.notna()
    T["c_press_hi"] = T.c_all & (T.pressure > T.press_med)
    T["c_press_lo"] = T.c_all & (T.pressure <= T.press_med)
    T["c_fell"] = T.c_all & (T.pre < 0)
    T["c_rose"] = T.c_all & (T.pre >= 0)
    return T


def stats(x, clusters):
    """n, mean, median, plain t, t with standard errors clustered by `clusters` (reconstitution date), win rate."""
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
                t_cl=m / se if se > 0 and G >= 2 else np.nan, win=float((x > 0).mean()))


def book(d, years, order="pressure"):
    """$10,000 book: per reconstitution at most MAX_POS positions of $2,000 in whole shares; when more funds meet
    the rule, those with the highest pressure ratio (order='alpha': alphabetical). Dollars a year net of costs and
    the same minus the benchmark; trades taken and skipped; dollars per reconstitution."""
    pnl, pnl_x, taken, skipped, per = 0.0, 0.0, 0, 0, {}
    for rc, g in d.groupby("recon"):
        g = g.sort_values("pressure", ascending=False, na_position="last") if order == "pressure" else g.sort_values("ticker")
        a = b = 0.0
        for i, r in enumerate(g.itertuples()):
            sh = np.floor(PER_NAME / r.px_entry) if np.isfinite(r.px_entry) and r.px_entry > 0 else 0
            if i >= MAX_POS or sh < 1:
                skipped += 1
                continue
            a += sh * r.px_entry * r.nraw
            b += sh * r.px_entry * r.net
            taken += 1
        per[rc] = (a, b)
        pnl, pnl_x = pnl + a, pnl_x + b
    return dict(usd_yr=pnl / years, usd_x_yr=pnl_x / years, taken=taken, skipped=skipped), per


def _years(period):
    a, b = CHOICE if period == "choice" else CONFIRM
    return (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25


def summarize(d, years, order="pressure"):
    """Statistics of one set of trades (all funds meeting a rule) and the book built from them."""
    d = d[d.net.notna()]
    if len(d) == 0:
        return dict(n=0)
    s = stats(d.net, d.recon)
    by = d.groupby("recon").net.mean()
    bk, _ = book(d, years, order)
    return dict(n=s["n"], dates=len(by), gross_mean=d.gross.mean(), bench_mean=d.bench.mean(), cost=d.cost.mean(),
                net_mean=s["mean"], net_median=s["median"], t=s["t"], t_cl=s["t_cl"], win=s["win"],
                dates_pos=int((by > 0).sum()), usd_yr=bk["usd_yr"], usd_x_yr=bk["usd_x_yr"], taken=bk["taken"],
                skipped=bk["skipped"], net_vs_yyy=(d.gross - d.bench_yyy - d.cost).mean(),
                t_cl_yyy=stats(d.gross - d.bench_yyy - d.cost, d.recon)["t_cl"],
                net_vs_type=(d.gross - d.bench_type - d.cost).mean(),
                t_cl_type=stats(d.gross - d.bench_type - d.cost, d.recon)["t_cl"])


def passes(r, n_dates, need):
    return bool(r["t_cl"] > 2 and r["dates_pos"] >= need and r["usd_yr"] >= 200 and r["usd_x_yr"] >= 200)


# ------------------------------------------------------------------ price and volume path around the reconstitution
def path(periods):
    """Daily return minus the kept funds' average, days -15..+30 (day 0 = first day absent for removed funds, first
    day present for added funds), and share volume relative to the fund's median volume of days -60..-16."""
    P = panel()
    days = P["days"]
    rcs = {pd.Timestamp(rc["E"]): rc for rc in recons()}
    rr = P["pa"].pct_change(fill_method=None)
    rr = rr.where(rr.abs() < 0.4)
    rows = []
    for side in ["del", "add"]:
        for r in load_events(side=side).itertuples():
            if r.period not in periods:
                continue
            K = [t for t in rcs[r.recon]["kept"] if t in rr.columns]
            i0 = days.searchsorted(r.day0)
            base = P["v"][r.ticker].iloc[i0 - 60: i0 - 15].median()
            for tau in range(-15, 31):
                i = i0 + tau
                if i >= len(days):
                    break
                rows.append(dict(side=side, period=r.period, recon=r.recon, ticker=r.ticker, tau=tau,
                                 ar=rr[r.ticker].iloc[i] - rr[K].iloc[i].mean(),
                                 relvol=P["v"][r.ticker].iloc[i] / base if base and base > 0 else np.nan))
    D = pd.DataFrame(rows)
    out = []
    for (side, per), g in D.groupby(["side", "period"]):
        car = 0.0
        for tau, h in g.groupby("tau"):
            s = stats(h.ar, h.recon)
            car += s["mean"]
            out.append(dict(side=side, period={"choice": "2016-2021", "confirm": "2022-2026"}[per], tau=tau, n=s["n"],
                            ar_bp=1e4 * s["mean"], car_bp=1e4 * car, ar_t_cl=s["t_cl"],
                            relvol_median=h.relvol.median(), relvol_mean=h.relvol.mean()))
    return pd.DataFrame(out)


def cmd_path(which="choice"):
    T = path(["choice"] if which == "choice" else ["choice", "confirm"])
    T.to_csv(os.path.join(RES, "study225_path.csv"), index=False)
    for (side, per), g in T.groupby(["side", "period"]):
        print(side, per)
        print(g[["tau", "n", "ar_bp", "car_bp", "ar_t_cl", "relvol_median", "relvol_mean"]].round(2).to_string(index=False))


# ------------------------------------------------------------------ additions leg (fixed offsets, no choice)
def adds_trades(period):
    """Added funds: entry at the close 5 and 3 trading days before the first day in the index (A), exit at the close
    of A-1 ('pre') and at the close of the last transition day L ('last'; the same day when the change takes one
    day). Cost: the reconstitution's median half-spread of the removed-fund sample."""
    P = panel()
    days = P["days"]
    ev = load_events(period, side="add")
    kept = {pd.Timestamp(rc["E"]): [t for t in rc["kept"] if t in P["pa"].columns] for rc in recons()}
    sp = pd.read_parquet(cpath("spread.parquet")) if os.path.exists(cpath("spread.parquet")) else pd.DataFrame(columns=["day", "hs_bp"])
    hs_day, hs_med = sp.groupby("day").hs_bp.median().to_dict(), half_spreads()[1]
    rows = []
    for r in ev.itertuples():
        x, iA, iL = P["pa"][r.ticker], days.searchsorted(r.day0), days.searchsorted(r.recon) - 1
        hs = hs_day.get(str(days[iL].date()), hs_med)
        hs = hs if np.isfinite(hs) else hs_med
        cost = 2 * (COST_FIXED_BP + COST_HS_MULT * hs) / 1e4
        for off in (5, 3):
            for ex, ix in (("pre", iA - 1), ("last", iL)):
                a, b = days[iA - off], days[ix]
                g = _ret(x, a, b)
                rows.append(dict(recon=r.recon, ticker=r.ticker, off=off, exit_kind=ex, entry=a, exit=b,
                                 px_entry=P["pr"][r.ticker].get(a, np.nan), gross=g if abs(g) < 0.4 else np.nan,
                                 bench=_bench_kept(P, kept[r.recon], a, b)[0], bench_yyy=_ret(P["yyy"], a, b),
                                 bench_type=_bench_type(P, r.ticker, a, b), cost=cost, pressure=r.pressure,
                                 three_day=r.three_day))
    T = pd.DataFrame(rows)
    T["net"] = T.gross - T.bench - T.cost
    T["nraw"] = T.gross - T.cost
    return T


def adds_table(period):
    T = adds_trades(period)
    out = []
    for (off, ex), g in T.groupby(["off", "exit_kind"]):
        out.append(dict(table="additions", period=period, entry=f"close of A-{off}",
                        exit="close of A-1" if ex == "pre" else "close of last transition day",
                        **summarize(g, _years(period), order="alpha")))
    return pd.DataFrame(out), T


# ------------------------------------------------------------------ choice, freeze, confirmation
MAIN_COLS = ["k", "H", "cond", "n", "dates", "gross_mean", "bench_mean", "cost", "net_mean", "net_median", "t", "t_cl",
             "win", "dates_pos", "usd_yr", "usd_x_yr", "taken", "skipped", "net_vs_yyy", "t_cl_yyy", "net_vs_type",
             "t_cl_type"]


def fmt(T, cols):
    T = T[[c for c in cols if c in T.columns]].copy()
    for c in T.columns:
        if c in ("gross_mean", "bench_mean", "cost", "net_mean", "net_median", "net_vs_yyy", "net_vs_type"):
            T[c] = (100 * T[c]).round(2)
        elif T[c].dtype == float:
            T[c] = T[c].round(2)
    return T.to_string(index=False)


def grid(T, years):
    rows = []
    for k in KS:
        for H in HS:
            for c in CONDS_ELIGIBLE + CONDS_REPORT:
                d = T[(T.k == k) & (T.H == H) & T["c_" + c]]
                rows.append(dict(k=k, H=H, cond=c, eligible=c in CONDS_ELIGIBLE, **summarize(d, years)))
    return pd.DataFrame(rows)


def cmd_choice():
    """Choice period only (reconstitutions 2016-07 .. 2021-07): the 27 eligible settings and the complements, bar
    closes; the additions leg at its fixed offsets; the price and volume path. Nothing from 2022 on is computed."""
    T = trades("choice")
    G = grid(T, _years("choice"))
    G.insert(0, "table", "grid")
    Aa, _ = adds_table("choice")
    by = T[T.c_all].groupby(["k", "H", "recon"]).net.agg(["size", "mean"]).reset_index()
    by = by.rename(columns={"size": "n", "mean": "net_mean"}).assign(table="by_date", cond="all")
    pd.concat([G, by, Aa], ignore_index=True).to_csv(os.path.join(RES, "study225_choice.csv"), index=False)
    print("choice period, removed funds, net excess over the kept funds (percent), bar closes")
    print(fmt(G, MAIN_COLS + ["eligible"]))
    print("per reconstitution date, all removed funds (mean net excess, percent):")
    print((100 * by.pivot_table(index="recon", columns=["k", "H"], values="net_mean")).round(2).to_string())
    print("additions, choice period:")
    print(fmt(Aa, ["entry", "exit"] + MAIN_COLS[3:]))
    cmd_path("choice")


def cmd_freeze():
    """Mechanical choice: among the eligible settings with at least MIN_N trades on at least MIN_DATES of the 6
    choice reconstitutions, the highest clustered t of the net excess over the kept funds. Ties: the later entry
    (k = 0 first), then the shorter hold."""
    G = pd.read_csv(os.path.join(RES, "study225_choice.csv"))
    G = G[G.table == "grid"]
    ok = G[G.eligible.astype(bool) & (G.n >= MIN_N) & (G.dates >= MIN_DATES)].sort_values(["t_cl", "k", "H"], ascending=[False, True, True])
    best = ok.iloc[0]
    n_pass = int(sum(passes(r, 6, 5) for _, r in ok.iterrows()))
    fr = dict(
        study=225, frozen_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        k=int(best.k), H=int(best.H), cond=str(best.cond),
        entry="close of L - k, L = the last trading day on which the removed fund is still in the index's published "
              "member list (the day before its first day absent); closing-auction order",
        exit="close H trading days after the entry; last close if the fund has stopped trading",
        cond_definitions=dict(
            all="every removed fund",
            press_hi="pressure ratio above the median of the funds removed at the same reconstitution (pressure = "
                     "shares YYY held on its last report date x raw close of L-3 / median daily dollar volume of the "
                     "20 days ending L-3)",
            fell="fund total return minus the kept funds' average, close of L-5 to the close of the day before the "
                 "entry, below zero"),
        benchmark="equal-weight total return (Alpaca adjustment=all) of the funds that are in the index before and "
                  "after the reconstitution, over the same days; secondary: YYY, average of all closed-end funds of "
                  "the same type (taxable / municipal)",
        cost_per_side_bp="1.3 + 0.1 x quoted half-spread (median of SIP quotes 15:50-15:59 on day L; sample median if "
                         "no quotes) + 2.5",
        scoring_prices="the frozen setting is scored with the primary exchange's closing-cross price of the removed "
                       "fund on the entry and exit day, times the dividend factor of the total-return bars; bar "
                       "closes where a closing cross is missing (the choice grid used bar closes); the benchmark "
                       "uses bar closes",
        book="$10,000, $2,000 a position in whole shares, at most 5 per reconstitution, highest pressure ratio first",
        choice_period=list(CHOICE), confirm_period=list(CONFIRM),
        selection_rule=f"highest clustered t of the net excess among k in {KS} x H in {HS} x {CONDS_ELIGIBLE} with "
                       f"n >= {MIN_N} and trades on >= {MIN_DATES} of 6 dates; ties: smaller k, then shorter H",
        settings_tried=int(G.eligible.astype(bool).sum()), settings_eligible=int(len(ok)),
        settings_passing_choice=n_pass, chosen_passes_choice=passes(best, 6, 5),
        choice_pass_definition="t_cl > 2, mean net excess positive on at least 5 of 6 dates, both dollar figures >= $200 a year",
        choice_stats={c: (float(best[c]) if c not in ("cond",) else str(best[c])) for c in MAIN_COLS if c in best.index and c != "cond"},
        secondary_not_for_verdict="the same hold and rule with the entry at the close of L (k = 0): every "
                                  "reconstitution from 2021-07 changes the list in one day, so L - 2 is two days "
                                  "before the index sells, while in 5 of the 6 choice dates L - 2 was the first of "
                                  "three selling days. Reported next to the frozen setting; it cannot change the "
                                  "verdict. The full grid of the confirmation period is written as a description only.",
        additions="not chosen: entry at the close 5 and 3 trading days before the first day in the index, exit at "
                  "the close of the day before it (and of the last transition day); reported, no pass rule",
        pass_rule=PASS_RULE,
        events_sha256=hashlib.sha256(open(os.path.join(RES, "study225_events.csv"), "rb").read()).hexdigest(),
        data_end=str(panel()["days"][-1].date()))
    json.dump(fr, open(FROZEN, "w"), indent=1)
    print(json.dumps(fr, indent=1))


def _frozen_tables(fr, period):
    years = _years(period)
    T = trades(period, ks=[fr["k"]], hs_=[fr["H"]], use_official=True)
    d = T[T["c_" + fr["cond"]]]
    rows = [dict(table="frozen", period=period, split=fr["cond"], **summarize(d, years))]
    Tb = T.assign(gross=T.gross_bar)
    Tb["net"], Tb["nraw"] = Tb.gross - Tb.bench - Tb.cost, Tb.gross - Tb.cost
    rows.append(dict(table="frozen_bar_closes", period=period, split=fr["cond"], **summarize(Tb[Tb["c_" + fr["cond"]]], years)))
    for c in CONDS_ELIGIBLE + CONDS_REPORT:
        rows.append(dict(table="split_cond", period=period, split=c, **summarize(T[T["c_" + c]], years)))
    for nm, m in [("reason_liquidity", T.reason == "liquidity"), ("reason_corporate", T.reason == "corporate"),
                  ("reason_not_identified", T.reason == "not_identified"),
                  ("beat_kept_6m_before", T.r6m_excess > 0), ("lagged_kept_6m_before", T.r6m_excess <= 0),
                  ("three_day_transition", T.three_day), ("one_day_change", ~T.three_day),
                  ("muni", T.muni), ("taxable", ~T.muni)]:
        rows.append(dict(table="split_other", period=period, split=nm, **summarize(T[m & T.c_all], years)))
    T0 = trades(period, ks=[0], hs_=[fr["H"]], use_official=True)
    rows.append(dict(table="secondary_entry_at_L", period=period, split=fr["cond"], **summarize(T0[T0["c_" + fr["cond"]]], years)))
    by0 = T0[T0["c_" + fr["cond"]]].groupby("recon").net.mean()
    _, per = book(d[d.net.notna()], years)
    by = d.groupby("recon").agg(n_rule=("net", "count"), gross=("gross", "mean"), bench=("bench", "mean"),
                                net=("net", "mean"), net_vs_yyy=("gross", lambda s: np.nan)).reset_index()
    by["net_vs_yyy"] = d.assign(z=d.gross - d.bench_yyy - d.cost).groupby("recon").z.mean().values
    by["n_removed"] = by.recon.map(T.groupby("recon").size())
    by["net_all_removed"] = by.recon.map(T[T.c_all].groupby("recon").net.mean())
    by["book_usd"] = by.recon.map({k: v[0] for k, v in per.items()})
    by["book_usd_excess"] = by.recon.map({k: v[1] for k, v in per.items()})
    by["net_secondary_entry_at_L"] = by.recon.map(by0)
    by.insert(0, "leg", "removed")
    by.insert(1, "period", period)
    n_off = int(T.gross_off.notna().sum())
    print(period, "trades priced at the closing cross:", n_off, "of", len(T), "; mean (closing cross - bar close) return, bp:",
          round(1e4 * (T.gross_off - T.gross_bar).mean(), 2))
    return pd.DataFrame(rows), by, T


def cmd_confirm():
    """Scores the frozen setting once on reconstitutions 2022-01 .. 2026-07 (and rescoring the choice period with
    closing-cross prices), the additions leg and the path for both periods. Refuses to run twice."""
    out = os.path.join(RES, "study225_confirm.csv")
    if os.path.exists(out):
        sys.exit("results/study225_confirm.csv exists: the confirmation has been scored")
    fr = json.load(open(FROZEN))
    sha = hashlib.sha256(open(os.path.join(RES, "study225_events.csv"), "rb").read()).hexdigest()
    assert sha == fr["events_sha256"], "events file changed after the freeze"
    cmd_spread("confirm")
    tabs, bys = [], []
    for period in ["choice", "confirm"]:
        R, by, T = _frozen_tables(fr, period)
        Aa, At = adds_table(period)
        tabs += [R, Aa.assign(split=Aa.entry + " -> " + Aa.exit)]
        a5 = At[(At.off == 5) & (At.exit_kind == "pre")]
        _, per = book(a5[a5.net.notna()], _years(period), order="alpha")
        ab = a5.groupby("recon").agg(n_rule=("net", "count"), gross=("gross", "mean"), bench=("bench", "mean"), net=("net", "mean")).reset_index()
        ab["book_usd"] = ab.recon.map({k: v[0] for k, v in per.items()})
        ab["book_usd_excess"] = ab.recon.map({k: v[1] for k, v in per.items()})
        ab.insert(0, "leg", "added, close of A-5 to close of A-1")
        ab.insert(1, "period", period)
        bys += [by, ab]
        if period == "confirm":
            G = grid(trades("confirm"), _years("confirm"))
            tabs.append(G.assign(table="grid_description_only", period="confirm", split=G.cond))
            T.drop(columns=[c for c in T.columns if c.startswith("c_")]).to_csv(cpath("confirm_trades.csv"), index=False)
    C = pd.concat(tabs, ignore_index=True)
    main = C[(C.table == "frozen") & (C.period == "confirm")].iloc[0]
    ok = dict(t_clustered=bool(main.t_cl > 2), dates_positive=bool(main.dates_pos >= 8),
              usd=bool(main.usd_yr >= 200 and main.usd_x_yr >= 200))
    C["verdict"] = ""
    C.loc[(C.table == "frozen") & (C.period == "confirm"), "verdict"] = "PASS" if all(ok.values()) else "REJECT " + json.dumps(ok)
    C.to_csv(out, index=False)
    B = pd.concat(bys, ignore_index=True)
    B.to_csv(os.path.join(RES, "study225_by_event.csv"), index=False)
    cols = ["table", "period", "split", "k", "H"] + MAIN_COLS[3:]
    print(fmt(C, cols))
    print(B.assign(gross=100 * B.gross, bench=100 * B.bench, net=100 * B.net, net_vs_yyy=100 * B.net_vs_yyy,
                   net_all_removed=100 * B.net_all_removed, net_secondary_entry_at_L=100 * B.net_secondary_entry_at_L).round(2).to_string(index=False))
    print("frozen:", fr["k"], fr["H"], fr["cond"], "| confirmation checks:", ok, "| verdict:", "PASS" if all(ok.values()) else "REJECT")
    cmd_path("all")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = globals().get("cmd_" + cmd)
    if fn is None:
        sys.exit("usage: python src/study225_yyy_deletions.py members | holdings | fetch | events | spread | path | "
                 "choice | freeze | confirm")
    fn(*sys.argv[2:])
