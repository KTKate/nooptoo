"""Study 215: insider purchases filed after the close: buy the next opening auction, sell that day's close.

Question
  Study 75 (filings 2020-01..2026-03, 62 variants) found that after an open-market insider purchase is filed on
  Form 4 after 16:00 the stock gains about +23 bp over the universe in the next day session, +37 / +29 bp for
  purchases above $250k (2020-23 / 2024-26). It was marked Candidate and never retested on unseen data. Does ONE
  fixed rule hold on filings study 75 never saw: (a) 2016-01..2019-12 and (b) 2026-04..latest?

Fixed rule (no parameter search; nothing below was tuned on the fresh periods)
  * Form 4 or 4/A, non-derivative transaction code P, acquired, shares > 0, price > 0 (amendment duplicates of the
    same owner / ticker / date / shares / price dropped, first filing kept; single rows above $2bn dropped as in
    study 75).
  * Purchase value (shares x price summed over the filing's P rows) above $250,000.
  * Accepted by EDGAR after 16:00 ET of a trading day (or on a non-trading day) and before 09:00 ET of the next
    trading day T. One trade per ticker and day T (value = sum of the qualifying filings).
  * Stock: raw close of T-1 above $5 and 20-day median dollar volume through T-1 above $5M.
  * Buy in the opening auction of T, sell in the closing auction of T. At most 5 names a day, largest value first.
  * Cost per side: 1.3 + 0.1 x half-spread (core.half_spread_model at "15:45") + 2.5 bp.
  * Excess = stock open-to-close return minus the equal-weight open-to-close return of every stock passing the same
    price and volume filter that day.
  Pass rule: 2016-19 net excess per trade above 10 bp with t above 2 (standard errors clustered by day) AND a
  positive net mean in the 2026 period.

Data (caches in data/local/insider/, nothing is written outside that folder and results/)
  f345    SEC insider transaction data sets 2016q1..2026q3 (2026q2+ under /files/datastandardsinnovation/...).
  q4      Filings after 2026-09-30 are in no data set yet: every Form 4 and 4/A in EDGAR full-index 2026 QTR4
          (form.idx) whose filer list includes an issuer with a liquid ticker is fetched (.txt submission) and its
          XML parsed; the SGML header gives the acceptance time.
  accept  Acceptance timestamps: data.sec.gov/submissions/CIK*.json of each issuer incl. the older pages (study 75's
          method; acceptanceDateTime is UTC, checked against the SGML header of a filing), joined by accession.
          Filings not found there: SGML header of the filing itself.
  bars    Alpaca daily bars, adjustment=raw, asof="-" (symbol as it traded on the day, so delisted and renamed names
          are included), for every ticker that appears as an issuer in the SEC data of the period, plus SPY and IWM.
          The benchmark universe is therefore nearly free of survivorship bias.
  cross   Official opening cross ('O' print of the primary exchange, SIP trades) for every event of the fresh
          periods and the official closing cross ('6' print) for a sample; the daily bar open is the first trade.
  SEC requests use the User-Agent "nooptoo research incarnadins@gmail.com" (sec.gov only) through a file-locked
  limiter (default 5 requests a second, never above 8). Alpaca requests go through alpaca_data.RL.

Design
  1. Pipeline check on 2020-23 (study 75's design period): (i) study 75's own definition (one event per ticker and
     entry open, all filing times, summed value > $250k, tickers of the Yahoo panel) against its +36.6 bp, n 3,767;
     (ii) the fixed rule on 2020-23.
  2. Fresh periods (a) and (b): per trade gross and net, raw and excess, t clustered by day, by year, trades a year,
     share of days with a trade, dollars a year on $10,000 ($2,000 a name, whole shares).
  3. Opening cross against first trade, closing cross against bar close.
  4. Context only (not fresh, bar open): the same rule on 2024-01..2026-03, which study 75 had seen.

Output
  results/study215_summary.csv        one row per period / price source / return definition
  results/study215_by_year.csv        the fixed rule by calendar year
  results/study215_trades.csv         every event of the fixed rule (fresh periods and 2020-23)
  results/study215_cross_check.csv    cross vs first trade / bar open, by period and overnight gap sign
  results/study215_repro.csv          pipeline check against study 75
  results/study215_coverage.csv       filings, timestamps and price coverage by year

Results (run 2026-12-20, prices to 2026-12-18)
  Pipeline check 2020-23: study 75's own definition on survivor tickers +39.1 bp (n 3,843) against its published
    +36.6 bp (n 3,767); the fixed rule +33.1 bp before the cap, +32.3 bp (t 5.0) with at most 5 a day. Reproduced.
    Acceptance times agree to the second with the filing headers (21 filings, 2016-2026).
  Opening cross against the daily bar open (first trade): found for 4,248 of 4,255 events. 2016-19 the bar open is
    2.6 bp BELOW the cross on average (t -6.4; equal in 80%, -5.0 bp for gaps above +2%); 2026 +0.8 bp above (not
    significant; -1.4 bp for gaps above +2%). The first trade is not above the cross here. Using crosses lowers
    the 2016-19 gross by 2.8 bp and raises 2026 by 1.1 bp. Bar close equals the closing cross in 98% of a sample.
  2016-19 (2,812 trades, 838 tickers, 704 a year, a trade on 89% of days): gross excess +37.7 bp (t 8.3), cost
    9.2 bp, net excess +28.5 bp (t 6.3; winsorized +27.3, median +10.4, hit 52%), net raw +30.4 bp.
    By year net excess: 2016 +29.6 (t 3.0), 2017 +32.2 (3.7), 2018 +14.6 (1.8), 2019 +40.6 (4.2).
    $10,000 account: +$4,236 a year.
  2026-04-01..12-18 (648 trades, 325 tickers, 897 a year, a trade on 96% of days): gross excess +8.7 bp (t 0.7),
    cost 9.2 bp, net excess -0.5 bp (t -0.04, standard error 12.4 bp), net raw -9.2 bp. By quarter net excess:
    Q2 -3.9, Q3 +4.3, Q4 -1.9. $10,000 account: -$1,744 a year.
  Context (not fresh, bar open): 2020 +36.0, 2021 +32.2, 2022 +20.2, 2023 +3.4, 2024 +13.1, 2025 +18.5,
    2026Q1 +13.7 bp net excess; 2023-01..2026-12 pooled +9.1 bp (t 1.5). The overnight jump before the entry grew
    from +77 bp (2016-19) to +150 bp (2020-23) and +185 bp (2024-26): the reaction has moved into the gap.
  Verdict: Reject. 2016-19 passes easily, but the 2026 net mean is not positive, so the pre-set rule fails; the
    edge has shrunk since 2023 to about a third of its old size and is not distinguishable from zero.
  Notes: Alpaca has no bars before 2016-01-04, so the liquidity filter starts on 2016-01-19. Q4 2026 covers only
    issuers with a liquid ticker in the 2024q1-2026q3 data sets (24,389 of 31,067 filings fetched). Buying at the open
    and selling at the close every day needs a cash account (the pattern-day-trader rule blocks it in a margin
    account below $25,000). No orders are placed by this script.

    python src/study215_insider_open_close.py f345 | bars | q4 | accept | cross | run
"""
import io
import os
import re
import sys
import time
import zipfile
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

os.environ.setdefault("OMP_NUM_THREADS", "2")
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
CACHE = os.path.join(ROOT, "data", "local", "insider")
RES = os.path.join(ROOT, "results")
UA = {"User-Agent": "nooptoo research incarnadins@gmail.com"}      # owner's approved SEC contact (sec.gov only)
URL_OLD = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"
URL_NEW = "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/{q}_form345.zip"
QUARTERS = [f"{y}q{k}" for y in range(2016, 2027) for k in range(1, 5) if f"{y}q{k}" <= "2026q3"]
PERIODS = {"a": ("2016-01-01", "2019-12-31"), "r": ("2020-01-01", "2023-12-31"), "c": ("2024-01-01", "2026-03-31"),
           "b": ("2026-04-01", "2026-12-31")}
PNAME = {"a": "2016-19 (fresh)", "r": "2020-23 (study 75 design period)",
         "c": "2024-01..2026-03 (seen by study 75, context only)", "b": "2026-04.. (fresh)"}
BARS = {"a": ("2015-11-01", "2020-01-04"), "r": ("2019-11-01", "2024-01-04"), "c": ("2023-11-01", "2026-04-04"),
        "b": ("2026-02-01", "2026-12-31")}
MIN_VALUE, MIN_PX, MIN_ADV, MAX_NAMES, PER_NAME = 2.5e5, 5.0, 5e6, 5, 2000.0
TICK_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")
CEO_RE = re.compile(r"\bCEO\b|\bCFO\b|chief\s+exec|chief\s+financ|principal\s+exec|principal\s+financ|"
                    r"\bC\.E\.O\b|\bC\.F\.O\b", re.I)


def cpath(*a):
    p = os.path.join(CACHE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ------------------------------------------------------------------ SEC access (shared limiter across processes)
def _sec_wait():
    """One global slot per request for every process of this study (file lock). Gap in seconds is read from
    data/local/insider/.sec_gap when present (so it can be changed while a fetch runs), never below 0.125."""
    import fcntl
    try:
        gap = max(0.125, float(open(cpath(".sec_gap")).read().strip()))
    except (OSError, ValueError):
        gap = 0.2
    with open(cpath(".sec_ratelimit"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        txt = f.read().strip()
        t = max(time.time(), float(txt) if txt else 0.0)
        f.seek(0)
        f.truncate()
        f.write(repr(t + gap))
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)
    time.sleep(max(0.0, t - time.time()))


_tls = threading.local()


def sec_get(url, timeout=120, cap=None):
    assert url.split("/")[2].endswith("sec.gov")                    # the contact address goes to sec.gov only
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
        _tls.s.headers.update(UA)
    for k in range(5):
        _sec_wait()
        try:
            r = _tls.s.get(url, timeout=timeout, stream=cap is not None)
            if cap is not None and r.status_code == 200:
                r._content = r.raw.read(cap, decode_content=True)
                r.close()
        except requests.RequestException as e:
            print("err", url, repr(e)[:120], flush=True)
            time.sleep(2 + 3 * k)
            continue
        if r.status_code in (429, 503):
            time.sleep(10 + 20 * k)
            continue
        return r
    return None


def norm_ticker(s):
    s = s.astype("string").str.upper().str.strip()
    s = s.str.replace(r"^(NYSE|NASDAQ|NASD|AMEX|NYSEMKT|NYSE MKT|NYSE AMERICAN)\s*[:\-]\s*", "", regex=True)
    s = s.str.replace(r"[\-/ ]", ".", regex=True)
    return s.where(s.str.match(TICK_RE.pattern).fillna(False))


# ------------------------------------------------------------------ fetch: SEC quarterly data sets
def fetch_quarter(q):
    fn, ft = cpath("f345", f"{q}.parquet"), cpath("f345", f"{q}_tickers.parquet")
    if os.path.exists(fn) and os.path.exists(ft):
        return
    r = sec_get((URL_NEW if q >= "2026q2" else URL_OLD).format(q=q), timeout=900)
    if r is None or r.status_code != 200:
        print(q, "http", None if r is None else r.status_code, flush=True)
        return
    z = zipfile.ZipFile(io.BytesIO(r.content))

    def rd(f, cols):
        return pd.read_csv(z.open(f), sep="\t", usecols=lambda c: c in cols, dtype=str, on_bad_lines="skip", quoting=3)

    sub = rd("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"])
    tk = sub.assign(ticker=norm_ticker(sub.ISSUERTRADINGSYMBOL)).dropna(subset=["ticker"])
    tk = tk.groupby(["ISSUERCIK", "ticker"]).size().rename("n").reset_index().rename(columns={"ISSUERCIK": "issuer"})
    tk["q"] = q
    sub = sub[sub.DOCUMENT_TYPE.isin(["4", "4/A"])]
    tr = rd("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                   "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
    tr = tr[tr.TRANS_CODE == "P"]
    ow = rd("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
    ow = ow.drop_duplicates("ACCESSION_NUMBER")
    d = tr.merge(sub, on="ACCESSION_NUMBER").merge(ow, on="ACCESSION_NUMBER", how="left")
    out = pd.DataFrame({
        "acc": d.ACCESSION_NUMBER, "form": d.DOCUMENT_TYPE,
        "filed": pd.to_datetime(d.FILING_DATE, format="%d-%b-%Y", errors="coerce"),
        "tdate": pd.to_datetime(d.TRANS_DATE, format="%d-%b-%Y", errors="coerce"),
        "ticker": norm_ticker(d.ISSUERTRADINGSYMBOL), "issuer": d.ISSUERCIK,
        "ad": d.TRANS_ACQUIRED_DISP_CD, "shares": pd.to_numeric(d.TRANS_SHARES, errors="coerce"),
        "price": pd.to_numeric(d.TRANS_PRICEPERSHARE, errors="coerce"),
        "owner": d.RPTOWNERCIK, "role": d.RPTOWNER_RELATIONSHIP, "title": d.RPTOWNER_TITLE})
    out.to_parquet(fn, index=False)
    tk.to_parquet(ft, index=False)
    print(q, "P rows", len(out), "issuer tickers", len(tk), "filed", out.filed.min(), out.filed.max(), flush=True)


def load_f345():
    d = pd.concat([pd.read_parquet(cpath("f345", f"{q}.parquet")) for q in QUARTERS], ignore_index=True)
    d["accepted_hdr"] = pd.NaT
    fq = cpath("q4", "ptrans.parquet")
    if os.path.exists(fq):
        x = pd.read_parquet(fq)
        x = x[x.filed > d.filed.max()]
        d = pd.concat([d, x[d.columns]], ignore_index=True)
    return d.dropna(subset=["filed", "ticker"])


def period_tickers(p):
    a, b = BARS[p]
    qa = f"{pd.Timestamp(a).year}q{(pd.Timestamp(a).month - 1) // 3 + 1}"
    qb = f"{pd.Timestamp(b).year}q{(pd.Timestamp(b).month - 1) // 3 + 1}"
    if p == "b":
        qa = "2025q3"
    t = pd.concat([pd.read_parquet(cpath("f345", f"{q}_tickers.parquet")) for q in QUARTERS if qa <= q <= qb])
    out = set(t.ticker)
    fq = cpath("q4", "issuers.parquet")
    if p == "b" and os.path.exists(fq):
        out |= set(pd.read_parquet(fq).ticker.dropna())
    return sorted(out | {"SPY", "IWM"})


# ------------------------------------------------------------------ fetch: Alpaca daily bars (raw)
def fetch_bars(p):
    import alpaca_data as A
    fn = cpath("bars", f"d1raw_{p}.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else None
    done = set(pd.read_parquet(cpath("bars", f"done_{p}.parquet")).ticker) if os.path.exists(cpath("bars", f"done_{p}.parquet")) else set()
    tick = [t for t in period_tickers(p) if t not in done]
    a, b = BARS[p]
    b = min(pd.Timestamp(b), pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(minutes=20))
    print("bars", p, "tickers to fetch", len(tick), flush=True)
    if not tick:
        return

    def one(g):
        prm = dict(symbols=",".join(g), timeframe="1Day", start=a + "T00:00:00Z", end=b.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   limit=10000, adjustment="raw", feed="sip", sort="asc", asof="-")
        rows = []
        while True:
            try:
                j = A.get("bars", prm)
            except RuntimeError as e:
                print("bars err", g[:3], str(e)[:150], flush=True)
                return None
            for s, bl in (j.get("bars") or {}).items():
                rows.extend((s, x["t"][:10], x["o"], x["c"], x["v"]) for x in bl)
            if not j.get("next_page_token"):
                break
            prm["page_token"] = j["next_page_token"]
        return pd.DataFrame(rows, columns=["ticker", "date", "o", "c", "v"])

    groups = [tick[i:i + 100] for i in range(0, len(tick), 100)]
    parts = [] if have is None else [have]
    for i in range(0, len(groups), 8):
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(one, groups[i:i + 8]))
        for g, x in zip(groups[i:i + 8], res):
            if x is None:                                           # a bad symbol in the batch: one by one
                for s in g:
                    y = one([s])
                    if y is not None and len(y):
                        parts.append(y)
            elif len(x):
                parts.append(x)
            done |= set(g)
        d = pd.concat(parts, ignore_index=True)
        d["date"] = pd.to_datetime(d.date)
        parts = [d]
        d.to_parquet(fn, index=False)
        pd.DataFrame({"ticker": sorted(done)}).to_parquet(cpath("bars", f"done_{p}.parquet"), index=False)
        print("bars", p, min(i + 8, len(groups)), "/", len(groups), "rows", len(d), flush=True)


_PAN = {}


def panels(p):
    """Wide raw panels for period p: O, C (as traded), DV; trading days; universe flag and the universe's
    equal-weight open-to-close return."""
    if p in _PAN:
        return _PAN[p]
    d = pd.read_parquet(cpath("bars", f"d1raw_{p}.parquet"))
    d = d[(d.o > 0) & (d.c > 0)].drop_duplicates(["date", "ticker"])
    days = pd.DatetimeIndex(sorted(d.date[d.ticker == "SPY"].unique()))
    d = d[d.date.isin(days)]
    O = d.pivot(index="date", columns="ticker", values="o").reindex(days)
    C = d.pivot(index="date", columns="ticker", values="c").reindex(days)
    V = d.pivot(index="date", columns="ticker", values="v").reindex(days)
    DV = C * V
    adv = DV.rolling(20, min_periods=10).median().shift(1)          # known at the prior close
    pxl = C.shift(1)
    lr = np.log(C / C.shift(1))
    lr = lr.where(lr.abs() < 0.5)                                    # raw prices: drop split days from the vol
    vol = lr.rolling(20, min_periods=10).std().shift(1)
    etf = [c for c in ("SPY", "IWM") if c in C.columns]
    U = (pxl > MIN_PX) & (adv > MIN_ADV) & O.notna() & C.notna()
    U[etf] = False
    oc = (C / O - 1)
    bench = oc.where(U).mean(axis=1)
    out = dict(days=days, cols=pd.Index(C.columns), O=O.values, C=C.values, ADV=adv.values, PXL=pxl.values,
               VOL=vol.values, U=U.values, bench=bench.values, nuniv=U.sum(axis=1).values,
               iwm=oc["IWM"].values if "IWM" in oc else None, spy=oc["SPY"].values if "SPY" in oc else None)
    _PAN[p] = out
    return out


# ------------------------------------------------------------------ fetch: 2026 Q4 filings from EDGAR
def q4_list():
    fn = cpath("form_2026q4.idx")
    if not os.path.exists(fn) or time.time() - os.path.getmtime(fn) > 86400:
        r = sec_get("https://www.sec.gov/Archives/edgar/full-index/2026/QTR4/form.idx", timeout=300)
        open(fn, "wb").write(r.content)
    rows = []
    for line in open(fn, encoding="latin-1"):
        if line.startswith("4  ") or line.startswith("4/A "):
            m = re.search(r"\s(\d+)\s+(\d{4}-\d{2}-\d{2})\s+(edgar/data/\d+/(\S+)\.txt)\s*$", line)
            if m:
                rows.append((m.group(4), int(m.group(1)), m.group(2), m.group(3)))
    return pd.DataFrame(rows, columns=["acc", "cik", "date", "path"])


def _tag(x, name):
    m = re.search(rf"<{name}>\s*(?:<value>)?\s*([^<]*?)\s*(?:</value>)?\s*</{name}>", x, re.S)
    return m.group(1).strip() if m else None


def parse_form4(txt):
    """Header acceptance time and the P rows of the non-derivative table of one Form 4 submission (.txt)."""
    m = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", txt)
    acc_ts = pd.to_datetime(m.group(1), format="%Y%m%d%H%M%S") if m else pd.NaT
    m = re.search(r"<ownershipDocument>.*?</ownershipDocument>", txt, re.S)
    if not m:
        return acc_ts, None, []
    x = m.group(0)
    head = dict(form=_tag(x, "documentType"), issuer=_tag(x, "issuerCik"), ticker=_tag(x, "issuerTradingSymbol"),
                owner=_tag(x, "rptOwnerCik"), title=_tag(x, "officerTitle"))
    rel = []
    for k, nm in (("isDirector", "Director"), ("isOfficer", "Officer"), ("isTenPercentOwner", "TenPercentOwner"),
                  ("isOther", "Other")):
        if (_tag(x, k) or "0").lower() in ("1", "true"):
            rel.append(nm)
    head["role"] = ",".join(rel)
    rows = []
    for t in re.findall(r"<nonDerivativeTransaction>.*?</nonDerivativeTransaction>", x, re.S):
        if _tag(t, "transactionCode") != "P":
            continue
        g = lambda nm: (re.search(rf"<{nm}>.*?<value>\s*([^<]*?)\s*</value>", t, re.S) or [None, None])[1]
        rows.append(dict(tdate=g("transactionDate"), shares=g("transactionShares"), price=g("transactionPricePerShare"),
                         ad=g("transactionAcquiredDisposedCode")))
    return acc_ts, head, rows


def fetch_q4():
    """Form 4 / 4/A filings of 2026 QTR4 (after the last quarterly data set) whose filer list holds a liquid issuer."""
    L = q4_list()
    f = load_f345()
    last = pd.concat([pd.read_parquet(cpath("f345", f"{q}_tickers.parquet")) for q in QUARTERS if q >= "2024q1"])
    P = panels("b")
    liq = set(P["cols"][(np.nan_to_num(P["ADV"][-90:]) > 0.6 * MIN_ADV).any(axis=0)])
    iss = set(last.issuer[last.ticker.isin(liq)].astype(int))
    keep = set(L.acc[L.cik.isin(iss)])
    L = L[L.acc.isin(keep) & (L.date > str(f.filed[f.accepted_hdr.isna()].max().date()))]
    L = L.sort_values("cik").drop_duplicates("acc")
    fd = cpath("q4", "done.parquet")
    old = pd.read_parquet(fd) if os.path.exists(fd) else pd.DataFrame(columns=["acc"])
    oldp = pd.read_parquet(cpath("q4", "ptrans.parquet")) if os.path.exists(cpath("q4", "ptrans.parquet")) else None
    todo = L[~L.acc.isin(set(old.acc))]
    print("q4 filings", len(L), "todo", len(todo), "liquid issuers", len(iss), flush=True)

    def one(r):
        rr = sec_get("https://www.sec.gov/Archives/" + r.path, timeout=60, cap=400_000)
        if rr is None or rr.status_code != 200:
            return r.acc, None, None, None, None
        ts, head, rows = parse_form4(rr.content.decode("latin-1"))
        return r.acc, r.date, ts, head, rows

    meta, pt = [], []
    items = list(todo.itertuples())

    def flush():
        m = pd.concat([old, pd.DataFrame(meta, columns=["acc", "filed", "accepted_hdr", "form", "issuer", "ticker"])],
                      ignore_index=True)
        m.to_parquet(fd, index=False)
        x = pd.DataFrame(pt)
        if len(x):
            x["filed"] = pd.to_datetime(x.filed)
            x["tdate"] = pd.to_datetime(x.tdate.str[:10], errors="coerce")
            x["ticker"] = norm_ticker(x.ticker)
            for k in ("shares", "price"):
                x[k] = pd.to_numeric(x[k], errors="coerce")
        x = pd.concat([y for y in (oldp, x) if y is not None and len(y)], ignore_index=True) if (oldp is not None or len(x)) else x
        if len(x):
            x.to_parquet(cpath("q4", "ptrans.parquet"), index=False)
        iss = m.dropna(subset=["ticker"]).assign(ticker=lambda d: norm_ticker(d.ticker))[["issuer", "ticker"]].drop_duplicates()
        iss.to_parquet(cpath("q4", "issuers.parquet"), index=False)

    for i in range(0, len(items), 400):
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(one, items[i:i + 400]))
        for acc, filed, ts, head, rows in res:
            if filed is None:
                continue
            head = head or {}
            meta.append((acc, filed, ts, head.get("form"), head.get("issuer"), head.get("ticker")))
            for rw in rows or []:
                pt.append(dict(acc=acc, form=head.get("form"), filed=filed, tdate=rw["tdate"], ticker=head.get("ticker"),
                               issuer=head.get("issuer"), ad=rw["ad"], shares=rw["shares"], price=rw["price"],
                               owner=head.get("owner"), role=head.get("role"), title=head.get("title"), accepted_hdr=ts))
        flush()
        print("q4", min(i + 400, len(items)), "/", len(items), "P rows", len(pt), flush=True)


# ------------------------------------------------------------------ filings -> candidates
def build_filings():
    """One row per accession with P rows: value, owner class, ticker."""
    raw = load_f345()
    raw["tdate"] = raw.tdate.fillna(raw.filed)
    raw.loc[raw.tdate > raw.filed, "tdate"] = raw.filed
    raw = raw[(raw.ad.fillna("A") == "A") & (raw.shares > 0) & (raw.price > 0)]
    raw = raw.sort_values(["filed", "acc"]).drop_duplicates(["owner", "ticker", "tdate", "shares", "price"])
    raw["value"] = raw.shares * raw.price
    raw = raw[raw.value < 2e9]
    raw["pv"] = raw.price * raw.value
    f = raw.groupby("acc").agg(form=("form", "first"), filed=("filed", "first"), tdate=("tdate", "min"),
                               tdate_last=("tdate", "max"), ticker=("ticker", "first"), issuer=("issuer", "first"),
                               owner=("owner", "first"), role=("role", "first"), title=("title", "first"),
                               value=("value", "sum"), shares=("shares", "sum"), pv=("pv", "sum"),
                               accepted_hdr=("accepted_hdr", "first")).reset_index()
    f["vwap"] = f.pv / f.value                                      # value-weighted purchase price
    r, t = f.role.fillna(""), f.title.fillna("")
    f["cls"] = np.select([t.str.contains(CEO_RE) & r.str.contains("Officer|Director"), r.str.contains("Officer"),
                          r.str.contains("Director"), r.str.contains("TenPercent")],
                         ["ceo_cfo", "officer", "director", "tenpct"], "other")
    return f.drop(columns="pv")


def period_of(filed):
    out = pd.Series("", index=filed.index)
    for p, (a, b) in PERIODS.items():
        out[(filed >= a) & (filed <= b)] = p
    return out


def liquid_filings(f):
    """Filings whose ticker passes the liquidity filter on at least one of the 4 trading days from the filing date
    (a superset of every event: used to decide which issuers need acceptance times)."""
    f = f.copy()
    f["p"] = period_of(f.filed)
    f["liq"] = False
    for p in PERIODS:
        if not os.path.exists(cpath("bars", f"d1raw_{p}.parquet")):
            continue
        P = panels(p)
        m = (f.p == p) & f.ticker.isin(set(P["cols"]))
        ci = P["cols"].get_indexer(f.ticker[m])
        di = P["days"].searchsorted(f.filed[m].values)
        ok = np.zeros(m.sum(), bool)
        for k in range(4):
            dk = np.minimum(di + k, len(P["days"]) - 1)
            ok |= P["U"][dk, ci]
        f.loc[m, "liq"] = ok
    return f


# ------------------------------------------------------------------ fetch: acceptance times
def fetch_accept(min_value=0.0):
    f = liquid_filings(build_filings())
    f = f[f.liq & f.accepted_hdr.isna() & (f.p != "") & (f.value > min_value)]
    nb = f.groupby("issuer").value.max().sort_values(ascending=False)
    iss = [int(c) for c in nb.index]
    fn = cpath("accept", "accept.parquet")
    parts, done = [], set()
    if os.path.exists(fn):
        old = pd.read_parquet(fn)
        parts.append(old)
        done = set(pd.read_parquet(cpath("accept", "done.parquet")).issuer)
    todo = [c for c in iss if c not in done]
    print("issuers", len(iss), "todo", len(todo), flush=True)

    def one(c):
        r = sec_get(f"https://data.sec.gov/submissions/CIK{c:010d}.json", timeout=60)
        if r is None or r.status_code != 200:
            return c, None
        try:
            j = r.json()
        except ValueError:
            return c, None
        blocks = [j["filings"]["recent"]]
        for fl in j["filings"].get("files", []):
            if fl.get("filingTo", "9999") >= "2016-01-01":
                r2 = sec_get("https://data.sec.gov/submissions/" + fl["name"], timeout=60)
                if r2 is not None and r2.status_code == 200:
                    blocks.append(r2.json())
        rows = []
        for b in blocks:
            df = pd.DataFrame({"acc": b["accessionNumber"], "form": b["form"], "accepted": b["acceptanceDateTime"],
                               "fdate": b["filingDate"]})
            rows.append(df[df.form.isin(["4", "4/A"]) & (df.fdate >= "2016-01-01")])
        x = pd.concat(rows, ignore_index=True)
        x["issuer"] = c
        return c, x

    for i in range(0, len(todo), 200):
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(one, todo[i:i + 200]))
        for c, x in res:
            if x is not None:
                parts.append(x)
                done.add(c)
        pd.concat(parts, ignore_index=True).to_parquet(fn, index=False)
        pd.DataFrame({"issuer": sorted(done)}).to_parquet(cpath("accept", "done.parquet"), index=False)
        print("accept", min(i + 200, len(todo)), "/", len(todo), flush=True)
    # filings (value > $250k) still without a timestamp: read the SGML header of the filing itself
    a = accept_times()
    miss = f[(f.value > MIN_VALUE) & ~f.acc.isin(set(a.acc))]
    fh = cpath("accept", "hdr.parquet")
    oldh = pd.read_parquet(fh) if os.path.exists(fh) else pd.DataFrame(columns=["acc", "ts"])
    miss = miss[~miss.acc.isin(set(oldh.acc))]
    print("header lookups", len(miss), flush=True)

    def hdr(r):
        u = f"https://www.sec.gov/Archives/edgar/data/{int(r.issuer)}/{r.acc.replace('-', '')}/{r.acc}.txt"
        rr = sec_get(u, timeout=60, cap=3000)
        m = re.search(rb"<ACCEPTANCE-DATETIME>(\d{14})", rr.content) if rr is not None and rr.status_code == 200 else None
        return r.acc, pd.to_datetime(m.group(1).decode(), format="%Y%m%d%H%M%S") if m else pd.NaT

    if len(miss):
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(hdr, list(miss.itertuples())))
        pd.concat([oldh, pd.DataFrame(res, columns=["acc", "ts"])], ignore_index=True).to_parquet(fh, index=False)


def accept_times():
    a = pd.read_parquet(cpath("accept", "accept.parquet")).drop_duplicates("acc")
    # data.sec.gov acceptanceDateTime is UTC ('...Z'): 2026-12-17T23:33:55Z is 18:33:55 ET in the filing's SGML header
    a["ts"] = pd.to_datetime(a.accepted, errors="coerce", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    a = a[["acc", "ts"]]
    fh = cpath("accept", "hdr.parquet")
    if os.path.exists(fh):
        h = pd.read_parquet(fh)
        a = pd.concat([a, h[~h.acc.isin(set(a.acc))]], ignore_index=True)
    return a


def with_ts(f):
    f = f.merge(accept_times(), on="acc", how="left")
    f["ts"] = f.ts.fillna(f.accepted_hdr)                            # 2026 Q4: header time (already ET)
    return f


# ------------------------------------------------------------------ events
def entry_fixed(ts, days):
    """Entry day index for the fixed rule: accepted after 16:00 of a trading day (or on a non-trading day) and before
    09:00 of the next trading day T -> index of T; otherwise -1."""
    ts = pd.Series(ts).reset_index(drop=True)
    d = ts.dt.normalize().values
    mins = (ts.dt.hour * 60 + ts.dt.minute + ts.dt.second / 60).values
    nd = len(days)
    di = days.searchsorted(d)
    is_td = (di < nd) & (days.values[np.minimum(di, nd - 1)] == d)
    oi = np.full(len(ts), -1)
    pre = is_td & (mins < 9 * 60)
    post = is_td & (mins >= 16 * 60)
    oi[pre] = di[pre]
    oi[post] = di[post] + 1
    oi[~is_td] = di[~is_td]
    oi[ts.isna().values | (oi >= nd)] = -1
    kind = np.select([ts.isna().values, pre, post, ~is_td], ["none", "pre0900", "post1600", "nontd"], "0900_1600")
    return oi, kind


def entry_s75(ts, filed, days):
    """Study 75's entry rule: before 09:30 of a trading day -> that day's open; otherwise the next trading day's open.
    Without a timestamp: filing date, assumed after the close."""
    ts = pd.Series(ts).reset_index(drop=True)
    d = ts.dt.normalize().fillna(pd.Series(filed).reset_index(drop=True)).values
    mins = (ts.dt.hour * 60 + ts.dt.minute).fillna(24 * 60).values
    nd = len(days)
    di = days.searchsorted(d)
    is_td = (di < nd) & (days.values[np.minimum(di, nd - 1)] == d)
    pre = is_td & (mins < 9 * 60 + 30)
    oi = np.where(pre | ~is_td, di, di + 1)
    return np.where(oi < nd, oi, -1)


def add_prices(ev, P):
    """ev has ci, oi (entry day). Adds bar open/close, prior close, gap, universe flag, benchmark, cost."""
    from core import half_spread_model
    i, c = ev.oi.values, ev.ci.values
    ev["date"] = P["days"][i]
    ev["o_bar"], ev["c_bar"] = P["O"][i, c], P["C"][i, c]
    ev["pc"] = P["PXL"][i, c]
    ev["adv"] = P["ADV"][i, c]
    ev["u5"] = P["U"][i, c]
    ev["bench"] = P["bench"][i]
    ev["iwm"] = P["iwm"][i]
    hs = half_spread_model(ev.adv.values, ev.pc.values, np.nan_to_num(P["VOL"][i, c], nan=0.03), "15:45")
    ev["hs_bp"] = hs
    ev["cost_rt"] = 2 * (1.3 + 0.1 * hs + 2.5) / 1e4
    ev["gap"] = ev.o_bar / ev.pc - 1
    ev["bench_gap"] = np.nanmean(np.where(P["U"][i], P["O"][i] / P["PXL"][i] - 1, np.nan), axis=1)
    return ev


def fixed_events(f, p):
    """Events of the fixed rule in period p (before the 5-a-day cap), with a flag for the capped selection."""
    P = panels(p)
    a, b = PERIODS[p]
    x = f[(f.filed >= a) & (f.filed <= b) & (f.value > MIN_VALUE) & f.ticker.isin(set(P["cols"]))].copy()
    x["oi"], x["kind"] = entry_fixed(x.ts.values, P["days"])
    x = x[x.oi >= 1]
    x["ci"] = P["cols"].get_indexer(x.ticker)
    ev = x.groupby(["ci", "oi"]).agg(ticker=("ticker", "first"), value=("value", "sum"), n_filings=("acc", "nunique"),
                                     ceo=("cls", lambda s: (s == "ceo_cfo").any()),
                                     tenpct_only=("cls", lambda s: (s == "tenpct").all()),
                                     first_ts=("ts", "min"), last_ts=("ts", "max"), tdate=("tdate_last", "max"),
                                     vwap=("vwap", "first"), acc=("acc", "first")).reset_index()
    ev = add_prices(ev, P)
    ev["period"] = p
    ev = ev[ev.u5].copy()
    ev["rank"] = ev.groupby("oi").value.rank(ascending=False, method="first")
    ev["sel"] = ev["rank"] <= MAX_NAMES
    # purchase price against the traded close on the last transaction date (ticker / data-entry sanity flag)
    ti = P["days"].searchsorted(ev.tdate.values)
    ti = np.minimum(ti, len(P["days"]) - 1)
    ctd = P["C"][ti, ev.ci.values]
    ev["px_ratio"] = ev.vwap / ctd
    return ev.sort_values(["oi", "rank"]).reset_index(drop=True)


# ------------------------------------------------------------------ official crosses
def official(t, day, kind):
    """alpaca_data._official with asof='-' (symbol as traded on the day): primary-exchange opening cross ('O') or
    closing cross ('6'); also the first regular trade seen before it. Read-only market data."""
    import alpaca_data as A
    if kind == "open":
        wins, cond = [("09:30:00", "09:33:00"), ("09:33:00", "09:45:00")], "O"      # one request for most names
    else:
        wins, cond = [("15:59:59", "16:00:30"), ("16:00:30", "16:15:00")], "6"
    first = np.nan
    for wa, wb in wins:
        a = pd.Timestamp(f"{day} {wa}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        b = pd.Timestamp(f"{day} {wb}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        prm = dict(symbols=t, start=a, end=b, limit=10000, feed="sip", asof="-")
        for _ in range(3):
            j = A.get("trades", prm)
            for x in (j.get("trades") or {}).get(t, []):
                c = x.get("c", [])
                if np.isnan(first) and not set(c) & {"I", "T", "U", "Z"}:
                    first = x["p"]
                if cond in c:
                    return x["p"], first
            if not j.get("next_page_token"):
                break
            prm["page_token"] = j["next_page_token"]
    return np.nan, first


def fetch_cross(close_sample=350):
    """Opening cross for every fixed-rule event of the fresh periods; closing cross for a random sample per period."""
    f = with_ts(build_filings())
    ev = pd.concat([fixed_events(f, p) for p in ("b", "a")], ignore_index=True)
    ev = ev.sort_values(["period", "sel"], ascending=[False, False])
    fn = cpath("cross.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(
        columns=["ticker", "date", "open_off", "first_trade", "close_off"])
    rng = np.random.default_rng(215)
    ev["want_close"] = False
    for p in ("a", "b"):
        idx = ev.index[(ev.period == p) & ev.sel]
        ev.loc[rng.choice(idx, min(close_sample, len(idx)), replace=False), "want_close"] = True
    got = have.set_index(["ticker", "date"])
    todo = [(r.ticker, r.date, r.want_close) for r in ev.itertuples()
            if (r.ticker, r.date) not in got.index or (r.want_close and pd.isna(got.at[(r.ticker, r.date), "close_off"])
                                                       and not got.at[(r.ticker, r.date), "close_tried"])]
    print("cross events", len(ev), "todo", len(todo), flush=True)

    def one(r):
        d = pd.Timestamp(r[1]).strftime("%Y-%m-%d")
        try:
            o, fst = official(r[0], d, "open")
            c = official(r[0], d, "close")[0] if r[2] else np.nan
        except RuntimeError as e:
            print("cross err", r[0], d, str(e)[:100], flush=True)
            return None
        return dict(ticker=r[0], date=r[1], open_off=o, first_trade=fst, close_off=c, close_tried=bool(r[2]))

    for i in range(0, len(todo), 200):
        with ThreadPoolExecutor(6) as ex:
            rows = [x for x in ex.map(one, todo[i:i + 200]) if x is not None]
        new = pd.DataFrame(rows)
        have = pd.concat([have[~have.set_index(["ticker", "date"]).index.isin(new.set_index(["ticker", "date"]).index)],
                          new], ignore_index=True) if len(new) else have
        have.to_parquet(fn, index=False)
        print("cross", min(i + 200, len(todo)), "/", len(todo), flush=True)


# ------------------------------------------------------------------ statistics
def cl_t(x, day):
    """Mean and t-statistic with standard errors clustered by day."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, day = x[ok], np.asarray(day)[ok]
    n = len(x)
    if n < 5:
        return np.nan, np.nan
    m = x.mean()
    s = pd.Series(x - m).groupby(pd.Series(day).values).sum().values
    g = len(s)
    if g < 3:
        return m, np.nan
    se = np.sqrt((s ** 2).sum() * g / (g - 1)) / n
    return m, m / se


def account(e):
    """$2,000 a name, whole shares at the entry price, at most 5 names: dollars per trade (raw, after costs)."""
    sh = np.floor(PER_NAME / e.o_use)
    notional = sh * e.o_use
    return sh * (e.c_use - e.o_use) - e.cost_rt * notional, notional


def describe(e, days_in_period, label):
    """Statistics of a set of trades (already capped)."""
    d = e.date.values
    g, gx = e.c_use / e.o_use - 1, e.c_use / e.o_use - 1 - e.bench
    nx = gx - e.cost_rt
    out = dict(label=label, n=len(e), days_traded=e.date.nunique(), days=days_in_period,
               frac_days=e.date.nunique() / max(days_in_period, 1),
               trades_yr=len(e) / max(days_in_period, 1) * 252)
    for nm, x in (("gross_raw", g), ("gross_excess", gx), ("net_raw", g - e.cost_rt), ("net_excess", nx),
                  ("net_excess_iwm", g - e.iwm - e.cost_rt)):
        m, t = cl_t(x, d)
        out[nm + "_bp"], out[nm + "_t"] = 1e4 * m, t
    out["cost_rt_bp"] = 1e4 * e.cost_rt.mean()
    out["hit_net_excess"] = float((nx > 0).mean()) if len(e) else np.nan
    out["median_net_excess_bp"] = 1e4 * float(np.median(nx)) if len(e) else np.nan
    if len(e) >= 50:                                                 # robustness to single trades
        lo, hi = np.quantile(nx, [0.01, 0.99])
        m, t = cl_t(np.clip(nx, lo, hi), d)
        out["net_excess_winsor1_bp"], out["net_excess_winsor1_t"] = 1e4 * m, t
        k = np.argsort(nx.values)[:-max(1, len(e) // 100)]           # without the best 1% of trades
        out["net_excess_ex_top1pct_bp"] = 1e4 * nx.values[k].mean()
    dm = pd.Series(nx.values).groupby(d).mean()                      # one observation per day
    out["net_excess_day_mean_bp"] = 1e4 * dm.mean()
    out["net_excess_day_t"] = dm.mean() / dm.std() * np.sqrt(len(dm)) if len(dm) > 2 else np.nan
    out["overnight_gap_excess_bp"] = 1e4 * (e.gap - e.bench_gap).mean()
    pnl, notional = account(e)
    out["usd_per_year"] = pnl.sum() / max(days_in_period, 1) * 252
    out["avg_notional"] = notional.mean() if len(e) else np.nan
    return out


def period_days(p):
    P = panels(p)
    a, b = PERIODS[p]
    d = P["days"]
    return int(((d >= a) & (d <= b)).sum())


# ------------------------------------------------------------------ main analysis
def run():
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
    f = with_ts(build_filings())
    f["p"] = period_of(f.filed)
    # coverage
    lf = liquid_filings(f)
    big = lf[(lf.value > MIN_VALUE) & lf.liq & (lf.p != "")]
    cov = big.groupby(big.filed.dt.year).agg(filings_gt250k_liquid=("acc", "size"), with_ts=("ts", lambda s: s.notna().mean()))
    allp = f[f.p != ""].groupby(f.filed.dt.year).agg(p_filings=("acc", "size"), gt250k=("value", lambda s: (s > MIN_VALUE).sum()))
    cov = allp.join(cov)
    print(cov.round(3), flush=True)

    # ---------------- 1. pipeline check on 2020-23
    rep = []
    P = panels("r")
    x = f[(f.filed >= "2019-12-20") & (f.filed <= "2023-12-31") & f.ticker.isin(set(P["cols"]))].copy()
    x["oi"] = entry_s75(x.ts.values, x.filed.values, P["days"])
    x = x[x.oi >= 1]
    x["ci"] = P["cols"].get_indexer(x.ticker)
    ev = x.groupby(["ci", "oi"]).agg(ticker=("ticker", "first"), value=("value", "sum"),
                                     has_ts=("ts", lambda s: s.notna().all())).reset_index()
    ev = add_prices(ev, P)
    ev = ev[ev.u5 & (ev.value > MIN_VALUE) & (ev.date >= "2020-01-01") & (ev.date <= "2023-12-31")]
    ev["x"] = ev.c_bar / ev.o_bar - 1 - ev.bench
    panel_tick = set(pd.read_pickle(os.path.join(ROOT, "data", "panel.pkl"))["c"].columns)
    s75 = pd.read_csv(os.path.join(RES, "study75_disclosed_trades.csv"))
    s75 = s75[(s75.source == "insider") & (s75.variant == "buy_value_gt_250k") & (s75.univ == "u5") &
              (s75.ret == "o0") & (s75.period == "2020-23")].iloc[0]
    rep.append(dict(check="study 75 as published (buy_value_gt_250k, o0, 2020-23)", n=s75.n, mean_bp=s75.mean_bp,
                    date_mean_bp=s75.date_mean_bp, t=s75.t, ts_share=np.nan))
    for lab, e in (("study 75 definition, panel tickers only (survivors), Alpaca bars", ev[ev.ticker.isin(panel_tick)]),
                   ("study 75 definition, all tickers incl. delisted, Alpaca bars", ev)):
        m, t = cl_t(e.x, e.date)
        rep.append(dict(check=lab, n=len(e), mean_bp=1e4 * m, date_mean_bp=1e4 * e.groupby("date").x.mean().mean(), t=t,
                        ts_share=e.has_ts.mean()))
    er = fixed_events(f, "r")
    er["x"] = er.c_bar / er.o_bar - 1 - er.bench
    for lab, e in (("fixed rule 2020-23, panel tickers only, bar open (before the 5-a-day cap)", er[er.ticker.isin(panel_tick)]),
                   ("fixed rule 2020-23, all tickers, bar open (before the 5-a-day cap)", er),
                   ("fixed rule 2020-23, all tickers, bar open, at most 5 a day", er[er.sel])):
        m, t = cl_t(e.x, e.date)
        rep.append(dict(check=lab, n=len(e), mean_bp=1e4 * m, date_mean_bp=1e4 * e.groupby("date").x.mean().mean(), t=t,
                        ts_share=1.0))
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(RES, "study215_repro.csv"), index=False)
    print(rep.round(2).to_string(), flush=True)

    # ---------------- 2. fresh periods
    cr = pd.read_parquet(cpath("cross.parquet")) if os.path.exists(cpath("cross.parquet")) else None
    E = []
    for p in ("a", "b", "r", "c"):
        e = fixed_events(f, p)
        if cr is not None:
            e = e.merge(cr[["ticker", "date", "open_off", "first_trade", "close_off"]], on=["ticker", "date"], how="left")
        else:
            e["open_off"] = e["first_trade"] = e["close_off"] = np.nan
        E.append(e)
    E = pd.concat(E, ignore_index=True)
    E["d_bar_bp"] = 1e4 * (E.o_bar / E.open_off - 1)                 # bar open (first trade) above the cross
    E["d_first_bp"] = 1e4 * (E.first_trade / E.open_off - 1)
    E["d_close_bp"] = 1e4 * (E.c_bar / E.close_off - 1)
    E["gapx"] = E.gap - E.bench_gap

    # cross check table
    cc = []
    for p in ("a", "b"):
        e = E[(E.period == p)]
        ok = e[e.open_off.notna()]
        for lab, s in (("all events", ok), ("selected (at most 5 a day)", ok[ok.sel]), ("overnight gap up", ok[ok.gap > 0]),
                       ("overnight gap down or flat", ok[ok.gap <= 0]), ("gap above +2%", ok[ok.gap > 0.02])):
            w = s.d_bar_bp.clip(-500, 500)
            cc.append(dict(period=PNAME[p], group=lab, events=len(e) if lab == "all events" else np.nan, with_cross=len(s),
                           bar_open_minus_cross_bp=s.d_bar_bp.mean(), same_winsor_500bp=w.mean(),
                           median_bp=s.d_bar_bp.median(), share_bar_eq_cross=(s.d_bar_bp.abs() < 0.01).mean(),
                           share_bar_above=(s.d_bar_bp > 0.01).mean(), share_bar_below=(s.d_bar_bp < -0.01).mean(),
                           first_regular_trade_minus_cross_bp=s.d_first_bp.mean(),
                           t_bar_minus_cross=cl_t(w, s.date)[1]))
        s = e[e.close_off.notna()]
        cc.append(dict(period=PNAME[p], group="closing cross sample: bar close minus cross", with_cross=len(s),
                       bar_open_minus_cross_bp=s.d_close_bp.mean(), median_bp=s.d_close_bp.median(),
                       share_bar_eq_cross=(s.d_close_bp.abs() < 0.01).mean()))
    cc = pd.DataFrame(cc)
    cc.to_csv(os.path.join(RES, "study215_cross_check.csv"), index=False)
    print(cc.round(2).to_string(), flush=True)

    # entry and exit prices: official cross where found; otherwise the bar open less the period's mean difference
    rows, yrs = [], []
    E["corr_bp"] = np.nan
    for p in ("a", "b"):
        m = E.period == p
        E.loc[m, "corr_bp"] = E.loc[m & E.open_off.notna(), "d_bar_bp"].clip(-500, 500).mean()
    E["o_cross"] = E.open_off.fillna(E.o_bar / (1 + E.corr_bp.fillna(0) / 1e4))
    E["c_use"] = E.c_bar
    for p in ("a", "b", "r", "c"):
        nd = period_days(p)
        for src in (("cross", "o_cross"), ("bar_open", "o_bar")) if p in "ab" else (("bar_open", "o_bar"),):
            e = E[(E.period == p)].copy()
            e["o_use"] = e[src[1]]
            sel = e[e.sel]
            for lab, s in (("fixed rule (at most 5 a day)", sel), ("all qualifying events (no cap)", e),
                           ("fixed rule, purchase price within 20% of the traded close", sel[(sel.px_ratio - 1).abs() < 0.2]),
                           ("fixed rule, CEO or CFO among the buyers (descriptive)", sel[sel.ceo]),
                           ("fixed rule, 10% owners only (descriptive)", sel[sel.tenpct_only]),
                           ("fixed rule, entry accepted 16:00-22:00 only (descriptive)", sel[sel.first_ts.dt.hour >= 16])):
                r = describe(s, nd, lab)
                r.update(period=PNAME[p], entry_price=src[0], cross_found=float(s.open_off.notna().mean()))
                rows.append(r)
            if src[0] == ("cross" if p in "ab" else "bar_open"):
                P = panels(p)
                pd_days = P["days"][(P["days"] >= PERIODS[p][0]) & (P["days"] <= PERIODS[p][1])]
                # a filing of the last evening of the period trades on the first day after it: counted in the last year
                yr = sel.date.dt.year.clip(upper=pd.Timestamp(PERIODS[p][1]).year)
                for y, s in sel.groupby(yr):
                    r = describe(s, int((pd_days.year == y).sum()), str(y))
                    r.update(period=PNAME[p], entry_price=src[0])
                    yrs.append(r)
                if p == "b":
                    for q, s in sel.groupby(sel.date.dt.to_period("Q")):
                        r = describe(s, int((pd_days.to_period("Q") == q).sum()), str(q))
                        r.update(period=PNAME[p], entry_price=src[0])
                        yrs.append(r)
    S = pd.DataFrame(rows)
    first = ["period", "entry_price", "label"]
    S = S[first + [c for c in S.columns if c not in first]]
    Y = pd.DataFrame(yrs)
    Y = Y[first + [c for c in Y.columns if c not in first]]
    S.to_csv(os.path.join(RES, "study215_summary.csv"), index=False)
    Y.to_csv(os.path.join(RES, "study215_by_year.csv"), index=False)
    show = ["period", "entry_price", "label", "n", "days_traded", "frac_days", "trades_yr", "gross_raw_bp", "gross_excess_bp",
            "gross_excess_t", "cost_rt_bp", "net_raw_bp", "net_excess_bp", "net_excess_t", "net_excess_iwm_bp",
            "hit_net_excess", "median_net_excess_bp", "net_excess_winsor1_bp", "net_excess_winsor1_t",
            "net_excess_ex_top1pct_bp", "net_excess_day_t", "overnight_gap_excess_bp", "usd_per_year"]
    print(S[show].round(2).to_string(), flush=True)
    print(Y[[c for c in show if c in Y.columns]].round(2).to_string(), flush=True)
    cov.to_csv(os.path.join(RES, "study215_coverage.csv"))
    keep = ["period", "date", "ticker", "value", "n_filings", "ceo", "tenpct_only", "first_ts", "last_ts", "rank", "sel",
            "pc", "adv", "o_bar", "open_off", "first_trade", "c_bar", "close_off", "bench", "iwm", "gap", "bench_gap",
            "hs_bp", "cost_rt", "px_ratio", "acc"]
    T = E[keep].copy()
    T["gross_excess_bp"] = 1e4 * (E.c_bar / E.o_cross - 1 - E.bench)
    T["net_excess_bp"] = T.gross_excess_bp - 1e4 * E.cost_rt
    T.to_csv(os.path.join(RES, "study215_trades.csv"), index=False)
    # verdict
    a = S[(S.period == PNAME["a"]) & (S.entry_price == "cross") & (S.label == "fixed rule (at most 5 a day)")].iloc[0]
    b = S[(S.period == PNAME["b"]) & (S.entry_price == "cross") & (S.label == "fixed rule (at most 5 a day)")].iloc[0]
    ok = (a.net_excess_bp > 10) and (a.net_excess_t > 2) and (b.net_excess_bp > 0)
    print(f"2016-19 net excess {a.net_excess_bp:.1f} bp (t {a.net_excess_t:.2f}); 2026 net excess {b.net_excess_bp:.1f} bp "
          f"(t {b.net_excess_t:.2f}) -> {'PASS' if ok else 'FAIL'} on the pre-set rule", flush=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "run"
    if step == "f345":
        for q in QUARTERS:
            fetch_quarter(q)
    elif step == "bars":
        for p in (sys.argv[2:] or ["b", "a", "r", "c"]):
            fetch_bars(p)
    elif step == "q4":
        fetch_q4()
    elif step == "accept":
        fetch_accept(float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
    elif step == "cross":
        fetch_cross()
    else:
        run()
