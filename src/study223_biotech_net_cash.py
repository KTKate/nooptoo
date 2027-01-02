"""Study 223: drug developers that announce a review of strategic alternatives while trading below net cash.

Question
  When a drug developer announces a review of strategic alternatives after a failed or stopped programme, and its
  stock trades below its net cash, does buying the stock after the announcement and holding up to about 90 trading
  days beat the biotech ETF XBI after costs, for a $10,000 Alpaca account?

Verdict: Reject. The frozen rule gives a mean net excess over XBI of +20.6% per trade on 54 trades, but t is 1.27
  (clustered by entry month), the median is +0.2%, the win rate is 50%, entries 2016-2021 lose 4.5% per trade,
  and one trade (Vor Biopharma, +826%) supplies 74% of the dollars; without it the mean is +5.4% (t 0.9).

Order of work: the rule and the pass test in results/study223_frozen.json were written and committed (133a7a4)
  before any return of any event was computed. Up to that commit prices were read only for the market value on
  the condition day, the 20-day dollar volume, the split factor and the dates on which price series end. After
  the commit the rule was not changed. Changes to this file after the commit: a data-type fix in quote_sample,
  three information-only rows (without the best trade, clipped, deal-announcing filings included), the column
  split_factor_in_hold, and this docstring.

Data (caches in data/local/bio223/)
  events   EDGAR full-text search for the phrase "strategic alternatives" in 8-K documents, 2014-07 .. 2026-12, one
           request series per calendar month, no SIC filter in the request (the search cache ignores the `sics`
           parameter when the date range repeats); 2,056 documents of 484 registrants with SIC 2834 / 2835 / 2836 /
           8731. The 1,815 documents of type 8-K or EX-99.* (amendments excluded) were downloaded and scored with
           the text rule (score_doc): 661 qualifying filings, 215 kept events with entry from 2016-02 (first in
           548 days, phrase new, see FROZEN).
  time     Acceptance timestamp from data.sec.gov submissions JSON (UTC, converted to New York time).
  net cash XBRL company facts of the periodic filing with the latest report date accepted before the condition
           close (tags in CASH_TAGS, ST_TAGS, LT_TAGS, TOT_INV_TAGS, COMBO_TAGS, LIAB_TAGS, TEMP_TAGS,
           PREF_LIQ_TAGS); shares from dei:EntityCommonStockSharesOutstanding, see FROZEN["condition"].
  tickers  Symbols the registrant reported on Forms 3/4/5 (table built by study 220), current SEC tickers, Alpaca
           asset names. Alpaca daily bars raw / split / all, with the default symbol mapping and with asof="-".
           The as-traded symbol is the candidate with unmapped bars on the condition day that the registrant
           reported on a Form 3/4/5 within 3 quarters; the return series is the mapped series (of any candidate)
           that equals the as-traded closes on the condition day and the day before and runs longest, so that a
           later rename and reverse split are followed (the mapped series of an old symbol stops at the rename).
  exits    Full-text search per company for merger agreement / tender offer / plan of liquidation or dissolution /
           definitive agreement in 8-Ks of the 300 days after entry; documents scored with score_exit_doc.
  SEC requests use the User-Agent "nooptoo research incarnadins@gmail.com" (sec.gov hosts only, 4 a second).
  Alpaca requests are read-only market data and go through alpaca_data.RL.

Design: see FROZEN below (written to results/study223_frozen.json by `freeze`).

Text rule check before the freeze (no returns involved)
  First version (phrase with an action word, plus a stop word; first qualifying 8-K in 548 days): 352 events;
  of 40 sampled, about 24 were company-level reviews, the others were reviews of one product or unit (Perrigo,
  Endo, Impax, Orchard, Zevra, Kiniksa, Enliven), old or finished reviews (Threshold, Titan, Exicure) or another
  company's review. Three changes were made: mentions about one product or unit and mentions of a finished review
  do not count; the phrase must be new (no 8-K of the company with it more than 10 days earlier in the 548 days
  before); a filing that itself announces a merger, tender offer or liquidation plan is excluded. Second sample of
  40 from the 215 kept events (seed 223): 33 to 35 company-level reviews, 5 false (Impax, PDL BioPharma, Revance,
  Ocugen, Skye Bioscience); the net-cash condition removes the false ones that were checked by hand.

Results (run 2027-01-02, prices to 2026-12-31; results/study223_summary.csv, _by_year.csv, _events.csv)
  Counts. 215 events with entry from 2016-02 (2016 10, 2017 15, 2018 13, 2019 9, 2020 11, 2021 7, 2022 16,
    2023 51, 2024 26, 2025 35, 2026 22); 203 with a price series, 210 with XBRL net cash. Not meeting the
    condition: 87 with net cash at or below zero, 35 with net cash below $10M, 27 with market value at or above
    net cash, 13 whose filing announces a deal, 12 without Alpaca prices (OTC), 5 without XBRL facts. Condition
    met: 56 (2016 3, 2017 3, 2018 2, 2019 1, 2020 1, 2021 1, 2022 4, 2023 12, 2024 11, 2025 14, 2026 4); 2 of
    them (2026) were still open at the data end; 54 trades scored. The book never held 10 positions, so no event
    was skipped.
  Frozen rule, 54 trades: mean net excess +20.6%, median +0.2%, t 1.27, win rate 50%; raw return mean +25.7%,
    median +3.6%; net return minus BIL mean +24.0%, median +1.4%; XBI mean +4.4% over the same days; cost 52 bp
    round trip; mean holding period 73 trading days. Dollars a year on the book (10.9 years): +$1,026 against
    XBI, +$1,243 net, +$1,193 against BIL.
    Entries 2016-2021: 11 trades, mean -4.5%, median -2.9%, t -0.3, win rate 36%.
    Entries 2022-2026: 43 trades, mean +27.1%, median +1.0%, t 1.36, win rate 53%.
    By entry year (trades, mean net excess): 2016 3 -8.5%; 2017 3 +3.6%; 2018 2 -14.4%; 2019 1 -53.1%; 2020 1
    +64.3%; 2021 1 -17.3%; 2022 4 -1.3%; 2023 12 +2.0%; 2024 11 -0.5%; 2025 14 +82.0% (median +16.9%); 2026 2
    +1.7%.
    Pass test: t > 2 fails (1.27); first half positive fails; 3 of 5 years 2022-2026 positive (2023, 2025, 2026)
    passes; $200 a year passes. The 2022-2026 entries alone have t 1.36, so it is not a Caveat either.
    Concentration: total +$11,145; the 5 best trades +$12,567 (113% of the total): Vor Biopharma +826%, Sensei
    +168%, GlycoMimetics +110%, Aeglea +89%, CymaBay +64%. Without Vor: 53 trades, mean +5.4%, median -0.3%,
    t 0.9, $266 a year. Clipped at the 5th / 95th percentile: mean +6.3%, t 1.1. Worst trade: NephroGenex -86%
    (bankruptcy, last listed trade 52 days after entry).
    What ended the trades (n, mean net excess): time limit 28 (+27.0%, median -1.2%; -2.6% without Vor); merger
    for stock 14 (+30.6%, median +4.7%); offer 8 (+9.8%, median +13.5%); liquidation plan 2 (-0.1%); last trade
    on the exchange 2 (-74.2%: NephroGenex, Oncternal).
  Information only (not part of the test; n, mean, median, t): ratio < 0.8: 49, +25.5%, +2.4%, 1.46. Ratio < 1.2:
    58, +20.8%, +0.8%, 1.37. Hold 40: 55, +22.4%, -1.8%, 0.88. Hold 180: 50, +14.7%, -2.4%, 1.36. Entry at the
    open of the entry day: 54, +9.8%, -0.2%, 1.05. Without the deal exit: 53, +23.8%, -0.7%, 1.42. Events that
    do not meet the condition: 138, -8.1%, -17.3%, -1.40 (market value at or above net cash of $10M+: 27, -7.0%,
    -20.0%). All priced events: 192, 0.0%, -11.9%. Price of $1 or more: 32, +13.1%, +3.4%, 2.00, win rate 62%;
    price below $1: 22, +31.6%, -15.3%, 0.81, win rate 32%. Dollar volume of $5M or more a day: 2 trades; $1M or
    more: 12, +18.2%, +8.0%, 2.56; below $5M: 52, +20.6%, +0.2%. Deal-announcing filings included: 58, +21.9%,
    t 1.44. Cover-page shares only: 55, +20.5%. These subsets were looked at after the result and are not tests.
  Cost check. SIP quotes at 15:44:30-15:45:30 on the entry day, found for 47 of the 54 scored trades: quoted
    half-spread mean 38.7 bp, median 26.5 bp; model mean 40.6 bp, median 49.3 bp; log correlation 0.17; the
    model is below the quote for 34% of the events. The model is adequate on average and poor name by name.
    With the larger of model and quote on both sides the mean net excess is +20.5%. Costs do not decide the
    result.
  Distributions. No cash distribution fell inside any holding period (dist_adj_in_hold is zero). Alpaca records
    liquidating distributions as cash mergers on the delisting day (Third Harmonic $5.35 and $0.08, Aptinyx
    $0.0987), not as dividends, so adjusted bars do not carry them; both positions were sold before, at the
    second close after the liquidation plan.
  Exit filings. 45 of the 56 condition-met events have a later trigger filing inside 300 days; all 45 were read.
    43 are correct; Graphite Bio is false (a severance clause about a future plan of dissolution, 181 days after
    the event, after the 90-day exit); Silverback, EQRx and ACELYRIN had announced their merger in the event
    filing itself and were excluded from the rule before the run for that reason. No condition-met event has
    a 425, SC TO, SC 14D9, PREM14A, DEFM14A or S-4 filing in the 200 days after the event without a trigger on or
    before that day, except where the event filing itself was the deal.
  Limits. 56 events in 11 years, 11 before 2022: the test has little power, and 2023-2025 is the period in which
    the idea was seen to work. Condition and entry use the same close when the filing arrives outside the
    session (all but in-session filings). The balance sheet is a median 101 days old at the event and the cash
    burned since (median $13.8M a quarter) is not deducted. Net cash ignores leases not in liabilities, CVR and
    severance costs. Preferred shares in permanent equity and ordinary warrants are not converted (no trade had
    preferred shares tagged; 9 trades used the weighted average share count). 12 events had no Alpaca prices
    (OTC names), 5 no XBRL facts (foreign filers: LAVA Therapeutics, Anchiano, Cynapsus; Upjohn; 180 Life Sciences, whose cash fact is zero).
    Two trades end at the last listed trade because the stock left the exchange (NephroGenex, Oncternal); what
    holders received afterwards is unknown. 26 of the 54 trades are priced from the mapped series of the
    company's later symbol (rename after a reverse merger); one reverse split fell inside a holding period
    (Forte, 1:25). The search index is today's: SIC codes are current, not as of the event.

    python src/study223_biotech_net_cash.py fts | docs | accept | events | facts | tickers | bars | netcash |
                                            exits | freeze | run
"""
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

os.environ.setdefault("OMP_NUM_THREADS", "2")
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
CACHE = os.path.join(ROOT, "data", "local", "bio223")
RES = os.path.join(ROOT, "results")
UA_SEC = {"User-Agent": "nooptoo research incarnadins@gmail.com"}                # sec.gov hosts only
SICS = ("2834", "2835", "2836", "8731")
FTS_START, FTS_END = "2014-07-01", "2026-12-31"
GAP_DAYS = 548                 # 18 months: first qualifying 8-K of a company in this many calendar days
FRESH_DAYS = 10                # the phrase must not appear in an 8-K of the company more than this long before
HOLD = 90                      # trading days
MIN_NET_CASH = 10e6
MAX_RATIO = 1.0
POSITION, MAX_OPEN, BOOK = 1000.0, 10, 10000.0


def cpath(*a):
    p = os.path.join(CACHE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ------------------------------------------------------------------ SEC requests
_sec_lock = threading.Lock()
_sec_next = [0.0]


def sec_get(url, tries=7, timeout=90):
    """GET from sec.gov / data.sec.gov / efts.sec.gov, at most 4 requests a second, with the owner's SEC
    User-Agent (sent to these hosts only)."""
    assert re.match(r"https://(www|data|efts)\.sec\.gov/", url)
    for k in range(tries):
        with _sec_lock:
            w = _sec_next[0] - time.time()
            if w > 0:
                time.sleep(w)
            _sec_next[0] = time.time() + 0.26
        try:
            r = requests.get(url, headers=UA_SEC, timeout=timeout)
        except requests.RequestException as e:
            print("sec err", repr(e)[:120], flush=True)
            time.sleep(3 * (k + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        time.sleep(4 * (k + 1))
    raise RuntimeError(f"sec failed {url}")


# ------------------------------------------------------------------ step 1: EDGAR full-text search harvest
def _fts(query, a, b, extra="", start=0):
    """One page (100 hits) of the full-text search. The answer is retried when it carries no hit list."""
    url = ("https://efts.sec.gov/LATEST/search-index?q=" + urllib.parse.quote(query)
           + f"&forms=8-K&dateRange=custom&startdt={a}&enddt={b}{extra}" + (f"&from={start}" if start else ""))
    for k in range(6):
        r = sec_get(url)
        try:
            j = r.json()
        except (ValueError, AttributeError):
            j = {}
        if "hits" in j and "hits" in j["hits"]:
            return j
        time.sleep(3 * (k + 1))
    raise RuntimeError("fts failed " + url)


def fts_all(query, a, b, extra=""):
    hits, start = [], 0
    while True:
        j = _fts(query, a, b, extra, start)
        h = j["hits"]["hits"]
        hits.extend(h)
        start += 100
        if not h or start >= j["hits"]["total"]["value"] or start >= 10000:
            return hits, j["hits"]["total"]["value"]


def fetch_fts():
    """Every 8-K document (main body or exhibit) that contains the phrase "strategic alternatives", 2014-07 ..
    2026-12, one request series per calendar month without any SIC filter; hits of registrants with SIC 2834 /
    2835 / 2836 / 8731 are kept. (A first harvest with the `sics=` parameter and the same date range for each SIC
    got the first SIC's answer back for the others: the search cache ignores that parameter. Each date range is
    now used once.) The second half of the text rule is applied to the downloaded documents, not in the search."""
    fn = cpath("fts_hits.parquet")
    done_fn = cpath("fts_done.json")
    done = json.load(open(done_fn)) if os.path.exists(done_fn) else {}
    rows = pd.read_parquet(fn).to_dict("records") if os.path.exists(fn) and done else []
    for m in pd.period_range(FTS_START[:7], FTS_END[:7], freq="M"):
        key = str(m)
        if key in done:
            continue
        a, b = m.start_time.strftime("%Y-%m-%d"), m.end_time.strftime("%Y-%m-%d")
        hits, tot = fts_all('"strategic alternatives"', a, b)
        ids = {h["_id"] for h in hits}
        bad = [h for h in hits if not (a <= h["_source"].get("file_date", "") <= b)]
        if len(ids) != tot or bad:
            print("fts", key, "inconsistent answer: total", tot, "unique", len(ids), "out of range", len(bad), flush=True)
        for h in hits:
            s = h["_source"]
            if not set(s.get("sics") or []) & set(SICS):
                continue
            acc, doc = h["_id"].split(":", 1)
            rows.append(dict(acc=acc, doc=doc, cik=int(s["ciks"][0]), n_ciks=len(s["ciks"]),
                             name=(s.get("display_names") or [""])[0], file_date=s.get("file_date"),
                             form=s.get("form"), file_type=s.get("file_type") or "",
                             items=",".join(s.get("items") or []), sic=",".join(s.get("sics") or []),
                             period=s.get("period_ending")))
        done[key] = [tot, len(ids), len(bad)]
        pd.DataFrame(rows).drop_duplicates(["acc", "doc"]).to_parquet(fn, index=False)
        json.dump(done, open(done_fn, "w"))
        print("fts", key, tot, len(ids), flush=True)
    d = pd.read_parquet(fn)
    short = {k: v for k, v in done.items() if v[0] != v[1] or v[2]}
    print("fts documents", len(d), "filings", d.acc.nunique(), "ciks", d.cik.nunique(), "incomplete", short)
    print(d.sic.value_counts().head(8).to_string())
    return d


# ------------------------------------------------------------------ step 2: documents and the text rule
def _strip_html(x):
    x = re.sub(r"(?is)<(script|style).*?</\1>", " ", x)
    x = re.sub(r"(?s)<[^>]+>", " ", x)
    x = x.replace("&nbsp;", " ").replace("&#160;", " ").replace("&amp;", "&").replace("&#8217;", "'")
    x = x.replace("&#8220;", '"').replace("&#8221;", '"').replace("&rsquo;", "'")
    x = re.sub(r"&#\d+;|&#x[0-9a-fA-F]+;|&[a-z]+;", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def doc_text(cik, acc, doc):
    fn = cpath("docs", acc + "_" + doc.replace("/", "_") + ".txt")
    if os.path.exists(fn):
        return open(fn, encoding="utf-8", errors="replace").read()
    r = sec_get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}")
    txt = ""
    if r is not None:
        raw = r.content
        if raw[:4] == b"%PDF":
            txt = ""
        else:
            txt = _strip_html(raw.decode("utf-8", errors="replace"))
    open(fn, "w", encoding="utf-8").write(txt)
    return txt


SA_RE = re.compile(r"strategic\s+alternatives?", re.I)
# (a) the document says the company is starting or running a review: an action word within 200 characters before
#     "strategic alternatives", or "process"/"review" within 60 characters after it
ACT_RE = re.compile(r"\b(explor\w+|evaluat\w+|review\w*|assess\w+|pursu\w+|consider\w+|identif\w+|initiat\w+|"
                    r"commenc\w+|conduct\w+|undertak\w+|seek\w*|process|engag\w+|retain\w+|examin\w+|"
                    r"range of|full range|potential)\b", re.I)
AFTER_RE = re.compile(r"\b(process|review|including|such as|which may include|that may include)\b", re.I)
# a mention does not count when it is about one product, programme or unit ("strategic alternatives for the
# XYZ-002 program", "... to support the further development of ..."), or when it reports a finished review
# ("following a comprehensive review of strategic alternatives")
ASSET_RE = re.compile(r"^\W{0,3}((for|with respect to|related to|regarding|relating to)\s+(?!the company\b|our company|"
                      r"the business\b|its business\b|our business\b|the company's business|maximi|enhanc|increas|"
                      r"creating|stockholders|shareholders|value)|to (support|advance|fund|finance|continue) )", re.I)
DONE_RE = re.compile(r"\b(following|after|conducted|completed|concluded|conclusion of|culminat\w+|result of|"
                     r"outcome of)\b[^.]{0,90}$", re.I)
# (b) a failed or stopped programme, or the wind-down of the business
STOP_RE = re.compile(
    r"\b(discontinu\w+|workforce reduction|reduction[- ]in[- ]force|reduction in (its |the |our )?(workforce|"
    r"headcount)|reduc\w+ (its |the |our )?(workforce|headcount)|wind[- ]down|winding down|wound down|liquidat\w+|"
    r"dissolution|reverse merger|did not meet|failed to meet|did not achieve|failed to achieve|"
    r"(halt|cease|ceasing|ceased|suspend|suspended|suspending|terminat\w+|paus\w+|stop\w*) [^.]{0,80}"
    r"(development|trial|study|studies|program|programme|programs|enrollment|operations))\b", re.I)
# documents that are about somebody else's review or a boilerplate risk list do not need special handling: rule
# (a) requires the action word next to the phrase, and the 18-month rule keeps the first such 8-K of a company


def score_doc(txt):
    """Text rule on one document. Returns (n_sa, announce, stop_terms)."""
    n_sa, ann = 0, False
    for m in SA_RE.finditer(txt):
        n_sa += 1
        before = txt[max(0, m.start() - 200):m.start()]
        after = txt[m.end():m.end() + 60]
        if ASSET_RE.search(txt[m.end():m.end() + 80]) or DONE_RE.search(txt[max(0, m.start() - 100):m.start()]):
            continue
        if ACT_RE.search(before) or AFTER_RE.search(after):
            ann = True
    stops = sorted(set(re.sub(r"\s+", " ", m.group(1).lower())[:40] for m in STOP_RE.finditer(txt)))
    return n_sa, ann, stops


def fetch_docs(workers=4):
    """Download every search hit of type 8-K (main document) or EX-99.* and apply the text rule."""
    d = pd.read_parquet(cpath("fts_hits.parquet"))
    d = d[(d.form == "8-K") & (d.file_type.str.upper().str.startswith("EX-99") | (d.file_type.str.upper() == "8-K"))]
    d = d.reset_index(drop=True)
    print("documents to read", len(d), flush=True)

    def one(r):
        try:
            txt = doc_text(r.cik, r.acc, r.doc)
        except RuntimeError as e:
            print("doc err", r.acc, r.doc, str(e)[:80], flush=True)
            txt = ""
        n_sa, ann, stops = score_doc(txt)
        i = SA_RE.search(txt)
        snip = txt[max(0, i.start() - 220):i.end() + 120] if i else ""
        return dict(n_chars=len(txt), n_sa=n_sa, announce=ann, stops=";".join(stops), n_stops=len(stops), snippet=snip)
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, d.itertuples(index=False)))
    d = pd.concat([d, pd.DataFrame(out)], axis=1)
    d["qual"] = (d.n_sa > 0) & d.announce & (d.n_stops > 0)
    d.to_parquet(cpath("docs_scored.parquet"), index=False)
    print("documents", len(d), "with phrase", int((d.n_sa > 0).sum()), "qualifying", int(d.qual.sum()),
          "filings qualifying", d[d.qual].acc.nunique(), "ciks", d[d.qual].cik.nunique(), flush=True)
    return d


# ------------------------------------------------------------------ step 3: filing lists and acceptance times
def fetch_submissions(ciks=None):
    """Full filing list of each company (data.sec.gov submissions JSON with the older pages): accession, form,
    acceptance time (UTC in the JSON, stored as New York wall-clock), filing date, report date, 8-K items,
    primary document. Also the header (name, former names, SIC, tickers)."""
    if ciks is None:
        d = pd.read_parquet(cpath("docs_scored.parquet"))
        ciks = sorted(d[d.qual].cik.unique())
    fn = cpath("filings.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame()
    done = set(have.cik.unique()) if len(have) else set()
    todo = [int(c) for c in ciks if int(c) not in done]
    print("submissions to fetch", len(todo), flush=True)

    def one(c):
        r = sec_get(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
        if r is None:
            return None
        j = r.json()
        hdr = {k: j.get(k) for k in ("name", "formerNames", "sic", "sicDescription", "tickers", "exchanges",
                                     "category", "stateOfIncorporation")}
        json.dump(hdr, open(cpath("sub", f"{c}.json"), "w"))
        blocks = [j["filings"]["recent"]]
        for fl in j["filings"].get("files", []):
            if fl.get("filingTo", "9999") >= "2014-01-01":
                r2 = sec_get("https://data.sec.gov/submissions/" + fl["name"])
                if r2 is not None:
                    blocks.append(r2.json())
        parts = [pd.DataFrame({"acc": b["accessionNumber"], "form": b["form"], "accepted": b["acceptanceDateTime"],
                               "fdate": b["filingDate"], "report": b["reportDate"], "items": b["items"],
                               "pdoc": b["primaryDocument"]}) for b in blocks]
        x = pd.concat(parts, ignore_index=True)
        x = x[x.fdate >= "2014-01-01"].copy()
        x["cik"] = c
        return x
    for i in range(0, len(todo), 100):
        with ThreadPoolExecutor(4) as ex:
            res = [x for x in ex.map(one, todo[i:i + 100]) if x is not None]
        have = pd.concat([have] + res, ignore_index=True)
        have.to_parquet(fn, index=False)
        print("submissions", min(i + 100, len(todo)), "/", len(todo), flush=True)
    return have


def filings():
    f = pd.read_parquet(cpath("filings.parquet")).drop_duplicates("acc")
    f["ts"] = pd.to_datetime(f.accepted, errors="coerce", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    return f


def sub_header(cik):
    fn = cpath("sub", f"{int(cik)}.json")
    return json.load(open(fn)) if os.path.exists(fn) else {}


def name_at(sub, date):
    for f in sub.get("formerNames") or []:
        a, b = pd.Timestamp(f["from"][:10]), pd.Timestamp(f["to"][:10])
        if a <= date < b:
            return f["name"]
    return sub.get("name") or ""


# ------------------------------------------------------------------ step 4: events (text rule + 18-month rule)
def build_events():
    """One row per qualifying 8-K filing (any of its 8-K / EX-99 documents passes the text rule), with the
    acceptance time; `first` marks the first qualifying 8-K of the company in 548 calendar days."""
    d = pd.read_parquet(cpath("docs_scored.parquet"))
    f = filings()
    q = d[d.qual].sort_values(["acc", "file_type"])
    g = q.groupby("acc").agg(cik=("cik", "first"), fts_name=("name", "first"), file_date=("file_date", "first"),
                             items=("items", "first"), sic=("sic", "first"),
                             docs=("doc", lambda x: ";".join(x)), doc_types=("file_type", lambda x: ";".join(x)),
                             stops=("stops", lambda x: ";".join(sorted(set(";".join(x).split(";"))))),
                             snippet=("snippet", "first")).reset_index()
    g = g.merge(f[["acc", "ts", "form"]], on="acc", how="left")
    miss = g.ts.isna()
    if miss.any():           # acceptance time from the SGML header of the filing
        for i in g.index[miss]:
            u = (f"https://www.sec.gov/Archives/edgar/data/{int(g.cik[i])}/{g.acc[i].replace('-', '')}/"
                 f"{g.acc[i]}-index.htm")
            r = sec_get(u)
            m = re.search(r"Accepted</div>\s*<div class=\"info\">([\d\- :]+)<", r.text) if r is not None else None
            if m:
                g.loc[i, "ts"] = pd.Timestamp(m.group(1))
    g["ts_src"] = np.where(miss, "index page", "submissions")
    g = g[g.ts.notna()].sort_values(["cik", "ts"]).reset_index(drop=True)
    # days since the first 8-K document of the company with the phrase at all (any document of the harvest, any
    # wording) in the 548 days before
    allp = pd.read_parquet(cpath("fts_hits.parquet")).merge(f[["acc", "ts"]], on="acc", how="left")
    allp["ts"] = allp.ts.fillna(pd.to_datetime(allp.file_date))
    prior = []
    for c, t in zip(g.cik, g.ts):
        x = allp[(allp.cik == c) & (allp.ts < t) & (allp.ts >= t - pd.Timedelta(days=GAP_DAYS))]
        prior.append((t - x.ts.min()).days if len(x) else 0)
    g["days_since_first_phrase_8k"] = prior
    # kept event: no kept event of the company in the 548 days before, and the phrase is new: no 8-K document of
    # the company with the phrase more than FRESH_DAYS before it inside those 548 days
    first, last = [], {}
    for c, t, st in zip(g.cik, g.ts, g.days_since_first_phrase_8k):
        ok = (c not in last or (t - last[c]).days > GAP_DAYS) and st <= FRESH_DAYS
        first.append(ok)
        if ok:
            last[c] = t
    g["first"] = first
    g["name_then"] = [name_at(sub_header(c), t.normalize()) for c, t in zip(g.cik, g.ts)]
    # the filing itself announces a definitive merger, a tender offer or an approved plan of liquidation (same
    # patterns as the exit trigger, on every harvested 8-K / EX-99 document of the filing): such a filing is not
    # the start of a review and is excluded from the rule
    dk = {}
    for r in d[d.acc.isin(set(g.acc[g["first"]]))].itertuples():
        k = score_exit_doc(doc_text(r.cik, r.acc, r.doc))
        dk[r.acc] = dk.get(r.acc, "") + k
    g["deal_in_event"] = g.acc.map(lambda a: "".join(sorted(set(dk.get(a, "")))))
    g.to_parquet(cpath("events_raw.parquet"), index=False)
    e = g[g["first"]]
    print("qualifying filings", len(g), "events (first in 18 months)", len(e), "ciks", e.cik.nunique())
    print(e.ts.dt.year.value_counts().sort_index().to_string())
    return g


# ------------------------------------------------------------------ step 5: XBRL company facts -> net cash
CASH_TAGS = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
             "Cash"]
ST_TAGS = ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
           "AvailableForSaleSecuritiesCurrent", "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
           "HeldToMaturitySecuritiesCurrent", "DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLossCurrent",
           "OtherShortTermInvestments", "TradingSecuritiesCurrent", "DebtSecuritiesCurrent",
           "EquitySecuritiesFvNiCurrent", "CertificatesOfDepositAtCarryingValue"]
LT_TAGS = ["MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
           "AvailableForSaleSecuritiesNoncurrent", "LongTermInvestments",
           "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent", "HeldToMaturitySecuritiesNoncurrent",
           "DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLossNoncurrent",
           "DebtSecuritiesNoncurrent"]
TOT_INV_TAGS = ["MarketableSecurities"]                       # unclassified balance sheets
COMBO_TAGS = ["CashCashEquivalentsAndShortTermInvestments"]   # cash + short-term investments in one line
LIAB_TAGS = ["Liabilities"]
LSE_TAGS = ["LiabilitiesAndStockholdersEquity"]
EQ_TAGS = ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity"]
TEMP_TAGS = ["TemporaryEquityCarryingAmountAttributableToParent", "TemporaryEquityCarryingAmount",
             "TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests",
             "RedeemableNoncontrollingInterestEquityCarryingAmount"]
PREF_LIQ_TAGS = ["PreferredStockLiquidationPreferenceValue", "TemporaryEquityLiquidationPreference"]
PREF_SH_TAGS = ["PreferredStockSharesOutstanding", "TemporaryEquitySharesOutstanding"]
WARRANT_TAGS = ["ClassOfWarrantOrRightOutstanding"]
WASO_TAGS = ["WeightedAverageNumberOfSharesOutstandingBasic", "WeightedAverageNumberOfSharesOutstandingBasicAndDiluted"]
OCF_TAGS = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
PERIODIC = ("10-Q", "10-K", "10-KT", "10-QT")


def fetch_facts(ciks=None):
    if ciks is None:
        e = pd.read_parquet(cpath("events_raw.parquet"))
        ciks = sorted(e[e["first"]].cik.unique())

    def one(c):
        fn = cpath("facts", f"{int(c)}.json")
        if os.path.exists(fn):
            return
        r = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(c):010d}.json", timeout=180)
        open(fn, "wb").write(r.content if r is not None else b"{}")
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, ciks))
    print("company facts", len(ciks), flush=True)


def _facts(cik):
    fn = cpath("facts", f"{int(cik)}.json")
    j = json.load(open(fn)) if os.path.exists(fn) else {}
    return j.get("facts", {})


def _unit(facts, ns, tag, unit):
    return (((facts.get(ns) or {}).get(tag) or {}).get("units") or {}).get(unit) or []


def net_cash_at(cik, cutoff, flist):
    """Balance sheet of the last 10-Q / 10-K accepted by EDGAR before `cutoff` (a New York timestamp) and the cover
    page share count of that filing. Returns a dict of inputs; net_cash is NaN when the filing has no XBRL cash or
    liability facts."""
    facts = _facts(cik)
    # latest balance date first (a transition report filed later for an older period must not win)
    x = flist[(flist.cik == cik) & flist.form.isin(PERIODIC) & (flist.ts < cutoff)].sort_values(["report", "ts"])
    out = dict(bs_acc="", bs_form="", bs_filed=pd.NaT, bs_end=pd.NaT)
    if not len(x) or not facts:
        return out
    # the latest periodic filing that carries XBRL balance facts (walk back at most 3 filings, 200 days)
    for r in x.iloc[::-1].head(3).itertuples():
        if (cutoff - r.ts).days > 200:
            break

        def val(tags, unit="USD", ns="us-gaap", end=None):
            """First tag in the list with a fact from this filing (at `end` when given)."""
            for t in tags:
                fs = [f for f in _unit(facts, ns, t, unit) if f.get("accn") == r.acc and (end is None or f["end"] == end)]
                if fs:
                    f = max(fs, key=lambda z: z["end"])
                    return f["val"], t, f["end"]
            return np.nan, "", None

        def vmax(tags, end):
            """Largest value over the tags at `end` (the tags overlap: the same balance is often tagged twice)."""
            best, used = np.nan, ""
            for t in tags:
                fs = [f["val"] for f in _unit(facts, "us-gaap", t, "USD") if f.get("accn") == r.acc and f["end"] == end]
                if fs and not (best >= max(fs)):
                    best, used = max(fs), t
            return best, used
        _, _, end = val(["Assets"] + LSE_TAGS + CASH_TAGS)
        if end is None:
            continue
        cash, cash_tag, _ = val(CASH_TAGS, end=end)
        st, st_tag = vmax(ST_TAGS, end)
        lt, lt_tag = vmax(LT_TAGS, end)
        tot, tot_tag = vmax(TOT_INV_TAGS, end)
        combo, _ = vmax(COMBO_TAGS, end)
        inv = np.nansum([st, lt])
        if tot > inv:
            inv, st_tag = tot, tot_tag
        cash_sec = np.nansum([cash, inv])
        if combo > cash_sec:                       # cash + short-term investments reported as one line only
            cash_sec = combo + (lt if lt > 0 else 0.0)
            cash_tag = COMBO_TAGS[0]
        liab, liab_tag, _ = val(LIAB_TAGS, end=end)
        temp, temp_tag = vmax(TEMP_TAGS, end)
        if not np.isfinite(liab):                  # total liabilities not tagged: total of liabilities and equity
            lse, _, _ = val(LSE_TAGS, end=end)     # minus equity minus temporary equity
            eq, _, _ = val(EQ_TAGS, end=end)
            if np.isfinite(lse) and np.isfinite(eq):
                liab, liab_tag = lse - eq - (temp if temp > 0 else 0.0), "LiabilitiesAndStockholdersEquity-Equity"
        pref_liq, _ = vmax(PREF_LIQ_TAGS, end)
        pref_sh = np.nan
        for t in PREF_SH_TAGS:
            fs = [f["val"] for f in _unit(facts, "us-gaap", t, "shares") if f.get("accn") == r.acc and f["end"] == end]
            if fs:
                pref_sh = np.nanmax([pref_sh, max(fs)])
        wfs = [f["val"] for f in _unit(facts, "us-gaap", WARRANT_TAGS[0], "shares") if f.get("accn") == r.acc and f["end"] == end]
        # cover page shares of this filing; when the filing has none, the newest cover fact filed before the cutoff
        sh = [f for f in _unit(facts, "dei", "EntityCommonStockSharesOutstanding", "shares") if f.get("accn") == r.acc]
        sh_src = "cover of the same filing"
        if not sh:
            sh = [f for f in _unit(facts, "dei", "EntityCommonStockSharesOutstanding", "shares")
                  if f.get("filed") and pd.Timestamp(f["filed"]) < cutoff.normalize()
                  and (cutoff - pd.Timestamp(f["filed"])).days < 300]
            sh_src = "cover of an earlier filing"
        shares, sh_date = np.nan, pd.NaT
        if sh:
            top = max(sh, key=lambda z: (z.get("filed", ""), z["end"]))
            same = [f for f in sh if f.get("filed") == top.get("filed") and f["end"] == top["end"]]
            shares, sh_date = float(sum(f["val"] for f in same)), pd.Timestamp(top["end"])   # share classes are summed
        # weighted average basic shares of the latest quarter in this filing (pre-funded warrants are included in
        # the basic count when they are exercisable for a nominal price)
        waso = np.nan
        for t in WASO_TAGS:
            fs = [f for f in _unit(facts, "us-gaap", t, "shares") if f.get("accn") == r.acc and f["end"] == end
                  and f.get("start")]
            if fs:
                waso = min(fs, key=lambda z: (pd.Timestamp(z["end"]) - pd.Timestamp(z["start"])).days)["val"]
                break
        # operating cash flow of the last two fiscal quarters, from the cumulative facts known at the cutoff
        q0, q1 = quarterly_ocf(facts, cutoff)
        pref = np.nanmax([temp, pref_liq]) if (np.isfinite(temp) or np.isfinite(pref_liq)) else 0.0
        out.update(bs_acc=r.acc, bs_form=r.form, bs_filed=r.ts, bs_end=pd.Timestamp(end), cash=cash, cash_tag=cash_tag,
                   st_inv=st, st_tag=st_tag, lt_inv=lt, lt_tag=lt_tag, cash_sec=cash_sec, liabilities=liab,
                   liab_tag=liab_tag, temp_equity=temp, pref_liq=pref_liq, pref_deduct=pref, pref_shares=pref_sh,
                   warrants=max(wfs) if wfs else np.nan, cover_shares=shares, cover_date=sh_date, cover_src=sh_src,
                   waso_basic=waso, ocf_q0=q0, ocf_q1=q1,
                   net_cash=cash_sec - liab - pref if np.isfinite(liab) and cash_sec > 0 else np.nan)
        return out
    return out


def quarterly_ocf(facts, cutoff):
    """Operating cash flow of the latest fiscal quarter and of the one before, from year-to-date facts filed
    before the cutoff (quarter = difference of consecutive year-to-date values with the same start)."""
    fs = []
    for t in OCF_TAGS:
        fs = [f for f in _unit(facts, "us-gaap", t, "USD")
              if f.get("start") and f.get("filed") and pd.Timestamp(f["filed"]) <= cutoff.normalize()
              and f.get("form") in PERIODIC]
        if fs:
            break
    if not fs:
        return np.nan, np.nan
    d = pd.DataFrame(fs)[["start", "end", "val", "filed"]]
    d["start"], d["end"] = pd.to_datetime(d.start), pd.to_datetime(d.end)
    d = d.sort_values("filed").drop_duplicates(["start", "end"], keep="last").sort_values(["start", "end"])
    q = []
    for s, g in d.groupby("start"):
        prev_end, prev_val = s, 0.0
        for r in g.itertuples():
            days = (r.end - prev_end).days
            if 60 <= days <= 120:
                q.append((r.end, r.val - prev_val))
            prev_end, prev_val = r.end, r.val
    q = pd.DataFrame(q, columns=["end", "ocf"]).drop_duplicates("end").sort_values("end")
    if not len(q):
        return np.nan, np.nan
    return q.ocf.iloc[-1], (q.ocf.iloc[-2] if len(q) > 1 else np.nan)


# ------------------------------------------------------------------ step 6: tickers and prices
F345_FN = os.path.join(ROOT, "data", "local", "awards220", "sec", "f345_tickers.parquet")   # built by study 220
PRICE_START = "2015-06-01"
FIRST_TS = "2016-01-20"        # events before this only feed the 18-month rule
BENCH = ["XBI", "BIL", "SPY"]


def first_events():
    g = pd.read_parquet(cpath("events_raw.parquet"))
    return g[g["first"] & (g.ts >= FIRST_TS)].reset_index(drop=True)


def f345_table():
    if not os.path.exists(F345_FN):
        import study220_federal_awards as s220
        s220.fetch_f345()
    f = pd.read_parquet(F345_FN)
    return f[~f.ticker.str.contains(".", regex=False)]


def ticker_candidates():
    """Symbols each company may have traded under: symbols it reported on Forms 3/4/5 (SEC insider data sets,
    2015q3-2026q3, per quarter), the current SEC ticker (submissions header and the search result's display
    name), and Alpaca assets whose name equals the SEC name at the time or today."""
    import study220_federal_awards as s220
    e = first_events()
    f = f345_table()
    f = f[f.cik.isin(set(e.cik))]
    fl = f.groupby(["cik", "ticker"]).n.sum().reset_index().sort_values("n", ascending=False)
    fl = fl.groupby("cik").ticker.apply(lambda x: list(x)[:6]).to_dict()
    al = pd.concat([pd.read_parquet(os.path.join(ROOT, "data", "local", f"alpaca_assets_{k}.parquet"))
                    [["symbol", "name", "exchange", "status"]] for k in ("inactive", "active")], ignore_index=True)
    al = al[al.symbol.str.match(r"^[A-Z]{1,5}$") & al.name.notna()].copy()
    al["n1"] = al.name.map(lambda x: s220.norm_name(x, share=True))
    a1 = al.groupby("n1").symbol.apply(list).to_dict()
    rows = []
    for cik, g in e.groupby("cik"):
        sub = sub_header(cik)
        cur = [t.replace("-", ".") for t in (sub.get("tickers") or [])]
        m = re.findall(r"\(([A-Z]{1,5}(?:, [A-Z]{1,5})*)\)", " ".join(g.fts_name))
        disp = [x for y in m for x in y.split(", ")]
        names = {s220.norm_name(sub.get("name") or "")} | {s220.norm_name(x) for x in g.name_then} | {
            s220.norm_name(x.get("name", "")) for x in (sub.get("formerNames") or [])}
        byname = [x for n in names if len(n) >= 4 for x in a1.get(n, [])]
        c = []
        for x in cur + fl.get(cik, []) + disp + byname:
            if re.match(r"^[A-Z]{1,5}$", x) and x not in c:
                c.append(x)
        rows.append(dict(cik=cik, cands=",".join(c), cur=",".join(cur), f345=",".join(fl.get(cik, [])),
                         byname=",".join(sorted(set(byname)))))
    t = pd.DataFrame(rows)
    t.to_parquet(cpath("tickers.parquet"), index=False)
    print("companies", len(t), "without any candidate", int((t.cands == "").sum()))
    return t


def _bars_req(g, adj, dash, start=PRICE_START):
    import alpaca_data as ad
    end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    p = dict(symbols=",".join(g), timeframe="1Day", start=start + "T00:00:00Z", end=end, limit=10000,
             adjustment=adj, feed="sip", sort="asc")
    if dash:
        p["asof"] = "-"            # no symbol mapping: each symbol as it traded on the day
    rows = []
    while True:
        j = ad.get("bars", p)
        for sym, bl in (j.get("bars") or {}).items():
            for x in bl:
                x["ticker"] = sym
            rows.extend(bl)
        if not j.get("next_page_token"):
            break
        p["page_token"] = j["next_page_token"]
    d = pd.DataFrame.from_records(rows)
    if len(d):
        d["date"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        d = d[["date", "ticker", "o", "h", "l", "c", "v"]]
    return d


def fetch_bars():
    """Daily bars for every candidate symbol and the benchmarks: raw, split-adjusted and split+dividend-adjusted,
    each with Alpaca's default symbol mapping (a symbol is followed through renames as of today) and with
    asof="-" (the symbol as it traded on each day)."""
    t = pd.read_parquet(cpath("tickers.parquet"))
    tick = sorted({x for c in t.cands for x in c.split(",") if x} | set(BENCH))
    for adj in ("raw", "split", "all"):
        for dash in (False, True):
            name = f"bars_{adj}{'_dash' if dash else ''}"
            fn = cpath(name + ".parquet")
            have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame()
            tried_fn = cpath(name + "_tried.json")
            tried = set(json.load(open(tried_fn))) if os.path.exists(tried_fn) else set()
            todo = [x for x in tick if x not in tried]
            groups = [todo[i:i + 20] for i in range(0, len(todo), 20)]

            def one(g):
                try:
                    return _bars_req(g, adj, dash)
                except RuntimeError as err:
                    print("bars err", g[:3], str(err)[:100], flush=True)
                    out = []
                    for x in g:
                        try:
                            out.append(_bars_req([x], adj, dash))
                        except RuntimeError:
                            pass
                    out = [o for o in out if len(o)]
                    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
            with ThreadPoolExecutor(3) as ex:
                parts = [p for p in ex.map(one, groups) if len(p)]
            if parts:
                have = pd.concat([have] + parts, ignore_index=True).drop_duplicates(["date", "ticker"], keep="last")
                have.sort_values(["ticker", "date"]).to_parquet(fn, index=False)
            json.dump(sorted(tried | set(todo)), open(tried_fn, "w"))
            print(name, len(have), have.ticker.nunique() if len(have) else 0, flush=True)


def panels(dash=False):
    P = {}
    for adj in ("raw", "split", "all"):
        b = pd.read_parquet(cpath(f"bars_{adj}{'_dash' if dash else ''}.parquet"))
        for k in ("o", "h", "l", "c", "v"):
            if adj != "raw" and k in ("h", "l", "v"):
                continue
            P[adj + "_" + k] = b.pivot(index="date", columns="ticker", values=k)
    cal = pd.read_parquet(cpath("bars_all.parquet"), filters=[("ticker", "==", "XBI")]).date.sort_values()
    cal = pd.DatetimeIndex(cal.values)
    for k in P:
        P[k] = P[k].reindex(cal)
    return P, cal


def event_days(ts, cal):
    """(condition day index, entry day index) for a filing accepted at ts (New York wall-clock).
    Condition day: the first trading day whose 16:00 close is after ts. Entry day: the first trading day whose
    09:30 open is at or after ts (the first full session after the filing is public)."""
    d = ts.normalize()
    i = int(np.searchsorted(cal.values, np.datetime64(d)))
    on_day = i < len(cal) and cal[i] == d
    mins = ts.hour * 60 + ts.minute + ts.second / 60.0
    ic = i if (not on_day or mins < 16 * 60) else i + 1
    ie = i if (not on_day or mins <= 9 * 60 + 30) else i + 1
    return ic, ie


def resolve_prices():
    """Attach to every first event: condition and entry day, the symbol the company traded under, which price
    series is the company's, net cash inputs, market value and the ratio. No return is computed here."""
    import core
    e = first_events()
    fl = filings()
    tk = pd.read_parquet(cpath("tickers.parquet")).set_index("cik")
    P, cal = panels()
    PD, _ = panels(dash=True)
    XR, RC = PD["raw_c"], P["raw_c"]
    f = f345_table()
    f["qi"] = f.q.str[:4].astype(int) * 4 + f.q.str[5].astype(int) - 1
    fq = f[f.cik.isin(set(e.cik))].groupby(["cik", "ticker"]).qi.apply(set).to_dict()
    n = len(cal)
    rows = []
    for r in e.itertuples():
        ic, ie = event_days(r.ts, cal)
        out = dict(ic=ic, ie=ie, cond_day=cal[ic] if ic < n else pd.NaT, entry_day=cal[ie] if ie < n else pd.NaT,
                   ticker="", series="", traded_as="", tick_how="")
        cl = [x for x in (tk.cands.get(r.cik, "") or "").split(",") if x]
        cur = [x for x in (tk.cur.get(r.cik, "") or "").split(",") if x]
        if 12 <= ic < n and ie < n:
            qe = r.ts.year * 4 + (r.ts.month - 1) // 3
            live = [t for t in cl if t in XR.columns and np.isfinite(XR[t].iloc[ic])
                    and np.isfinite(XR[t].iloc[ic - 11:ic]).sum() >= 9]
            near = {t: min(abs(q - qe) for q in fq[(int(r.cik), t)]) for t in cl if (int(r.cik), t) in fq}
            t2 = next((t for t in live if near.get(t, 99) <= 3), "")
            how = "form345 within 3 quarters" if t2 else ""
            if not t2 and not any(v <= 3 for v in near.values()):
                t2 = next((t for t in live if t in cur), "")
                how = "current SEC ticker" if t2 else ""
                if not t2 and len(live) == 1:
                    t2, how = live[0], "only candidate with bars"
            if t2:
                px2 = XR[t2].iloc[ic]
                # mapped series of a candidate that equals the as-traded closes on the condition day and the day
                # before; the one that runs longest wins (the mapped series of an old symbol stops at a rename,
                # the mapped series of the company's later symbol carries the whole history)
                got, kind, best = "", "", -1
                for t in [t2] + [x for x in cl if x != t2]:
                    if t in RC.columns and np.isfinite(RC[t].iloc[ic]) and abs(RC[t].iloc[ic] / px2 - 1) < 0.005 \
                            and np.isfinite(RC[t].iloc[ic - 1]) and abs(RC[t].iloc[ic - 1] / XR[t2].iloc[ic - 1] - 1) < 0.005:
                        lastbar = int(np.where(np.isfinite(RC[t].values))[0][-1])
                        if lastbar > best:
                            got, kind, best = t, "mapped", lastbar
                if not got:
                    got, kind = t2, "unmapped"
                out.update(ticker=got, series=kind, traded_as=t2, tick_how=how)
        cutoff = (cal[ic] if ic < n else r.ts.normalize()) + pd.Timedelta(hours=16)
        nc = net_cash_at(r.cik, cutoff, fl)
        out.update(nc)
        if out["ticker"]:
            Q = P if out["series"] == "mapped" else PD
            t = out["ticker"]
            raw, spl = Q["raw_c"][t], Q["split_c"][t]
            k = (spl / raw).ffill().bfill()
            px = raw.iloc[ic]
            out["px_cond"] = px
            sh = nc.get("cover_shares", np.nan)
            cd = nc.get("cover_date", pd.NaT)
            kf = 1.0
            if np.isfinite(sh) and pd.notna(cd):
                j = min(int(np.searchsorted(cal.values, np.datetime64(cd))), n - 1)
                kf = float(k.iloc[ic] / k.iloc[j]) if np.isfinite(k.iloc[j]) and k.iloc[j] > 0 else 1.0
            out["split_factor_cover_to_event"] = kf
            w = nc.get("waso_basic", np.nan)
            # weighted average basic shares above the cover count (up to 3x): pre-funded warrants assumed
            use_w = np.isfinite(w) and np.isfinite(sh) and 1.0 * sh < w <= 3.0 * sh
            out["shares_basis"] = "weighted average basic (above cover count)" if use_w else "cover"
            out["shares_used"] = (w if use_w else sh) * kf
            out["mkt_value"] = px * out["shares_used"]
            out["mkt_value_cover"] = px * sh * kf
            out["ratio"] = out["mkt_value"] / nc["net_cash"] if nc.get("net_cash", np.nan) > 0 else np.nan
            rc = Q["raw_c"][t].iloc[max(ie - 20, 0):ie]
            dv = rc * Q["raw_v"][t].iloc[max(ie - 20, 0):ie]
            lr = np.diff(np.log(Q["all_c"][t].iloc[max(ie - 21, 0):ie].dropna().values))
            out["px_prev"] = Q["raw_c"][t].ffill().iloc[ie - 1]
            out["adv20"] = float(np.nanmedian(dv)) if np.isfinite(dv).any() else np.nan
            out["vol20"] = float(np.std(lr, ddof=1)) if len(lr) > 2 else np.nan
            out["zero_vol_days20"] = int((Q["raw_v"][t].iloc[max(ie - 20, 0):ie].fillna(0) == 0).sum())
        rows.append(out)
    x = pd.concat([e, pd.DataFrame(rows)], axis=1)
    x["cond"] = (x.ratio < MAX_RATIO) & (x.net_cash >= MIN_NET_CASH) & (x.deal_in_event == "")
    x["hs_model_bp"] = core.half_spread_model(x.adv20.fillna(2e5).values, x.px_prev.fillna(1.0).values,
                                              x.vol20.fillna(0.05).values, "15:45")
    x["year"] = x.ts.dt.year
    x.to_parquet(cpath("events.parquet"), index=False)
    return x


def count_report(x=None):
    x = pd.read_parquet(cpath("events.parquet")) if x is None else x
    g = x.groupby("year").agg(events=("acc", "size"), with_price=("ticker", lambda s: int((s != "").sum())),
                              with_net_cash=("net_cash", lambda s: int(s.notna().sum())),
                              both=("ratio", lambda s: int(s.notna().sum())), cond=("cond", "sum"))
    print(g.to_string())
    print("total", len(x), "priced", int((x.ticker != "").sum()), "net cash", int(x.net_cash.notna().sum()),
          "condition met", int(x.cond.sum()), "unmapped series", int((x.series == "unmapped").sum()))
    return g


# ------------------------------------------------------------------ step 7: later deal / liquidation filings
EXIT_Q = ('"agreement and plan of merger" OR "merger agreement" OR "tender offer" OR "plan of liquidation" OR '
          '"plan of dissolution" OR "plan of complete liquidation" OR "definitive agreement"')
EXIT_WINDOW = 300          # calendar days after the entry day searched for a later filing (covers the 180-day hold)
NEG_RE = re.compile(r"no assurance|not assure|whether|unless|until|\bif\b|in the event|\bmay\b|might|could|would|"
                    r"intends? to|expects? to|plans? to|seek|potential|possible|prior to|before|alternatives|"
                    r"such as|including|rather than|there can be|not yet|has not|have not|did not|does not|within|upon", re.I)
DEAL_M = re.compile(
    r"(entered into|entry into|has signed|have signed|\bsigned|executed|signing of|execution of)[^.;]{0,200}?"
    r"\b(agreement and plan of merger|definitive merger agreement|merger agreement|"
    r"definitive agreement[^.;]{0,160}?(merge|merger|acquire|acquired|acquisition|combination|combine)|"
    r"business combination agreement|arrangement agreement|scheme implementation|"
    r"(share|stock) (purchase|exchange) agreement[^.;]{0,160}?(all of the (issued and )?outstanding|acquire))", re.I)
DEAL_T = re.compile(r"(commenc\w+|launch\w+)[^.;]{0,200}?\btender offer|"
                    r"\btender offer[^.;]{0,200}?(to (acquire|purchase) (all|up to)|for all (of the )?(issued and )?outstanding)",
                    re.I)
DEAL_L = re.compile(r"(approv\w+|adopt\w+)[^.;]{0,240}?\bplan of (complete )?(liquidation|dissolution)|"
                    r"\bplan of (complete )?(liquidation|dissolution)[^.;]{0,160}?(was|has been|were) (unanimously )?"
                    r"(approved|adopted)", re.I)
REV_RE = re.compile(r"reverse merger|combined company|pre-merger|will own approximately|expected to own approximately|"
                    r"concurrent (private )?(financing|placement)|private placement", re.I)
CASH_RE = re.compile(r"per share in cash|in cash,? without interest|cash tender offer|contingent value right|\bCVR\b|"
                     r"all-cash|all cash", re.I)


def score_exit_doc(txt):
    """Which exit announcement a document makes: '', or a combination of M (definitive merger agreement entered),
    T (tender offer), L (plan of liquidation or dissolution approved). A match is dropped when a conditional or
    negative word stands in the 110 characters before it."""
    kinds = ""
    for code, rx in (("M", DEAL_M), ("T", DEAL_T), ("L", DEAL_L)):
        for m in rx.finditer(txt):
            if NEG_RE.search(txt[max(0, m.start() - 110):m.start()]):
                continue
            kinds += code
            break
    return kinds


def fetch_exits():
    """For every priced first event: 8-K documents of the company in the 300 calendar days after the entry day
    that the full-text search returns for the deal / liquidation phrases; the 8-K body and EX-99 documents are
    read and scored; a document of type EX-2.x (plan of acquisition, merger or liquidation) that the search
    returned also counts. The first such filing accepted after the event filing is the exit trigger."""
    x = pd.read_parquet(cpath("events.parquet"))
    x = x[x.ticker != ""].reset_index(drop=True)
    fl = filings().set_index("acc")
    rows = []

    def one(r):
        a = r.entry_day.strftime("%Y-%m-%d")
        b = (r.entry_day + pd.Timedelta(days=EXIT_WINDOW)).strftime("%Y-%m-%d")
        fn = cpath("fts_exit", f"{int(r.cik)}_{a}.json")
        if os.path.exists(fn):
            hits = json.load(open(fn))
        else:
            hits, tot = fts_all(EXIT_Q, a, b, f"&ciks={int(r.cik):010d}")
            hits = [dict(id=h["_id"], ciks=h["_source"].get("ciks"), file_date=h["_source"].get("file_date"),
                         form=h["_source"].get("form"), file_type=h["_source"].get("file_type") or "",
                         items=h["_source"].get("items") or []) for h in hits]
            json.dump(hits, open(fn, "w"))
        out = []
        for h in hits:
            if f"{int(r.cik):010d}" not in (h["ciks"] or []) or h["form"] != "8-K":
                continue                                  # the cache ignored the company filter, or an amendment
            acc, doc = h["id"].split(":", 1)
            if acc == r.acc:
                continue
            ft = h["file_type"].upper()
            kinds = ""
            if ft.startswith("EX-2"):
                kinds = "X"
            elif ft.startswith("EX-99") or ft == "8-K":
                try:
                    txt = doc_text(r.cik, acc, doc)
                except RuntimeError:
                    txt = ""
                kinds = score_exit_doc(txt)
                if kinds:
                    kinds += ("r" if REV_RE.search(txt) else "") + ("c" if CASH_RE.search(txt) else "")
            ts = fl.ts.get(acc, pd.NaT)
            if pd.isna(ts):
                ts = pd.Timestamp(h["file_date"]) + pd.Timedelta(hours=17)       # not in the filing list: after close
            out.append(dict(ev_acc=r.acc, cik=r.cik, x_acc=acc, x_doc=doc, x_type=ft, x_items=",".join(h["items"]),
                            x_ts=ts, kinds=kinds))
        return out
    with ThreadPoolExecutor(4) as ex:
        for o in ex.map(one, list(x.itertuples())):
            rows.extend(o)
    d = pd.DataFrame(rows, columns=["ev_acc", "cik", "x_acc", "x_doc", "x_type", "x_items", "x_ts", "kinds"])
    d.to_parquet(cpath("exit_docs.parquet"), index=False)
    # one row per later filing: union of the kinds of its documents
    g = d[d.kinds != ""].groupby(["ev_acc", "x_acc"]).agg(
        cik=("cik", "first"), x_ts=("x_ts", "first"), x_items=("x_items", "first"),
        kinds=("kinds", lambda k: "".join(sorted(set("".join(k))))), docs=("x_doc", lambda k: ";".join(k))).reset_index()
    ev_ts = x.set_index("acc").ts
    g = g[g.x_ts > g.ev_acc.map(ev_ts)].sort_values(["ev_acc", "x_ts"])
    g.to_parquet(cpath("exit_filings.parquet"), index=False)
    print("events searched", len(x), "hit documents", len(d), "trigger filings", len(g), "events with a trigger",
          g.ev_acc.nunique(), flush=True)
    return g


def exit_kind(kinds):
    """Label for the report (information only). Plan of liquidation alone = liquidation plan; tender offer, or
    cash / CVR wording without combined-company wording = offer; combined-company wording without a tender
    offer = merger for stock (reverse mergers and stock deals); other merger agreements = offer."""
    k = set(kinds)
    if "L" in k and not k & set("MTX"):
        return "liquidation plan"
    if "T" in k or ("c" in k and "r" not in k):
        return "offer"
    if "r" in k:
        return "merger for stock (reverse merger or stock deal)"
    if "L" in k and "M" not in k:
        return "liquidation plan"
    return "offer"


DEAL_FORMS = ("SC TO-T", "SC TO-C", "SC TO-I", "SC 14D9", "SC14D9C", "PREM14A", "DEFM14A", "PREM14C", "DEFM14C",
              "S-4", "425", "SC 13E3")


# ------------------------------------------------------------------ step 8: trades, costs, book, statistics
def cl_t(x, cl):
    """Mean, t (standard error clustered by cl), n."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    x, cl = x[ok], np.asarray(cl)[ok]
    n = len(x)
    if n < 3:
        return (x.mean() if n else np.nan), np.nan, n
    m = x.mean()
    s = pd.Series(x - m).groupby(pd.Series(cl).values).sum()
    G = len(s)
    se = np.sqrt((s ** 2).sum() * G / max(G - 1, 1)) / n
    return m, (m / se if se > 0 else np.nan), n


def trade_paths(x, hold=HOLD, entry="close", use_triggers=True):
    """Entry, exit and returns for every priced event (no condition, no book). Columns are suffixed by the
    caller. entry: 'close' of the entry day or its 'open'."""
    import core
    P, cal = panels()
    PD, _ = panels(dash=True)
    n = len(cal)
    g = pd.read_parquet(cpath("exit_filings.parquet")) if use_triggers else pd.DataFrame(columns=["ev_acc"])
    trig = {a: d.iloc[0] for a, d in g.groupby("ev_acc")}
    xbi_c, xbi_o = P["all_c"]["XBI"].values, P["all_o"]["XBI"].values
    bil_c, bil_o = P["all_c"]["BIL"].values, P["all_o"]["BIL"].values
    rows = []
    for r in x.itertuples():
        o = dict(status="no price", exit_reason="", entry_px=np.nan, exit_px=np.nan, exit_day=pd.NaT, days_held=np.nan,
                 ret=np.nan, xbi=np.nan, bil=np.nan, cost_in_bp=np.nan, cost_out_bp=np.nan, net=np.nan,
                 net_excess=np.nan, x_acc="", x_kinds="", x_ts=pd.NaT, entry_raw=np.nan, exit_raw=np.nan)
        if not r.ticker or not (r.ie < n):
            rows.append(o)
            continue
        Q = P if r.series == "mapped" else PD
        t = r.ticker
        c, op = Q["all_c"][t].values, Q["all_o"][t].values
        rawc, rawv = Q["raw_c"][t].values, Q["raw_v"][t].values
        ie = int(r.ie)
        p0 = c[ie] if entry == "close" else op[ie]
        if not np.isfinite(p0) or not (rawv[ie] > 0):
            o["status"] = "no trade on the entry day"
            rows.append(o)
            continue
        ix, reason = ie + hold, "time limit"
        tr = trig.get(r.acc)
        if tr is not None:
            ic2, _ = event_days(tr.x_ts, cal)
            i2 = max(ic2 + 1, ie + 1)
            if i2 <= ix:
                ix, reason = i2, exit_kind(tr.kinds)
                o.update(x_acc=tr.x_acc, x_kinds=tr.kinds, x_ts=tr.x_ts)
        ok = np.where(np.isfinite(c[ie:]))[0] + ie
        last = int(ok[-1])
        if ix > n - 1 and last >= n - 6:
            o["status"] = "open (exit after the data end)"
            rows.append(o)
            continue
        if last < ix:
            ix, reason = last, "last trade (stopped trading on the exchange)"
        j = ix
        while not np.isfinite(c[j]):             # no trade on the exit day: the last price before it
            j -= 1
        b0 = (xbi_c[ie], bil_c[ie]) if entry == "close" else (xbi_o[ie], bil_o[ie])
        ret = c[j] / p0 - 1
        # cost model inputs known before each order: 20 trading days up to the day before
        def hs_at(k):
            rc, rv = rawc[max(k - 20, 0):k], rawv[max(k - 20, 0):k]
            dv = rc * rv
            lr = np.diff(np.log(c[max(k - 21, 0):k][np.isfinite(c[max(k - 21, 0):k])]))
            px = pd.Series(rawc[:k]).ffill().values[-1] if k > 0 else np.nan
            adv = np.nanmedian(dv) if np.isfinite(dv).any() else 2e5
            vol = np.std(lr, ddof=1) if len(lr) > 2 else 0.05
            return float(core.half_spread_model(adv, px if np.isfinite(px) else 1.0, vol if vol > 0 else 0.05, "15:45")), adv, px
        hs_in, adv_in, px_in = hs_at(ie)
        hs_out, _, _ = hs_at(ix)
        cin = 1.3 + 0.1 * hs_in + 2.5
        cout = hs_out + 2.3
        net = (1 + ret) * (1 - cout / 1e4) / (1 + cin / 1e4) - 1
        xb = xbi_c[ix] / b0[0] - 1
        o.update(status="done", exit_reason=reason, entry_px=p0, exit_px=c[j], exit_day=cal[ix], days_held=ix - ie,
                 ret=ret, xbi=xb, bil=bil_c[ix] / b0[1] - 1, cost_in_bp=cin, cost_out_bp=cout, net=net,
                 net_excess=net - xb, entry_raw=rawc[ie], exit_raw=rawc[j], hs_in_bp=hs_in, hs_out_bp=hs_out,
                 adv_in=adv_in, px_in=px_in, ix=ix)
        rows.append(o)
    return pd.DataFrame(rows, index=x.index)


def book(tr, max_open=MAX_OPEN):
    """First come, first served: an event is taken when fewer than max_open positions are open at its entry
    close (a position whose exit day is on or before that day has been sold). Returns a boolean Series."""
    tr = tr.sort_values(["entry_day", "ts"])
    open_exits, taken = [], {}
    for i, r in tr.iterrows():
        open_exits = [d for d in open_exits if d > r.entry_day]
        if len(open_exits) < max_open:
            taken[i] = True
            open_exits.append(r.exit_day)
        else:
            taken[i] = False
    return pd.Series(taken).reindex(tr.index)


def stats(tr, label, years=None):
    v = tr.net_excess.values
    m, t, n = cl_t(v, tr.entry_day.dt.to_period("M").astype(str).values)
    d = dict(set=label, n=n, mean_net_excess=m, median_net_excess=np.nanmedian(v) if n else np.nan, t_month=t,
             win_rate=float((v > 0).mean()) if n else np.nan, mean_raw=tr.ret.mean(), median_raw=tr.ret.median(),
             mean_net=tr.net.mean(), mean_xbi=tr.xbi.mean(), mean_net_vs_bil=(tr.net - tr.bil).mean(),
             median_net_vs_bil=(tr.net - tr.bil).median(), mean_days=tr.days_held.mean(),
             cost_rt_bp=(tr.cost_in_bp + tr.cost_out_bp).mean())
    if years:
        d["usd_year_excess"] = POSITION * np.nansum(v) / years
        d["usd_year_net"] = POSITION * tr.net.sum() / years
        d["usd_year_vs_bil"] = POSITION * (tr.net - tr.bil).sum() / years
    return d


TEST_START = "2016-02-01"
FROZEN = {
    "study": 223,
    "written": "before any return of any event was computed (prices were read only for the market value on the "
               "condition day, the 20-day dollar volume and the split factor)",
    "event": {
        "source": "EDGAR full-text search, phrase \"strategic alternatives\", form 8-K (amendments excluded), "
                  "registrant SIC 2834 / 2835 / 2836 / 8731, filed 2014-07-01 .. 2026-12-31",
        "text_rule": "a document of the filing (8-K body or an EX-99.* exhibit) must (a) contain 'strategic "
                     "alternative(s)' with an action word (ACT_RE) in the 200 characters before it or "
                     "process/review/including wording (AFTER_RE) in the 60 characters after it, and (b) contain a "
                     "stop word (STOP_RE: discontinu*, workforce reduction, reduction in force, wind down, "
                     "liquidat*, dissolution, reverse merger, did not / failed to meet or achieve, "
                     "halt/cease/suspend/terminate/pause/stop ... development/trial/study/program/enrollment/"
                     "operations). The regular expressions in src/study223_biotech_net_cash.py are the rule.",
        "not_counted": "a mention about one product, programme or unit (ASSET_RE in the 80 characters after the "
                       "phrase) or about a finished review (DONE_RE in the 100 characters before it)",
        "first_rule": "first qualifying 8-K of the company with no kept event in the 548 calendar days before, and "
                      "no 8-K document of the company with the phrase more than 10 days before it inside those "
                      "548 days (the phrase must be new)",
        "excluded": "the event filing itself announces a definitive merger, a tender offer or an approved plan of "
                    "liquidation or dissolution (DEAL_M / DEAL_T / DEAL_L on its harvested documents)",
        "time": "EDGAR acceptance timestamp (data.sec.gov submissions JSON, UTC, converted to New York time)",
    },
    "condition": {
        "condition_day": "first trading day whose 16:00 close is after the acceptance time",
        "net_cash": "from the 10-Q / 10-K (10-KT, 10-QT) with the latest report date among those accepted before "
                    "16:00 of the condition day (not older than 200 days), facts of that accession at its balance "
                    "date: cash (first of CASH_TAGS) + short-term investments "
                    "(largest of ST_TAGS) + long-term marketable securities (largest of LT_TAGS), or "
                    "MarketableSecurities / CashCashEquivalentsAndShortTermInvestments when larger; minus total "
                    "liabilities (Liabilities, else liabilities-and-equity minus equity minus temporary equity); "
                    "minus temporary equity or the preferred liquidation preference (the larger) when tagged",
        "shares": "dei:EntityCommonStockSharesOutstanding of that filing (share classes summed; else the newest "
                  "cover fact filed in the 300 days before), multiplied by the split factor between the cover date "
                  "and the condition day; replaced by the weighted average basic share count of the latest quarter "
                  "when that is above the cover count and at most 3 times it (pre-funded warrants are counted in "
                  "the basic share count). Preferred shares in permanent equity and ordinary warrants are not "
                  "converted; events with preferred shares outstanding are flagged",
        "market_value": "raw close on the condition day x shares",
        "rule": "market value / net cash < 1.0 and net cash >= $10M (and the event filing announces no deal)",
        "note": "when the filing arrives before 09:30 the condition day is the entry day, so the condition uses "
                "the entry close itself; a live order would use the price shortly before the close",
    },
    "entry": "close of the first trading day whose 09:30 open is at or after the acceptance time (closing-auction "
             "order); no entry when the stock has no trade with volume that day",
    "exit": {
        "time_limit": "close 90 trading days after the entry day",
        "trigger": "second close after the acceptance of the first later 8-K of the company (accepted after the "
                   "event filing, found with the full-text search for merger agreement / tender offer / plan of "
                   "liquidation or dissolution / definitive agreement in the 300 days after entry) whose 8-K body "
                   "or EX-99 exhibit matches DEAL_M, DEAL_T or DEAL_L without a conditional word in the 110 "
                   "characters before the match, or that carries an EX-2.x exhibit returned by the search; not "
                   "before the day after the entry day",
        "stopped_trading": "last close of the price series when it ends before the exit day",
        "no_trade_on_exit_day": "last close before it",
    },
    "book": {"position_usd": POSITION, "max_open": MAX_OPEN, "order": "entry day, then acceptance time; an event "
             "is skipped when 10 positions are open at its entry close", "book_usd": BOOK},
    "return": {
        "stock": "Alpaca daily bars, adjustment=all, following the company through symbol changes where the "
                 "default symbol mapping does (series check: raw close equals the as-traded close within 0.5% on "
                 "the condition day and the day before); otherwise the as-traded symbol, ending at its last bar",
        "benchmark": "XBI, adjustment=all, same entry and exit days",
        "cost_bp": "entry 1.3 + 0.1 x half-spread + 2.5; exit half-spread + 2.3; half-spread = "
                   "core.half_spread_model(20-day median dollar volume, raw price, 20-day volatility, time of day "
                   "15:45) from the 20 trading days before the order",
        "net_excess": "(1 + stock return) x (1 - exit cost) / (1 + entry cost) - 1 - XBI return",
        "distributions": "no tender or election is made; cash distributions count only through the adjusted bars",
    },
    "test": {
        "sample": "events that meet the condition and are taken by the book, entry days from 2016-02-01 to the "
                  "last entry whose exit day is on or before the last price day",
        "pass_all_of": ["mean net excess per trade > 0 with t > 2, standard error clustered by entry month",
                        "mean net excess > 0 for entries 2016-2021 and for entries 2022-2026",
                        "mean net excess > 0 in at least 3 of the entry years 2022, 2023, 2024, 2025, 2026 "
                        "(a year without a trade does not count as positive)",
                        "sum of $1,000 x net excess over all trades / years from 2016-02-01 to the last exit "
                        ">= $200 a year"],
        "caveat": "Caveat, not Pass, when the entries 2022-2026 alone meet the t, 3-of-5-years and $200-a-year "
                  "conditions (dollars over the years 2022-01-01 to the last exit) but the whole sample does not",
        "otherwise": "Reject",
    },
    "information_only": ["ratio thresholds 0.8 and 1.2", "holds of 40 and 180 trading days",
                         "entry at the open of the entry day", "events that do not meet the condition",
                         "by year, median, share of dollars from the 5 best trades, worst trade, exit reasons",
                         "price >= $1, 20-day dollar volume >= $5M", "raw return, return minus BIL (T-bill ETF)",
                         "without the position limit", "without events with preferred shares outstanding"],
}


def freeze():
    x = pd.read_parquet(cpath("events.parquet"))
    x = x[x.entry_day >= TEST_START]
    d = dict(FROZEN)
    d["counts_before_returns"] = {
        "events_first_in_18_months": int(len(x)), "with_price_series": int((x.ticker != "").sum()),
        "with_net_cash": int(x.net_cash.notna().sum()), "condition_met": int(x.cond.sum()),
        "condition_met_by_year": {str(k): int(v) for k, v in x[x.cond].groupby("year").size().items()},
        "events_by_year": {str(k): int(v) for k, v in x.groupby("year").size().items()}}
    d["tags"] = dict(cash=CASH_TAGS, short_term=ST_TAGS, long_term=LT_TAGS, total_investments=TOT_INV_TAGS,
                     combined=COMBO_TAGS, liabilities=LIAB_TAGS + LSE_TAGS + EQ_TAGS, temporary_equity=TEMP_TAGS,
                     preferred_liquidation=PREF_LIQ_TAGS, preferred_shares=PREF_SH_TAGS, warrants=WARRANT_TAGS,
                     weighted_shares=WASO_TAGS, operating_cash_flow=OCF_TAGS)
    d["regex"] = dict(SA_RE=SA_RE.pattern, ACT_RE=ACT_RE.pattern, AFTER_RE=AFTER_RE.pattern, STOP_RE=STOP_RE.pattern,
                      ASSET_RE=ASSET_RE.pattern, DONE_RE=DONE_RE.pattern,
                      EXIT_Q=EXIT_Q, NEG_RE=NEG_RE.pattern, DEAL_M=DEAL_M.pattern, DEAL_T=DEAL_T.pattern,
                      DEAL_L=DEAL_L.pattern)
    d["frozen_at_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    json.dump(d, open(os.path.join(RES, "study223_frozen.json"), "w"), indent=1)
    print(json.dumps(d["counts_before_returns"], indent=1))


# ------------------------------------------------------------------ cost check: quoted spreads at 15:45
def quote_sample(pairs):
    """Median quoted half-spread (SIP NBBO, 15:44:30-15:45:30 New York time) for (symbol as traded, day) pairs."""
    import alpaca_data as ad
    fn = cpath("quotes_1545.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "date", "hs_med", "nq"])
    have["date"] = pd.to_datetime(have.date)
    done = set(zip(have.ticker, have.date))
    jobs = sorted({(t, pd.Timestamp(d)) for t, d in pairs if (t, pd.Timestamp(d)) not in done and t})

    def one(job):
        t, d = job
        st = pd.Timestamp(f"{d.date()} 15:44:30").tz_localize("America/New_York").tz_convert("UTC")
        try:
            j = ad.get("quotes", dict(symbols=t, start=st.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      end=(st + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      limit=1000, feed="sip", asof="-"))
        except RuntimeError:
            return dict(ticker=t, date=d, hs_med=np.nan, nq=0)
        q = pd.DataFrame((j.get("quotes") or {}).get(t, []))
        if len(q):
            q = q[(q.bp > 0) & (q.ap > q.bp)]
        if not len(q):
            return dict(ticker=t, date=d, hs_med=np.nan, nq=0)
        hs = (q.ap - q.bp) / (q.ap + q.bp) * 1e4
        return dict(ticker=t, date=d, hs_med=float(hs.median()), nq=len(q))
    if jobs:
        with ThreadPoolExecutor(4) as ex:
            new = list(ex.map(one, jobs))
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
        have.to_parquet(fn, index=False)
    have["hs_med"] = pd.to_numeric(have.hs_med, errors="coerce")
    return have.drop_duplicates(["ticker", "date"])


def corporate_actions(symbols, start, end):
    """Alpaca corporate actions (market-data endpoint, read-only) for the symbols between two dates."""
    import alpaca_data as ad
    out = {}
    p = dict(symbols=",".join(symbols), start=start, end=end, limit=1000)
    while True:
        ad.RL.wait()
        r = requests.get("https://data.alpaca.markets/v1/corporate-actions", headers=ad.HDR, params=p, timeout=60)
        if r.status_code != 200:
            break
        j = r.json()
        for k, v in (j.get("corporate_actions") or {}).items():
            out.setdefault(k, []).extend(v)
        if not j.get("next_page_token"):
            break
        p["page_token"] = j["next_page_token"]
    return out


# ------------------------------------------------------------------ the run (after the freeze)
def _book_stats(e, mask, label, use_book=True, max_open=MAX_OPEN):
    """Statistics of one rule: events in mask with an entry fill go through the book; trades whose exit has
    passed are scored. Returns (stats dict, scored trades, skipped events)."""
    c = e[mask & e.status.isin(["done", "open (exit after the data end)"])].copy()
    c["exit_day"] = c.exit_day.fillna(pd.Timestamp("2200-01-01"))
    if use_book and len(c):
        tk = book(c, max_open)
        c["taken"] = tk.reindex(c.index).values
    else:
        c["taken"] = True
    t = c[c.taken & (c.status == "done")]
    years = ((t.exit_day.max() - pd.Timestamp(TEST_START)).days / 365.25) if len(t) else np.nan
    d = stats(t, label, years)
    d.update(events_in_rule=int(mask.sum()), skipped_book=int((~c.taken).sum()),
             no_fill=int((mask & (e.status == "no trade on the entry day")).sum()),
             open_at_end=int((c.taken & (c.status != "done")).sum()), years=years)
    return d, t, c[~c.taken]


def run():
    x = pd.read_parquet(cpath("events.parquet"))
    x = x[x.entry_day >= TEST_START].reset_index(drop=True)
    e = pd.concat([x, trade_paths(x)], axis=1)
    priced = e.ticker != ""
    rows = []
    d, t, skipped = _book_stats(e, e.cond, "FROZEN RULE: ratio < 1.0, net cash >= $10M, hold 90, close entry, book of 10")
    rows.append(d)
    e["taken"] = e.index.isin(t.index)
    e["skipped_book"] = e.index.isin(skipped.index)
    # ---- pass test
    h1, h2 = t[t.entry_day < "2022-01-01"], t[t.entry_day >= "2022-01-01"]
    rows.append(stats(h1, "frozen rule, entries 2016-2021", 5.92))
    y2 = ((h2.exit_day.max() - pd.Timestamp("2022-01-01")).days / 365.25) if len(h2) else np.nan
    d2 = stats(h2, "frozen rule, entries 2022-2026", y2)
    rows.append(d2)
    by = []
    for y in range(2016, 2027):
        ty = t[t.entry_day.dt.year == y]
        m, tt, n = cl_t(ty.net_excess.values, ty.entry_day.dt.to_period("M").astype(str).values)
        ey = e[e.entry_day.dt.year == y]
        by.append(dict(year=y, events=len(ey), priced=int((ey.ticker != "").sum()),
                       with_net_cash=int(ey.net_cash.notna().sum()), condition_met=int(ey.cond.sum()),
                       trades=n, skipped_book=int(ey.skipped_book.sum()), mean_net_excess=m,
                       median_net_excess=ty.net_excess.median(), t_month=tt, win_rate=(ty.net_excess > 0).mean(),
                       usd_excess=POSITION * ty.net_excess.sum(), mean_raw=ty.ret.mean(), median_raw=ty.ret.median(),
                       usd_net=POSITION * ty.net.sum(), usd_net_vs_bil=POSITION * (ty.net - ty.bil).sum(),
                       mean_xbi=ty.xbi.mean()))
    by = pd.DataFrame(by)
    pos_years = int((by[(by.year >= 2022)].mean_net_excess > 0).sum())
    full = dict(mean_pos=bool(d["mean_net_excess"] > 0), t_gt_2=bool(d["t_month"] > 2),
                half1_pos=bool(len(h1) and h1.net_excess.mean() > 0), half2_pos=bool(len(h2) and h2.net_excess.mean() > 0),
                years_pos_2022_2026=pos_years, usd_year=d.get("usd_year_excess", np.nan))
    passed = full["mean_pos"] and full["t_gt_2"] and full["half1_pos"] and full["half2_pos"] and pos_years >= 3 \
        and full["usd_year"] >= 200
    cav = (not passed) and d2["t_month"] > 2 and d2["mean_net_excess"] > 0 and pos_years >= 3 \
        and d2.get("usd_year_excess", 0) >= 200
    verdict = "Pass" if passed else ("Caveat" if cav else "Reject")
    # ---- information only
    info = [
        ("info: frozen rule without the position limit", e.cond, dict(use_book=False)),
        ("info: ratio < 0.8", e.cond & (e.ratio < 0.8), {}),
        ("info: ratio < 1.2", (e.ratio < 1.2) & (e.net_cash >= MIN_NET_CASH) & (e.deal_in_event == ""), {}),
        ("info: event filing announces a deal, ratio < 1.0, net cash >= $10M (no position limit)",
         (e.ratio < 1.0) & (e.net_cash >= MIN_NET_CASH) & (e.deal_in_event != ""), dict(use_book=False)),
        ("info: condition not met (priced, no position limit)", priced & ~e.cond, dict(use_book=False)),
        ("info: ratio >= 1.0 with net cash >= $10M (no position limit)",
         (e.ratio >= 1.0) & (e.net_cash >= MIN_NET_CASH), dict(use_book=False)),
        ("info: all priced events (no position limit)", priced, dict(use_book=False)),
        ("info: frozen rule, price >= $1", e.cond & (e.px_prev >= 1.0), {}),
        ("info: frozen rule, price < $1", e.cond & (e.px_prev < 1.0), {}),
        ("info: frozen rule, 20-day dollar volume >= $5M", e.cond & (e.adv20 >= 5e6), {}),
        ("info: frozen rule, 20-day dollar volume < $5M", e.cond & (e.adv20 < 5e6), {}),
        ("info: frozen rule, 20-day dollar volume >= $1M", e.cond & (e.adv20 >= 1e6), {}),
        ("info: frozen rule, no preferred shares outstanding", e.cond & ~(e.pref_shares > 0), {}),
        ("info: frozen rule, shares from the cover page only (ratio recomputed)",
         (e.mkt_value_cover / e.net_cash < 1.0) & (e.net_cash >= MIN_NET_CASH) & (e.deal_in_event == ""), {}),
    ]
    info.append(("info: ratio < 1.0, net cash >= $10M, deal-announcing event filings included",
                 (e.ratio < 1.0) & (e.net_cash >= MIN_NET_CASH), {}))
    for label, mask, kw in info:
        rows.append(_book_stats(e, mask.fillna(False), label, **kw)[0])
    best = t.net_excess.idxmax()
    rows.append(stats(t.drop(index=best), "info: frozen rule without its single best trade", d["years"]))
    lo, hi = t.net_excess.quantile([0.05, 0.95])
    tw = t.copy()
    tw["net_excess"] = tw.net_excess.clip(lo, hi)
    rows.append(stats(tw, "info: frozen rule, net excess clipped at its 5th and 95th percentile", d["years"]))
    for hold in (40, 180):
        eh = pd.concat([x, trade_paths(x, hold=hold)], axis=1)
        rows.append(_book_stats(eh, eh.cond, f"info: frozen rule with a hold of {hold} days")[0])
    eo = pd.concat([x, trade_paths(x, entry="open")], axis=1)
    rows.append(_book_stats(eo, eo.cond, "info: frozen rule with entry at the open of the entry day")[0])
    en = pd.concat([x, trade_paths(x, use_triggers=False)], axis=1)
    rows.append(_book_stats(en, en.cond, "info: frozen rule without the deal / liquidation exit (90 days or last trade)")[0])
    # exit reasons, concentration, worst trade
    ex = t.groupby("exit_reason").agg(n=("net_excess", "size"), mean_net_excess=("net_excess", "mean"),
                                      median_net_excess=("net_excess", "median"), mean_raw=("ret", "mean"),
                                      mean_days=("days_held", "mean")).reset_index()
    for r in ex.itertuples():
        rows.append(dict(set="frozen rule, exit: " + r.exit_reason, n=r.n, mean_net_excess=r.mean_net_excess,
                         median_net_excess=r.median_net_excess, mean_raw=r.mean_raw, mean_days=r.mean_days))
    usd = (POSITION * t.net_excess).sort_values(ascending=False)
    conc = dict(total_usd=float(usd.sum()), best5_usd=float(usd.head(5).sum()),
                best5_share=float(usd.head(5).sum() / usd.sum()) if usd.sum() > 0 else np.nan,
                worst=t.loc[usd.index[-1], ["name_then", "ticker", "entry_day", "exit_day", "ret", "net_excess",
                                            "exit_reason"]].astype(str).to_dict() if len(t) else {},
                best5=[t.loc[i, ["name_then", "entry_day", "net_excess", "exit_reason"]].astype(str).to_dict()
                       for i in usd.index[:5]])
    # cost check: quoted half-spread at 15:45 on the entry day of the condition-met events
    q = quote_sample(zip(e[e.cond].traded_as, e[e.cond].entry_day))
    qq = e[e.cond].merge(q, left_on=["traded_as", "entry_day"], right_on=["ticker", "date"], how="left",
                         suffixes=("", "_q"))
    ok = qq.hs_med.notna() & qq.hs_in_bp.notna()
    cost = dict(n=int(ok.sum()), measured_mean_bp=float(qq.hs_med[ok].mean()), measured_median_bp=float(qq.hs_med[ok].median()),
                model_mean_bp=float(qq.hs_in_bp[ok].mean()), model_median_bp=float(qq.hs_in_bp[ok].median()),
                log_corr=float(np.corrcoef(np.log(qq.hs_med[ok]), np.log(qq.hs_in_bp[ok]))[0, 1]) if ok.sum() > 5 else np.nan,
                share_model_below_measured=float((qq.hs_in_bp[ok] < qq.hs_med[ok]).mean()))
    e = e.merge(q.rename(columns={"ticker": "traded_as", "date": "entry_day", "hs_med": "hs_quoted_entry_bp"})
                [["traded_as", "entry_day", "hs_quoted_entry_bp"]], on=["traded_as", "entry_day"], how="left")
    # frozen rule re-costed with the measured spread where it is larger than the model (entry and exit)
    tq = e[e.taken].copy()
    sc = np.maximum(tq.hs_quoted_entry_bp.fillna(0) / tq.hs_in_bp, 1.0)
    cin = 1.3 + 0.1 * tq.hs_in_bp * sc + 2.5
    cout = tq.hs_out_bp * sc + 2.3
    tq["net"] = (1 + tq.ret) * (1 - cout / 1e4) / (1 + cin / 1e4) - 1
    tq["net_excess"] = tq.net - tq.xbi
    tq["cost_in_bp"], tq["cost_out_bp"] = cin, cout
    rows.append(stats(tq, "info: frozen rule, half-spread = larger of model and quoted (15:45, entry day)", d["years"]))
    # distributions: share of the adjusted return that comes from dividend adjustments inside the holding period
    P, cal = panels()
    PD, _ = panels(dash=True)
    dist = []
    for r in e[e.status == "done"].itertuples():
        Q = P if r.series == "mapped" else PD
        a, b = Q["all_c"][r.ticker], Q["split_c"][r.ticker]
        f = (a / b).ffill()
        i0, i1 = int(r.ie), int(r.ix)
        dist.append(float(f.iloc[i0] / f.iloc[i1] - 1) if np.isfinite(f.iloc[i0]) and np.isfinite(f.iloc[i1]) else np.nan)
    e.loc[e.status == "done", "dist_adj_in_hold"] = dist
    # reverse splits between entry and exit (ratio of split-adjusted to raw close changes) and symbol changes
    rs = []
    for r in e[e.status == "done"].itertuples():
        Q = P if r.series == "mapped" else PD
        k = (Q["split_c"][r.ticker] / Q["raw_c"][r.ticker]).ffill()
        rs.append(float(k.iloc[int(r.ie)] / k.iloc[int(r.ix)]))
    e.loc[e.status == "done", "split_factor_in_hold"] = rs
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(RES, "study223_summary.csv"), index=False, float_format="%.5g")
    by.to_csv(os.path.join(RES, "study223_by_year.csv"), index=False, float_format="%.5g")
    keep = ["acc", "cik", "name_then", "ts", "items", "doc_types", "stops", "days_since_first_phrase_8k",
            "deal_in_event", "cond_day",
            "entry_day", "ticker", "traded_as", "series", "tick_how", "bs_form", "bs_acc", "bs_filed", "bs_end",
            "cash", "cash_tag", "st_inv", "st_tag", "lt_inv", "lt_tag", "cash_sec", "liabilities", "liab_tag",
            "temp_equity", "pref_liq", "pref_deduct", "pref_shares", "warrants", "net_cash", "ocf_q0", "ocf_q1",
            "cover_shares", "cover_date", "cover_src", "waso_basic", "split_factor_cover_to_event", "shares_basis",
            "shares_used", "px_cond", "mkt_value", "mkt_value_cover", "ratio", "cond", "px_prev", "adv20",
            "zero_vol_days20", "status", "taken", "skipped_book", "entry_px", "entry_raw", "exit_day", "exit_px",
            "exit_raw", "days_held", "exit_reason", "x_acc", "x_kinds", "x_ts", "ret", "xbi", "bil", "hs_in_bp",
            "hs_out_bp", "hs_quoted_entry_bp", "cost_in_bp", "cost_out_bp", "net", "net_excess", "dist_adj_in_hold",
            "split_factor_in_hold"]
    e[[k for k in keep if k in e.columns]].to_csv(os.path.join(RES, "study223_events.csv"), index=False,
                                                 float_format="%.6g")
    e.to_parquet(cpath("events_run.parquet"), index=False)
    out = dict(verdict=verdict, test=full, concentration=conc, cost_check=cost,
               last_price_day=str(cal[-1].date()), trades=int(len(t)))
    json.dump(out, open(cpath("run_result.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 80)
    print(S[["set", "n", "mean_net_excess", "median_net_excess", "t_month", "win_rate", "mean_raw", "median_raw",
             "mean_net_vs_bil", "mean_xbi", "usd_year_excess", "usd_year_net", "usd_year_vs_bil", "mean_days",
             "cost_rt_bp", "skipped_book"]].to_string(float_format=lambda v: f"{v:.3f}"))
    print(by.to_string(float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(out, indent=1, default=str))
    return e, S, by


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what == "fts":
        fetch_fts()
    elif what == "docs":
        fetch_docs()
    elif what == "accept":
        fetch_submissions()
    elif what == "events":
        build_events()
    elif what == "facts":
        fetch_facts()
    elif what == "tickers":
        ticker_candidates()
    elif what == "bars":
        fetch_bars()
    elif what == "netcash":
        count_report(resolve_prices())
    elif what == "exits":
        fetch_exits()
    elif what == "freeze":
        freeze()
    elif what == "run":
        run()
