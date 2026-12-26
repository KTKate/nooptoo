"""Study 220: federal contract and grant awards that are large relative to the recipient's revenue.

(docstring completed at the end of the run)
"""
import io
import json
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
CACHE = os.path.join(ROOT, "data", "local", "awards220")
RES = os.path.join(ROOT, "results")
UA_GOV = {"User-Agent": "nooptoo-research/1.0 (stock research script)"}          # usaspending.gov
UA_SEC = {"User-Agent": "nooptoo research incarnadins@gmail.com"}                # sec.gov only
API = "https://api.usaspending.gov"
MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2015-10", "2026-12", freq="M")]
MIN_AWARD_TOTAL = 1e6          # download filter: current total obligation of the award
MIN_TXN = 2e6                  # transaction (federal action obligation) kept for the study
MIN_REV, MAX_REV = 1e5, 1e9    # revenue of the last fiscal year ended 4+ months before the action date

C_COLS = ["contract_transaction_unique_key", "contract_award_unique_key", "award_id_piid", "modification_number",
          "parent_award_id_piid", "federal_action_obligation", "total_dollars_obligated",
          "base_and_exercised_options_value", "base_and_all_options_value", "action_date",
          "awarding_agency_name", "awarding_sub_agency_name", "recipient_uei", "recipient_name",
          "recipient_parent_uei", "recipient_parent_name", "award_type", "action_type_code", "action_type",
          "initial_report_date", "last_modified_date", "solicitation_date", "naics_code",
          "product_or_service_code", "transaction_description", "extent_competed"]
G_COLS = ["assistance_transaction_unique_key", "assistance_award_unique_key", "award_id_fain",
          "modification_number", "federal_action_obligation", "total_obligated_amount", "action_date",
          "awarding_agency_name", "awarding_sub_agency_name", "recipient_uei", "recipient_name",
          "recipient_parent_uei", "recipient_parent_name", "assistance_type_description", "action_type_code",
          "action_type_description", "initial_report_date", "last_modified_date", "cfda_number", "cfda_title",
          "business_types_description", "transaction_description"]


def cpath(*a):
    p = os.path.join(CACHE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ------------------------------------------------------------------ USAspending custom downloads
def _download_month(kind, month, tries=6):
    """One custom download (POST /api/v2/download/transactions/) for one action-date month. kind: 'contracts'
    (award types A-D, current award total >= $1M) or 'grants' (types 02-05, business recipients). The raw zip
    is cached; returns its path."""
    fn = cpath(f"{kind}_{month}.zip")
    if os.path.exists(fn) and os.path.getsize(fn) > 200:
        return fn
    a = pd.Timestamp(month + "-01")
    b = a + pd.offsets.MonthEnd(0)
    flt = {"time_period": [{"start_date": a.strftime("%Y-%m-%d"), "end_date": b.strftime("%Y-%m-%d")}],
           "award_amounts": [{"lower_bound": MIN_AWARD_TOTAL}]}
    if kind == "contracts":
        flt["award_type_codes"] = ["A", "B", "C", "D"]
        cols = C_COLS
    else:
        flt["award_type_codes"] = ["02", "03", "04", "05"]
        flt["recipient_type_names"] = ["category_business"]
        cols = G_COLS
    body = {"filters": flt, "columns": cols, "file_format": "csv"}
    for k in range(tries):
        try:
            r = requests.post(f"{API}/api/v2/download/transactions/", json=body, headers=UA_GOV, timeout=180)
            if r.status_code != 200:
                print(kind, month, "post", r.status_code, r.text[:200], flush=True)
                time.sleep(20 * (k + 1))
                continue
            j = r.json()
            t0 = time.time()
            st = {}
            while time.time() - t0 < 2400:
                time.sleep(8)
                try:
                    st = requests.get(f"{API}/api/v2/download/status/", params={"file_name": j["file_name"]},
                                      headers=UA_GOV, timeout=60).json()
                except (requests.RequestException, ValueError):
                    continue
                if st.get("status") in ("finished", "failed"):
                    break
            if st.get("status") != "finished":
                print(kind, month, "status", st.get("status"), st.get("message"), flush=True)
                time.sleep(20)
                continue
            z = requests.get(j["file_url"], headers=UA_GOV, timeout=600)
            if z.status_code != 200 or len(z.content) < 200:
                print(kind, month, "file", z.status_code, flush=True)
                time.sleep(20)
                continue
            zipfile.ZipFile(io.BytesIO(z.content)).namelist()          # raises when the file is truncated
            with open(fn + ".tmp", "wb") as f:
                f.write(z.content)
            os.replace(fn + ".tmp", fn)
            print(kind, month, st.get("total_rows"), f"{time.time() - t0:.0f}s", flush=True)
            return fn
        except (requests.RequestException, zipfile.BadZipFile, ValueError, KeyError) as e:
            print(kind, month, "err", repr(e)[:200], flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError(f"download failed {kind} {month}")


def fetch_awards(kind="contracts", workers=3, months=None):
    todo = [m for m in (months or MONTHS)
            if not (os.path.exists(cpath(f"{kind}_{m}.zip")) and os.path.getsize(cpath(f"{kind}_{m}.zip")) > 200)]
    print(kind, "months to fetch", len(todo), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda m: _download_month(kind, m), todo))


# ------------------------------------------------------------------ SEC: names, tickers, revenue
REV_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax"]
REV_YEARS = list(range(2013, 2026))
_sec_lock = threading.Lock()
_sec_next = [0.0]


def sec_get(url, tries=6):
    """GET from sec.gov / data.sec.gov, at most 4 requests a second, with the owner's SEC User-Agent."""
    assert re.match(r"https://(www|data|efts)\.sec\.gov/", url)
    for k in range(tries):
        with _sec_lock:
            w = _sec_next[0] - time.time()
            if w > 0:
                time.sleep(w)
            _sec_next[0] = time.time() + 0.25
        try:
            r = requests.get(url, headers=UA_SEC, timeout=90)
        except requests.RequestException as e:
            print("sec err", repr(e)[:120], flush=True)
            time.sleep(3 * (k + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"sec failed {url}")


def fetch_sec():
    for name, url in [("company_tickers.json", "https://www.sec.gov/files/company_tickers.json"),
                      ("company_tickers_exchange.json", "https://www.sec.gov/files/company_tickers_exchange.json")]:
        fn = cpath("sec", name)
        if not os.path.exists(fn):
            open(fn, "wb").write(sec_get(url).content)
    for tag in REV_TAGS:
        for y in REV_YEARS:
            fn = cpath("sec", f"frame_{tag}_CY{y}.json")
            if os.path.exists(fn):
                continue
            r = sec_get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{y}.json")
            open(fn, "wb").write(r.content if r is not None else b'{"data": []}')
            print("frame", tag, y, 0 if r is None else len(r.content), flush=True)


def revenue_table():
    """Annual revenue facts (cik, end, val, name) from the XBRL frames; for one cik and period end the largest
    value over the four revenue tags is kept."""
    rows = []
    for tag in REV_TAGS:
        for y in REV_YEARS:
            j = json.load(open(cpath("sec", f"frame_{tag}_CY{y}.json")))
            for d in j.get("data", []):
                rows.append((d["cik"], d["entityName"], d["start"], d["end"], d["val"], tag))
    r = pd.DataFrame(rows, columns=["cik", "name", "start", "end", "rev", "tag"])
    r["end"] = pd.to_datetime(r.end)
    r = r.sort_values("rev", ascending=False).drop_duplicates(["cik", "end"]).sort_values(["cik", "end"])
    return r.reset_index(drop=True)


LEGAL = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LLC", "LTD", "LIMITED", "LP", "LLP",
         "PLC", "SA", "NV", "AG", "THE", "LLLP", "PC", "PLLC"}
LOOSE = LEGAL | {"HOLDINGS", "HOLDING", "GROUP"}
SHARE_RE = re.compile(r"\b(COMMON STOCK|COMMON SHARES?|ORDINARY SHARES?|CLASS [A-C]\b.*|AMERICAN DEPOSITARY.*|"
                      r"DEPOSITARY SHARES?.*|NEW COMMON.*|SERIES [A-Z]\b.*|\(.*\)|COM$|ADS$|ADR$|WARRANTS?.*|UNITS?$)")


def norm_name(x, loose=False, share=False):
    """Normalised company name: upper case, '&' -> AND, state suffixes like /DE/ and punctuation removed, legal
    form words (INC, CORP, LLC, ...) stripped from the end and THE from the start. loose=True also strips
    HOLDINGS / HOLDING / GROUP from the end. share=True first removes share-class text (Alpaca asset names)."""
    if not isinstance(x, str):
        return ""
    s = x.upper()
    s = re.sub(r"[/\\][A-Z]{2,4}[/\\]?\s*$", " ", s)
    if share:
        s = SHARE_RE.sub(" ", s)
    s = s.replace("&", " AND ").replace("'", "")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    t = s.split()
    drop = LOOSE if loose else LEGAL
    while t and t[-1] in drop:
        t.pop()
    while t and t[0] == "THE":
        t.pop(0)
    return " ".join(t)


# ------------------------------------------------------------------ historical tickers from Form 3/4/5 data sets
F345_OLD = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"
F345_NEW = "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/{q}_form345.zip"
F345_Q = [f"{y}q{k}" for y in range(2015, 2027) for k in range(1, 5) if "2015q3" <= f"{y}q{k}" <= "2026q3"]
TICK_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")


def fetch_f345():
    """Issuer cik -> trading symbol by quarter, from the SEC insider transaction data sets (SUBMISSION.tsv). The
    zip is read in memory; only the (cik, ticker, quarter, count) table is stored."""
    fn = cpath("sec", "f345_tickers.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["cik", "ticker", "q", "n"])
    for q in F345_Q:
        if (have.q == q).any():
            continue
        r = sec_get((F345_NEW if q >= "2026q2" else F345_OLD).format(q=q))
        if r is None:
            print("f345", q, "not found", flush=True)
            continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        sub = pd.read_csv(z.open("SUBMISSION.tsv"), sep="\t", dtype=str, on_bad_lines="skip", quoting=3,
                          usecols=lambda c: c in ("ISSUERCIK", "ISSUERTRADINGSYMBOL"))
        t = sub.ISSUERTRADINGSYMBOL.astype("string").str.upper().str.strip()
        t = t.str.replace(r"^(NYSE|NASDAQ|NASD|AMEX|NYSEMKT|NYSE MKT|NYSE AMERICAN)\s*[:\-]\s*", "", regex=True)
        t = t.where(t.str.match(TICK_RE.pattern).fillna(False))
        d = pd.DataFrame({"cik": pd.to_numeric(sub.ISSUERCIK, errors="coerce"), "ticker": t}).dropna()
        d = d.groupby(["cik", "ticker"]).size().rename("n").reset_index()
        d["q"] = q
        d["cik"] = d.cik.astype("int64")
        have = pd.concat([have, d], ignore_index=True)
        have.to_parquet(fn, index=False)
        print("f345", q, len(d), flush=True)
    return have


# ------------------------------------------------------------------ award transactions
def load_txns():
    """All cached transactions with a federal action obligation of at least MIN_TXN, contracts and grants."""
    fn = cpath("txns.parquet")
    files = sorted(f for f in os.listdir(CACHE) if f.endswith(".zip"))
    if os.path.exists(fn) and os.path.getmtime(fn) > max(os.path.getmtime(cpath(f)) for f in files):
        return pd.read_parquet(fn)
    parts = []
    for f in files:
        kind = f.split("_")[0]
        z = zipfile.ZipFile(cpath(f))
        for n in z.namelist():
            if "PrimeTransactions" not in n:
                continue
            d = pd.read_csv(z.open(n), dtype=str)
            if not len(d):
                continue
            d["amt"] = pd.to_numeric(d.federal_action_obligation, errors="coerce")
            d = d[d.amt >= MIN_TXN].copy()
            if kind == "contracts":
                d["txn_key"] = d.contract_transaction_unique_key
                d["award_key"] = d.contract_award_unique_key
                d["is_new"] = d.modification_number.fillna("0").str.strip().isin(["0", ""])
                d["cls"] = np.where(d.is_new, "new_contract", "mod_contract")
                d["ceiling"] = pd.to_numeric(d.base_and_all_options_value, errors="coerce")
                d["atype"] = d.award_type
                d["action"] = d.action_type.fillna("NEW")
            else:
                d["txn_key"] = d.assistance_transaction_unique_key
                d["award_key"] = d.assistance_award_unique_key
                d["is_new"] = d.action_type_code.fillna("").str.startswith("A")
                d["cls"] = "grant"
                d["ceiling"] = np.nan
                d["atype"] = d.assistance_type_description.fillna("GRANT")
                d["action"] = d.action_type_description.fillna("")
            d["kind"] = kind
            parts.append(d[["kind", "txn_key", "award_key", "action_date", "amt", "ceiling", "is_new", "cls", "atype",
                            "action", "awarding_agency_name", "awarding_sub_agency_name", "recipient_name",
                            "recipient_parent_name", "initial_report_date", "last_modified_date",
                            "transaction_description"]])
    t = pd.concat(parts, ignore_index=True).drop_duplicates("txn_key")
    t["action_date"] = pd.to_datetime(t.action_date)
    t["initial_report_date"] = pd.to_datetime(t.initial_report_date.str[:10], errors="coerce")
    t["last_modified_date"] = pd.to_datetime(t.last_modified_date.str[:10], errors="coerce")
    t["grp"] = np.where(t.awarding_agency_name == "Department of Defense", "Defense", "civilian")
    t.to_parquet(fn, index=False)
    return t


def name_tables():
    """SEC names -> cik (strict and loose normalised names), current tickers, Alpaca asset names."""
    rev = revenue_table()
    ct = pd.DataFrame(json.load(open(cpath("sec", "company_tickers.json"))).values()).rename(
        columns={"cik_str": "cik", "title": "name"})
    ex = json.load(open(cpath("sec", "company_tickers_exchange.json")))
    ex = pd.DataFrame(ex["data"], columns=ex["fields"])
    names = pd.concat([rev[["cik", "name"]], ct[["cik", "name"]]]).drop_duplicates()
    names["n1"] = names.name.map(norm_name)
    names["n2"] = names.name.map(lambda x: norm_name(x, loose=True))
    names = names[names.n1.str.len() >= 3]
    # current ticker: first row of company_tickers per cik (SEC lists the main share class first)
    cur = ct.drop_duplicates("cik").set_index("cik").ticker.to_dict()
    exch = ex.drop_duplicates("cik").set_index("cik").exchange.to_dict()
    al = pd.concat([pd.read_parquet(os.path.join(ROOT, "data", "local", f"alpaca_assets_{k}.parquet"))
                    [["symbol", "name", "exchange", "status"]] for k in ("inactive", "active")], ignore_index=True)
    al = al[al.symbol.str.match(r"^[A-Z]{1,5}$") & al.name.notna()].copy()
    al["n1"] = al.name.map(lambda x: norm_name(x, share=True))
    al["n2"] = al.name.map(lambda x: norm_name(x, loose=True, share=True))
    return rev, names, cur, exch, al


def build_events():
    """Match award transactions to SEC registrants, attach point-in-time revenue and tickers, aggregate to one
    event per company, action date and award class. Writes data/local/awards220/events_raw.parquet."""
    t = load_txns()
    t = t[t.action_date >= "2015-12-01"].reset_index(drop=True)
    rev, names, cur, exch, al = name_tables()
    n1 = names.drop_duplicates(["cik", "n1"]).groupby("n1").cik.apply(list).to_dict()
    n2 = names.drop_duplicates(["cik", "n2"]).groupby("n2").cik.apply(list).to_dict()
    t["r1"] = t.recipient_name.map(norm_name)
    t["p1"] = t.recipient_parent_name.map(norm_name)
    t["r2"] = t.recipient_name.map(lambda x: norm_name(x, loose=True))
    t["p2"] = t.recipient_parent_name.map(lambda x: norm_name(x, loose=True))
    # candidate ciks in order of preference: recipient strict, parent strict, recipient loose, parent loose
    cand = []
    for rank, (col, tab) in enumerate([("r1", n1), ("p1", n1), ("r2", n2), ("p2", n2)]):
        ok = (lambda x: bool(x)) if rank < 2 else (lambda x: len(x.split()) >= 2)      # loose: 2+ words
        u = pd.DataFrame({"txn": t.index, "cik": t[col].map(lambda x: tab.get(x) if ok(x) else None)}).dropna()
        u = u.explode("cik")
        u["rank"] = rank
        cand.append(u)
    cand = pd.concat(cand, ignore_index=True)
    cand["cik"] = cand.cik.astype("int64")
    cand = cand.sort_values("rank").drop_duplicates(["txn", "cik"])
    cand["cut"] = (t.action_date.reindex(cand.txn).values.astype("datetime64[ns]")
                   - np.timedelta64(122, "D")).astype("datetime64[ns]")
    r = rev[["cik", "end", "rev", "name"]].rename(columns={"end": "fy_end"}).sort_values("fy_end")
    r["fy_end"] = r.fy_end.astype("datetime64[ns]")
    cand = pd.merge_asof(cand.sort_values("cut"), r, left_on="cut", right_on="fy_end", by="cik",
                         direction="backward", tolerance=pd.Timedelta(days=500))
    stats = {"txns_ge_2m": int(len(t)), "txns_name_matched": int(cand.txn.nunique())}
    cand = cand[cand.rev >= MIN_REV]          # a missing or zero revenue fact cannot be told from a tagging gap
    stats["txns_with_pit_revenue"] = int(cand.txn.nunique())
    # one cik per transaction: best rank; if several ciks share the best rank the name is ambiguous -> dropped
    best = cand.groupby("txn")["rank"].transform("min")
    cand = cand[cand["rank"] == best]
    amb = cand.groupby("txn").cik.transform("nunique") > 1
    stats["txns_ambiguous_name"] = int(cand[amb].txn.nunique())
    cand = cand[~amb].drop_duplicates("txn").set_index("txn")
    m = t.join(cand[["cik", "rank", "fy_end", "rev", "name"]], how="inner").rename(columns={"name": "sec_name"})
    m["via"] = m["rank"].map({0: "recipient", 1: "parent", 2: "recipient_loose", 3: "parent_loose"})
    m["cik"] = m.cik.astype("int64")
    stats["txns_rev_below_1bn"] = int((m.rev < 1e9).sum())
    m = m[m.rev < MAX_REV]
    # ticker candidates, in order: current SEC ticker; symbols the issuer reported on Forms 3/4/5 (2015q3-2026q3,
    # most frequent first); Alpaca asset whose name equals the SEC name (strict, then loose)
    a1 = al.groupby("n1").symbol.apply(list).to_dict()
    a2 = al.groupby("n2").symbol.apply(list).to_dict()
    f = pd.read_parquet(cpath("sec", "f345_tickers.parquet"))
    f = f[~f.ticker.str.contains(".", regex=False)].groupby(["cik", "ticker"]).n.sum().reset_index()
    f = f.sort_values("n", ascending=False).groupby("cik").ticker.apply(lambda x: list(x)[:4]).to_dict()
    tk = {}
    for cik, nm in m.drop_duplicates("cik")[["cik", "sec_name"]].itertuples(index=False):
        c = [cur[cik].replace("-", ".")] if cik in cur else []
        src = "sec_current" if c else ""
        h = [x for x in f.get(cik, []) if x not in c]
        if not src and h:
            src = "form345"
        extra = [x for x in (a1.get(norm_name(nm), []) or a2.get(norm_name(nm, loose=True), [])) if x not in c + h]
        if not src and extra:
            src = "alpaca_name"
        tk[cik] = (c + h + extra, src)
    m["tick_cands"] = m.cik.map(lambda c: ",".join(tk[c][0]))
    m["tick_src"] = m.cik.map(lambda c: tk[c][1])
    m["sec_exchange"] = m.cik.map(lambda c: exch.get(c, ""))
    g = m.sort_values("amt", ascending=False).groupby(["cik", "action_date", "cls", "grp"], sort=False)
    e = g.agg(obligation=("amt", "sum"), ceiling=("ceiling", "sum"), n_txn=("amt", "size"), is_new=("is_new", "max"),
              rev=("rev", "first"), fy_end=("fy_end", "first"), sec_name=("sec_name", "first"),
              via=("via", "first"), tick_cands=("tick_cands", "first"), tick_src=("tick_src", "first"),
              sec_exchange=("sec_exchange", "first"), agency=("awarding_agency_name", "first"),
              sub_agency=("awarding_sub_agency_name", "first"), recipient_name=("recipient_name", "first"),
              parent_name=("recipient_parent_name", "first"), atype=("atype", "first"), action=("action", "first"),
              initial_report_date=("initial_report_date", "max"), award_key=("award_key", "first"),
              description=("transaction_description", "first")).reset_index()
    e["ratio"] = e.obligation / e.rev.clip(lower=1.0)
    e = e[e.ratio >= 0.05].sort_values(["action_date", "cik"]).reset_index(drop=True)
    stats["events_ratio_ge_5pct_before_price_check"] = int(len(e))
    stats["ciks"] = int(e.cik.nunique())
    stats["ciks_no_ticker"] = int(e[e.tick_cands == ""].cik.nunique())
    stats["events_no_ticker"] = int((e.tick_cands == "").sum())
    stats["ciks_ticker_from_form345"] = int(e[e.tick_src == "form345"].cik.nunique())
    stats["ciks_ticker_from_alpaca_name"] = int(e[e.tick_src == "alpaca_name"].cik.nunique())
    stats["ciks_not_in_company_tickers"] = int(e[e.tick_src != "sec_current"].cik.nunique())
    e.to_parquet(cpath("events_raw.parquet"), index=False)
    json.dump(stats, open(cpath("match_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    return e


# ------------------------------------------------------------------ prices
def fetch_bars():
    """Daily bars (raw, split-adjusted and split+dividend-adjusted) for every ticker candidate and IWM."""
    import alpaca_data as ad
    e = pd.read_parquet(cpath("events_raw.parquet"))
    tick = sorted({x for c in e.tick_cands for x in c.split(",") if x} | {"IWM", "SPY"})
    end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    for adj in ("raw", "split", "all"):
        fn = cpath(f"bars_{adj}.parquet")
        have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame()
        tried_fn = cpath(f"bars_{adj}_tried.json")
        tried = set(json.load(open(tried_fn))) if os.path.exists(tried_fn) else set()
        todo = [t for t in tick if t not in tried]
        print("bars", adj, "tickers to fetch", len(todo), flush=True)
        groups = [todo[i:i + 20] for i in range(0, len(todo), 20)]

        def one(g):
            try:
                return ad.bars(g, "1Day", "2015-12-01T00:00:00Z", end, adjustment=adj)
            except RuntimeError as err:
                print("bars err", g[:3], str(err)[:100], flush=True)
                out = []
                for t in g:
                    try:
                        out.append(ad.bars([t], "1Day", "2015-12-01T00:00:00Z", end, adjustment=adj))
                    except RuntimeError:
                        pass
                out = [o for o in out if len(o)]
                return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        with ThreadPoolExecutor(3) as ex:
            parts = [p for p in ex.map(one, groups) if len(p)]
        if parts:
            new = pd.concat(parts, ignore_index=True)
            new["date"] = new.ts.dt.normalize()
            new = new[["date", "ticker", "o", "h", "l", "c", "v"]]
            have = pd.concat([have, new], ignore_index=True).drop_duplicates(["date", "ticker"], keep="last")
            have.sort_values(["ticker", "date"]).to_parquet(fn, index=False)
        json.dump(sorted(tried | set(todo)), open(tried_fn, "w"))
        print("bars", adj, len(have), have.ticker.nunique() if len(have) else 0, flush=True)


# ------------------------------------------------------------------ event table with prices
DESIGN = ("2016-01-19", "2021-10-29")      # action dates; the +40 day path of the last event ends in 2021-12
CONFIRM_START = "2022-01-01"
OFFS = np.arange(-11, 41)
DELAYS = (1, 3, 5, 10, 65)
HOLDS = (5, 10, 20)
MIN_PX, MIN_ADV = 1.0, 1e5
EXCLUDE_CIK = {}                            # hand-checked false name matches, filled below


def panels():
    P = {}
    for adj in ("raw", "all"):
        b = pd.read_parquet(cpath(f"bars_{adj}.parquet"))
        for k in ("o", "c", "v"):
            P[adj + "_" + k] = b.pivot(index="date", columns="ticker", values=k)
    cal = P["all_c"]["IWM"].dropna().index
    for k in P:
        P[k] = P[k].reindex(cal)
    return P, cal


def finish_events():
    """Resolve tickers against the bars, attach price fields and return paths, write results/study220_events.csv
    and the per-event path matrix (cache)."""
    import core
    e = pd.read_parquet(cpath("events_raw.parquet"))
    e = e[~e.cik.isin(EXCLUDE_CIK)].reset_index(drop=True)
    P, cal = panels()
    C, O, RC, RV = P["all_c"], P["all_o"], P["raw_c"], P["raw_v"]
    has = C.notna()
    pos = np.searchsorted(cal.values, e.action_date.values.astype("datetime64[ns]"))     # first trading day >= date
    n = len(cal)
    tick, i0s = [], []
    for cands, i0 in zip(e.tick_cands, pos):
        got = ""
        if 12 <= i0 < n:
            for t in [x for x in cands.split(",") if x]:
                if t in has.columns and has[t].iloc[i0] and has[t].iloc[i0 - 11:i0].sum() >= 9:
                    got = t
                    break
        tick.append(got)
        i0s.append(i0)
    e["ticker"], e["i0"] = tick, i0s
    e["day0"] = [cal[i] if i < n else pd.NaT for i in i0s]
    stats = json.load(open(cpath("match_stats.json")))
    stats["events_no_bars_at_date"] = int(((e.ticker == "") & (e.tick_cands != "")).sum())
    stats["ciks_no_bars_at_any_event"] = int(e.groupby("cik").ticker.apply(lambda x: (x == "").all()).sum())
    stats["events_with_bars"] = int((e.ticker != "").sum())
    json.dump(stats, open(cpath("match_stats.json"), "w"), indent=1)
    e = e[e.ticker != ""].reset_index(drop=True)
    Cf = C.ffill()                                   # after the last bar (delisting) the last price is carried
    first = {t: has[t].values.argmax() for t in set(e.ticker)}
    cv, ov, iw_c, iw_o = {}, {}, C["IWM"].values, O["IWM"].values
    path = np.full((len(e), len(OFFS)), np.nan)      # stock close / close(-11) - IWM close / close(-11)
    rows = []
    for j, (t, i0) in enumerate(zip(e.ticker, e.i0)):
        if t not in cv:
            cv[t], ov[t] = Cf[t].values, O[t].values
        c, o = cv[t], ov[t]
        idx = i0 + OFFS
        ok = (idx >= first[t]) & (idx < n)
        base = i0 - 11
        if base >= first[t]:
            path[j, ok] = c[idx[ok]] / c[base] - iw_c[idx[ok]] / iw_c[base]
        rc = RC[t].values[max(i0 - 20, 0):i0]
        dv = rc * RV[t].values[max(i0 - 20, 0):i0]
        lr = np.diff(np.log(C[t].values[max(i0 - 21, 0):i0]))
        r = dict(px=RC[t].ffill().values[i0 - 1], adv20=np.nanmedian(dv), vol20=np.nanstd(lr, ddof=1))
        r["ret_m10_m1"] = c[i0 - 1] / c[i0 - 11] - iw_c[i0 - 1] / iw_c[i0 - 11] if i0 - 11 >= first[t] else np.nan
        r["ret_d0"] = c[i0] / c[i0 - 1] - iw_c[i0] / iw_c[i0 - 1]
        for d in DELAYS:
            for h in HOLDS + (40,):
                a, b = i0 + d, i0 + d + h - 1
                if b < n and np.isfinite(c[min(a, n - 1)]):
                    oa = o[a] if np.isfinite(o[a]) else c[a - 1]          # no bar on the entry day: last price
                    r[f"x_d{d}_h{h}"] = c[b] / oa - iw_c[b] / iw_o[a]
                    r[f"raw_d{d}_h{h}"] = c[b] / oa - 1
                else:
                    r[f"x_d{d}_h{h}"] = r[f"raw_d{d}_h{h}"] = np.nan
            r[f"entry_d{d}"] = cal[i0 + d] if i0 + d < n else pd.NaT
        rows.append(r)
    e = pd.concat([e, pd.DataFrame(rows)], axis=1)
    e["half_spread_bp"] = core.half_spread_model(e.adv20.values, e.px.values, e.vol20.fillna(0.03).values, "09:35")
    e["cost_side_bp"] = e.half_spread_bp + 2.0 + 0.3
    e["liquid"] = (e.px >= MIN_PX) & (e.adv20 >= MIN_ADV)
    e = e.sort_values(["cik", "day0", "ratio"], ascending=[True, True, False])
    e["top_of_day"] = ~e.duplicated(["cik", "day0"])
    days = e[e.top_of_day].groupby("cik").i0.diff()
    e["gap_prev"] = days.reindex(e.index)                     # trading days since the company's previous event day
    e["fresh10"] = e.top_of_day & ~(e.gap_prev <= 10)
    e["year"] = e.action_date.dt.year
    e["report_lag_days"] = (e.initial_report_date - e.action_date).dt.days
    order = e.sort_values(["action_date", "cik", "cls"]).index
    np.save(cpath("path.npy"), path[order])
    e = e.loc[order].reset_index(drop=True)
    e.to_parquet(cpath("events.parquet"), index=False)
    keep = ["action_date", "day0", "ticker", "cik", "sec_name", "cls", "grp", "agency", "sub_agency", "obligation",
            "ceiling", "n_txn", "rev", "fy_end", "ratio", "via", "tick_src", "recipient_name", "parent_name",
            "atype", "action", "initial_report_date", "report_lag_days", "px", "adv20", "half_spread_bp", "liquid",
            "top_of_day", "fresh10", "award_key", "description"]
    out = e[keep].copy()
    out["description"] = out.description.fillna("").str.slice(0, 120)
    out.to_csv(os.path.join(RES, "study220_events.csv"), index=False, float_format="%.6g")
    print(json.dumps(stats, indent=1))
    print("events with prices", len(e), "liquid", int(e.liquid.sum()), "tickers", e.ticker.nunique())
    return e


def load_events():
    e = pd.read_parquet(cpath("events.parquet"))
    return e, np.load(cpath("path.npy"))


def counts_by_year(e):
    rows = []
    x = e[e.liquid]
    for R in (0.05, 0.10, 0.25):
        y = x[x.ratio >= R]
        g = y.groupby(["year", "grp", "cls"]).size().rename("events").reset_index()
        g["R_pct"] = int(R * 100)
        rows.append(g)
        tot = y.groupby("year").agg(events=("cik", "size"), company_days=("top_of_day", "sum"),
                                    fresh10=("fresh10", "sum"), tickers=("ticker", "nunique")).reset_index()
        tot["grp"], tot["cls"], tot["R_pct"] = "all", "all", int(R * 100)
        rows.append(tot)
    out = pd.concat(rows, ignore_index=True)[["R_pct", "year", "grp", "cls", "events", "company_days", "fresh10",
                                               "tickers"]]
    out.to_csv(os.path.join(RES, "study220_by_year.csv"), index=False)
    return out


def cl_t(x, cl):
    """Mean, t (standard error clustered by cl), n."""
    ok = np.isfinite(x)
    x, cl = np.asarray(x)[ok], np.asarray(cl)[ok]
    n = len(x)
    if n < 5:
        return np.nan, np.nan, n
    m = x.mean()
    s = pd.Series(x - m).groupby(pd.Series(cl).values).sum()
    G = len(s)
    se = np.sqrt((s ** 2).sum() * G / max(G - 1, 1)) / n
    return m, m / se if se > 0 else np.nan, n


def wins(x, p=0.01):
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanquantile(x, [p, 1 - p])
    return np.clip(x, lo, hi)


def first_look():
    """Step 2: day-by-day path around the action date on the design period only."""
    e, path = load_events()
    des = (e.action_date >= DESIGN[0]) & (e.action_date <= DESIGN[1]) & e.liquid
    rows, tests = [], []
    k0 = int(np.where(OFFS == 0)[0][0])
    groups = {"civilian": e.grp == "civilian", "Defense": e.grp == "Defense"}
    sets = {"all": e.top_of_day, "new_contract": e.cls == "new_contract", "mod_contract": e.cls == "mod_contract",
            "grant": e.cls == "grant"}
    for gname, gm in groups.items():
        for sname, sm in sets.items():
            for R in (0.05, 0.10, 0.25):
                m = (des & gm & sm & (e.ratio >= R)).values
                if m.sum() < 5:
                    continue
                p = path[m]
                post = p - p[:, [k0]]
                d0 = e.day0[m].values
                for i, k in enumerate(OFFS):
                    if k < -10:
                        continue
                    mu, t, n = cl_t(p[:, i], d0)
                    r = dict(grp=gname, cls=sname, R_pct=int(R * 100), day=int(k), n=n, mean_from_m11=mu,
                             median_from_m11=np.nanmedian(p[:, i]), t_from_m11=t)
                    if k > 0:
                        mu2, t2, _ = cl_t(post[:, i], d0)
                        r.update(mean_from_d0=mu2, median_from_d0=np.nanmedian(post[:, i]), t_from_d0=t2)
                    rows.append(r)
                x = e[m]
                for d in DELAYS:
                    for h in HOLDS + (40,):
                        v = x[f"x_d{d}_h{h}"].values
                        mu, t, n = cl_t(v, x[f"entry_d{d}"].values)
                        _, tm, _ = cl_t(v, x[f"entry_d{d}"].dt.to_period("M").astype(str).values)
                        muw, tw, _ = cl_t(wins(v), x[f"entry_d{d}"].values)
                        tests.append(dict(grp=gname, cls=sname, R_pct=int(R * 100), delay=d, hold=h, n=n,
                                          mean=mu, median=np.nanmedian(v), t_day=t, t_month=tm, mean_wins=muw,
                                          t_wins=tw, cost_rt_bp=2 * np.nanmean(x.cost_side_bp),
                                          hit=np.nanmean(v[np.isfinite(v)] > 0)))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "study220_event_path.csv"), index=False, float_format="%.5f")
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(RES, "study220_design_grid.csv"), index=False, float_format="%.5f")
    return pd.DataFrame(rows), T


# ------------------------------------------------------------------ step 3: when was the award knowable?
GOV_RE = re.compile(r"\b(BARDA|Biomedical Advanced Research|NIH|National Institutes? of Health|NIAID|HHS|Health and "
                    r"Human Services|CDC|Department of Defense|DoD|Army|Navy|Naval|NAVSEA|NAVAIR|Air Force|Space "
                    r"Force|Marine Corps|Defense Logistics|DLA|DARPA|Missile Defense|Special Operations|SOCOM|"
                    r"Department of Energy|DOE|NASA|Veterans Affairs|Homeland Security|DHS|TSA|Customs and Border|"
                    r"FEMA|Coast Guard|Department of State|USAID|Department of|U\.S\. Government|federal government|"
                    r"government contract|GSA|General Services Administration|Corps of Engineers|NOAA|FAA|"
                    r"Federal Aviation|Bureau of Prisons|Postal Service|Medicare|CMS)\b")
AWARD_RE = re.compile(r"\b(award(ed|s)?|contract|order|grant|task order|delivery order|option|funding|modification)\b",
                      re.I)


def _strip_html(x):
    x = re.sub(r"(?is)<(script|style).*?</\1>", " ", x)
    x = re.sub(r"(?s)<[^>]+>", " ", x)
    x = x.replace("&nbsp;", " ").replace("&#160;", " ").replace("&amp;", "&")
    x = re.sub(r"&#\d+;|&[a-z]+;", " ", x)
    return re.sub(r"\s+", " ", x).strip()


def timing_sample(n_each=20, seed=220):
    """For 20 civilian and 20 Defense design-period events (liquid, largest row of the company-day, no other
    event of the company in the 10 trading days before): every 8-K document of the company filed within 45
    calendar days of the action date that EDGAR full-text search returns for award words; each is fetched and
    scored (government word, award word, a dollar amount). The candidate list is written for manual reading."""
    e, _ = load_events()
    x = e[(e.action_date >= DESIGN[0]) & (e.action_date <= DESIGN[1]) & e.liquid & e.fresh10]
    smp = pd.concat([x[x.grp == g].sample(min(n_each, (x.grp == g).sum()), random_state=seed)
                     for g in ("civilian", "Defense")]).sort_values("action_date")
    rows = []
    for k, r in enumerate(smp.itertuples()):
        a = (r.action_date - pd.Timedelta(days=45 + k % 3)).strftime("%Y-%m-%d")       # vary the range (FTS cache)
        b = (r.action_date + pd.Timedelta(days=45 + k % 5)).strftime("%Y-%m-%d")
        url = ("https://efts.sec.gov/LATEST/search-index?q=contract%20OR%20award%20OR%20awarded%20OR%20grant%20OR%20order"
               f"&ciks={int(r.cik):010d}&forms=8-K&dateRange=custom&startdt={a}&enddt={b}")
        fn = cpath("fts", f"{int(r.cik)}_{r.action_date:%Y%m%d}.json")
        if os.path.exists(fn):
            j = json.load(open(fn))
        else:
            j = sec_get(url).json()
            json.dump(j, open(fn, "w"))
        hits = j.get("hits", {}).get("hits", [])
        base = dict(ticker=r.ticker, sec_name=r.sec_name, grp=r.grp, cls=r.cls, action_date=r.action_date,
                    obligation=r.obligation, ceiling=r.ceiling, ratio=r.ratio, agency=r.sub_agency,
                    report_lag_days=r.report_lag_days, ret_m10_m1=r.ret_m10_m1, ret_d0=r.ret_d0,
                    description=(r.description or "")[:80], n_hits=len(hits))
        if not hits:
            rows.append(base)
        for h in hits[:25]:
            so = h["_source"]
            acc, doc = h["_id"].split(":")
            dfn = cpath("fts", "docs", acc + "_" + doc.replace("/", "_"))
            if os.path.exists(dfn):
                txt = open(dfn, encoding="utf-8", errors="replace").read()
            else:
                q = sec_get(f"https://www.sec.gov/Archives/edgar/data/{int(r.cik)}/{acc.replace('-', '')}/{doc}")
                txt = _strip_html(q.text) if q is not None else ""
                open(dfn, "w", encoding="utf-8").write(txt)
            gov = sorted(set(m.group(0) for m in GOV_RE.finditer(txt)))
            amt = re.findall(r"\$\s?[\d,.]+\s?(?:million|billion|M\b)", txt)[:4]
            rows.append(dict(base, file_date=so.get("file_date"), form=so.get("form"), doc_type=so.get("file_type"),
                             items=",".join(so.get("items") or []), gov_words=";".join(gov)[:80],
                             amounts=";".join(amt), award_words=len(AWARD_RE.findall(txt)),
                             days_from_action=(pd.Timestamp(so.get("file_date")) - r.action_date).days,
                             title=txt[:220], doc=h["_id"]))
    out = pd.DataFrame(rows)
    out.to_csv(cpath("timing_candidates.csv"), index=False)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what == "awards":
        fetch_awards(sys.argv[2] if len(sys.argv) > 2 else "contracts", int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    elif what == "sec":
        fetch_sec()
    elif what == "f345":
        fetch_f345()
    elif what == "events":
        build_events()
    elif what == "bars":
        fetch_bars()
    elif what == "finish":
        counts_by_year(finish_events())
    elif what == "look":
        first_look()
    elif what == "timing":
        timing_sample()
