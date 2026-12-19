"""Study 213: growth in website traffic rank as a monthly stock signal.

Question: Armstrong, Konchitchki and Zhang (The Accounting Review, Nov 2025) find with paid Similarweb data that firms in
the top quartile of month-over-month growth in website visits beat the bottom quartile by 0.4-0.9% a month (May 2017 to
March 2020), mostly consumer-facing firms and stocks with low institutional ownership. Does a free substitute, the change
in the rank of the company's domain in public top-1M popularity lists, carry the effect, and can a $10,000 account trade
it after costs?

Data
  Mapping: Wikidata, companies with a ticker on NYSE / Nasdaq / NYSE American (P414 + P249) and an official website
    (P856, deprecated values dropped). Ticker statements that ended before 2017 are dropped. The website is reduced to
    its registered domain. A domain claimed by more than one company is kept only for the company whose name matches
    the domain, else dropped (parent / unrelated-site guard). Prices decide which bars belong to the company: Alpaca
    daily bars with volume (Alpaca pads a reused symbol's idle years with flat zero-volume bars) are split into runs,
    a gap above 45 calendar days starting a new run. If the Wikidata label or an alias matches the current Alpaca
    asset name, the symbol keeps its last run. Otherwise (delisted names, reused symbols) runs outside the company's
    founding / dissolution dates are dropped and the run at the Wikidata ticker end or start date is kept, else the
    first run; a symbol that still trades today under a name that does not match is dropped as unverifiable.
    One ticker per Wikidata company per month (the most traded).
    Known limits: the website and the consumer flag are as of 2026 (not point in time); Wikidata covers better-known
    firms; the official website is often the corporate site rather than the shop (carnivalcorp.com, nytco.com);
    a company that re-listed after a long halt keeps only its latest run.
  Ranks: Cisco Umbrella daily top-1M (DNS-query popularity, from 2017-01) is the main list because it covers the whole
    choice period. Tranco (from 2019-03, a 30-day average of several lists, registered domains only) is a second list
    reported next to it, not a choice. Only rows for mapped domains are kept (data/local/webrank/).
    Umbrella rank of a domain = better of `domain` and `www.domain`. Firm rank = best rank over its domains.
    A firm missing from the list is set to rank 1,000,001.
  Prices: Alpaca daily bars, adjustment="all" for returns, raw closes and volumes for price, dollar volume and costs.
    The adjusted series has errors (over-adjusted spin-offs, missing reverse splits, symbol hand-overs); clean_index
    repairs the detectable ones before any return test. Smaller errors of the same kind remain (noise for the
    portfolio and its benchmark alike). A delisted name is sold at its last exchange close (no OTC losses).
  Sectors: data/store/sectors.parquet (Nasdaq screener), Wikidata industry (P452) and instance-of (P31) labels.

Design (all of it fixed before any return was computed, 2026-12-19)
  Window: the last 7 daily files of each calendar month. (The brief said 5; 7 is used so that every window holds each
    weekday once: Umbrella ranks of shopping sites rise at weekends and business sites fall, and a 5-day window would mix
    that into the signal. The 5-day version is reported as a check, not a choice.) At least 4 files per window.
  Signal for formation month m: L(m-h) - L(m), L = mean log rank over the window, h = 1 or 3 months. Positive = the
    rank number fell = traffic share grew. A firm must be inside the top 1M on at least half the window days in month m
    or in month m-h (two windows outside the list carry no information).
  Trade: at the close of the first trading day of month m+1 buy the top quartile by signal, equal weight; hold to the
    close of the first trading day of month m+2. A name with no bar on the exit day is sold at its last close (delisting).
  Tradable: raw close >= $2 and 20-day median dollar volume >= $200,000 on the day before entry (the range the spread
    model was fitted on), a bar on the entry day, and at least 12 names in the quartile.
  Universes: (a) all mapped firms; (b) consumer-facing firms with a transactional site; (c) consumer-facing firms outside
    the 500 most traded US stocks by 20-day median dollar volume (ranked among mapped names plus every ticker in
    sectors.parquet). (c) is the main candidate: funds with paid traffic data cannot deploy much there.
  Consumer-facing rule (written before returns): Nasdaq industry in CONSUMER_IND, or a Wikidata industry / instance
    label matching CONSUMER_WD, or the company name matching CONSUMER_NAME. Makers of packaged goods and banks are out.
  Costs: per side, quoted half-spread from core.half_spread_model at "15:45" + 2 bp slippage, charged on names entering
    (at the new weight) and names leaving (at the old weight).
  Benchmarks: the same universe's equal-weight average over the same dates (main, no costs charged to it) and SPY.
  Protocol: choose h in {1, 3} and the universe in {a, b, c} on formation months 2017-04..2021-12 only, by the t-statistic
    of monthly net excess over the universe average; write results/study213_frozen.json; then score formation months
    2022-01..2026-10 once (2026-11 cannot be scored: its exit day is in January 2027).
  Pass: confirmation net excess over the universe average with t > 2 (monthly), net Sharpe above SPY's over the same
    months, and positive net excess in at least 3 of the 5 calendar years 2022-2026.
  Also reported: top-minus-bottom quartile spread before costs (does the free rank carry the published effect at all),
    the same on Tranco ranks, firms ranked inside the top 100k only, months flagged as list-method breaks left out, the
    5-day window, and whether the signal predicts the next EPS surprise (data/store/earnings, 2019-06 on).

  Added after the confirmation run, descriptive only: the same grid on the paper's own months (tag
    paper_window_2017_2020), and a fixed tie-break between two symbols of one company (changes the choice grid by
    less than 0.003 in t; results/study213_grid.csv and the frozen file are the versions written at freeze time).

    python src/study213_web_traffic.py prices | map | ranks | panel | checks | discover | confirm | earnings
Output: results/study213_mapping.csv (ticker -> domains, flags), results/study213_shared_domains.csv,
        results/study213_unverified_symbols.csv, results/study213_breaks.csv (list-method checks),
        results/study213_grid.csv (choice-period grid), results/study213_frozen.json,
        results/study213_confirm.csv (confirmation, by year, checks), results/study213_monthly.csv (monthly returns),
        results/study213_earnings.csv; caches under data/local/webrank/

Result (2026-12-19): Reject. Frozen h = 3 months, consumer-facing firms. Confirmation 2022-01..2026-10: top quartile
+0.25% a month gross, +0.12% net, universe average +0.38%, SPY +1.05%; net excess -0.27% a month (t -1.55), net
Sharpe 0.06 vs SPY 0.86, positive net excess in 1 of 5 years. Top-minus-bottom quartile: +0.88% a month (t 1.6) in
2017-21, -0.37% (t -1.1) in 2022-26. On the paper's own months the 1-month signal does show the published size
(+0.43% all firms, +0.77% consumer, +0.94% consumer outside the top 500, t about 2); it is absent afterwards.
"""
import io
import json
import os
import re
import sys
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

import alpaca_data as A
from core import RES, half_spread_model

WR = os.path.join(A.LOCAL, "webrank")
UA = {"User-Agent": "nooptoo-research/1.0 (stock research script)"}
FROZEN = os.path.join(RES, "study213_frozen.json")
MISSING = 1_000_001
WIN, MIN_DAYS = 7, 4
CHOICE = ("2017-04", "2021-12")
CONFIRM = ("2022-01", "2026-10")
START, END = "2017-01-01T00:00:00Z", "2026-12-19T00:00:00Z"

CONSUMER_IND = {
    "Apparel", "Auto & Home Supply Stores", "Automotive Aftermarket", "Books", "Catalog/Specialty Distribution",
    "Clothing/Shoe/Accessory Stores", "Consumer Electronics/Appliances", "Consumer Electronics/Video Chains",
    "Consumer Specialties", "Department/Specialty Retail Stores", "Food Chains", "Home Furnishings", "Hotels/Resorts",
    "Motor Vehicles", "Auto Manufacturing", "Movies/Entertainment", "Newspapers/Magazines", "Other Consumer Services",
    "Other Specialty Stores", "RETAIL: Building Materials", "Recreational Games/Products/Toys", "Restaurants",
    "Retail-Auto Dealers and Gas Stations", "Services-Misc. Amusement & Recreation", "Shoe Manufacturing",
    "Retail-Drug Stores and Proprietary Stores", "Finance: Consumer Services", "Cable & Other Pay Television Services",
    "Retail: Computer Software & Peripheral Equipment", "Garments and Clothing", "Transportation Services"}
CONSUMER_WD = re.compile(
    r"retail|e-commerce|restaurant|fast food|food service|system catering|gastronomy|airline|air transport|tourism|"
    r"travel|hospitality|hotel|video game|game industry|gambling|casino|clothing|fashion|footwear|cosmetics|"
    r"consumer electronics|streaming|dot-com|website|mobile app|online|supermarket|automobile manufacturer|leisure|"
    r"entertainment|social network|marketplace|dating|fintech|brokerage|subscription|car rental|cruise|"
    r"educational technology|jewel|furniture|toy|food delivery|ridesharing|taxi|social media|social networking|"
    r"bedding|mattress|car dealership")
CONSUMER_NAME = re.compile(
    r"\.com|airlines|airways|air lines|cruise|restaurant|pizza|burger|steakhouse|grill|cafe|coffee|stores|outfitters|"
    r"hotels|resorts|casino|fitness|travel|vacation|rent-a-car|motors", re.I)
SUFFIX = set("inc incorporated corp corporation company companies co ltd limited plc sa nv ag se lp llc holdings holding "
             "group the and of".split())
SLD2 = {"co", "com", "net", "org", "gov", "ac", "edu", "ne", "or"}
# hosts that are platforms, not company sites
PLATFORM = {"facebook.com", "twitter.com", "x.com", "linkedin.com", "youtube.com", "instagram.com", "archive.org",
            "wordpress.com", "blogspot.com", "wixsite.com", "sec.gov", "bloomberg.com", "wikipedia.org", "github.io",
            "google.com", "yahoo.com", "nasdaq.com", "nyse.com"}


# ---------------------------------------------------------------------------------------------- mapping
def regdom(url):
    host = (urlparse(url if "//" in url else "//" + url).netloc or "").lower().split(":")[0].strip(".")
    p = [x for x in host.split(".") if x]
    if len(p) < 2:
        return None
    if len(p) >= 3 and p[-2] in SLD2 and len(p[-1]) == 2:
        return ".".join(p[-3:])
    return ".".join(p[-2:])


def toks(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("'", "")
    return [t for t in re.sub(r"[^a-z0-9 ]", " ", s).split() if t not in SUFFIX]


def name_match(a, b):
    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return False
    sa, sb = "".join(ta), "".join(tb)
    if ta[0] == tb[0] or (min(len(sa), len(sb)) >= 6 and sa[:6] == sb[:6]):
        return True
    n = min(len(sa), len(sb))
    return n >= 5 and SequenceMatcher(None, sa[:n + 2], sb[:n + 2]).ratio() >= 0.85


def sparql(q):
    for k in range(5):
        r = requests.get("https://query.wikidata.org/sparql", params={"query": q}, timeout=300,
                         headers={**UA, "Accept": "text/csv"})
        if r.status_code == 200:
            return pd.read_csv(io.StringIO(r.text))
        time.sleep(10 * (k + 1))
    raise RuntimeError(f"wikidata {r.status_code}")


Q_SITES = """SELECT ?c ?cLabel ?t ?ex ?w ?wrank ?wend ?tend ?tstart WHERE {
  ?c p:P414 ?s . ?s ps:P414 ?ex ; pq:P249 ?t .
  VALUES ?ex { wd:Q13677 wd:Q82059 wd:Q846626 }
  OPTIONAL { ?s pq:P582 ?tend } OPTIONAL { ?s pq:P580 ?tstart }
  ?c p:P856 ?ws . ?ws ps:P856 ?w ; wikibase:rank ?wrank .
  OPTIONAL { ?ws pq:P582 ?wend }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }"""
Q_IND = """SELECT ?c (GROUP_CONCAT(DISTINCT ?il; separator="|") AS ?ind) (GROUP_CONCAT(DISTINCT ?pl; separator="|") AS ?inst)
WHERE { ?c p:P414 ?s . ?s ps:P414 ?ex ; pq:P249 ?t .
  VALUES ?ex { wd:Q13677 wd:Q82059 wd:Q846626 }
  ?c wdt:P856 ?w .
  OPTIONAL { ?c wdt:P452 ?i . ?i rdfs:label ?il . FILTER(LANG(?il)="en") }
  OPTIONAL { ?c wdt:P31 ?p . ?p rdfs:label ?pl . FILTER(LANG(?pl)="en") } } GROUP BY ?c"""


Q_ALIAS = """SELECT ?c (GROUP_CONCAT(DISTINCT ?a; separator="|") AS ?alias) WHERE {
  ?c p:P414 ?s . ?s ps:P414 ?ex ; pq:P249 ?t .
  VALUES ?ex { wd:Q13677 wd:Q82059 wd:Q846626 }
  ?c wdt:P856 ?w . ?c skos:altLabel ?a . FILTER(LANG(?a)="en") } GROUP BY ?c"""
Q_LIFE = """SELECT ?c (MIN(?i) AS ?born) (MAX(?d) AS ?died) WHERE {
  ?c p:P414 ?s . ?s ps:P414 ?ex ; pq:P249 ?t .
  VALUES ?ex { wd:Q13677 wd:Q82059 wd:Q846626 }
  ?c wdt:P856 ?w . OPTIONAL { ?c wdt:P571 ?i } OPTIONAL { ?c wdt:P576 ?d } } GROUP BY ?c"""


def wikidata():
    out = []
    for name, q in [("wikidata_raw.csv", Q_SITES), ("wikidata_industry.csv", Q_IND), ("wikidata_alias.csv", Q_ALIAS),
                    ("wikidata_life.csv", Q_LIFE)]:
        fn = os.path.join(WR, name)
        if not os.path.exists(fn):
            sparql(q).to_csv(fn, index=False)
        out.append(pd.read_csv(fn))
    return out


def same_company(label, alias, doms, alpaca_name):
    """Wikidata company vs Alpaca asset name: label or an alias matches, or the label is the initials of the asset
    name, or the asset name starts with the website's name."""
    if not isinstance(alpaca_name, str):
        return False
    names = [label] + (alias.split("|") if isinstance(alias, str) else [])
    if any(name_match(n, alpaca_name) for n in names):
        return True
    tb = toks(alpaca_name)
    sb, initials = "".join(tb), "".join(t[0] for t in tb)
    lab = "".join(toks(label))
    if len(lab) >= 3 and (initials.startswith(lab) or lab == "".join(t[0] for t in alpaca_name.lower().split())[:len(lab)]):
        return True
    return any(len(d.split(".")[0]) >= 3 and sb.startswith(re.sub(r"[^a-z0-9]", "", d.split(".")[0])) for d in doms)


def build_candidates():
    """Wikidata -> one row per (ticker, company) with its domains. No prices yet."""
    w, ind, al, life = wikidata()
    n_raw = w.t.nunique()
    w["t"] = w.t.astype(str).str.strip().str.upper()
    w = w[w.t.str.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?")]
    w = w[~w.wrank.str.endswith("DeprecatedRank")]
    w["tend"] = pd.to_datetime(w.tend, errors="coerce", utc=True).dt.tz_localize(None)
    w["tstart"] = pd.to_datetime(w.tstart, errors="coerce", utc=True).dt.tz_localize(None)
    w = w[~(w.tend < "2017-01-01")]
    w["dom"] = w.w.map(regdom)
    w = w[w.dom.notna() & ~w.dom.isin(PLATFORM)]
    w["qid"] = w.c.str.rsplit("/", n=1).str[-1]
    g = w.groupby(["t", "qid"]).agg(label=("cLabel", "first"), doms=("dom", lambda x: sorted(set(x))),
                                    tend=("tend", "max"), tstart=("tstart", "min")).reset_index()
    ind["qid"] = ind.c.str.rsplit("/", n=1).str[-1]
    al["qid"] = al.c.str.rsplit("/", n=1).str[-1]
    life["qid"] = life.c.str.rsplit("/", n=1).str[-1]
    for k in ["born", "died"]:
        life[k] = pd.to_datetime(life[k], errors="coerce", utc=True).dt.tz_localize(None)
    g = g.merge(life[["qid", "born", "died"]], on="qid", how="left")
    g = g.merge(ind[["qid", "ind", "inst"]], on="qid", how="left").merge(al[["qid", "alias"]], on="qid", how="left")
    print("wikidata tickers raw", n_raw, "after format / pre-2017 / deprecated filters", g.t.nunique(),
          "companies", g.qid.nunique())
    return g


def cmd_map():
    """Final mapping: needs the price runs (cmd_prices) to decide which symbol history belongs to the company."""
    g = build_candidates()
    act = pd.read_parquet(os.path.join(A.LOCAL, "alpaca_assets_active.parquet"))
    ina = pd.read_parquet(os.path.join(A.LOCAL, "alpaca_assets_inactive.parquet"))
    act = act[act.exchange != "OTC"].set_index("symbol").name
    ina = ina[~ina.symbol.isin(act.index)].drop_duplicates("symbol").set_index("symbol").name
    g["alpaca_name"] = g.t.map(act).fillna(g.t.map(ina))
    g["is_active"] = g.t.isin(act.index)
    g["nm"] = [same_company(l, al, ds, a) for l, al, ds, a in zip(g.label, g.alias, g.doms, g.alpaca_name)]
    runs = pd.read_parquet(os.path.join(WR, "runs.parquet"))
    rows, unverified = [], []
    for t, x in g.groupby("t"):
        r = runs[runs.ticker == t].sort_values("a")
        if not len(r):
            continue
        ok = x[x.nm]
        if len(ok):
            x = ok
        if len(ok) and x.is_active.iloc[0]:
            run, how = r.iloc[-1], "name=active asset, last run"
        else:
            # a run that ended before the company was founded, or began after it was dissolved, is another company's
            born, died = x.born.min(), x.died.max()
            if pd.notna(born):
                r = r[r.b >= born]
            if pd.notna(died):
                r = r[r.a <= died + pd.Timedelta(days=365)]
            if not len(r):
                continue
            te, ts = x.tend.max(), x.tstart.min()
            if pd.notna(te) and ((r.a <= te) & (r.b >= te - pd.Timedelta(days=400))).any():
                run, how = r[(r.a <= te)].iloc[-1], "run at Wikidata ticker end date"
            elif pd.notna(ts) and (r.b >= ts).any() and ts > r.a.iloc[0]:
                run, how = r[r.b >= ts].iloc[0], "run at Wikidata ticker start date"
            else:
                run, how = r.iloc[0], "first run"
            if len(ok):
                how = "name=inactive asset, " + how
            elif x.is_active.iloc[0] and run.b >= pd.Timestamp("2026-11-15"):
                # the symbol trades today under a name that is not this company's: the bars cannot be tied to it
                unverified.append(dict(ticker=t, label=x.label.iloc[0], alpaca_name=x.alpaca_name.iloc[0], run_a=run.a))
                continue
        rows.append(dict(ticker=t, qid=x.qid.iloc[0], qids="|".join(x.qid), label=x.label.iloc[0],
                         alpaca_name=x.alpaca_name.iloc[0], name_ok=bool(len(ok)), n_companies=len(x), how=how,
                         doms=sorted(set(d for ds in x.doms for d in ds)), run_a=run.a, run_b=run.b, n_runs=len(r),
                         ind="|".join(str(s) for s in x.ind.dropna()), inst="|".join(str(s) for s in x.inst.dropna())))
    m = pd.DataFrame(rows)
    n_px = len(m) + len(unverified)
    pd.DataFrame(unverified).to_csv(os.path.join(RES, "study213_unverified_symbols.csv"), index=False)
    print("dropped, symbol now trades under another name:", len(unverified))
    # domain shared by more than one company: keep it for the company whose name matches the domain, else drop
    dq = m.explode("doms").rename(columns={"doms": "dom"})
    nq = dq.groupby("dom").qid.nunique()
    shared = set(nq[nq > 1].index)
    def keep(r):
        if r.dom not in shared:
            return True
        stem = re.sub(r"[^a-z0-9]", "", r.dom.split(".")[0])
        lab = "".join(toks(r.label))
        return len(stem) >= 3 and (lab.startswith(stem) or stem.startswith(lab))
    dq["keep"] = dq.apply(keep, axis=1)
    still = dq[dq.keep].groupby("dom").qid.nunique()
    dq.loc[dq.dom.isin(still[still > 1].index), "keep"] = False      # still ambiguous -> nobody gets it
    sh = dq[dq.dom.isin(shared)].sort_values("dom")[["dom", "ticker", "label", "keep"]]
    sh.to_csv(os.path.join(RES, "study213_shared_domains.csv"), index=False)
    kept = dq[dq.keep].groupby("ticker").dom.apply(lambda x: "|".join(sorted(set(x))))
    m["domains"] = m.ticker.map(kept)
    m["shared_dropped"] = m.ticker.map(dq[~dq.keep].groupby("ticker").dom.apply("|".join)).fillna("")
    n_shared_out = int(m.domains.isna().sum())
    m = m[m.domains.notna()].drop(columns="doms")
    sec = pd.read_parquet(os.path.join(A.ROOT, "data", "store", "sectors.parquet")).set_index("ticker")
    cur = m.how.str.startswith("name=active")           # sector labels belong to the current holder of the symbol
    m["sector"] = np.where(cur, m.ticker.map(sec.sector), None)
    m["industry"] = np.where(cur, m.ticker.map(sec.industry), None)
    m["consumer"] = (m.industry.isin(CONSUMER_IND)
                     | (m.ind + "|" + m.inst).str.lower().str.contains(CONSUMER_WD)
                     | m.label.str.contains(CONSUMER_NAME))
    m["delisted"] = m.run_b < pd.Timestamp("2026-11-15")
    m.to_csv(os.path.join(RES, "study213_mapping.csv"), index=False)
    print("tickers with Wikidata site:", g.t.nunique(), "| with Alpaca bars 2017+:", n_px,
          "| lost to shared domains:", n_shared_out, "| mapped:", len(m), "| companies:", m.qid.nunique())
    print("delisted:", int(m.delisted.sum()), "| consumer:", int(m.consumer.sum()),
          "| name-mismatch kept on run rule:", int((~m.name_ok).sum()), "| multi-run symbols:", int((m.n_runs > 1).sum()))
    print("shared domains:", len(shared), "kept for one company:", int(sh[sh.keep].dom.nunique()))
    print(m.how.value_counts().to_string())


# ---------------------------------------------------------------------------------------------- prices
def fetch_bars(syms, adjustment, fn, chunk=40, workers=2):
    """Daily bars 2017-01..today for syms, cached in fn (date, ticker, c, v). Read-only market data.
    Finished chunks go to part files so memory stays small and a rerun resumes."""
    pd_dir = fn + ".parts"
    os.makedirs(pd_dir, exist_ok=True)
    dn = os.path.join(WR, "done_" + os.path.basename(fn))
    done = set(pd.read_parquet(dn).ticker) if os.path.exists(dn) else set()
    todo = sorted(set(syms) - done)
    if not todo and os.path.exists(fn):
        return pd.read_parquet(fn)
    if os.path.exists(fn) and not os.listdir(pd_dir):
        os.replace(fn, os.path.join(pd_dir, "base.parquet"))
    groups = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]

    def one(gp):
        d = A.bars(gp, "1Day", START, END, adjustment=adjustment)
        if len(d):
            d["date"] = d.ts.dt.normalize()
            d = pd.DataFrame({"date": d.date.values, "ticker": d.ticker.astype("string[pyarrow]").values,
                              "c": d.c.values.astype("float32"), "v": d.v.values.astype("float64")})
            d.to_parquet(os.path.join(pd_dir, f"{gp[0]}_{len(gp)}.parquet"), index=False)
        return gp
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, gp in enumerate(ex.map(one, groups)):
            done |= set(gp)
            if i % 10 == 0:
                pd.DataFrame({"ticker": sorted(done)}).to_parquet(dn, index=False)
                print(os.path.basename(fn), i, "/", len(groups), f"{time.time() - t0:.0f}s", flush=True)
    out = pd.concat([pd.read_parquet(os.path.join(pd_dir, f)) for f in sorted(os.listdir(pd_dir))], ignore_index=True)
    out["ticker"] = out.ticker.astype("string[pyarrow]")
    out = out.drop_duplicates(["date", "ticker"])
    out.to_parquet(fn, index=False, compression="zstd")
    pd.DataFrame({"ticker": sorted(done)}).to_parquet(dn, index=False)
    return out


def cmd_prices():
    g = build_candidates()
    cand = sorted(set(g.t))
    sec = pd.read_parquet(os.path.join(A.ROOT, "data", "store", "sectors.parquet"))
    broad = sorted(set(sec.ticker[sec.ticker.str.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?")]) | set(cand))
    adj = fetch_bars(cand + ["SPY"], "all", os.path.join(WR, "px_all.parquet"))
    raw = fetch_bars(broad + ["SPY"], "raw", os.path.join(WR, "px_raw.parquet"))
    print("adj rows", len(adj), adj.ticker.nunique(), "raw rows", len(raw), raw.ticker.nunique())
    # Alpaca pads a reused symbol's idle years with flat zero-volume bars: only days with trades count
    a = adj[adj.ticker.isin(cand) & (adj.v > 0)].sort_values(["ticker", "date"])
    gap = a.groupby("ticker").date.diff().dt.days
    a["run"] = (gap > 45).groupby(a.ticker).cumsum()
    runs = a.groupby(["ticker", "run"]).agg(a=("date", "min"), b=("date", "max"), n=("date", "size")).reset_index()
    runs.to_parquet(os.path.join(WR, "runs.parquet"), index=False)
    print("symbols with bars", runs.ticker.nunique(), "of", len(cand), "| with more than one run",
          int((runs.groupby("ticker").size() > 1).sum()))


# ---------------------------------------------------------------------------------------------- rank lists
def window_days(first="2017-01", last="2026-11", win=WIN):
    out = []
    for p in pd.period_range(first, last, freq="M"):
        e = p.to_timestamp("M").normalize()
        out += [(str(p), e - pd.Timedelta(days=k)) for k in range(win)]
    return out


def mapped_domains():
    """Every candidate domain (a superset of the final mapping, so the download does not wait for prices)."""
    g = build_candidates()
    return sorted(set(d for ds in g.doms for d in ds))


def _filter(fh, doms, www):
    """Lines 'rank,domain' -> {domain: best rank} for mapped domains. www=True also accepts www.domain."""
    d = pd.read_csv(fh, names=["rank", "dom"], header=None, dtype={"rank": "int32", "dom": "string"},
                    on_bad_lines="skip", keep_default_na=False)
    n = len(d)
    if www:
        d["dom"] = d.dom.str.removeprefix("www.")
    d = d[d.dom.isin(doms)]
    return d.groupby("dom")["rank"].min().astype(int).to_dict(), n


def get_umbrella(day, doms):
    url = f"http://s3-us-west-1.amazonaws.com/umbrella-static/top-1m-{day:%Y-%m-%d}.csv.zip"
    for k in range(4):
        try:
            r = requests.get(url, timeout=120, headers=UA)
        except requests.RequestException:
            time.sleep(3 * (k + 1))
            continue
        if r.status_code in (403, 404):
            return None, 0
        if r.status_code == 200:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            with z.open(z.namelist()[0]) as fh:
                return _filter(fh, doms, True)
        time.sleep(3 * (k + 1))
    return None, 0


def get_tranco(day, doms):
    for k in range(5):
        try:
            r = requests.get("https://tranco-list.eu/daily_list_id", params={"date": f"{day:%Y-%m-%d}"}, timeout=60,
                             headers=UA)
            if r.status_code == 200 and r.text.strip() not in ("", "null"):
                lid = r.text.strip().strip('"')
                r2 = requests.get(f"https://tranco-list.eu/download/{lid}/1000000", timeout=300, headers=UA)
                if r2.status_code == 200:
                    return _filter(io.BytesIO(r2.content), doms, False)
            elif r.status_code == 200:
                return None, 0
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    return None, 0


def cmd_ranks():
    doms = set(mapped_domains())
    print("mapped domains", len(doms), flush=True)
    for src, getter, first, workers in [("umbrella", get_umbrella, "2017-01", 4), ("tranco", get_tranco, "2019-03", 2)]:
        if len(sys.argv) > 2 and sys.argv[2] != src:
            continue
        os.makedirs(os.path.join(WR, src), exist_ok=True)
        days = window_days(first)
        for mon in sorted(set(m for m, _ in days), reverse="--reverse" in sys.argv):
            fn = os.path.join(WR, src, f"{mon}.parquet")
            if os.path.exists(fn):
                continue
            dd = [d for m, d in days if m == mon]
            with ThreadPoolExecutor(workers) as ex:
                res = list(ex.map(lambda d: getter(d, doms), dd))
            rows = [(d, k, v, n) for d, (b, n) in zip(dd, res) if b is not None for k, v in b.items()]
            x = pd.DataFrame(rows, columns=["date", "dom", "rank", "n_lines"])
            x.to_parquet(fn + ".tmp", index=False)
            os.replace(fn + ".tmp", fn)
            print(src, mon, "files", sum(b is not None for b, _ in res), "rows", len(x), flush=True)


# ---------------------------------------------------------------------------------------------- panel
def load_ranks(src):
    d = os.path.join(WR, src)
    r = pd.concat([pd.read_parquet(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".parquet")],
                  ignore_index=True)
    r["date"] = pd.to_datetime(r.date)
    return r


def firm_logrank(src, mp):
    """Daily log rank per ticker (best of its domains), dates x tickers; missing from the list = log(1,000,001)."""
    r = load_ranks(src)
    wide = np.log(r.pivot_table(index="date", columns="dom", values="rank", aggfunc="min").fillna(MISSING))
    miss = pd.Series(np.log(MISSING), index=wide.index)
    out = {}
    for t, ds in zip(mp.ticker, mp.domains):
        cols = [d for d in ds.split("|") if d in wide.columns]
        out[t] = wide[cols].min(axis=1) if cols else miss
    return pd.DataFrame(out)


def monthly_L(fl, win, min_days):
    """Mean log rank over the last `win` calendar days of each month -> (L, share of days inside the list)."""
    me = fl.index.to_period("M").to_timestamp("M").normalize()
    x = fl[(me - fl.index).days < win]
    mon = x.index.to_period("M")
    n = x.groupby(mon).size()
    L = x.groupby(mon).mean()
    inside = (x < np.log(MISSING) - 1e-9).groupby(mon).mean()
    full = pd.period_range(L.index.min(), L.index.max(), freq="M")
    L[n.reindex(L.index).values < min_days] = np.nan
    return L.reindex(full), inside.reindex(full)


def signals(fl, tag, win=WIN, min_days=MIN_DAYS):
    L, ins = monthly_L(fl, win, min_days)
    parts = []
    for h in (1, 3):
        sg = L.shift(h) - L
        ok = (ins >= 0.5) | (ins.shift(h) >= 0.5)
        sg = sg.where(ok)
        parts.append(sg.stack().rename(f"sig{h}_{tag}"))
        if tag == "umb":
            parts.append((np.exp(L.shift(h)) <= 1e5).where(sg.notna()).stack().rename(f"in100k_{h}"))
    if tag == "umb":
        parts.append(np.exp(L).stack().rename("rank_now"))
    out = pd.concat(parts, axis=1)
    out.index.names = ["month", "ticker"]
    return out


# days where neither Alpaca series is right (raw = adjusted, but the move is a separation, a symbol hand-over or an ADR
# ratio change, not a price move); found by listing one-day moves beyond -60% / +150% in liquid names before any
# return test. Return set to 0.
NOT_A_MOVE = {("BHVN", "2022-10-04"), ("IAC", "2020-07-01"), ("UHAL", "2022-11-10"), ("CBD", "2021-03-08"),
              ("IX", "2025-02-28"), ("GLT", "2024-11-04")}


def clean_index(adjc, rawc, rawv):
    """Total-return index per ticker (dates x tickers) from adjustment="all" closes, repaired where Alpaca is wrong.
    1. Alpaca's "all" series over-adjusts some spin-offs (APTV 2017-12-05: raw -15%, adjusted -72%; IP 2026 goes
       negative). Where the adjusted and raw one-day returns differ by more than 20 points, the one with the smaller
       absolute log move is used (a split: adjusted; a broken spin-off adjustment: raw).
    2. Some reverse splits are missing from both series (TST 2019-04-26 +916%, NILE 2019-08-06 +2,831%). A one-day
       gain above 150% on less than 10x the usual dollar volume is treated as one (real spikes of that size traded
       20x to 10,000x the usual volume in this sample) and set to 0.
    3. The hand-listed days in NOT_A_MOVE are set to 0."""
    has = adjc.notna()
    rawc, rawv = rawc.where(has), rawv.where(has)
    with np.errstate(invalid="ignore", divide="ignore"):
        la = np.log((adjc / adjc.ffill().shift(1)).where(lambda x: x > 0))
        lr = np.log(rawc / rawc.ffill().shift(1))
    first = has & ~has.shift(1, fill_value=False).cummax()
    bad = has & ~first & (la.isna() | ((np.exp(la) - np.exp(lr)).abs() > 0.2))
    use_raw = bad & lr.notna() & (la.isna() | (lr.abs() < la.abs()))
    x = la.where(~use_raw, lr)
    dv = rawc * rawv
    usual = dv.rolling(20, min_periods=5).median().shift(1)
    rsplit = (x > np.log(2.5)) & (dv < 10 * usual)
    x = x.mask(rsplit, 0.0)
    n_hand = 0
    for t, d in NOT_A_MOVE:
        if t in x.columns and pd.Timestamp(d) in x.index:
            x.loc[pd.Timestamp(d), t] = 0.0
            n_hand += 1
    print("daily returns repaired with the raw series:", int(use_raw.values.sum()), "of", int(has.values.sum()),
          "| unadjusted reverse splits set to 0:", int(rsplit.values.sum()), "| hand-listed:", n_hand,
          "| unusable (set to 0):", int((x.isna() & has & ~first).values.sum()))
    return np.exp(x.fillna(0.0).cumsum()).where(has)


def wide(df, col, days, dtype="float32"):
    """Long -> dates x tickers array without pandas pivot (which needs several GB on 13M rows)."""
    ti, tick = pd.factorize(df.ticker)
    di = days.get_indexer(df.date)
    arr = np.full((len(days), len(tick)), np.nan, dtype)
    arr[di[di >= 0], ti[di >= 0]] = df[col].values[di >= 0]
    return pd.DataFrame(arr, index=days, columns=pd.Index(tick, dtype=object))


def cmd_panel():
    mp = pd.read_csv(os.path.join(RES, "study213_mapping.csv"), parse_dates=["run_a", "run_b"])
    fu = firm_logrank("umbrella", mp)
    sg = signals(fu, "umb").join(signals(fu, "umb5", win=5, min_days=3), how="outer").join(
        signals(firm_logrank("tranco", mp), "tr"), how="outer").reset_index()
    del fu
    mapped = set(mp.ticker)
    adj = pd.read_parquet(os.path.join(WR, "px_all.parquet"))
    adj = adj[adj.v > 0]                             # zero-volume bars are padding, not trading days
    days = pd.DatetimeIndex(sorted(adj.date[adj.ticker == "SPY"].unique()))
    spy = adj[adj.ticker == "SPY"].set_index("date").c
    a = adj[adj.ticker.isin(mapped)].merge(mp[["ticker", "run_a", "run_b"]], on="ticker")
    del adj
    a = a[(a.date >= a.run_a) & (a.date <= a.run_b)]                 # only the company's own run of the symbol
    adjc = wide(a, "c", days, "float64")
    del a
    raw = pd.read_parquet(os.path.join(WR, "px_raw.parquet"))
    raw = raw[raw.v > 0]
    rawc, rawv = wide(raw, "c", days, "float64"), wide(raw, "v", days, "float64")
    del raw
    adv = (rawc * rawv).rolling(20, min_periods=10).median()
    adjw = clean_index(adjc, rawc.reindex(columns=adjc.columns), rawv.reindex(columns=adjc.columns))
    del rawv, adjc
    vol = np.log(adjw / adjw.shift(1)).rolling(20, min_periods=10).std()
    adjf = adjw.ffill()
    ms = pd.Series(days, index=days).groupby(days.to_period("M")).min()   # first trading day of each month
    rows = []
    for m in pd.period_range("2017-02", "2026-10", freq="M"):
        if m + 1 not in ms.index or m + 2 not in ms.index:
            continue
        e, x = ms[m + 1], ms[m + 2]
        pre = days[days.get_loc(e) - 1]
        top500 = set(adv.loc[pre].drop("SPY").dropna().sort_values(ascending=False).index[:500])
        d = pd.DataFrame({"entry_c": adjw.loc[e], "exit_c": adjf.loc[x], "px": rawc.loc[pre].reindex(adjw.columns),
                          "adv": adv.loc[pre].reindex(adjw.columns), "vol": vol.loc[pre]})
        d = d[d.entry_c.notna()]
        d["ret"] = d.exit_c / d.entry_c - 1
        d["sold_at_last_close"] = adjw.loc[x].reindex(d.index).isna().values
        d["top500"] = d.index.isin(top500)
        d["month"], d["entry"], d["exit"] = m, e, x
        d["spy"] = spy[x] / spy[e] - 1
        rows.append(d.rename_axis("ticker").reset_index())
    P = pd.concat(rows, ignore_index=True)
    P["cost_side"] = half_spread_model(P.adv, P.px, P.vol.clip(lower=1e-3), "15:45") + 2.0
    P["tradable"] = (P.px >= 2) & (P.adv >= 2e5) & P.vol.notna()
    P = P.merge(mp[["ticker", "qid", "consumer"]], on="ticker").merge(sg, on=["month", "ticker"], how="left")
    # one ticker per company per month (share classes, renamed symbols): the most traded
    P = P.sort_values(["adv", "ticker"], ascending=[False, True]).drop_duplicates(["month", "qid"])
    P = P.sort_values(["month", "ticker"])
    P["month"] = P.month.astype(str)
    P.to_parquet(os.path.join(WR, "panel.parquet"), index=False)
    print("panel rows", len(P), "tickers", P.ticker.nunique(), "months", P.month.nunique())
    print(P.groupby(P.month.str[:4]).agg(names=("ticker", "nunique"), tradable=("tradable", "mean"),
                                         sig1=("sig1_umb", lambda s: s.notna().mean()),
                                         sig3=("sig3_umb", lambda s: s.notna().mean()),
                                         tranco=("sig1_tr", lambda s: s.notna().mean()),
                                         consumer=("consumer", "mean"), top500=("top500", "mean")).round(3).to_string())


# ---------------------------------------------------------------------------------------------- data-quality checks
def cmd_checks():
    """List-method breaks: months (and days inside a window) where mapped domains moved together by far more than usual."""
    mp = pd.read_csv(os.path.join(RES, "study213_mapping.csv"))
    rows = []
    for src in ["umbrella", "tranco"]:
        fl = firm_logrank(src, mp)
        r = load_ranks(src)
        nl = r.groupby("date").n_lines.first()
        L, ins = monthly_L(fl, WIN, MIN_DAYS)
        inl = fl < np.log(MISSING) - 1e-9
        # day over day inside a window
        dd = fl.diff().where(inl & inl.shift(1, fill_value=False))
        gap = pd.Series(fl.index, index=fl.index).diff().dt.days
        dday = dd.abs().median(axis=1)[gap == 1]
        base_d = dday.median()
        worst = (dday / base_d).groupby(dday.index.to_period("M")).max()
        both = (ins >= 0.5) & (ins.shift(1) >= 0.5)
        ch = (L - L.shift(1)).where(both)
        mad = ch.abs().median(axis=1)
        base = mad.median()
        for m in L.index:
            a, b = L.loc[m], L.shift(1).loc[m]
            ok = both.loc[m]
            rows.append(dict(list=src, month=str(m), files=int((fl.index.to_period("M") == m).sum()),
                             lines=float(nl[nl.index.to_period("M") == m].median()) if (nl.index.to_period("M") == m).any() else np.nan,
                             firms_in_list=int((ins.loc[m] >= 0.5).sum()), median_abs_change=mad.loc[m],
                             ratio_to_usual=mad.loc[m] / base, median_change=ch.loc[m].median(),
                             rank_corr_prev=a[ok].corr(b[ok], method="spearman") if ok.sum() > 50 else np.nan,
                             entered=int(((ins.loc[m] >= 0.5) & (ins.shift(1).loc[m] < 0.5)).sum()),
                             left=int(((ins.loc[m] < 0.5) & (ins.shift(1).loc[m] >= 0.5)).sum()),
                             worst_day_ratio=worst.get(m, np.nan)))
    b = pd.DataFrame(rows)
    b["break"] = (b.ratio_to_usual > 2.5) | (b.worst_day_ratio > 4) | (b.files < MIN_DAYS)
    b.to_csv(os.path.join(RES, "study213_breaks.csv"), index=False)
    pd.set_option("display.width", 220)
    print(b[b["break"]].round(3).to_string(index=False))
    print(b.groupby("list")[["files", "firms_in_list", "median_abs_change", "rank_corr_prev", "worst_day_ratio"]].median())


def break_months(h, src="umbrella"):
    b = pd.read_csv(os.path.join(RES, "study213_breaks.csv"))
    bm = set(pd.PeriodIndex(b[(b.list == src) & b["break"]].month, freq="M"))
    return {str(m + k) for m in bm for k in range(h)}       # a break in month m touches signals formed in m..m+h-1


# ---------------------------------------------------------------------------------------------- portfolios
UNIV = {"all": lambda P: P.tradable, "consumer": lambda P: P.tradable & P.consumer,
        "consumer_ex500": lambda P: P.tradable & P.consumer & ~P.top500}


def book(P, sig, univ, min_names=12, extra=None):
    """Monthly top-quartile long book. Returns one row per formation month (returns as fractions)."""
    x = P[UNIV[univ](P) & P[sig].notna()]
    if extra is not None:
        x = x[extra(x)]
    cost_now = {m: g.set_index("ticker").cost_side for m, g in P.groupby("month")}
    rows, prev, prev_cost = [], set(), {}
    for m, g in x.groupby("month"):
        q = g[sig].rank(pct=True, method="first")
        top, bot = g[q > 0.75], g[q <= 0.25]
        if len(top) < min_names:
            continue
        now = set(top.ticker)
        c_in = top.set_index("ticker").cost_side
        cn = cost_now[m]
        leave = prev - now
        c_out = sum(cn.get(t, np.nan) if np.isfinite(cn.get(t, np.nan)) else prev_cost[t] for t in leave) / max(len(prev), 1)
        c_ent = c_in[[t for t in now if t not in prev]].sum() / len(now)
        rows.append(dict(month=m, gross=top.ret.mean(), univ=g.ret.mean(), bottom=bot.ret.mean(), spy=g.spy.iloc[0],
                         cost=(c_ent + c_out) / 1e4, n=len(top), n_univ=len(g),
                         turnover=len(now - prev) / len(now), half_spread_bp=c_in.mean() - 2.0))
        prev, prev_cost = now, {**prev_cost, **c_in.to_dict()}
    o = pd.DataFrame(rows).set_index("month")
    o["net"] = o.gross - o.cost
    o["ex_gross"], o["ex_net"], o["q4_q1"] = o.gross - o.univ, o.net - o.univ, o.gross - o.bottom
    return o


def st(r):
    r = r.dropna()
    sd = r.std()
    return r.mean() * 100, (r.mean() / sd * np.sqrt(len(r)) if sd else np.nan), (r.mean() / sd * np.sqrt(12) if sd else np.nan)


def summarize(o, **kw):
    row = dict(**kw, months=len(o), names=o.n.mean(), univ_names=o.n_univ.mean())
    for c in ["gross", "net", "univ", "spy", "ex_gross", "ex_net", "q4_q1"]:
        mean, t, sh = st(o[c])
        row[f"{c}_pct"] = mean
        if c in ("ex_gross", "ex_net", "q4_q1"):
            row[f"{c}_t"] = t
        if c in ("gross", "net", "spy", "univ"):
            row[f"{c}_sharpe"] = sh
    row["cost_pct"] = o.cost.mean() * 100
    row["turnover"] = o.turnover.mean()
    row["half_spread_bp"] = o.half_spread_bp.mean()
    return row


def period(P, a, b):
    return P[(P.month >= a) & (P.month <= b)]


def cmd_discover():
    P = period(pd.read_parquet(os.path.join(WR, "panel.parquet")), *CHOICE)
    rows = [summarize(book(P, f"sig{h}_umb", u), tag="choice_2017_2021", h=h, universe=u)
            for h in (1, 3) for u in UNIV]
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(RES, "study213_grid.csv"), index=False)
    pd.set_option("display.width", 250)
    print(g.round(2).to_string(index=False))
    b = g.sort_values("ex_net_t", ascending=False).iloc[0]
    fz = dict(h=int(b.h), universe=b.universe, list="umbrella", window_days=WIN, choice_months=list(CHOICE),
              choice_ex_net_pct=float(b.ex_net_pct), choice_ex_net_t=float(b.ex_net_t),
              choice_net_sharpe=float(b.net_sharpe), choice_spy_sharpe=float(b.spy_sharpe),
              frozen_on=pd.Timestamp.today().strftime("%Y-%m-%d"), confirm_months=list(CONFIRM),
              pass_rule="confirmation net excess over the universe average t > 2 (monthly), net Sharpe above SPY's, "
                        "positive net excess in at least 3 of 5 years 2022-2026")
    json.dump(fz, open(FROZEN, "w"), indent=1)
    print(json.dumps(fz, indent=1))


def cmd_confirm():
    fz = json.load(open(FROZEN))
    h, u = fz["h"], fz["universe"]
    Pall = pd.read_parquet(os.path.join(WR, "panel.parquet"))
    rows, monthly = [], []
    for tag, (a, b) in [("choice_2017_2021", CHOICE), ("confirm_2022_2026", CONFIRM)]:
        P = period(Pall, a, b)
        o = book(P, f"sig{h}_umb", u)
        rows.append(summarize(o, tag=tag, test="FROZEN", h=h, universe=u))
        monthly.append(o.assign(period=tag))
        for y, oy in o.groupby(o.index.str[:4]):
            rows.append(summarize(oy, tag=tag, test=f"FROZEN year {y}", h=h, universe=u))
        for hh in (1, 3):                                   # every grid cell, for the record (only FROZEN counts)
            for uu in UNIV:
                rows.append(summarize(book(P, f"sig{hh}_umb", uu), tag=tag, test="grid", h=hh, universe=uu))
        checks = [("top 100k only", f"sig{h}_umb", lambda x: x[f"in100k_{h}"] == 1),
                  ("outside top 100k", f"sig{h}_umb", lambda x: x[f"in100k_{h}"] == 0),
                  ("break months left out", f"sig{h}_umb", lambda x: ~x.month.isin(break_months(h))),
                  ("5-day window", f"sig{h}_umb5", None), ("Tranco ranks", f"sig{h}_tr", None),
                  ("Tranco, break months left out", f"sig{h}_tr", lambda x: ~x.month.isin(break_months(h, "tranco")))]
        for name, sig, extra in checks:
            for uu in dict.fromkeys([u, "all", "consumer"]):
                try:
                    rows.append(summarize(book(P, sig, uu, extra=extra), tag=tag, test=name, h=h, universe=uu))
                except (KeyError, AttributeError):
                    pass
    # descriptive only (added after the confirmation run, changes nothing above): the paper's own months, returns
    # May 2017 .. March 2020 = formation 2017-04 .. 2020-02
    Pp = period(Pall, "2017-04", "2020-02")
    for hh in (1, 3):
        for uu in UNIV:
            rows.append(summarize(book(Pp, f"sig{hh}_umb", uu), tag="paper_window_2017_2020", test="grid", h=hh, universe=uu))
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(RES, "study213_confirm.csv"), index=False)
    pd.concat(monthly).to_csv(os.path.join(RES, "study213_monthly.csv"))
    pd.set_option("display.width", 280)
    pd.set_option("display.max_rows", 300)
    cols = ["tag", "test", "h", "universe", "months", "names", "gross_pct", "net_pct", "univ_pct", "spy_pct", "ex_gross_pct",
            "ex_gross_t", "ex_net_pct", "ex_net_t", "q4_q1_pct", "q4_q1_t", "net_sharpe", "spy_sharpe", "cost_pct", "turnover"]
    print(c[cols].round(2).to_string(index=False))
    f = c[(c.tag == "confirm_2022_2026") & (c.test == "FROZEN")].iloc[0]
    yrs = c[(c.tag == "confirm_2022_2026") & c.test.str.startswith("FROZEN year")]
    ok = (f.ex_net_t > 2) and (f.net_sharpe > f.spy_sharpe) and ((yrs.ex_net_pct > 0).sum() >= 3)
    print(f"\nFROZEN h={h} universe={u}: net excess {f.ex_net_pct:.2f}%/month t {f.ex_net_t:.2f}; net Sharpe "
          f"{f.net_sharpe:.2f} vs SPY {f.spy_sharpe:.2f}; years with positive net excess {(yrs.ex_net_pct > 0).sum()} of "
          f"{len(yrs)} -> {'PASS' if ok else 'REJECT'}")


def cmd_earnings():
    """Does the rank change up to month m predict the EPS surprise of results announced in month m+1?"""
    d = os.path.join(A.ROOT, "data", "store", "earnings")
    e = pd.concat([pd.read_parquet(os.path.join(d, f), columns=["symbol", "date", "surprise", "eps", "epsForecast"])
                   for f in sorted(os.listdir(d))], ignore_index=True)
    e = e.dropna(subset=["surprise"]).rename(columns={"symbol": "ticker"})
    e["month"] = (e.date.dt.to_period("M") - 1).astype(str)
    P = pd.read_parquet(os.path.join(WR, "panel.parquet"))
    x = e.merge(P[["month", "ticker", "consumer", "top500", "sig1_umb", "sig3_umb", "sig1_tr", "sig3_tr"]],
                on=["month", "ticker"])
    x["s"] = x.surprise.clip(-100, 100)
    x["beat"] = (x.surprise > 0).astype(float)
    rows = []
    for per, (a, b) in [("2019-06..2021-12", ("2019-05", "2021-11")), ("2022-01..2026-11", ("2021-12", "2026-10"))]:
        for uname, um in [("all", x.ticker.notna()), ("consumer", x.consumer), ("consumer_ex500", x.consumer & ~x.top500)]:
            for sig in ["sig1_umb", "sig3_umb", "sig1_tr", "sig3_tr"]:
                y = x[um & x[sig].notna() & (x.month >= a) & (x.month <= b)]
                diffs = []
                for m, g in y.groupby("month"):
                    if len(g) < 20:
                        continue
                    q = g[sig].rank(pct=True, method="first")
                    diffs.append(dict(ds=g.s[q > 0.75].mean() - g.s[q <= 0.25].mean(),
                                      db=g.beat[q > 0.75].mean() - g.beat[q <= 0.25].mean(),
                                      ic=g[sig].corr(g.s, method="spearman")))
                dd = pd.DataFrame(diffs)
                if len(dd) < 6:
                    continue
                t = lambda v: v.mean() / v.std() * np.sqrt(len(v))
                rows.append(dict(period=per, universe=uname, signal=sig, months=len(dd), announcements=len(y),
                                 surprise_q4_minus_q1_pts=dd.ds.mean(), t_surprise=t(dd.ds),
                                 beat_rate_q4_minus_q1=dd.db.mean(), t_beat=t(dd.db), rank_ic=dd.ic.mean(), t_ic=t(dd.ic)))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RES, "study213_earnings.csv"), index=False)
    pd.set_option("display.width", 220)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(WR, exist_ok=True)
    {k[4:]: v for k, v in list(globals().items()) if k.startswith("cmd_")}[sys.argv[1]]()
