"""Study 217: two closed-end fund (CEF) event trades: rights-offering expirations and announced liquidations.

Question:
  A. A CEF rights offering sells new shares below the market price; holders and rights arbitrageurs sell the common
     into the expiration date (Khorana, Wahal and Zenner 2002). Does the common rebound after the expiration by
     enough to pay the spread?
  B. A CEF with an announced liquidation (or term end) pays out net asset value on a known date. What does buying 20
     or 10 trading days before the payout and holding to the payout earn above T-bills?
Data:
  Funds: results/study212_universe.csv (SEC lists of registered closed-end funds 2015-2026, dead funds kept) and the
    study 212 price panel (Alpaca daily SIP bars from 2016, adjustment="all" = total return, "raw" = prices;
    ticker-reuse guards). PCEF and BIL bars are fetched here.
  A events: (1) Alpaca corporate-actions API, type rights_distribution (ex-date, expiration date), 2020-2026, matched
    to the fund list by ticker (through later ticker changes). (2) SEC EDGAR full-text search, forms 497 / 424B2 /
    424B3 / 424B5 from 2015-12 with the phrases "rights offering" and "expiration date"; the expiration date is read
    from the first 700 kB of each document (the date most often found next to "expir...", 3-80 days after the
    filing; a later filing of the same offering replaces it, which covers extensions). The EDGAR dates are checked
    against Alpaca where both exist. The event list is the union, one event per fund and expiration. A fund
    that later changed its ticker gets bars fetched under the earlier symbol (NHF, SZC, CUBA).
  B events: Alpaca corporate actions from 2021 for funds in the list: cash mergers without an acquirer (payout per
    share), stock-and-cash mergers into an escrow position (payout = first cash + later escrow payments), and a
    final "dividend" larger than half the last price. Supplement (payout unknown): funds whose bars end 2021+ with no
    Alpaca record and whose Form N-8F says Liquidation, or a term fund by name, and funds merged into an open-end
    mutual fund or an ETF (Alpaca stock merger into a ----X or ETF symbol); payout approximated by the last close
    (this leaves out the last step up to net asset value, so it is a lower bound), payout day = last trading day + 5.
    When the liquidation became public: earliest EDGAR full-text hit for the fund ("plan of liquidation",
    "liquidating distribution", "termination date", "final distribution") in the 400 days before the last trading
    day. Announcement dates are not parsed from press releases; the two entries are fixed days before the payout.
  Costs: quoted spread 15:50-15:59 on the entry day of each event (Alpaca SIP quotes, one request per event); if no
    quotes, the study 212 sample mean for the fund type (muni 18.6 bp, taxable 30.2 bp). A: one full spread per round
    trip. B: half a spread (one way; the exit is the payout).
Design:
  A. Day 0 = expiration date (next trading day if closed). Daily total return minus the benchmark for days -20..+40.
     Benchmark: muni funds MUB; taxable funds the equal-weight average daily return of all taxable CEFs in the fund
     list (primary) and PCEF (secondary). Trade: buy at the close of day d in {0, 5, 10}, sell at the close of day
     d + h, h in {20, 40}. Fund returns beyond +-40% are dropped as data errors.
  B. Entry at the close 20 or 10 trading days before the payout date; return = (payout + cash dividends with an
     ex-date after the entry) / entry close - 1, minus BIL total return over entry -> payout date; annualized by
     365 / calendar days. No parameter choice.
Protocol (pre-registered 2026-12-19, before any return in this study was computed):
  A. Choose d and h on expirations 2020-01..2023-12 only (highest t of the mean net excess over the primary
     benchmark, standard errors clustered by expiration month; 6 settings), write results/study217_frozen.json, then
     score expirations 2024-01..2026-10 once. Pass: mean net excess per trade at least 3 x the mean round-trip cost,
     t above 2 (clustered by month), positive mean net excess in each of 2024, 2025, 2026. Expirations 2016-2019
     (EDGAR only) are scored with the frozen setting as a second, older check; they do not enter the choice.
  B. Pass: mean excess over T-bills above 3 x the one-way cost, positive net of cost in 2021-2023 and in 2024-2026,
     and at least 8 events a year (Alpaca-payout events; the supplement is reported next to them).
  Dollars: $10,000 account, $2,500 a position, whole shares, at most 4 positions open at a time.
    python src/study217_cef_events.py events | fetch | discover | confirm | partb
Output: results/study217_rights_events.csv, study217_rights_counts.csv, study217_window.csv (event window),
        study217_grid.csv, study217_frozen.json, study217_rights_trades.csv, study217_rights_summary.csv,
        study217_liq_events.csv, study217_liq_trades.csv, study217_liq_summary.csv, study217_rights_dollars.csv,
        study217_liq_dollars.csv; caches in data/local/cef/s217_*
"""
import html
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

import alpaca_data as A
import study212_cef_taxloss as S
from core import RES

CEF = S.CEF
CA_URL = "https://data.alpaca.markets/v1/corporate-actions"
FTS_URL = "https://efts.sec.gov/LATEST/search-index"
FROZEN = os.path.join(RES, "study217_frozen.json")
DS, HS = [0, 5, 10], [20, 40]
CHOICE = ("2020-01-01", "2023-12-31")
CONFIRM = ("2024-01-01", "2026-10-31")
OLD = ("2016-02-01", "2019-12-31")
FALLBACK = {"muni": 18.6, "taxable": 30.2}          # study212_spread.csv sample means, bp round trip
POS, ACCOUNT = 2500.0, 10000.0
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PASS_A = ("confirmation expirations 2024-01..2026-10, frozen d and h: mean net excess over the primary benchmark at "
          "least 3 x the mean round-trip cost, t above 2 (clustered by expiration month), positive mean net excess in "
          "each of 2024, 2025 and 2026")
PASS_B = ("Alpaca-payout events: mean excess over T-bills above 3 x the one-way cost, positive net of cost in 2021-2023 "
          "and in 2024-2026, at least 8 events a year")


def cache(name):
    return os.path.join(CEF, name)


def panel():
    """Study 212 panel plus bars fetched under a fund's earlier ticker (Alpaca does not join them to the new one)."""
    P = S.panel()
    fn = cache("s217_oldsym.parquet")
    if os.path.exists(fn):
        o = pd.read_parquet(fn)
        for (t, adj), g in o.groupby(["ticker", "adj"]):
            x = g.set_index("date").c.reindex(P["days"])
            k = "pa" if adj == "all" else "pr"
            first = P[k][t].first_valid_index()
            if adj == "all" and first is not None and first in x.dropna().index:        # join the two adjusted series
                x = x * P[k][t][first] / x[first]
            m = P[k][t].isna() & x.notna() & ((P["days"] < first) if first is not None else True)
            P[k].loc[m, t] = x[m]
    return P


def fetch_oldsym(pairs):
    """pairs: (ticker in the fund list, earlier symbol, a date on which the earlier symbol was in use)."""
    fn = cache("s217_oldsym.parquet")
    parts = [pd.read_parquet(fn)] if os.path.exists(fn) else []
    have = set(parts[0].ticker) if parts else set()
    for t, old, d in pairs:
        if t in have:
            continue
        for adj in ["all", "raw"]:
            b = S._bars([old], "2016-01-01", adj, asof=str(pd.Timestamp(d).date()))
            parts.append(b.assign(ticker=t, old=old, adj=adj)[["ticker", "old", "adj", "date", "c", "v"]])
            print("bars under the earlier symbol", old, "->", t, adj, len(b), flush=True)
        have.add(t)
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(fn, index=False)


# ------------------------------------------------------------------ Alpaca corporate actions
def ca(**p):
    """Alpaca corporate actions (read-only GET), paginated, paced by the shared rate limiter."""
    out, p = {}, dict(limit=1000, **p)
    while True:
        for k in range(6):
            A.RL.wait()
            r = A._sess().get(CA_URL, params=p, timeout=60)
            if r.status_code == 200:
                break
            time.sleep(2 ** k)
        else:
            raise RuntimeError(f"corporate actions {r.status_code} {r.text[:200]}")
        j = r.json()
        for k, v in (j.get("corporate_actions") or {}).items():
            out.setdefault(k, []).extend(v)
        if not j.get("next_page_token"):
            return out
        p["page_token"] = j["next_page_token"]


def ca_all():
    fn = cache("s217_ca.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    out = {}
    types = "rights_distribution,cash_merger,stock_merger,stock_and_cash_merger,name_change,worthless_removal,redemption"
    for y in range(2019, pd.Timestamp.today().year + 1):
        for k, v in ca(types=types, start=f"{y}-01-01", end=f"{y}-12-31").items():
            out.setdefault(k, []).extend(v)
        print("corporate actions", y, {k: len(v) for k, v in out.items()}, flush=True)
    json.dump(out, open(fn, "w"))
    return out


# ------------------------------------------------------------------ EDGAR
def sec_get(url, params=None, cap=None):
    assert url.split("/")[2].endswith("sec.gov")
    for k in range(4):
        time.sleep(0.15)
        try:
            r = requests.get(url, params=params, headers=S.SEC_UA, timeout=60, stream=cap is not None)
            if r.status_code == 200:
                if cap is None:
                    return r
                buf = b""
                for chunk in r.iter_content(65536):
                    buf += chunk
                    if len(buf) >= cap:
                        break
                r.close()
                return buf.decode("utf-8", errors="replace")
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * k)
    return None


def fts(q, forms=None, a=None, b=None, ciks=None):
    """All hits of an EDGAR full-text search (100 a page)."""
    hits, frm = [], 0
    while True:
        p = {"q": q}
        if forms:
            p["forms"] = forms
        if a:
            p.update(dateRange="custom", startdt=a, enddt=b)
        if ciks:
            p["ciks"] = ciks
        if frm:
            p["from"] = frm
        r = sec_get(FTS_URL, p)
        if r is None:
            print("full-text search failed", q, forms, a, frm, flush=True)
            return hits
        j = r.json()["hits"]
        hits += [dict(id=h["_id"], ciks=h["_source"]["ciks"], date=h["_source"]["file_date"],
                      form=h["_source"].get("form") or h["_source"].get("file_type")) for h in j["hits"]]
        frm += len(j["hits"])
        if not j["hits"] or frm >= j["total"]["value"] or frm >= 9900:
            return hits


def text_of(doc):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", doc)).replace("\xa0", " ").split())


def exp_date(txt, filed):
    """Expiration date of a rights offering: the date most often found within 150 characters before or 220 after
    'expir...', between 3 and 80 days after the filing. Ties go to the later date."""
    cnt = {}
    for m in re.finditer(r"expir", txt, flags=re.I):
        w = txt[max(0, m.start() - 150): m.end() + 220]
        for d in re.finditer(rf"({MONTHS})\s+(\d{{1,2}})\s*,?\s*(20\d\d)", w):
            try:
                x = pd.Timestamp(f"{d.group(1)} {d.group(2)} {d.group(3)}")
            except ValueError:
                continue
            if pd.Timedelta(days=3) <= x - filed <= pd.Timedelta(days=80):
                cnt[x] = cnt.get(x, 0) + 1
    if not cnt:
        return None, 0
    best = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))
    return best[0], best[1]


def edgar_rights(u):
    """(cik, expiration, first filing, last filing, n filings) from EDGAR prospectus filings of funds in the list."""
    fn = cache("s217_edgar_rights.json")
    c = json.load(open(fn)) if os.path.exists(fn) else {"hits": None, "docs": {}}
    if c["hits"] is None:
        hits = []
        for form in ["497", "424B2", "424B3", "424B5"]:
            for y in range(2015, pd.Timestamp.today().year + 1):
                a = f"{y}-01-01" if y > 2015 else "2015-12-01"
                h = fts('"rights offering" "expiration date"', form, a, f"{y}-12-31")
                hits += h
                print("full-text", form, y, len(h), flush=True)
        c["hits"] = hits
        json.dump(c, open(fn, "w"))
    ciks = set(u.cik)
    todo = {}
    for h in c["hits"]:
        k = [int(x) for x in h["ciks"] if int(x) in ciks]
        if k and h["id"] not in c["docs"]:
            todo[h["id"]] = (k[0], h["date"])
    print("EDGAR hits:", len(c["hits"]), " in the fund list:", sum(any(int(x) in ciks for x in h["ciks"]) for h in c["hits"]),
          " documents to read:", len(todo), flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        i, (k, date) = item
        adsh, f = i.split(":")
        doc = sec_get(f"https://www.sec.gov/Archives/edgar/data/{k}/{adsh.replace('-', '')}/{f}", cap=700_000)
        if doc is None:
            return i, dict(cik=k, filed=date, exp=None, n=0, ok=False)
        d, n = exp_date(text_of(doc), pd.Timestamp(date))
        return i, dict(cik=k, filed=date, exp=str(d.date()) if d is not None else None, n=n, ok=True)
    items = list(todo.items())
    for j in range(0, len(items), 80):
        with ThreadPoolExecutor(4) as ex:
            for i, v in ex.map(one, items[j:j + 80]):
                c["docs"][i] = v
        json.dump(c, open(fn, "w"))
        print("documents", min(j + 80, len(items)), "/", len(items), flush=True)
    d = pd.DataFrame(c["docs"].values())
    print("documents read:", len(d), " not fetched:", int((~d.ok).sum()), " with an expiration date:", int(d.exp.notna().sum()))
    d = d[d.exp.notna() & (d.n >= 2)].copy()                  # the date must appear next to 'expir' at least twice
    d["exp"], d["filed"] = pd.to_datetime(d.exp), pd.to_datetime(d.filed)
    rows = []
    for k, g in d.sort_values(["cik", "filed"]).groupby("cik"):
        cur = None
        for r in g.itertuples():
            if cur is not None and abs((r.exp - cur["exp"]).days) <= 25:
                cur.update(exp=r.exp, last_filed=r.filed, n_filings=cur["n_filings"] + 1)      # later filing wins
            else:
                cur = dict(cik=k, exp=r.exp, first_filed=r.filed, last_filed=r.filed, n_filings=1)
                rows.append(cur)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ events
def trading_day(days, d, shift=0):
    """Index of the first trading day on or after d, plus shift; None if outside the panel."""
    i = days.searchsorted(pd.Timestamp(d))
    i += shift
    return int(i) if 0 <= i < len(days) else None


def rename_map(c):
    n = pd.DataFrame(c.get("name_changes", []))
    n["process_date"] = pd.to_datetime(n.process_date)
    return n


def to_current(sym, date, n, tick):
    """Ticker in the fund list for a symbol used on `date` (follows later ticker changes)."""
    for _ in range(4):
        if sym in tick:
            return sym
        x = n[(n.old_symbol == sym) & (n.process_date >= date)].sort_values("process_date")
        if not len(x):
            return None
        sym = x.new_symbol.iloc[0]
    return sym if sym in tick else None


# In the SEC fund list but not a closed-end fund when it issued rights (SEVN: mortgage REIT since 2021, its 2017 offering
# was under the ticker RIF; SELF: self-storage REIT, deregistered as a fund in 2016).
NOT_CEF = {"SEVN", "SELF"}


def events():
    u = S._universe()
    u = u[~u.ticker.isin(NOT_CEF)]
    P = panel()
    pa, days = P["pa"], P["days"]
    tick = set(u.ticker) & set(pa.columns)
    c = ca_all()
    n = rename_map(c)
    # --- A: Alpaca rights
    r = pd.DataFrame(c["rights_distributions"])
    r["exp"], r["ex_date"] = pd.to_datetime(r.expiration_date), pd.to_datetime(r.ex_date)
    r["base"] = r.source_symbol.str.replace(r"\.RT.*$", "", regex=True)
    r = r.sort_values("ex_date").drop_duplicates(["base", "exp"])
    r["ticker"] = [to_current(b, d, n, tick) for b, d in zip(r.base, r.ex_date)]
    print("Alpaca rights distributions:", len(r), " matched to the fund list:", int(r.ticker.notna().sum()))
    print("  not matched:", sorted(r.base[r.ticker.isna()].unique()))
    al = r[r.ticker.notna()][["ticker", "exp", "ex_date", "base"]].rename(columns={"base": "symbol_then"})
    # --- A: EDGAR rights
    e = edgar_rights(u)
    e = e.merge(u[["cik", "ticker"]], on="cik")
    e = e[e.ticker.isin(tick)]
    rows = []
    used = set()
    for a in al.itertuples():
        m = e[(e.ticker == a.ticker) & ((e.exp - a.exp).abs() <= pd.Timedelta(days=25))]
        used |= set(m.index)
        rows.append(dict(ticker=a.ticker, exp=a.exp, ex_date=a.ex_date, symbol_then=a.symbol_then,
                         source="both" if len(m) else "alpaca", edgar_exp=m.exp.iloc[-1] if len(m) else pd.NaT,
                         first_filed=m.first_filed.min() if len(m) else pd.NaT))
    for a in e[~e.index.isin(used)].itertuples():
        rows.append(dict(ticker=a.ticker, exp=a.exp, ex_date=pd.NaT, symbol_then=None, source="edgar", edgar_exp=a.exp,
                         first_filed=a.first_filed))
    ev = pd.DataFrame(rows).sort_values(["exp", "ticker"]).reset_index(drop=True)
    ev = ev.drop_duplicates(["ticker", "exp"])
    ev["i0"] = [trading_day(days, d) for d in ev.exp]
    ev = ev[ev.i0.notna()].copy()
    ev["i0"] = ev.i0.astype(int)
    ev["day0"] = days[ev.i0.values]
    hb = lambda: [bool(pa[t].iloc[max(0, i - 3): i + 1].notna().any()) for t, i in zip(ev.ticker, ev.i0)]
    ev["has_bar"] = hb()
    pairs = []
    for t, d in zip(ev.ticker[~ev.has_bar], ev.exp[~ev.has_bar]):
        x = n[(n.new_symbol == t) & (n.process_date > d)].sort_values("process_date")
        if len(x):
            pairs.append((t, x.old_symbol.iloc[0], d))
    if pairs:
        fetch_oldsym(pairs)
        P = panel()
        pa = P["pa"]
        ev["has_bar"] = hb()
    kind = {t: "muni" for t in P["kind"]["muni"]}
    ev["kind"] = [kind.get(t, "taxable") for t in ev.ticker]
    ev["name"] = ev.ticker.map(P["name"])
    ev["year"] = ev.day0.dt.year
    both = ev[ev.source == "both"]
    print("Alpaca CEF events also found in EDGAR:", len(both), "of", int((ev.source != "edgar").sum()),
          "; same expiration date:", int((both.exp == both.edgar_exp).sum()),
          "; EDGAR date differs:", both[both.exp != both.edgar_exp][["ticker", "exp", "edgar_exp"]].astype(str).values.tolist())
    nob = ev[~ev.has_bar]
    print("events without a bar at the expiration (dropped):", nob[["ticker", "exp", "source"]].astype(str).values.tolist())
    ev = ev[ev.has_bar & (ev.day0 >= OLD[0])].drop(columns="has_bar")
    ev.to_csv(os.path.join(RES, "study217_rights_events.csv"), index=False)
    cnt = ev.groupby(["year", "source"]).size().unstack(fill_value=0)
    cnt["total"] = cnt.sum(axis=1)
    cnt["muni"] = ev[ev.kind == "muni"].groupby("year").size().reindex(cnt.index, fill_value=0)
    cnt["funds"] = ev.groupby("year").ticker.nunique()
    cnt.to_csv(os.path.join(RES, "study217_rights_counts.csv"))
    print(cnt.to_string())
    print("events before 2020 added from EDGAR:", int((ev.year < 2020).sum()),
          "; EDGAR-only events 2020+:", int(((ev.year >= 2020) & (ev.source == "edgar")).sum()))
    liq_events(u, P, c, n)


# ------------------------------------------------------------------ B events
def n8f_reason(k):
    r = sec_get(f"https://data.sec.gov/submissions/CIK{k:010d}.json")
    if r is None:
        return None
    rec = r.json()["filings"]["recent"]
    acc = [(a, d) for f, a, d in zip(rec["form"], rec["accessionNumber"], rec["primaryDocument"]) if f.startswith("N-8F")]
    if not acc:
        return None
    doc = sec_get(f"https://www.sec.gov/Archives/edgar/data/{k}/{acc[-1][0].replace('-', '')}/{acc[-1][1]}", cap=300_000)
    if doc is None:
        return None
    m = re.search(r"Reason fund is applying to deregister(.{0,260})", text_of(doc), flags=re.I)
    if not m:
        return None
    s = m.group(1).split(")", 1)[-1] if "check only one" in m.group(1) else m.group(1)
    box = r"(?:\[\s*[xX]\s*\]|☒|\bx\b|\bX\b)\s*"
    if re.search(box + "Liquidation", s):
        return "liquidation"
    if re.search(box + "Merger", s):
        return "merger"
    return None


def liq_events(u, P, c, n):
    pa, pr, days = P["pa"], P["pr"], P["days"]
    last = {t: pa[t].last_valid_index() for t in u.ticker if t in pa.columns and pa[t].notna().any()}
    dead = {t: d for t, d in last.items() if d < days[-10] and d >= pd.Timestamp("2020-12-01")}
    cm, scm, sm = (pd.DataFrame(c.get(k, [])) for k in ["cash_mergers", "stock_and_cash_mergers", "stock_mergers"])
    for d in (cm, scm, sm):
        d["eff"] = pd.to_datetime(d.effective_date)
    aa = pd.concat([pd.read_parquet(os.path.join(A.LOCAL, f"alpaca_assets_{k}.parquet")) for k in ["active", "inactive"]])
    etf = set(aa.symbol[aa.name.fillna("").str.contains(r"\bETF\b", case=False)])
    fn = cache("s217_liq_cache.json")
    cc = json.load(open(fn)) if os.path.exists(fn) else {"n8f": {}, "div": {}, "esc": {}, "ann": {}}
    rows = []
    for t, d in sorted(dead.items(), key=lambda x: x[1]):
        k = int(u[u.ticker == t].cik.iloc[0])
        near = lambda df: df[(df.acquiree_symbol == t) & ((df.eff - d).abs() < pd.Timedelta(days=45))]
        a, b, s = near(cm), near(scm), near(sm)
        row = dict(ticker=t, cik=k, name=P["name"][t], last_day=d, last_close=float(pr[t].dropna().iloc[-1]),
                   payout=np.nan, payout_date=pd.NaT, payout_source=None, later_payout=0.0, kind_end=None)
        if len(a) and not isinstance(a.acquirer_symbol.iloc[0], str):
            row.update(payout=float(a.rate.iloc[0]), payout_date=a.eff.iloc[0], payout_source="alpaca cash merger",
                       kind_end="liquidation")
        elif len(b) and "ESC" in str(b.acquirer_symbol.iloc[0]):
            esc = str(b.acquirer_symbol.iloc[0])
            if esc not in cc["esc"]:
                cc["esc"][esc] = ca(symbols=esc, types="cash_merger", start=str(d.date()),
                                    end=str(pd.Timestamp.today().date())).get("cash_mergers", [])
            later = sum(float(x["rate"]) for x in cc["esc"][esc])
            row.update(payout=float(b.cash_rate.iloc[0]) + later, payout_date=b.eff.iloc[0], later_payout=later,
                       payout_source="alpaca cash + escrow payments", kind_end="liquidation")
        elif len(s) and (re.fullmatch(r"[A-Z]{4}X", str(s.acquirer_symbol.iloc[0])) or str(s.acquirer_symbol.iloc[0]) in etf):
            row.update(payout=row["last_close"], payout_date=s.eff.iloc[0], payout_source="last close (payout unknown)",
                       kind_end="open-end fund or ETF conversion: " + str(s.acquirer_symbol.iloc[0]))
        elif len(a) or len(b) or len(s):
            row["kind_end"] = "merger"                       # merged into another fund (or cash election in a merger)
        else:
            if t not in cc["div"]:
                cc["div"][t] = ca(symbols=t, types="cash_dividend", start=str((d - pd.Timedelta(days=5)).date()),
                                  end=str((d + pd.Timedelta(days=60)).date())).get("cash_dividends", [])
            big = [x for x in cc["div"][t] if float(x["rate"]) > 0.5 * row["last_close"]]
            if str(k) not in cc["n8f"]:
                cc["n8f"][str(k)] = n8f_reason(k)
            reason = cc["n8f"][str(k)]
            term = bool(re.search(r"TARGET TERM|\bTERM (FUND|TRUST)\b|20\d\d TERM", P["name"][t].upper()))
            if big:
                row.update(payout=float(big[0]["rate"]), payout_date=pd.Timestamp(big[0]["payable_date"]),
                           payout_source="alpaca final dividend", kind_end="liquidation")
            elif reason == "liquidation" or (reason is None and term):
                i = days.get_loc(d)
                row.update(payout=row["last_close"], payout_date=pd.bdate_range(d, periods=6)[-1],
                           payout_source="last close (payout unknown)",
                           kind_end="liquidation" if reason else "term fund by name")
            else:
                row["kind_end"] = reason or "unknown"
        rows.append(row)
        json.dump(cc, open(fn, "w"))
    L = pd.DataFrame(rows)
    print("funds whose bars end 2020-12 or later:", len(L))
    print(L.groupby(["kind_end", "payout_source"], dropna=False).size().to_string())
    L = L[L.payout.notna()].copy()
    # when was the liquidation public: earliest full-text hit in the 400 days before the last trading day
    q = '"plan of liquidation" OR "liquidating distribution" OR "termination date" OR "final distribution"'
    for r in L.itertuples():
        if r.ticker not in cc["ann"]:
            h = fts(q, None, str((r.last_day - pd.Timedelta(days=400)).date()), str(r.last_day.date()), ciks=f"{r.cik:010d}")
            cc["ann"][r.ticker] = min([x["date"] for x in h]) if h else None
            json.dump(cc, open(fn, "w"))
    L["public_by"] = pd.to_datetime(L.ticker.map(cc["ann"]))
    kind = {t: "muni" for t in P["kind"]["muni"]}
    L["kind"] = [kind.get(t, "taxable") for t in L.ticker]
    L.to_csv(os.path.join(RES, "study217_liq_events.csv"), index=False)
    print(L.drop(columns=["cik"]).assign(name=L.name.str[:38]).to_string(index=False))


# ------------------------------------------------------------------ extra bars, spreads, dividends
def quote_spread(sym, day, asof=False):
    a, b = [pd.Timestamp(f"{str(day)[:10]} {h}").tz_localize("America/New_York").tz_convert("UTC")
            .strftime("%Y-%m-%dT%H:%M:%SZ") for h in ("15:50", "15:59")]
    p = dict(symbols=sym, start=a, end=b, limit=10000, feed="sip")
    if asof:
        p["asof"] = str(day)[:10]
    try:
        q = pd.DataFrame(A.get("quotes", p)["quotes"].get(sym, []))
    except RuntimeError as err:
        print("quotes failed", sym, str(day)[:10], str(err)[:80], flush=True)
        return None, 0
    if not len(q):
        return None, 0
    q = q[(q.bp > 0) & (q.ap > q.bp)]
    return (float(((q.ap - q.bp) / ((q.ap + q.bp) / 2) * 1e4).median()) if len(q) else None), len(q)


def fetch():
    b = S._bars(["PCEF", "BIL", "MUB", "SPY"], "2016-01-01", "all")
    b.to_parquet(cache("s217_bench.parquet"), index=False)
    print("benchmark bars", b.groupby("ticker").date.agg(["min", "max", "size"]).to_string())
    P = panel()
    days = P["days"]
    fn = cache("s217_spreads.json")
    sp = json.load(open(fn)) if os.path.exists(fn) else {}
    ev = pd.read_csv(os.path.join(RES, "study217_rights_events.csv"), parse_dates=["day0"])
    L = pd.read_csv(os.path.join(RES, "study217_liq_events.csv"), parse_dates=["payout_date", "last_day"])
    jobs = [(f"A|{t}|{str(d.date())}", t, d, False) for t, d in zip(ev.ticker, ev.day0)]
    for r in L.itertuples():
        for back in (20, 10):
            i = trading_day(days, r.payout_date, -back)
            if i is not None and days[i] <= r.last_day:
                jobs.append((f"B|{r.ticker}|{str(days[i].date())}", r.ticker, days[i], True))
    jobs = [j for j in jobs if j[0] not in sp]
    from concurrent.futures import ThreadPoolExecutor

    def one(j):
        key, t, d, asof = j
        s, nq = quote_spread(t, d, asof)
        if s is None and asof:
            s, nq = quote_spread(t, d, False)
        return key, dict(spread_bp=s, quotes=nq)
    for k in range(0, len(jobs), 60):
        with ThreadPoolExecutor(3) as ex:
            for key, v in ex.map(one, jobs[k:k + 60]):
                sp[key] = v
        json.dump(sp, open(fn, "w"))
        print("spreads", min(k + 60, len(jobs)), "/", len(jobs), flush=True)
    s = pd.DataFrame([dict(key=k, part=k[0], **v) for k, v in sp.items()])
    print(s.groupby("part").spread_bp.agg(["size", "count", "mean", "median", "max"]).round(1).to_string())
    # cash dividends of the liquidating funds (part B uses raw prices plus dividends)
    dv = {}
    for r in L.itertuples():
        dv[r.ticker] = ca(symbols=r.ticker, types="cash_dividend", start=str((r.last_day - pd.Timedelta(days=70)).date()),
                          end=str((r.last_day + pd.Timedelta(days=40)).date())).get("cash_dividends", [])
    json.dump(dv, open(cache("s217_liq_divs.json"), "w"))


def spreads():
    fn = cache("s217_spreads.json")
    return json.load(open(fn)) if os.path.exists(fn) else {}


# ------------------------------------------------------------------ part A
def load_a():
    P = panel()
    pa, days = P["pa"], P["days"]
    b = pd.read_parquet(cache("s217_bench.parquet")).pivot(index="date", columns="ticker", values="c").reindex(days)
    r = pa.pct_change(fill_method=None)
    r = r.where(r.abs() < 0.4)
    tax = [t for t in P["kind"]["taxable"] if t in r.columns]
    bench = pd.DataFrame({"taxable": r[tax].mean(axis=1), "muni": b["MUB"].pct_change(fill_method=None),
                          "PCEF": b["PCEF"].pct_change(fill_method=None)}).fillna(0.0)
    ev = pd.read_csv(os.path.join(RES, "study217_rights_events.csv"), parse_dates=["exp", "ex_date", "day0"])
    sp = spreads()
    cost = []
    for t, d, k in zip(ev.ticker, ev.day0, ev.kind):
        s = (sp.get(f"A|{t}|{str(d.date())}") or {}).get("spread_bp")
        cost.append(s if s is not None and s == s else FALLBACK[k])
    ev["cost_bp"] = cost
    ev["own_spread"] = [(sp.get(f"A|{t}|{str(d.date())}") or {}).get("spread_bp") is not None for t, d in zip(ev.ticker, ev.day0)]
    ev["month"] = ev.day0.dt.strftime("%Y-%m")
    return dict(P=P, pa=pa, pr=P["pr"], days=days, r=r, bench=bench, ev=ev, nfunds=r[tax].notna().sum(axis=1))


def in_period(ev, per):
    return ev[(ev.day0 >= per[0]) & (ev.day0 <= per[1])]


def window(D, ev, tag):
    """Mean daily excess return (bp) by event day -20..+40 and its running sum, vs the primary benchmark and PCEF."""
    r, bench, days = D["r"], D["bench"], D["days"]
    rel = np.arange(-20, 41)
    X, Y, exd = [], [], []
    for e in ev.itertuples():
        idx = e.i0 + rel
        ok = (idx >= 0) & (idx < len(days))
        x = np.full(len(rel), np.nan)
        y = x.copy()
        fr = r[e.ticker].values
        x[ok] = fr[idx[ok]] - bench[e.kind].values[idx[ok]]
        y[ok] = fr[idx[ok]] - bench["PCEF"].values[idx[ok]]
        X.append(x)
        Y.append(y)
        if pd.notna(e.ex_date):
            j = trading_day(days, e.ex_date)
            if j is not None and -20 <= j - e.i0 <= 0:
                exd.append(x[j - e.i0 + 20])
    X, Y = np.array(X) * 1e4, np.array(Y) * 1e4
    w = pd.DataFrame({"tag": tag, "rel_day": rel, "n": np.sum(~np.isnan(X), axis=0), "excess_bp": np.nanmean(X, axis=0),
                      "excess_pcef_bp": np.nanmean(Y, axis=0)})
    w["cum_bp"], w["cum_pcef_bp"] = w.excess_bp.cumsum(), w.excess_pcef_bp.cumsum()

    def seg(a, b, M=X):
        s = np.nansum(M[:, a + 20: b + 21], axis=1)
        s = s[~np.isnan(M[:, a + 20: b + 21]).all(axis=1)]
        return s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 else np.nan
    segs = {f"[{a},{b}]": seg(a, b) for a, b in [(-20, -1), (-10, -1), (0, 0), (1, 5), (6, 10), (1, 20), (21, 40), (1, 40)]}
    print(f"event window, {tag}: {len(ev)} events ({(ev.kind == 'muni').sum()} muni). Sum of daily excess over the primary "
          "benchmark, bp (naive t, events treated as independent):")
    print("   " + "  ".join(f"{k} {v[0]:+.0f} (t {v[1]:.1f})" for k, v in segs.items()))
    print("   vs PCEF: " + "  ".join(f"[{a},{b}] {seg(a, b, Y)[0]:+.0f}" for a, b in [(-20, -1), (0, 0), (1, 20), (1, 40)]))
    if exd:
        print(f"   ex-rights day (Alpaca events with the ex-date inside the window, n={len(exd)}): mean excess "
              f"{np.nanmean(exd) * 1e4:+.0f} bp; the price series is not adjusted for the value of the right")
    return w, {k: v[0] for k, v in segs.items()}


def trade_table(D, ev, d, h):
    pa, pr, days, bench = D["pa"], D["pr"], D["days"], D["bench"]
    rows = []
    for e in ev.itertuples():
        i, x = e.i0 + d, e.i0 + d + h
        if x >= len(days):
            rows.append(dict(ticker=e.ticker, day0=e.day0, status="exit after the last bar"))
            continue
        p = pa[e.ticker]
        p0 = p.iloc[i]
        p1 = p.iloc[max(i + 1, x - 5): x + 1].ffill().iloc[-1]
        if not (p0 == p0) or not (p1 == p1):
            rows.append(dict(ticker=e.ticker, day0=e.day0, status="no price"))
            continue
        ret = p1 / p0 - 1
        if abs(ret) > 0.4:
            rows.append(dict(ticker=e.ticker, day0=e.day0, status="dropped: return beyond 40%"))
            continue
        cb = lambda k: float(np.prod(1 + bench[k].values[i + 1: x + 1]) - 1)
        rows.append(dict(ticker=e.ticker, kind=e.kind, source=e.source, day0=e.day0, month=e.month, year=e.day0.year,
                         entry=days[i], exit=days[x], px=float(pr[e.ticker].iloc[i]), ret=ret, bench=cb(e.kind),
                         pcef=cb("PCEF"), cost_bp=e.cost_bp, status="ok"))
    T = pd.DataFrame(rows)
    ok = T[T.status == "ok"].copy()
    ok["year"] = ok.year.astype(int)
    ok["excess_bp"] = (ok.ret - ok.bench) * 1e4
    ok["excess_pcef_bp"] = (ok.ret - ok.pcef) * 1e4
    ok["net_bp"] = ok.excess_bp - ok.cost_bp
    return ok, T[T.status != "ok"]


def cl_t(x, g):
    """Mean and t with standard errors clustered by g."""
    x, g = np.asarray(x, float), np.asarray(g)
    G = len(set(g))
    if G < 3:
        return x.mean(), np.nan
    s = pd.Series(x - x.mean()).groupby(g).sum()
    se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / len(x)
    return x.mean(), x.mean() / se


def summ(T, **kw):
    m, t = cl_t(T.net_bp, T.month)
    return dict(**kw, n=len(T), months=T.month.nunique(), ret_bp=T.ret.mean() * 1e4, bench_bp=T.bench.mean() * 1e4,
                excess_bp=T.excess_bp.mean(), cost_bp=T.cost_bp.mean(), net_bp=m, t_month=t,
                median_net_bp=T.net_bp.median(), win=float((T.net_bp > 0).mean()), excess_pcef_bp=T.excess_pcef_bp.mean(),
                net_pcef_bp=(T.excess_pcef_bp - T.cost_bp).mean())


def dollars(T, hold_col="exit"):
    """$10,000 account, $2,500 a position in whole shares, at most 4 open at once. Returns per-year dollars."""
    T = T.sort_values("entry")
    open_, rows = [], []
    for r in T.itertuples():
        open_ = [x for x in open_ if x > r.entry]
        if len(open_) >= int(ACCOUNT // POS):
            continue
        sh = int(POS // r.px)
        if sh < 1:
            continue
        inv = sh * r.px
        open_.append(getattr(r, hold_col))
        rows.append(dict(year=r.entry.year, invested=inv, pnl=inv * (r.ret - r.cost_frac), bench=inv * r.bench,
                         days=(getattr(r, hold_col) - r.entry).days))
    return pd.DataFrame(rows)


def discover():
    if os.path.exists(FROZEN):
        sys.exit("already frozen: results/study217_frozen.json exists")
    D = load_a()
    ev = in_period(D["ev"], CHOICE)
    print("choice period events:", len(ev), ev.groupby("year").size().to_dict(), " own spread measured:",
          int(ev.own_spread.sum()), " mean round-trip cost bp:", round(ev.cost_bp.mean(), 1))
    w, _ = window(D, ev, "choice_2020_2023")
    w.to_csv(os.path.join(RES, "study217_window.csv"), index=False)
    print(w[w.rel_day.isin([-20, -15, -10, -5, -1, 0, 1, 5, 10, 20, 30, 40])][["rel_day", "n", "cum_bp", "cum_pcef_bp"]]
          .round(0).to_string(index=False))
    rows = []
    for d in DS:
        for h in HS:
            T, bad = trade_table(D, ev, d, h)
            rows.append(summ(T, tag="choice_2020_2023", d=d, h=h, dropped=len(bad)))
    g = pd.DataFrame(rows)
    print(g.round(2).to_string(index=False))
    b = g.sort_values("t_month", ascending=False).iloc[0]
    fz = dict(study=217, frozen_on=pd.Timestamp.today().strftime("%Y-%m-%d"),
              rule=dict(d=int(b.d), h=int(b.h), entry="close of trading day d after the rights expiration date",
                        exit="close h trading days later", funds="closed-end funds in results/study212_universe.csv",
                        benchmark="MUB for muni funds; equal-weight average of taxable CEFs for taxable funds",
                        cost="quoted spread 15:50-15:59 on day 0 per event, else 18.6 bp (muni) / 30.2 bp (taxable)"),
              choice_rule="highest t of mean net excess (clustered by expiration month) on expirations 2020-01..2023-12, "
                          "6 settings (d in 0, 5, 10; h in 20, 40)",
              choice_period={k: (int(b[k]) if k in ("n", "months") else round(float(b[k]), 2)) for k in
                             ["n", "months", "excess_bp", "cost_bp", "net_bp", "t_month", "win", "net_pcef_bp"]},
              pass_rule=PASS_A,
              note="events = Alpaca rights distributions plus EDGAR prospectus filings; 2016-2019 (EDGAR only) scored "
                   "after the freeze as an older check")
    json.dump(fz, open(FROZEN, "w"), indent=1)
    g.to_csv(os.path.join(RES, "study217_grid.csv"), index=False)
    print(json.dumps(fz, indent=1))


def confirm():
    fz = json.load(open(FROZEN))
    d, h = fz["rule"]["d"], fz["rule"]["h"]
    D = load_a()
    ws, rows, allT = [], [], []
    for tag, per in [("old_2016_2019", OLD), ("choice_2020_2023", CHOICE), ("confirm_2024_2026", CONFIRM),
                     ("all_2016_2026", (OLD[0], CONFIRM[1]))]:
        ev = in_period(D["ev"], per)
        w, _ = window(D, ev, tag)
        ws.append(w)
        if tag.startswith("all"):
            continue
        T, bad = trade_table(D, ev, d, h)
        if len(bad):
            print(f"  {tag}: not scored:", bad.groupby("status").size().to_dict(),
                  bad[["ticker", "day0"]].astype(str).values.tolist()[:12])
        rows.append(summ(T, tag=tag, d=d, h=h, dropped=len(bad)))
        for k, g in T.groupby("kind"):
            rows.append(summ(g, tag=f"{tag}:{k}", d=d, h=h, dropped=0))
        if tag.startswith("confirm"):
            for s, g in T.groupby(T.source.eq("edgar").map({True: "edgar only", False: "alpaca"})):
                rows.append(summ(g, tag=f"{tag}:{s}", d=d, h=h, dropped=0))
        for y, g in T.groupby("year"):
            rows.append(summ(g, tag=f"{tag}:{y}", d=d, h=h, dropped=0))
        allT.append(T.assign(tag=tag))
    pd.concat(ws).to_csv(os.path.join(RES, "study217_window.csv"), index=False)
    wa = ws[-1]
    print(wa[wa.rel_day.isin([-20, -15, -10, -5, -1, 0, 1, 5, 10, 20, 30, 40])][["rel_day", "n", "cum_bp", "cum_pcef_bp"]]
          .round(0).to_string(index=False))
    s = pd.DataFrame(rows)
    T = pd.concat(allT, ignore_index=True)
    T.to_csv(os.path.join(RES, "study217_rights_trades.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.round(2).to_string(index=False))
    c = s[s.tag == "confirm_2024_2026"].iloc[0]
    yrs = s[s.tag.str.fullmatch(r"confirm_2024_2026:\d{4}")]
    ok = [c.net_bp >= 3 * c.cost_bp, c.t_month > 2, bool((yrs.net_bp > 0).all()) and len(yrs) == 3]
    print(f"pass rule: net {c.net_bp:.1f} bp vs 3 x cost {3 * c.cost_bp:.1f} -> {ok[0]}; t {c.t_month:.2f} > 2 -> {ok[1]}; "
          f"each year positive {dict(zip(yrs.tag.str[-4:], yrs.net_bp.round(1)))} -> {ok[2]}; verdict:",
          "Pass" if all(ok) else "Reject")
    # other settings on the confirmation period, for information only (the frozen setting is the test)
    info = []
    for dd in DS:
        for hh in HS:
            Tx, _ = trade_table(D, in_period(D["ev"], CONFIRM), dd, hh)
            info.append(summ(Tx, tag="confirm_info_only", d=dd, h=hh, dropped=0))
    print("all 6 settings on the confirmation period (information only):")
    print(pd.DataFrame(info)[["d", "h", "n", "excess_bp", "cost_bp", "net_bp", "t_month", "win"]].round(2).to_string(index=False))
    # dollars
    drows = []
    for tag, g in T.groupby("tag"):
        g = g.assign(cost_frac=g.cost_bp / 1e4)
        x = dollars(g)
        yrs_n = (pd.Timestamp(g.day0.max()) - pd.Timestamp(g.day0.min())).days / 365.25
        per = {"old_2016_2019": 47 / 12, "choice_2020_2023": 4.0, "confirm_2024_2026": 34 / 12}[tag]
        drows.append(dict(tag=tag, events=len(g), trades_taken=len(x), years=per, trades_a_year=len(x) / per,
                          pnl_a_year=x.pnl.sum() / per, bench_a_year=x.bench.sum() / per,
                          above_bench_a_year=(x.pnl.sum() - x.bench.sum()) / per, mean_invested=x.invested.mean(),
                          mean_hold_days=x.days.mean()))
    dd = pd.DataFrame(drows)
    print("dollars a year, $10,000 account, $2,500 positions in whole shares, at most 4 open:")
    print(dd.round(1).to_string(index=False))
    s["verdict"] = np.where(s.tag == "confirm_2024_2026", "Pass" if all(ok) else "Reject", "")
    s.to_csv(os.path.join(RES, "study217_rights_summary.csv"), index=False)
    dd.to_csv(os.path.join(RES, "study217_rights_dollars.csv"), index=False)


# ------------------------------------------------------------------ part B
def partb():
    P = S.panel()
    pr, days = P["pr"], P["days"]
    bil = pd.read_parquet(cache("s217_bench.parquet"))
    bil = bil[bil.ticker == "BIL"].set_index("date").c.reindex(days).ffill()
    L = pd.read_csv(os.path.join(RES, "study217_liq_events.csv"), parse_dates=["payout_date", "last_day", "public_by"])
    L = L[L.payout_date >= "2021-01-01"]
    dv = json.load(open(cache("s217_liq_divs.json")))
    sp = spreads()
    rows = []
    for r in L.itertuples():
        for back in (20, 10):
            i = trading_day(days, r.payout_date, -back)
            if i is None or days[i] > r.last_day or not (pr[r.ticker].iloc[i] == pr[r.ticker].iloc[i]):
                rows.append(dict(ticker=r.ticker, back=back, status="no bar on the entry day"))
                continue
            e, px = days[i], float(pr[r.ticker].iloc[i])
            div = sum(float(x["rate"]) for x in dv.get(r.ticker, [])
                      if pd.Timestamp(x["ex_date"]) > e and float(x["rate"]) < 0.5 * r.last_close
                      and pd.Timestamp(x["ex_date"]) <= r.payout_date)
            j = min(trading_day(days, r.payout_date) or len(days) - 1, len(days) - 1)
            tb = float(bil.iloc[j] / bil.iloc[i] - 1)
            cal = max((r.payout_date - e).days, 1)
            s = (sp.get(f"B|{r.ticker}|{str(e.date())}") or {}).get("spread_bp")
            own = s is not None and s == s
            cost = (s if own else FALLBACK[r.kind]) / 2
            ret = (r.payout + div) / px - 1
            rows.append(dict(ticker=r.ticker, name=r.name, kind=r.kind, back=back, entry=e, payout_date=r.payout_date,
                             last_day=r.last_day, px=px, payout=r.payout, later_payout=r.later_payout, dividends=div,
                             ret=ret, tbill=tb, cal_days=cal, cost_bp=cost, own_spread=own,
                             payout_source=r.payout_source, public_by=r.public_by,
                             known_at_entry=bool(pd.notna(r.public_by) and r.public_by <= e) or "TERM" in r.name.upper(),
                             last_close_vs_payout_bp=(r.payout / r.last_close - 1) * 1e4, status="ok"))
    T = pd.DataFrame(rows)
    bad = T[T.status != "ok"]
    if len(bad):
        print("not scored:", bad[["ticker", "back", "status"]].values.tolist())
    T = T[T.status == "ok"].copy()
    T["excess_bp"] = (T.ret - T.tbill) * 1e4
    T["net_bp"] = T.excess_bp - T.cost_bp
    T["ann_net_pct"] = T.net_bp / 100 * 365 / T.cal_days
    T["year"] = T.payout_date.dt.year
    T["period"] = np.where(T.year <= 2023, "2021-2023", "2024-2026")
    T["set"] = np.where(T.payout_source.str.startswith("alpaca"), "alpaca payout", "last-close proxy")
    T["month"] = T.payout_date.dt.strftime("%Y-%m")
    T.to_csv(os.path.join(RES, "study217_liq_trades.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["ticker", "entry", "payout_date", "px", "payout", "later_payout", "dividends", "ret", "tbill", "cost_bp",
            "net_bp", "ann_net_pct", "known_at_entry", "set"]
    for back in (20, 10):
        print(f"entry {back} trading days before the payout:")
        print(T[T.back == back][cols].round(4).to_string(index=False))
    out = []

    def add(g, **kw):
        if not len(g):
            return
        m, t = cl_t(g.net_bp, g.month)
        yrs = 3.0 if kw.get("period") in ("2021-2023",) else (35.5 / 12 if kw.get("period") == "2024-2026" else 5.96)
        out.append(dict(**kw, n=len(g), events_a_year=len(g) / yrs, ret_bp=g.ret.mean() * 1e4, tbill_bp=g.tbill.mean() * 1e4,
                        excess_bp=g.excess_bp.mean(), cost_bp=g.cost_bp.mean(), net_bp=m, t_month=t,
                        median_net_bp=g.net_bp.median(), worst_net_bp=g.net_bp.min(), p10_net_bp=g.net_bp.quantile(0.1),
                        win=float((g.net_bp > 0).mean()), cal_days=g.cal_days.mean(),
                        ann_net_pct=g.net_bp.sum() / 100 * 365 / g.cal_days.sum(), known_at_entry=float(g.known_at_entry.mean())))
    for back in (20, 10):
        g0 = T[T.back == back]
        for st, g1 in [("alpaca payout", g0[g0.set == "alpaca payout"]), ("last-close proxy", g0[g0.set != "alpaca payout"]),
                       ("both", g0), ("both, public before entry", g0[g0.known_at_entry]),
                       ("alpaca payout, no escrow", g0[(g0.set == "alpaca payout") & (g0.later_payout == 0)])]:
            add(g1, back=back, set=st, period="2021-2026")
            for per, g2 in g1.groupby("period"):
                add(g2, back=back, set=st, period=per)
    s = pd.DataFrame(out)
    print(s.round(2).to_string(index=False))
    print("events by payout year:")
    print(T[T.back == 10].groupby(["year", "set"]).size().unstack(fill_value=0).to_string())
    a = T[T.set == "alpaca payout"]
    print("last close vs payout, Alpaca-payout events without escrow (bp, payout above the last close):",
          a[(a.back == 10) & (a.later_payout == 0)].last_close_vs_payout_bp.describe().round(0).to_dict())
    print("worst cases (net bp):")
    print(T.nsmallest(8, "net_bp")[["ticker", "back", "entry", "px", "payout", "net_bp", "set"]].round(2).to_string(index=False))
    # verdict on the Alpaca-payout set
    ver = {}
    for back in (20, 10):
        x = s[(s.back == back) & (s.set == "alpaca payout")].set_index("period")
        full = x.loc["2021-2026"]
        ok = [full.excess_bp > 3 * full.cost_bp, all(p in x.index and x.loc[p].net_bp > 0 for p in ["2021-2023", "2024-2026"]),
              all(p in x.index and x.loc[p].events_a_year >= 8 for p in ["2021-2023", "2024-2026"])]
        ver[back] = "Pass" if all(ok) else "Reject"
        print(f"entry -{back}: excess {full.excess_bp:.0f} bp vs 3 x cost {3 * full.cost_bp:.0f} -> {ok[0]}; positive in both "
              f"periods -> {ok[1]}; at least 8 events a year in both periods -> {ok[2]}; verdict {ver[back]}")
    s["verdict"] = [ver[b] if st == "alpaca payout" and p == "2021-2026" else "" for b, st, p in zip(s.back, s.set, s.period)]
    s.to_csv(os.path.join(RES, "study217_liq_summary.csv"), index=False)
    # dollars
    drows = []
    for back in (20, 10):
        for st, g in [("alpaca payout", T[(T.back == back) & (T.set == "alpaca payout")]), ("both", T[T.back == back])]:
            g = g.assign(cost_frac=g.cost_bp / 1e4, bench=g.tbill, exit=g.payout_date)
            x = dollars(g)
            drows.append(dict(back=back, set=st, events=len(g), trades_taken=len(x), trades_a_year=len(x) / 5.96,
                              pnl_a_year=x.pnl.sum() / 5.96, tbill_a_year=x.bench.sum() / 5.96,
                              above_tbill_a_year=(x.pnl.sum() - x.bench.sum()) / 5.96, mean_invested=x.invested.mean(),
                              mean_hold_days=x.days.mean()))
    dd = pd.DataFrame(drows)
    print("dollars a year 2021-2026, $2,500 positions in whole shares, at most 4 open:")
    print(dd.round(1).to_string(index=False))
    dd.to_csv(os.path.join(RES, "study217_liq_dollars.csv"), index=False)


if __name__ == "__main__":
    {"events": events, "fetch": fetch, "discover": discover, "confirm": confirm, "partb": partb}[sys.argv[1]]()
