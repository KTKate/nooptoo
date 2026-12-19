"""Study 212: closed-end funds (CEFs) sold for tax losses in late December and bought back in January.

Question: municipal CEFs are held almost only by taxable individuals, who sell losers before 31 December to book the
loss. The fund's assets do not move, only its discount. Does buying muni CEFs in the second half of December and
selling in January beat the muni bond market (MUB) by enough to pay the spreads? (Starks, Yong and Zheng, Journal of
Finance 2006; Carrion and Zhang, Journal of Financial Research 2024.)
Data:
  Universe: SEC yearly lists of registered closed-end investment companies 2015-2026 (union of all years, so funds
    later liquidated or merged are kept). Tickers, in this order: a short hand list for funds that stopped trading
    before Form N-CEN existed (HAND; `counts` prints the day each one's bars end), the SEC submissions file (funds
    alive today), the fund's own Form N-CEN (ticker with a real exchange code; filed from late 2018), a name match to
    Alpaca's active + inactive asset lists. Muni = name has Municipal / Muni / Tax-Free / Tax-Exempt / AMT-Free and
    not "Taxable"; every other fund with a ticker is "taxable". Unlisted interval and tender-offer funds drop out (no
    ticker or no bars).
  Prices: Alpaca daily SIP bars (they start 2016-01-04, so year-to-date for 2016 is measured from that close),
    adjustment="all" (total return) for returns and adjustment="raw" for the price and dollar volume filters. Each
    fund is requested as of December of its first SEC-list year (2016 at the earliest), because Alpaca otherwise
    returns the latest company that used a ticker. A fund's bars are used only up to 120 days after its last SEC
    filing if it is dead, and never after a hole of more than 90 days (ticker-reuse guards).
  Quotes: Alpaca SIP quotes 15:50-15:59 on three days for 16 random muni funds (48 requests) and one day for 8
    taxable funds. Round-trip cost = mean quoted spread of the muni sample (half a spread per side); 2 x 15 bp if the
    sample fails.
Design: entry at the close of the Nth-last trading day of December, N in {5, 7, 10}; exit at the close of the 6th
  trading day of January or the last trading day of January; selection = all eligible muni CEFs or the worst third by
  year-to-date total return measured 2 trading days before entry. Equal weight. Eligible = a bar on the entry day, raw
  close above $1 and 20-day median dollar volume above $1M over the 20 days before the entry day. A fund whose bars
  stop before the exit (merger, liquidation) is sold at its last close. Fund returns beyond +-40% are dropped as
  data errors (none occurred).
  Benchmarks: MUB for muni funds (1.5 x MUB also reported, for fund leverage); 50/50 HYG and SPY for taxable funds.
Protocol (pre-registered 2026-12-19): choose N, exit and selection on entry years 2016-2020 only (highest mean net
  excess over MUB among settings with at least 4 of 5 years positive), write results/study212_frozen.json, then score
  entry years 2021-2025 once. The earlier rough check (49 live funds, entry 22 December, 2016-2025) means both
  periods are partly seen.
  Pass: confirmation net excess over MUB above zero in at least 4 of 5 years, mean net excess at least 3 x the
  round-trip cost, and t above 2 (fund-level net excess, standard errors clustered by year). Five years is a small
  sample whatever the result.
Shadow (no orders): `shadow` applies the frozen rule on the 2026 entry day and records picks, whole-share sizes for
  $10,000 and official closing prices; `shadow_score` scores them at the frozen exit (before that it marks to the last
  bar and says so); `today` lists the picks as if the last completed trading day were the entry day. The same files
  carry a second, untested shadow rule with its own $10,000: small-cap tax-loss losers (worst 10% by year-to-date
  return among common stocks above $2 with 20-day median dollar volume $0.5M-$50M, at most the 30 worst, exit on the
  6th trading day of January, benchmark IWM, no cost estimate).
    python src/study212_cef_taxloss.py universe | fetch | counts | spread | discover | confirm | today | shadow |
                                       shadow_score          (shadow --force overwrites an existing record)
Output: results/study212_universe.csv (fund, ticker, source), study212_universe_counts.csv (funds per year, dead ones),
        study212_spread.csv, study212_grid.csv (12 settings, choice period), study212_frozen.json,
        study212_by_year.csv and study212_summary.csv (frozen rule, both periods, muni and taxable),
        study212_funds.csv (fund-level), study212_today.csv, study212_shadow_2026.json; caches in data/local/cef/
"""
import csv
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

import alpaca_data as A
from core import RES

CEF = os.path.join(A.LOCAL, "cef")
SECDIR = os.path.join(CEF, "sec")
SEC_UA = {"User-Agent": "nooptoo research incarnadins@gmail.com"}      # sec.gov / data.sec.gov only
SEC_BASE = "https://www.sec.gov/files/investment/data/other/closed-end-fund-information/"
SEC_FILES = {2015: "closed-end_investment_company_2015.csv", 2016: "closed-end_investment_company.csv",
             2017: "closed-end_investment_company_2017.csv", 2018: "closed-end_investment_company_2018.csv",
             2019: "closed-end_investment_company_2019.csv", 2020: "closed-end_investment_company_2020.csv",
             2021: "closed-end_investment_company_2021.csv", 2022: "closed-end_investment_company_2022.csv",
             2023: "closed-end_investment_company_2023.csv", 2024: "closed-end-investment-company-2024.csv",
             2025: "closed-end-investment-company-2025.csv", 2026: "closed-end-investment-company-2026.csv"}
FROZEN = os.path.join(RES, "study212_frozen.json")
SHADOW = os.path.join(RES, "study212_shadow_2026.json")
NS, EXITS, SELS = [5, 7, 10], ["jan6", "janend"], ["all", "worst3"]
CHOICE, CONFIRM = range(2016, 2021), range(2021, 2026)
MIN_DV, MIN_PX, FALLBACK_BP = 1e6, 1.0, 15.0
MUNI_RE = r"\bMUNI|TAX ?[- ]? ?FREE|TAX ?[- ]? ?EXEMPT|AMT[- ]FREE"
STATES = ("ARIZONA|CALIFORNIA|COLORADO|CONNECTICUT|FLORIDA|GEORGIA|MARYLAND|MASSACHUSETTS|MICHIGAN|MINNESOTA|MISSOURI|"
          "NEW JERSEY|NEW YORK|NORTH CAROLINA|OHIO|PENNSYLVANIA|TEXAS|VIRGINIA|PUERTO RICO")
# Funds that stopped trading before Form N-CEN existed (2017 to mid 2018) and have no name in Alpaca's asset list.
# Tickers typed from memory; `universe` prints the date each one's bars end next to its last SEC filing date.
HAND = {1202806: "FPT", 1137440: "BNJ", 1169031: "BLJ", 1235511: "MZF", 1092896: "CCA"}
# Unlisted funds whose N-CEN names a ticker that belongs to an operating company (CORE = Core-Mark, FLEX = Flex Ltd).
NOT_LISTED = {1521971, 2008602}


# ------------------------------------------------------------------ universe
def _sec_get(url, tries=4):
    assert "sec.gov" in url.split("/")[2]
    for k in range(tries):
        time.sleep(0.15)
        try:
            r = requests.get(url, headers=SEC_UA, timeout=60)
        except requests.RequestException:
            time.sleep(2 + 2 * k)
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        time.sleep(2 + 3 * k)
    return None


def sec_lists():
    os.makedirs(SECDIR, exist_ok=True)
    rows = []
    for y, f in SEC_FILES.items():
        fn = os.path.join(SECDIR, f)
        if not os.path.exists(fn):
            open(fn, "wb").write(_sec_get(SEC_BASE + f).content)
        with open(fn, encoding="utf-8-sig", errors="replace") as fh:
            for r in csv.reader(fh):
                if len(r) >= 10 and re.match(r"\s*811-", r[0]):
                    rows.append(dict(year=y, cik=int(r[1]), name=" ".join(r[2].split()), last_filing=r[8].strip(),
                                     last_type=r[9].strip()))
    s = pd.DataFrame(rows)
    s["last_filing"] = pd.to_datetime(s.last_filing, format="%m/%d/%y", errors="coerce")
    return s


def _edgar_one(k):
    r = _sec_get(f"https://data.sec.gov/submissions/CIK{k:010d}.json")
    e = dict(tickers=[], exchanges=[], ncen=[], ncen_tickers=[], ncen_exchanges=[], last=None, f25=None)
    if r is None:
        return e
    j = r.json()
    rec = j["filings"]["recent"]
    e["tickers"], e["exchanges"] = j.get("tickers", []), j.get("exchanges", [])
    e["last"] = max(rec["filingDate"]) if rec["filingDate"] else None
    f25 = [d for f, d in zip(rec["form"], rec["filingDate"]) if f.startswith("25")]
    e["f25"] = max(f25) if f25 else None
    e["ncen"] = [a for f, a in zip(rec["form"], rec["accessionNumber"]) if f == "N-CEN"]
    for acc in e["ncen"][:1] + e["ncen"][-1:]:           # latest, then earliest
        x = _sec_get(f"https://www.sec.gov/Archives/edgar/data/{k}/{acc.replace('-', '')}/primary_doc.xml")
        if x is None:
            continue
        for m in re.finditer(r'<commonStock\s+commonStockExchange="([^"]*)"\s+commonStockTickerSymbol="([^"]*)"', x.text):
            t = m.group(2).strip().upper()
            if m.group(1) != "XXXX" and re.fullmatch(r"[A-Z]{1,5}", t) and t not in e["ncen_tickers"]:
                e["ncen_tickers"].append(t)
                e["ncen_exchanges"].append(m.group(1))
        if e["ncen_tickers"]:
            break
    return e


def edgar(ciks):
    """Per CIK: current tickers from the submissions file and the tickers in its latest Form N-CEN. Cached.
    Four threads, each pausing 0.15 s per request (under the SEC limit of 10 requests a second)."""
    from concurrent.futures import ThreadPoolExecutor
    fn = os.path.join(CEF, "edgar_cache.json")
    c = json.load(open(fn)) if os.path.exists(fn) else {}
    todo = [k for k in ciks if str(k) not in c or (c[str(k)]["ncen_tickers"] and "ncen_exchanges" not in c[str(k)])]
    for i in range(0, len(todo), 100):
        with ThreadPoolExecutor(4) as ex:
            for k, e in zip(todo[i:i + 100], ex.map(_edgar_one, todo[i:i + 100])):
                c[str(k)] = e
        json.dump(c, open(fn, "w"))
        print("edgar", min(i + 100, len(todo)), "/", len(todo), flush=True)
    return c


def _norm(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    s = re.sub(r"\b(INC|INCORPORATED|THE|COMMON|STOCK|SHARES|OF|BENEFICIAL|INTEREST|CORP|CORPORATION|FD|TR|LLC)\b", " ", s)
    s = s.replace("MUNI YIELD", "MUNIYIELD").replace("MUNI HOLDINGS", "MUNIHOLDINGS")
    return " ".join(s.split())


def universe():
    s = sec_lists()
    ciks = sorted(s.cik.unique())
    e = edgar(ciks)
    aa = pd.concat([pd.read_parquet(os.path.join(A.LOCAL, f"alpaca_assets_{k}.parquet")) for k in ["active", "inactive"]])
    aa = aa[aa.exchange.isin(["NYSE", "AMEX", "NASDAQ"]) & aa.symbol.str.fullmatch(r"[A-Z]{1,5}")]
    aa = aa[~aa.name.fillna("").str.contains(r"\bETF\b|Exchange-Traded|Notes due|Preferred", case=False)]
    by_name = {}
    for sym, nm in zip(aa.symbol, aa.name.fillna("")):
        if nm.strip():
            by_name.setdefault(_norm(nm), sym)
    alp = set(aa.symbol)
    last = s.sort_values("year").groupby("cik").agg(name=("name", "last"), first_year=("year", "min"),
                                                    last_year=("year", "max"), sec_last_filing=("last_filing", "max"))
    names = s.groupby("cik").name.agg(lambda x: " | ".join(sorted(set(x))))
    rows = []
    for k, r in last.iterrows():
        x = e[str(k)]
        cur = [t for t, ex in zip(x["tickers"], x["exchanges"]) if re.fullmatch(r"[A-Z]{1,5}", t) and ex in ("NYSE", "Nasdaq")]
        nm = [by_name[n] for n in {_norm(v) for v in names[k].split(" | ")} if n in by_name]
        nc = [t for t, ex in zip(x["ncen_tickers"], x.get("ncen_exchanges", []))          # a real exchange code only
              if re.fullmatch(r"[A-Z]{4}", ex) and ex != "XXXX" and not (len(t) == 5 and t[-1] == "X")]
        if k in NOT_LISTED:
            t, src = None, None
        elif k in HAND:
            t, src = HAND[k], "hand"
        elif cur:
            t, src = cur[0], "sec_current"
        elif nc:
            t, src = nc[0], "n_cen"
        elif nm:
            t, src = nm[0], "alpaca_name"
        else:
            t, src = None, None
        up = names[k].upper()
        muni = bool(re.search(MUNI_RE, up)) and "TAXABLE" not in up
        rows.append(dict(cik=k, name=r["name"], all_names=names[k], ticker=t, source=src, muni=muni,
                         state_fund=bool(re.search(STATES, up)), first_year=r.first_year, last_year=r.last_year,
                         edgar_last_filing=x["last"] or str(r.sec_last_filing)[:10], form25=x["f25"],
                         in_alpaca_assets=t in alp if t else False))
    u = pd.DataFrame(rows)
    dup = u[u.ticker.notna() & u.ticker.duplicated(keep=False)].sort_values("ticker")
    if len(dup):
        print("tickers mapped to more than one CIK (kept: latest filer):")
        print(dup[["ticker", "cik", "name", "source", "edgar_last_filing"]].to_string(index=False))
        keep = u[u.ticker.notna()].sort_values("edgar_last_filing").drop_duplicates("ticker", keep="last").index
        u.loc[u.ticker.notna() & ~u.index.isin(keep), ["ticker", "source"]] = [None, None]
    u.to_csv(os.path.join(RES, "study212_universe.csv"), index=False)
    print("CEF registrants in the SEC lists 2015-2026:", len(u), " with a ticker:", u.ticker.notna().sum())
    print(u[u.ticker.notna()].groupby(["muni", "source"]).size().to_string())
    m = u[u.muni & u.ticker.isna()]
    print("muni-named registrants without a ticker:", len(m))
    print(m[["cik", "name", "first_year", "last_year", "edgar_last_filing", "form25"]].to_string(index=False))
    return u


# ------------------------------------------------------------------ prices
BENCH = ["MUB", "HYG", "SPY", "IWM"]


def _bars(tickers, start, adj, chunk=40, workers=4, asof=None):
    """Daily bars (date, ticker, c, v). asof = a date on which the symbols meant these companies (Alpaca otherwise
    resolves a symbol to its latest owner, so a dead fund's ticker returns the company that reused it)."""
    from concurrent.futures import ThreadPoolExecutor
    end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def one(g):
        p = dict(symbols=",".join(g), timeframe="1Day", start=f"{start}T00:00:00Z", end=end, limit=10000,
                 adjustment=adj, feed="sip", sort="asc")
        if asof:
            p["asof"] = asof
        rows = []
        while True:
            j = A.get("bars", p)
            for t, bl in (j.get("bars") or {}).items():
                rows += [(t, x["t"], x["c"], x["v"]) for x in bl]
            if not j.get("next_page_token"):
                return rows
            p["page_token"] = j["next_page_token"]
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(one, [tickers[i:i + chunk] for i in range(0, len(tickers), chunk)]) for r in part]
    d = pd.DataFrame(rows, columns=["ticker", "t", "c", "v"])
    d["date"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return d.drop(columns="t")


def _universe():
    u = pd.read_csv(os.path.join(RES, "study212_universe.csv"))
    return u[u.ticker.notna()].reset_index(drop=True)


def fetch(start="2016-01-01", tag="", asof=True):
    """Each fund is asked for as of 1 December of the year it first appears in the SEC lists (2016 at the earliest),
    i.e. under the ticker it had then; a ticker that returns nothing that way and the benchmarks are asked for as of
    today. asof=False asks for everything as of today (the 2026 shadow)."""
    u = _universe()
    grp = u.groupby(u.first_year.clip(lower=2016)).ticker.apply(lambda x: sorted(set(x))) if asof else {}
    for adj in ["all", "raw"]:
        parts = [_bars(t, start, adj, asof=f"{y}-12-01") for y, t in grp.items() if y < pd.Timestamp.today().year]
        got = set().union(*[set(p.ticker) for p in parts]) if parts else set()
        rest = sorted((set(u.ticker) | set(BENCH)) - got)
        d = pd.concat(parts + [_bars(rest, start, adj)], ignore_index=True).drop_duplicates(["ticker", "date"])
        d.to_parquet(os.path.join(CEF, f"bars_{adj}{tag}.parquet"), index=False)
        print("bars", adj, len(d), "rows", d.ticker.nunique(), "of", len(set(u.ticker) | set(BENCH)), "tickers;",
              len(got), "found under their ticker of the time", flush=True)


def panel(tag=""):
    """Wide panels (trading day x ticker): pa total-return close, pr raw close, med = 20-day median raw dollar
    volume up to the day before. A fund's bars are kept from 1 January of the year before it first appears in the
    SEC lists and, if its last SEC filing is more than 400 days old, up to 120 days after that filing; bars after a
    hole of more than 90 days are dropped as well."""
    u = _universe()
    a = pd.read_parquet(os.path.join(CEF, f"bars_all{tag}.parquet"))
    r = pd.read_parquet(os.path.join(CEF, f"bars_raw{tag}.parquet"))
    pa = a.pivot(index="date", columns="ticker", values="c").sort_index().astype("float64")
    pa = pa[pa["SPY"].notna()]
    pr = r.pivot(index="date", columns="ticker", values="c").reindex_like(pa).astype("float64")
    v = r.pivot(index="date", columns="ticker", values="v").reindex_like(pa)
    days = pa.index
    for t, fy, lf in zip(u.ticker, u.first_year, pd.to_datetime(u.edgar_last_filing)):
        if t not in pa.columns:
            continue
        bad = days < pd.Timestamp(f"{int(fy) - 1}-01-01")
        if pd.notna(lf) and lf < days[-1] - pd.Timedelta(days=400):
            bad |= days > lf + pd.Timedelta(days=120)
        ok = days[pa[t].notna().values & ~bad]
        gap = np.where(np.diff(ok.values) > np.timedelta64(90, "D"))[0]      # a 90-day hole: delisted, ticker reused later
        if len(gap):
            bad |= days > ok[gap[0]]
        if bad.any():
            pa.loc[bad, t] = np.nan
            pr.loc[bad, t] = np.nan
    alive = pa.ffill().notna() & pa[::-1].ffill()[::-1].notna()
    dv = (pr * v).fillna(0.0).where(alive)
    med = dv.rolling(20, min_periods=20).median().shift(1)
    have = [t for t in u.ticker if t in pa.columns and pa[t].notna().any()]
    uu = u[u.ticker.isin(have)]
    dead = {t: pa[t].last_valid_index() < days[-10] for t in have}
    return dict(pa=pa, pr=pr, med=med, days=days, dead=dead, name=dict(zip(uu.ticker, uu.name)),
                kind={"muni": sorted(uu.ticker[uu.muni]), "taxable": sorted(uu.ticker[~uu.muni])})


def nyse_rule_days(year):
    """Trading days of December `year` and January `year`+1 by rule: weekdays minus Christmas, New Year's Day and
    Martin Luther King Day. Used only for days that have no bars yet (unscheduled closures are not known)."""
    d = pd.bdate_range(f"{year}-12-01", f"{year + 1}-01-31")
    xm, ny = pd.Timestamp(year, 12, 25), pd.Timestamp(year + 1, 1, 1)
    hol = {xm - pd.Timedelta(days=1) if xm.weekday() == 5 else xm + pd.Timedelta(days=1) if xm.weekday() == 6 else xm,
           ny + pd.Timedelta(days=1) if ny.weekday() == 6 else ny}
    jan = pd.date_range(f"{year + 1}-01-01", f"{year + 1}-01-31")
    hol.add(jan[jan.day_of_week == 0][2])
    return d[~d.isin(list(hol))]


def calendar(days, year, N, exit_):
    """(previous year end, signal day, entry day, exit day). Bars where they exist, the holiday rule after them."""
    rule = nyse_rule_days(year)
    w = days[(days >= f"{year}-12-01") & (days <= f"{year + 1}-01-31")]
    w = w.union(rule[rule > days[-1]])
    dec, jan = w[w.year == year], w[w.year == year + 1]
    e = dec[-N]
    allv = days.union(w)
    sig = allv[allv.get_loc(e) - 2]
    py = days[days.year == year - 1]
    prev = py[-1] if len(py) else days[0]            # Alpaca bars start 2016-01-04: 2016 is measured from that close
    return prev, sig, e, (jan[5] if exit_ == "jan6" else jan[-1])


def select(P, prev, sig, e, kind, sel):
    """Funds held from the close of day e: eligible at e, optionally the worst third by year-to-date return at sig."""
    tick = P["kind"][kind]
    pa, pr, med = P["pa"][tick], P["pr"][tick], P["med"][tick]
    f = pa.ffill(limit=5)
    d = pd.DataFrame({"ytd": f.loc[sig] / f.loc[prev] - 1, "px": pr.loc[e], "med_dv": med.loc[e]})
    d = d[pa.loc[e].notna() & (d.px > MIN_PX) & (d.med_dv > MIN_DV)]
    d["group_ytd"] = d.ytd.mean()
    if sel == "worst3":
        d = d.dropna(subset=["ytd"])
        d = d.nsmallest(int(np.ceil(len(d) / 3)), "ytd")
    return d.rename_axis("ticker").reset_index()


def bench_ret(P, e, x, kind):
    r = P["pa"].loc[x, BENCH] / P["pa"].loc[e, BENCH] - 1
    return (r.MUB if kind == "muni" else 0.5 * r.HYG + 0.5 * r.SPY), r.MUB


def basket(P, year, N, exit_, kind, sel):
    prev, sig, e, x = calendar(P["days"], year, N, exit_)
    d = select(P, prev, sig, e, kind, sel)
    w = P["pa"].loc[e:x, d.ticker]
    d["ret"] = (w.ffill().iloc[-1] / w.iloc[0] - 1).values
    d["early_end"] = (w.apply(lambda s: s.last_valid_index()) < x).values       # merged or liquidated before the exit
    d["dead_today"] = [P["dead"][t] for t in d.ticker]
    b, mub = bench_ret(P, e, x, kind)
    d["bench"], d["mub"] = b, mub
    d["excess"], d["excess15"] = d.ret - b, (d.ret - 1.5 * mub if kind == "muni" else np.nan)
    d["year"], d["entry"], d["exit"], d["kind"] = year, e, x, kind
    bad = d.ret.abs() > 0.4                                                   # data-error guard
    if bad.any():
        print("dropped (|return| > 40%):", d[bad][["year", "ticker", "ret"]].to_dict("records"))
    return d[~bad]


def trades(P, years, N, exit_, kind, sel):
    return pd.concat([basket(P, y, N, exit_, kind, sel) for y in years], ignore_index=True)


def cost_bp():
    """Round-trip cost in bp: the mean quoted spread of the quote sample (half a spread per side), else 2 x 15."""
    fn = os.path.join(RES, "study212_spread.csv")
    if os.path.exists(fn):
        s = pd.read_csv(fn)
        s = s[(s.kind == "muni") & s.spread_bp.notna()]
        if len(s) >= 20:
            return float(s.spread_bp.mean())
    return 2 * FALLBACK_BP


def by_year(T, cost):
    g = T.groupby("year")
    o = pd.DataFrame({"entry": g.entry.first().dt.strftime("%Y-%m-%d"), "exit": g["exit"].first().dt.strftime("%Y-%m-%d"),
                      "n": g.size(), "n_dead_today": g.dead_today.sum(), "n_early_end": g.early_end.sum(),
                      "group_ytd_pct": g.group_ytd.first() * 100, "basket_pct": g.ret.mean() * 100,
                      "bench_pct": g.bench.first() * 100, "excess_bp": g.excess.mean() * 1e4,
                      "excess15_bp": g.excess15.mean() * 1e4})
    o["net_excess_bp"] = o.excess_bp - cost
    return o


def cl_t(T, cost, col="excess"):
    """Mean fund-level net excess (bp) and its t with standard errors clustered by year."""
    e = T[col] * 1e4 - cost
    G = T.year.nunique()
    s = (e - e.mean()).groupby(T.year).sum()
    se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / len(e)
    return e.mean(), e.mean() / se


def summary(T, cost, **kw):
    y = by_year(T, cost)
    m, t = cl_t(T, cost)
    return dict(**kw, years=len(y), funds_per_year=y.n.mean(), basket_pct=y.basket_pct.mean(), bench_pct=y.bench_pct.mean(),
                excess_bp=y.excess_bp.mean(), cost_bp=cost, net_excess_bp=y.net_excess_bp.mean(),
                years_pos=int((y.net_excess_bp > 0).sum()), year_t=y.net_excess_bp.mean() / y.net_excess_bp.sem(),
                fund_net_excess_bp=m, cluster_t=t, excess15_bp=y.excess15_bp.mean())


# ------------------------------------------------------------------ quoted spreads
def spread(n_muni=16, n_tax=8):
    """Quoted spread 15:50-15:59 on three days for a random sample of funds eligible at the 2025 entry (N = 7)."""
    P = panel()
    prev, sig, e, _ = calendar(P["days"], 2025, 7, "jan6")
    rs = np.random.RandomState(212)
    rows = []
    for kind, n, dates in [("muni", n_muni, ["2024-12-23", "2025-12-22", "2026-01-09"]), ("taxable", n_tax, ["2025-12-22"])]:
        el = select(P, prev, sig, e, kind, "all")
        for t in sorted(rs.choice(el.ticker.values, n, replace=False)):
            for day in dates:
                a, b = [pd.Timestamp(f"{day} {h}").tz_localize("America/New_York").tz_convert("UTC")
                        .strftime("%Y-%m-%dT%H:%M:%SZ") for h in ("15:50", "15:59")]
                try:
                    q = pd.DataFrame(A.get("quotes", dict(symbols=t, start=a, end=b, limit=10000, feed="sip"))["quotes"].get(t, []))
                except RuntimeError as err:
                    print("quotes failed", t, day, err)
                    q = pd.DataFrame()
                sp = np.nan
                if len(q):
                    q = q[(q.bp > 0) & (q.ap > q.bp)]
                    sp = float(((q.ap - q.bp) / ((q.ap + q.bp) / 2) * 1e4).median()) if len(q) else np.nan
                rows.append(dict(kind=kind, ticker=t, day=day, quotes=len(q), spread_bp=sp,
                                 px=float(el.set_index("ticker").px[t]), med_dv=float(el.set_index("ticker").med_dv[t])))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(RES, "study212_spread.csv"), index=False)
    print(s.groupby(["kind", "day"]).spread_bp.agg(["count", "mean", "median", "max"]).round(1).to_string())
    print("round-trip cost used (bp):", round(cost_bp(), 1))


# ------------------------------------------------------------------ choice period, confirmation
PASS_RULE = ("confirmation entry years 2021-2025, muni CEFs vs MUB: net excess above zero in at least 4 of 5 years, mean net "
             "excess at least 3 x the round-trip cost, t above 2 (fund-level net excess, standard errors clustered by year)")
SMALLCAP = dict(universe="Alpaca active list: tradable common stocks on NYSE / NASDAQ / AMEX (no ETFs, funds, preferreds, "
                         "warrants, units, rights, notes, SPACs, closed-end funds)",
                min_px=2.0, min_dv=0.5e6, max_dv=50e6, worst_pct=10, max_names=30, exit="jan6", benchmark="IWM",
                ytd="total return from the last close of the prior year to 2 trading days before entry",
                status="shadow only: no historical test was run for this rule")


def discover():
    if os.path.exists(os.path.join(RES, "study212_by_year.csv")):
        sys.exit("confirmation already scored: the rule is frozen")
    P, cost = panel(), cost_bp()
    rows, keep = [], {}
    for N in NS:
        for ex in EXITS:
            for sel in SELS:
                T = trades(P, CHOICE, N, ex, "muni", sel)
                keep[(N, ex, sel)] = T
                rows.append(summary(T, cost, tag="choice_2016_2020", kind="muni", N=N, exit=ex, selection=sel))
    g = pd.DataFrame(rows)
    print(g.round(2).to_string(index=False))
    ok = g[g.years_pos >= 4]
    b = (ok if len(ok) else g).sort_values("net_excess_bp", ascending=False).iloc[0]
    T = keep[(b.N, b.exit, b.selection)]
    y = by_year(T, cost)
    print(y.round(2).to_string())
    big = T[T.ret.abs() > 0.15]
    if len(big):
        print("fund returns beyond 15% (check):", big[["year", "ticker", "ret"]].round(3).to_dict("records"))
    fz = dict(study=212, frozen_on=pd.Timestamp.today().strftime("%Y-%m-%d"),
              cef_rule=dict(kind="muni", N=int(b.N), exit=b.exit, selection=b.selection, min_px=MIN_PX, min_dv=MIN_DV,
                            weights="equal", benchmark="MUB", entry="close of the Nth-last trading day of December",
                            ytd="total return from the last close of the prior year to 2 trading days before entry"),
              round_trip_cost_bp=round(cost, 1),
              choice_rule="highest mean net excess over MUB on entry years 2016-2020 among settings with at least 4 of 5 "
                          "years positive (12 settings tried)",
              choice_period={k: (float(b[k]) if k != "years_pos" else int(b[k])) for k in
                             ["excess_bp", "net_excess_bp", "years_pos", "year_t", "cluster_t", "funds_per_year"]},
              choice_by_year_net_excess_bp={int(k): round(float(v), 1) for k, v in y.net_excess_bp.items()},
              pass_rule=PASS_RULE, smallcap_shadow=SMALLCAP,
              note="2016-2025 was partly seen in an earlier rough check (49 live funds, entry 22 December)")
    json.dump(fz, open(FROZEN, "w"), indent=1)
    g.to_csv(os.path.join(RES, "study212_grid.csv"), index=False)
    print(json.dumps(fz, indent=1))


def confirm(years=CONFIRM, write=True):
    fz = json.load(open(FROZEN))
    r, cost = fz["cef_rule"], fz["round_trip_cost_bp"]
    P = panel()
    rows, ys, funds = [], [], []
    for kind in ["muni", "taxable"]:
        for tag, yy in [("choice_2016_2020", CHOICE), ("confirm_2021_2025", years)]:
            T = trades(P, yy, r["N"], r["exit"], kind, r["selection"])
            rows.append(summary(T, cost, tag=tag, kind=kind, N=r["N"], exit=r["exit"], selection=r["selection"]))
            ys.append(by_year(T, cost).reset_index().assign(kind=kind, tag=tag))
            funds.append(T.assign(tag=tag))
    s, y, F = pd.DataFrame(rows), pd.concat(ys, ignore_index=True), pd.concat(funds, ignore_index=True)
    y["group_down_ytd"] = y.group_ytd_pct < 0
    cols = ["kind", "tag", "year", "entry", "exit", "n", "n_dead_today", "n_early_end", "group_ytd_pct", "basket_pct",
            "bench_pct", "excess_bp", "excess15_bp", "net_excess_bp"]
    print(y[cols].round(2).to_string(index=False))
    print(s.round(2).to_string(index=False))
    sp = y.groupby(["kind", "group_down_ytd"]).agg(years=("year", "size"), excess_bp=("excess_bp", "mean"),
                                                    net_excess_bp=("net_excess_bp", "mean"),
                                                    years_pos=("net_excess_bp", lambda v: int((v > 0).sum())))
    print("split by whether the group of eligible funds was down year-to-date at the signal day (all 10 years):")
    print(sp.round(1).to_string())
    F["fund_down_ytd"] = F.ytd < 0
    fs = F.groupby(["kind", "fund_down_ytd"]).agg(n=("ret", "size"), excess_bp=("excess", lambda v: v.mean() * 1e4))
    print("fund-level split by the fund's own year-to-date sign (all 10 years):")
    print(fs.round(1).to_string())
    big = F[F.ret.abs() > 0.15]
    if len(big):
        print("fund returns beyond 15% (check):", big[["kind", "year", "ticker", "ret"]].round(3).to_dict("records"))
    c = s[(s.kind == "muni") & (s.tag == "confirm_2021_2025")].iloc[0]
    ok = (c.years_pos >= 4) and (c.net_excess_bp >= 3 * cost) and (c.cluster_t > 2)
    verdict = "Pass" if ok else "Reject"
    print(f"verdict: {verdict}  (years positive {c.years_pos}/5, mean net excess {c.net_excess_bp:.0f} bp vs 3 x cost "
          f"{3 * cost:.0f} bp, clustered t {c.cluster_t:.2f}); 5 years is a small sample whatever the result")
    print(f"one trade a year on $10,000 (confirmation mean): basket {c.basket_pct:.2f}% less cost = "
          f"${(c.basket_pct / 100 - cost / 1e4) * 1e4:.0f}; MUB over the same days ${c.bench_pct * 100:.0f}; "
          f"net excess ${c.net_excess_bp:.0f}")
    if write:
        s["verdict"] = np.where((s.kind == "muni") & (s.tag == "confirm_2021_2025"), verdict, "")
        y[cols + ["group_down_ytd"]].to_csv(os.path.join(RES, "study212_by_year.csv"), index=False)
        s.to_csv(os.path.join(RES, "study212_summary.csv"), index=False)
        F.drop(columns=["group_ytd"]).to_csv(os.path.join(RES, "study212_funds.csv"), index=False)
    return s, y, F


def counts():
    """Funds per entry year (eligible at the N = 7 entry) and how many of them no longer trade today."""
    P = panel()
    u = _universe()
    rows = []
    for y in list(CHOICE) + list(CONFIRM):
        prev, sig, e, _ = calendar(P["days"], y, 7, "jan6")
        for kind in ["muni", "taxable"]:
            tick = P["kind"][kind]
            listed = [t for t in tick if pd.notna(P["pa"].loc[e, t])]
            d = select(P, prev, sig, e, kind, "all")
            rows.append(dict(year=y, kind=kind, with_bars_at_entry=len(listed), dead_today=sum(P["dead"][t] for t in listed),
                             eligible=len(d), eligible_dead_today=sum(P["dead"][t] for t in d.ticker)))
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(RES, "study212_universe_counts.csv"), index=False)
    print(c.pivot(index="year", columns="kind").to_string())
    nb = u[~u.ticker.isin(P["pa"].columns)]
    print("tickers with no Alpaca bars:", len(nb), "(muni:", int(nb.muni.sum()), ")", sorted(nb.ticker[nb.muni]))
    h = u[u.source == "hand"]
    for t, lf in zip(h.ticker, h.edgar_last_filing):
        print("hand-mapped", t, "bars end", P["pa"][t].last_valid_index() if t in P["pa"] else None, "last SEC filing", lf)
    # funds with no distribution adjustment in a whole calendar year (total-return bars would understate them)
    ratio = (P["pa"] / P["pr"])[P["kind"]["muni"]]
    flat = {y: int(((ratio[ratio.index.year == y].max() / ratio[ratio.index.year == y].min() - 1).abs() < 1e-4).sum())
            for y in range(2016, 2026)}
    print("muni funds with no distribution adjustment during the year:", flat)




# ------------------------------------------------------------------ 2026 shadow (no orders are placed)
NOT_COMMON = (r"\bETFs?\b|\bETNs?\b|\bFunds?\b|Warrant|\bUnits?\b|\bRights?\b|Preferred|\bNotes\b|Debenture|%|Acquisition|"
              r"Depositary Shares?,? [Ee]ach [Rr]epresenting an? .*Interest|iShares|ProShares|Direxion|SPDR|VanEck|"
              r"WisdomTree|Global X|First Trust|Vanguard|GraniteShares|YieldMax|Defiance|T-REX|Tradr|Leverage Shares|"
              r"\b[1-3](?:\.\d+)?X\b|\bDaily\b|\bPortfolio\b|\bIndex\b|\bTrust [A-Z].*(?:Shares|Strategy)|Exchange[- ]Traded|"
              r"\bBDC\b|Capital Corp|Invesco (?!Ltd)|\bIncome\b.*\bTrust\b|Subordinated|Senior")


def smallcap_universe(exclude=()):
    a = pd.read_parquet(os.path.join(A.LOCAL, "alpaca_assets_active.parquet"))
    a = a[a.exchange.isin(["NYSE", "NASDAQ", "AMEX"]) & a.tradable.astype(bool) & (a["class"] == "us_equity")]
    sym = a.symbol.astype(str)
    a = a[sym.str.fullmatch(r"[A-Z]{1,4}") | (sym.str.fullmatch(r"[A-Z]{5}") & ~sym.str[-1].isin(list("WURZ")))]
    a = a[~a.name.fillna("").str.contains(NOT_COMMON) & ~a.symbol.isin(set(exclude) | set(BENCH))]
    return a.drop_duplicates("symbol").set_index("symbol").name


def smallcap_picks(prev, sig, e, rule, exclude=()):
    """Secondary shadow rule: worst `worst_pct` % by year-to-date return among eligible common stocks, at most max_names."""
    names = smallcap_universe(exclude)
    tick = sorted(names.index)
    a = _bars(tick, str((prev - pd.Timedelta(days=10)).date()), "all", chunk=100)
    r = _bars(tick, str((e - pd.Timedelta(days=45)).date()), "raw", chunk=200)
    a, r = a[a.date <= e], r[r.date <= e]
    pa = a.pivot(index="date", columns="ticker", values="c").sort_index().astype("float64")
    pr = r.pivot(index="date", columns="ticker", values="c").sort_index().astype("float64")
    v = r.pivot(index="date", columns="ticker", values="v").sort_index()
    f = pa.ffill(limit=5)
    d = pd.DataFrame({"ytd": f.loc[sig] / f.loc[prev] - 1, "px": pr.loc[e],
                      "med_dv": (pr * v).fillna(0.0).iloc[:-1].tail(20).median()}).dropna()
    d = d[(d.px > rule["min_px"]) & (d.med_dv > rule["min_dv"]) & (d.med_dv < rule["max_dv"])]
    k = min(rule["max_names"], int(np.ceil(len(d) * rule["worst_pct"] / 100)))
    p = d.nsmallest(k, "ytd").rename_axis("ticker").reset_index()
    p["name"] = p.ticker.map(names)
    return p, len(d)


def _size(d, cash=10000.0):
    """Equal dollars per name, whole shares."""
    d = d.copy()
    d["shares"] = np.floor(cash / max(len(d), 1) / d.px).astype(int)
    d["dollars"] = (d.shares * d.px).round(2)
    d["weight"] = (d.dollars / cash).round(5)
    return d


def _rec(d):
    d = d.assign(ytd_pct=(d.ytd * 100).round(2), close=d.px.round(4), med_dv=d.med_dv.round(0))
    return d[["ticker", "name", "ytd_pct", "close", "med_dv", "shares", "dollars", "weight"]].to_dict("records")


def shadow(today=False):
    """Apply the frozen rule to 2026. Run after the close of the entry day (bars are served 20 minutes late).
    today=True: the same picks as if the last completed trading day were the entry day (information only)."""
    fz = json.load(open(FROZEN))
    r, sc = fz["cef_rule"], fz["smallcap_shadow"]
    fetch(start="2025-11-15", tag="_2026", asof=False)
    P = panel(tag="_2026")
    days = P["days"]
    prev, sig, e, x = calendar(days, 2026, r["N"], r["exit"])
    x_sc = calendar(days, 2026, r["N"], sc["exit"])[3]
    if today:
        e, sig = days[-1], days[-3]
    elif e > days[-1]:
        sys.exit(f"the frozen entry day is {e.date()}; the last completed bar is {days[-1].date()}. Run after the close.")
    c = _size(select(P, prev, sig, e, r["kind"], r["selection"]))
    c["name"] = c.ticker.map(P["name"])
    s, n_el = smallcap_picks(prev, sig, e, sc, exclude=set(_universe().ticker))
    s = _size(s)
    out = dict(study=212, mode="shadow only, no orders", written=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
               entry_day=str(e.date()), signal_day=str(sig.date()), prev_year_end=str(prev.date()),
               exit_day=str(x.date()), smallcap_exit_day=str(x_sc.date()), prices="Alpaca SIP daily bar close (official close)",
               cef=dict(rule=r, n=len(c), cash=10000.0, invested=round(float(c.dollars.sum()), 2),
                        group_ytd_pct=round(float(c.group_ytd.iloc[0]) * 100, 2) if len(c) else None,
                        benchmark="MUB", benchmark_close=float(P["pr"].loc[e, "MUB"]), picks=_rec(c)),
               smallcap=dict(rule=sc, eligible=n_el, n=len(s), cash=10000.0, invested=round(float(s.dollars.sum()), 2),
                             benchmark="IWM", benchmark_close=float(P["pr"].loc[e, "IWM"]), picks=_rec(s)))
    late = (pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize() - e).days
    if late > 0 and not today:
        out["note"] = f"recorded {late} calendar days after the entry close, from stored bars (the rule uses nothing later)"
    if today:
        t = pd.concat([pd.DataFrame(out["cef"]["picks"]).assign(basket="muni_cef"),
                       pd.DataFrame(out["smallcap"]["picks"]).assign(basket="smallcap_losers")], ignore_index=True)
        t.insert(0, "as_if_entry_day", out["entry_day"])
        t.to_csv(os.path.join(RES, "study212_today.csv"), index=False)
        print(t.to_string(index=False))
    else:
        if os.path.exists(SHADOW) and "--force" not in sys.argv:
            sys.exit(f"{SHADOW} exists; use --force to overwrite")
        json.dump(out, open(SHADOW, "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k not in ("cef", "smallcap")}, indent=1))
    for k in ["cef", "smallcap"]:
        print(k, "names", out[k]["n"], "invested", out[k]["invested"], [p["ticker"] for p in out[k]["picks"]])
    return out


def shadow_score():
    """Score the recorded 2026 picks at the frozen exit (or to the last bar, marked not final)."""
    sh, fz = json.load(open(SHADOW)), json.load(open(FROZEN))
    e = pd.Timestamp(sh["entry_day"])
    for key, xday in [("cef", sh["exit_day"]), ("smallcap", sh["smallcap_exit_day"])]:
        b, p = sh[key]["benchmark"], pd.DataFrame(sh[key]["picks"])
        a = _bars(sorted(set(p.ticker) | {b}), str((e - pd.Timedelta(days=7)).date()), "all")
        pa = a.pivot(index="date", columns="ticker", values="c").sort_index().astype("float64")
        x = min(pd.Timestamp(xday), pa.index[-1])
        w = pa.loc[e:x]
        ret = w.ffill().iloc[-1] / w.iloc[0] - 1
        p["ret"] = p.ticker.map(ret)
        cost = fz["round_trip_cost_bp"] / 1e4 if key == "cef" else 0.0      # no cost estimate for the small caps
        inv = float(p.dollars.sum())
        pnl = float((p.dollars * p.ret.fillna(0)).sum())
        sh[key]["score"] = dict(as_of=str(x.date()), final=bool(pa.index[-1] >= pd.Timestamp(xday)),
                                basket_equal_weight_pct=round(float(p.ret.mean()) * 100, 3),
                                benchmark_pct=round(float(ret[b]) * 100, 3),
                                excess_bp=round(float(p.ret.mean() - ret[b]) * 1e4, 1),
                                net_excess_bp=round(float(p.ret.mean() - ret[b] - cost) * 1e4, 1) if key == "cef" else None,
                                whole_share_pnl_dollars=round(pnl, 2), cost_dollars=round(cost * inv, 2),
                                benchmark_pnl_dollars_same_invested=round(float(ret[b]) * inv, 2),
                                missing_prices=sorted(p.ticker[p.ret.isna()]),
                                by_pick={t: round(float(v) * 100, 2) for t, v in zip(p.ticker, p.ret)})
        print(key, json.dumps({k: v for k, v in sh[key]["score"].items() if k != "by_pick"}, indent=1))
    json.dump(sh, open(SHADOW, "w"), indent=1)


if __name__ == "__main__":
    {"universe": universe, "fetch": fetch, "counts": counts, "spread": spread, "discover": discover, "confirm": confirm,
     "today": lambda: shadow(today=True), "shadow": shadow, "shadow_score": shadow_score}[sys.argv[1]]()
