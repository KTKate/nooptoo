"""Study 212: closed-end funds (CEFs) sold for tax losses in late December and bought back in January.

Question: municipal CEFs are held almost only by taxable individuals, who sell losers before 31 December to book the
loss. The fund's assets do not move, only its discount. Does buying muni CEFs a few days before year end and selling
in early January beat the muni bond market (MUB) by enough to pay the spreads? (Starks, Yong and Zheng, Journal of
Finance 2006; Carrion and Zhang, Journal of Financial Research 2024.)
Data:
  Universe: SEC yearly lists of registered closed-end investment companies 2015-2026 (union of all years, so funds
    later liquidated or merged are kept). Tickers: SEC company_tickers_exchange.json (funds alive today), the fund's own
    Form N-CEN (exchange + ticker, filed from late 2018, so it covers funds that died after that), a name match to
    Alpaca's active + inactive asset lists, and a short hand-checked list for funds that died before N-CEN existed
    (HAND below; each is checked against the date its Alpaca bars end). Muni = name has Municipal / Muni / Tax-Free /
    Tax-Exempt / AMT-Free and not "Taxable". Unlisted interval and tender-offer funds drop out (no ticker, no bars).
  Prices: Alpaca daily SIP bars 2015-10 onward, adjustment="all" (total return) for returns and adjustment="raw" for
    the price and dollar volume filters. A fund's bars are used only up to 120 days after its last SEC filing if it is
    dead (guards against a ticker reused by another company).
  Quotes: Alpaca SIP quotes 15:50-15:59 on a few December days for a sample of funds (quoted-spread estimate).
Design: entry at the close of the Nth-last trading day of December, N in {5, 7, 10}; exit at the close of the 6th
  trading day of January (primary) or the last trading day of January (secondary); selection = all eligible muni CEFs
  or the worst third by year-to-date total return measured 2 trading days before entry. Equal weight. Eligible = raw
  close above $1 and 20-day median dollar volume above $1M at entry (both known at the entry close). A fund whose bars
  stop before the exit (merger, liquidation) is sold at its last close.
  Benchmarks: MUB for muni funds (1.5 x MUB also reported, for fund leverage); 50/50 HYG and SPY for taxable funds.
Protocol (pre-registered 2026-12-19): choose N, exit and selection on entry years 2016-2020 only (highest mean net
  excess over MUB across the 5 years among settings with at least 4 of 5 years positive; if none, highest mean), write
  results/study212_frozen.json, then score entry years 2021-2025 once. The earlier rough check (49 live funds, entry
  22 December, 2016-2025) means both periods are partly seen.
  Pass: confirmation net excess over MUB above zero in at least 4 of 5 years, mean net excess at least 3 x the
  round-trip cost, and t above 2 (fund-level excess, standard errors clustered by year). Five years is a small sample
  whatever the result.
Shadow (no orders): `shadow` applies the frozen rule on the 2026 entry day and records picks, whole-share sizes for
  $10,000 and official closing prices; `shadow_score` scores them at the frozen exit. The same file carries a second,
  untested shadow rule: small-cap tax-loss losers (worst 10% by year-to-date return, price above $2, 20-day median
  dollar volume $0.5M-$50M, at most 30 names, benchmark IWM).
    python src/study212_cef_taxloss.py universe | fetch | spread | discover | confirm | today | shadow | shadow_score
Output: results/study212_universe.csv, study212_universe_counts.csv, study212_grid.csv (choice period),
        study212_by_year.csv, study212_funds.csv (fund-level, confirmation), study212_spread.csv,
        study212_frozen.json, study212_today.csv, study212_shadow_2026.json; caches in data/local/cef/
"""
import csv
import glob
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
MUNI_RE = r"MUNI|TAX[- ]?FREE|TAX[- ]?EXEMPT|AMT[- ]FREE"
STATES = ("ARIZONA|CALIFORNIA|COLORADO|CONNECTICUT|FLORIDA|GEORGIA|MARYLAND|MASSACHUSETTS|MICHIGAN|MINNESOTA|MISSOURI|"
          "NEW JERSEY|NEW YORK|NORTH CAROLINA|OHIO|PENNSYLVANIA|TEXAS|VIRGINIA|PUERTO RICO")
# Funds that stopped trading before Form N-CEN existed (2017 to mid 2018) and have no name in Alpaca's asset list.
# Tickers typed from memory; `universe` prints the date each one's bars end next to its last SEC filing date.
HAND = {1202806: "FPT", 1137440: "BNJ", 1169031: "BLJ", 1235511: "MZF", 855048: "PGM"}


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


def edgar(ciks):
    """Per CIK: current tickers from the submissions file and the tickers in its latest Form N-CEN. Cached."""
    fn = os.path.join(CEF, "edgar_cache.json")
    c = json.load(open(fn)) if os.path.exists(fn) else {}
    todo = [k for k in ciks if str(k) not in c]
    for i, k in enumerate(todo):
        r = _sec_get(f"https://data.sec.gov/submissions/CIK{k:010d}.json")
        e = dict(tickers=[], exchanges=[], ncen=[], ncen_tickers=[], last=None, f25=None)
        if r is not None:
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
                for m in re.finditer(r'<commonStock\s+commonStockExchange="([^"]*)"\s+commonStockTickerSymbol="([^"]*)"',
                                     x.text):
                    t = m.group(2).strip().upper()
                    if m.group(1) != "XXXX" and re.fullmatch(r"[A-Z]{1,5}", t) and t not in e["ncen_tickers"]:
                        e["ncen_tickers"].append(t)
                if e["ncen_tickers"]:
                    break
        c[str(k)] = e
        if i % 50 == 49 or i == len(todo) - 1:
            json.dump(c, open(fn, "w"))
            print("edgar", i + 1, "/", len(todo), flush=True)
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
        if cur:
            t, src = cur[0], "sec_current"
        elif x["ncen_tickers"]:
            t, src = x["ncen_tickers"][0], "n_cen"
        elif nm:
            t, src = nm[0], "alpaca_name"
        elif k in HAND:
            t, src = HAND[k], "hand"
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


if __name__ == "__main__":
    {"universe": universe}[sys.argv[1]]()
