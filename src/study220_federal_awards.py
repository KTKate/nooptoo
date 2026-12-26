"""Study 220: federal contract and grant awards that are large relative to the recipient's revenue.

Question
  When a small listed US company receives a federal contract or grant that is large relative to its revenue, does
  its stock rise over the next 5 to 20 trading days by more than IWM, starting from a time at which a $10,000
  Alpaca account could have known about the award from public data?

Verdict: Reject, stopped at step 2 (first look on 2016-2021). No rule was frozen, the confirmation period
  2022-2026 was not scored and no return of an event after 2021-10-29 was printed or tabulated.

Data (caches in data/local/awards220/, nothing is written outside that folder and results/)
  awards   USAspending custom downloads (POST /api/v2/download/transactions/), one per action-date month 2015-10 ..
           2026-12: contracts (award types A-D) and grants (types 02-05, business recipients). The download
           filter needs an award filter, so only awards whose total obligation today is $1M or more are fetched;
           transactions with a federal action obligation of $2M or more are kept (468,280 from 2015-12 on). Check
           against the transaction search without the award filter for 2016-03: 19 of 3,230 transactions of $2M+
           belong to awards that were later cut below $1M and are missing (0.6%). Fields used: action date,
           obligation, base and all options value, recipient, recipient parent, awarding agency, award type,
           modification number, action type, initial report date, last modified date. Defense records reach the
           public data about 90 days after the action date, so they end in 2026-09.
  names    SEC company_tickers.json, the XBRL frames (11 revenue tags and total assets, CY2013-CY2025: entity
           names include acquired and delisted registrants) and the EDGAR company index of the first quarter of
           each year 2014-2026 (names before a rename). Recipient and recipient-parent names are matched to SEC
           names after normalisation (upper case, '&' -> AND, punctuation and legal-form words removed); order of
           preference: recipient, parent, then both again with HOLDINGS / HOLDING / GROUP stripped (two or more
           words required). 52 subsidiary names are mapped by hand (ALIAS). Every matched company with an event
           was read by hand: 18 false, stale or mis-sized matches are excluded (EXCLUDE_CIK, with the reason),
           and events on dates when the registrant was still a blank-check shell are dropped (16).
  size     Revenue of the last fiscal year that ended 122+ days before the action date, largest value over the
           revenue tags, $0.1M to $1bn (the frames hold the latest filed value of each fact, so a later
           restatement can leak in). Companies without such a fact are sized by total assets instead ($1M to
           $500M, no revenue fact of $1bn+ in any year): 17 of the 666 events, flagged basis = "assets".
  tickers  Candidates: current SEC ticker, symbols the registrant reported on Forms 3/4/5 (SEC insider data sets
           2015q3-2026q3), Alpaca asset names. 59 of the 168 matched companies are not in company_tickers.json
           any more (acquired, delisted or renamed registrant): Forms 3/4/5 give a symbol for 55, the Alpaca
           asset lists by name for 17 (12 in the inactive list), none for 3.
  prices   Alpaca daily bars 2015-12 .. 2026-12-24, raw and split+dividend adjusted, for every candidate and IWM,
           fetched twice: with the default symbol mapping and with asof="-" (the symbol as it traded on each day).
           The default mapping returns today's holder of a reused symbol (SGI in 2017 is Somnigroup, HOS in
           2016-19 is Helix) and cuts some histories (CVU); finish_events() therefore requires unmapped bars under
           a symbol the registrant reported at the time and uses the mapped series only when its price agrees.
           124 events have no usable bars at the date (OTC, not yet listed, already delisted): 666 events with
           prices remain, 9 of them priced from the unmapped series.
  quotes   SIP NBBO at 09:35 on the day after the action date for the design-period events (cost check).
  EDGAR    Full-text search (8-K documents within 45 days of the action date) for a sample of 40 events.
  SEC requests use the User-Agent "nooptoo research incarnadins@gmail.com" (sec.gov only, 4 a second); USAspending
  requests use "nooptoo-research/1.0 (stock research script)". Alpaca requests go through alpaca_data.RL.

Design
  Event: company, action date and award class (new contract = modification number 0, contract modification,
  grant) whose obligations of $2M+ that day sum to at least R% of revenue (R = 5, 10, 25); agency group Defense =
  awarding agency Department of Defense, else civilian. Day 0 = first trading day on or after the action date.
  "Liquid" (used in all statistics): raw close of day -1 at least $1 and 20-day median dollar volume at least
  $100k. Excess = stock return minus IWM return over the same interval. t values use standard errors clustered by
  entry day (by day 0 for the path).
  Step 2 (design period, action dates 2016-01-19 .. 2021-10-29 so that the +40 day path ends in 2021): cumulative
  excess from the close of day -11 and from the close of day 0 for every day -10 .. +40, and the excess from the
  open of day +d (d = 1, 3, 5, 10, 65) to the close h trading days later (h = 5, 10, 20, 40). Stop rule, fixed
  before the look: stop with Reject when no positive mean from the open of day +1 has t of 1.5 or more for
  civilian or Defense awards at any R and horizon.
  Step 3: initial report date against action date; 8-K filings for 40 events (20 civilian, 20 Defense, seed 220).
  Step 4 (prepared, not run): rule_events(), book() ($2,000 a position, at most 5 open, one per ticker),
  freeze() and confirm(). Cost per side 0.6 x core.half_spread_model(09:35) + 2.0 + 0.3 bp: the model overstates
  the measured 09:35 half-spread of these names (mean 70 bp measured against 106 bp modelled on 226 design events,
  log correlation 0.77), so it is scaled by 0.6.

Results (run 2026-12-26, prices to 2026-12-24)
  Counts. 793 events of 168 companies before the price check; 666 with prices (146 tickers), 541 liquid:
    Defense 207 (107 new contracts, 94 modifications, 6 grants), civilian 334 (136 / 172 / 26). Liquid events a
    year at R = 5 / 10 / 25: 2016 34/20/9, 2017 30/20/5, 2018 39/23/9, 2019 32/21/13, 2020 54/36/17,
    2021 72/40/22, 2022 62/36/17, 2023 50/22/9, 2024 69/38/13, 2025 44/26/11, 2026 55/32/17
    (results/study220_by_year.csv has the split by agency group and award type).
  First look, design period, R = 5: 144 civilian and 107 Defense company-days.
    Civilian: excess +0.6% on day 0 (t 1.2) and +1.4% on day +1 close to close (t 2.0; +0.7% overnight gap,
      +0.8% in the session). From the open of day +1: -0.4% (5 days), -1.3% (10), -2.9% (20, t -1.9), -3.0% (40).
      From the open of day +3: -1.7% (t -2.1), -2.3% (t -2.2), -3.7% (t -2.8). Medians are negative at every
      horizon. R = 10 and 25 are lower still.
    Defense: -0.3% on day 0; +0.5% overnight gap into day +1 (t 3.0) that is given back in the session (-0.4%).
      From the open of day +1: +1.0% (5 days, t 0.8), +0.6% (10, t 0.6), +1.9% (20, t 1.0), +2.0% (40, t 0.8);
      medians -0.2%, +0.5%, -1.0%, -1.9%. From the open of day +3: +0.7%, +1.0%, +3.0% (t 1.4). From day +65,
      when the record is public: -0.3%, -0.4%, -0.9%. The positive means come from 2020-21 (Novavax, Inovio);
      2016-19 average about zero.
    The largest t of a positive group-level mean for entry delays of 1 to 10 days is 1.41. Stop rule met.
    Cells above 1.5 that are outside the stop rule (not tested further): Defense new contracts, 56 events, +2.1%
      over 10 days from day +1 (t 1.6) and +1.8% / +2.7% / +5.0% over 5 / 10 / 20 days from day +3 (t 1.9 / 1.8 /
      1.6); civilian awards entered 65 days later +2.7% / +3.3% / +7.0% over 10 / 20 / 40 days (t 1.9 / 1.9 / 2.5;
      1.4 / 1.4 / 2.2 with month clusters), a delay with no rationale for civilian records.
    Net of costs with the book (results/study220_choice.csv, 480 rule cells of group x award type x R x value
      floor x delay x hold): one cell has a net t of 1.5 or more (civilian modifications of $7.5M+, entry day +5,
      20 days: 47 trades, gross +5.0%, net +3.7%, t 1.70); the next is Defense new contracts of $7.5M+, entry day
      +1, 20 days: 43 trades, gross +5.4% (t 2.0), cost 1.4%, net +4.0% (t 1.47). 135 cells have a net t of -1.5
      or lower. One cell in 480 above 1.5 is fewer than chance alone would give.
  When was the award knowable? USAspending stores no publication date. The initial report date (creation of the
    procurement record) is on or before the action date for 74% of the civilian events and within 3 days for 83%
    (all civilian contract transactions of $2M+: 89% and 93%); assumed delay for civilian awards 3 trading days.
    Defense records are created just as early but are released after 90 days. Of 38 sampled events (two Nelnet
    events of the 40 drawn were excluded afterwards) 11 have an 8-K that announces the award (8 of 18 civilian,
    3 of 20 Defense): filed a median 3 calendar days after the action date (range 1 to 11; 0 to 6 trading days
    after day 0). 27 have none (routine option exercises and funding actions, or a press release not filed).
  Verdict: Reject. Civilian awards are followed by a decline, not a rise, after the day +1 reaction; Defense
    awards show a small positive mean that is not distinguishable from zero and is absent by the time the record
    is public. Not tested: a short position after civilian awards (outside the question).
  Limits: name matching finds exact legal names only, so subsidiaries with other names are missed; the parent
    field is sometimes stale; revenue comes from the latest filed XBRL fact; daily bar opens (first trade) stand
    in for the opening auction; the Defense Department's daily contract list (17:00 ET on the award day) could
    not be read from this machine (403), so its dates were not compared with the action dates.

    python src/study220_federal_awards.py awards contracts|grants | sec | f345 | events | bars | quotes | timing | run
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
MAX_ASSETS_NOREV = 5e8         # companies without a usable revenue fact: total assets below this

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


# Hand check of the name mapping (every matched company with an event was read; see the docstring).
EXCLUDE_CIK = {
    724910: "NVE Corp (sensors) is not NVE Inc, a State Department contractor",
    1001907: "Astrotech Corp sold Astrotech Space Operations to Lockheed Martin in 2014; parent field is stale",
    719402: "First National Corp (bank) is not First National Company",
    1488613: "Foundation Medicine shown as parent of Genentech USA: wrong parent link",
    798949: "Unit Corp (oil and gas) is not Unit Company (construction)",
    1564408: "Snap Inc (social media) is not SNAP Inc (IT contractor)",
    1651958: "EOS Inc (OTC shell) is not the contractor EOS Inc",
    1593538: "Navient: the XBRL revenue fact is one segment line, real revenue is above $1bn",
    1258602: "Nelnet: the XBRL revenue fact is interest income only, total revenue is above $1bn",
    51011: "Interdyne Co (dormant shell) is not Interdyne Corp",
    1476963: "Scorpius/NightHawk sold Elusys Therapeutics in 2023; parent field is stale for the 2024+ awards",
    1799332: "GAN Ltd (online gaming) is not GAN Corporation (defense contractor)",
    1830072: "iPower Inc (online retailer) is not iPower LLC",
    704172: "PHI Group Inc (OTC) is not PHI Group LLC",
    820380: "International Automated Systems (OTC shell) is not the contractor of the same name",
    866829: "Helix Energy: Hornbeck Offshore was private at the award date",
    1701732: "Altair Engineering shown as parent of Siemens Government Technologies: wrong parent link",
    1903995: "Millennium Group International (Hong Kong) is not The Millennium Group International LLC",
}
ALIAS = {            # normalised award recipient name -> cik, subsidiaries whose name carries an extra word
    "SOLID POWER OPERATING": 1844862, "VIRGIN ORBIT NATIONAL SYSTEMS": 1843388, "AVITA MEDICAL AMERICAS": 1762303,
    "SPIRE GLOBAL SUBSIDIARY": 1816017, "EMERGENT BIOSOLUTIONS CANADA": 1367644, "BLUE BIRD BODY": 1589526,
    "PEAK BIO CA": 1834645, "CHANGE HEALTHCARE TECHNOLOGIES": 1756497, "ASTRONICS TEST SYSTEMS": 8063,
    "AMERESCO SELECT": 1488139, "BLACKSKY GEOSPATIAL SOLUTIONS": 1753539, "BLACKSKY HOLDINGS": 1753539,
    "BRIDGER AIR TANKER": 1941536, "CHEMBIO DIAGNOSTIC SYSTEMS": 1092662, "COMTECH MOBILE DATACOM": 23197,
    "CYTOSORBENTS MEDICAL": 1175151, "CELLEBRITE": 1854587, "ENGLOBAL GOVERNMENT SERVICES": 933738,
    "ERICKSON HELICOPTERS": 1490165, "INFLEQTION QUANTUM": 2007825, "INTEVAC PHOTONICS": 1001902,
    "IRIDIUM SATELLITE": 1418819, "IRIDIUM GOVERNMENT SERVICES": 1418819,
    "KARMAN SPACE AND DEFENSE GULFPORT": 2040127, "KRATOS UNMANNED AERIAL SYSTEMS": 1069258,
    "KRATOS TECHNOLOGY AND TRAINING SOLUTIONS": 1069258, "LANZATECH": 1843724, "MODERNATX": 1682852,
    "MODERNA US": 1682852, "NLIGHT DEFENSE SYSTEMS": 1124796, "PERFORMANT RECOVERY": 1550695,
    "POWERSECURE": 882154, "PALANTIR USG": 1321655, "REDWIRE SPACE": 1819810,
    "REDWIRE SPACE SOLUTIONS": 1819810, "REDWIRE SPACE ENTERPRISES": 1819810,
    "REDWIRE DEFENSE TECH OPERATIONS": 1819810, "REDWIRE SPACE TECHNOLOGIES": 1819810,
    "SARCOS GROUP LC": 1826681, "PALLADYNE": 1826681, "SHIMMICK CONSTRUCTION": 1887944,
    "SPARTON DELEON SPRINGS": 92679, "SUNNOVA ENERGY": 1772695, "VAXART BIOSCIENCES": 72444,
    "MOMENTUS SPACE": 1781162, "BIGBEAR AI FEDERAL": 1836981, "ROCKET LAB NATIONAL SECURITY": 1819994,
    "PLANET LABS FEDERAL": 1836833, "TEAL DRONES": 748268, "PERPETUA RESOURCES IDAHO": 1526243,
    "TYVAK NANO SATELLITE SYSTEMS": 1835512, "ASTRA SPACE OPERATIONS": 1814329,
}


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
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueServicesNet",
            "SalesRevenueGoodsNet", "ContractsRevenue", "RevenuesNetOfInterestExpense",
            "HealthCareOrganizationRevenue", "RegulatedAndUnregulatedOperatingRevenue",
            "InterestAndDividendIncomeOperating"]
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
    for y in REV_YEARS:
        fn = cpath("sec", f"frame_Assets_CY{y}Q4I.json")
        if not os.path.exists(fn):
            r = sec_get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/Assets/USD/CY{y}Q4I.json")
            open(fn, "wb").write(r.content if r is not None else b'{"data": []}')
            print("frame Assets", y, 0 if r is None else len(r.content), flush=True)


def assets_table():
    """Total assets at calendar year ends (cik, end, assets) from the XBRL frames."""
    rows = []
    for y in REV_YEARS:
        for d in json.load(open(cpath("sec", f"frame_Assets_CY{y}Q4I.json"))).get("data", []):
            rows.append((d["cik"], d["entityName"], d["end"], d["val"]))
    a = pd.DataFrame(rows, columns=["cik", "name", "end", "assets"])
    a["end"] = pd.to_datetime(a.end)
    return a.sort_values(["cik", "end"]).reset_index(drop=True)


def fetch_hist_names():
    """Company names as conformed on EDGAR in the first quarter of each year 2014-2026 (full-index company.idx),
    for registrants that file 10-K / 10-Q / 20-F / 40-F: gives the names companies had before a rename."""
    fn = cpath("sec", "hist_names.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    parts = []
    for y in range(2014, 2027):
        r = sec_get(f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR1/company.idx")
        rows = set()
        for ln in r.content.decode("latin-1").split("\n")[10:]:
            if len(ln) < 98:
                continue
            form = ln[62:74].strip()
            if form in ("10-K", "10-Q", "20-F", "40-F", "10-K/A", "10-KT"):
                try:
                    rows.add((int(ln[74:86]), ln[:62].strip()))
                except ValueError:
                    pass
        parts.append(pd.DataFrame(sorted(rows), columns=["cik", "name"]).assign(year=y))
        print("names", y, len(rows), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(fn, index=False)
    return d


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
         "PLC", "SA", "NV", "AG", "THE", "LLLP", "PC", "PLLC", "PBC"}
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


def fetch_submissions(ciks):
    """SEC submissions header per cik (name, former names with dates, SIC); cached."""
    out = {}
    for c in sorted(set(int(x) for x in ciks)):
        fn = cpath("sec", "sub", f"{c}.json")
        if not os.path.exists(fn):
            r = sec_get(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
            j = r.json() if r is not None else {}
            j = {k: j.get(k) for k in ("name", "formerNames", "sic", "sicDescription", "tickers", "exchanges")}
            json.dump(j, open(fn, "w"))
        out[c] = json.load(open(fn))
    return out


SHELL_UNTIL = {1816017: pd.Timestamp("2021-08-17"),      # Spire Global: NavSight Holdings until the merger
               1836833: pd.Timestamp("2021-12-08")}      # Planet Labs: dMY Technology Group IV until the merger
SHELL_RE = re.compile(r"ACQUISITION|MERGER|BLANK CHECK|SPAC\b|CAPITAL CORP|OPPORTUNIT|SPONSOR")


def name_at(sub, date):
    """SEC conformed name in effect on date (former names carry from/to dates)."""
    for f in sub.get("formerNames") or []:
        a, b = pd.Timestamp(f["from"][:10]), pd.Timestamp(f["to"][:10])
        if a <= date < b:
            return f["name"]
    return sub.get("name") or ""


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
    ast = assets_table()
    hn = fetch_hist_names()
    hn = hn[hn.cik.isin(set(rev.cik) | set(ast.cik))]
    names = pd.concat([rev[["cik", "name"]], ast[["cik", "name"]], ct[["cik", "name"]],
                       hn[["cik", "name"]]]).drop_duplicates()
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
    names = names[~names.cik.isin(EXCLUDE_CIK)]
    n1 = names.drop_duplicates(["cik", "n1"]).groupby("n1").cik.apply(list).to_dict()
    for k, v in ALIAS.items():                       # hand-checked subsidiary names
        n1.setdefault(k, [])
        if v not in n1[k]:
            n1[k].append(v)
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
    # companies without a revenue fact of at least $100k for that year: sized by total assets instead (assets
    # below $500M at the last calendar year end 4+ months before the action date, and no revenue fact of $1bn
    # or more in any year); kept as a separate group, basis = "assets"
    ast = assets_table().rename(columns={"end": "a_end"}).sort_values("a_end")[["cik", "a_end", "assets"]]
    ast["a_end"] = ast.a_end.astype("datetime64[ns]")
    maxrev = rev.groupby("cik").rev.max()
    cb = cand[~(cand.rev >= MIN_REV)].drop(columns=["fy_end", "rev", "name"])
    cb = pd.merge_asof(cb.sort_values("cut"), ast, left_on="cut", right_on="a_end", by="cik", direction="backward",
                       tolerance=pd.Timedelta(days=480))
    cb = cb[(cb.assets >= 1e6) & (cb.assets < MAX_ASSETS_NOREV) & ~(cb.cik.map(maxrev).fillna(0) >= MAX_REV)]
    cb = cb.rename(columns={"a_end": "fy_end"})
    cb["rev"], cb["basis"], cb["denom"] = np.nan, "assets", cb.assets
    cb["name"] = cb.cik.map(names.drop_duplicates("cik").set_index("cik").name)
    ca = cand[cand.rev >= MIN_REV].copy()
    ca["basis"], ca["denom"], ca["assets"] = "revenue", ca.rev, np.nan
    cand = pd.concat([ca, cb], ignore_index=True).sort_values(["rank", "basis"], ascending=[True, False])
    stats["txns_with_pit_revenue"] = int(ca.txn.nunique())
    stats["txns_sized_by_assets"] = int(cb[~cb.txn.isin(ca.txn)].txn.nunique())
    # one cik per transaction: best rank; if several ciks share the best rank the name is ambiguous -> dropped
    best = cand.groupby("txn")["rank"].transform("min")
    cand = cand[cand["rank"] == best]
    amb = cand.groupby("txn").cik.transform("nunique") > 1
    stats["txns_ambiguous_name"] = int(cand[amb].txn.nunique())
    cand = cand[~amb].drop_duplicates("txn").set_index("txn")
    m = t.join(cand[["cik", "rank", "fy_end", "rev", "name", "basis", "denom"]], how="inner").rename(
        columns={"name": "sec_name"})
    m["via"] = m["rank"].map({0: "recipient", 1: "parent", 2: "recipient_loose", 3: "parent_loose"})
    m["cik"] = m.cik.astype("int64")
    stats["txns_rev_below_1bn"] = int((m.rev < MAX_REV).sum())
    m = m[(m.rev < MAX_REV) | (m.basis == "assets")]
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
    m["cur_ticker"] = m.cik.map(lambda c: cur[c].replace("-", ".") if c in cur else "")
    m["tick_src"] = m.cik.map(lambda c: tk[c][1])
    m["sec_exchange"] = m.cik.map(lambda c: exch.get(c, ""))
    g = m.sort_values("amt", ascending=False).groupby(["cik", "action_date", "cls", "grp"], sort=False)
    e = g.agg(obligation=("amt", "sum"), ceiling=("ceiling", "sum"), n_txn=("amt", "size"), is_new=("is_new", "max"),
              rev=("rev", "first"), basis=("basis", "first"), denom=("denom", "first"),
              fy_end=("fy_end", "first"), sec_name=("sec_name", "first"),
              via=("via", "first"), tick_cands=("tick_cands", "first"), cur_ticker=("cur_ticker", "first"),
              tick_src=("tick_src", "first"),
              sec_exchange=("sec_exchange", "first"), agency=("awarding_agency_name", "first"),
              sub_agency=("awarding_sub_agency_name", "first"), recipient_name=("recipient_name", "first"),
              parent_name=("recipient_parent_name", "first"), atype=("atype", "first"), action=("action", "first"),
              initial_report_date=("initial_report_date", "max"), award_key=("award_key", "first"),
              description=("transaction_description", "first")).reset_index()
    e["ratio"] = e.obligation / e.denom
    e = e[e.ratio >= 0.05].sort_values(["action_date", "cik"]).reset_index(drop=True)
    # the registrant must not have been a blank-check shell on the action date (the frames carry the target's
    # pre-merger revenue under the shell's cik)
    sub = fetch_submissions(e.cik.unique())
    e["name_then"] = [name_at(sub[int(c)], d) for c, d in zip(e.cik, e.action_date)]
    shell = e.name_then.str.upper().str.contains(SHELL_RE) | (
        e.action_date < e.cik.map(SHELL_UNTIL).fillna(pd.Timestamp("1900-01-01")))
    stats["events_dropped_registrant_was_shell"] = int(shell.sum())
    e = e[~shell].reset_index(drop=True)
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
    for adj in ("raw", "split", "all", "raw_dash", "all_dash"):
        fn = cpath(f"bars_{adj}.parquet")
        have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame()
        tried_fn = cpath(f"bars_{adj}_tried.json")
        tried = set(json.load(open(tried_fn))) if os.path.exists(tried_fn) else set()
        todo = [t for t in tick if t not in tried]
        print("bars", adj, "tickers to fetch", len(todo), flush=True)
        groups = [todo[i:i + 20] for i in range(0, len(todo), 20)]

        def get_bars(g):
            if not adj.endswith("_dash"):
                return ad.bars(g, "1Day", "2015-12-01T00:00:00Z", end, adjustment=adj)
            # asof="-": no symbol mapping, each symbol as it traded on the day
            p = dict(symbols=",".join(g), timeframe="1Day", start="2015-12-01T00:00:00Z", end=end, limit=10000,
                     adjustment=adj[:-5], feed="sip", sort="asc", asof="-")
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
                d["ts"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
            return d

        def one(g):
            try:
                return get_bars(g)
            except RuntimeError as err:
                print("bars err", g[:3], str(err)[:100], flush=True)
                out = []
                for t in g:
                    try:
                        out.append(get_bars([t]))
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


def panels(dash=False):
    """Wide daily panels (raw and split+dividend adjusted). dash=True: bars requested with asof="-"."""
    P = {}
    for adj in ("raw", "all"):
        b = pd.read_parquet(cpath(f"bars_{adj}{'_dash' if dash else ''}.parquet"))
        for k in ("o", "c", "v"):
            P[adj + "_" + k] = b.pivot(index="date", columns="ticker", values=k)
    cal = pd.read_parquet(cpath("bars_all.parquet"), filters=[("ticker", "==", "IWM")]).date.sort_values()
    cal = pd.DatetimeIndex(cal.values)
    for k in P:
        P[k] = P[k].reindex(cal)
    return P, cal


def finish_events():
    """Resolve tickers against the bars, attach price fields and return paths, write results/study220_events.csv
    and the per-event path matrix (cache)."""
    import core
    e = pd.read_parquet(cpath("events_raw.parquet"))
    P, cal = panels()
    PD, _ = panels(dash=True)
    C, O, RC, RV = P["all_c"], P["all_o"], P["raw_c"], P["raw_v"]
    has = C.notna()
    pos = np.searchsorted(cal.values, e.action_date.values.astype("datetime64[ns]"))     # first trading day >= date
    n = len(cal)
    # Which symbol did the company trade under on the action date, and is the price series that company's?
    # Alpaca's default request maps a symbol through renames as of today: usually right, but a symbol in use
    # today returns today's holder (SGI in 2017 is Somnigroup/TPX, HOS in 2016-19 is Helix/HLX), and some long
    # histories are cut at a CUSIP change (CVU, ASTC). Bars requested with asof="-" are the symbol as it traded
    # on each day. Rule: (1) the as-traded symbol is the first candidate with unmapped bars on day 0 and on 9 of
    # the 11 days before that the registrant reported on a Form 3/4/5 within 3 quarters of the action date; if
    # the registrant reported no symbol at all in that window (foreign issuers, sparse filers), its current SEC
    # ticker; (2) the mapped series of a candidate is used when its raw close on day -1 equals the as-traded
    # close within 0.5%, otherwise the unmapped series of the as-traded symbol; (3) no as-traded symbol: dropped.
    XR, XC = PD["raw_c"], PD["all_c"]
    hasx = XR.notna()
    f = pd.read_parquet(cpath("sec", "f345_tickers.parquet"))
    f["qi"] = f.q.str[:4].astype(int) * 4 + f.q.str[5].astype(int) - 1
    fq = f.groupby(["cik", "ticker"]).qi.apply(set).to_dict()
    tick, i0s, series, traded = [], [], [], []
    for cands, i0, cik, curt, d in zip(e.tick_cands, pos, e.cik, e.cur_ticker, e.action_date):
        got, kind, t2 = "", "", ""
        cl = [x for x in cands.split(",") if x]
        if 12 <= i0 < n:
            qe = d.year * 4 + (d.month - 1) // 3
            live = [t for t in cl if t in hasx.columns and hasx[t].iloc[i0] and hasx[t].iloc[i0 - 11:i0].sum() >= 9]
            near = {t: min(abs(q - qe) for q in fq[(int(cik), t)]) for t in cl if (int(cik), t) in fq}
            t2 = next((t for t in live if near.get(t, 99) <= 3), "")
            if not t2 and curt in live and not any(v <= 3 for v in near.values()):
                t2 = curt
            if t2:
                px2 = XR[t2].iloc[i0 - 1]
                for t in [t2] + [x for x in cl if x != t2]:
                    if t in RC.columns and has[t].iloc[i0] and abs(RC[t].iloc[i0 - 1] / px2 - 1) < 0.005:
                        got, kind = t, "mapped"
                        break
                if not got:
                    got, kind = t2, "unmapped"
        tick.append(got)
        i0s.append(i0)
        series.append(kind)
        traded.append(t2)
    e["ticker"], e["i0"], e["series"], e["traded_as"] = tick, i0s, series, traded
    e["day0"] = [cal[i] if i < n else pd.NaT for i in i0s]
    stats = json.load(open(cpath("match_stats.json")))
    stats["events_priced_from_unmapped_series"] = int((e.series == "unmapped").sum())
    stats["events_no_bars_at_date"] = int(((e.ticker == "") & (e.tick_cands != "")).sum())
    stats["ciks_no_bars_at_any_event"] = int(e.groupby("cik").ticker.apply(lambda x: (x == "").all()).sum())
    stats["events_with_bars"] = int((e.ticker != "").sum())
    json.dump(stats, open(cpath("match_stats.json"), "w"), indent=1)
    e = e[e.ticker != ""].reset_index(drop=True)
    iw_c, iw_o = C["IWM"].values, O["IWM"].values
    path = np.full((len(e), len(OFFS)), np.nan)      # stock close / close(-11) - IWM close / close(-11)
    rows = []
    for j, (t, i0, kind) in enumerate(zip(e.ticker, e.i0, e.series)):
        Q = P if kind == "mapped" else PD
        craw = Q["all_c"][t].values
        # the series of this company around day 0: from the first bar of the run that contains day 0; after the
        # last bar (delisting) the last price is carried
        ok0 = np.isfinite(craw)
        first_i = i0
        while first_i > 0 and (ok0[first_i - 1] or ok0[max(first_i - 6, 0):first_i].any()):
            first_i -= 1
        c = pd.Series(craw).ffill().values
        o = Q["all_o"][t].values
        idx = i0 + OFFS
        ok = (idx >= first_i) & (idx < n)
        base = i0 - 11
        if base >= first_i:
            path[j, ok] = c[idx[ok]] / c[base] - iw_c[idx[ok]] / iw_c[base]
        rc = Q["raw_c"][t].values[max(i0 - 20, 0):i0]
        dv = rc * Q["raw_v"][t].values[max(i0 - 20, 0):i0]
        lr = np.diff(np.log(craw[max(i0 - 21, 0):i0]))
        r = dict(px=pd.Series(Q["raw_c"][t].values).ffill().values[i0 - 1], adv20=np.nanmedian(dv),
                 vol20=np.nanstd(lr, ddof=1))
        r["ret_m10_m1"] = c[i0 - 1] / c[i0 - 11] - iw_c[i0 - 1] / iw_c[i0 - 11] if i0 - 11 >= first_i else np.nan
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
            "ceiling", "n_txn", "basis", "rev", "denom", "fy_end", "ratio", "via", "tick_src", "recipient_name", "parent_name",
            "atype", "action", "initial_report_date", "report_lag_days", "traded_as", "series", "px", "adv20",
            "half_spread_bp", "liquid",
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


# ------------------------------------------------------------------ cost check: quoted spread at 09:35
def quote_sample():
    """Median quoted half-spread (SIP NBBO, 09:35:00-09:36:00 ET) on the day after the action date for every
    liquid design-period event (largest row of the company-day); compared with core.half_spread_model."""
    import alpaca_data as ad
    e, _ = load_events()
    x = e[(e.action_date >= DESIGN[0]) & (e.action_date <= DESIGN[1]) & e.liquid & e.top_of_day]
    fn = cpath("quotes_0935.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "date"])
    done = set(zip(have.ticker, pd.to_datetime(have.date)))
    jobs = [(t, d) for t, d in zip(x.ticker, x.entry_d1) if (t, d) not in done]

    def one(job):
        t, d = job
        st = pd.Timestamp(f"{d.date()} 09:35").tz_localize("America/New_York").tz_convert("UTC")
        try:
            j = ad.get("quotes", dict(symbols=t, start=st.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      end=(st + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      limit=1000, feed="sip"))
        except RuntimeError:
            return dict(ticker=t, date=d, hs_med=np.nan, nq=0)
        q = pd.DataFrame((j.get("quotes") or {}).get(t, []))
        if len(q):
            q = q[(q.bp > 0) & (q.ap > q.bp)]
        if not len(q):
            return dict(ticker=t, date=d, hs_med=np.nan, nq=0)
        hs = (q.ap - q.bp) / (q.ap + q.bp) * 1e4
        return dict(ticker=t, date=d, hs_med=float(hs.median()), nq=len(q))
    with ThreadPoolExecutor(4) as ex:
        new = list(ex.map(one, jobs))
    have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
    have["date"] = pd.to_datetime(have.date)
    have.to_parquet(fn, index=False)
    return x.merge(have.drop_duplicates(["ticker", "date"]), left_on=["ticker", "entry_d1"],
                   right_on=["ticker", "date"], how="left")


# ------------------------------------------------------------------ step 4: rule, book, freeze, confirmation
SPREAD_SCALE = 0.6      # measured 09:35 half-spread / core.half_spread_model: means 70.4 / 107.2 bp, medians 0.53
PER_NAME, MAX_OPEN = 2000.0, 5


def rule_events(e, rule):
    m = e.liquid & (e.ratio >= rule["R"]) & (e.basis.isin(rule.get("basis", ["revenue", "assets"])))
    if rule["grp"] != "all":
        m &= e.grp == rule["grp"]
    if rule["cls"] != "all":
        m &= e.cls == rule["cls"]
    if rule.get("min_value"):
        m &= np.maximum(e.obligation, e.ceiling.fillna(0)) >= rule["min_value"]
    x = e[m].sort_values(["cik", "day0", "ratio"], ascending=[True, True, False])
    return x[~x.duplicated(["cik", "day0"])]              # one row per company and day


def book(x, rule):
    """$2,000 a position, at most 5 open, one position per ticker; entry at the open of day0 + delay, exit at the
    close hold-1 trading days later. Returns the trades taken (net returns) and the number skipped."""
    d, h = rule["delay"], rule["hold"]
    x = x.dropna(subset=[f"x_d{d}_h{h}"]).copy()
    x["entry_i"] = x.i0 + d
    x["exit_i"] = x.i0 + d + h - 1
    x = x.sort_values(["entry_i", "ratio"], ascending=[True, False])
    open_pos, taken, skipped_full, skipped_held = [], [], 0, 0
    for r in x.itertuples():
        open_pos = [(t, ex) for t, ex in open_pos if ex >= r.entry_i]
        if any(t == r.ticker for t, _ in open_pos):
            skipped_held += 1
            continue
        if len(open_pos) >= MAX_OPEN:
            skipped_full += 1
            continue
        open_pos.append((r.ticker, r.exit_i))
        taken.append(r.Index)
    tr = x.loc[taken].copy()
    cost = 2 * (SPREAD_SCALE * tr.half_spread_bp + 2.0 + 0.3) / 1e4
    tr["cost_rt"] = cost
    tr["gross_excess"] = tr[f"x_d{d}_h{h}"]
    tr["net_excess"] = tr.gross_excess - cost
    tr["net_raw"] = tr[f"raw_d{d}_h{h}"] - cost
    tr["entry_day"] = tr[f"entry_d{d}"]
    return tr, skipped_held, skipped_full


def summarize(tr, years):
    m, t, n = cl_t(tr.net_excess.values, tr.entry_day.values)
    g, tg, _ = cl_t(tr.gross_excess.values, tr.entry_day.values)
    return dict(n=n, gross_excess=g, t_gross=tg, cost_rt=tr.cost_rt.mean(), net_excess=m, t_net=t,
                median_net=tr.net_excess.median(), hit=(tr.net_excess > 0).mean(), net_raw=tr.net_raw.mean(),
                usd_year_excess=PER_NAME * tr.net_excess.sum() / years, usd_year_raw=PER_NAME * tr.net_raw.sum() / years,
                trades_year=n / years)


def design_grid():
    e, _ = load_events()
    des = e[(e.action_date >= DESIGN[0]) & (e.action_date <= DESIGN[1])]
    yrs = (pd.Timestamp(DESIGN[1]) - pd.Timestamp(DESIGN[0])).days / 365.25
    rows = []
    for grp in ("Defense", "civilian"):
        for cls in ("all", "new_contract", "mod_contract"):
            for R in (0.05, 0.10, 0.25):
                for mv in (0, 7.5e6):
                    for d in DELAYS:
                        for h in HOLDS:
                            rule = dict(grp=grp, cls=cls, R=R, delay=d, hold=h, min_value=mv)
                            tr, sh, sf = book(rule_events(des, rule), rule)
                            if len(tr) < 15:
                                continue
                            r = summarize(tr, yrs)
                            by = tr.groupby(tr.entry_day.dt.year).net_excess.mean()
                            rows.append(dict(rule, **r, skipped_held=sh, skipped_full=sf, pos_years=int((by > 0).sum()),
                                             years=len(by)))
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(RES, "study220_choice.csv"), index=False, float_format="%.5f")
    return g


# Prepared before the stop decision of step 2; the rule was NOT frozen and the confirmation period was NOT scored
# (freeze() and confirm() below were never run for this study).
CANDIDATE_RULE = dict(grp="Defense", cls="new_contract", R=0.05, min_value=7.5e6, delay=3, hold=20)
PASS_RULE = dict(t_net_min=2.0, positive_years_min=3, of_years=5, usd_year_min=200.0)


def _file_hash(fn):
    import hashlib
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


def freeze():
    """Write results/study220_frozen.json: the one rule, its design-period results, the pass rule and hashes of
    the event table. Uses design-period returns only."""
    e, _ = load_events()
    des = e[(e.action_date >= DESIGN[0]) & (e.action_date <= DESIGN[1])]
    yrs = (pd.Timestamp(DESIGN[1]) - pd.Timestamp(DESIGN[0])).days / 365.25
    tr, sh, sf = book(rule_events(des, CANDIDATE_RULE), CANDIDATE_RULE)
    r = summarize(tr, yrs)
    by = tr.groupby(tr.entry_day.dt.year).net_excess.agg(["size", "mean"])
    conf_n = int(len(rule_events(e[e.action_date >= CONFIRM_START], CANDIDATE_RULE)))
    out = {
        "study": 220,
        "frozen_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": {
            "agency_group": "Department of Defense (awarding agency)",
            "award_type": "new contract award or new order (modification number 0)",
            "size": "sum of the day's new-award obligations of $2M+ is at least 5% of the company's revenue of the "
                    "last fiscal year ended 122+ days before the action date (revenue $0.1M to $1bn; companies "
                    "without a revenue fact: 5% of total assets, assets $1M to $500M)",
            "value_floor": "max(obligation, base and all options value) of at least $7.5M, the floor of the "
                           "Defense Department's daily contract announcement",
            "liquidity": "raw close of the day before the action date at least $1 and 20-day median dollar "
                         "volume at least $100k",
            "entry": "open of the 3rd trading day after the action date (day0 = first trading day on or after "
                     "the action date)",
            "exit": "close of the 20th trading day of the position (entry day is day 1)",
            "book": "$2,000 a position, at most 5 open, one position per ticker, largest obligation/revenue "
                    "first within a day",
            "cost_per_side_bp": "0.6 x core.half_spread_model(adv20, price, vol20, '09:35') + 2.0 + 0.3",
            "benchmark": "IWM, open of the entry day to close of the exit day, split and dividend adjusted",
            "parameters": CANDIDATE_RULE,
        },
        "cost_note": "The model's 09:35 half-spread was compared with SIP quotes at 09:35 on the day after the "
                     "action date for 235 design-period events: measured mean 70.4 bp, model mean 107.2 bp, "
                     "median ratio 0.53, log correlation 0.77. The model is scaled by 0.6.",
        "design_period": {"action_dates": list(DESIGN), "years": round(yrs, 2), "trades": int(r["n"]),
                          "skipped_ticker_already_held": int(sh), "skipped_book_full": int(sf),
                          "gross_excess_per_trade": round(r["gross_excess"], 5), "t_gross": round(r["t_gross"], 2),
                          "cost_round_trip": round(r["cost_rt"], 5),
                          "net_excess_per_trade": round(r["net_excess"], 5), "t_net": round(r["t_net"], 2),
                          "median_net_excess": round(r["median_net"], 5), "hit_rate": round(r["hit"], 3),
                          "usd_per_year_net_excess": round(r["usd_year_excess"], 1),
                          "usd_per_year_net_raw": round(r["usd_year_raw"], 1),
                          "by_year_net_excess": {str(k): [int(v["size"]), round(v["mean"], 5)]
                                                 for k, v in by.iterrows()},
                          "rules_examined": "480 cells (2 agency groups x 3 award types x 3 R x 2 value floors x "
                                            "5 delays x 3 holds, cells with 15+ trades); none had net t above 1.5"},
        "confirmation": {
            "period": "action dates from 2022-01-01 to the latest event whose exit bar exists",
            "events_of_the_rule_before_book_and_exit_check": conf_n,
            "statistic": "net excess over IWM per trade taken by the book, t with standard errors clustered by "
                         "entry day",
            "pass_rule": "t_net > 2.0 AND mean net excess per trade positive in at least 3 of the 5 calendar "
                         "years 2022-2026 (by entry day) AND at least $200 a year of net excess dollars on the "
                         "book (2000 x sum of net excess / years from 2022-01-01 to the last exit day)",
            "pass_rule_parameters": PASS_RULE,
            "scored_once": True,
        },
        "hashes": {"events_csv_sha256": _file_hash(os.path.join(RES, "study220_events.csv")),
                   "events_parquet_sha256": _file_hash(cpath("events.parquet"))},
        "not_looked_at": "No return of any event with an action date after 2021-10-29 was printed, tabulated or "
                         "used before this file was committed.",
    }
    json.dump(out, open(os.path.join(RES, "study220_frozen.json"), "w"), indent=1)
    print(json.dumps(out["design_period"], indent=1))
    return out


def confirm():
    """Score the frozen rule once on the confirmation period. Refuses to run unless the frozen file is committed
    and the event table is unchanged."""
    import subprocess
    fz = json.load(open(os.path.join(RES, "study220_frozen.json")))
    assert fz["rule"]["parameters"] == CANDIDATE_RULE
    assert fz["hashes"]["events_parquet_sha256"] == _file_hash(cpath("events.parquet")), "event table changed"
    st = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "results/study220_frozen.json"],
                        capture_output=True, text=True).stdout.strip()
    assert st == "", "results/study220_frozen.json is not committed"
    e, _ = load_events()
    c = e[e.action_date >= CONFIRM_START]
    x = rule_events(c, CANDIDATE_RULE)
    tr, sh, sf = book(x, CANDIDATE_RULE)
    d, h = CANDIDATE_RULE["delay"], CANDIDATE_RULE["hold"]
    not_exited = int(x[f"x_d{d}_h{h}"].isna().sum())
    P, cal = panels()
    last_exit = cal[int(tr.exit_i.max())]
    yrs = (last_exit - pd.Timestamp(CONFIRM_START)).days / 365.25
    r = summarize(tr, yrs)
    rows = [dict(period=f"{CONFIRM_START}..{last_exit.date()}", **r, skipped_held=sh, skipped_full=sf,
                 not_exited=not_exited)]
    by = {}
    for y, g in tr.groupby(tr.entry_day.dt.year):
        ry = summarize(g, 1.0)
        by[int(y)] = ry["net_excess"]
        rows.append(dict(period=str(y), **ry))
    w = wins(tr.net_excess.values, 0.025)
    mw, tw, _ = cl_t(w, tr.entry_day.values)
    pos = sum(v > 0 for v in by.values())
    verdict = bool(r["t_net"] > PASS_RULE["t_net_min"] and pos >= PASS_RULE["positive_years_min"]
                   and r["usd_year_excess"] >= PASS_RULE["usd_year_min"])
    out = pd.DataFrame(rows)
    out["winsorized_net_excess"] = [mw] + [np.nan] * (len(out) - 1)
    out["t_winsorized"] = [tw] + [np.nan] * (len(out) - 1)
    out["positive_years"] = [pos] + [np.nan] * (len(out) - 1)
    out["pass"] = [verdict] + [np.nan] * (len(out) - 1)
    out.to_csv(os.path.join(RES, "study220_confirm.csv"), index=False, float_format="%.5f")
    tr[["action_date", "day0", "entry_day", "ticker", "sec_name", "obligation", "ceiling", "ratio", "px", "adv20",
        "cost_rt", "gross_excess", "net_excess", "net_raw"]].to_csv(
        os.path.join(RES, "study220_confirm_trades.csv"), index=False, float_format="%.5f")
    print(out.to_string())
    print("PASS" if verdict else "FAIL")
    return out


# ------------------------------------------------------------------ reporting helpers
# The 40 events of timing_sample() (drawn with seed 220) and the result of reading every candidate 8-K document:
# filing date of the 8-K that announces this award, or None when EDGAR has no 8-K about it within 45 days.
TIMING_SAMPLE = [
    ("EBS", "2016-05-06", None, ""), ("BCRX", "2016-06-24", "2016-07-05", "press release of that day: NIAID funding $5.5M"),
    ("VSEC", "2016-07-20", None, ""), ("BCRX", "2016-08-15", None, ""), ("NCIT", "2016-08-17", None, ""),
    ("KTOS", "2016-08-30", None, ""), ("ORN", "2016-09-22", None, ""), ("AVAV", "2016-09-27", None, ""),
    ("TLP", "2017-04-27", None, ""), ("GLDD", "2017-06-28", None, ""), ("PFSW", "2017-10-05", None, ""),
    ("GLDD", "2017-10-26", None, ""), ("CMRX", "2017-11-17", None, ""), ("AMRC", "2018-01-11", None, ""),
    ("NPK", "2018-02-26", "2018-02-28", "press release dated 2018-02-27: Army option award $58.2M"),
    ("KTOS", "2018-07-11", None, ""), ("SPRO", "2018-07-12", "2018-07-16", "press release: BARDA and DTRA award"),
    ("SIGA", "2018-07-30", "2018-08-01", "8-K item 1.01 with the BARDA modification"),
    ("SIGA", "2018-09-10", "2018-09-11", "press release: BARDA contract of up to $629M"),
    ("NPK", "2018-09-21", "2018-09-26", "press release dated 2018-09-24: Army option award $46.8M"),
    ("EBS", "2019-01-14", None, ""), ("AVAV", "2019-03-15", None, ""), ("DLHC", "2019-04-02", None, ""),
    ("GIFI", "2019-04-30", None, ""),
    ("CRAY", "2019-05-06", None, "8-K of 2019-05-07 is about a different award (DOE Frontier)"),
    ("NNI", "2019-05-23", "2019-05-17", "8-K item 1.01: Education Department contract change, before the funding action"),
    ("EBS", "2019-08-30", "2019-09-04", "press release: ACAM2000 contract, $170M first year"),
    ("CTSO", "2019-09-24", None, ""), ("PSNL", "2019-09-25", "2019-09-26", "8-K item 8.01: VA task order $38.1M"),
    ("IRDM", "2019-11-18", None, ""), ("KVHI", "2020-03-31", None, ""), ("GEOS", "2020-04-03", None, ""),
    ("RVP", "2020-05-01", "2020-05-04", "8-K item 8.01: HHS delivery order $83.8M"),
    ("CTSO", "2020-06-03", "2020-06-11", "press release: $2.9M STTR phase III contract"),
    ("MRNA", "2020-07-25", "2020-07-27", "press release dated Sunday 2020-07-26: BARDA expansion $472M"),
    ("GLDD", "2020-08-14", None, ""), ("NVAX", "2020-09-16", None, ""), ("AVAV", "2021-05-21", None, ""),
    ("NNI", "2021-06-09", "2021-06-10", "8-K item 1.01 with the contract modification"),
    ("VSEC", "2021-06-30", None, ""),
]


def timing_report():
    e, _ = load_events()
    _, cal = panels()
    t = pd.DataFrame(TIMING_SAMPLE, columns=["ticker", "action_date", "filing_8k", "note"])
    t["action_date"] = pd.to_datetime(t.action_date)
    t["filing_8k"] = pd.to_datetime(t.filing_8k)
    x = e[e.top_of_day][["ticker", "action_date", "sec_name", "grp", "cls", "sub_agency", "obligation", "ratio",
                         "i0", "day0", "initial_report_date", "report_lag_days", "ret_d0"]]
    t = t.merge(x, on=["ticker", "action_date"], how="left")
    t["in_event_table"] = t.sec_name.notna()        # two Nelnet events of the sample were excluded afterwards
    t["calendar_days_8k_after_action"] = (t.filing_8k - t.action_date).dt.days
    fi = np.searchsorted(cal.values, t.filing_8k.values.astype("datetime64[ns]"))
    t["trading_days_8k_after_day0"] = np.where(t.filing_8k.notna(), fi - t.i0, np.nan)
    t.drop(columns=["i0"]).to_csv(os.path.join(RES, "study220_timing.csv"), index=False, float_format="%.5g")
    return t[t.in_event_table]


def mapping_sample(n=30, seed=220):
    e, _ = load_events()
    u = e.groupby(["recipient_name", "cik"], dropna=False).agg(
        parent_name=("parent_name", "first"), sec_name=("sec_name", "first"), ticker=("ticker", "first"),
        via=("via", "first"), events=("cik", "size"), first=("action_date", "min"),
        last=("action_date", "max")).reset_index()
    smp = u.sample(n, random_state=seed).sort_values("recipient_name")
    smp.to_csv(os.path.join(RES, "study220_mapping_sample.csv"), index=False)
    return smp


def run():
    """Everything after the fetches: event table, counts, first look, rule grid on the design period, timing."""
    e = finish_events()
    by = counts_by_year(e)
    path, grid = first_look()
    rules = design_grid()
    tm = timing_report()
    mp = mapping_sample()
    best = rules.sort_values("t_net", ascending=False).iloc[0]
    out = {
        "study": 220, "verdict": "Reject", "stopped_at": "step 2 (first look on 2016-2021)",
        "confirmation_period_scored": False, "frozen_rule_written": False,
        "design_action_dates": list(DESIGN),
        "group_level_stop_rule": "open of day +1 to close of day +5/+10/+20/+40, civilian and Defense, R 5/10/25: "
                                 "no positive mean with t >= 1.5 (clustered by entry day)",
        "group_level_max_t_positive_delay_1_to_10": float(
            grid[(grid.cls == "all") & (grid.delay <= 10) & (grid["mean"] > 0)].t_day.max()),
        "rule_cells_examined_net_of_cost": int(len(rules)),
        "rule_cells_net_t_above_1_5": int((rules.t_net > 1.5).sum()),
        "best_rule_cell": {k: (float(best[k]) if not isinstance(best[k], str) else best[k])
                           for k in ["grp", "cls", "R", "min_value", "delay", "hold", "n", "gross_excess", "t_gross",
                                     "cost_rt", "net_excess", "t_net", "median_net", "usd_year_excess"]},
        "events_with_prices": int(len(e)), "events_liquid": int(e.liquid.sum()), "tickers": int(e.ticker.nunique()),
        "timing_sample": {"events": int(len(tm)), "with_award_8k": int(tm.filing_8k.notna().sum()),
                          "median_calendar_days_8k_after_action": float(tm.calendar_days_8k_after_action.median())},
        "match_stats": json.load(open(cpath("match_stats.json"))),
    }
    json.dump(out, open(os.path.join(RES, "study220_verdict.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "match_stats"}, indent=1))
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
    elif what == "quotes":
        quote_sample()
    elif what == "choice":
        design_grid()
    elif what == "freeze":
        freeze()
    elif what == "confirm":
        confirm()
    elif what == "run":
        run()
