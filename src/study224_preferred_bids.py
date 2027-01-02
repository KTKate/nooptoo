"""Study 224: resting regular-hours limit bids below the prior close in exchange-listed preferred shares and
exchange-traded debt ("baby bonds"), sold back at the prior close within 5 sessions.

Question
  Do resting day limit buy orders placed X% below the prior close in exchange-listed preferred shares and
  exchange-traded notes get filled by low prints and then recover, at a profit after costs, for a $10,000 Alpaca
  account? Proposed mechanism: the issues trade thinly, retail market and stop orders hit thin books, and a print
  well below the previous price follows without news.

Order-protection facts (sources in FACTS below and in results/study224_frozen.json)
  Rule 611 (17 CFR 242.611) requires trading centers to prevent trades at prices below a protected bid during
  regular hours. A protected bid is the best displayed automated bid of an exchange, for at least one round lot;
  since November 2025 a round lot is 100 shares for a stock with an average close of $250 or less (40 shares to
  $1,000, 10 to $10,000, 1 above), so 100 shares for a $25 issue. Rules 610/611 do not apply to odd-lot orders
  (SEC staff FAQ 7.03), and Rule 604(b)(3) exempts odd-lot orders from the duty of a market maker to display a
  customer limit order that improves its quote. Exempt from Rule 611: opening, reopening and closing auction
  prints, intermarket sweep orders (which must take only the top-of-book size of better-priced protected quotes),
  trades not priced from the quote (average price, derivatively priced), not-regular-way trades, stopped orders,
  and a one-second window after a quote change.
  A 100-share bid: if Alpaca's market maker sends it to an exchange and it is displayed, a later regular print of
  100 shares or more at a lower price on another venue should not happen without the bid being filled, unless the
  print falls under an exception or the bid was below the top of its exchange's book during a sweep. A 20-share
  bid: no display duty and no protection; a print below the limit proves nothing about a fill.
  Not knowable from the tape: whether Alpaca's market maker displays the order on an exchange or holds it, the
  handling of odd lots, and whether a late-reported or exempt print was reachable. The SEC rescinded Rule 611 on
  2026-12-18, effective about 2027-06-21 (read in a law-firm summary, not in the Federal Register): from then on
  no resting order has trade-through protection.
  Alpaca: the saved asset list has 604 selected active issues, all flagged tradable, 207 flagged fractionable
  (so "not fractionable" is wrong for a third of them); symbols are ROOT.PRx for NYSE series and five letters on
  Nasdaq; the order documentation accepts day limit orders for whole shares and says that orders go to market
  makers, not necessarily to an exchange. No order was placed in this study.

Data (Alpaca, read-only GET on the data endpoints with the rate limiter of alpaca_data; caches in
  data/local/pref224/)
  ca_div_all     every cash dividend record of every symbol, ex-dates 2018-07..2026-12 (320,636 records). Interest
                 payments of exchange-traded notes are in these records. The corporate-action types redemption,
                 partial_call and reorganization return nothing, so call announcements are not available.
  universe       see universe(): 1,358 selected ticker strings: 604 active and 240 inactive entries of the asset
                 lists, 333 NYSE-suffix symbols and 181 Nasdaq-suffix symbols known only from dividend records
                 (called or delisted issues). 1,317 have SIP bars. Issues with a bar: 747 in 2019, 784 in 2020,
                 857 in 2021, 725 in 2022, 700 in 2023, 683 in 2024, 692 in 2025, 676 in 2026; eligible issues a
                 day 556-608. results/study224_universe_check.csv lists 30 random selected names, 30 random
                 rejected names and 30 rejected names with a preferred or note word.
  d1_raw/d1_all  daily SIP bars 2018-06-01..2026-12-31, ticker as traded (asof='-'), raw OHLCV and the close
                 adjusted for splits and dividends; d1_common: adjusted closes of 493 issuer common stocks, PFF, SPY.
  close/         every session from 2018-12: all trades 15:59:55-16:10:00 ET of the issues with a bar (one request
                 a day): the closing cross print (condition 6) and its size. 43% of eligible traded issue-days have
                 a cross, 33% one of at least 100 shares.
  spread_sample  last NBBO quote at or before 15:55 and 12:00 ET for 1,600 random eligible issue-days (200 a
                 year). Quoted half-spread at 15:55: mean 38 bp, median 19 bp in 2019-2022; mean 65 bp (46 bp with
                 each quote capped at 500), median 24 bp in 2023-2026. core.half_spread_model (fitted on common
                 stocks) gives 42 and 40 bp: close on average, wrong in shape, so a model fitted on the 2019-2022
                 sample is used (log-linear in dollar volume, price, volatility; mean 38 bp in both periods).
  trades/        frozen books only: every trade of the fill day 09:30-16:00:10 ET for each fill.
  Dividends: 22,997 ex-days have a corporate-action record and 22,914 are implied by the adjustment factor; 22,526
  agree (ratio 0.98-1.02 between the 10th and 90th percentile); 388 ex-days come from the factor alone and are
  used. 12 split days; issues are not eligible within 12 sessions of one.

Design (fixed before the confirmation period was scored)
  Eligible on day D: last raw close of the 5 sessions before D between $5 and $60; median dollar volume of the 20
    sessions before D at least $20,000 (sessions without a trade count as zero; 20 sessions of history).
  Order: day limit buy at L = (that close, less a cash dividend with ex-date D) x (1 - X), rounded down to a
    cent; X in {2, 3, 4, 6}%.
  Fill: the daily bar low of D is strictly below L (bar lows exclude odd-lot prints). Fill price = L. Second
    column: the opening price when the open is already below L (a resting order is in the opening auction).
  Exit: close0, close1, close5 = sale at the close of D, D+1, D+5; lim5 = limit sell at the reference (prior
    close less the dividend, rounded up to a cent), filled on the first of D+1..D+5 whose high is strictly above
    it, else the D+5 close. No exit is assumed on the fill day. Dividends with ex-date after D up to the exit are
    income. An issue that stops trading before the exit is valued at its last close when that is at least 90% of
    its 60-session median before D (call or merger), else at zero; both alternatives are reported.
  Costs: entry and limit exit 0.3 bp. Closing sale 1.3 + 0.1 x half-spread + 2.5 + 0.3 bp when the closing cross
    of the exit day printed at least the order size, else half-spread + 2.3 + 0.3 bp. Second column (study 222,
    Alpaca Rule 605 files): marketable closing sales at 0.49 x half-spread + 0.1 bp.
  Books: r100 = 100-share orders, at most 4 positions; o20 = 20-share orders, at most 20 positions. Alpaca
    reserves buying power for open buy orders, so each morning the book places as many bids as it has free slots,
    in the highest-scored eligible issues it does not hold. Scores use data before D only:
      rand        random
      dipfreq     most days with the low below that day's limit in the past 120 sessions (ties: wider spread)
      spread      widest modelled quoted half-spread
      dipfreq_ex, spread_ex   the same without issues whose common stock fell more than 5% on D-1 or that had a
                  dip in D-5..D-1
      all         a bid in every eligible issue, fills kept at random up to the free slots: needs buying power
                  for about 580 bids ($1.4M for 100 shares), so it is a reference and cannot be chosen.
  Statistics: fills a week, net per fill, t with standard errors clustered by fill day, win rate, dollars a year
    on the book (shares x fill price x net), worst fill, by year.
  Controls: every eligible issue-day (base rate), filled against unfilled, days when PFF fell more than 1%, fills
    with the issuer's common stock down more than 5% that day, open below the limit. Splits, not filters.
  Protocol: choice period 2019-01..2022-12, 192 settings (2 books x 4 X x 6 rules x 4 exits), daily-bar fill test.
    Per book: among executable settings that pass the tests, the highest t; if none passes, the highest net per
    fill among executable settings with at least one fill a week. Frozen in results/study224_frozen.json and
    committed with this script; then the confirmation period 2023-01..2026-12 is scored once.
  Pass rule (confirmation, primary book r100): (1) net per fill above zero with t > 2; (2) positive in at least 3
    of the 4 years; (3) at least $200 a year on the $10,000 book; (4) net per fill above zero among the fills whose
    trade records show at least 100 shares strictly below the limit between 09:30 and 16:00 ET in prints of 100
    shares or more without an exempt, late or sweep condition. Pass: all four. Caveat: (1)-(3) hold and (4)
    fails, or the primary fails and the o20 variant meets (1)-(3). Reject: otherwise.

    python src/study224_preferred_bids.py daily | panels | close | spread | choice | confirm
Output: results/study224_choice.csv, study224_frozen.json, study224_confirm.csv, study224_fills.csv,
        study224_by_year.csv, study224_controls.csv, study224_trade_check.csv, study224_universe_check.csv,
        study224_confirm_all_settings.csv (context), study224_verdict.json

Results
  Choice period 2019-01..2022-12 (results/study224_choice.csv): no executable setting has a positive net per fill.
    r100: 80 settings, net -4.75% to -0.45% per fill (t -14.8 to -0.5); o20: 80 settings, -3.43% to -0.10%.
    Gross return from the limit -3.2% to +0.4%. The median fill earns the distance to the sell limit (lim5: 64%
    of fills exit at the limit, median +3.7%), the mean is negative because fills that do not recover lose 4-8%.
    With the Rule 605 cost 2 of 160 settings are above zero (best +0.02%); with fills at the open when the open is
    below the limit 2 are above zero (best +0.20%, t 1.45). Rules that rank by dip frequency or spread choose
    distressed issues and lose more than random bids. The reference "all" (not executable) reaches +0.31% (t 3.0)
    at X = 4%, exit at the same close, fills at the open, and -0.20% at the limit.
    Every eligible fill at X = 2% (47,365): limit to the fill-day close -0.36% gross; exit lim5 net -1.57%;
    fills on days when PFF fell more than 1% net -4.98%, other days -0.28%; issuer stock down more than 5% that
    day -7.00%, not down -0.32%.
    Frozen by the fallback: primary r100, X = 2%, random bids, exit lim5 (219 fills, 1.1 a week, net -0.45%, t
    -0.98, -$128 a year, positive in 2 of 4 years); variant o20, X = 2%, dipfreq_ex, exit lim5 (1,967 fills, net
    -0.10%, t -0.74, -$141 a year).
  Confirmation 2023-01..2026-12, scored once after the commit (results/study224_confirm.csv, study224_fills.csv):
    Primary r100, X = 2%, random bids, exit lim5: 221 fills in 165 issues, 1.1 a week, 3.4 bids a day of which 6.6%
    fill. Gross +0.38%, cost 21 bp, net +0.17% per fill, t 0.65, median +2.05%, win rate 74%, +$250 a year,
    worst fill -17.1%. By year: 2023 +0.26% (90 fills), 2024 +0.56% (41), 2025 +0.87% (40), 2026 -0.87% (50).
    67% of fills exit at the sell limit (+2.09% net); the 33% sold at the day-5 close lose 3.73% on average.
    Tests: (1) t > 2: fails (0.65). (2) positive in 3 of 4 years: holds. (3) $200 a year: holds ($250).
    (4) fills with at least 100 shares in protected prints below the limit (214 of 221): +0.17%: holds.
    Second columns: Rule 605 cost for marketable sales +0.27% (t 1.11, $347 a year); fill at the open when the
    open is below the limit +0.35% (t 1.35, $425); measured 15:55 quotes of the exit day +0.14% (t 0.51, $200;
    quoted half-spread of the 73 closing sales: mean 88 bp, median 50 bp, model 76 and 62 bp; a closing cross of
    at least 100 shares on 40% of them).
    Variant o20, X = 2%, dipfreq_ex, exit lim5: 2,051 fills, 10.3 a week, net +0.05% (t 0.41), +$143 a year,
    positive in 3 of 4 years; measured quotes -0.05%; Rule 605 cost +0.17% (t 1.45); fills at the open +0.32%
    (t 2.69). Two fills without an exit: CLVT.PRA (a mandatory convertible preferred that converted; counted as a
    total loss by the rule; at the fill-day close the book's net is +0.10%, t 0.89) and NSA.PRB (valued at its
    last close). Tests (1) and (3) fail.
    Verdict: Reject. The primary book fails test 1 and the variant fails tests 1 and 3.
  Trade records of the primary book's 221 fills (results/study224_trade_check.csv): every fill has prints below
    the limit in the trade records. Volume below the limit: 51% regular prints of 100 shares or more (59% of that
    off exchange, venue D), 19% intermarket sweeps, 11% odd lots, 19% opening or closing auction prints, under
    0.1% exempt conditions. 97% of fills have at least 100 shares in protected prints below the limit, 99% with
    sweeps, 69% at least 100 shares in protected prints on an exchange, 69% at least 500 shares in protected
    prints, 78% at least 500 shares in prints of any class. The first print below the limit is off exchange (D)
    in 112 fills, on NYSE in 45, Nasdaq 19; it is an odd lot in 106, a regular round lot in 89, a sweep in 19, an
    auction print in 7; median size 100 shares; before 09:35 in 13%, after 15:50 in 5%. Median time from the
    first to the last print below the limit 2.4 hours (31 fills within 60 seconds). A regular print above the
    sell limit later on the fill day: 27% of fills.
    Net by how much volume printed below the limit: at least 500 shares in protected prints (153 fills) -0.27%
    (t -0.77, Rule 605 cost -0.15%); at least 500 shares in any class (173) -0.12% (t -0.38, Rule 605 -0.01%);
    at least 100 shares in protected prints on an exchange (152) -0.22% (t -0.67). The fills that are most
    certain to be real lose; the gain of the whole book comes from fills with little volume below the limit.
    Not pre-registered, seen after the result: the 31 fills whose prints below the limit span at most 60 seconds
    earn +1.62% (t 6.7) and the 180 fills with prints below the limit for more than 10 minutes -0.15% (variant:
    342 fills +1.44%, 1,580 fills -0.33%). Short low prints do recover, as the mechanism says, but whether a print
    stays short is known only afterwards, and those are the prints a resting order is least likely to receive.
  Controls 2023-2026 (results/study224_controls.csv; 2019-2022 in the same file): every eligible issue-day, prior
    close to day-5 close +0.14% gross. Low below the 2% limit on 7.1% of eligible issue-days (17% of them with
    the open already below). Every eligible fill (40,440): limit to the same close +0.19% gross, -0.44% net; exit
    lim5 +0.13% gross, -0.09% net (t -0.9). Day close to day-5 close: filled +0.13%, unfilled +0.11% (difference
    +0.03%, t 0.4). Primary book: filled bids -1.58% from the prior close to the day-5 close, unfilled +0.36%.
    PFF down more than 1% that day: every eligible fill -0.91% net (t -2.4), other days +0.13% (t 1.8); primary
    book -1.05% (43 fills) and +0.46% (178, t 1.7). Issuer stock down more than 5% that day: every eligible fill
    -2.92% (t -6.5), not down +0.23% (t 3.0), unknown +0.06%; primary book -2.18% (20), +0.36% (167), +0.58% (34).
    Open below the limit: every eligible fill -0.95%, otherwise +0.09%; primary book +0.13% (30) and +0.17% (191).
  Every setting on 2023-2026 (context, results/study224_confirm_all_settings.csv): 27 of 160 executable settings
    above zero, 2 with t > 2 (o20, random bids, lim5, X = 3% and 4%: +0.48% and +0.76%, $226 and $185 a year);
    the reference "all" with exit lim5 reaches t 2.2-3.1. None of these was chosen in 2019-2022, where all lose.
  Limits: (1) Study 222 (Alpaca Rule 605 files 2026-08..11): of executable non-marketable limit orders of
    $250-5,000 only 27% of the shares were executed although the market traded at a fillable price for 93% of
    them; filled resting orders were 3.7 bp ahead of the midpoint after 50 ms and 0.3 bp behind after 5 minutes.
    A print below the limit is therefore weak evidence of a fill, and the fills most likely to be received are
    the ones with much volume below the limit, which lose here. (2) Fill price is the limit; no order was placed.
    (3) The universe misses delisted Nasdaq-style and NYSE notes without a dividend record and a few preferreds
    whose name has none of the rule's words (CHSCN, TCBIP, IPLDP in the check list); issues known only from
    dividend records have no name, so convertible preferreds among them could not be removed (CLVT.PRA,
    RYAM.PRA). (4) No call or redemption announcements: the corporate-action types for them are empty. (5) The
    closing cross and half-spread model set the cost of a sale at a close; measured exit-day quotes are 11 bp
    wider on average than the model for the primary book. (6) The issuer stock is unknown for 12% of eligible
    issue-days. (7) Rule 611 ends about 2027-06-21; test 4 has no forward meaning after that date.
"""
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import alpaca_data as A

RES = os.path.join(A.ROOT, "results")
DIR = os.path.join(A.LOCAL, "pref224")
for _sub in ["", "close", "trades"]:
    os.makedirs(os.path.join(DIR, _sub), exist_ok=True)

START, END = "2018-06-01", "2027-01-01"            # daily bars; last complete session 2026-12-31
CHOICE = ("2019-01-01", "2022-12-31")
CONFIRM = ("2023-01-01", "2026-12-31")
MIN_PX, MAX_PX, MIN_ADV = 5.0, 60.0, 20000.0
XS = [0.02, 0.03, 0.04, 0.06]
HOLD = 5                                           # sessions after the fill day
BOOKS = {"r100": dict(shares=100, cap=4), "o20": dict(shares=20, cap=20)}
RULES = ["rand", "dipfreq", "spread", "dipfreq_ex", "spread_ex", "all"]      # "all" is a reference, not executable
EXITS = ["close0", "close1", "close5", "lim5"]
FEE = 0.3                                          # bp, passive legs
MKT605 = 0.49                                      # study 222: Alpaca market orders of $250-5,000 paid 0.39-0.49 of the quoted
                                                   # half-spread plus about 0.1 bp (Rule 605 files 2026-08..11); second cost column
CA_URL = "https://data.alpaca.markets/v1/corporate-actions"


def p(*a):
    return os.path.join(DIR, *a)


def utc(ts):
    return pd.Timestamp(ts).tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ corporate actions (cash dividends)
def _ca(prm):
    """One corporate-actions query, all pages; uses the rate limiter and session of alpaca_data."""
    out, prm = [], dict(prm)
    while True:
        for k in range(8):
            A.RL.wait()
            try:
                r = A._sess().get(CA_URL, params=prm, timeout=60)
            except Exception as e:                                   # network error: retry
                print("net err", e, flush=True)
                time.sleep(2 ** min(k, 5))
                continue
            if r.status_code == 200:
                break
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{r.status_code} {r.text[:200]}")
            time.sleep(2 ** min(k, 5))
        else:
            raise RuntimeError("corporate actions: too many retries")
        j = r.json()
        for v in (j.get("corporate_actions") or {}).values():
            out.extend(v)
        if not j.get("next_page_token"):
            return out
        prm["page_token"] = j["next_page_token"]


def fetch_ca():
    """Every cash dividend record of every symbol, ex-dates 2018-07..2026-12 (about 320,000 records, 400 requests).
    The types redemption, partial_call and reorganization return no records for any year tried (2019, 2022, 2025),
    so call announcements are not available from this source."""
    fn = p("ca_div_all.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    months = pd.period_range("2018-07", "2026-12", freq="M")
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda m: _ca(dict(types="cash_dividend", start=m.start_time.strftime("%Y-%m-%d"),
                                               end=m.end_time.strftime("%Y-%m-%d"), limit=1000)), months))
    d = pd.DataFrame([x for part in parts for x in part])
    d.to_parquet(fn, index=False)
    return d


# ------------------------------------------------------------------ universe
SYM_PR = r"[A-Z]+\.PR[A-Z]?"                       # NYSE / NYSE American preferred-series suffix (not .PRxCL, .PRxWI)
SYM_NQ = r"[A-Z]{4}[PONMLZGHIJ]"                   # Nasdaq fifth letter of preferred shares and notes
NAME_PREF = (r"Preferred (?:Stock|Shares?|Units?|Securities)|Preference (?:Stock|Shares?|Units?)|Trust Preferred|"
             r"\bPfd\b|Preferred,? Series|Preferred Ser\b")
NAME_PREF_2 = (r"\d ?%|Series|\bSer\b|\bSrs\b|Class [A-Z]\b|Cumulative|Perpetual|Depositary|Dep Shr|Floating|Fixed|"
               r"Redeemable|Term Preferred|Trust Preferred")
NAME_NOTE = r"\b(?:Notes?|Debentures?|Bonds?|Capital Securities)\b"
NAME_NOTE_2 = r"\d ?%.*|\b[Dd]ue\b.*(?:19|20)\d\d|\bdue (?:19|20)\d\d|Subordinated|Senior|Junior"
NAME_BAD = (r"\bETFs?\b|\bETNs?\b|Exchange[- ]Traded|\bIndex\b|linked to|iPath|VelocityShares|ProShares|iShares|"
            r"\bWarrants?\b|\bWts?\b|\bRights?\b|Units?,? each consisting|Corporate Units?|Equity Units?|"
            r"Unit Securit|Tangible Equity|(?<!Non-)(?<!Non)Convertible|Exchangeable|American Depositary|\bADSs?\b|"
            r"\bADRs?\b|\bCalled\b|\bCONV\b|When[- ]Issued|Contingent Value|Subscription|Buffer|Defined Outcome|"
            r"Bitcoin|Municipal Bond (?:Trust|Fund)|Bond (?:Fund|Trust|Portfolio)|Income (?:Fund|Trust)(?!.*(?:Preferred S|Notes? ))")


def universe():
    """Selection rule (one row per ticker string).
    Candidates: every row of the Alpaca asset lists (active and inactive) on NYSE, NASDAQ or NYSE American (AMEX),
    plus symbols that appear in Alpaca cash-dividend records 2018-07..2026-12 (interest on exchange-traded notes
    is in these records too) and in neither asset list (issues called or delisted before the lists were saved; no
    name available): (i) every symbol with the NYSE preferred suffix, (ii) five-letter symbols ending in one of
    P O N M L Z G H I J with at least two dividend records (OTC symbols among them have no SIP bars and drop out).
    Both groups count as selected by the symbol rule (a).
    Selected when the name does not match NAME_BAD and
      (a) the symbol is ROOT.PR or ROOT.PR<letter> (the NYSE suffix for a preferred series; some NYSE-listed notes
          and trust preferred securities use it too), or
      (b) the name matches NAME_PREF and NAME_PREF_2 (a preferred stock, share or unit with a rate or series), or
      (c) the name matches NAME_NOTE and NAME_NOTE_2 (notes, debentures or bonds with a rate, maturity or rank).
    The symbol must be one to five letters or have the NYSE preferred suffix (CUSIP-like and hyphenated
    entries of the asset lists are dropped).
    Not selected: common stock, ETFs and index-linked ETNs, funds, warrants, rights, units, convertible and
    exchangeable issues (they follow the common stock), American depositary shares, issues with a "called" or
    "when issued" ticker."""
    fn = p("universe.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    a = pd.concat([pd.read_parquet(os.path.join(A.LOCAL, f"alpaca_assets_{k}.parquet")) for k in ("active", "inactive")],
                  ignore_index=True)
    a0 = a
    a = a[a.exchange.isin(["NYSE", "NASDAQ", "AMEX"])].copy()
    a["active"] = a.status == "active"
    a = a.sort_values(["symbol", "active"], ascending=[True, False]).drop_duplicates("symbol")
    a["source"] = np.where(a.active, "asset list, active", "asset list, inactive")
    d = fetch_ca()
    extra = sorted(set(d.symbol[d.symbol.str.fullmatch(SYM_PR)]) - set(a.symbol))
    every = set(a0.symbol)                                            # every asset-list symbol, OTC included
    n_div = d.groupby("symbol").size()
    extra2 = sorted(s for s in n_div.index[n_div >= 2] if re.fullmatch(SYM_NQ, s) and s not in every)
    a = pd.concat([a[["symbol", "name", "exchange", "source", "tradable", "fractionable"]],
                   pd.DataFrame(dict(symbol=extra, name="", exchange="", source="dividend record only", tradable=False,
                                     fractionable=False)),
                   pd.DataFrame(dict(symbol=extra2, name="", exchange="", source="dividend record only, Nasdaq suffix",
                                     tradable=False, fractionable=False))], ignore_index=True)
    nm = a.name.fillna("")
    f = lambda pat: nm.str.contains(pat, regex=True, flags=re.I)
    a["sym_pr"] = a.symbol.str.fullmatch(SYM_PR) | a.source.str.startswith("dividend record")
    a["is_pref"] = f(NAME_PREF) & f(NAME_PREF_2)
    a["is_note"] = nm.str.contains(NAME_NOTE, regex=True, flags=re.I) & nm.str.contains(NAME_NOTE_2, regex=True) & ~a.is_pref
    a["bad"] = f(NAME_BAD)
    a["sel"] = ~a.bad & (a.sym_pr | a.is_pref | a.is_note) & a.symbol.str.fullmatch(r"[A-Z]{1,5}|" + SYM_PR)
    a["kind"] = np.where(a.is_note, "note", "preferred")
    a.to_parquet(fn, index=False)
    return a


def common_map(u):
    """Issuer common stock of each selected issue: ROOT of ROOT.PRx; the first four letters of a Nasdaq-suffix
    symbol known only from dividend records; otherwise the ticker without its last 1, 2 or 3 letters when that
    symbol's name starts with the same word; otherwise the shortest listed symbol whose name starts with the same
    two words. None when nothing matches; a mapped symbol without bars counts as unknown."""
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"^the ", "", str(s).lower().replace("&", " "))).split()
    oth = u[~u.sel & ~u.source.str.startswith("dividend record")]
    oth = oth[~oth.name.fillna("").str.contains(r"\bETFs?\b|\bETNs?\b|Warrant|\bRight|\bUnit", regex=True, flags=re.I)]
    names = dict(zip(oth.symbol, oth.name.map(norm)))
    by2 = {}
    for s, w in sorted(names.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if len(w) >= 2:
            by2.setdefault((w[0], w[1]), s)
    out = {}
    for s, n, src in zip(u.symbol[u.sel], u.name[u.sel], u.source[u.sel]):
        if "." in s:                                                  # the root may itself be delisted: bars decide
            out[s] = s.split(".")[0]
            continue
        if src.startswith("dividend record"):
            out[s] = s[:4]
            continue
        w = norm(n)
        c = None
        for k in (1, 2, 3):
            r = s[:-k]
            if len(r) >= 1 and r in names and w and names[r] and names[r][0] == w[0]:
                c = r
                break
        if c is None and len(w) >= 2:
            c = by2.get((w[0], w[1]))
        out[s] = c
    return out


# ------------------------------------------------------------------ daily bars
def _daily_one(job):
    g, adj, full = job
    prm = dict(symbols=",".join(g), timeframe="1Day", start=START + "T00:00:00Z", end=END + "T00:00:00Z", limit=10000,
               adjustment=adj, feed="sip", sort="asc", asof="-")
    rows = []
    while True:
        try:
            j = A.get("bars", prm)
        except RuntimeError as e:
            print("daily err", g[:3], str(e)[:150], flush=True)
            return None
        for s_, bl in (j.get("bars") or {}).items():
            if full:
                rows.extend((s_, x["t"][:10], x["o"], x["h"], x["l"], x["c"], x["v"], x["n"]) for x in bl)
            else:
                rows.extend((s_, x["t"][:10], x["c"]) for x in bl)
        if not j.get("next_page_token"):
            break
        prm["page_token"] = j["next_page_token"]
    return pd.DataFrame(rows, columns=["ticker", "date", "o", "h", "l", "c", "v", "n"] if full else ["ticker", "date", "c"])


def _daily(syms, adj, full, fn):
    if os.path.exists(fn):
        return
    groups = [syms[i:i + 60] for i in range(0, len(syms), 60)]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(_daily_one, [(g, adj, full) for g in groups]))
    parts = []
    for g, x in zip(groups, res):
        if x is None:                                                # one bad symbol fails the group: retry singly
            for s_ in g:
                y = _daily_one(([s_], adj, full))
                if y is not None and len(y):
                    parts.append(y)
        elif len(x):
            parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d.date)
    d.sort_values(["ticker", "date"]).to_parquet(fn, index=False)
    print(os.path.basename(fn), "rows", len(d), "tickers", d.ticker.nunique(), flush=True)


def fetch_daily():
    """Daily SIP bars 2018-06-01..2026-12-31, ticker as traded on the day (asof='-'): raw OHLCV and the close
    adjusted for splits and dividends for every selected issue; the adjusted close of each mapped common stock,
    of PFF and of SPY."""
    u = universe()
    sel = sorted(u.symbol[u.sel])
    cm = common_map(u)
    com = sorted({c for c in cm.values() if c} | {"PFF", "SPY"})
    _daily(sel + ["SPY"], "raw", True, p("d1_raw.parquet"))
    _daily(sel, "all", False, p("d1_all.parquet"))
    _daily(com, "all", False, p("d1_common.parquet"))


# ------------------------------------------------------------------ panels
_P = None


def limit_px(ref, x):
    """Buy limit: reference x (1 - X), rounded down to a cent."""
    return np.floor(ref * (1.0 - x) * 100.0 + 1e-6) / 100.0


def panels():
    """Wide panels on the SPY sessions; columns = selected issues with at least one bar.
    Raw O H L C V N; CA = close adjusted for splits and dividends; DIV = cash dividend per share with ex-date on the
    day (corporate-action record; where no record exists, the amount implied by the change of the adjustment factor
    when it is above 0.1% of the price); REF = last raw close of the 5 sessions before the day, less DIV;
    ADV = median dollar volume of the 20 sessions before the day (sessions without a trade count as zero; at least
    20 sessions since the first bar); VOL = 20-session standard deviation of adjusted log returns before the day;
    ELIG0 = REF base price in [$5, $60], ADV at least $20,000, no split within 12 sessions.
    Exit paths (all independent of X): for k = 0, 1, 5 the first close on or after day+k (PXk), its session offset
    (OFk) and the dividends with ex-date after the day up to that session (DVk); LIMK = the first k in 1..5 whose
    day high is strictly above the sell limit (REF rounded up to a cent), 0 if none, and DVL its dividends."""
    global _P
    if _P is not None:
        return _P
    fn = p("panels.npz")
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=True)
        _P = {k: z[k] for k in z.files}
        _P["days"] = pd.DatetimeIndex(_P["days"])
        _P["cols"] = pd.Index(_P["cols"])
        return _P
    raw = pd.read_parquet(p("d1_raw.parquet"))
    raw = raw[(raw.c > 0) & (raw.l > 0)].drop_duplicates(["date", "ticker"])
    days = pd.DatetimeIndex(sorted(raw.date[raw.ticker == "SPY"].unique()))
    raw = raw[raw.date.isin(days) & (raw.ticker != "SPY")]
    cols = pd.Index(sorted(raw.ticker.unique()))
    T, N = len(days), len(cols)
    pv = lambda d, k: d.pivot(index="date", columns="ticker", values=k).reindex(index=days, columns=cols).values.astype("float64")
    O, H, L, C, V, NT = (pv(raw, k) for k in ("o", "h", "l", "c", "v", "n"))
    adj = pd.read_parquet(p("d1_all.parquet")).drop_duplicates(["date", "ticker"])
    CA = pv(adj[adj.date.isin(days)], "c")
    # dividends
    ca = fetch_ca()
    ca = ca[ca.symbol.isin(cols)].copy()
    ca["date"] = pd.to_datetime(ca.ex_date, errors="coerce")
    ca = ca[ca.date.isin(days)].groupby(["date", "symbol"]).rate.sum().reset_index()
    DIVCA = np.zeros((T, N))
    DIVCA[days.get_indexer(ca.date), cols.get_indexer(ca.symbol)] = ca.rate.values
    fac = pd.DataFrame(CA / C).ffill().values                        # adjustment factor, carried over days without a trade
    Cf = pd.DataFrame(C).ffill().values
    g = np.full((T, N), np.nan)
    g[1:] = fac[:-1] / fac[1:]                                        # 1 - dividend / prior close on an ex-date
    DIVIM = np.zeros((T, N))
    DIVIM[1:] = Cf[:-1] * (1.0 - g[1:])
    DIVIM = np.where(np.isfinite(DIVIM), DIVIM, 0.0)
    SPLIT = np.nan_to_num(np.abs(g - 1.0), nan=0.0) > 0.2
    pcl = pd.DataFrame(C).ffill(limit=5).shift(1).values             # last close of the 5 sessions before the day
    use_im = (DIVCA == 0) & (DIVIM > 0.001 * np.nan_to_num(pcl, nan=1e9)) & ~SPLIT
    DIV = np.where(DIVCA > 0, DIVCA, np.where(use_im, DIVIM, 0.0))
    DIV = np.where(DIV < 0.5 * np.nan_to_num(pcl, nan=0.0), DIV, 0.0)  # a "dividend" above half the price is a data error
    REF = pcl - DIV
    seen = pd.DataFrame(~np.isnan(C)).cumsum().values
    DVOL = np.nan_to_num(C * V)
    ADV = pd.DataFrame(DVOL).rolling(20, min_periods=20).median().shift(1).values
    ADV = np.where(np.vstack([np.zeros((1, N)), seen[:-1]]) >= 20, ADV, np.nan)
    caf = pd.DataFrame(CA).ffill(limit=5)
    lr = np.log(caf / caf.shift(1))
    VOL = lr.where(lr.abs() < 0.7).rolling(20, min_periods=10).std().shift(1).values
    near_split = pd.DataFrame(SPLIT.astype(float)).rolling(25, center=True, min_periods=1).max().values > 0
    ELIG0 = (pcl >= MIN_PX) & (pcl <= MAX_PX) & (ADV >= MIN_ADV) & ~near_split & (REF > 0)
    # exit paths
    idx = np.where(~np.isnan(C), np.arange(T)[:, None], np.nan)
    NXI = pd.DataFrame(idx).bfill().values                            # index of the first session with a close on or after t
    CUM = np.cumsum(DIV, axis=0)
    out = {}
    ar = np.arange(N)[None, :]
    for k in (0, 1, 5):
        tgt = np.full((T, N), np.nan)
        if k:
            tgt[:-k] = NXI[k:]
        else:
            tgt = NXI.copy()
        ok = ~np.isnan(tgt)
        ti = np.where(ok, tgt, 0).astype(int)
        out[f"PX{k}"] = np.where(ok, C[ti, ar], np.nan)
        out[f"OF{k}"] = np.where(ok, ti - np.arange(T)[:, None], -1).astype("int16")
        out[f"DV{k}"] = np.where(ok, CUM[ti, ar] - CUM, 0.0)
    SELL = np.ceil(REF * 100.0 - 1e-6) / 100.0
    LIMK = np.zeros((T, N), "int8")
    DVL = np.zeros((T, N))
    for k in range(HOLD, 0, -1):                                      # the nearest session wins
        hit = np.zeros((T, N), bool)
        hit[:-k] = H[k:] > SELL[:-k] + 1e-9
        LIMK[hit] = k
        dv = np.zeros((T, N))
        dv[:-k] = CUM[k:] - CUM[:-k]
        DVL[hit] = dv[hit]
    last_bar = np.where(~np.isnan(C), np.arange(T)[:, None], -1).max(0)
    med60 = pd.DataFrame(Cf).rolling(60, min_periods=10).median().shift(1).values
    _P = dict(days=days.values, cols=cols.values.astype(object), O=O, H=H, L=L, C=C, V=V.astype("float32"),
              NT=NT.astype("float32"), CA=CA, DIV=DIV, DIVCA=DIVCA, DIVIM=DIVIM, SPLIT=SPLIT, REF=REF, PCL=pcl, SELL=SELL,
              ADV=ADV, VOL=VOL.astype("float32"), ELIG0=ELIG0, LIMK=LIMK, DVL=DVL, LASTBAR=last_bar, MED60=med60, CF=Cf, **out)
    np.savez(fn, **_P)
    _P["days"] = pd.DatetimeIndex(_P["days"])
    _P["cols"] = pd.Index(_P["cols"])
    return _P


# ------------------------------------------------------------------ closing cross of every issue-day
def _close_day(job):
    """Every trade 15:59:55-16:10:00 ET of the issues with a bar that day (one request for about 600 symbols):
    the listing exchange's closing cross print (condition '6'; price and size, odd lots included)."""
    d, syms = job
    prm = dict(symbols=",".join(syms), start=utc(f"{d} 15:59:55"), end=utc(f"{d} 16:10:00"), limit=10000, feed="sip", asof="-")
    out = {}
    for k in range(4):
        try:
            while True:
                j = A.get("trades", prm)
                for s_, tl in (j.get("trades") or {}).items():
                    for x in tl:
                        if "6" in x.get("c", []):
                            out[s_] = (x["p"], x["s"])
                if not j.get("next_page_token"):
                    break
                prm["page_token"] = j["next_page_token"]
            return [(pd.Timestamp(d), s_, v[0], v[1]) for s_, v in out.items()]
        except RuntimeError as e:
            print("close err", d, str(e)[:120], flush=True)
            prm.pop("page_token", None)
            time.sleep(5)
    return None


def fetch_close(batch=100, workers=6):
    """Resumable, one parquet file per batch of sessions. A half day closes at 13:00, so its cross is not in the
    window and the day counts as having no cross (the cost model then charges the full half-spread)."""
    P = panels()
    days, cols, C = P["days"], P["cols"], P["C"]
    idx = [i for i in range(len(days)) if days[i] >= pd.Timestamp("2018-12-01")]
    for k in range(0, len(idx), batch):
        fn = p("close", f"c_{k:05d}.parquet")
        if os.path.exists(fn):
            continue
        jobs = [(days[i].strftime("%Y-%m-%d"), list(cols[~np.isnan(C[i])])) for i in idx[k:k + batch]]
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(_close_day, jobs))
        if any(x is None for x in res):
            print("batch failed, not saved", k, flush=True)
            continue
        pd.DataFrame([r for x in res for r in x], columns=["date", "ticker", "px6", "sz6"]).to_parquet(fn, index=False)
        print("close", min(k + batch, len(idx)), "/", len(idx), flush=True)


def close_panel():
    """SZ6[d, j] = size of the closing cross print (0 when there was none), PX6 = its price."""
    P = panels()
    days, cols = P["days"], P["cols"]
    fl = sorted(f for f in os.listdir(p("close")) if f.endswith(".parquet"))
    d = pd.concat([pd.read_parquet(p("close", f)) for f in fl], ignore_index=True)
    SZ = np.zeros(P["C"].shape, "float32")
    PX = np.full(P["C"].shape, np.nan)
    ii, jj = days.get_indexer(d.date), cols.get_indexer(d.ticker)
    ok = (ii >= 0) & (jj >= 0)
    SZ[ii[ok], jj[ok]] = d.sz6.values[ok]
    PX[ii[ok], jj[ok]] = d.px6.values[ok]
    return SZ, PX


# ------------------------------------------------------------------ quoted spread sample and spread model
def fetch_spread(per_year=200, seed=224):
    """Last NBBO quote at or before 15:55:00 ET and at or before 12:00:00 ET for random eligible issue-days
    (per_year per calendar year 2019-2026, half days excluded by the quote time). No returns involved."""
    fn = p("spread_sample.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    P = panels()
    days, cols, E = P["days"], P["cols"], P["ELIG0"]
    rng = np.random.default_rng(seed)
    jobs = []
    for y in range(2019, 2027):
        di = np.flatnonzero(days.year == y)
        ii, jj = np.nonzero(E[di] & ~np.isnan(P["C"][di]))
        k = rng.choice(len(ii), per_year, replace=False)
        jobs += [(di[ii[x]], jj[x]) for x in k]

    def one(job):
        i, j = job
        t, d = cols[j], days[i].strftime("%Y-%m-%d")
        out = dict(ticker=t, date=days[i], adv=float(P["ADV"][i, j]), px=float(P["PCL"][i, j]), vol=float(P["VOL"][i, j]))
        for hm, b in (("1555", "15:55:00"), ("1200", "12:00:00")):
            prm = dict(symbols=t, start=utc(f"{d} 09:30:00"), end=utc(f"{d} {b}"), limit=5, feed="sip", sort="desc", asof="-")
            try:
                q = (A.get("quotes", prm).get("quotes") or {}).get(t, [])
            except RuntimeError as e:
                print("quote err", t, d, str(e)[:100], flush=True)
                q = []
            q = [x for x in q if x["bp"] > 0 and x["ap"] > x["bp"]]
            out["hs" + hm] = (q[0]["ap"] - q[0]["bp"]) / (q[0]["ap"] + q[0]["bp"]) * 1e4 if q else np.nan
            out["bs" + hm] = q[0]["bs"] if q else np.nan
            out["as" + hm] = q[0]["as"] if q else np.nan
        return out
    with ThreadPoolExecutor(6) as ex:
        d = pd.DataFrame(list(ex.map(one, jobs)))
    d.to_parquet(fn, index=False)
    return d


def spread_model():
    """Quoted half-spread at 15:55 (bp) as a function of the lagged 20-day median dollar volume, the prior close and
    the 20-day volatility: log-linear least squares on the sample days of the choice period only (2019-2022), so the
    model that ranks names and prices exits uses no confirmation-period quotes. Prediction = exp(fit + s^2/2),
    capped at 500 bp. The 2023-2026 sample and core.half_spread_model are reported for comparison."""
    fn = p("spread_model.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    from core import half_spread_model
    d = fetch_spread()
    d = d[d.hs1555.notna() & (d.hs1555 > 0)].copy()
    d["vol"] = d.vol.fillna(0.01).clip(0.002, 0.15)
    X = lambda x: np.column_stack([np.ones(len(x)), np.log(x.adv.clip(lower=MIN_ADV)), np.log(x.px), np.log(x.vol)])
    fit = d[d.date <= CHOICE[1]]
    b, *_ = np.linalg.lstsq(X(fit), np.log(fit.hs1555.values), rcond=None)
    sd = float(np.std(np.log(fit.hs1555.values) - X(fit) @ b))
    d["model"] = np.minimum(np.exp(X(d) @ b + 0.5 * sd ** 2), 500.0)
    d["core"] = half_spread_model(d.adv.values, d.px.values, d.vol.values, "15:45")
    out = dict(coef=dict(const=float(b[0]), ladv=float(b[1]), lpx=float(b[2]), lvol=float(b[3])), resid_sd=sd, n_fit=int(len(fit)))
    for nm, sub in (("choice_2019_2022", d[d.date <= CHOICE[1]]), ("confirm_2023_2026", d[d.date > CHOICE[1]])):
        out[nm] = dict(n=int(len(sub)), quoted_mean=float(sub.hs1555.mean()), quoted_median=float(sub.hs1555.median()),
                       quoted_mean_capped500=float(sub.hs1555.clip(upper=500).mean()),
                       model_mean=float(sub.model.mean()), model_median=float(sub.model.median()),
                       core_model_mean=float(sub["core"].mean()), core_model_median=float(sub["core"].median()),
                       noon_quoted_mean=float(sub.hs1200.mean()), noon_quoted_median=float(sub.hs1200.median()),
                       bid_size_median=float(sub.bs1555.median()))
    json.dump(out, open(fn, "w"), indent=1)
    return out


def hs_panel(P):
    m = spread_model()
    c = m["coef"]
    adv = np.clip(np.nan_to_num(P["ADV"], nan=MIN_ADV), MIN_ADV, None)
    px = np.clip(np.nan_to_num(P["PCL"], nan=25.0), 1.0, None)
    vol = np.clip(np.nan_to_num(P["VOL"], nan=0.01), 0.002, 0.15)
    return np.minimum(np.exp(c["const"] + c["ladv"] * np.log(adv) + c["lpx"] * np.log(px) + c["lvol"] * np.log(vol)
                             + 0.5 * m["resid_sd"] ** 2), 500.0)


# ------------------------------------------------------------------ wide data set, scores, book
_W = None


def wide():
    """Panels plus: HS (modelled quoted half-spread, bp), SZ6/PX6 (closing cross), CRET (close-to-close return of the
    issuer's common stock on the day, NaN when unknown), PFF (return of PFF on the day), ELIG (ELIG0 on order days:
    2019-01-02 up to the sixth-last session, so every fill has its 5 sessions)."""
    global _W
    if _W is not None:
        return _W
    P = panels()
    W = dict(P)
    days, cols = P["days"], P["cols"]
    T, N = P["C"].shape
    W["HS"] = hs_panel(P)
    W["SZ6"], W["PX6"] = close_panel()
    c = pd.read_parquet(p("d1_common.parquet")).drop_duplicates(["date", "ticker"])
    c = c[c.date.isin(days)].pivot(index="date", columns="ticker", values="c").reindex(days)
    cr = c.ffill(limit=5).pct_change(fill_method=None)
    cm = common_map(universe())
    CRET = np.full((T, N), np.nan)
    for j, s_ in enumerate(cols):
        k = cm.get(s_)
        if k in cr.columns:
            CRET[:, j] = cr[k].values
    W["CRET"] = CRET
    W["PFF"] = cr["PFF"].values
    od = (days >= pd.Timestamp("2019-01-01")) & (np.arange(T) < T - HOLD - 1)
    W["ORDER_DAY"] = od
    W["ELIG"] = P["ELIG0"] & od[:, None]
    _W = W
    return W


def dips(W, x):
    """Day low strictly below the limit of the day (defined on every day with a reference, eligible or not)."""
    return W["L"] < limit_px(W["REF"], x) - 1e-9


_S = {}


def score(W, rule, x):
    """Ranking score of one rule from data of the days before D only (higher = bid first; -inf = no bid)."""
    key = (rule, x)
    if key in _S:
        return _S[key]
    T, N = W["C"].shape
    base = rule.replace("_ex", "")
    if base == "rand":
        sc = np.random.default_rng(224).random((T, N))
    elif base == "all":
        sc = np.zeros((T, N))
    elif base == "spread":
        sc = W["HS"].copy()
    elif base == "dipfreq":
        cnt = pd.DataFrame(dips(W, x).astype("float32")).rolling(120, min_periods=1).sum().shift(1).values
        hr = pd.DataFrame(W["HS"]).rank(axis=1, pct=True).values
        sc = np.nan_to_num(cnt) + 0.5 * hr                            # ties: the wider modelled spread
    else:
        raise ValueError(rule)
    if rule.endswith("_ex"):
        cprev = np.vstack([np.full((1, N), np.nan), W["CRET"][:-1]])
        recent = pd.DataFrame(dips(W, x).astype("float32")).rolling(5, min_periods=1).max().shift(1).values > 0
        sc = np.where((cprev < -0.05) | recent, -np.inf, sc)
    _S[key] = sc
    return sc


def exit_table(W, x, ex, shares):
    """For every issue-day as a fill day at limit L(x): gross return, exit cost (bp), sessions until the exit,
    flags. Fill price = the limit. Dividends with an ex-date after the fill day up to the exit day are income.
    close0/1/5: sale at the first close on or after the fill day + 0/1/5 sessions. lim5: limit sell at the
    reference (rounded up to a cent), filled on the first of the 5 sessions after the fill day whose high is
    strictly above it; otherwise the day-5 close.
    Closing sale cost: 1.3 + 0.1 x half-spread + 2.5 bp when the closing cross of the exit day printed at least the
    order size, else half-spread + 2.3 bp. Limit sale: 0.3 bp. Entry: 0.3 bp.
    No close on or after the target session (the issue stopped trading): valued at its last close when that is at
    least 90% of the median close of the 60 sessions before the fill day (a call or merger), else at zero."""
    T, N = W["C"].shape
    L = limit_px(W["REF"], x)
    k = {"close0": 0, "close1": 1, "close5": 5, "lim5": 5}[ex]
    px, of, dv = W[f"PX{k}"], W[f"OF{k}"].astype(int), W[f"DV{k}"]
    noexit = np.isnan(px)
    lastc = W["CF"][np.clip(W["LASTBAR"], 0, T - 1), np.arange(N)][None, :]
    val = np.where(lastc >= 0.9 * W["MED60"], lastc, 0.0)
    px = np.where(noexit, val, px)
    of = np.where(noexit, k, of)
    ei = np.minimum(np.arange(T)[:, None] + of, T - 1)
    ar = np.arange(N)[None, :]
    hs = W["HS"][ei, ar]
    auc = W["SZ6"][ei, ar] >= shares
    cost = np.where(auc & ~noexit, 1.3 + 0.1 * hs + 2.5, hs + 2.3) + FEE
    cost605 = np.where(auc & ~noexit, 1.3 + 0.1 * hs + 2.5, MKT605 * hs + 0.1) + FEE   # second column, see MKT605
    ret = (px + dv) / L - 1.0
    lim = np.zeros((T, N), bool)
    if ex == "lim5":
        lim = W["LIMK"] > 0
        ret = np.where(lim, (W["SELL"] + W["DVL"]) / L - 1.0, ret)
        cost = np.where(lim, 2 * FEE, cost)
        cost605 = np.where(lim, 2 * FEE, cost605)
        of = np.where(lim, W["LIMK"], of)
        noexit = noexit & ~lim
    return dict(L=L, ret=ret, cost=cost / 1e4, cost605=cost605 / 1e4, off=of, noexit=noexit, lim=lim, auc=auc & ~lim, hs=hs)


def run_book(W, x, rule, ex, book, a, b, seed=224):
    """One book over the order days in [a, b]. Each morning the book places day limit buys of `shares` at L in the
    highest-scored eligible issues it does not hold, as many as it has free slots (cap minus open positions;
    a position frees its slot for the session after its exit). Rule "all" bids in every eligible issue and, when
    more fills occur than free slots, keeps a random subset (the daily-bar test has no time of day): it needs
    buying power for every bid and is a reference, not an executable book.
    Returns (fills, bids): one row per fill; one row per bid with its filled flag."""
    sh, cap = BOOKS[book]["shares"], BOOKS[book]["cap"]
    days, cols = W["days"], W["cols"]
    sc = score(W, rule, x)
    E = exit_table(W, x, ex, sh)
    fill = dips(W, x) & W["ELIG"]
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(W["ORDER_DAY"] & (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b)))
    open_ = {}                                                       # column -> exit session index
    fi, fj, bi, bj, bf = [], [], [], [], []
    for i in idx:
        open_ = {j: e for j, e in open_.items() if e >= i}
        free = cap - len(open_)
        if free <= 0:
            continue
        el = W["ELIG"][i] & np.isfinite(sc[i])
        if open_:
            el = el.copy()
            el[list(open_)] = False
        cand = np.flatnonzero(el)
        if not len(cand):
            continue
        if rule == "all":
            got = cand[fill[i, cand]]
            if len(got) > free:
                got = rng.choice(got, free, replace=False)
            bids = cand
        else:
            if len(cand) > free:
                top = np.argpartition(-sc[i, cand], free - 1)[:free]
                bids = cand[top]
            else:
                bids = cand
            got = bids[fill[i, bids]]
        gs = set(got.tolist())
        bi += [i] * len(bids)
        bj += bids.tolist()
        bf += [j in gs for j in bids.tolist()]
        for j in got:
            open_[j] = i + int(E["off"][i, j])
            fi.append(i)
            fj.append(j)
    fi, fj = np.array(fi, int), np.array(fj, int)
    f = fill_frame(W, E, fi, fj, x, sh)
    bids = pd.DataFrame(dict(i=bi, j=bj, filled=bf))
    return f, bids


def fill_frame(W, E, fi, fj, x, sh):
    days, cols = W["days"], W["cols"]
    T = len(days)
    f = pd.DataFrame(dict(date=days[fi], ticker=cols[fj], i=fi, j=fj, ref=W["REF"][fi, fj], div=W["DIV"][fi, fj], L=E["L"][fi, fj],
                          open=W["O"][fi, fj], low=W["L"][fi, fj], close=W["C"][fi, fj], sell=W["SELL"][fi, fj],
                          ret=E["ret"][fi, fj], cost=E["cost"][fi, fj], cost605=E["cost605"][fi, fj], off=E["off"][fi, fj], no_exit=E["noexit"][fi, fj],
                          exit_limit=E["lim"][fi, fj], exit_cross=E["auc"][fi, fj], hs_exit=E["hs"][fi, fj],
                          adv=W["ADV"][fi, fj], pff=W["PFF"][fi], cret=W["CRET"][fi, fj], shares=sh))
    f["exit_date"] = days[np.minimum(fi + f.off.values, T - 1)] if len(f) else pd.NaT
    f["gap_fill"] = f.open < f.L - 1e-9
    f["net"] = f.ret - f.cost
    f["net605"] = f.ret - f.cost605
    # second fill price: the opening price when the open is already below the limit (a resting day order is in the opening
    # auction and is filled at the auction price); the pre-registered fill price is the limit
    f["fill_open"] = np.where(f.gap_fill, f.open, f.L)
    f["net_open"] = (1.0 + f.ret) * f.L / f.fill_open - 1.0 - f.cost
    f["usd"] = f.shares * f.L * f.net
    f["year"] = pd.to_datetime(f.date).dt.year
    return f


def cl_t(x, day):
    """Mean and t-statistic with standard errors clustered by day."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, day = x[ok], np.asarray(day)[ok]
    n = len(x)
    if n < 5:
        return (x.mean() if n else np.nan), np.nan
    m = x.mean()
    s = pd.Series(x - m).groupby(pd.Series(day).values).sum().values
    g = len(s)
    if g < 3:
        return m, np.nan
    se = np.sqrt((s ** 2).sum() * g / (g - 1)) / n
    return m, (m / se if se > 0 else np.nan)


def n_days(W, a, b):
    d = W["days"]
    return int((W["ORDER_DAY"] & (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))).sum())


def stats(f, ndays, col="net"):
    out = dict(fills=len(f), fills_wk=len(f) / (ndays / 5.0) if ndays else np.nan)
    if not len(f):
        return out
    m, t = cl_t(f[col].values, f.date.values)
    by = f.groupby("year")[col].mean()
    out.update(gross_pct=f.ret.mean() * 100, cost_bp=f.cost.mean() * 1e4, net_pct=m * 100, t=t, median_pct=f[col].median() * 100,
               win=(f[col] > 0).mean(), usd_yr=(f.shares * f.L * f[col]).sum() / (ndays / 252.0), worst_pct=f[col].min() * 100,
               pos_years=f"{int((by > 0).sum())}/{len(by)}", n_pos_years=int((by > 0).sum()), fill_days=f.date.nunique(),
               exit_limit=f.exit_limit.mean(), exit_cross=f.exit_cross.mean(), no_exit=int(f.no_exit.sum()),
               gap_fill=f.gap_fill.mean(), hold_sessions=f.off.mean())
    if col == "net":                                                  # second column: marketable exits at the Rule 605 cost
        m2, t2 = cl_t(f.net605.values, f.date.values)
        out.update(net605_pct=m2 * 100, t605=t2, usd_yr_605=(f.shares * f.L * f.net605).sum() / (ndays / 252.0))
        m3, t3 = cl_t(f.net_open.values, f.date.values)               # filled at the open when the open is below the limit
        out.update(net_open_pct=m3 * 100, t_open=t3, usd_yr_open=(f.shares * f.fill_open * f.net_open).sum() / (ndays / 252.0),
                   n_pos_years_open=int((f.groupby("year").net_open.mean() > 0).sum()))
    return out


# ------------------------------------------------------------------ choice period
def grid(W, a, b, books=("r100", "o20")):
    rows, keep = [], {}
    nd = n_days(W, a, b)
    for bk in books:
        for x in XS:
            for rule in RULES:
                for ex in EXITS:
                    f, bids = run_book(W, x, rule, ex, bk, a, b)
                    rows.append(dict(book=bk, X=x, rule=rule, exit=ex, executable=rule != "all", bids_day=len(bids) / nd,
                                     **stats(f, nd)))
                    keep[(bk, x, rule, ex)] = f
    return pd.DataFrame(rows), keep


def passes(r, years):
    """The tests of the pass rule that can be computed from daily bars."""
    return bool(r.get("net_pct", -1) > 0 and r.get("t", 0) > 2 and r.get("n_pos_years", 0) >= 0.75 * years
                and r.get("usd_yr", 0) >= 200)


def choose(g, book):
    """Among the executable settings of the book that pass the tests on the choice period, the highest t; if none
    passes, the highest mean net per fill among executable settings with at least one fill a week. (The first
    version of the fallback, the highest t among settings with at least 50 fills, picked the setting with the
    fewest fills, whose t was the least negative only because it was the noisiest; it was replaced before the
    freeze, with choice-period results only.)"""
    s = g[(g.book == book) & g.executable].copy()
    s["ok"] = [passes(r, 4) for _, r in s.iterrows()]
    if s.ok.any():
        return s[s.ok].sort_values("t", ascending=False).iloc[0], True
    return s[s.fills_wk >= 1].sort_values("net_pct", ascending=False).iloc[0], False


def controls(W, x, ex, a, b, label, books):
    """Base rate, filled against unfilled, PFF days, issuer-stock days, gap fills. books: {name: (fills, bids)}."""
    days = W["days"]
    pm = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
    nd = n_days(W, a, b)
    ii, jj = np.nonzero(W["ELIG"] & pm[:, None])
    E = exit_table(W, x, ex, 100)
    d = fill_frame(W, E, ii, jj, x, 100)
    d["traded"] = d.close.notna()
    d["filled"] = dips(W, x)[ii, jj]
    d["base5"] = (W["PX5"][ii, jj] + W["DV5"][ii, jj] + W["DIV"][ii, jj]) / W["PCL"][ii, jj] - 1.0   # prior close -> day-5 close
    d["fwd5"] = (W["PX5"][ii, jj] + W["DV5"][ii, jj]) / d.close - 1.0                                # day close -> day-5 close
    d["fwd1"] = (W["PX1"][ii, jj] + W["DV1"][ii, jj]) / d.close - 1.0
    rows = []

    def add(item, n, **k):
        rows.append(dict(period=label, item=item, n=int(n), **k))

    def mt(item, sub, col, scale=100.0):
        m, t = cl_t(sub[col].values, sub.date.values)
        add(item, sub[col].notna().sum(), pct=m * scale, t=t)
    add("eligible issue-days", len(d), value=len(d) / nd)
    add("share of eligible issue-days with a trade", len(d), value=d.traded.mean())
    add(f"X={x}: share of eligible issue-days with the low below the limit (fill rate)", len(d), value=d.filled.mean())
    add(f"X={x}: of those, share with the open already below the limit", int(d.filled.sum()), value=d.gap_fill[d.filled].mean())
    mt("all eligible issue-days: prior close to day-5 close with dividends, gross", d, "base5")
    fl = d[d.filled]
    mt(f"X={x}: every eligible fill, exit {ex}: gross from the limit", fl, "ret")
    mt(f"X={x}: every eligible fill, exit {ex}: net", fl, "net")
    for e2 in EXITS:
        E2 = exit_table(W, x, e2, 100)
        r2 = pd.DataFrame(dict(date=fl.date.values, r=E2["ret"][fl.i.values, fl.j.values], n=(E2["ret"] - E2["cost"])[fl.i.values, fl.j.values]))
        mt(f"X={x}: every eligible fill, exit {e2}: gross from the limit", r2, "r")
        mt(f"X={x}: every eligible fill, exit {e2}: net", r2, "n")
    tr = d[d.traded]
    mt("filled issue-days: day close to day-5 close, gross", tr[tr.filled], "fwd5")
    mt("unfilled issue-days (traded): day close to day-5 close, gross", tr[~tr.filled], "fwd5")
    dm = tr[~tr.filled].groupby("date").fwd5.mean()
    tf = tr[tr.filled].assign(ex5=lambda z: z.fwd5 - dm.reindex(z.date).values)
    mt("filled minus the same day's unfilled mean: day close to day-5 close", tf, "ex5")
    mt("filled issue-days: day close to next close, gross", tr[tr.filled], "fwd1")
    mt("unfilled issue-days (traded): day close to next close, gross", tr[~tr.filled], "fwd1")
    mt("filled issue-days: limit to the fill-day close, gross", fl.assign(c0=fl.close / fl.L - 1.0), "c0")
    sets = {"every eligible fill": fl}
    for nm, (f, bids) in books.items():
        sets[f"book {nm} fills"] = f
        if len(bids):
            bi, bj = bids.i.values, bids.j.values
            ub = pd.DataFrame(dict(date=days[bi], filled=bids.filled.values,
                                   fwd5=(W["PX5"][bi, bj] + W["DV5"][bi, bj]) / W["C"][bi, bj] - 1.0,
                                   base5=(W["PX5"][bi, bj] + W["DV5"][bi, bj] + W["DIV"][bi, bj]) / W["PCL"][bi, bj] - 1.0))
            add(f"book {nm}: bids a day", len(ub), value=len(ub) / nd)
            add(f"book {nm}: share of bids filled", len(ub), value=ub.filled.mean())
            mt(f"book {nm}: filled bids, prior close to day-5 close, gross", ub[ub.filled], "base5")
            mt(f"book {nm}: unfilled bids, prior close to day-5 close, gross", ub[~ub.filled], "base5")
            mt(f"book {nm}: filled bids, day close to day-5 close, gross", ub[ub.filled], "fwd5")
            mt(f"book {nm}: unfilled bids (traded), day close to day-5 close, gross", ub[~ub.filled], "fwd5")
    for nm, f in sets.items():
        if not len(f):
            continue
        for lab, m in (("PFF fell more than 1% that day", f.pff < -0.01), ("other days", ~(f.pff < -0.01))):
            mt(f"{nm}, {lab}: net", f[m], "net")
        for lab, m in (("issuer stock fell more than 5% that day", f.cret < -0.05), ("issuer stock did not", f.cret >= -0.05),
                       ("issuer stock unknown", f.cret.isna())):
            mt(f"{nm}, {lab}: net", f[m], "net")
        for lab, m in (("open below the limit", f.gap_fill), ("open at or above the limit", ~f.gap_fill)):
            mt(f"{nm}, {lab}: net", f[m], "net")
        for lab, m in (("exit at the sell limit", f.exit_limit), ("exit at a close", ~f.exit_limit)):
            mt(f"{nm}, {lab}: net", f[m], "net")
        mt(f"{nm}, ex-dividend day fills: net", f[f["div"] > 0], "net")
    return pd.DataFrame(rows)


def universe_report():
    """results/study224_universe_check.csv: 30 random selected and 30 random rejected candidates, 30 rejected names
    that contain a preferred or note word, and the number of issues per year."""
    u = universe()
    P = panels()
    days, cols = P["days"], P["cols"]
    has = ~np.isnan(P["C"])
    u["has_bars"] = u.symbol.isin(cols)
    nm = u.name.fillna("")
    near = ~u.sel & nm.str.contains(r"Preferred|Preference|\bPfd\b|\bNotes?\b|Debenture", regex=True, flags=re.I)
    parts = [u[u.sel].sample(30, random_state=224).assign(group="selected (random 30)"),
             u[~u.sel].sample(30, random_state=224).assign(group="rejected (random 30)"),
             u[near].sample(30, random_state=224).assign(group="rejected, name has a preferred or note word (random 30)")]
    rows = pd.concat(parts)[["group", "symbol", "name", "exchange", "source", "kind", "has_bars"]]
    cnt = pd.DataFrame([dict(group="count", symbol=str(y), name=f"issues with a bar in the year: {int(has[days.year == y].any(0).sum())}; "
                                  f"eligible issues a day (mean): {P['ELIG0'][days.year == y].sum(1).mean():.0f}") for y in range(2018, 2027)])
    pd.concat([rows, cnt]).to_csv(os.path.join(RES, "study224_universe_check.csv"), index=False)
    return rows, cnt


FACTS = dict(
    order_protection=[
        "17 CFR 242.611(a)(1): trading centers must have policies reasonably designed to prevent trade-throughs of protected "
        "quotations in NMS stocks; 242.600(b)(105): a trade-through is a purchase or sale during regular trading hours at a price "
        "lower than a protected bid or higher than a protected offer (law.cornell.edu/cfr/text/17/242.611, /242.600).",
        "242.600(b)(81): a protected bid is an automated quotation that is the best bid of an exchange (top of book only); "
        "242.600(b)(16): a bid is for one or more round lots. SEC staff FAQ on Rules 610/611, question 7.03: the rules do not "
        "apply to odd-lot orders or the odd-lot portions of mixed-lot orders (sec.gov/divisions/marketreg/nmsfaq610-11.htm).",
        "242.600(b)(93) after Release 34-101070 (2024): round lot = 100 shares when the average closing price is $250.00 or "
        "less, 40 shares to $1,000, 10 shares to $10,000, 1 share above; applied since November 2025. A $25 issue: 100 shares.",
        "Exceptions 242.611(b): (3) single-priced opening, reopening and closing transactions; (5)/(6) intermarket sweep orders "
        "(the sweep must also be routed to the full displayed size of better-priced protected quotations, top of book only); "
        "(7) trades not priced from the quote at execution (average price, derivatively priced); (2) not regular way; (8) a "
        "quote displayed within the last second; (9) stopped orders; (1) system failure; (4) crossed market.",
        "242.604(a): a specialist or OTC market maker must immediately display a customer limit order that improves its quote; "
        "242.604(b)(3) exempts an odd-lot order, (b)(5) an order sent on to an exchange (law.cornell.edu/cfr/text/17/242.604).",
        "Rule 611 and the protected-quotation definitions were rescinded by the SEC on 2026-12-18 (Release 34-107265), "
        "effective about 2027-06-21 (180 days after publication), per sidley.com insights 2026/12; not read in the Federal "
        "Register by this study. From that date no trade-through protection applies to any order.",
    ],
    alpaca=[
        "Asset list (saved file), selected active issues: see alpaca_asset_flags (all tradable; about a third are flagged "
        "fractionable, so 'not fractionable' does not hold for all). Symbol format ECC.PRD for NYSE-listed series "
        "(alpaca.markets/support/what-is-the-difference-between-cqs-and-cms-symbol-format), five letters (AGNCO) on Nasdaq; "
        "the data API returns bars, trades and quotes for both. No order was sent in this study.",
        "docs.alpaca.markets/us/docs/orders-at-alpaca: limit orders with time in force day are accepted; orders are routed "
        "to market makers, not necessarily to an exchange; 'Protection implies that you should not see the stock trade "
        "better than your limit without you receiving an execution'; open buy orders reduce buying power.",
    ],
    uncertain=[
        "Whether the market maker that receives a resting 100-share bid displays it on an exchange (then it is protected "
        "only while it is that exchange's best bid; a sweep may trade through deeper levels in the same instant).",
        "Odd-lot orders (20 shares): no display duty, no protection; a print below the limit does not imply a fill.",
        "Prints from opening and closing auctions, late or out-of-sequence reports, derivatively priced, average-price, "
        "contingent and intermarket-sweep prints do not prove that a resting bid elsewhere was reachable.",
    ])


def asset_flags():
    u = universe()
    a = u[u.sel & (u.source == "asset list, active")]
    return dict(selected_active=int(len(a)), tradable=int(a.tradable.sum()), fractionable=int(a.fractionable.sum()),
                nyse_suffix_symbols=int(a.symbol.str.contains(".PR", regex=False).sum()),
                other_symbols=int((~a.symbol.str.contains(".PR", regex=False)).sum()))


def run_choice():
    W = wide()
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 400)
    g, keep = grid(W, *CHOICE)
    g.to_csv(os.path.join(RES, "study224_choice.csv"), index=False, float_format="%.4f")
    cols = ["book", "X", "rule", "exit", "bids_day", "fills", "fills_wk", "gross_pct", "cost_bp", "net_pct", "t", "win", "usd_yr",
            "worst_pct", "pos_years", "exit_limit", "no_exit", "gap_fill"]
    print(g[cols].round(2).to_string(index=False))
    sel = {}
    for key, bk in (("primary", "r100"), ("variant", "o20")):
        best, ok = choose(g, bk)
        sel[key] = (best, ok)
        print(f"\n{key} ({bk}): X={best.X} rule={best.rule} exit={best.exit} passes the choice-period tests: {ok}")
    b0 = sel["primary"][0]
    books = {}
    for key in ("primary", "variant"):
        b_ = sel[key][0]
        books[f"{key} {b_.book} X={b_.X} {b_.rule} {b_.exit}"] = run_book(W, b_.X, b_.rule, b_.exit, b_.book, *CHOICE)
    c = controls(W, b0.X, b0.exit, *CHOICE, "choice 2019-01..2022-12", books)
    c.to_csv(p("controls_choice.csv"), index=False)
    print(c.round(3).to_string(index=False))
    by = []
    for nm, (f, _) in books.items():
        for y, s_ in f.groupby("year"):
            by.append(dict(period="choice", book=nm, year=y, **stats(s_, n_days(W, f"{y}-01-01", f"{y}-12-31"))))
    by = pd.DataFrame(by)
    by.to_csv(p("by_year_choice.csv"), index=False)
    print(by[["book", "year", "fills", "fills_wk", "net_pct", "t", "win", "usd_yr", "worst_pct"]].round(2).to_string(index=False))
    _, cnt = universe_report()
    fz = os.path.join(RES, "study224_frozen.json")
    if os.path.exists(fz):
        print("frozen file exists; not rewritten")
        return
    clean = lambda r: {k: (None if isinstance(v, float) and not np.isfinite(v) else (v.item() if hasattr(v, "item") else v))
                       for k, v in r.items()}
    n_pass = int(sum(passes(r, 4) for _, r in g[g.executable].iterrows()))
    json.dump(dict(
        study=224, frozen_utc=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
        choice_period=list(CHOICE), confirmation_period=list(CONFIRM),
        grid=dict(X=XS, rules=RULES, exits=EXITS, books=BOOKS, settings=int(len(g)), executable_settings=int(g.executable.sum()),
                  executable_settings_passing_choice_tests=n_pass,
                  choice="per book: among executable settings that pass the four-year tests, the highest t; if none "
                         "passes, the highest mean net per fill among executable settings with at least one fill a week"),
        primary=dict(book="r100", shares=100, max_positions=4, X=float(b0.X), rule=b0.rule, exit=b0.exit,
                     passes_choice_period_tests=bool(sel["primary"][1]), choice_row=clean(b0)),
        variant=dict(book="o20", shares=20, max_positions=20, X=float(sel["variant"][0].X), rule=sel["variant"][0].rule,
                     exit=sel["variant"][0].exit, passes_choice_period_tests=bool(sel["variant"][1]),
                     choice_row=clean(sel["variant"][0]),
                     note="20-share orders are odd lots: not displayed by rule, not protected; information only"),
        universe=dict(rule="see universe() in src/study224_preferred_bids.py", selected=int(universe().sel.sum()),
                      with_bars=int(W["C"].shape[1]), prior_close=[MIN_PX, MAX_PX], adv20_median_min=MIN_ADV,
                      per_year=cnt.name.tolist()),
        order=dict(limit="(last raw close of the 5 sessions before the day, less a cash dividend with ex-date on the day) "
                         "x (1 - X), rounded down to a cent",
                   bids="each morning as many day limit buys as free slots, in the highest-scored eligible issues not held",
                   fill="daily SIP bar low strictly below the limit (bar lows exclude odd-lot prints); fill price = the limit",
                   exit="see exit_table(); no exit on the fill day for lim5",
                   no_exit="issue stops trading: last close if at least 90% of the 60-session median before the fill, else zero"),
        cost=dict(entry_bp=FEE, limit_exit_bp=FEE,
                  closing_sale_bp="1.3 + 0.1 x half-spread + 2.5 when the closing cross of the exit day printed at least the "
                                  "order size, else half-spread + 2.3; plus 0.3",
                  half_spread="log-linear model fitted on 15:55 NBBO quotes of random eligible issue-days 2019-2022",
                  spread_model=spread_model()),
        pass_rule=dict(period="order days 2023-01-03..2026-12-22, primary book, scored once",
                       tests=["mean net per fill > 0 with t > 2 (standard errors clustered by fill day), model costs",
                              "mean net per fill positive in at least 3 of 2023, 2024, 2025, 2026",
                              "at least $200 a year on the $10,000 book",
                              "mean net per fill > 0 among the fills whose trade records show at least 100 shares printed "
                              "strictly below the limit between 09:30 and 16:00 ET in prints of at least 100 shares with no "
                              "exempt or late condition and no intermarket-sweep flag"],
                       protected_print_conditions="allowed: regular (' ', '@'), E, Y, S and on tape C B; excluded: odd lots "
                                                  "(I or under 100 shares), F, O 5 6 X Q M 9, 4 7 V 8, W and tape A/B B, "
                                                  "C N R, L Z P G T U, H K 1 A D",
                       verdict="Pass: all four. Caveat: the first three hold and the fourth fails, or the primary fails "
                               "and the variant meets the first three. Reject: otherwise."),
        reported_beside_the_tests=[
            "net with marketable closing sales at 0.49 x half-spread + 0.1 bp (study 222, Alpaca Rule 605 files)",
            "net with the fill at the opening price when the open is below the limit",
            "net with measured 15:55 quotes of the exit day",
            "fills with at least 5 times the order size printed below the limit (protected prints; prints of any class)",
            "fills with at least the order size in protected prints on an exchange (venue not D)",
            "fills without an exit at a total loss and at the fill-day close"],
        alpaca_asset_flags=asset_flags(),
        facts=FACTS),
        open(fz, "w"), indent=1)
    print("written", fz)


# ------------------------------------------------------------------ trade records of the frozen book's fills
COND_AUCTION = set("O56XQM9")
COND_EXEMPT = set("47V8CNRLZPGTUHK1AD")            # benchmark and contingent, not regular way, late, extended hours, other
COND_OK = set(" @EYSIF")                            # regular; I (odd lot) and F (sweep) are classed separately


def _trades(t, d):
    """Every SIP trade of ticker t (as traded) on day d, 09:30:00-16:00:10 ET; cached."""
    fn = p("trades", f"{t}_{d}.parquet")
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    prm = dict(symbols=t, start=utc(f"{d} 09:30:00"), end=utc(f"{d} 16:00:10"), limit=10000, feed="sip", asof="-")
    rows = []
    while True:
        j = A.get("trades", prm)
        rows.extend((x["t"], x["p"], x["s"], x["x"], "".join(x.get("c", [])), x.get("z", "")) for x in (j.get("trades") or {}).get(t, []))
        if not j.get("next_page_token"):
            break
        prm["page_token"] = j["next_page_token"]
    tr = pd.DataFrame(rows, columns=["t", "p", "s", "x", "c", "z"])
    tr.to_parquet(fn, index=False)
    return tr


def classify(tr):
    """Class of each print: auction (opening, reopening, closing, cross, official open/close), exempt (derivatively
    priced, contingent, average price, cash/next day/seller, late or out of sequence, extended hours, price
    variation, stopped), odd (odd-lot flag or under 100 shares), iso (intermarket sweep, 100 shares or more),
    prot (regular print of 100 shares or more: subject to trade-through protection)."""
    out = []
    for c, sz, z in zip(tr.c.values, tr.s.values, tr.z.values):
        cs = set(c)
        avg = ("W" in cs) or ("B" in cs and z != "C")
        if cs & COND_AUCTION:
            out.append("auction")
        elif (cs & COND_EXEMPT) or avg or not cs <= (COND_OK | {"B"}):
            out.append("exempt")
        elif "I" in cs or sz < 100:
            out.append("odd")
        elif "F" in cs:
            out.append("iso")
        else:
            out.append("prot")
    return np.array(out, dtype=object)


CLASSES = ("prot", "iso", "odd", "auction", "exempt")


def trade_check(f, workers=6):
    """Adds to each fill: volume and number of prints strictly below the limit by class (09:30-16:00 ET; official
    open/close and corrected-close records are not trades and are left out), time, size, venue and condition of the
    first such print, the venues of the protected prints, and whether a regular or sweep print of 100 shares or
    more above the sell limit came after the first print below the limit on the fill day."""
    def one(r):
        d = pd.Timestamp(r.date).strftime("%Y-%m-%d")
        try:
            tr = _trades(r.ticker, d)
        except RuntimeError as e:
            print("trade err", r.ticker, d, str(e)[:100], flush=True)
            return dict(tr_ok=False)
        out = dict(tr_ok=True, tr_n=len(tr))
        if not len(tr):
            return out
        ts = pd.to_datetime(tr.t, utc=True, format="ISO8601").dt.tz_convert("America/New_York")
        hms = ts.dt.strftime("%H:%M:%S").values
        rth = (hms >= "09:30:00") & (hms < "16:00:00")
        cl = classify(tr)
        cl = np.where(rth | (cl == "auction"), cl, "exempt")         # after 16:00 only the closing prints keep their class
        below = (tr.p.values < r.L - 1e-9) & (tr.s.values > 0) & ~tr.c.str.contains("[MQ9]").values
        for k in CLASSES:
            m = below & (cl == k)
            out[f"vol_{k}"] = float(tr.s.values[m].sum())
            out[f"n_{k}"] = int(m.sum())
        b = np.flatnonzero(below)
        if len(b):
            k0 = b[0]
            out.update(first_time=hms[k0], first_class=cl[k0], first_size=int(tr.s.values[k0]),
                       first_venue=tr.x.values[k0], first_cond=tr.c.values[k0].strip(), first_px=float(tr.p.values[k0]),
                       min_px=float(tr.p.values[b].min()))
            later = (np.arange(len(tr)) > k0) & np.isin(cl, ["prot", "iso"]) & (tr.p.values > r.sell + 1e-9)
            out["same_day_above_sell"] = bool(later.any())
            out["secs_below"] = float((ts.iloc[b[-1]] - ts.iloc[k0]).total_seconds())
        bp = np.flatnonzero(below & (cl == "prot"))
        out["vol_prot_exch"] = float(tr.s.values[bp][tr.x.values[bp] != "D"].sum())      # on an exchange, not a trade reporting facility
        if len(bp):
            out["prot_first_time"] = hms[bp[0]]
            vc = pd.Series(tr.s.values[bp]).groupby(tr.x.values[bp]).sum().sort_values(ascending=False)
            out["prot_venues"] = " ".join(f"{k}:{int(v)}" for k, v in vc.items())
            out["prot_max_print"] = int(tr.s.values[bp].max())
        return out
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, [r for r in f.itertuples(index=False)]))
    t = pd.DataFrame(res, index=f.index)
    for k in CLASSES:
        for pre in ("vol_", "n_"):
            if pre + k not in t:
                t[pre + k] = 0.0
            t[pre + k] = t[pre + k].fillna(0.0)
    for k in ("vol_prot_exch", "first_time", "first_class", "first_venue", "first_cond", "prot_first_time", "prot_venues", "same_day_above_sell",
              "secs_below", "first_size", "first_px", "min_px", "prot_max_print", "tr_ok", "tr_n"):
        if k not in t:
            t[k] = np.nan
    f = pd.concat([f, t], axis=1)
    f["vol_all"] = f[[f"vol_{k}" for k in CLASSES]].sum(axis=1)
    f["protected"] = f.vol_prot >= f.shares                          # the fourth test
    f["protected_or_iso"] = (f.vol_prot + f.vol_iso) >= f.shares
    f["vol_prot_exch"] = f.vol_prot_exch.fillna(0.0)
    f["protected_exch"] = f.vol_prot_exch >= f.shares               # protected prints on an exchange only (venue not D)
    f["protected_5x"] = f.vol_prot >= 5 * f.shares                   # asked for after study 222: the most defensible subset
    f["all_5x"] = f.vol_all >= 5 * f.shares
    f["any_print"] = f.vol_all > 0
    return f


def exit_quotes(f, workers=6):
    """Measured cost for exits at a close: last NBBO quote at or before 15:55 ET of the exit day. cost_meas uses the
    measured half-spread in place of the model (same formula); the model value is kept when no quote exists."""
    fn = p("exit_quotes.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "exit_date", "hs_meas"])
    have["exit_date"] = pd.to_datetime(have.exit_date)
    need = f[~f.exit_limit & ~f.no_exit][["ticker", "exit_date"]].drop_duplicates()
    need = need.merge(have[["ticker", "exit_date"]], how="left", indicator=True)
    need = need[need._merge == "left_only"]

    def one(r):
        d = pd.Timestamp(r.exit_date).strftime("%Y-%m-%d")
        prm = dict(symbols=r.ticker, start=utc(f"{d} 09:30:00"), end=utc(f"{d} 15:55:00"), limit=5, feed="sip", sort="desc", asof="-")
        try:
            q = (A.get("quotes", prm).get("quotes") or {}).get(r.ticker, [])
        except RuntimeError:
            q = []
        q = [x for x in q if x["bp"] > 0 and x["ap"] > x["bp"]]
        return dict(ticker=r.ticker, exit_date=r.exit_date, hs_meas=(q[0]["ap"] - q[0]["bp"]) / (q[0]["ap"] + q[0]["bp"]) * 1e4 if q else np.nan)
    if len(need):
        with ThreadPoolExecutor(workers) as ex:
            new = pd.DataFrame(list(ex.map(one, [r for r in need.itertuples(index=False)])))
        have = pd.concat([have, new], ignore_index=True)
        have.to_parquet(fn, index=False)
    f = f.merge(have, on=["ticker", "exit_date"], how="left")
    hs = f.hs_meas.fillna(f.hs_exit)
    f["cost_meas"] = np.where(f.exit_limit, f.cost, (np.where(f.exit_cross, 3.8 + 0.1 * hs, hs + 2.3) + FEE) / 1e4)
    f["net_meas"] = f.ret - f.cost_meas
    return f


def frozen():
    fz = os.path.join(RES, "study224_frozen.json")
    st = subprocess.run(["git", "-C", A.ROOT, "status", "--porcelain", "--", fz], capture_output=True, text=True).stdout
    lg = subprocess.run(["git", "-C", A.ROOT, "log", "--oneline", "--", fz], capture_output=True, text=True).stdout
    if st.strip() or not lg.strip():
        raise SystemExit("results/study224_frozen.json must be committed before the confirmation is scored")
    return json.load(open(fz))


def run_confirm():
    Z = frozen()
    W = wide()
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 400)
    nd = n_days(W, *CONFIRM)
    rows, by, fills, books = [], [], [], {}
    for key in ("primary", "variant"):
        z = Z[key]
        f, bids = run_book(W, z["X"], z["rule"], z["exit"], z["book"], *CONFIRM)
        f = exit_quotes(trade_check(f))
        f.insert(0, "book", key)
        nm = f"{key} {z['book']} X={z['X']} {z['rule']} {z['exit']}"
        books[nm] = (f, bids)
        fills.append(f)
        rows.append(dict(book=nm, set="all fills, model costs (tests 1-3)", bids_day=len(bids) / nd, **stats(f, nd)))
        rows.append(dict(book=nm, set="all fills, measured exit-day quotes", **stats(f, nd, "net_meas")))
        rows.append(dict(book=nm, set="fills with at least the order size in protected prints below the limit (test 4)",
                         **stats(f[f.protected], nd)))
        rows.append(dict(book=nm, set="fills with at least the order size in protected or sweep prints below the limit",
                         **stats(f[f.protected_or_iso], nd)))
        rows.append(dict(book=nm, set="fills with at least the order size in protected prints on an exchange below the limit",
                         **stats(f[f.protected_exch], nd)))
        rows.append(dict(book=nm, set="fills with at least 5 times the order size in protected prints below the limit",
                         **stats(f[f.protected_5x], nd)))
        rows.append(dict(book=nm, set="fills with at least 5 times the order size in prints of any class below the limit",
                         **stats(f[f.all_5x], nd)))
        rows.append(dict(book=nm, set="fills without the order size in protected prints below the limit", **stats(f[~f.protected], nd)))
        rows.append(dict(book=nm, set="fills without any print below the limit in the trade records", **stats(f[~f.any_print], nd)))
        g = f.assign(net0=np.where(f.no_exit, -1.0 - f.cost, f.net))
        rows.append(dict(book=nm, set="all fills, every fill without an exit as a total loss", **stats(g, nd, "net0")))
        g = f.assign(net1=np.where(f.no_exit, f.close / f.L - 1.0 - f.cost, f.net))
        rows.append(dict(book=nm, set="all fills, every fill without an exit valued at the fill-day close", **stats(g, nd, "net1")))
        g = f.assign(netx=f.ret - (f.cost + np.where(f.exit_cross, 0.9 * f.hs_exit / 1e4, 0.0)))
        rows.append(dict(book=nm, set="all fills, every closing sale at the full modelled half-spread", **stats(g, nd, "netx")))
        for y, s_ in f.groupby("year"):
            ny = n_days(W, f"{y}-01-01", f"{y}-12-31")
            by.append(dict(period="confirmation", book=nm, year=y, **stats(s_, ny)))
            by.append(dict(period="confirmation, protected prints only", book=nm, year=y, **stats(s_[s_.protected], ny)))
    res = pd.DataFrame(rows)
    fa = pd.concat(fills, ignore_index=True)
    tc = []
    for nm, (f, _) in books.items():
        n = len(f)
        if not n:
            continue
        ft = f.first_time.astype("object")
        tc.append(dict(book=nm, fills=n, trades_fetched=f.tr_ok.fillna(False).astype(bool).mean(), protected=f.protected.mean(),
                       protected_or_iso=f.protected_or_iso.mean(), protected_5x=f.protected_5x.mean(), all_5x=f.all_5x.mean(),
                       protected_exch=f.protected_exch.mean(), share_of_prot_volume_off_exchange=1 - f.vol_prot_exch.sum() / max(f.vol_prot.sum(), 1),
                       only_sweep=(~f.protected & f.protected_or_iso).mean(),
                       only_odd_lot=(~f.protected_or_iso & (f.vol_odd > 0) & (f.vol_auction + f.vol_exempt == 0)).mean(),
                       auction_involved=(~f.protected_or_iso & (f.vol_auction > 0)).mean(),
                       exempt_only=(~f.protected_or_iso & (f.vol_auction == 0) & (f.vol_odd == 0) & (f.vol_exempt > 0)).mean(),
                       no_print=(~f.any_print).mean(), median_vol_prot=f.vol_prot.median(), median_vol_all_below=f.vol_all.median(),
                       share_of_below_volume_prot=f.vol_prot.sum() / max(f.vol_all.sum(), 1), share_iso=f.vol_iso.sum() / max(f.vol_all.sum(), 1),
                       share_odd=f.vol_odd.sum() / max(f.vol_all.sum(), 1), share_auction=f.vol_auction.sum() / max(f.vol_all.sum(), 1),
                       share_exempt=f.vol_exempt.sum() / max(f.vol_all.sum(), 1),
                       first_print_before_0935=(ft.notna() & (ft.fillna("99") < "09:35:00")).mean(),
                       first_print_after_1550=(ft.notna() & (ft.fillna("00") >= "15:50:00")).mean(),
                       first_class=json.dumps(f.first_class.value_counts().to_dict()),
                       first_venue=json.dumps(f.first_venue.value_counts().head(8).to_dict()),
                       first_cond=json.dumps(f.first_cond.value_counts().head(8).to_dict()),
                       median_first_size=f.first_size.median(),
                       same_day_above_sell=f.same_day_above_sell.fillna(False).astype(bool).mean(),
                       median_secs_between_first_and_last_print_below=f.secs_below.median()))
    tc = pd.DataFrame(tc)
    tc.to_csv(os.path.join(RES, "study224_trade_check.csv"), index=False, float_format="%.4f")
    res.to_csv(os.path.join(RES, "study224_confirm.csv"), index=False, float_format="%.4f")
    byc = pd.read_csv(p("by_year_choice.csv"))
    pd.concat([byc, pd.DataFrame(by)], ignore_index=True).to_csv(os.path.join(RES, "study224_by_year.csv"), index=False, float_format="%.4f")
    fa.drop(columns=["i", "j"]).to_csv(os.path.join(RES, "study224_fills.csv"), index=False, float_format="%.6f")
    z0 = Z["primary"]
    c2 = controls(W, z0["X"], z0["exit"], *CONFIRM, "confirmation 2023-01..2026-12", books)
    pd.concat([pd.read_csv(p("controls_choice.csv")), c2], ignore_index=True).to_csv(
        os.path.join(RES, "study224_controls.csv"), index=False, float_format="%.4f")
    g, _ = grid(W, *CONFIRM)                                          # every setting on the confirmation period: context only
    g.to_csv(os.path.join(RES, "study224_confirm_all_settings.csv"), index=False, float_format="%.4f")

    def tests(nm):
        r = res[(res.book == nm) & res.set.str.startswith("all fills, model costs")].iloc[0]
        r4 = res[(res.book == nm) & res.set.str.contains("test 4")].iloc[0]
        return dict(t1=bool(r.get("net_pct", -1) > 0 and r.get("t", 0) > 2), t2=bool(r.get("n_pos_years", 0) >= 3),
                    t3=bool(r.get("usd_yr", 0) >= 200), t4=bool(r4.get("fills", 0) > 0 and r4.get("net_pct", -1) > 0))
    names = list(books)
    tp, tv = tests(names[0]), tests(names[1])
    if all(tp.values()):
        verdict = "Pass"
    elif (tp["t1"] and tp["t2"] and tp["t3"]) or (tv["t1"] and tv["t2"] and tv["t3"]):
        verdict = "Caveat"
    else:
        verdict = "Reject"
    json.dump(dict(verdict=verdict, primary=tp, variant=tv), open(os.path.join(RES, "study224_verdict.json"), "w"), indent=1)
    show = ["book", "set", "fills", "fills_wk", "gross_pct", "cost_bp", "net_pct", "t", "net605_pct", "t605", "median_pct", "win", "usd_yr",
            "usd_yr_605", "worst_pct", "pos_years", "exit_limit", "no_exit", "gap_fill"]
    print(res[show].round(2).to_string(index=False))
    print(pd.DataFrame(by)[["period", "book", "year", "fills", "net_pct", "t", "win", "usd_yr", "worst_pct"]].round(2).to_string(index=False))
    print(tc.T.to_string())
    print(c2.round(3).to_string(index=False))
    print("tests primary", tp, "variant", tv)
    print("VERDICT", verdict)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "universe":
        u = universe()
        print(u.sel.sum(), u[u.sel].groupby(["source", "kind"]).size())
    elif cmd == "daily":
        fetch_daily()
    elif cmd == "panels":
        P = panels()
        print(P["C"].shape, "eligible a day", P["ELIG0"].sum(1)[150:].mean())
    elif cmd == "close":
        fetch_close()
    elif cmd == "spread":
        print(json.dumps(spread_model(), indent=1))
    elif cmd == "choice":
        run_choice()
    elif cmd == "confirm":
        run_confirm()
