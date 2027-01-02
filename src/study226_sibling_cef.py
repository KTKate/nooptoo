"""Study 226: closed-end funds at an unusually wide discount relative to their sibling funds.

Question:
  Closed-end funds of one sponsor with the same mandate ("siblings": several Nuveen national municipal funds, PIMCO
  multi-sector income funds, Eaton Vance option-income funds) hold similar assets, but their discounts to net asset
  value (NAV) move apart. Does a long-only rule that holds, within each sibling group, the fund whose discount is
  unusually wide relative to its siblings, and sells when the gap closes, beat holding the other funds of the group
  equally weighted, after costs, on a $10,000 Alpaca account?
Data:
  Funds: results/study212_universe.csv (SEC lists of registered closed-end funds 2015-2026, dead funds kept) and
    study 212's price panel (Alpaca daily SIP bars from 2016-01-04, adjustment="all" = total return for returns,
    "raw" closes for discounts; study 212's ticker-reuse guards). Bars are fetched again into data/local/sib226/.
  NAV: Yahoo chart API, daily, symbol X<ticker>X (four-letter tickers: one letter dropped, every variant tried;
    funds that still trade and have no such symbol: Yahoo's symbol search by fund name), 2015-01-02 onward, one
    request a second. A symbol is accepted when Yahoo's fund name matches one of the fund's SEC
    names and the median |ln(price / NAV)| is below 0.7 (`navmap` prints and stores the decisions). Yahoo serves NO
    history for a fund that no longer trades (HTTP 404), so every fund merged or liquidated before 2027-01 is missing
    for its whole life: the sample is survivors only. `coverage` counts this by year.
    Cleaning: non-positive values and one-day spikes (a move above 8% that reverses the next day) are removed; a NAV
    that has not changed for 10 trading days is treated as a stale feed (no discount on those days).
    Second source: NAV per share printed in the fund's own Form N-CSR / N-CSRS on sec.gov (financial highlights),
    for a random sample of funds and up to three report dates each (`navcheck`).
  Distributions: Alpaca corporate actions (cash dividends by ex-date, 2015-2026). Used for NAV total returns
    ((NAV_t + distribution_t) / NAV_t-1 - 1) and to date distribution cuts.
  SEC filings: each fund's filing index (data.sec.gov/submissions): Forms N-14, 425, SC TO-I, SC TO-T, SC 13E,
    DEFM14A, PREM14A, N-8F mark an announced merger, tender offer or liquidation.
  Quotes: Alpaca SIP quotes 15:50-15:59 on the third Wednesday of May of every year 2017-2026 for every fund with a
    NAV in a sibling group (one request each): quoted half-spread per fund and year.
Design (DESIGN below is copied into results/study226_frozen.json; fixed before any confirmation-period return):
  Sibling groups: GROUPS, typed from the fund names before any return was computed: same sponsor, same asset class,
    same geography and (municipal funds) same leverage tier. Dead funds are listed although they have no NAV.
    Each month a member is eligible if, over the 252 NAV days before the month, it has a NAV on at least 95% of the
    days, its NAV changed on at least 40% of them (weekly or quarterly NAVs fail; loan funds, whose NAV often stays
    at the same cent, pass), and the correlation of its daily
    NAV total return with the equal-weight average of the other eligible members is at least 0.9 (the member with
    the lowest correlation is dropped and the test repeated until all pass). A group is active with 2 or more
    eligible members.
  Term funds: "Term", "Target", "Defined" or a year in any of the fund's SEC names, plus TERM_HAND (limited-term
    funds whose name does not say so, from their prospectuses, typed from memory). Corporate-action window: a
    filing of the forms above in the 120 days up to the signal day.
    PRIMARY sample: term funds are not group members; no entry inside a corporate-action window.
    "with flagged" sample: term funds are members, entries inside a corporate-action window allowed. Both reported.
  Signal on day D (close of D, NAV of D, which is published after the close of D):
    discount = ln(raw close / NAV); gap = discount - median discount of the other eligible members that day;
    z = (gap - mean) / standard deviation of the fund's own gap over the 252 trading days before D (at least 200).
  Rule: if the fund is flat, z(D) < -E (E in 1.5, 2, 2.5), raw close above $1, 20-day median dollar volume above
    $200,000: buy at the close of D+1 (closing-auction order). Sell at the close of the day after the first day on
    which z > X (X in -0.5, 0, +0.5), or at the close 60 trading days after the entry, whichever is first. After a
    60-day exit the fund must first show z > X before it can be bought again. A position still open on the last day
    of data is closed at that close.
  Per trade: gross = total return entry close to exit close; benchmark = equal-weight total return of the other
    eligible members of the group (as of D) over the same days; net excess = gross - benchmark - 2 x cost.
    Also: gross - 2 x cost (raw), and gross - equal-weight average of all taxable / all municipal closed-end funds.
    Cost per side = 1.3 + 0.1 x quoted half-spread + 2.5 bp; stress case: 1.3 + 1.0 x half-spread + 2.5 bp.
  Book: $10,000, $2,000 a position in whole shares, at most 5 open; signals are taken in date order, on one day the
    lowest z first; a signal that finds no free slot is skipped (not queued); a slot sold at a close can be reused
    at the same close (both orders are known the evening before). Idle cash earns nothing.
  Stale NAV: (1) the signal is a difference between funds of one sponsor and mandate, whose NAVs are struck at the
    same time from the same pricing source, so a lag common to the group cancels; (2) the trade is one full day
    after the NAV date; (3) no discount on a day without a NAV or with a NAV unchanged for 10 days; (4) results are
    split by "volatile NAV day" (absolute group NAV return above 3 x its median over the prior 252 days).
  Controls, reported as splits and never used as filters: distribution cut (a regular payment more than 5% below
    the median of the fund's previous three payments, ex-date 10 days before to 45 days after the signal day),
    rights offering (study 217's list: signal between the first filing - 5 days and the expiration + 20 days),
    tax-loss season (signal in November or December), term fund, corporate-action window, volatile NAV day.
    Decomposition of the change of the gap from entry to exit, in logs: own price (total return), own NAV (total
    return, sign reversed), sibling prices (sign reversed), sibling NAVs. Net excess return = own price - sibling
    prices; it differs from the closing of the gap by own NAV - sibling NAVs.
  Survivorship check that needs no NAV (descriptive, cannot change the verdict): the same rule with z computed
    from the fund's total-return price relative to the median of its name-defined siblings (no NAV, no correlation
    test), run once on funds with a NAV and once on all funds with bars, dead funds split out.
Protocol (pre-registered 2027-01-02):
  Choice period: signals 2017-01-01 .. 2021-12-31 (2016 is the trailing year). Nine settings E x X on the PRIMARY
  sample. Chosen: among settings that meet the pass rule on the choice period the highest t; if none does, the
  highest t (standard errors clustered by entry month). results/study226_frozen.json and this script are committed,
  then signals 2022-01-01 .. 2026-12-31 are scored once.
  Pass: mean net excess over siblings per trade with t > 2 clustered by entry month, mean net excess positive in at
  least 4 of the 5 years 2022-2026 (year of the signal day), and at least $200 a year on the $10,000 book after
  costs and after subtracting the benchmark.
Results: see the end of this docstring (RESULTS), written after the confirmation was scored.
    python src/study226_sibling_cef.py bars | nav | navmap | navsearch | navmap | divs | sec | groups | coverage |
                                       spread | navcheck | choice | freeze | frozen_choice | closecheck |
                                       confirm | posthoc
Output: results/study226_groups.csv, study226_nav_coverage.csv, study226_navcheck.csv, study226_choice.csv,
        study226_frozen.json, study226_confirm.csv, study226_trades.csv, study226_by_year.csv, study226_posthoc.csv;
        caches in data/local/sib226/
RESULTS
Data found (before any return):
  NAV: 326 of the 578 funds with bars have an accepted Yahoo NAV series; of the 220 funds that no longer trade only
    10 do. Funds trading at the end of June with a NAV that day: 2016 56%, 2017 56%, 2018 57%, 2019 60%, 2020 61%,
    2021 66%, 2022 70%, 2023 72%, 2024 74%, 2025 81%, 2026 88% (results/study226_nav_coverage.csv). Yahoo also
    serves only the last two years for 13 live funds (BSTZ, NPFD, PAXS, PDX, IGA, KYN ...).
    Sibling groups typed from names: 93 groups, 292 funds, 123 of them dead, 170 with a NAV (3 of the dead). Groups
    with two or more funds trading / with a NAV: 2017 85 / 47, 2021 81 / 50, 2024 72 / 52, 2026 55 / 53. Whole
    groups are missing (all Eaton Vance, PIMCO and most BlackRock state municipal pairs, Pioneer, DWS, Apollo, the
    MLP funds); BlackRock's national municipal group has 3 of its 23 funds.
    Eligible at some time: 119 funds in 47 groups (PRIMARY), 144 funds in 53 groups with term funds
    (results/study226_groups.csv lists every group, member, NAV symbol, term flag and months eligible).
    Dates: the daily NAV return correlates with the price return of the same day (median 0.60 over taxable funds),
    not with the day before (0.06) or after (0.08). 67 one-day NAV spikes removed.
    Second source: 119 N-CSR / N-CSRS reports of 40 funds: Yahoo's NAV of the report date is printed in the report,
    to the cent, in 100 (84%); 12 of the other 19 differ by one cent; the same test with the NAV 30 / 63 trading
    days earlier matches in 5% / 11% (results/study226_navcheck.csv).
  Quoted half-spread (1,366 fund-days): median 8.2 bp, mean 11.5, 75th percentile 14.1; by year 5.1 (2019) to 14.5
    (2025). Cost per side about 4.6 bp (base) and 12 bp (stress) at the median.
  Closing price: on 178 of 200 entry and exit days of a random sample of choice-period trades the primary exchange
    printed a closing cross; it equals the bar close on 170, mean absolute difference 0.55 bp. On the other 22 days
    (11%) there was no closing cross.
Choice period (signals 2017-01 .. 2021-12, PRIMARY sample; results/study226_choice.csv):
  All nine settings meet the pass rule. Net excess per trade +1.07% (E 1.5, X -0.5) to +2.02% (E 2.5, X 0), t
  clustered by entry month 6.1 to 9.4, 5 of 5 years positive, book $631 to $1,417 a year after the benchmark.
  Frozen: E = 2.0, X = -0.5 (highest clustered t): 521 trades, 90 funds, gross +1.87%, siblings +0.37%, costs
  0.10%, net excess +1.41% (median +1.17%), t 9.39, win rate 81%, 20.6 days held, 87% exit on z; stress costs
  +1.24%; against the fund-type average +0.76% (t 4.40); raw +1.78%. Book: 251 trades taken, 270 skipped, 50 a
  year, $1,557 a year after costs, $1,417 a year after the benchmark. With flagged funds: 577 trades, +1.50%.
  By year (net excess, %): 2017 +1.08, 2018 +1.00, 2019 +1.46, 2020 +2.05, 2021 +1.17.
  How the gap closes (mean, log %): gap -3.19 at the signal, -2.57 at the entry (0.62 closes before the order can
  fill), -0.96 at the exit. From entry to exit: own price +1.67, own NAV +0.74, sibling prices +0.19, sibling NAVs
  +0.74: the fund's own discount narrows by 0.93 and the siblings' discounts widen by 0.55; relative NAV change
  -0.01. The 68 trades that end after 60 days lose 0.61% net.
  Splits: municipal +0.82% (160), taxable +1.67% (361); distribution cut +0.98% (54) against +1.46%; rights
  offering -1.65% (3); November-December +1.43% (89) against +1.40%; volatile NAV day +2.06% (133) against +1.18%.
  Survivorship check without NAV (price-only z, correlation 0.80 with the NAV-based z): funds with a NAV +1.40%
  (767 trades); all funds with bars +1.33% (1,224); funds dead today +1.39% (379); funds without a NAV +1.38% (363).
Confirmation (signals 2022-01 .. 2026-12, scored once on 2027-01-02 after commit ab8a8a8 froze E = 2.0, X = -0.5):
  PASS on the three pre-registered tests. PRIMARY sample: 558 trades, 99 funds, 42 groups; gross +1.24%, siblings
  -0.04%, costs 0.10%; net excess +1.17% (median +0.98%), t 9.41 clustered by entry month (needed above 2), win
  rate 80%, 20.2 days held, 88% exit on z; positive in 5 of 5 years (needed 4). Book: 262 trades taken, 296
  skipped, 52 a year, 4.3 positions open on average; $890 a year after costs, $1,407 a year after the benchmark
  (needed $200). Stress costs (a full half-spread per side): +0.94%, t 7.65, $1,181 a year.
  Against the fund-type average +0.58% (t 5.20); raw (gross - costs) +1.13% (t 3.56).
  By year, net excess % / book $ after the benchmark / book $ after costs only: 2022 +2.15 / 3,012 / -495;
  2023 +1.44 / 1,445 / 1,378; 2024 +0.70 / 1,007 / 1,563; 2025 +0.63 / 624 / 2,094; 2026 +0.88 / 941 / -93.
  The excess per trade in 2024-2026 is about half that of 2017-2023, and the book loses money before the benchmark
  in the two years in which closed-end funds fell (2022, 2026): the rule is long closed-end funds.
  With flagged funds: 680 trades, +1.19%, t 10.49; term funds alone +1.08% (65), corporate-action windows +1.96% (39).
  How the gap closes (mean, log %): -2.43 at the signal, -2.01 at the entry, -0.60 at the exit. Entry to exit: own
  price +1.12, own NAV +0.50, sibling prices -0.16, sibling NAVs +0.49: the fund's own discount narrows by 0.62
  and the siblings' discounts widen by 0.65; relative NAV change +0.01. So none of the closing is a relative NAV
  loss, and about half of the excess is the siblings falling rather than the fund rising. The 58 trades that end
  after 60 days lose 1.22% net (gap -1.02 at entry, -2.34 at exit).
  Splits: municipal +1.03% (218), taxable +1.26% (340); distribution cut +1.61% (37) against +1.14%; rights
  offering +0.96% (3); November-December +1.20% (94) against +1.17%; volatile NAV day +1.51% (100) against +1.10%;
  no identified cause +1.15% (429).
  Survivorship check without NAV (price-only z, correlation 0.81 with the NAV-based z): funds with a NAV +1.15%
  (759 trades); all funds with bars +1.19% (946); funds dead today +1.22% (179); funds without a NAV +1.22% (164).
Checks written and run after the confirmation (`posthoc`; they cannot change the verdict):
  Closing cross: printed on 997 of the 1,116 entry and exit days, equal to the bar close on 993. Trades with a
  cross on both days: 453, +1.10%, t 8.38 (identical at cross prices); with stress costs +0.90%; the 105 trades
  with a day without a cross +1.47%. Entry one day later (close of D+2): +1.09%, t 9.72; the first day after the
  entry alone earns +0.13%. Thirds by dollar volume: +1.09% / +1.30% / +1.13% (low to high); by half-spread:
  +1.08% / +1.26% / +1.18%. 40 of 42 groups and 91 of 99 funds have a positive mean; without the best 5% of trades
  +0.90%. Book against the fund-type average: $611 a year.
Limits: NAV history exists only for funds alive in 2027-01 (56% of the funds trading in 2017); the price-only check
  says dead funds behave the same, but it is not the tested signal. The benchmark is the other funds of the group,
  not the market: the raw gain is smaller and negative in 2022 and 2026. On 11% of entry and exit days there was no
  closing cross, so a closing-auction order may not have filled at the bar close. The book skips 53% of the signals
  (five slots). Term funds outside the names come from a hand list typed from memory. NAV total returns of 2015
  (used only for the eligibility test in 2016) lack distributions. Positions opened in December 2026 are closed at
  the last bar (10 trades).
"""
import glob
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

CACHE = os.path.join(A.LOCAL, "sib226")
NAVDIR = os.path.join(CACHE, "nav")
SECDIR = os.path.join(CACHE, "sec")
S.CEF = CACHE                                    # study 212's fetch() and panel() read and write this directory
S.BENCH = ["MUB", "HYG", "SPY", "IWM", "PCEF"]
YAHOO_UA = "nooptoo-research/1.0 (stock research script)"
SEC_UA = S.SEC_UA["User-Agent"]                  # sec.gov only
CA_URL = "https://data.alpaca.markets/v1/corporate-actions"
FROZEN = os.path.join(RES, "study226_frozen.json")

CHOICE = ("2017-01-01", "2021-12-31")            # signal days used to choose E and X
CONFIRM = ("2022-01-01", "2026-12-31")           # signal days scored once after the freeze
ENTRIES, EXITS, MAX_HOLD = [1.5, 2.0, 2.5], [-0.5, 0.0, 0.5], 60
WIN, MIN_OBS, CORR_MIN = 252, 200, 0.9
NAV_COVER, NAV_MOVES, STALE_DAYS = 0.95, 0.40, 10
MIN_PX, MIN_DV = 1.0, 200e3
PER_NAME, MAX_POS, ACCOUNT = 2000.0, 5, 10000.0
COST_FIXED_BP, COST_HS_MULT = 1.3 + 2.5, 0.1     # per side: 1.3 + 0.1 x quoted half-spread + 2.5 bp
CA_FORMS = ("N-14", "425", "SC TO-I", "SC TO-T", "SC 13E", "DEFM14", "PREM14", "N-8F")
CA_DAYS = 120
TERM_RE = r"(?<!LONG-)(?<!LONG )TERM\b|TARGET|\b20[1-4]\d\b|DEFINED"
# Limited-term funds whose SEC names do not say so (term stated in the prospectus; typed from memory, not parsed).
TERM_HAND = {"PDO", "PAXS", "PTA", "RLTY", "SDHY", "DLY", "NPFD", "NDMO", "RMI", "RMM", "RFM", "RMMZ", "RFMZ"}
DESIGN = dict(
    choice=CHOICE, confirm=CONFIRM, entries=ENTRIES, exits=EXITS, max_hold=MAX_HOLD, z_window=WIN, z_min_obs=MIN_OBS,
    nav_corr_min=CORR_MIN, nav_cover_min=NAV_COVER, nav_moves_min=NAV_MOVES, stale_days=STALE_DAYS, min_px=MIN_PX,
    min_dollar_volume=MIN_DV, per_position=PER_NAME, max_positions=MAX_POS, account=ACCOUNT,
    cost_per_side_bp="1.3 + 0.1 x quoted half-spread + 2.5", stress_cost_per_side_bp="1.3 + 1.0 x half-spread + 2.5",
    corporate_action_forms=CA_FORMS, corporate_action_days=CA_DAYS,
    primary_sample="term funds are not group members; no entry within 120 days after a corporate-action filing",
    choice_rule="settings meeting the pass rule on the choice period, highest clustered t; if none, highest t",
    pass_rule=dict(t_clustered_by_entry_month_min=2.0, years_positive_min="4 of 5 (mean net excess by signal year)",
                   usd_per_year_after_benchmark_min=200.0,
                   definition="all trades of the frozen setting on the PRIMARY sample, signals 2022-01-01 .. "
                              "2026-12-31; net excess = gross - equal-weight siblings - 2 x cost; dollars = book of "
                              "$10,000, $2,000 a position in whole shares, at most 5 open, over 5.0 years"))

# Sibling groups: (id, sponsor, mandate, members). Typed from the fund names in results/study212_universe.csv.
GROUPS = [
    # ---- municipal
    ("NUV_MUNI_LEV", "Nuveen", "national municipal, leveraged", "NAD NEA NVG NZF"),
    ("NUV_MUNI_HY", "Nuveen", "national municipal, high yield", "NMZ NMCO NDMO NEV"),
    ("NUV_MUNI_UNLEV", "Nuveen", "national municipal, unleveraged", "NUV NUW NMI NXP NXQ NXR NIM"),
    ("NUV_MUNI_TERM", "Nuveen", "national municipal, intermediate term funds", "NID NIQ NHA"),
    ("NUV_CA_LEV", "Nuveen", "California municipal, leveraged", "NAC NKX"),
    ("NUV_CA_UNLEV", "Nuveen", "California municipal, unleveraged", "NCA NCB NXC"),
    ("NUV_NY_LEV", "Nuveen", "New York municipal, leveraged", "NAN NRK"),
    ("NUV_NY_UNLEV", "Nuveen", "New York municipal, unleveraged", "NNY NYV NXN"),
    ("BLK_MUNI_LEV", "BlackRock", "national municipal, leveraged",
     "MHD MQY MYI MQT MYD MVT MVF MUE BFK BLE BYM BKN BTA MEN MUH MUS MFL MYF MFT BBK BAF BBF BSD"),
    ("BLK_MUNI_TERM", "BlackRock", "national municipal term trusts", "BTT BMN BKK BPK"),
    ("BLK_CA", "BlackRock", "California municipal", "MUC MCA MYC BFZ BJZ"),
    ("BLK_NY", "BlackRock", "New York municipal", "MHN MYN BNY BSE BFY BQH MNE BLH"),
    ("BLK_NJ", "BlackRock", "New Jersey municipal", "MUJ MYJ BLJ BNJ"),
    ("INV_MUNI", "Invesco", "national municipal, leveraged", "VKI VMO VKQ IQI VGM IIM"),
    ("EV_MUNI", "Eaton Vance", "national municipal", "EIM EVN EOT EIV ETX"),
    ("EV_CA", "Eaton Vance", "California municipal", "EVM CEV EIA"),
    ("EV_NY", "Eaton Vance", "New York municipal", "ENX EVY NYH"),
    ("EV_MA", "Eaton Vance", "Massachusetts municipal", "MAB MMV"),
    ("EV_MI", "Eaton Vance", "Michigan municipal", "MIW EMI"),
    ("EV_NJ", "Eaton Vance", "New Jersey municipal", "EMJ EVJ"),
    ("EV_OH", "Eaton Vance", "Ohio municipal", "EIO EVO"),
    ("EV_PA", "Eaton Vance", "Pennsylvania municipal", "EIP EVP"),
    ("PIM_MUNI", "PIMCO", "national municipal", "PMF PML PMX"),
    ("PIM_CA", "PIMCO", "California municipal", "PCQ PCK PZC"),
    ("PIM_NY", "PIMCO", "New York municipal", "PNF PNI PYN"),
    ("MFS_MUNI", "MFS", "national municipal, investment grade", "MFM CXH"),
    ("MFS_MUNI_HY", "MFS", "national municipal, high yield", "CXE CMU"),
    ("PUT_MUNI", "Putnam", "national municipal", "PMM PMO"),
    ("BNY_MUNI", "BNY Mellon", "national municipal", "DSM LEO DMF"),
    ("PIO_MUNI_HY", "Pioneer", "national municipal, high yield", "MAV MHI MIO"),
    ("DWS_MUNI", "DWS", "national municipal", "KTF KSM"),
    ("WA_MUNI", "Western Asset", "national municipal", "MMU MNP"),
    ("RIV_MUNI", "RiverNorth", "national municipal (term funds)", "RMI RMM RFM RMMZ RFMZ"),
    # ---- taxable bonds and loans
    ("PIM_MULTI", "PIMCO", "multi-sector income", "PDI PCI PKO PDO PAXS PDX PTY PCN PHK PFL PFN"),
    ("BLK_LOAN", "BlackRock", "senior loans", "FRA BGT"),
    ("BLK_HY", "BlackRock", "below-investment-grade corporate credit", "HYT DSU"),
    ("BLK_IG", "BlackRock", "investment-grade bonds", "BHK BTZ"),
    ("BLK_MULTI", "BlackRock", "multi-sector / limited duration income", "BLW BIT"),
    ("EV_LOAN", "Eaton Vance", "senior loans", "EFR EFT EVF EFF EFL"),
    ("EV_SHORT", "Eaton Vance", "short / limited duration multi-sector", "EVV EVG"),
    ("NUV_LOAN", "Nuveen", "senior loans", "JFR JRO NSL JSD JQC"),
    ("NUV_PREF", "Nuveen", "preferred securities", "JPC JPS JPI JPT NPFD"),
    ("NUV_HY_TERM", "Nuveen", "high-yield target term funds", "JHY JHA JHD JHB JHAA JCO"),
    ("NUV_TXMUNI", "Nuveen", "taxable municipal", "NBB NBD"),
    ("INV_LOAN", "Invesco", "senior loans", "VVR VTA"),
    ("INV_HY_TERM", "Invesco", "high-income target term funds", "IHIT IHTA"),
    ("WA_HY", "Western Asset", "high yield", "HIX HIO HYI"),
    ("WA_IG", "Western Asset", "investment-grade corporate", "PAI IGI WEA"),
    ("WA_TIPS", "Western Asset", "inflation-linked", "WIA WIW"),
    ("CS_HY", "Credit Suisse", "high yield", "CIK DHY"),
    ("PGIM_HY", "PGIM", "high yield", "ISD GHY SDHY"),
    ("DL_MULTI", "DoubleLine", "multi-sector credit", "DSL DLY"),
    ("BX_CREDIT", "Blackstone", "senior loans / credit", "BSL BGB BGX"),
    ("APO_CREDIT", "Apollo", "senior loans / credit", "AFT AIF"),
    ("PIO_HY", "Pioneer", "high yield", "PHT HNW"),
    ("MFS_MULTI", "MFS", "multi-sector income", "MCR MMT"),
    ("MFS_GOV", "MFS", "government / high-grade intermediate", "MIN MGF"),
    ("PUT_MULTI", "Putnam", "multi-sector income", "PIM PPT"),
    ("DWS_MULTI", "Deutsche", "multi-sector income", "KMM KST"),
    ("AO_FIN", "Angel Oak", "financials debt (term funds)", "FINS DYFN"),
    ("VIR_EMD", "Virtus Stone Harbor", "emerging markets debt", "EDF EDI"),
    # ---- preferred and convertible
    ("JH_PREF", "John Hancock", "preferred", "HPI HPF HPS"),
    ("JH_DIV", "John Hancock", "dividend equity, preferred and utilities", "PDT HTD"),
    ("FC_PREF", "Flaherty & Crumrine", "preferred", "PFD PFO FFC FLC"),
    ("CNS_PREF", "Cohen & Steers", "preferred", "PSF LDP PTA"),
    ("CAL_CONV", "Calamos", "convertible and high income", "CHI CHY CCD"),
    ("CAL_GLOBAL", "Calamos", "global total return", "CHW CGO"),
    ("VIR_CONV", "Virtus", "convertible and income", "NCV NCZ CBH"),
    ("GAB_CONV", "Gabelli (Bancroft, Ellsworth)", "convertible", "BCV ECF"),
    # ---- equity
    ("EV_OPT_US", "Eaton Vance", "US equity option income", "ETB ETV EXD EOI EOS ETY ETJ"),
    ("EV_OPT_GL", "Eaton Vance", "global equity option income", "ETW EXG"),
    ("EV_TAXADV", "Eaton Vance", "tax-advantaged global dividend", "ETG ETO"),
    ("BLK_OPT_US", "BlackRock", "US equity option income", "BDJ CII"),
    ("BLK_OPT_GL", "BlackRock", "global / international equity option income", "BOE BGY"),
    ("BLK_RES", "BlackRock", "energy and resources option income", "BGR BCX"),
    ("BLK_TECH", "BlackRock", "science and technology", "BST BSTZ"),
    ("BLK_HEALTH", "BlackRock", "health sciences", "BME BMEZ"),
    ("BLK_ALLOC", "BlackRock", "capital allocation term trusts", "BCAT ECAT"),
    ("NUV_OPT", "Nuveen", "S&P 500 option overwrite", "BXMX SPXX"),
    ("VOYA_OPT", "Voya", "global equity option income", "IGD IGA"),
    ("ABR_DIV", "abrdn (Alpine)", "dynamic dividend", "AGD AOD"),
    ("TEK_HC", "abrdn (Tekla)", "healthcare equity", "HQH HQL"),
    ("TEK_HCI", "abrdn (Tekla)", "healthcare income, leveraged", "THQ THW"),
    ("CLOUGH", "Clough", "global long/short equity", "GLV GLQ GLO"),
    ("GAB_GOLD", "Gabelli", "gold and natural resources option income", "GGN GNT"),
    ("CORNER", "Cornerstone", "US equity, managed distribution", "CLM CRF"),
    ("CNS_RE", "Cohen & Steers", "real estate", "RQI RFI RLTY"),
    ("VIR_TR", "Virtus", "total return (equity and bonds)", "ZTR ZF"),
    # ---- energy
    ("CB_MLP", "ClearBridge", "energy MLP", "CEM CTR EMO CBA"),
    ("FT_MLP", "First Trust", "energy MLP", "FEN FIF FEI FPL"),
    ("NUV_MLP", "Nuveen", "energy MLP", "JMF JMLP"),
    ("GS_MLP", "Goldman Sachs", "energy MLP", "GER GMZ"),
    ("KA_MLP", "Kayne Anderson", "energy infrastructure", "KYN KMF"),
]


def cpath(*a):
    p = os.path.join(CACHE, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def group_table():
    rows = [dict(group=g, sponsor=sp, mandate=m, ticker=t) for g, sp, m, tl in GROUPS for t in tl.split()]
    G = pd.DataFrame(rows)
    assert not G.ticker.duplicated().any(), G[G.ticker.duplicated()].ticker.tolist()
    return G


# ------------------------------------------------------------------ net asset values (Yahoo chart API)
def nav_candidates(t, all_tickers):
    """Yahoo lists a closed-end fund's daily net asset value as a five-letter mutual-fund symbol X...X. Tickers of
    up to three letters: X<ticker>X. Four letters: one letter is dropped; every way of dropping one is tried, except
    a candidate that is the symbol of another fund in the list (XBSTX is BST, not BSTZ)."""
    if len(t) <= 3:
        return [f"X{t}X"]
    c = []
    for k in (3, 2, 1, 0):
        s = t[:k] + t[k + 1:]
        if s not in all_tickers and f"X{s}X" not in c:
            c.append(f"X{s}X")
    return c


def _yahoo(sym):
    """One chart request (daily, 2015-01-01 to today, with distributions); cached as JSON, 404 cached as {}.
    At most one request a second; HTTP 429 or 5xx: wait and retry."""
    fn = os.path.join(NAVDIR, sym + ".json")
    if os.path.exists(fn):
        return json.load(open(fn))
    os.makedirs(NAVDIR, exist_ok=True)
    p1 = int(pd.Timestamp("2015-01-01", tz="UTC").timestamp())
    p2 = int(pd.Timestamp.now(tz="UTC").timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div"
    for k in range(8):
        t0 = time.time()
        r = subprocess.run(["curl", "-sS", "-m", "60", "-A", YAHOO_UA, "--compressed", url, "-w", "\n%{http_code}"],
                           capture_output=True, text=True)
        time.sleep(max(0.0, 1.1 - (time.time() - t0)))
        body, _, code = r.stdout.rpartition("\n")
        if code == "200":
            try:
                j = json.loads(body)["chart"]["result"][0]
                json.dump(j, open(fn, "w"))
                return j
            except Exception as e:
                print(sym, "bad body", repr(e)[:80], flush=True)
        elif code == "404":
            json.dump({}, open(fn, "w"))
            return {}
        else:
            print(sym, "HTTP", code, "waiting", 30 * (k + 1), "s", flush=True)
            time.sleep(30 * (k + 1))
    return None


def cmd_nav():
    u = S._universe()
    tick = sorted(set(u.ticker))
    n = 0
    for t in tick:
        for s in nav_candidates(t, set(tick)):
            _yahoo(s)
            n += 1
            if n % 50 == 0:
                print("nav requests", n, flush=True)
    print("done", n, flush=True)


def _search_syms():
    fn = cpath("nav_search.json")
    return json.load(open(fn)) if os.path.exists(fn) else {}


def cmd_navsearch():
    """Second pass for funds that still trade but have no accepted X<ticker>X series (a ticker ending in X has no
    such symbol; NKX's NAV is XNCMX): Yahoo's symbol search by fund name, mutual-fund results of the form X???X."""
    import urllib.parse
    u = S._universe()
    m = pd.read_csv(cpath("nav_map.csv"))
    ok = set(m.ticker[m.ok])
    last = pd.read_parquet(cpath("bars_raw.parquet")).groupby("ticker").date.max()
    todo = [(t, n) for t, n in zip(u.ticker, u.name) if t not in ok and t in last.index and last[t] >= last.max() - pd.Timedelta(days=10)]
    found = _search_syms()
    for t, n in todo:
        if t in found:
            continue
        q = urllib.parse.quote(re.sub(r"\s+", " ", re.sub(r"[,./]|\b(INC|Inc)\b", " ", n)).strip())
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={q}&quotesCount=10&newsCount=0"
        syms = None
        for k in range(5):
            t0 = time.time()
            r = subprocess.run(["curl", "-sS", "-m", "60", "-A", YAHOO_UA, "--compressed", url, "-w", "\n%{http_code}"],
                               capture_output=True, text=True)
            time.sleep(max(0.0, 1.5 - (time.time() - t0)))
            body, _, code = r.stdout.rpartition("\n")
            if code == "200":
                syms = [x["symbol"] for x in json.loads(body).get("quotes", [])
                        if x.get("quoteType") == "MUTUALFUND" and re.fullmatch(r"X[A-Z]{3}X", x.get("symbol", ""))]
                break
            print(t, "search HTTP", code, flush=True)
            time.sleep(30 * (k + 1))
        if syms is not None:
            found[t] = syms
            json.dump(found, open(cpath("nav_search.json"), "w"))
            for sy in syms:
                _yahoo(sy)
        print("search", t, n, "->", syms, flush=True)


def _nm(s):
    s = str(s).upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\b(INC|INCORPORATED|THE|OF|CO|COMPANY|LLC|CORP|CORPORATION|AND|LTD|LIMITED|FD|TR)\b", " ", s)
    return " ".join(s.split())


def _nav_series(j):
    """Yahoo JSON -> Series of NAV by date (the timestamp plus the exchange's UTC offset gives the NAV date)."""
    if not j or not j.get("timestamp"):
        return pd.Series(dtype=float)
    d = pd.to_datetime(np.asarray(j["timestamp"]) + j["meta"].get("gmtoffset", -18000), unit="s").normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=d, dtype=float)
    s = s[~s.index.duplicated(keep="last")]
    return s[s > 0]


def cmd_navmap():
    """Choose the Yahoo symbol of each fund and check it: name similarity between Yahoo's fund name and the fund's
    SEC names (best of all names, 0..1) and the median |ln(raw close / NAV)| over the days with both. Accepted:
    similarity >= 0.6 and median |ln| < 0.7. Writes data/local/sib226/nav_map.csv."""
    u = S._universe()
    tick = sorted(set(u.ticker))
    pr = pd.read_parquet(cpath("bars_raw.parquet")).pivot(index="date", columns="ticker", values="c")
    names = {t: [n] + str(an).split(" | ") for t, n, an in zip(u.ticker, u.name, u.all_names)}
    extra = _search_syms()
    rows = []
    for t in tick:
        best = None
        for s in nav_candidates(t, set(tick)) + extra.get(t, []):
            fn = os.path.join(NAVDIR, s + ".json")
            if not os.path.exists(fn):
                continue
            j = json.load(open(fn))
            if not j:
                continue
            x = _nav_series(j)
            yn = j["meta"].get("longName") or j["meta"].get("shortName") or ""
            sim = max(SequenceMatcher(None, _nm(yn), _nm(n)).ratio() for n in names[t])
            both = pd.concat([pr[t] if t in pr.columns else pd.Series(dtype=float), x], axis=1, keys=["p", "n"],
                             sort=True).dropna()
            med = float(np.abs(np.log(both.p / both.n)).median()) if len(both) else np.nan
            r = dict(ticker=t, symbol=s, yahoo_name=yn, name_sim=round(sim, 3), n_nav=len(x), n_both=len(both),
                     nav_first=str(x.index.min().date()) if len(x) else None,
                     nav_last=str(x.index.max().date()) if len(x) else None, med_abs_ln=med)
            r["ok"] = bool(sim >= 0.6 and med < 0.7 and len(both) >= 60)
            if best is None or (r["ok"], r["name_sim"]) > (best["ok"], best["name_sim"]):
                best = r
        rows.append(best or dict(ticker=t, symbol=None, ok=False))
    m = pd.DataFrame(rows)
    m.to_csv(cpath("nav_map.csv"), index=False)
    print("tickers", len(m), "with a Yahoo series", int(m.symbol.notna().sum()), "accepted", int(m.ok.sum()))
    bad = m[m.symbol.notna() & ~m.ok]
    print("Yahoo series found but not accepted:")
    print(bad[["ticker", "symbol", "yahoo_name", "name_sim", "n_both", "med_abs_ln"]].to_string(index=False))
    low = m[m.ok & (m.name_sim < 0.8)]
    print("accepted with name similarity below 0.8:")
    print(low.merge(u[["ticker", "name"]])[["ticker", "symbol", "yahoo_name", "name", "name_sim", "med_abs_ln"]]
          .to_string(index=False))


# ------------------------------------------------------------------ bars, distributions, SEC filing index
def cmd_bars():
    os.makedirs(CACHE, exist_ok=True)
    S.fetch()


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


def cmd_divs():
    """Cash dividends 2015-2026 of every fund in a sibling group (by ex-date)."""
    tick = sorted(set(group_table().ticker))
    rows = []
    for i in range(0, len(tick), 15):
        x = ca(symbols=",".join(tick[i:i + 15]), types="cash_dividend", start="2015-01-01", end="2026-12-31")
        rows += [dict(ticker=r["symbol"], ex_date=r["ex_date"], rate=float(r["rate"]), special=bool(r.get("special")))
                 for r in x.get("cash_dividends", [])]
        print("dividends", min(i + 15, len(tick)), "/", len(tick), len(rows), flush=True)
    d = pd.DataFrame(rows).drop_duplicates()
    d["ex_date"] = pd.to_datetime(d.ex_date)
    d.to_parquet(cpath("divs.parquet"), index=False)
    print(d.groupby(d.ex_date.dt.year).agg(n=("rate", "size"), funds=("ticker", "nunique")).to_string())


def _sec(url, fn, min_size=200, max_mb=60):
    if os.path.exists(fn) and os.path.getsize(fn) >= min_size:
        return open(fn, errors="ignore").read()
    assert url.split("/")[2].endswith("sec.gov")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    for k in range(4):
        r = subprocess.run(["curl", "-sS", "-m", "180", "-A", SEC_UA, "--compressed", "--max-filesize",
                            str(max_mb * 1024 * 1024), url, "-o", fn, "-w", "%{http_code}"], capture_output=True, text=True)
        time.sleep(0.25)
        if r.stdout.strip() == "200" and os.path.getsize(fn) >= min_size:
            return open(fn, errors="ignore").read()
        if r.stdout.strip() == "404":
            break
        time.sleep(2 * (k + 1))
    if os.path.exists(fn):
        os.remove(fn)
    return None


def filings(cik):
    """All filings of a registrant: DataFrame form, date, acc, doc, report (from data.sec.gov/submissions)."""
    txt = _sec(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", os.path.join(SECDIR, f"sub_{int(cik)}.json"))
    if txt is None:
        return pd.DataFrame(columns=["form", "date", "acc", "doc", "report"])
    j = json.loads(txt)
    parts = [j["filings"]["recent"]]
    for f in j["filings"].get("files", []):
        t2 = _sec("https://data.sec.gov/submissions/" + f["name"], os.path.join(SECDIR, f["name"]))
        if t2:
            parts.append(json.loads(t2))
    d = pd.concat([pd.DataFrame(dict(form=p["form"], date=p["filingDate"], acc=p["accessionNumber"],
                                     doc=p["primaryDocument"], report=p["reportDate"])) for p in parts], ignore_index=True)
    d["date"] = pd.to_datetime(d.date)
    return d


def cmd_sec():
    """Filing index of every fund in a sibling group (for the corporate-action windows)."""
    u = S._universe().set_index("ticker")
    tick = [t for t in sorted(set(group_table().ticker)) if t in u.index]
    rows = []
    for k, t in enumerate(tick):
        f = filings(u.cik[t])
        f = f[f.form.str.startswith(CA_FORMS)]
        rows += [dict(ticker=t, form=a, date=b) for a, b in zip(f.form, f.date)]
        if (k + 1) % 25 == 0:
            print("sec index", k + 1, "/", len(tick), flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(cpath("ca_filings.parquet"), index=False)
    d = d[d.date >= "2016-01-01"]
    print("corporate-action filings 2016+:", len(d), "funds", d.ticker.nunique())
    print(d.groupby([d.date.dt.year, d.form.str[:7]]).size().unstack(fill_value=0).to_string())


def nav_map():
    """{ticker: Yahoo symbol} for the accepted symbols."""
    m = pd.read_csv(cpath("nav_map.csv"))
    m = m[m.ok]
    return dict(zip(m.ticker, m.symbol))


# ------------------------------------------------------------------ panels
_P = None


def load():
    """days (Alpaca trading days 2016-01-04..), ndays (NAV days: 2015 + days); pa / pr / med (study 212 panel);
    nav (cleaned NAV, ndays x ticker), ntr (daily NAV total return), ntri (NAV total-return index), dist
    (distribution per share on its ex-date), typ (equal-weight daily return of all taxable / municipal funds)."""
    global _P
    if _P is not None:
        return _P
    P2 = S.panel()
    days = P2["days"]
    m = nav_map()
    ser = {t: _nav_series(json.load(open(os.path.join(NAVDIR, s + ".json")))) for t, s in m.items()}
    cnt = pd.concat(ser, axis=1).notna().sum(axis=1)
    early = cnt.index[(cnt.index < days[0]) & (cnt >= 0.5 * cnt.max())]
    ndays = early.union(days)
    nav = pd.DataFrame({t: s.reindex(ndays) for t, s in ser.items()})
    # one-day spikes: a move above 8% that reverses the next day
    lg = np.log(nav)
    a, b = lg - lg.shift(1), lg.shift(-1) - lg
    spike = (a.abs() > 0.08) & (b.abs() > 0.08) & (np.sign(a) != np.sign(b)) & ((a + b).abs() < 0.04)
    nav = nav.mask(spike)
    dv = pd.read_parquet(cpath("divs.parquet"))
    pos = ndays.searchsorted(dv.ex_date.values)                       # a non-trading ex-date moves to the next day
    dv = dv[pos < len(ndays)].assign(day=ndays[pos[pos < len(ndays)]])
    dist = dv.groupby(["day", "ticker"]).rate.sum().unstack().reindex(index=ndays, columns=nav.columns).fillna(0.0)
    prev = nav.ffill(limit=3).shift(1)
    ntr = (nav + dist) / prev - 1
    ntr = ntr.where(ntr.abs() < 0.25)
    ntri = (1 + ntr.fillna(0.0)).cumprod().where(nav.ffill().notna())
    same = nav.diff().abs() < 1e-9
    run = same.astype(int)
    for k in range(1, STALE_DAYS - 1):
        run = run + same.shift(k, fill_value=False).astype(int)
    stale = run >= STALE_DAYS - 1                                     # unchanged over STALE_DAYS consecutive NAVs
    r2 = P2["pa"].pct_change(fill_method=None)
    r2 = r2.where(r2.abs() < 0.4)
    typ = pd.DataFrame({"taxable": r2[P2["kind"]["taxable"]].mean(axis=1), "muni": r2[P2["kind"]["muni"]].mean(axis=1)})
    _P = dict(days=days, ndays=ndays, pa=P2["pa"], pr=P2["pr"], med=P2["med"], kind=P2["kind"], name=P2["name"],
              dead=P2["dead"], nav=nav, ntr=ntr, ntri=ntri, dist=dist, stale=stale, typ=typ, spikes=int(spike.sum().sum()),
              muni=set(P2["kind"]["muni"]))
    return _P


def term_flags():
    u = S._universe()
    out = {}
    for t, n, an in zip(u.ticker, u.name, u.all_names):
        up = (str(n) + " | " + str(an)).upper()
        out[t] = "name" if re.search(TERM_RE, up) else "prospectus (hand list)" if t in TERM_HAND else ""
    return out


def ca_flag(P):
    """days x ticker: True if the fund filed one of CA_FORMS in the CA_DAYS calendar days up to that day."""
    fn = cpath("ca_filings.parquet")
    days = P["days"]
    out = pd.DataFrame(False, index=days, columns=P["nav"].columns)
    if not os.path.exists(fn):
        return out
    f = pd.read_parquet(fn)
    for t, d in zip(f.ticker, f.date):
        if t in out.columns:
            a, b = days.searchsorted(d), days.searchsorted(d + pd.Timedelta(days=CA_DAYS), side="right")
            out.iloc[a:b, out.columns.get_loc(t)] = True
    return out


def eligibility(P, include_term):
    """days x ticker (bool): the fund is an eligible member of its group in that month (see the docstring)."""
    G, days, ndays = group_table(), P["days"], P["ndays"]
    term = term_flags()
    ntr, nav = P["ntr"], P["nav"]
    moved = (nav.diff().abs() > 1e-9).astype(float).where(nav.notna() & nav.shift(1).notna())
    el = pd.DataFrame(False, index=days, columns=[t for t in G.ticker if t in nav.columns])
    cor = pd.DataFrame(np.nan, index=days, columns=el.columns)
    ms = pd.Series(np.arange(len(days)), index=days).groupby([days.year, days.month]).first().values
    for g, gg in G.groupby("group", sort=False):
        mem = [t for t in gg.ticker if t in nav.columns and (include_term or not term[t])]
        if len(mem) < 2:
            continue
        for k, i0 in enumerate(ms):
            i1 = ms[k + 1] if k + 1 < len(ms) else len(days)
            p = ndays.get_loc(days[i0])
            if p < WIN:
                continue
            w = ntr[mem].iloc[p - WIN:p]
            ok = (nav[mem].iloc[p - WIN:p].notna().mean() >= NAV_COVER) & (moved[mem].iloc[p - WIN:p].mean() >= NAV_MOVES)
            cur = [t for t in mem if ok[t]]
            c = {}
            while len(cur) >= 2:
                c = {t: w[t].corr(w[[x for x in cur if x != t]].mean(axis=1), min_periods=MIN_OBS) for t in cur}
                worst = min(cur, key=lambda t: -1 if pd.isna(c[t]) else c[t])
                if pd.isna(c[worst]) or c[worst] < CORR_MIN:
                    cur.remove(worst)
                else:
                    break
            if len(cur) >= 2:
                el.iloc[i0:i1, [el.columns.get_loc(t) for t in cur]] = True
                for t in cur:
                    cor.iloc[i0:i1, cor.columns.get_loc(t)] = c[t]
    return el, cor


_B = {}


def build(include_term):
    """Discounts, gaps and z-scores for one sample definition. No returns are computed here."""
    if include_term in _B:
        return _B[include_term]
    P = load()
    days = P["days"]
    fn = cpath(f"elig_{int(include_term)}.parquet")
    if os.path.exists(fn):
        el = pd.read_parquet(fn)
    else:
        el, cor = eligibility(P, include_term)
        el.to_parquet(fn)
        cor.to_parquet(cpath(f"eligcorr_{int(include_term)}.parquet"))
    cols = list(el.columns)
    nav = P["nav"].reindex(days)[cols].mask(P["stale"].reindex(days)[cols])
    disc = np.log(P["pr"].reindex(columns=cols) / nav).where(el)
    G = group_table()
    gid = dict(zip(G.ticker, G.group))
    gap = pd.DataFrame(np.nan, index=days, columns=cols)
    nsib = pd.DataFrame(0, index=days, columns=cols)
    for g, gg in G.groupby("group", sort=False):
        mem = [t for t in gg.ticker if t in cols]
        if len(mem) < 2:
            continue
        for t in mem:
            o = disc[[x for x in mem if x != t]]
            gap[t] = disc[t] - o.median(axis=1)
            nsib[t] = o.notna().sum(axis=1)
    mu = gap.rolling(WIN, min_periods=MIN_OBS).mean().shift(1)
    sd = gap.rolling(WIN, min_periods=MIN_OBS).std().shift(1)
    z = (gap - mu) / sd.where(sd > 1e-6)
    _B[include_term] = dict(el=el, disc=disc, gap=gap, z=z, nsib=nsib, gid=gid, cols=cols)
    return _B[include_term]


# ------------------------------------------------------------------ groups, coverage
def cmd_groups():
    P = load()
    G, u, term = group_table(), S._universe().set_index("ticker"), term_flags()
    m = pd.read_csv(cpath("nav_map.csv")).set_index("ticker")
    el1, el0 = build(True)["el"], build(False)["el"]
    cor = pd.read_parquet(cpath("eligcorr_1.parquet"))
    rows = []
    for r in G.itertuples():
        t = r.ticker
        has = t in P["pa"].columns and P["pa"][t].notna().any()
        nv = t in P["nav"].columns
        e1 = el1[t] if t in el1.columns else pd.Series(False, index=P["days"])
        e0 = el0[t] if t in el0.columns else pd.Series(False, index=P["days"])
        rows.append(dict(
            group=r.group, sponsor=r.sponsor, mandate=r.mandate, ticker=t, name=u.name.get(t, ""),
            first_bar=str(P["pa"][t].first_valid_index().date()) if has else "",
            last_bar=str(P["pa"][t].last_valid_index().date()) if has else "",
            dead=bool(P["dead"].get(t, True)), has_nav=nv, nav_symbol=m.symbol.get(t, "") if nv else "",
            nav_first=m.nav_first.get(t, "") if nv else "", term_fund=term.get(t, ""),
            months_eligible_with_term_funds=int(e1.groupby([e1.index.year, e1.index.month]).first().sum()),
            months_eligible_primary=int(e0.groupby([e0.index.year, e0.index.month]).first().sum()),
            first_eligible=str(e1.index[e1.values][0].date()) if e1.any() else "",
            last_eligible=str(e1.index[e1.values][-1].date()) if e1.any() else "",
            median_nav_corr=round(float(cor[t].median()), 3) if t in cor.columns and cor[t].notna().any() else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "study226_groups.csv"), index=False)
    g = d.groupby("group", sort=False).agg(funds=("ticker", "size"), with_bars=("first_bar", lambda x: (x != "").sum()),
                                           dead=("dead", "sum"), with_nav=("has_nav", "sum"),
                                           term=("term_fund", lambda x: (x != "").sum()),
                                           eligible_any=("months_eligible_with_term_funds", lambda x: (x > 0).sum()),
                                           eligible_primary=("months_eligible_primary", lambda x: (x > 0).sum()))
    pd.set_option("display.width", 200)
    print(g.to_string())
    print("groups", len(g), "funds", len(d), "with NAV", int(d.has_nav.sum()), "dead", int(d.dead.sum()),
          "dead with NAV", int((d.dead & d.has_nav).sum()))
    print("groups with 2+ funds ever eligible: with term funds", int((g.eligible_any >= 2).sum()),
          " primary", int((g.eligible_primary >= 2).sum()))
    print("funds ever eligible: with term funds", int((d.months_eligible_with_term_funds > 0).sum()),
          " primary", int((d.months_eligible_primary > 0).sum()))
    print("NAV spikes removed:", P["spikes"])


def cmd_coverage():
    """NAV coverage and the survivor bias by year: funds trading on the last trading day of June of each year (a
    bar within the 5 days before), how many have a Yahoo NAV on that day, for (a) every listed closed-end fund in
    the study 212 list, (b) the funds of the name-defined sibling groups; groups with 2 or more funds trading vs
    2 or more with a NAV."""
    P = load()
    days, G = P["days"], group_table()
    u = S._universe()
    allt = [t for t in u.ticker if t in P["pa"].columns]
    alive = P["pa"].ffill(limit=5).notna()
    navok = P["nav"].reindex(days).ffill(limit=5).notna()
    rows = []
    for y in range(2016, 2027):
        d = days[(days.year == y) & (days.month == 6)][-1]
        a = [t for t in allt if alive.at[d, t]]
        an = [t for t in a if t in navok.columns and navok.at[d, t]]
        dead_later = [t for t in a if P["dead"][t]]
        gm = [t for t in G.ticker if t in alive.columns and alive.at[d, t]]
        gn = [t for t in gm if t in navok.columns and navok.at[d, t]]
        gg = G[G.ticker.isin(gm)].groupby("group").size()
        gg2 = G[G.ticker.isin(gn)].groupby("group").size()
        rows.append(dict(year=y, day=str(d.date()), funds_trading=len(a), with_nav=len(an),
                         pct_with_nav=round(100 * len(an) / len(a), 1), later_dead=len(dead_later),
                         later_dead_with_nav=len([t for t in dead_later if t in an]),
                         group_funds_trading=len(gm), group_funds_with_nav=len(gn),
                         pct_group_funds_with_nav=round(100 * len(gn) / max(len(gm), 1), 1),
                         groups_2plus_trading=int((gg >= 2).sum()), groups_2plus_with_nav=int((gg2 >= 2).sum()),
                         funds_in_groups_2plus_trading=int(gg[gg >= 2].sum()),
                         funds_in_groups_2plus_with_nav=int(gg2[gg2 >= 2].sum())))
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(RES, "study226_nav_coverage.csv"), index=False)
    pd.set_option("display.width", 250)
    print(c.to_string(index=False))
    m = pd.read_csv(cpath("nav_map.csv"))
    dead = pd.Series(P["dead"])
    mm = m[m.ticker.isin(dead.index)]
    print("funds with bars:", len(dead), " dead (no bar in the last 10 days):", int(dead.sum()),
          " with an accepted NAV series:", int(mm.ok.sum()), " dead with NAV:", int((mm.ok & mm.ticker.map(dead)).sum()))
    # date alignment: correlation of the daily NAV return with the price return of the same day, the day before, after
    cols = [t for t in P["nav"].columns if t not in P["muni"] and t in P["pa"].columns][:400]
    pr_, nr_ = P["pa"][cols].pct_change(fill_method=None), P["ntr"].reindex(days)[cols]
    for lag in (-1, 0, 1):
        print("corr(NAV return day t, price return day t%+d), median over taxable funds: %.3f"
              % (lag, pr_.shift(-lag).corrwith(nr_).median()))


# ------------------------------------------------------------------ quoted half-spreads
def _utc(day, hms):
    return pd.Timestamp(f"{day} {hms}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def cmd_spread():
    """Quoted half-spread (bp of the mid, median over SIP quotes 15:50-15:59) of every fund ever eligible, on the
    third Wednesday of May of each year 2017-2026 (the next trading day if closed). One request per fund and year."""
    from concurrent.futures import ThreadPoolExecutor
    P = load()
    days = P["days"]
    el = build(True)["el"]
    tick = [t for t in el.columns if el[t].any()]
    fn = cpath("spread.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "day", "quotes", "hs_bp"])
    got = set(zip(have.ticker, have.day))
    jobs = []
    for y in range(2017, 2027):
        w = pd.date_range(f"{y}-05-01", f"{y}-05-31", freq="W-WED")[2]
        d = days[days.searchsorted(w)]
        jobs += [(t, str(d.date())) for t in tick if pd.notna(P["pr"].at[d, t]) and (t, str(d.date())) not in got]
    print("quote requests", len(jobs), flush=True)

    def one(x):
        t, day = x
        try:
            q = pd.DataFrame(A.get("quotes", dict(symbols=t, start=_utc(day, "15:50:00"), end=_utc(day, "15:59:00"),
                                                   limit=10000, feed="sip"))["quotes"].get(t, []))
        except RuntimeError as e:
            print("quotes failed", t, day, str(e)[:80], flush=True)
            q = pd.DataFrame()
        hs = np.nan
        if len(q):
            q = q[(q.bp > 0) & (q.ap > q.bp)]
            hs = float(((q.ap - q.bp) / (q.ap + q.bp) * 1e4).median()) if len(q) else np.nan
        return dict(ticker=t, day=day, quotes=len(q), hs_bp=hs)
    for i in range(0, len(jobs), 200):
        with ThreadPoolExecutor(3) as ex:
            new = list(ex.map(one, jobs[i:i + 200]))
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
        have.to_parquet(fn, index=False)
        print("quotes", min(i + 200, len(jobs)), "/", len(jobs), flush=True)
    have["hs_bp"] = have.hs_bp.astype(float)
    print(have.groupby(have.day.str[:4]).hs_bp.agg(["size", "count", "median", "mean", "max"]).round(1).to_string())
    print("all:", have.hs_bp.describe().round(1).to_dict())


_HS = None


def half_spread(t, year):
    """Quoted half-spread of fund t in `year`: its sample of that year, else the fund's median, else the sample median."""
    global _HS
    if _HS is None:
        s = pd.read_parquet(cpath("spread.parquet")).dropna(subset=["hs_bp"])
        s["year"] = s.day.str[:4].astype(int)
        _HS = (dict(zip(zip(s.ticker, s.year), s.hs_bp)), s.groupby("ticker").hs_bp.median().to_dict(), float(s.hs_bp.median()))
    a, b, c = _HS
    return a.get((t, year), b.get(t, c))


# ------------------------------------------------------------------ second NAV source: Form N-CSR
def cmd_navcheck(n_funds="40"):
    """NAV per share printed in Form N-CSR / N-CSRS against Yahoo's NAV of the report date, for a random sample of
    funds (seed 226) among the funds ever eligible, three reports each (the latest, the ones nearest 2021-06 and
    2018-06). The report text is searched for two-decimal numbers within 250 characters after "net asset value",
    "NAV per" or "ending NAV"; match = Yahoo's NAV of the last trading day up to the report date is one of them
    (to the cent). Placebo: the same test with Yahoo's NAV 30 and 63 trading days earlier (chance matches)."""
    P = load()
    el = build(True)["el"]
    u = S._universe().set_index("ticker")
    tick = sorted(t for t in el.columns if el[t].any())
    rng = np.random.default_rng(226)
    samp = sorted(rng.choice(tick, size=min(int(n_funds), len(tick)), replace=False))
    nav, nd = P["nav"], P["ndays"]
    rows = []
    for t in samp:
        f = filings(u.cik[t])
        f = f[f.form.isin(["N-CSR", "N-CSRS"]) & (f.report != "") & (f.report >= "2015-06-30")].copy()
        if not len(f):
            rows.append(dict(ticker=t, note="no N-CSR in the index"))
            continue
        f["rep"] = pd.to_datetime(f.report)
        pick = {f.rep.idxmax()}
        for target in ("2021-06-30", "2018-06-30"):
            pick.add((f.rep - pd.Timestamp(target)).abs().idxmin())
        for i in sorted(pick):
            r = f.loc[i]
            url = f"https://www.sec.gov/Archives/edgar/data/{int(u.cik[t])}/{r.acc.replace('-', '')}/{r.doc}"
            txt = _sec(url, os.path.join(SECDIR, f"ncsr_{t}_{r.acc}.htm"), min_size=5000)
            if txt is None:
                rows.append(dict(ticker=t, report=r.report, form=r.form, note="document not fetched"))
                continue
            x = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", txt)))
            cand = set()
            for mm in re.finditer(r"(?i)net asset value|NAV per|ending NAV", x):
                cand |= set(re.findall(r"(?<![\d.,])(\d{1,3}\.\d{2})(?![\d%])", x[mm.end():mm.end() + 250]))
            cand = {float(c) for c in cand}
            p = nd.searchsorted(r.rep, side="right") - 1
            s = nav[t].ffill(limit=3)
            y0 = s.iloc[p] if p >= 0 else np.nan
            row = dict(ticker=t, report=r.report, form=r.form, yahoo_day=str(nd[p].date()), yahoo_nav=y0,
                       candidates=len(cand), match=bool(np.isfinite(y0) and round(float(y0), 2) in cand),
                       closest=min(cand, key=lambda c: abs(c - y0)) if cand and np.isfinite(y0) else np.nan)
            for lag in (30, 63):
                yl = s.iloc[p - lag] if p - lag >= 0 else np.nan
                row[f"placebo_{lag}"] = bool(np.isfinite(yl) and round(float(yl), 2) in cand) \
                    if np.isfinite(yl) and round(float(yl), 2) != round(float(y0), 2) else np.nan
            rows.append(row)
        print("navcheck", t, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "study226_navcheck.csv"), index=False)
    ok = d[d.candidates.fillna(0) > 0]
    print("reports read:", len(ok), "of", len(d), " funds:", ok.ticker.nunique())
    print("Yahoo NAV of the report date printed in the report: %d of %d (%.0f%%)" % (ok.match.sum(), len(ok), 100 * ok.match.mean()))
    for lag in (30, 63):
        c = ok[f"placebo_{lag}"].dropna()
        print("placebo (NAV %d trading days earlier): %d of %d (%.0f%%)" % (lag, c.sum(), len(c), 100 * c.mean()))
    print("not matched:")
    print(ok[~ok.match][["ticker", "report", "form", "yahoo_day", "yahoo_nav", "closest", "candidates"]].to_string(index=False))


# ------------------------------------------------------------------ trades
def _sim(z, ok, haspx, i0, i1, E, X):
    """Trades of one fund. z, ok (entry allowed), haspx: arrays over days. Signal days i0..i1. Returns a list of
    (signal day, entry day, exit day, reason)."""
    n, out, s, armed = len(z), [], i0, True
    while s <= i1:
        if armed and ok[s] and z[s] < -E and s + 1 < n and haspx[s + 1]:
            e = s + 1
            x, why = min(e + MAX_HOLD, n - 1), ("time" if e + MAX_HOLD <= n - 1 else "end")
            for k in range(e, min(e + MAX_HOLD, n - 1)):
                if z[k] > X:
                    x, why = k + 1, "z"
                    break
            out.append((s, e, x, why))
            armed = why != "time"
            s = max(x, s + 1)
        else:
            if not armed and z[s] > X:
                armed = True
            s += 1
    return out


def cause_flags(P):
    """Distribution cuts {ticker: [ex-dates of a regular payment more than 5% below the median of the previous
    three payments]} and rights offerings {ticker: [(first filing - 5 days, expiration + 20 days)]}."""
    dv = pd.read_parquet(cpath("divs.parquet"))
    cuts = {}
    for t, g in dv[~dv.special].sort_values("ex_date").groupby("ticker"):
        pay, last = [], None
        for d, r in zip(g.ex_date, g.rate):                       # payments split over ex-dates up to 15 days apart
            if last is not None and (d - last).days <= 15:
                pay[-1][1] += r
            else:
                pay.append([d, r])
            last = d
        c = [pay[i][0] for i in range(3, len(pay)) if pay[i][1] < 0.95 * np.median([p[1] for p in pay[i - 3:i]])]
        cuts[t] = c
    rights = {}
    fn = os.path.join(RES, "study217_rights_events.csv")
    if os.path.exists(fn):
        ev = pd.read_csv(fn, parse_dates=["exp", "first_filed"])
        for t, e, f in zip(ev.ticker, ev.exp, ev.first_filed):
            a = (f if pd.notna(f) else e - pd.Timedelta(days=45)) - pd.Timedelta(days=5)
            rights.setdefault(t, []).append((a, e + pd.Timedelta(days=20)))
    return cuts, rights


def trades(period, E, X, include_flagged=False, zsrc=None):
    """All trades of one setting with a signal day in `period`. include_flagged=False is the PRIMARY sample."""
    P = load()
    B = zsrc or build(include_flagged)
    days = P["days"]
    cols, z, gap, el, gid = B["cols"], B["z"], B["gap"], B["el"], B["gid"]
    caf = ca_flag(P) if "caf" not in P else P["caf"]
    P["caf"] = caf
    term = term_flags()
    cuts, rights = cause_flags(P) if "cf" not in P else P["cf"]
    P["cf"] = (cuts, rights)
    i0, i1 = days.searchsorted(pd.Timestamp(period[0])), days.searchsorted(pd.Timestamp(period[1]), side="right") - 1
    pa, pr, med = P["pa"], P["pr"], P["med"]
    paf = pa.ffill()
    ntri = P["ntri"].reindex(days).ffill()
    gnav = P["ntr"].reindex(days)
    rows = []
    for t in cols:
        zz = z[t].values
        if not np.isfinite(zz[i0:i1 + 1]).any():
            continue
        ok = (gap[t].notna() & (pr[t] > MIN_PX) & (med[t] > MIN_DV)).values
        if not include_flagged:
            ok = ok & ~caf[t].values if t in caf.columns else ok
        hp = pr[t].notna().values
        for s, e, x, why in _sim(np.where(np.isfinite(zz), zz, np.nan), ok, hp, i0, i1, E, X):
            if x <= e:
                continue
            lastbar = days.get_loc(pa[t].last_valid_index())
            if x > lastbar:                                       # the fund stopped trading: sold at its last close
                x, why = lastbar, "last bar"
                if x <= e:
                    continue
            ds, de, dx = days[s], days[e], days[x]
            mem = [m for m in cols if gid[m] == gid[t] and m != t and el.at[ds, m] and np.isfinite(B["disc"].at[ds, m])
                   and np.isfinite(paf.at[de, m])] if "disc" in B else B["sibs"](t, ds, de)
            if not mem:
                continue
            gross = paf.at[dx, t] / paf.at[de, t] - 1
            sib = (paf.loc[dx, mem] / paf.loc[de, mem] - 1)
            kind = "muni" if t in P["muni"] else "taxable"
            typ = float((1 + P["typ"][kind].iloc[e + 1:x + 1]).prod() - 1)
            hs = half_spread(t, de.year)
            cost = 2 * (COST_FIXED_BP + COST_HS_MULT * hs) / 1e4
            cost_s = 2 * (COST_FIXED_BP + hs) / 1e4
            row = dict(group=gid[t], ticker=t, kind=kind, sig=ds, entry=de, exit=dx, why=why, days=x - e, z=zz[s],
                       gap_sig=gap.at[ds, t], gap_entry=gap.at[de, t], gap_exit=gap.at[dx, t], n_sib=len(mem),
                       px_entry=pr.at[de, t], gross=gross, bench=float(sib.mean()), bench_type=typ, hs_bp=hs, cost=cost,
                       net=gross - float(sib.mean()) - cost, nraw=gross - cost, net_type=gross - typ - cost,
                       net_stress=gross - float(sib.mean()) - cost_s)
            # decomposition (logs, total return): change of the gap = own price - own NAV - sibling prices + sibling NAVs
            if all(m in ntri.columns for m in [t] + mem):
                row["d_own_px"] = np.log(paf.at[dx, t] / paf.at[de, t])
                row["d_own_nav"] = np.log(ntri.at[dx, t] / ntri.at[de, t])
                row["d_sib_px"] = float(np.log(paf.loc[dx, mem] / paf.loc[de, mem]).mean())
                row["d_sib_nav"] = float(np.log(ntri.loc[dx, mem] / ntri.loc[de, mem]).mean())
                g0 = gnav[[t] + mem].iloc[max(s - WIN, 0):s].mean(axis=1).abs().median()
                row["f_volnav"] = bool(abs(gnav.loc[ds, [t] + mem].mean()) > 3 * g0) if g0 > 0 else False
            row["f_term"] = bool(term.get(t))
            row["f_ca"] = bool(caf.at[ds, t]) if t in caf.columns else False
            row["f_cut"] = any(c - pd.Timedelta(days=45) <= ds <= c + pd.Timedelta(days=10) for c in cuts.get(t, []))
            row["f_rights"] = any(a <= ds <= b for a, b in rights.get(t, []))
            row["f_taxloss"] = ds.month in (11, 12)
            rows.append(row)
    T = pd.DataFrame(rows)
    if len(T):
        T = T.sort_values(["sig", "z", "ticker"]).reset_index(drop=True)
        T["year"] = T.sig.dt.year
        T["month"] = T.entry.dt.strftime("%Y-%m")
    return T


def stats(x, clusters):
    """n, mean, median, plain t, t with standard errors clustered by `clusters` (entry month), win rate."""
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


def book(T, years):
    """$10,000 book: $2,000 a position in whole shares, at most 5 open. Signals in entry-day order, the lowest z
    first on a day; a signal without a free slot is skipped; a slot sold at a close is free for a buy at the same
    close; at most one position per fund. Returns totals and the list of taken trade indices."""
    open_, taken, skipped, pnl, pnl_x, pnl_s = [], [], 0, 0.0, 0.0, 0.0
    for i, r in T.sort_values(["entry", "z", "ticker"]).iterrows():
        open_ = [(x, t) for x, t in open_ if x > r.entry]
        sh = np.floor(PER_NAME / r.px_entry) if np.isfinite(r.px_entry) and r.px_entry > 0 else 0
        if len(open_) >= MAX_POS or sh < 1 or any(t == r.ticker for _, t in open_):
            skipped += 1
            continue
        open_.append((r.exit, r.ticker))
        taken.append(i)
        pnl += sh * r.px_entry * r.nraw
        pnl_x += sh * r.px_entry * r.net
        pnl_s += sh * r.px_entry * r.net_stress
    d = T.loc[taken]
    return dict(usd_yr=pnl / years, usd_x_yr=pnl_x / years, usd_x_stress_yr=pnl_s / years, taken=len(taken),
                skipped=skipped, trades_yr=len(taken) / years, book_days=float(d.days.mean()) if len(d) else np.nan,
                avg_open=float(d.days.sum() / (252 * years)) if len(d) else 0.0), taken


def _years(period):
    return (pd.Timestamp(period[1]) - pd.Timestamp(period[0])).days / 365.25


def summarize(T, period):
    if not len(T):
        return dict(n=0)
    s = stats(T.net, T.month)
    by = T.groupby("year").net.mean()
    bk, _ = book(T, _years(period))
    out = dict(n=s["n"], funds=T.ticker.nunique(), groups=T.group.nunique(), gross=T.gross.mean(), bench=T.bench.mean(),
               cost=T.cost.mean(), net_mean=s["mean"], net_median=s["median"], t=s["t"], t_cl=s["t_cl"], win=s["win"],
               days=T.days.mean(), years_pos=int((by > 0).sum()), years=len(by),
               net_stress=T.net_stress.mean(), t_cl_stress=stats(T.net_stress, T.month)["t_cl"],
               net_vs_type=T.net_type.mean(), t_cl_type=stats(T.net_type, T.month)["t_cl"],
               raw_net=T.nraw.mean(), t_cl_raw=stats(T.nraw, T.month)["t_cl"], exit_z=float((T.why == "z").mean()))
    out.update(bk)
    return out


def passes(r):
    return bool(r.get("n", 0) > 0 and r["t_cl"] > 2 and r["years_pos"] >= 4 and r["usd_x_yr"] >= 200)


def fmt(d, pct, digits=2):
    d = d.copy()
    for c in pct:
        if c in d.columns:
            d[c] = (d[c] * 100).round(3)
    return d.round(digits)


PCT = ["gross", "bench", "cost", "net_mean", "net_median", "win", "net_stress", "net_vs_type", "raw_net", "exit_z"]


def grid(period, include_flagged):
    rows = []
    for E in ENTRIES:
        for X in EXITS:
            T = trades(period, E, X, include_flagged)
            r = dict(sample="with flagged" if include_flagged else "primary", E=E, X=X, **summarize(T, period))
            r["pass"] = passes(r)
            rows.append(r)
    return pd.DataFrame(rows)


def cmd_choice():
    """Nine settings on the choice period, PRIMARY sample and with flagged funds. Writes study226_choice.csv."""
    g = pd.concat([grid(CHOICE, False), grid(CHOICE, True)], ignore_index=True)
    g.to_csv(os.path.join(RES, "study226_choice.csv"), index=False)
    pd.set_option("display.width", 260)
    show = ["sample", "E", "X", "n", "funds", "groups", "gross", "bench", "cost", "net_mean", "net_median", "t", "t_cl",
            "win", "days", "years_pos", "net_stress", "net_vs_type", "t_cl_type", "raw_net", "usd_yr", "usd_x_yr",
            "taken", "skipped", "pass"]
    print(fmt(g, PCT)[show].to_string(index=False))


def choose(g):
    g = g[g["sample"] == "primary"]
    ok = g[g["pass"]]
    pool = ok if len(ok) else g
    r = pool.sort_values(["t_cl", "E", "X"], ascending=[False, True, True]).iloc[0]
    return r, bool(len(ok))


def cmd_freeze():
    g = pd.read_csv(os.path.join(RES, "study226_choice.csv"))
    r, any_pass = choose(g)
    fr = dict(study=226, frozen_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), E=float(r.E), X=float(r.X),
              any_setting_passes_on_choice_period=any_pass,
              note="" if any_pass else "No setting meets the pass rule on the choice period; the setting with the "
                                       "highest clustered t is frozen anyway and the confirmation is scored once.",
              choice_result={k: (None if pd.isna(r[k]) else (float(r[k]) if not isinstance(r[k], (str, bool)) else r[k]))
                             for k in g.columns},
              choice_grid_primary=json.loads(g[g["sample"] == "primary"].round(5).to_json(orient="records")),
              design=DESIGN, groups={gname: tl.split() for gname, _, _, tl in GROUPS},
              term_hand_list=sorted(TERM_HAND))
    json.dump(fr, open(FROZEN, "w"), indent=1, default=str)
    print(json.dumps({k: fr[k] for k in ["E", "X", "any_setting_passes_on_choice_period", "note", "choice_result"]}, indent=1))


def decomposition(T):
    """Mean log changes entry -> exit and the part of the gap's closing that is a relative price gain."""
    c = ["d_own_px", "d_own_nav", "d_sib_px", "d_sib_nav"]
    d = T.dropna(subset=c)
    m = d[c].mean()
    gap_tr = m.d_own_px - m.d_own_nav - m.d_sib_px + m.d_sib_nav
    return dict(n=len(d), gap_at_signal=d.gap_sig.mean(), gap_at_entry=d.gap_entry.mean(), gap_at_exit=d.gap_exit.mean(),
                gap_change_median_based=(d.gap_exit - d.gap_entry).mean(), gap_change_total_return=gap_tr,
                own_price=m.d_own_px, own_nav=-m.d_own_nav, sibling_prices=-m.d_sib_px, sibling_navs=m.d_sib_nav,
                own_discount_change=m.d_own_px - m.d_own_nav, sibling_discount_change=m.d_sib_px - m.d_sib_nav,
                relative_price=m.d_own_px - m.d_sib_px, relative_nav=m.d_own_nav - m.d_sib_nav,
                gap_closed_before_entry=(d.gap_entry - d.gap_sig).mean())


def splits(T):
    rows = []
    T = T.copy()
    fl = [c for c in ["f_cut", "f_rights", "f_taxloss", "f_volnav", "f_term", "f_ca"] if c in T.columns]
    T["f_none"] = ~T[[c for c in fl if c != "f_volnav"]].any(axis=1)
    for c in fl + ["f_none"]:
        for v in (True, False):
            d = T[T[c].fillna(False).astype(bool) == v]
            s = stats(d.net, d.month) if len(d) else dict(n=0, mean=np.nan, median=np.nan, t_cl=np.nan, win=np.nan)
            rows.append(dict(split=c[2:], value=v, n=s["n"], net_mean=s["mean"], net_median=s["median"], t_cl=s["t_cl"],
                             win=s["win"], raw_net=d.nraw.mean() if len(d) else np.nan, days=d.days.mean() if len(d) else np.nan))
    for k, d in T.groupby("kind"):
        s = stats(d.net, d.month)
        rows.append(dict(split="kind", value=k, n=s["n"], net_mean=s["mean"], net_median=s["median"], t_cl=s["t_cl"],
                         win=s["win"], raw_net=d.nraw.mean(), days=d.days.mean()))
    for k, d in T.groupby("why"):
        s = stats(d.net, d.month)
        rows.append(dict(split="exit", value=k, n=s["n"], net_mean=s["mean"], net_median=s["median"], t_cl=s["t_cl"],
                         win=s["win"], raw_net=d.nraw.mean(), days=d.days.mean()))
    return pd.DataFrame(rows)


def by_year(T, period, label):
    rows = []
    _, taken = book(T, _years(period))
    B = T.loc[taken]
    for y, d in T.groupby("year"):
        s = stats(d.net, d.month)
        b = B[B.year == y]
        sh = np.floor(PER_NAME / b.px_entry)
        rows.append(dict(period=label, year=y, n=s["n"], gross=d.gross.mean(), bench=d.bench.mean(), net_mean=s["mean"],
                         net_median=s["median"], t_cl=s["t_cl"], win=s["win"], days=d.days.mean(),
                         net_vs_type=d.net_type.mean(), raw_net=d.nraw.mean(), book_trades=len(b),
                         book_usd=float((sh * b.px_entry * b.nraw).sum()), book_usd_x=float((sh * b.px_entry * b.net).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ survivorship check without NAV
def proxy_build(all_funds):
    """z from total-return prices only: q = ln(total-return close) - median of the same over the other members of
    the name-defined group (term funds excluded, no NAV, no correlation test), z = (q - mean) / sd over the 252 days
    before. all_funds=False: members with an accepted NAV series only (the survivors the main test uses)."""
    P = load()
    days, G, term = P["days"], group_table(), term_flags()
    pa = P["pa"]
    navc = set(P["nav"].columns)
    cols = [t for t in G.ticker if t in pa.columns and pa[t].notna().any() and not term[t] and (all_funds or t in navc)]
    lp = np.log(pa[cols])
    gid = dict(zip(G.ticker, G.group))
    q = pd.DataFrame(np.nan, index=days, columns=cols)
    for g, gg in G.groupby("group", sort=False):
        mem = [t for t in gg.ticker if t in cols]
        if len(mem) < 2:
            continue
        for t in mem:
            q[t] = lp[t] - lp[[x for x in mem if x != t]].median(axis=1)
    mu, sd = q.rolling(WIN, min_periods=MIN_OBS).mean().shift(1), q.rolling(WIN, min_periods=MIN_OBS).std().shift(1)
    z = (q - mu) / sd.where(sd > 1e-6)
    el = q.notna()

    def sibs(t, ds, de):
        return [m for m in cols if gid[m] == gid[t] and m != t and np.isfinite(lp.at[ds, m]) and np.isfinite(lp.at[de, m])]
    return dict(el=el, gap=q, z=z, gid=gid, cols=cols, sibs=sibs)


def proxy_table(period, E, X):
    P = load()
    rows = []
    zt = build(False)["z"]
    for all_funds in (False, True):
        B = proxy_build(all_funds)
        T = trades(period, E, X, include_flagged=True, zsrc=B)
        if not len(T):
            continue
        T["dead"] = T.ticker.map(P["dead"])
        T["no_nav"] = ~T.ticker.isin(P["nav"].columns)
        for lab, d in [("all", T), ("fund alive today", T[~T.dead]), ("fund dead today", T[T.dead]),
                       ("fund has no NAV series", T[T.no_nav])]:
            if len(d):
                s = stats(d.net, d.month)
                rows.append(dict(universe="all funds with bars" if all_funds else "funds with NAV", trades=lab, n=s["n"],
                                 funds=d.ticker.nunique(), net_mean=s["mean"], net_median=s["median"], t_cl=s["t_cl"],
                                 win=s["win"], days=d.days.mean(), raw_net=d.nraw.mean()))
        if not all_funds:
            common = [c for c in B["cols"] if c in zt.columns]
            i0, i1 = P["days"].searchsorted(pd.Timestamp(period[0])), P["days"].searchsorted(pd.Timestamp(period[1]))
            a, b = B["z"][common].iloc[i0:i1].stack(), zt[common].iloc[i0:i1].stack()
            j = pd.concat([a, b], axis=1, keys=["proxy", "nav"]).dropna()
            print("correlation of the price-only z with the NAV-based z, fund-days %d: %.2f" % (len(j), j.proxy.corr(j.nav)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ frozen rule: tables
def frozen_tables(fr, period, label):
    E, X = fr["E"], fr["X"]
    out = {}
    T0, T1 = trades(period, E, X, False), trades(period, E, X, True)
    out["trades"] = pd.concat([T0.assign(sample="primary", period=label), T1.assign(sample="with flagged", period=label)])
    rows = []
    for lab, T in [("primary", T0), ("with flagged", T1), ("with flagged: term funds only", T1[T1.f_term]),
                   ("with flagged: corporate-action window only", T1[T1.f_ca & ~T1.f_term])]:
        r = dict(period=label, table="summary", sample=lab, **summarize(T, period))
        r["pass"] = passes(r)
        rows.append(r)
    out["summary"] = pd.DataFrame(rows)
    out["by_year"] = pd.concat([by_year(T0, period, label).assign(sample="primary"),
                                by_year(T1, period, label).assign(sample="with flagged")])
    out["splits"] = splits(T0).assign(period=label, table="split", sample="primary")
    out["decomp"] = pd.DataFrame([dict(period=label, table="decomposition", sample=lab, **decomposition(T))
                                  for lab, T in [("primary", T0), ("primary, exit on z", T0[T0.why == "z"]),
                                                 ("primary, exit after 60 days", T0[T0.why == "time"])] if len(T)])
    out["proxy"] = proxy_table(period, E, X).assign(period=label, table="price-only survivorship check")
    return out


def show_tables(o):
    pd.set_option("display.width", 260)
    show = ["sample", "n", "funds", "groups", "gross", "bench", "cost", "net_mean", "net_median", "t", "t_cl", "win",
            "days", "years_pos", "net_stress", "t_cl_stress", "net_vs_type", "t_cl_type", "raw_net", "t_cl_raw", "exit_z",
            "usd_yr", "usd_x_yr", "usd_x_stress_yr", "taken", "skipped", "trades_yr", "book_days", "avg_open", "pass"]
    print(fmt(o["summary"], PCT)[show].T.to_string())
    print(fmt(o["by_year"], ["gross", "bench", "net_mean", "net_median", "win", "net_vs_type", "raw_net"]).to_string(index=False))
    print(fmt(o["splits"], ["net_mean", "net_median", "win", "raw_net"])[["split", "value", "n", "net_mean", "net_median",
                                                                           "t_cl", "win", "raw_net", "days"]].to_string(index=False))
    dc = o["decomp"].set_index("sample").drop(columns=["period", "table"])
    print((dc.drop(columns="n") * 100).round(3).assign(n=dc.n).T.to_string())
    print(fmt(o["proxy"], ["net_mean", "net_median", "win", "raw_net"]).drop(columns=["period", "table"]).to_string(index=False))


def cmd_frozen_choice():
    """The frozen setting on the choice period with all tables (run before the commit; no confirmation data)."""
    fr = json.load(open(FROZEN))
    o = frozen_tables(fr, CHOICE, "choice")
    show_tables(o)
    for k, v in o.items():
        v.to_pickle(cpath(f"choice_{k}.pkl"))


def cmd_closecheck(n="100"):
    """Primary-exchange closing-cross print (SIP trade condition '6') on the entry and exit days of a random sample
    (seed 226) of the frozen setting's choice-period trades, against the daily bar close used in the study."""
    from concurrent.futures import ThreadPoolExecutor
    fr = json.load(open(FROZEN))
    P = load()
    T = pd.read_pickle(cpath("choice_trades.pkl"))
    T = T[T["sample"] == "primary"].sample(n=int(n), random_state=226)
    pairs = sorted(set(zip(T.ticker, T.entry.dt.strftime("%Y-%m-%d"))) | set(zip(T.ticker, T["exit"].dt.strftime("%Y-%m-%d"))))

    def one(x):
        try:
            return dict(ticker=x[0], day=x[1], cross=A._official(x[0], x[1], "close")[0])
        except RuntimeError as e:
            return dict(ticker=x[0], day=x[1], cross=np.nan)
    with ThreadPoolExecutor(3) as ex:
        d = pd.DataFrame(list(ex.map(one, pairs)))
    d["bar"] = [P["pr"].at[pd.Timestamp(a), t] for t, a in zip(d.ticker, d.day)]
    d["diff_bp"] = (d.cross / d.bar - 1) * 1e4
    d.to_csv(cpath("closecheck.csv"), index=False)
    ok = d.dropna(subset=["cross"])
    print("fund-days:", len(d), " with a closing-cross print:", len(ok), " equal to the bar close (within 0.5 bp):",
          int((ok.diff_bp.abs() < 0.5).sum()), " mean |difference| bp: %.2f  max %.1f" % (ok.diff_bp.abs().mean(), ok.diff_bp.abs().max()))
    print("without a print:", d[d.cross.isna()].ticker.value_counts().to_dict())


def cmd_confirm():
    """Scores signals 2022-01-01 .. 2026-12-31 once with the frozen setting. Refuses to run unless
    results/study226_frozen.json and this script are committed and unchanged, or if it has already been run."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in ["results/study226_frozen.json", "src/study226_sibling_cef.py"]:
        a = subprocess.run(["git", "-C", root, "log", "--oneline", "--", f], capture_output=True, text=True).stdout.strip()
        b = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", f], capture_output=True, text=True).stdout.strip()
        if not a or b:
            sys.exit(f"{f} is not committed or has changed since the commit: the confirmation is not scored")
    done = cpath("confirm_done.json")
    if os.path.exists(done):
        sys.exit("the confirmation has already been scored: " + open(done).read())
    fr = json.load(open(FROZEN))
    oc = {k: pd.read_pickle(cpath(f"choice_{k}.pkl")) for k in ["trades", "summary", "by_year", "splits", "decomp", "proxy"]}
    o = frozen_tables(fr, CONFIRM, "confirmation")
    json.dump(dict(at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"), E=fr["E"], X=fr["X"]), open(done, "w"))
    for k, v in o.items():
        v.to_pickle(cpath(f"confirm_{k}.pkl"))
    pd.concat([oc[k] for k in ["summary", "splits", "decomp", "proxy"]] + [o[k] for k in ["summary", "splits", "decomp", "proxy"]],
              ignore_index=True).to_csv(os.path.join(RES, "study226_confirm.csv"), index=False)
    pd.concat([oc["by_year"], o["by_year"]], ignore_index=True).to_csv(os.path.join(RES, "study226_by_year.csv"), index=False)
    T = pd.concat([oc["trades"], o["trades"]], ignore_index=True)
    for c in ["sig", "entry", "exit"]:
        T[c] = pd.to_datetime(T[c]).dt.strftime("%Y-%m-%d")
    T.round(6).to_csv(os.path.join(RES, "study226_trades.csv"), index=False)
    show_tables(o)
    r = o["summary"].iloc[0]
    print("\nVERDICT (primary sample, frozen E=%.1f X=%.1f): %s   n=%d  mean net excess %.3f%%  t_cl %.2f  years positive "
          "%d of %d  book $%.0f a year after costs, $%.0f a year after the benchmark"
          % (fr["E"], fr["X"], "PASS" if r["pass"] else "REJECT", r.n, 100 * r.net_mean, r.t_cl, r.years_pos, r.years,
             r.usd_yr, r.usd_x_yr))


def cmd_posthoc():
    """Checks written and run AFTER the confirmation was scored. They describe the confirmed result and cannot
    change the verdict. Confirmation-period trades of the frozen setting, PRIMARY sample:
    (1) closing-cross prints on every entry and exit day, and the result scored at those prices;
    (2) the same trades entered one day later (close of D+2) and the excess earned on the first day alone;
    (3) splits by 20-day median dollar volume and by quoted half-spread (terciles), by group;
    (4) the book against the fund-type average."""
    from concurrent.futures import ThreadPoolExecutor
    P = load()
    days, paf, pr = P["days"], P["pa"].ffill(), P["pr"]
    T = pd.read_pickle(cpath("confirm_trades.pkl"))
    T = T[T["sample"] == "primary"].reset_index(drop=True)
    fn = cpath("official.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "day", "cross"])
    got = set(zip(have.ticker, have.day))
    pairs = sorted((set(zip(T.ticker, T.entry.dt.strftime("%Y-%m-%d"))) | set(zip(T.ticker, T["exit"].dt.strftime("%Y-%m-%d")))) - got)

    def one(x):
        try:
            return dict(ticker=x[0], day=x[1], cross=A._official(x[0], x[1], "close")[0])
        except RuntimeError:
            return dict(ticker=x[0], day=x[1], cross=np.nan)
    for i in range(0, len(pairs), 200):
        with ThreadPoolExecutor(3) as ex:
            have = pd.concat([have, pd.DataFrame(list(ex.map(one, pairs[i:i + 200])))], ignore_index=True)
        have.to_parquet(fn, index=False)
        print("closing crosses", min(i + 200, len(pairs)), "/", len(pairs), flush=True)
    off = dict(zip(zip(have.ticker, have.day), have.cross))
    T["ce"] = [off.get((t, d.strftime("%Y-%m-%d")), np.nan) for t, d in zip(T.ticker, T.entry)]
    T["cx"] = [off.get((t, d.strftime("%Y-%m-%d")), np.nan) for t, d in zip(T.ticker, T["exit"])]
    T["be"] = [pr.at[d, t] for t, d in zip(T.ticker, T.entry)]
    T["bx"] = [pr.ffill().at[d, t] for t, d in zip(T.ticker, T["exit"])]
    both = T.ce.notna() & T.cx.notna()
    T["net_cross"] = (1 + T.gross) * (T.cx / T.bx) / (T.ce / T.be) - 1 - T.bench - T.cost
    rows = []

    def add(lab, d, col="net"):
        s_ = stats(d[col], d.month) if len(d) else dict(n=0, mean=np.nan, median=np.nan, t_cl=np.nan, win=np.nan)
        rows.append(dict(check=lab, n=s_["n"], net_mean=s_["mean"], net_median=s_["median"], t_cl=s_["t_cl"], win=s_["win"]))
    add("all trades, bar closes", T)
    add("closing cross on both days, bar closes", T[both])
    add("closing cross on both days, cross prices", T[both], "net_cross")
    add("no closing cross on the entry or the exit day", T[~both])
    add("closing cross on both days, stress costs", T[both].assign(ns=T.net_cross[both] - (T.net - T.net_stress)[both]), "ns")
    print("entry or exit days: %d, with a closing cross: %d; cross equals the bar close (0.5 bp) on %d"
          % (2 * len(T), T.ce.notna().sum() + T.cx.notna().sum(),
             ((T.ce / T.be - 1).abs() < 5e-5).sum() + ((T.cx / T.bx - 1).abs() < 5e-5).sum()))
    # (2) one day later
    gid = build(False)["gid"]
    cols = build(False)["cols"]
    el, disc = build(False)["el"], build(False)["disc"]
    n1, first = [], []
    for r in T.itertuples():
        e = days.get_loc(r.entry)
        x = days.get_loc(r.exit)
        mem = [m for m in cols if gid[m] == gid[r.ticker] and m != r.ticker and el.at[r.sig, m] and np.isfinite(disc.at[r.sig, m])
               and np.isfinite(paf.at[r.entry, m])]
        d1 = days[min(e + 1, x)]
        f1 = paf.at[d1, r.ticker] / paf.at[r.entry, r.ticker] - 1 - float((paf.loc[d1, mem] / paf.loc[r.entry, mem] - 1).mean())
        first.append(f1)
        n1.append(np.nan if x <= e + 1 else paf.at[r.exit, r.ticker] / paf.at[d1, r.ticker] - 1
                  - float((paf.loc[r.exit, mem] / paf.loc[d1, mem] - 1).mean()) - r.cost)
    T["first_day"], T["net_late"] = first, n1
    add("excess on the first day after the entry (no costs)", T, "first_day")
    add("entry one day later (close of D+2), same exit", T.dropna(subset=["net_late"]), "net_late")
    # (3) liquidity
    T["dv"] = [P["med"].at[d, t] for t, d in zip(T.ticker, T.sig)]
    for lab, col in [("20-day median dollar volume", "dv"), ("quoted half-spread", "hs_bp")]:
        q = pd.qcut(T[col], 3, labels=["low", "middle", "high"])
        for k in ["low", "middle", "high"]:
            d = T[q == k]
            add(f"{lab}: {k} third ({d[col].min():,.0f} to {d[col].max():,.0f})", d)
    add("dollar volume above $1,000,000", T[T.dv > 1e6])
    g = T.groupby("group").net.agg(["size", "mean"])
    print("groups: %d, with a positive mean net excess: %d; largest share of trades in one group: %.0f%% (%s)"
          % (len(g), (g["mean"] > 0).sum(), 100 * g["size"].max() / len(T), g["size"].idxmax()))
    f = T.groupby("ticker").net.agg(["size", "mean"])
    print("funds: %d, with a positive mean net excess: %d" % (len(f), (f["mean"] > 0).sum()))
    srt = T.net.sort_values()
    print("mean net excess without the best 5%% of trades: %.3f%%; without the worst 5%%: %.3f%%"
          % (100 * srt.iloc[:int(0.95 * len(T))].mean(), 100 * srt.iloc[int(0.05 * len(T)):].mean()))
    # (4) book against the fund-type average
    _, taken = book(T, _years(CONFIRM))
    Bk = T.loc[taken]
    sh = np.floor(PER_NAME / Bk.px_entry)
    usd = lambda c: float((sh * Bk.px_entry * Bk[c]).sum() / _years(CONFIRM))
    print("book, dollars a year: after costs %.0f; after costs minus siblings %.0f; after costs minus the fund-type "
          "average %.0f; at closing-cross prices where both exist (%d of %d trades), minus siblings %.0f"
          % (usd("nraw"), usd("net"), usd("net_type"), int(both[taken].sum()), len(Bk),
             float((sh * Bk.px_entry * Bk.net_cross.where(both[taken], Bk.net)).sum() / _years(CONFIRM))))
    o = pd.DataFrame(rows)
    o.to_csv(os.path.join(RES, "study226_posthoc.csv"), index=False)
    pd.set_option("display.width", 200)
    print(fmt(o, ["net_mean", "net_median", "win"]).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    globals()["cmd_" + cmd](*sys.argv[2:])
