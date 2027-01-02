# Research queue

Scope (owner, 2026-10-03): intraday and intraweek strategies only. Holding periods from minutes up to 5 trading days.
Monthly or longer holds are out of scope.

Target: about 5 studies per trading day. Each study gets a script `src/studyNN_*.py` with a docstring (question, data,
design, output), a CSV in `results/`, and a row in `src/make_report.py` with a verdict. Rules that apply to every study:
point-in-time data only, auction costs + 2.5 bp per side (quoted spreads for non-auction trades), walk-forward or a
held-out period, paired comparison against the current strategy where one exists, and a search for data errors before
believing a large result. Live constraint: the free Alpaca plan has real-time IEX data and 15-minute-delayed SIP, so a
signal needed before 15:30 must work with IEX or with data older than 15 minutes.
The daily panel has survivorship bias (only tickers alive in 2026): multi-day studies report excess returns over the
same universe's average (src/horizon_lib.py).

## Scope change (owner, 2026-11-09)
Holds of weeks to about 3 months are now allowed in addition to 1-5 day holds.

## Idea pipeline (owner asked 2026-12-19 for a better way to find experiments)
When no runnable study is listed, follow docs/IDEA_PIPELINE.md: four independent idea searches, six scoring questions,
data-access check, then pre-registered tests. At most one idea round a week. Every idea, run or not, is logged in
results/idea_log.csv.

## Running (idea round 3, started 2027-01-02; all ideas and scores in results/idea_log.csv)
- none (idea round 3 is finished; the next round may start on or after 2027-01-09)

## Cost model note (2027-01-02, from study 222)
New studies with marketable orders in regular hours report two nets: the existing model (quoted half-spread + 2.3 bp a
side) and the measured cost (0.43 x quoted half-spread + 0.1 bp a side; quoted half-spread at the open is 17-35%
below the model). The pass rule uses the existing model unless the frozen file says otherwise. Auction and
extended-hours costs are unmeasured. Tape-modeled fills of resting limit orders overstate real fills (27% executed).

## Shadows (no orders; scored from prices after the fact)
- 226F: sibling closed-end funds, frozen rule and forward pass test in results/study226F_frozen.json, entries from
  2027-01-04. Run `python src/study226_sibling_cef.py forward 2027-01-04` every trading morning before 15:30 ET
  (4-10 minutes); it updates the NAV store data/store/cef_nav/ (commit it each run, so funds that later close keep
  their history), results/study226_forward_trades.csv, _summary.csv and _signals.csv (the orders the rule would
  place at that day's close; no order is placed). The pass test is read once, at the first 30 June or 31 December
  with at least 150 closed trades (expected 2028-06-30)
  The record prices trades at the close; buying at the ask and selling at the bid 10 minutes earlier cost 0.10
  points a trade more in 2022-26 (study 226B), so read the forward result with that deducted as the cautious case
- IWM held overnight only (buy the closing auction, sell the opening auction, every night), rule fixed 2027-01-02
  after study 222's re-score (+6.5 bp a night, t 2.5, 2020-26; about zero in 2020-23): record from 2027-01-04
  against IWM buy-and-hold and T-bills at 0.5 bp a round trip; report with the quarterly 218L score
- 223: failed drug developers below net cash, frozen rule (results/study223_frozen.json), entries from 2027-01;
  rerun src/study223_biotech_net_cash.py each half year (first: 2027-07); also report the price-at-least-$1 subset
- 218L: forward record from 2027-01-04 of the limit-on-close book "20 names with the most late falls in 60 sessions,
  limit 3% below the 15:30 price" (rule in results/study218L_frozen.json). A few days after each quarter end run
  `python src/study218_loc_bids.py forward 2027-01-04 <last day of the quarter>`; the pass rule is read once, at the
  first run with at least 150 fills (expected 2027-06-30). Refresh data/local/alpaca_assets_*.parquet first so new
  listings are included
- 216: TLT last 3 trading days of each month vs T-bills; score at the start of each month (first: 2027-01-04)
- 212: 17 muni closed-end funds from the 2026-12-17 close to 2027-01-29 vs MUB; 30 small-cap losers to 2027-01-11 vs IWM
- 217A: closed-end fund rights offerings expiring from 2026-10 on (buy day 10, hold 40 days, vs the fund-type average);
  score each quarter with src/study217_cef_events.py

- Pooled reading of 216 + 217A + 212 (fixed 2026-12-26, before any new score): each leg sized as in its own study
  on $10,000, monthly excess over T-bills (216) or the leg's benchmark (212: MUB; 217A: fund-type average), summed
  in dollars. Read once after 36 months of new data (2029-12); pass if the monthly sum has t > 2 and at least 2 of 3
  years are positive. Context, not a result: the six forced-flow confirmations (212, 216, 217A, 217B, 218, 219) all
  have positive t (1.28, 2.2, 1.44, 0.6, 0.13, 0.53)

## Known errors (not fixed: paper-job files need the owner's approval)
- src/shadow.py drops any move above 40% as a split. Three dropped trades were real falls (XRPN 10-05 -42%, JAGX
  10-30 -41%, IVA 12-08 -83%). Corrected shadow results: ADR losers +3.9 bp a night (t 0.09), not +32.4; small-cap
  no-news -2.0, not +12.5
- logs/paper/equity.csv dates are one day late; fills.csv keeps only auction orders (2 rows)

## Parked
- 214 follow-up: a small real-order test of evening bids 2% below the close (a few $400 bids for 2-3 weeks,
  real fills compared with the tape model). Needs the owner's approval; no orders without it
- Later: an AI model reading filings and press releases at release time (needs an API key and a budget)
- 81: deferred (live earnings-model pipeline is a large build for ~0.1 Sharpe)

## Done
- 226B: study 226 trades re-priced at quotes 10 minutes before the close: buy at the ask and sell at the bid gives
  +1.07% over siblings a trade (t 8.5) and 7.4% a year for a long-only account in 2022-26 (T-bills 3.9%); at the
  measured cost +1.20% and 8.5%. Execution by market order near 15:50 is workable; displayed size covers 79%
- 226A audit: no error found; independent code reproduces 558 of 558 trades. Long-only account 5.7-8.2% a year in
  2022-26 vs T-bills 3.9%, 60/40 6.1%, SPY 10.3%; beats closed-end funds at equal exposure (t 2.1-2.9). Closing
  auctions are too small for a $2,000 order on 92% of days, so execution must be tested another way (226B)
- 226 Candidate: sibling closed-end fund discount gaps: frozen rule passed on 2022-26 (+1.17% net over siblings a
  trade, t 9.4, 5 of 5 years, 80% winners). Long-only book $890 a year after costs, $611 over the fund-type
  average; NAV data covers surviving funds only; audit and forward record under way
- 224 Reject: resting bids 2% below the prior close in preferred shares and baby bonds: no setting positive on
  2019-22; frozen book +0.17% a fill in 2023-26 (t 0.65); the most certain fills lose 0.27%; low prints last hours
- 225 Reject: closed-end funds removed from the YYY index: +1.72% net in 2017-21 (three-day January transitions) but
  +0.11% in 2022-26 (t 0.20, one-day changes twice a year); additions rise 1.47% before inclusion, 0.90% of it on
  the first day after the announcement
- 222 Caveat (measurement): Alpaca market orders of $250-5,000 paid 0.39-0.49 of the quoted half-spread (Rule 605
  files, 2026-08..11); liquid stocks 1.3 bp a side vs 4.4-11.7 bp in the cost model. No rejection reversed; 13 of
  18 re-scored studies have a period that changes. Resting limit orders fill 27% and are adversely selected
- 223 Reject: failed drug developers below net cash: +20.6% net over XBI per trade but t 1.27, median +0.2%, one
  trade is 74% of the dollars; 2016-21 entries lose 4.5%. Events not below net cash lose 8.1%. Forward record kept
- 220 Reject: federal awards of 5%+ of a small company's revenue: no rise after the action date that can be bought
  (2016-21 first look; civilian awards fall 3.7% over 20 days from day 3, t -2.8; Defense t 1.0); stopped before
  any confirmation run
- 218 Reject: limit-on-close bids 1% below the 15:30 price in small stocks (largest closing auctions): +1.8 bp net
  a fill at the close price and -29.1 bp at the limit in 2024-26. Lead, not pre-registered: the book of names with
  the most recent late falls, limit 3% below, +119 bp a fill at the close price (t 3.9) in crosses of about $19k
- 221 Reject: stablecoin bids at $0.985 on Alpaca's crypto book made $92 a year on $10,000 reserved, below cash interest
  ($382); the market maker's bids grew 1,000-fold in 2025-26 and no fill over $100 occurs after 2026-06
- 219 Reject: S&P 600 deletions leaving the S&P 1500, bought at the last index close and held 5 days: +4.08% net over
  IJR in 2019-23 (t 2.37) but +0.78% in 2024-26 (t 0.53); the pre-deletion fall and the overnight rebound are a
  quarter of their earlier size
- 215 Reject: insider buys above $250k filed after the close, open to close: +28.5 bp net over the universe in
  2016-19 (t 6.3) but -0.5 bp in 2026-04 to 12 (648 trades); the reaction has moved into the overnight gap
- 214 Caveat: evening bids 2% below the close pass the tape tests (+120 bp net a fill, t 2.29, 13 fills a week,
  about $11 a night on $8,000 of bids), but fills where the print was at or below the best bid earned +11 bp; the
  gain is in prints inside the spread, where the tape cannot show an Alpaca bid would fill. Real orders needed
- 217 Reject: CEF rights-offering rebound +67 bp net in 2024-26 (t 1.44, fading); liquidations too few (2.9 a year,
  +35 bp, t 0.6). Rights-offering rule kept as a no-order shadow because 2016-19 also showed it (t 2.9)
- 213 Reject: website traffic rank growth loses to its universe in 2022-26 (-0.27% a month net); the published effect
  shows in 2017-20 data and is gone since 2022
- 212 Reject: muni CEF tax-loss rebound positive in 8 of 10 years but confirmation t 1.28 (+84 bp net over MUB);
  2026 shadow recorded at the 12-17 close (17 funds), score after 2027-01-29; small-cap shadow scores 2027-01-11
- 216 Candidate: TLT in the last 3 trading days of the month passes the frozen rule (+23.9 bp a trade net over
  T-bills, t 2.2, 10 of 11 years) but is weak in 2021-26 (t 0.7) and lost 5.9% in 2026; monthly shadow from 2026-12
- 204 Reject: Wikipedia attention has no 1-5 day edge in either direction (2022-26 net Sharpe -0.98)
- 206 Reject: SMH hedge adds nothing in the confirmation (Sharpe 2.85 both); SMH's own overnight drift makes shorting it costly
- 210 Reject: 13F best ideas of skilled concentrated managers 2020-26 net Sharpe 0.53 vs SPY 0.81 (excess t -0.24);
  no setting beat SPY on 2014-19 either
- 205 Reject: option-implied signals lose on 2025-26 (frozen rule -4.2 bp a day net excess); published effects absent
- 211 Reject: study 15 insider-cluster rule loses on new filings (-395 bp vs SPY per event); $10k account -2.1%/yr vs SPY +14.2%
- 207 Reject: few published predictors survive multiple testing after 2020; 4 rebuilt survivors fail on 2024-26
- 208 Reject: ETF trend-following 2019-26 Sharpe 0.37 vs 60/40 0.70 and SPY 0.77 (smaller drawdowns only)
- 209 Reject: ETF industry momentum 2019-26 Sharpe 0.31 vs SPY 0.77, drawdown worse
- 203 Reject: limit buy at the 15:30 bid fills 92% but misses the winners; net -2.3 bp a day in 2024-26
- 201 Reject: same-time-of-day repeat, 15:30 -> close: +4.9 bp a day gross in 2024-26 vs 11 bp costs (net Sharpe -1.8)
- 202 Reject: same-time-of-day repeat, open -> 10:00: no gross return (-0.3 bp) vs 20 bp costs
- 191 tracker update 2026-10-23: 16 live nights, live -7.6%; halve on tech hardware -3.7%, skip Monday -5.7%,
  top 8 -8.6%, ensemble 5 + jump 5 -10.8%; all within noise (|t| < 0.9)
- 197 Candidate: study 71 weights (day long 0.5, day short 0.25) still best; +6.7 bp a night over 2024H2-26 (t 1.7)
- 198 Reject: regime-based day-short sizing adds nothing
- 200 Caveat: the day short is not a hedge for losing nights; the day long is the better partner
- 194 Reject: low-beta or beta-neutral blends lose most of the edge (4-17 vs 38 bp a night); losses smaller in October
- 195 Candidate: day legs held up since July (day short +40 bp a night in 2026Q3); full cycle +15 vs -3 bp in Q3
- 196 Live record: 14 nights to entry 10-19, compounded -8.3% at auction prints (10-19 night -0.6%)
- 192 Reject: ranking within sectors costs 9-24 bp a night in both periods
- 193 Reject: dispersion patterns flip; sizing rule fails on the holdout
- 190 Reject: no blend part lost much less in October; jump-only lost more with fewer tech-hardware picks
- 191 Leads only: tracker built; after 13 live nights all leads within noise of the live book (rerun weekly)
- 186 Live record: Friday 10-16 night +5.4% ($420.74); 13 nights compounded -7.75% at auction prints
- 185 Reject: rank-input retrain no better (2.22 vs 2.38 over 2024-26; 2026Q3 0.25 vs 0.34)
- 184 Reject: neither the days_to_e gap nor the beta drift explains the July-September weakness
- 187 Caveat: after past bad stretches groups and the blend returned to about normal; October is 3-4x worse than
  the 5th-percentile cut, so precedents are weak
- 189 Caveat: earlier blend drawdowns (-16% to -23%) recovered in 47-88 nights; current -22.4% over 33 nights
- 181 Caveat: only beta (spread widened) and days_to_e (unfilled Aug-Sep) drifted in 2026Q3
- 182 Caveat: 9 of 10 model scores turned negative in 2026Q3; shared weakness
- 183 Caveat: simple rules only mildly weaker in Q3 (model-side), but lost like the book in October (market-wide)
- 179 Caveat: backtest-style picks with frozen 2026Q4 models lose as much as live in October (-95 vs -102 bp)
- 180 Caveat: every model vintage is weak since July; the Q3 refit is not the cause
- 173 Reject: correlation-aware selection lowers the mean in both periods
- 175 Reject: pause rules lower the 2024-26 mean by 1.5-11 bp a night
- 174 Caveat: edge weak since July 2026 (-3 bp a night); recent 72 nights worse than any 2024-26 window (t -2.05)
- 176 Caveat: tech hardware overnight -75 bp a night in October (3rd percentile) after a strong 2026Q3
- 178 Caveat: about half the live gap is a market-wide high-beta overnight reversal; the rest is a model shortfall
  visible since July (t about -2)
- 149 Reject: monthly refits 2.33 vs quarterly 2.38 over 2024-26 at crosses (t -0.4); keep quarterly
- 166 Reject: the blend beats ensemble-only (1.88) and jump-only (2.15); no member clearly harmful
- 167 Reject: live 2:1 weight best in the choice period; keep it
- 172 Caveat: live picks 35% tech hardware (losses concentrated there); no halving or cap rule helps in both periods;
  pick correlation rising (0.21 to 0.38)
- 168 Reject: no earnings-season effect; October losses were off season
- 171 Reject: same-day news and tone filters flip sign between periods
- 159 Reject: at official crosses small-cap no-news losers 0.11 / 0.73 and live-style ADR losers 0.46 / 1.33;
  live shadow at crosses +6 bp (ADR) and -37 bp (small caps) over 10 nights
- 158 Caveat: days_to_e missing live for ~100% of names and for most Aug-Sep 2026 training rows; fixing it changes
  1.3 picks a night, +2.6 bp (t 0.75); does not explain the weak 2026Q3; fix live and rebuild before next refit
- 162 Caveat: the live losing run is about a 1-in-10 outcome (10th-14th percentile); streaks do not reliably
  predict more losses
- 164 Caveat: 12 of 13 entries and all exits ran; the 9/30 miss had known, fixed causes
- 151 Reject: rolling 2- and 3-year training windows lose to the expanding window in both periods (-0.73 / -0.45
  Sharpe at crosses over 2024-26)
- 154 Caveat: live job runs the backtest models correctly; October losses are shared by the backtest picks; bug:
  live days_to_e missing (earnings calendar grid ends the day before), changes ~1.5 picks a night; fix pending
  owner approval
- 150 Caveat: tech hardware share rise is half stock traits (more volatile, higher beta), half model refits
- 145 Reject: premarket sells at the bid lose to the cross; lead: resting limit at the last premarket trade, then
  the auction if unfilled (+20 to +30 bp in 2025H2-26 only; fills unverified)
- 139 Reject: earnings-night picks are the best picks in 2024-25H1 and weak on the holdout (late NYSE crosses);
  excluding or halving them loses in the choice period
- 142 Caveat: missing crosses negligible (2 of 6,850); live exit needs a fallback sell for cancelled market-on-open
  orders; capacity fine at $10-25k, strained at $100k
- 135 Caveat: only SPY below its 50-day average is weaker in both periods (not significant); tech hardware share
  rising (7% to 30%)
- 137 Caveat: no measurable edge decay 2024-26 (trend t -0.5); 2026Q3 the only negative quarter
- 136 Caveat: 1/3/6/12-month loss chance 27/14/6/1% at backtest returns, 39/32/25/16% at half; 50% chance of a
  -20% drawdown within a year; paper so far at the 28th percentile
- 121 Reject: overnight shorts of the blend's bottom lose on the holdout (-15 bp a night); cross pricing helps ~1 bp
- 128 Leads only: overnight persistence real (IC 0.03-0.05) but weak after costs; blend has night20; tilts fail
  on the holdout
- 133 Reject: large-cap intraday losers work only in 2025H2-26 and lower the blend's Sharpe
- 118 Leads only: ensemble top 5 + jump top 5 gives 2.57 vs 2.38 at crosses (t 0.9 / 0.4); full side-by-side lists
  are worse
- 127 Reject: score thresholds and book scaling move money out of names that still earn
- 108 Reject: 5-seed averaging +0.5 bp (t 0.2) vs single seeds (sd 0.23 Sharpe); lead: hold the 5 single-seed
  books at a fifth each (2.34)
- 113 Reject: the free-plan job already uses a ~15:45 IEX price; paid data adds nothing (-2.2 bp, t -1.2); log
  IEX vs SIP prices for the picks to confirm
- 110 Leads only: top 8 won the choice period, +3 bp (t 0.9) on the holdout; keep 10
- 112 Reject: price and volume floors lose more return than the open bias they remove
- 116 Leads only: after 7 nights ADR losers +71 bp (t 1.3), small-cap no-news -4 bp, day short +143 bp per name
  (4 sessions); recheck after 40 nights (about 2026-11-24)
- 99 Reject: gap-corrected target and weekend flag within seed noise (seed alone moves Sharpe by 0.28); combined
  is worst
- 101 Reject: every SPY/QQQ hedge lowers Sharpe (2.32 to 1.75 vs 2.38 at crosses)
- 104 Caveat: whole shares cost ~nothing (skip and replace); fractional needs continuous orders (negative); check
  the broker's pattern-day-trader status before the day short in a $10k account
- 107 Caveat: after 30% tax, free plan: $9.1k / $14.8k / $3.4k a year on a fresh $10k (backtest returns); $99 plan
  pays off above ~$12.5k-25k
- 106 Caveat: ensemble-only scoring took 92 s (orders 15:47:50); blend scoring time not logged (job waits to 15:55);
  log it before going live
- 95 Reject: ETF overnight legs positive in 2024+ only and lower the blend's Sharpe; filters fail (its hedge gain
  was a cost sign error, see 101)
- 97 Reject: weekend-only model and Friday skip rules fail on 2025H2-26; weekend flag +2 to +6 bp (lead for retrain)
- 94 Caveat: at official crosses the blend is 2.48 / 2.27 / 2.38 (was 2.80 / 2.91 / 2.85); day legs still add
  (+0.12 short, +0.16 long, +0.29 both); bias only at the open and mostly in the picks; variant rankings unchanged
- 96 Leads only: quarterly expiration nights strong in 2025H2-26 (+286 bp vs other nights, 5 nights); closing
  price pressure reverses overnight but is known only after 16:00
- 98 Reject: closing-auction share -7 bp decile spread, below costs; no blend gain
- 88 Caveat: panel open = first trade, 3.5 / 12 bp above the official cross for the picks, so overnight backtests
  are too high by that much (blend roughly 2.6 / 2.2); no trading use of the post-open fall survives
- 78 Reject: insider inputs add nothing reliable to the day model, blend or pooled model; purchases disclosed
  before the open +7 then +20 bp in the day (unstable); EDGAR Atom feed ~40 s latency
- 90 Reject: nothing known at 15:45 predicts the 2%+ losing nights in both periods (98 rules, logistic AUC 0.56);
  lead: halve when any pick is tech hardware (found after seeing the holdout)
- 91 Reject: volatility-scaled weights lose on 2024-25H1; book scaling +0.08 on holdout at 84% size (t 1.1)
- 92 Reject: sector, tech-hardware and correlation caps do not hold on the holdout; live industry cap is neutral
- 89 Done as a tool: src/week_dayshort.py scores the paper day short at fills and at auction prints each week
- 83 Candidate: day-session long model loses only ~2 bp/day with SIP data cut at 09:10 (free plan); cycle Sharpe
  2.82 / 3.21 vs 2.80 / 3.31; IEX trades add nothing reliable; needs opening-auction entry (live account)
- 85 Caveat: day short works only entered in the opening auction; picks fall 18 bp by 09:31 and 33 bp by 09:35, so
  the paper timing (09:31 entry) loses 45-52 bp a name; covering at 15:55 is fine on price
- 86 Reject: stops on the day short cost more mean than they save; only a loose 8% name stop is neutral
- 87 Reject: selling longs after the open loses 15-35 bp a name before costs; keep the opening auction
- 48 Reject: S&P additions' gain is the untradable announcement-night jump; candidate lists do not predict
- 49 Reject: short-squeeze setups fail out of sample; short volume adds nothing to the overnight rise
- 52 Reject: cross-asset lead-lag for sector ETFs below costs; no rule beats SPY
- 57 Reject: fundamental-similarity pairs gross 4-16 bp vs ~17 bp costs
- 71 Candidate: blend + half-size day long + quarter-size day short, Sharpe 2.80 / 3.31 vs 2.42 / 2.91; margin and
  premarket data needed
- 76 Reject: reaction cohorts help 2022-23 only; per-cohort models unstable; ensemble gain not significant
- 72 Reject: pre-registered drop-short rule loses in 2024-26; effect only in hard-to-borrow names (needs borrow data)
- 82 Caveat: Yahoo spin-off scale errors cancel in returns; no result changes; cent-rounded penny prices make the
  blend backtest slightly conservative (2.85 -> 2.93 corrected)
- 50 Reject: calendar windows do not beat SPY after costs; pre-holiday day +18-21 bp but only ~9 days a year
- 79 Reject: after-hours spreads (~3%) erase the insider-filing jump; tight-spread subset tiny
- 46 Reject: pre-earnings drift only in 2024-26 (+20 bp/5 days, +35 with target raises); recheck in 2027
- 63 Reject: industry lead-lag 1-3 bp gross vs ~26 bp costs
- 64 Reject: last-hour continuation, volume surges and last-30-minute re-ranking add nothing after costs
- 80 Candidate: earnings-night model holds at 15:45 (long-only liquid Sharpe 1.24 vs 1.37 with close inputs);
  adds ~0.1 Sharpe to the blend at 25% on report nights; shorts lose
- 77 Candidate: earnings-event model for the reaction overnight, Sharpe 0.9-2.2 in all periods with close inputs;
  falls to 0.2-0.5 with previous-day inputs, so it needs the 15:45 rebuild (study 80); pre-report session rejected
- 75 Candidate (weak): insider buys after after-close filings +14-20 bp next session (t 3-5, both periods), thin after
  costs; Congress, 13D, sells, earnings link rejected
- 74 Reject: no pre-report day-session pattern survives out of sample; leads: target raises before report, Fridays
- 73 Reject: fixed top 10 beats variable counts in the selection period; jump threshold (~9 names) a lead
- 70 Reject: shorting the biggest overnight gainers in the day session is weak (Sharpe ~0.6, about zero in 2020-23)
- 44 Reject: no 1-5 day reversal after drops; no-news drops keep falling
- 67 Candidate: blend + half-size day-session long model, Sharpe 2.56 / 3.09 vs 2.41 / 2.91; margin needed
- 69 Reject: second-night re-entry lowers Sharpe (2.35 vs 2.85)
- 59 Reject: guidance-cut and earnings-reaction filters do not improve the blend
- 65 Leads only: Monday-night entries weakest in both periods but still positive; skipping: Sharpe 2.97 vs 2.85
- 61 Reject: opening-30-minute momentum gone in 2024-26; cross-section far below costs
- 62 Reject: gap fills/continuations lose after costs; premarket gap-up >10% short at the open is the only
  consistent cell (borrow-limited; part of study 70)
- 53 Reject: holding longer loses in each day session; picks rise at night and fall in the day for several days
- 68 Candidate: day-session short of the picks (easy to borrow) +20-26 bp/day; with the overnight blend at quarter
  size Sharpe 3.04 vs 2.85; shadow-tracked (shadow.py day_short)
- 39 Reject: weekly ML weak (t up to 1.3); fundamentals/analyst inputs made it worse
- 60 Candidate: day-session long model 4-21 bp/day net, Sharpe 0.4-1.3 (2024-26); test combined with the overnight blend
- 40 (20-day ML) stopped: out of scope
- 41 Reject: no announcement drift; at 1-5 days nothing above costs; guidance cuts trail later (avoid filter)
- 42 Reject: no post-earnings drift; worst earnings reactions keep falling for days (avoid filter)
- 43 out of scope (monthly): low EV/sales top 20 strong in 2020-23, weak in 2024-26

## Next (intraday: open to close, or within the session)
- (done) 60: day-session long model (buy at the opening auction, sell at the closing auction) with all inputs: price,
  news since the previous close, analyst targets, fundamentals, premarket move; long side only (study 29 found the
  short side works only in hard-to-borrow names)

- (2026-12-26 check, 51 nights: +17 bp a night vs the live book, t 0.89; not decidable before about 2027-03)
  93: fresh test of "halve the book when any pick is tech hardware" (study 90 lead) on nights after 2026-10-08,
  scored from the paper picks at auction prints; decide in 2027 Q1


- 100: skip Monday-night entries as a pre-registered forward test (study 65 lead; at crosses 2.55 vs 2.38)

- 109: the round-2 idea search reports that FINRA retired the pattern-day-trader rule on 2026-06-04 (Regulatory
  Notice 26-10, Alpaca post "FINRA Retires the PDT Rule"); owner to confirm in the Alpaca dashboard before relying on it

- 117: log the IEX last trade and the SIP 15:45 price for each night's picks in the paper job (needs owner approval;
  study 113 assumed they match)

- 134: forward test (paper picks, auction prints) of the concentration leads: ensemble top 5 + jump top 5 (118) and
  blended top 8 (110), alongside 93 and 100; decide in 2027 Q1

- 143: live-account exit design: market-on-open sells plus a 09:45 check that sells any position still open
  (Alpaca cancels unfilled market-on-open orders); needed before going live, not for paper

- 155: paper test of the premarket resting limit sell (study 145 lead): measure real fill rates vs the cross; a
  paper-job change, needs owner approval

- 156: fix the live earnings-calendar gap (src/ml_features.py earnings_features grid ends the previous day, so
  reports dated today or later are dropped) and check the same gap in the 2026Q3 training rows (days_to_e missing
  for 84-99% of Aug-Sep 2026 rows); a paper-job change, needs owner approval
- 157: log the live feature rows for the picks each night (study 154 could not rebuild exact inputs)


- 81: live shadow of the earnings-night model (study 80): train on all events, score tonight's reporters at 15:45
  in shadow.py, long-only top quintile, scored at official prints
