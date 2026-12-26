# Idea pipeline

How new experiments are found when `RESEARCH_QUEUE.md` has no runnable study. Written 2026-12-19 after 211 studies,
almost all rejected.

## Why the first 211 studies failed

| Cause | Studies (examples) | Lesson |
|---|---|---|
| Trading costs larger than the gross effect | 4-7, 61-64, 201-203 | Intraday effects of a few bp cannot pay 10+ bp round trips |
| Published effect has decayed | 2, 42, 205, 207 | A signal in a well-known paper on liquid stocks is already traded |
| The "edge" was a sector or factor bet | overnight blend (172, 206), 210 | High backtest Sharpe came from chip-stock and growth exposure |
| Best of many variants, then failed on new data | 12, 15 -> 211, 90 | A rule picked from hundreds of variants needs fresh data before it counts |
| Benchmark beat it | 208, 209, 210 | Anything multi-week must beat SPY, not zero |

Common factor: almost every study traded liquid US stocks (about 2,500 names with a price above $5 and more than $5M
traded a day; studies 61, 133, 201-205 and 207 used the 500 most traded) or major ETFs, using public daily data. That
is the part of the market where large funds compete hardest. A $10,000 account has no advantage there.

## Where a $10,000 account can have an advantage

1. **Trades too small for funds.** Odd-lot tender offers, tiny closed-end funds, micro-cap stocks, small merger deals.
   A fund cannot put $50M into them, so the mispricing can persist.
2. **Forced or rule-bound sellers and buyers.** Tax-loss selling, index deletions, fund liquidations, spin-off
   recipients who must sell, ETF rebalances with published rules.
3. **Being paid to wait or hold risk.** Discounts that close on a known date, deal spreads, yield to a redemption date.
4. **New data.** A source that did not exist 3 years ago has not been tested by 20 years of papers.

## The pipeline (run when the queue is empty)

1. **Generate from four independent lenses.** One fresh agent per lens, each given the list of tested studies and told
   to propose only ideas that are not variants of them:
   - special situations that only work at small size;
   - research published or posted in the last 2 years (SSRN, arXiv q-fin, Quantpedia, practitioner blogs);
   - forced flows and market mechanics with published rules and dates;
   - inversion of our own results (effects that were reliably negative, or reliably present before costs).
2. **Score every idea on six questions** (0-2 points each; run only ideas scoring 9 or more):
   1. Who is on the other side, and why do they keep losing or paying?
   2. Does it stop working above roughly $1M of capital? (If no, funds already do it.)
   3. Is the expected gross gain per trade at least 3x the round-trip cost?
   4. Is the data reachable from this container, with at least 5 years of history or a clean fresh period?
   5. Is it clearly not a variant of a rejected study?
   6. Can Alpaca execute it with $10,000 (cash account preferred)?
3. **Check data access before writing a study.** One real request per source. An idea whose data cannot be fetched is
   parked with the reason.
4. **Pre-register and test once.** Settings chosen on the older period, frozen in `results/studyNN_frozen.json`,
   confirmed once on the newer period. Multi-week ideas must beat SPY (or T-bills for market-neutral ideas).
5. **Record every idea**, including the ones not run, in `results/idea_log.csv` with its score and reason, so later
   rounds do not repeat them.

## Rules

- No orders and no change to the paper jobs from this pipeline.
- A study that passes goes to a paper shadow first, never straight to real money.
- Expect most ideas to fail. The pipeline's output is a clear verdict per idea, not a guaranteed strategy.
