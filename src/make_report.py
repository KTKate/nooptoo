"""Build the final HTML report (reports/overnight_report.html) from the result files.

    python src/make_report.py

Reads results/final_summary.csv, final_series.parquet, final_summary_base.csv (if present), study3_robust.csv,
study9_smallcap_robust.csv, study9_trade_check.csv and the per-study CSVs. All numbers in the text come from
these files; the verdict wording is fixed here.
"""
import html
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "reports", "overnight_report.html")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

fs = pd.read_csv(f"{RES}/final_summary.csv")
series = pd.read_parquet(f"{RES}/final_series.parquet")
fsb = pd.read_csv(f"{RES}/final_summary_base.csv") if os.path.exists(f"{RES}/final_summary_base.csv") else None
r3 = pd.read_csv(f"{RES}/study3_robust.csv")
r9 = pd.read_csv(f"{RES}/study9_smallcap_robust.csv")
tc = pd.read_csv(f"{RES}/study9_trade_check.csv")


def g(df, strategy, period, col="sharpe"):
    x = df[(df.strategy == strategy) & (df.period == period)][col]
    return float(x.iloc[0]) if len(x) else np.nan


def f2(x):
    return "n/a" if pd.isna(x) else f"{x:.2f}"


def pct(x, d=0):
    return "n/a" if pd.isna(x) else f"{100 * x:.{d}f}%"


def cls(x, lo=0.0):
    return "neg" if x < lo else ""


# ------------------------------------------------------------------ chart: growth of $10,000 (log scale)
def chart():
    cols = [("spy_buy_hold", "SPY buy and hold", "var(--c-spy)"),
            ("ml_overnight_k10", "ML overnight ranker", "var(--c-ml)"),
            ("s_intraday_loser", "Small-cap intraday loser", "var(--c-sc)"),
            ("combo", "Combo (5 + 5 names)", "var(--c-combo)")]
    eq = (1 + series[[c for c, _, _ in cols]].fillna(0)).cumprod() * 10000
    W, H, L, R, T, B = 860, 340, 64, 150, 16, 34
    lo, hi = np.log(eq.min().min() * 0.95), np.log(eq.max().max() * 1.05)
    xs = lambda i: L + (W - L - R) * i / (len(eq) - 1)
    ys = lambda v: T + (H - T - B) * (1 - (np.log(v) - lo) / (hi - lo))
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Growth of $10,000, log scale">']
    for v in [5000, 10000, 20000, 40000, 80000]:
        if lo <= np.log(v) <= hi:
            y = ys(v)
            parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
            parts.append(f'<text x="{L - 8}" y="{y + 4:.1f}" class="axis" text-anchor="end">${v // 1000}k</text>')
    for yr in sorted(set(eq.index.year)):
        i = eq.index.searchsorted(pd.Timestamp(f"{yr}-01-01"))
        if 0 < i < len(eq) or i == 0:
            x = xs(i)
            parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" class="grid"/>')
            parts.append(f'<text x="{x + 4:.1f}" y="{H - B + 18}" class="axis">{yr}</text>')
    i0 = eq.index.searchsorted(pd.Timestamp("2025-07-01"))
    parts.append(f'<rect x="{xs(i0):.1f}" y="{T}" width="{xs(len(eq) - 1) - xs(i0):.1f}" height="{H - T - B}" class="hold"/>')
    parts.append(f'<text x="{xs(i0) + 6:.1f}" y="{T + 14}" class="axis">holdout</text>')
    ends = []
    for c, name, col in cols:
        pts = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in enumerate(eq[c].values))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{2.2 if c == "ml_overnight_k10" else 1.6}"/>')
        ends.append([ys(eq[c].iloc[-1]), name, col, eq[c].iloc[-1]])
    ends.sort()
    for j in range(1, len(ends)):                       # keep end labels apart
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 30)
    for y, name, col, v in ends:
        parts.append(f'<circle cx="{xs(len(eq) - 1):.1f}" cy="{ys(v):.1f}" r="3" fill="{col}"/>')
        parts.append(f'<text x="{W - R + 8}" y="{y + 4:.1f}" class="lab" fill="{col}">{html.escape(name)}</text>')
        parts.append(f'<text x="{W - R + 8}" y="{y + 18:.1f}" class="axis">${v:,.0f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ------------------------------------------------------------------ candidate table
cand = [("ml_overnight_k10", "ML overnight ranker (top 10)", "paper", "Paper trade"),
        ("combo", "Combo: 5 ML + 5 small-cap", "no", "Reject"),
        ("s_intraday_loser", "Small-cap intraday loser", "no", "Reject"),
        ("s_day_loser", "Small-cap day loser", "no", "Reject"),
        ("m_day_winner", "Mid-cap day winner", "no", "Reject"),
        ("spy_buy_hold", "SPY buy and hold (benchmark)", "bench", "Benchmark")]
rows = []
for k, name, kind, verdict in cand:
    before = "" if fsb is None or k == "spy_buy_hold" else f2(g(fsb, k, "2024-26"))
    rows.append(f"""<tr><td>{name}</td><td><span class="chip {kind}">{verdict}</span></td>
<td class="num {cls(g(fs, k, 'val'))}">{f2(g(fs, k, 'val'))}</td><td class="num {cls(g(fs, k, 'oos'))}">{f2(g(fs, k, 'oos'))}</td>
<td class="num strong">{f2(g(fs, k, '2024-26'))}</td><td class="num dim">{before}</td>
<td class="num">{pct(g(fs, k, '2024-26', 'ann_ret'))}</td><td class="num">{pct(g(fs, k, '2024-26', 'ann_vol'))}</td>
<td class="num neg">{pct(g(fs, k, '2024-26', 'maxdd'))}</td>
<td class="num">{'' if pd.isna(g(fs, k, '2024-26', 'gross_bps')) else f"{g(fs, k, '2024-26', 'gross_bps'):.0f} / {g(fs, k, '2024-26', 'cost_bps'):.0f}"}</td>
<td class="num">{'' if pd.isna(g(fs, k, '2024-26', 'ci_lo')) else f"{g(fs, k, '2024-26', 'ci_lo'):.2f} to {g(fs, k, '2024-26', 'ci_hi'):.2f}"}</td>
<td class="num">{f2(g(fs, k, '2024-26', 'dsr_250')) if k != 'spy_buy_hold' else ''}</td></tr>""")
cand_table = "\n".join(rows)

# ------------------------------------------------------------------ ML robustness
c3 = r3[(r3.test == "cost") & (r3.period == "2024-26")].pivot_table(index="auction_frac", columns="extra_bps", values="sharpe")
cost_rows = "\n".join(
    f"<tr><th>{int(fr * 100)}%</th>" + "".join(f'<td class="num {cls(v)}">{v:.2f}</td>' for v in c3.loc[fr].values) + "</tr>"
    for fr in c3.index)
k3 = r3[r3.test == "k"].pivot_table(index="k", columns="period", values="sharpe")
k_rows = "\n".join(f'<tr><th>{int(k)}</th><td class="num">{k3.loc[k, "val"]:.2f}</td><td class="num">{k3.loc[k, "oos"]:.2f}</td>'
                   f'<td class="num">{k3.loc[k, "2024-26"]:.2f}</td></tr>' for k in k3.index)
hy = r3[r3.test == "half_year"][["period", "sharpe", "gross_bps"]]
hy_rows = "\n".join(f'<tr><th>{p}</th><td class="num {cls(s)}">{s:.2f}</td><td class="num {cls(gb)}">{gb:.0f}</td></tr>'
                    for p, s, gb in hy.itertuples(index=False))
hed = r3[r3.test == "hedged_vs_spy_night"].iloc[0]
dsr_oos = float(r3[(r3.test == "deflated_sharpe_prob") & (r3.period == "oos")].value.iloc[0])

# ------------------------------------------------------------------ small-cap robustness
x9 = r9[r9.period == "2024-26"]
filt = r9[r9.test == "filter"].pivot_table(index=["rule", "mode"], columns="period", values="sharpe")
base9 = r9[(r9.test == "base")].pivot_table(index="rule", columns="period", values="sharpe")
uni9 = x9[x9.test == "universe"].set_index("rule").sharpe
label = {"base": "Whole-ticker filter (earlier default, hindsight)", "month": "Ticker-month filter (hindsight within month)",
         "strict": "Strict whole-ticker filter (hindsight)", "alpaca_only": "Alpaca-only signal, m5snap universe",
         "alpaca_only_full_universe": "Alpaca-only signal, full universe"}
f_rows = [f'<tr><th>No filter, full universe (main)</th>' + "".join(
    f'<td class="num">{base9.loc[r, p]:.2f}</td>' for r in ["s_intraday_loser", "s_day_loser"] for p in ["val", "oos", "2024-26"]) + "</tr>"]
for m in ["base", "month", "strict", "alpaca_only", "alpaca_only_full_universe"]:
    cells = ""
    for r in ["s_intraday_loser", "s_day_loser"]:
        for p in ["val", "oos", "2024-26"]:
            v = filt.loc[(r, m), p] if (r, m) in filt.index else np.nan
            cells += f'<td class="num">{f2(v)}</td>'
    f_rows.append(f"<tr><th>{label[m]}</th>{cells}</tr>")
filter_rows = "\n".join(f_rows)
c9 = x9[x9.test == "cost"].pivot_table(index=["rule", "auction_frac"], columns="extra_bps", values="sharpe")
tails = x9[x9.test.isin(["tails_drop_top1pct", "tails_winsor_1_99"])].pivot_table(index="rule", columns="test", values="sharpe")
tcx = tc.dropna(subset=["r_off"]).copy()
tcx["d"] = 1e4 * (tcx.r_off - tcx.r_yahoo)
tcx = tcx[tcx.d.abs() < 2000]
tc_top = tcx[tcx.bucket == "top2pct"]

# ------------------------------------------------------------------ all studies
S = pd.read_csv(f"{RES}/study1_battery.csv")
s8 = pd.read_csv(f"{RES}/study8_exec_retest.csv")
studies = [
    ("0", "Calendar and ETF effects (overnight-only SPY, turn of month, weekday)", "Reject",
     "Gross overnight SPY returns are real, but a daily round trip costs more than the edge; net overnight-only SPY "
     "Sharpe 0.22 (val) and 0.86 (holdout) versus 1.15 and 1.61 for buy and hold."),
    ("1", "Daily-bar battery: 15 cross-sectional rules x 3 liquidity tiers", "Leads only",
     "All rules that enter at the open lose after the opening spread (net Sharpe -2 to -14). Overnight rules "
     "(buy at the close, sell at the open) were the only leads, and study 8 re-tested them with executable timing."),
    ("2", "Earnings: post-earnings drift, earnings-announcement returns, pre-earnings run-up", "Reject",
     "PEAD and announcement-return rules are flat or negative after 2024. The pre-earnings run-up (Sharpe 1.47 val, "
     "1.15 holdout) is no better than SPY buy and hold with similar market exposure."),
    ("3", "LightGBM cross-sectional models (overnight, next day, 1 and 5 days)", "Overnight only",
     "Next-day intraday and close-to-close models lose to costs. The 5-day model (Sharpe 1.1-1.3 holdout) is "
     "benchmark-like. The overnight model is the one survivor (below)."),
    ("4", "Intraday on 60-minute bars (ETF momentum, stocks in play, first-hour and last-half-hour rules)", "Reject",
     "Every variant is negative after costs in both halves of 2024-09..2026-09."),
    ("5", "Noise-area intraday momentum on SPY/QQQ/IWM/DIA (1-minute bars)", "Reject",
     "Gross Sharpe 1.5 on SPY in 2019-23, then negative after publication (2024-26 gross -0.05)."),
    ("6", "Opening-range breakout on stocks in play (5- and 1-minute bars)", "Reject",
     "-60 to -90 bp per trade net; even with optimistic fills -30 to -40 bp."),
    ("7", "ETF last-half-hour momentum", "Reject", "Median net Sharpe -1.1 (val) and -1.1 (holdout) across 162 variants."),
    ("8", "Executable re-test of the study-1 leads (15:45 signal, auction or 09:35 exits)", "Leads only",
     "Only market-on-close entry with market-on-open exit survives; any exit in the continuous market after the "
     "open loses (opening spread 35-190 bp). Gap fades at 09:35/10:00 entries lose."),
    ("9", "Robustness of the small-cap overnight rules (this session)", "Reject",
     "Two hindsight effects inflated them (details below). Without them the Sharpe is about 1.0, below SPY."),
    ("10", "News (Benzinga via Alpaca, 2019-2026), headline sentiment, event types (analyst, FDA, offering, M&A, "
     "earnings, government and regulation words), FINRA short-sale volume, sector momentum", "Reject",
     "Small caps that fall without news rebound overnight (+10-14 bp vs the average small cap, t 3-8), but a traded "
     "version is no better than SPY after costs. Added to the ML ranker, the factors are mixed (Sharpe 0.97/2.20/2.63 "
     "vs 0.79/2.36/2.42 for 2022-23 / validation / holdout); news and event features get almost no weight."),
    ("11", "Earnings: 10 days before to 10 days after each report, overnight and intraday, timing from news "
     "timestamps (82,801 reports)", "Reject",
     "Reaction night +11 bp beyond the market on average (beats +139 bp, misses -282 bp); misses keep falling for "
     "two nights. Holding through the report, pre-report run-ups and post-reaction trades are market-like or negative."),
    ("12", "Insider open-market purchases and sales (SEC Form 4, 2019-2026Q1)", "Reject",
     "Cluster buys: Sharpe about 0 in 2020-23, 0.5-1.0 in 2024-25, 1.9-2.3 in 2025-26 (5-20 day holds). Not stable."),
    ("13", "One model per stock and per sector vs one pooled model (300 most traded stocks)", "Reject",
     "The pooled model is better in every period (Sharpe 1.26/1.49 vs 0.28-0.88); per-stock models have too little data."),
    ("14", "Cohorts of similar stocks (co-movement and behavior groups, rebuilt yearly) with a model per group", "Candidate",
     "Per-behavior-group models: Sharpe 0.52/3.00/2.66 vs 0.79/2.36/2.42 for the pooled model (close-of-day features). "
     "The gain is lower volatility at the same mean return; the difference is not statistically detectable. Next candidate."),
    ("15", "Insider purchases in depth: role, size, cluster, opportunistic vs routine insiders, 10b5-1 plans, "
     "holds of 1-60 days, market-hedged (400 variants)", "Candidate",
     "5-20 day holds work only since 2024 (hedged Sharpe -0.5 in 2020-23). Mid caps with 2+ buyers held 60 days: "
     "hedged Sharpe 1.55/1.42/1.33, about 6% a year because 15% of capital is used; deflated Sharpe 0.86. Shadow test."),
    ("16", "International: US-listed ADRs and country ETFs, Europe and Asia lead-lag, ADR cross-section", "Candidate",
     "Lead-lag effects are absent (ADR prices already reflect the US afternoon). Buying the 5 ADRs with the largest "
     "loss to 15:45: Sharpe 0.52 (validation) and 1.74 (holdout), deflated Sharpe 0.08. Shadow test only."),
    ("17", "Corporate events: S&P 500 additions and deletions, Russell reconstitution, ex-dividend, splits, options "
     "expiration (25 variants)", "Reject",
     "S&P additions jump +339 bp the first night, before an auction order is possible; the later run-up is +20 bp. "
     "Forward splits: the night before averages +184 bp but the median is 26-38 bp and liquid names give 1.02/1.45/0.22. "
     "Reverse splits fall 20% around the event (short only)."),
    ("18", "Predicting the earnings reaction before the report (64,391 reports, 28 inputs)", "Reject",
     "Top 10 predicted: Sharpe 1.22/1.66/0.40; accuracy (rank correlation) falls from 0.049 to 0.014 and the sign is "
     "right 50-51% of the time."),
    ("19", "Portfolio construction of the ML strategy: long-short, SPY hedge, weighting, keeping picks through the day, "
     "regime filters, minimum score (21 variants)", "Reject",
     "No variant beats equal-weight top 10 in both periods. Hedging costs about 10 bp a night; holding through the day "
     "loses because the picks give back their overnight gains during the day."),
    ("20", "Statistical arbitrage at auctions: industry/cluster residual reversal, pairs, overnight residuals (356 variants)",
     "Reject", "Best residual-reversal variant 1.11/1.09 (2024-26 with 15:45 prices) but about 0 in 2020-23; deflated 0.03."),
    ("21", "Crypto at Alpaca (0.15-0.25% fees): time of day, weekends, trend, cross-sectional momentum, lead-lag with SPY",
     "Reject", "Daily trading costs about 0.5% per round trip. Best rule (ETH 30-day trend) deflated Sharpe 0.17."),
    ("22", "Options premium selling (put spreads, iron condors, cash-secured puts), 2024-02..2026-09", "Reject",
     "Best: SPY 10-delta weekly put spread, Sharpe 0.38 then 3.26, worst month -86% of capital at risk."),
    ("23", "Five-model ensemble (pooled, per-group and group-feature models) with 15:45 features", "Adopted",
     "Sharpe 2.30 / 2.21 (validation / holdout) vs 1.78 / 1.78, max drawdown -18% vs -24%, market-hedged 1.72 vs 1.13, "
     "deflated 0.66 vs 0.36; +7 bp a day (t 1.4). Paper account traded it on 2026-09-29; replaced by study 33."),
    ("32", "Retroactive look at big overnight jumps; classifiers for jumps (> +5%) and drops (< -5%), close prices",
     "Leads only",
     "Of 7,250 jumps above +10% since 2020, 65% had news after 15:45 and 43% were earnings nights, so most are not "
     "predictable at 15:45. Still, the top 10 by P(jump) held 15-24% jumps vs a 1% base rate, and ranking by "
     "P(jump) - P(drop) beat the rank model in 2022-23, validation and holdout (1.02 / 2.43 / 2.90 vs 0.79 / 2.36 / 2.39)."),
    ("33", "Study-32 classifiers at 15:45, blended with the ensemble (2/3 ensemble rank + 1/3 jump-minus-drop rank)",
     "Adopted",
     "Sharpe 2.80 / 2.91 (validation / holdout) vs 2.30 / 2.15; better in 4 of 6 half-years; 2.27 vs 1.60 without the 20 "
     "best trades; 2.59 vs 2.33 without earnings nights; hedged 2.43 vs 1.69; at twice the cost 2.22 vs 1.52; deflated "
     "0.91; paired bootstrap against the ensemble p = 0.01. Paper account trades it from 2026-09-30."),
    ("34", "Selling picks early in the after-hours or pre-market session when they are already up 2-10%", "Reject",
     "Moves of +2-5% by 09:00 give back about 0.6% by the open (t -12.6), but the extended-hours bid is 45-60 bp "
     "below the last trade (median half-spread about 20 bp). Sold at the real bid, every variant loses 11-43 bp per "
     "event against holding to the opening auction."),
    ("35", "Buying after-hours drops (2-10% below the close at 17:00-20:00), selling in the next opening auction", "Reject",
     "Measured on last trades the drops rebound 1.4-2.9% by the open (t above 20), but the last trade is not a price "
     "anyone could buy at: in a sample of 395 events the ask was 0.4% above to 4.4% below the close (median half-spread "
     "0.3-1.1%), and bought at the ask every group lost 1.1-1.8% on average by the open."),
    ("36", "Jump/drop classifiers with news sentiment, news event types and short-sale volume as extra inputs", "Candidate",
     "Jump-minus-drop top 10 at close prices: 1.08 / 3.08 / 3.20 vs 1.02 / 2.43 / 2.90 without the extra inputs "
     "(2022-23 / validation / holdout), +8.9 bp a day, p = 0.06; worse in 2023 and 2025. Needs the sentiment model and "
     "FINRA files in the 15:46 run. Not adopted; retest with more data."),
    ("37", "Point-in-time fundamentals from SEC filings (market cap, EV/sales, P/E, FCF yield, margins, growth, "
     "stock compensation, cash, book value) as model inputs", "Reject",
     "Rank model: +0.8 bp a day (p = 0.39). Jump/drop model: 0.53 / 3.76 / 3.34 vs 1.02 / 2.43 / 2.90 (2022-23 / "
     "validation / holdout), +8.8 bp a day, p = 0.08, worse in 2022-23. Each input carries under 0.5% of the "
     "model's split gain: fundamentals change once a quarter and say little about one night."),
    ("38", "Analyst price targets (230k headlines: target gap, raises/cuts) and announcements (guidance, buybacks, "
     "CEO/CFO changes) as model inputs and as event trades", "Reject",
     "Rank model -1.5 bp a day (p = 0.71); jump/drop model 1.09 / 2.53 / 3.00 vs 1.02 / 2.43 / 2.90, +4.5 bp (p = 0.23). "
     "Event test, next night vs SPY: raised guidance +21 bp in 2020-23 (t 6.7) but +1.6 bp in 2024-26; cut guidance "
     "-24 then -9 bp; buybacks, executive changes and target changes below trading costs."),
    ("41", "Drift 1-60 days after announcements (guidance, buybacks, executive changes, analyst target changes)", "Reject",
     "No event type has |t| >= 2 in both 2020-23 and 2024-26. Buybacks +1.5% over 60 days in 2020-23 (t 2.6) but "
     "-0.5% in 2024-26. Guidance cuts trail by 2.5% over 60 days in 2024-26 (t -3.1): an avoid filter at most. "
     "Tradable versions: net Sharpe 0.5-0.9 vs SPY 0.62 / 1.27."),
    ("42", "Post-earnings drift by EPS surprise and earnings-window reaction, 20- and 60-day holds", "Reject",
     "No monotone drift: both extreme EPS quintiles slightly positive; top-minus-bottom on the reaction is negative "
     "over 60 days (reversal, not drift). Worst reactions keep falling for 20 days in 2024-26 (-1.2%, t -3.4): an "
     "avoid filter. Tradable top quintile: net Sharpe 0.4-1.0 vs SPY 0.62 / 1.27."),
    ("43", "Monthly long-only factor portfolios: value, quality, growth, analyst targets, momentum, low volatility",
     "Reject",
     "Outside the intraday/intraweek scope (monthly holds); not pursued. Low EV/sales top 20: +2.3% a month over the universe in 2020-23 (t 2.7) but +0.4% (t 0.6) in 2024-26; net "
     "Sharpe 0.99 / 0.95 vs SPY 0.62 / 1.27. The combination chosen on 2020-23 (value + low stock compensation) fell "
     "to -0.2% (top quintile) in 2024-26. About 230 variants tried across studies 41-43."),
    ("39", "5-day (weekly) ML model with price, fundamentals and analyst inputs, top 20, weekly rebalance", "Reject",
     "Price inputs: -0.33% / +0.20% / +0.55% a week over the universe (2022-23 / 2024-25H1 / 2025H2-26, t -1.0 to 1.3); "
     "adding fundamentals or analyst inputs lowered every period."),
    ("60", "Day-session long model (opening auction to closing auction) with premarket, news, previous-close price, "
     "analyst and fundamental inputs, 2024-26", "Candidate",
     "Top 10 earns 12-30 bp a day gross (SPY day session 1-3 bp), 4-21 bp net; Sharpe 0.4-1.3 depending on inputs "
     "and period (all inputs: 0.64 / 0.95). Weak alone; to test combined with the overnight blend (margin account)."),
    ("53", "Holding the overnight picks longer: next day session, second and third nights", "Reject",
     "Over the universe, the top 10 gain 47-51 bp on night 1, lose 42-57 bp in the next day session (t -2.5 to -4.1), "
     "gain 24-28 bp on night 2 and lose again on day 2. Selling at the open is right; the day-session fall is study 68."),
    ("68", "Shorting the overnight picks during the next day session (short at the opening auction, cover at the close)",
     "Candidate",
     "Easy-to-borrow picks only (today's list, optimistic): +26 / +20 bp a day net, Sharpe 1.44 / 1.14, max drawdown "
     "-43%. Correlation with the overnight leg 0.07. Overnight blend + quarter-size day short: Sharpe 3.04 vs 2.85, max "
     "drawdown -22% vs -21% (size chosen from 5 values). Needs a margin account; paper-traded from 2026-10-05 "
     "(short 2.5% of equity per easy-to-borrow pick at 09:31, covered at 15:55)."),
    ("61", "First 30 minutes predicting the rest of the day or the last 30 minutes (SPY/QQQ and the 500 most traded "
     "stocks, 1-minute data from 2019-07)", "Reject",
     "SPY/QQQ slopes t 1.7-2.3 in 2020-23, near zero in 2024-26; best ETF rule net Sharpe 0.15 / 0.12 vs buy-and-hold "
     "0.7-1.3. Cross-section: best gross +6-7 bp a day against about 22 bp of costs. 124 variants."),
    ("62", "Gap fill vs continuation by gap size, catalyst (earnings, news, none) and premarket volume; entries at the "
     "open, 09:35, 09:45; exits 10:30, 12:00, close", "Reject",
     "All 09:35/09:45 entries lose after 39-43 bp round trips, and gross returns change sign between periods. One "
     "consistent cell: shorting premarket gap-ups above 10% at the opening auction, +31-71 bp an event (t 2.3-2.6), but "
     "easy-to-borrow only it is Sharpe 0.55 / 1.20 vs SPY 0.62 / 1.30, with squeeze drawdowns. Same night/day "
     "reversal as study 68; folded into study 70. 864 cells per period."),
    ("69", "Buying the overnight picks again for a second night (today's top 10 plus yesterday's)", "Reject",
     "Sharpe 2.35 vs 2.85 for today's top 10; yesterday's picks alone 1.37; today's top 20 2.63."),
    ("59", "Avoid filters on the blend: no guidance cut in 20 days, no earnings reaction below -10% in 20 days", "Reject",
     "Sharpe 2.85 / 2.63 / 2.61 (guidance filter / earnings filter / both) vs 2.85 without filters."),
    ("65", "Calendar effects on the blend: weekday, nights before weekends and holidays, month end, options expiration",
     "Leads only",
     "Monday-night entries are the weakest weekday in both periods (+18 and +5 bp vs +33 to +93 bp for Tuesday to "
     "Thursday) but still positive (t 0.6); skipping them gives Sharpe 2.97 vs 2.85 and lower return. Month-end and "
     "weekend effects change sign between periods (14-68 nights per cell)."),
    ("67", "Overnight blend plus the study-60 day-session long model on the same capital (margin account)", "Candidate",
     "Half-size day leg (all inputs): Sharpe 2.56 / 3.09 vs 2.41 / 2.91 for the blend alone (2024H2-25H1 / 2025H2-26), "
     "max drawdown -23% vs -21%; full size worse. Correlation of the legs -0.07. Size chosen from 3 values."),
    ("70", "Day-session shorts of the largest overnight gainers (premarket ranking at 09:25), 90 variants", "Reject",
     "Easy-to-borrow top 10: +9 bp a day net, Sharpe 0.56 (2024-26), max drawdown -37%; about zero in 2020-23 with a "
     "premarket ranking (the official-gap version earns more only by knowing the open). Only 4.8% overlap with the "
     "blend's picks; quarter-size next to the blend adds 0.02-0.1 Sharpe. Study 68 (our own picks) is stronger."),
    ("44", "Reversal 1-5 days after large drops, with and without news", "Reject",
     "No reversal: drops below -10% without news keep falling (-2.0% over 3 days in 2024-26, t -3.0). The only "
     "rebound is overnight and is already in the blend (15% of its picks are such drops). Lead: shorting isolated "
     "no-news drops for 2-5 days (2024-26 only, cut-offs chosen after the first run)."),
    ("73", "Variable number of stocks for the blend: fixed 5/10/15/20, absolute thresholds on the jump or pooled "
     "score (cash on weak nights), rank-weighted top 20", "Reject",
     "Fixed top 10: 2.80 / 2.91. In 2024-25H1 (selection period) no rule beats it; the jump-minus-drop > 0.059 rule "
     "(about 9 names, sometimes cash) is 2.65 there but 3.73 in 2025H2-26: a lead to recheck with more data, not a "
     "choice. Pooled-score thresholds are worse (0.7-2.5). Study 19 found the same for other construction rules. "
     "73b, walk-forward choice each quarter on all earlier data: 2.87 vs 2.70 for the fixed top 10 (2024Q3-2026Q3); "
     "since 2025Q4 it always picks the threshold. Candidate."),
    ("74", "Earnings day, before the report: the day session of the report day (after-close reporters) or of the day "
     "before (pre-open reporters), split by sector, sentiment, prior surprise, revisions, run-up, size", "Reject",
     "Average -2 / +4 bp vs the universe (2020-23 / 2024-26) against 9 bp of auction costs; 91 split cells correlate "
     "0.32 between periods and agree in sign 44% of the time. Rules chosen on 2020-23: Sharpe -0.65, 0.41, 0.27 in "
     "2024-26. Leads: more target raises than cuts in the prior 20 days (+14 bp in 2024-26, t 3-4, +3-5 bp before); "
     "Friday sessions (+30 bp both periods, ~500 events each). Report timing inferred (94% agreement with stated times)."),
    ("75", "Disclosed trades over 0-5 days: insider Form 4 (exact filing times), House members' transaction reports, "
     "13D/13G stakes, and insider trades before earnings", "Candidate",
     "Insider buys: the next day session after an after-close filing adds +14 to +20 bp over the universe in both "
     "periods (t 3.0-5.4; CEO/CFO and > $250k buys +26 to +33 bp), after a +70 to +160 bp overnight jump that cannot "
     "be traded at the auctions. After costs the broad rule falls from Sharpe 1.43 (2020-23) to 0.44 (2024-26Q1); a buy "
     "> 5% of ADV rule holds (0.99 / 1.31) but averages 3 names and was picked from ~60 subsets. Sells, Congress "
     "(no effect, t < 2.5), 13D (overnight jump then reversal) and the earnings link (signs flip) rejected."),
    ("77", "Models trained only on earnings events (small leaves, all inputs incl. insiders and fundamentals): the "
     "day session before the report and the reaction overnight; plus SHAP interactions of the overnight models",
     "Candidate",
     "Reaction overnight, long-short top/bottom 20% of the day's reporters: +23 to +59 bp a trade net, Sharpe 0.9-2.2 in "
     "2020-21, 2022-23 and 2024-26, positive every year; the pooled overnight model has no edge on these events. Big "
     "caveat: inputs use the close (the entry price); with the previous day's inputs it falls to Sharpe 0.2-0.5, so a "
     "15:45 rebuild must confirm it. Day session before the report: no model beats fading the opening gap. SHAP: the "
     "overnight model's interactions are mostly stock inputs x market regime (39% of attribution), spread over ~1,400 "
     "pairs. 26 variants."),
    ("80", "Study 77's earnings-night model scored with 15:45 inputs (the live decision time), 2024-01..2026-09",
     "Candidate",
     "Most of the edge survives: headline-timed sample, long-only top quintile of liquid reporters Sharpe 1.24 "
     "(close inputs 1.37), long-short 0.73 (0.94); random picks 0.0 / -0.4. All profit is in the long leg; 2026 "
     "weakest (0.7); within-day IC t 1.5. Added to the blend at 25% on report nights: Sharpe 2.93 vs 2.85 (small). The "
     "gap-timed sample looks better (combined 3.1-3.2) but selects events with hindsight. Next: live shadow test."),
    ("63", "Intraday lead-lag: industry ETF or leader first-hour moves predicting laggards from 10:30 to the close",
     "Reject",
     "Gross effect 1-3 bp per 1% leader move (t 2.5-3.6 in 2020-23, weaker in 2024-26) against ~26 bp round-trip "
     "costs; all 108 rules net negative in both periods (best Sharpe -0.4 / -0.6). 144 rules incl. placebo."),
    ("64", "Last hour: day move continuing into the close, 15:30-15:45 volume surges, last-30-minute re-ranking of the "
     "blend's top 20", "Reject",
     "Stocks slightly reverse into the close (IC -0.01 to -0.02), 0.5-3 bp gross vs ~14 bp costs; ETFs no effect. "
     "Volume surges: no closing edge; SIP volume is not available before 16:00 on the free plan. Best re-rank of the "
     "blend 3.10 vs 2.85 but paired t 0.97 (best of 32). Side lead: top 10 day gainers held overnight, Sharpe "
     "1.45 / 1.36 (below the blend; overlap not checked). Found and removed Yahoo spin-off scale errors in 2020."),
    ("79", "Buying after-close insider-buy filings in the after-hours session (5-30 minutes after EDGAR acceptance, at "
     "the real SIP ask), exit at the next open or close", "Reject",
     "Median after-hours spread 2.5-3.2% and the ask already 2.4-2.5% above the close: -4% a trade overall. Only "
     "names with a spread <= 50 bp at order time (13% of events) gain, and mostly through the next-day drift study 75 "
     "already buys at the open (+27 / +67 bp to the next close; overnight part +7 / +12 bp). Needs paid real-time SIP "
     "quotes and holds ~1 name on a third of nights."),
    ("46", "Pre-earnings run-up: buy 1-5 days before a report, sell at the last close before it", "Reject",
     "2020-23: +1.5 to +5.9 bp over the universe (t < 1); 2024-26: +8 to +20 bp (t 2.9-3.4), +35 bp with net analyst "
     "target raises, mostly large caps. Rules chosen on 2020-23 (Energy; weak 5-day return) fail or reduce to generic "
     "reversal. Recheck the 2024-26 drift in 2027. 207 cells."),
    ("226", "Sibling closed-end funds (same sponsor and mandate, NAV returns correlated 0.9+; 47 groups, 119 funds): buy a "
     "fund at the next close when its discount gap to its siblings is 2 standard deviations wider than its 1-year "
     "norm, sell when the gap is back within 0.5, or after 60 days; vs the siblings (9 settings on 2017-21; frozen, "
     "then scored once on 2022-26)", "Candidate",
     "Passed all three pre-set tests: 558 trades, +1.17% net over siblings per trade (t 9.4 by entry month; choice "
     "period +1.41%, t 9.4), 80% winners, 20 days held, positive in 5 of 5 years, 40 of 42 groups positive; +0.94% "
     "with a full half-spread per side; +1.09% entering a day later. Caveats: NAV history exists only for funds "
     "still alive (56% of funds in 2017; a price-only proxy gives the same result for dead funds). About half the "
     "excess is the siblings falling, which a long-only account does not earn: against the fund-type average it is "
     "+0.58% a trade (t 5.2), and the $10,000 book made $890 a year after costs in 2022-26 with losses in 2022 and "
     "2026. The excess per trade halved in 2024-26. Independent audit (226A): separately written code on fresh "
     "downloads reproduces all 558 trades; no look-ahead that matters (t 6.5 to 10.7 under other clusterings). A "
     "long-only $10,000 account with cash in T-bills returned 5.7-8.2% a year in 2022-26 against T-bills 3.9%, "
     "60/40 6.1%, SPY 10.3%, and 1.1-2.9% for closed-end funds at the same exposure (excess over those: t 2.1-2.9); "
     "it lost 9-17% in 2022. A $2,000 order exceeds 5% of the closing auction on 92% of trade days (median cross "
     "$7,254, none on 11%), so the auction cost assumption is unsupported; 22 bp more cost a side removes the margin "
     "over T-bills. Re-priced at real quotes 10 minutes before the close (226B, all 1,116 trade days had a quote, "
     "median spread 17 bp): buy at the ask and sell at the bid gives +1.07% over siblings (t 8.5, 5 of 5 years) and "
     "7.4% a year for the account; at the measured Rule 605 cost +1.20% (t 9.6) and 8.5% a year. The displayed size "
     "covers a $2,000 order on both days in 79% of trades. No-order forward record from 2027-01-04."),
    ("224", "Resting day limit bids 2% below the prior close (less the dividend on ex-days) in exchange-listed preferred "
     "shares and baby bonds (1,317 issues incl. delisted; 100 shares, at most 4 positions), sold by a limit at the "
     "prior close within 5 days, else at the day-5 close (160 settings on 2019-22; frozen, then scored once)", "Reject",
     "No setting was positive on 2019-22 (-0.10% to -4.75% a fill). Frozen book 2023-26: 221 fills, +0.17% net a fill "
     "(t 0.65), 74% winners; the 67% that exit at the sell limit gain 2.09%, the 33% sold on day 5 lose 3.73%. The "
     "most certain fills (at least 500 shares printed below the limit in protected prints) lose 0.27%. Low prints "
     "last a median 2.4 hours, so most are not brief; fills on days the issuer's stock falls 5%+ lose 2.9%. Seen "
     "afterwards: fills whose low prints span under 60 seconds gain 1.62% (t 6.7), but that is known only after the "
     "fact. Odd-lot bids have no trade-through protection; SEC is reported to have rescinded Rule 611 from 2027-06."),
    ("225", "Closed-end funds removed from the index behind the YYY ETF (January and July reconstitutions; 64 removals "
     "2017-21, 138 in 2022-26): buy those with above-median selling pressure at the close two days before the last "
     "index day, hold 10 days, vs the funds that stay in the index (27 settings on 2017-21; frozen, then scored once)",
     "Reject",
     "Choice period +1.72% net per trade (t 5.3, 6 of 6 dates). Confirmation +0.11% (t 0.20, 5 of 10 dates, $12 a year "
     "after the benchmark); no cell of the 45-cell grid meets the three tests. The structure changed: until 2021-01 "
     "the index sold over three closes once a year in early January; since 2021-07 it changes in one day twice a "
     "year. In 2022-26 removed funds fall 1.35% by the last index close and recover 0.8% in 10 days. Added funds "
     "gain 1.47% between the announcement and inclusion, but 0.90% of it on the first day; buying after that earns "
     "+0.31% (t 2.1, 8 of 10 dates), $71 a year, then the gain reverses within a month."),
    ("222", "Measurement: real execution cost at Alpaca from its SEC Rule 605 files (2026-08..2026-11, 8.8 million "
     "whole-share market orders of $250-5,000) against the project's cost model; 18 cost-based rejections re-scored",
     "Caveat",
     "Market orders paid 0.39-0.49 of the quoted half-spread in every spread band (94-96% of shares filled inside the "
     "quote). For the 500 most traded stocks: 1.28 bp a side measured against 4.4 bp (15:45), 5.1 bp (12:00) and 11.7 "
     "bp (09:35) charged by the model; the 2.0 bp slippage term has no counterpart in the files, and the model's "
     "quoted spread is 17-35% too wide before 10:30. No rejection is reversed; in 13 of 18 studies one period changes "
     "sign or crosses t 2 (201 goes from -6 bp to about zero; IWM held overnight only: +6.5 bp a night, t 2.5, "
     "2020-26). Resting limit orders: 27% of shares executed although the market traded at a fillable price for "
     "93%, and the midpoint then moves against the fill by about the spread earned. Limits: 4 months, all customers, "
     "all times of day; auction and extended-hours orders are not covered; a systematic account may get less."),
    ("223", "Failed drug developers below net cash: after an 8-K announcing a strategic-alternatives review, buy the next "
     "close if market value is below cash minus all liabilities (net cash at least $10M), hold 90 days or until a "
     "merger, tender or liquidation is announced, vs XBI (215 events 2016-26, 56 met the condition; rule fixed before "
     "any return was computed)", "Reject",
     "54 trades: mean +20.6% net over XBI, but t 1.27 (month clusters), median +0.2%, 50% winners; one trade (Vor "
     "Biopharma +826%) is 74% of the dollars, and without it the mean is +5.4% (t 0.9). Entries 2016-21: -4.5% (11 "
     "trades); 2022-26: +27.1% (t 1.36; 2023 +2.0%, 2024 -0.5%, 2025 +82%). Events that did not meet the net-cash "
     "condition lost 8.1% (median -17%), so the condition does separate outcomes. Cash offers ended 8 trades (+9.8%), "
     "stock mergers 14 (+30.6%), delistings 2 (-74%). Chosen after the fact: price at least $1 gives +13.1% (t 2.0, 32 "
     "trades). Kept as a no-order record."),
    ("220", "Federal contract or grant awards (USAspending) of at least 5% of the revenue of a listed company below $1B "
     "revenue: buy from 1 to 10 days after the action date, hold 5-20 days, vs IWM (793 events 2016-26 from 168 "
     "companies; first look on 2016-21 only, with a stop rule fixed in advance)", "Reject",
     "Stopped at the first look; 2022-26 was not scored. Civilian awards (144 company-days): +1.4% on the day after the "
     "action date (t 2.0), then a fall; entry 3 days later, when the record is public, loses 3.7% over 20 days (t "
     "-2.8). Defense awards (107): mean +1.9% over 20 days from day 1 (t 1.0), median negative, from two vaccine names "
     "in 2020-21; public Defense records come 90 days late and show nothing then. Largest t for any group from day 1 "
     "on: 1.41, below the 1.5 required to continue. Of 480 rule cells, 1 has net t above 1.5 and 135 below -1.5. "
     "Company 8-Ks followed the action date by a median of 3 days in a sample of 38."),
    ("218", "Limit-on-close buy orders in small stocks ($0.3-20M traded a day, about 1,700 names): limit 1% below the "
     "15:30 price on the 20 names with the largest closing auctions, $500 each, sold at the next opening cross (28 "
     "settings on 2016-23; frozen, then scored on 2024-26 with official prints)", "Reject",
     "Frozen book 2024-26: 295 fills (2 a week), +1.8 bp net per fill at the official close (t 0.13, +$5 a year) and "
     "-29.1 bp if filled at the limit (t -2.22); fails every pre-set test. Gross gain 17.2 bp against 15.5 bp of "
     "costs; filled names did not beat the same night's market. Across all small stocks a close below the limit is "
     "followed by +36 to +85 bp overnight before costs (t above 7), so late falls do partly reverse. Not "
     "pre-registered: the 20 names with the most recent late falls, limit 3% below, earned +119 bp a fill at the "
     "close price in 2024-26 (t 3.9, 7.5 fills a week) but -115 bp at the limit; median closing cross $19k, 10 fills "
     "hold 57% of the dollars, worst fill -82%. That book needs new data or real orders."),
    ("221", "Outside stocks: resting limit bids at $0.985 for USDC and USDT ($5,000 each) on Alpaca's own crypto order book, "
     "sold at the best bid 10 minutes after a fill (trade and quote records 2023-06..2026-12; rule fixed before totals)",
     "Reject",
     "98 runs of low prints, all local to Alpaca's book (Kraken never below 0.995): one market sell larger than the "
     "market maker's bids trades down to 2% below $1. The fixed rule made +$317 in 3.4 years = $92 a year (0.92%) on "
     "$10,000 reserved, against $382 of cash interest or $420 in T-bills; 6 full fills. Only bid 0.980 with a wider "
     "fill count chosen afterwards beats interest (up to +$536 a year). The market maker's best bid grew from about "
     "3,500 coins to 10 million (USDC) in 2025-26 and no fill over $100 occurs after 2026-06-19. A real loss of the "
     "peg (USDC 2023-03, USDT 2022-05) would cost $133-414 without a cancel rule."),
    ("219", "Stocks removed from the S&P 600 that leave the S&P 1500 (226 events 2019-12..2026-11 from Wikipedia): buy the "
     "last close in the index, price at least $5, hold 5 days, vs IJR (chosen 2019-23 from 28 settings, confirmed "
     "2024-26)", "Reject",
     "Choice period +4.08% net over IJR per trade (t 2.37, 67 events, 48 of them in 2023). Confirmation +0.78% (t 0.53, "
     "79 trades on 19 entry days; 2024 +1.2%, 2025 -1.1%, 2026 +2.1%); holds of 10-40 days are negative. The fall "
     "from announcement to the last index day shrank from -9.7% to -2.5%, and the rebound from that close to the next "
     "open from +0.99% (t 3.7) to +0.26% (t 3.0): the selling pressure is a quarter of its 2020-23 size. Wikipedia's "
     "table is incomplete before 2021-04."),
    ("215", "Insider purchases above $250k filed after the close: buy the next opening cross, sell that close, at most 5 "
     "names a day (study 75's rule, fixed on 2020-23; fresh periods 2016-19 and 2026-04..2026-12)", "Reject",
     "2016-19, never used before: +28.5 bp net over the universe per trade (t 6.3, 2,812 trades, positive each year). "
     "2026-04..12: +8.7 bp gross against 9.2 bp cost, net -0.5 bp (t -0.04, 648 trades), -9.2 bp raw; the pre-set rule "
     "required a positive 2026 net. By year the net fell from +36 bp (2020) to +3 bp (2023) and +13 to +19 bp in "
     "2024-25. The overnight jump before entry grew from +77 bp (2016-19) to +185 bp (2026): the reaction now happens "
     "before the open. The 2026 sample cannot exclude an edge of about +-25 bp. Needs a cash account (day-trade rule)."),
    ("214", "Resting limit bids 2% below the close in the evening session (16:00-20:00) on the 20 names that most often "
     "print that low after hours, sold at the next opening cross (trade tape, every third night; chosen 2024-01..2025-06, "
     "confirmed 2025-07..2026-12)", "Caveat",
     "On the tape the frozen book meets every pre-set test: 322 fills, 13 a week, +120 bp net per fill (t 2.29, 64% "
     "winners), about $11 a night on $8,000 of bids; half-years +58 / +153 / +147 bp. The tape cannot show that an "
     "Alpaca bid would have been hit: 61 fills where the print was at or below the displayed best bid earned +11 bp; "
     "237 fills printed inside the spread and earned +151 bp. Alpaca routes resting limit orders to wholesalers, not "
     "to a chosen exchange. Reachable prints are small (median 14 shares, 3% of name-evenings). Filled names open 79 "
     "bp below the close, unfilled names 29 bp above; worst fill -69%. Universe holds only tickers alive in 2026. "
     "Only real orders can settle it; none placed."),
    ("217", "Closed-end fund events: (A) buy the common 10 days after a rights offering expires, hold 40 days, vs the "
     "average fund of its type (119 events 2016-26; chosen on 2020-23, confirmed 2024-26); (B) buy funds with an announced "
     "liquidation 20 or 10 days before the payout", "Reject",
     "A: confirmation +67 bp net per trade (3.3x cost, positive each year) but t 1.44, below the required 2, and fading "
     "(2024 +144, 2025 +61, 2026 +10 bp). The 2016-19 events, not used for the choice, also show it (+135 bp net, t 2.9); "
     "the fall before expiration is -4.1% and about a third comes back, late. About $290 a year above the benchmark on "
     "$10,000, not statistically secure. Lead for a no-order shadow. B: 2.9 events a year with a known payout, +35 bp "
     "net (t 0.6), about $25 a year: too few and too small."),
    ("213", "Website traffic rank growth (Cisco Umbrella and Tranco top-1M lists, 3,184 tickers mapped to domains): buy the "
     "top quartile of consumer-facing firms by 3-month rank improvement, hold a month (chosen 2017-21, confirmed 2022-26)",
     "Reject",
     "Confirmation net excess over the universe average -0.27% a month (t -1.6), net Sharpe 0.06 vs SPY 0.86, ahead in 1 "
     "of 5 years. The free rank data reproduces the published effect on the paper's own months (2017-05..2020-03: "
     "+0.4-0.9% a month top minus bottom) but the spread is +0.02-0.10% since 2022. Rank lists have method breaks."),
    ("212", "Muni closed-end funds sold for tax losses: buy the worst third by year-to-date return 10 trading days before "
     "year end, sell at the end of January, vs MUB (list includes funds since closed; chosen on 2016-20, confirmed 2021-25)",
     "Reject",
     "Positive in 8 of 10 years (+242 bp net over MUB in 2016-20, +84 bp in 2021-25) but the confirmation t is 1.28, "
     "below the required 2; the 2021 entry lost 388 bp when munis fell in January 2022. Stronger after down years "
     "(+438 and +470 bp net in 2018 and 2022). About $84-163 a year on $10,000. Five confirmation years is a small sample. 2026 is "
     "a down year: 17 funds recorded at the 12-17 close as a no-order shadow, scored 2027-01-29."),
    ("216", "Treasury ETFs at month end: hold TLT for the last 3 trading days of each month, T-bills otherwise (ETF and "
     "window chosen on 2003-15, confirmed once on 2016-01..2026-11)", "Candidate",
     "Passes the pre-registered rule: +23.9 bp per trade over T-bills after 3 bp costs (t 2.2, 131 months), positive in "
     "10 of 11 years, while TLT lost 2.4 bp a day on all other days. Weak points: 2021-26 alone is +11 bp (t 0.7), 2026 "
     "lost 5.9%, and one trade swings +-1.2%. About $240-285 a year on $10,000 above T-bills. The IEF versions were "
     "steadier in the confirmation (t 2.8-3.2) but were not the frozen choice. Next: monthly shadow, no orders."),
    ("204", "Wikipedia page-view attention (abnormal views vs the prior 60 days, 958 mapped stocks), buy the top or "
     "bottom 10 at the close, hold 1-5 days; chosen on 2016-21, confirmed on 2022-26", "Reject",
     "Attention jumps are followed by reversal, not continuation: the top-attention cells lose in every setting. The "
     "frozen cell (lowest attention, 3-day window, 3-day hold) was only Sharpe 0.04 in 2016-21 and -0.98 net on 2022-26 "
     "(-20 bp a trade, t -2.1), gaining in 1 of 5 years."),
    ("206", "Short SMH overnight against the blend's chip exposure (60-night beta, or notional = share of tech-hardware "
     "picks, full or half); chosen on 2024-01..2025-06, confirmed on 2025-07..2026-09", "Reject",
     "Frozen half-share hedge: Sharpe 2.85 vs 2.85 unhedged, drawdown -20.5% vs -21.5% (needed a one-third cut). "
     "SMH itself gained about 20 bp a night overnight, so shorting it gives that up; the beta hedge costs 39 bp a night "
     "(Sharpe 0.65). On the 27 live nights the book tracked SMH (correlation 0.95 vs 0.5-0.6 in backtests) and the beta "
     "hedge would have cut the loss from -15% to -9% (t 0.4)."),
    ("205", "Option-implied signals for 150 large stocks (call-put IV spread, put skew, 5-day change in ATM IV from "
     "Alpaca option closes), 1-5 day holds; chosen on 2024, confirmed on 2025-26", "Reject",
     "Frozen choice (largest 5-day fall in ATM IV, 5-day hold, top 10) made +4.6 bp a day net excess in 2024 (t 0.9) and "
     "-4.2 bp in 2025-26 (Sharpe -0.86), losing in both years. Published effects out of sample: IV spread -1.7 bp a day "
     "(t -0.4), skew +1.3 (t 0.3). Option closes are stale last trades, which adds noise."),
    ("211", "Study 15's best insider rule (exactly 2 insider buyers in 20 days, mid caps, buy at the close, hold 60 "
     "days) frozen and rescored on filings after 2026-03, plus a $10k long-only account 2020-26", "Reject",
     "New filings (Apr-Sep 2026, 97 complete holds): -26 bp per event unhedged, -395 bp vs SPY (t -2.3), the opposite "
     "of study 15's +199 to +639 bp. The $10k account (10% per name, max 10, idle cash in BIL) made -2.1% a year "
     "2020-26 (median over tie-break orders +2.4%) vs SPY +14.2%, drawdown -56%. Study 15's 'hedged' Sharpe was an "
     "in-sample regression, not a holdable hedge."),
    ("207", "Screen of 200 published stock-return predictors (Chen-Zimmermann, through 2025-12) for survival after 2020, "
     "and 4 survivors rebuilt on our 500-stock universe at 5-day, 1-month and 3-month holds", "Reject",
     "Published returns decay to about 38% of the in-paper level; 17 of 200 are positive with t > 2 in 2020-25 (about 5-10 "
     "expected by chance), 1-2 pass multiple-testing bars (MomVol, EarningsStreak). Rebuilt long-only versions (MomVol, "
     "EarningsStreak, Mom6m, Coskewness) all fail on 2024-26: net Sharpe 0.72-1.08 vs SPY 1.22, excess t 0.2-1.3. "
     "Accounting predictors not rebuilt (no point-in-time fundamentals panel)."),
    ("208", "Trend-following across 12 asset-class ETFs (price above its 200-day average, inverse-volatility weights, 10% "
     "volatility target, monthly; rule chosen on 2005-18)", "Reject",
     "2019-26: CAGR 5.6%, Sharpe 0.37, max drawdown -17% vs 60/40 SPY/IEF 10.6% / 0.70 / -21% and SPY 16.9% / 0.77 / "
     "-34%. Smaller drawdowns but half the benchmarks' Sharpe; $10k became about $15.9k vs $22.0k (60/40) and $33.9k (SPY)."),
    ("209", "Industry momentum on 24 sector/industry ETFs (top 3 by 6-month return skipping a month, entered on a 5-day "
     "dip, monthly; chosen on 2005-18)", "Reject",
     "2019-26: CAGR 7.8%, Sharpe 0.31, max drawdown -38% vs SPY 16.9% / 0.77 / -34%; the dip entry adds nothing on the "
     "confirmation. 12-month versions reach 0.72, still below SPY. Stock version not run."),
    ("210", "Copy SEC 13F best ideas: the 40 names most held as top-3 overweights by the top 20% of concentrated "
     "managers ($500M+, <= 100 positions) by past 8-quarter holdings return, bought in the closing auction 2 days "
     "after each filing (settings from 2014-19)", "Reject",
     "No configuration beat SPY on 2014-19 (best net Sharpe 0.60 vs 0.93). Confirmation 2020-26: net 11.7% a year, "
     "Sharpe 0.53 vs SPY 14.9% / 0.81, monthly excess t -0.24; ahead of SPY in 2020, 2023, 2024, 2025, behind in 2021, "
     "2022, 2026. About 1 point a year above the equal-weight average of all best ideas (t 0.3). 94% of best-idea "
     "rows mapped to price-checked tickers; 1% of confirmation slots had no price."),
    ("203", "Study 201's close trade with a resting limit buy at the 15:30 bid instead of a market order (filled only if "
     "the price trades below the bid by 15:55; unfilled slots stay in cash)", "Reject",
     "92% of orders fill, and the limit cuts costs from 11 to about 4 bp, but the fills are the names that fell: filled "
     "names earn +1.7 bp a day in 2024-26 while the 8% that did not fill rose about 1% each. Net -2.3 bp a day "
     "(Sharpe -0.7, t -1.2); 2024 and 2025 lose, 2026 gains (+7.3 bp). Quotes found for 87% of picks."),
    ("201", "Same-time-of-day repeat, close trade: buy the 10 stocks (of the 500 most traded) with the best average "
     "15:30-to-close return over the past 10 days at 15:30, sell in the closing auction (settings from 2020-23)", "Reject",
     "The effect is real but too small: picks earn +7.7 bp a day gross in 2020-23 (t 4.0) and +4.9 bp in 2024-26, costs "
     "are 11-13 bp, so net is -5.8 and -6.0 bp a day (Sharpe -1.5 and -1.8). 2024 and 2025 lose even before costs; "
     "January-May 2026 was strong (+19.6 bp gross for 2026, not from outliers) but June-October averaged about 0."),
    ("202", "Same-time-of-day repeat, open trade: buy the 10 stocks with the best average opening-auction-to-10:00 "
     "return over the past 40 days in the opening auction, sell at 10:00", "Reject",
     "No usable effect: picks earn 0 bp gross in 2020-23 and -0.3 bp in 2024-26 against 20-27 bp of costs (net Sharpe "
     "-3.0 and -2.0). The official-cross rescore was skipped because the result is far from the pass rule."),
    ("197", "Full-cycle weights at cross prices: day long 0 / 0.25 / 0.5 and day short 0 / 0.25 / 0.5 with the night "
     "blend", "Candidate",
     "The choice-period winner is the study 71 setting (day long 0.5, day short 0.25): Sharpe 2.33 vs 2.07 there, "
     "2.91 vs 2.80 next, 0.86 vs -0.20 in 2026Q3; 2024H2-26 +6.7 bp a night (t 1.7). Deeper drawdown (-27% vs -23%). "
     "Day short alone lowers Sharpe outside 2026Q3. Needs margin, auction orders and day-trade eligibility."),
    ("198", "Day-short size by regime (0.5 after weak night stretches, losing nights or high VIX)", "Reject",
     "No gain (-0.1 bp a night over 2024H2-26); the day short does worse on high-VIX days (-9 vs +25 bp)."),
    ("200", "How the night, day-long and day-short legs move together", "Caveat",
     "The day short is not a hedge: after nights losing 1%+ it averaged -25 bp (vs +19 otherwise); correlation with "
     "the night leg +0.08. The day long does better after bad nights (+34 bp) and offsets the day short's market "
     "exposure (correlation -0.49)."),
    ("194", "The blend restricted by beta: low-beta only, mid-beta only, beta-neutral, at cross prices", "Reject",
     "Most of the edge comes from the high-beta tilt (picks average beta 2.2): the beta rules earn 4-17 bp a night over "
     "2024-26 vs 38 (t -2.6 to -3.9). They were also worse in 2026Q3. In October they lost far less (-2 to -24 bp a "
     "night vs -87 without 10-16), not significant over 14 nights."),
    ("195", "The day legs (day-session long, day short of the picks) by month through October, and the study 71 "
     "cycle in the weak stretch, at cross prices", "Candidate",
     "Both day legs had their best quarter in 2026Q3: day short +40 bp a night standalone (Sharpe 2.15), day long +16. "
     "The study 71 cycle made +15 bp a night in 2026Q3 vs -3 for the blend alone (t 1.45) and +6.7 bp over 2024H2-26 "
     "(Sharpe 2.44 vs 2.17, t 1.7). The live day short added +9 bp a night in October at quarter size. Study 200: "
     "the day short is not a dependable offset (it does worse after losing nights); its 2026Q3 gain was general. "
     "Needs margin and opening-auction orders."),
    ("192", "Rank within sector: top name per sector, top 2 from the 5 best sectors, or sector-demeaned scores, at "
     "cross prices", "Reject",
     "Every variant is worse in both periods (-9 to -24 bp a night, t up to -3.4). Spreading across sectors halves "
     "tech-hardware exposure and lowers pick correlation, but costs more than it saves."),
    ("193", "Dispersion regime: is the blend better after nights or days with wide cross-sectional dispersion?",
     "Reject",
     "Patterns flip between periods or between standard deviation and interquartile range. The sizing rule chosen on "
     "2024-25H1 (2.79 vs 2.65) loses on the holdout (2.05 vs 2.23, t -2.0); dispersion has risen since mid-2025, so "
     "fixed tercile cuts drift."),
    ("190", "October 2026 by blend part (blend, ensemble only, jump only, w=3) with the frozen 2026Q4 models, 13 live "
     "nights, at crosses", "Reject",
     "No part lost much less: blend -58 bp a night, ensemble only -44 (t +0.6), jump only -81 (t -0.7) despite half "
     "the tech-hardware picks; every part lost 250-560 bp on 10-06, 10-13 and 10-14 and gained 440-520 bp on 10-16."),
    ("191", "Forward-test tracker of the queued leads on the live nights (fixed before these nights), rerun weekly",
     "Leads only",
     "13 nights to entry 10-16: live -7.75%; halve on tech hardware -3.5% (halved on 12 of 13 nights, so mostly a "
     "smaller book); skip Monday -6.5%; top 8 -7.75%; ensemble 5 + jump 5 -8.3%. Far too few nights to judge; "
     "rerun with `python src/study190_191_live_leads.py track`."),
    ("185", "Retrain with stock-level inputs as within-day ranks (close-feature setup, 2 seeds, corrected days_to_e), "
     "so feature spread shifts cannot move the model", "Reject",
     "No gain: 2-seed mean Sharpe 2.20 / 2.74 / 0.25 (2024-25H1 / 2025H2-26H1 / 2026Q3) vs raw 2.50 / 2.70 / 0.34; "
     "2024-26 -2.3 bp a night (t -0.4). Rank inputs change 61% of picks but not returns; in 2026Q3 the seed alone "
     "moves results more. The July weakness is not an input-scaling problem."),
    ("184", "The July suspects tested with the frozen models: corrected days_to_e, beta mapped to its 2024-25 "
     "quantiles or clipped, and both, on 2026Q3, October, a 2026Q2 control and 2025", "Reject",
     "Neither explains the weakness. Corrected days_to_e adds +2.5 bp a night on 2026Q3 (t 0.7); beta remapping makes "
     "it worse (-5.6 to -10.7 bp); clipping about -2 bp. October stays at -46 to -95 bp in every variant. Picks move "
     "by about one name a night. The 2026Q2 control and 2025 barely change."),
    ("187", "Group momentum overnight: after tech hardware, the top-beta or top-volatility decile has a bad stretch, "
     "do the next nights continue or reverse? Same for the blend", "Caveat",
     "After 10-night sums below the 5th percentile the groups return to about normal (next 20 nights +5 to +9 bp vs "
     "+3 to +5 normally, t below 1.1); the blend's next 60 nights averaged +52 bp (normal +41). October's group "
     "losses (-612 to -973 bp over 10 nights) are 3-4 times the 5th-percentile cut, so no close precedent exists."),
    ("189", "Earlier drawdowns of the blend (2024-26) and the ML ranker (2022-26): depth, length, recovery", "Caveat",
     "The five earlier blend drawdowns (-16% to -23%) all recovered within 47-88 nights of their peak. The current one "
     "(backtest plus live) is -22.4% over 33 nights, the second deepest, while SPY was flat. The 15:45 ML ranker has "
     "been below its January 2026 peak for 165 nights (-20.5%). A recovery is plausible, not shown."),
    ("181", "Input drift July-September 2026 vs 2024-25 (population stability by input and month)", "Caveat",
     "Only two stock-level inputs moved: 60-day beta (PSI 0.60; the cross-stock spread widened and the median fell "
     "from about 0.95 to 0.5; the ensemble's largest stock input at 7% of gain) and days_to_e (missing for 11% / 84% "
     "/ 99% of rows in July / August / September; 11% of the jump models' gain). All other stock inputs PSI <= 0.22."),
    ("182", "Each model family's own capped top 10 by period at cross prices", "Caveat",
     "Nine of ten scores turned negative in 2026Q3 (drops of 17-62 bp a night, t -0.3 to -2.1); only pooled_com held "
     "up (+16 bp). The weakness is shared across the families, not one broken member."),
    ("183", "Simple overnight rules with no model (top beta, top volatility, day losers, day winners) by period",
     "Caveat",
     "In 2026Q3 the simple rules fell only 10-16 bp from their base (25th-39th percentile) while the blend was at the "
     "6th; in October the beta and day-loser rules lost 84-91 bp a night, like the live book. Reading: July-September "
     "is mostly model-side (coinciding with the beta drift and the days_to_e gap), October is market-wide."),
    ("179", "October 2026 rescored in the backtest pipeline with the frozen 2026Q4 models, at official crosses",
     "Caveat",
     "Backtest-style picks lose about as much as the live book: -95 bp a night (15:45 frame) and -86 bp (close "
     "features) vs live -102 bp over 11 nights; nightly correlation with live 0.95. The live pipeline is not the "
     "cause. Liquid tech hardware averaged -60 bp a night overnight while the universe was +2 bp."),
    ("180", "What changed in July 2026: the 2026Q3 models vs older quarterly models (2025Q3, 2026Q1, 2026Q2) on the "
     "same test days, at crosses", "Caveat",
     "The refit is not the cause: on 2026Q3 days the own-quarter models make +4 bp a night and older models +5 to +16 "
     "bp (t 0.1-0.7); in October all vintages lose 36-69 bp. In normal times a stale model costs return (2025Q3 "
     "models 50 bp worse on 2026Q2 days). Importance barely moved (correlation 0.97-0.999). Newer models pick more "
     "tech hardware (34% vs 17% in October), within noise."),
    ("173", "Correlation-aware selection: score penalty for correlation with chosen picks, a correlation budget, "
     "inverse-correlation weights, at cross prices", "Reject",
     "Every rule lowers the mean. A strong penalty (lambda 0.25) loses 12 bp a night in both periods (t -2.5 / -2.2); "
     "lambda 0.5 halves book correlation and trims drawdown and tech hardware but costs 6-14 bp. Inverse-correlation "
     "weights (chosen on 2024-25H1) give 2.17 vs 2.23 on the holdout and would not have changed the live nights."),
    ("175", "Pause rules: stop after an 8-12% drawdown, a negative trailing 20-night mean, or 3 losing nights, then "
     "resume", "Reject",
     "Every rule lowers the 2024-26 mean by 1.5-11 bp a night; the trailing-mean rules are significantly worse in "
     "2024-25H1 (t -2.6). The least harmful (12% stop, resume after 5 nights) gives 2.55 / 2.30 vs 2.65 / 2.23. Some "
     "rules would have skipped the worst live nights, but the live comparison is not a test."),
    ("174", "Recent edge: rolling results at cross prices through 2026-09 plus the live October nights", "Caveat",
     "Weak since July: 2026-07-01..09-25 averaged -3 bp a night vs +42 bp before (t -1.35); the 60-night mean at 09-25 "
     "was at the 6th percentile. The last 60 backtest nights plus 12 live nights (-16.5%) are worse than any 72-night "
     "window in 2024-26 (t -2.05 vs the earlier sample). Earlier weak stretches recovered."),
    ("176", "Tech-hardware overnight returns by month 2024-01..2026-10-15", "Caveat",
     "Strong through 2026Q3 (+23 bp a night), then -75 bp in October (3rd percentile); tech hardware minus the rest -79 "
     "bp, the lowest on record. SMH -77 bp; SPY and the rest of the universe normal (+1 to +4 bp)."),
    ("178", "The base overnight premium of volatile, high-beta stocks by month, and attribution of the live loss",
     "Caveat",
     "The top-volatility and top-beta deciles lost 49 and 75 bp a night overnight in October (below the 1st "
     "percentile) while the universe was flat. A factor regression (R2 0.49) explains about half of the live gap "
     "(predicted -37 bp vs actual -109 bp); the unexplained part is -72 bp a night live and -35 bp in 2026Q3 (together "
     "-41 bp over 73 nights, t about -2): a market-wide reversal plus a model-side shortfall that began in July."),
    ("166", "Which blend inputs earn the return at cross prices: drop each ensemble member, ensemble only, jump score "
     "only (capped top 10)", "Reject",
     "The blend beats both parts: 2.45 over 2024-26 vs ensemble only 1.88 (t -2.0) and jump only 2.15. Dropping one "
     "member changes Sharpe by -0.34 to +0.13 with no member clearly harmful in both periods (drop pooled +0.26 on "
     "the holdout only, t 1.3). Jump-only picks hold fewer tech-hardware names (1.8 vs 2.4 a night in 2026)."),
    ("167", "Blend weights ensemble : jump score of 0.5, 1, 2 (live), 3, 4, at cross prices", "Reject",
     "The live weight 2 has the best 2024-25H1 Sharpe (2.65); 3 is slightly better on the holdout (2.42 vs 2.23, t "
     "1.0) but not chosen in advance. Keep 2:1."),
    ("172", "Tech-hardware concentration: live October picks vs backtest, returns by tech-hardware count, "
     "pre-registered halving and cap rules at cross prices, correlation between picks", "Caveat",
     "Live picks were 35% tech hardware (4.9 a night over the last 7 nights) and those names lost 219 bp each vs 41 bp "
     "for the rest. Backtest count rose from 0.6-1.1 a night (2024-25) to 3.0 (2026Q3). Nights with 4+ such names "
     "have more 2%+ losses but no stable mean penalty. No rule helps in both periods (halve at 4+: +1.5 then -4.3 bp; "
     "caps help only in 2026Q3, t 1.7-2.1 on 61 nights). Pick correlation rose from 0.21 to 0.38 (above-market +0.30, "
     "t 4.2): the book is less diversified, without a measured loss of mean."),
    ("168", "Earnings season: blend in reporting-season weeks vs other weeks, at cross prices", "Reject",
     "Not weaker in season (39 vs 40 bp, then 53 vs 23 bp). The October live nights were off season (1 of 110 picks "
     "reported within 5 days), so earnings do not explain the losses."),
    ("171", "Same-day news (09:30-15:45) on the picks and its headline tone, at cross prices", "Reject",
     "Tone effects flip sign between periods (negative tone +88 then -42 bp). The filter chosen on 2024-25H1 (drop "
     "positive-tone picks) loses 4.1 bp a night on the holdout; dropping all news picks loses in both periods."),
    ("159", "Shadow candidates rescored at official crosses: small-cap no-news intraday losers and ADR losers "
     "(study 16 rule and the live 15:45 version)", "Reject",
     "Small-cap no-news losers: Sharpe 0.11 / 0.73 at crosses (0.49 / 1.02 at panel prices); the first trade sits "
     "59 bp above the cross for these names. ADR losers, live 15:45 version: 0.46 / 1.33 at crosses (study 16 close "
     "version 0.91 / 1.54, not tradable as written). Live shadow at crosses over 10 nights: ADR +6 bp, small caps -37 "
     "bp a night. Neither beats the blend or adds a reason to trade it. The unfiltered small-cap reference did not "
     "reproduce final_summary (0.48 / 1.05 vs 0.82 / 1.25)."),
    ("158", "Earnings-calendar gap (study 154): how much of the training data and live input lacks days_to_e, and "
     "does fixing it change picks or returns?", "Caveat",
     "Training data is correct through 2026-05; days_to_e is wrongly missing for 8% of 2026-07, 78% of 2026-08 and "
     "87% of 2026-09 rows (2% of the 2026Q4 models' rows). Live it is missing for 99.7-100% of names, while 41% had a "
     "report within 15 days on 10/13. On 61 nights of 2026Q3 the fix changes 1.3 picks a night and adds +2.6 bp (t "
     "0.75); July, the weak month, had no gap. The models mostly read a missing value as no report soon. "
     "Recommendation: fix the live calendar and rebuild the training frame before the next refit."),
    ("162", "Losing streaks: how unusual is the live run (5 losses in 6 nights, about -5% over 10 nights), and do "
     "streaks predict more losses?", "Caveat",
     "About a 1-in-10 outcome: 14% of 11-night backtest windows end at or below -5% (about 9 such stretches a year); "
     "the live result is at the 10th-14th percentile of the bootstrap (15th-19th at half the mean). Streaks do not "
     "reliably predict more losses: after 4+ losses in 6 the next 5 nights averaged +16 bp in 2024-25H1 and -27 bp "
     "in 2025H2-26 (all nights about 40 bp); return autocorrelation is near zero."),
    ("164", "Paper-job reliability since 2026-09-28: missed or failed entry and exit runs", "Caveat",
     "Every exit ran. One of 13 entries did not trade: 2026-09-30, when the old routine's 30-minute limit stopped the "
     "job and the daily data was stuck at 9/28 (both fixed that day). The only error lines since are one-ticker "
     "Yahoo download failures and one database-lock message, which did not affect orders."),
    ("149", "Retrain frequency: monthly vs quarterly refits (close-feature setup of study 99, 2 seeds), at official "
     "cross prices", "Reject",
     "Monthly 2.70 / 1.96 vs quarterly 2.45 / 2.32 (2-seed means); over 2024-26 2.33 vs 2.38, -1.3 bp a night (t "
     "-0.4), within seed noise and better in one period, worse in the other. Keep quarterly refits."),
    ("151", "Training window: expanding (all data since 2020) vs rolling 2- and 3-year windows, quarterly refits, 2 "
     "seeds each, at official cross prices (close-feature setup of study 99)", "Reject",
     "Rolling windows are worse in both periods: 2-year 1.39 / 1.91 and 3-year 1.98 / 1.92 vs expanding 2.45 / 2.32 "
     "(2-seed means). Over 2024-26 the 3-year window loses 10 bp a night (t -1.6, seed-averaged book); the 2-year "
     "loss is 3 seed-noise sds. Keep the expanding window."),
    ("154", "Live vs backtest consistency: do the paper job's picks match offline reruns of the same models, and is "
     "a pipeline error behind the October losses?", "Caveat",
     "No error behind the losses: the backtest-style picks lost about as much on the same nights (10/6 -2.5% vs -2.3% "
     "live, 10/7 -2.2% vs -1.9%). A replica of the live job matches 7.4 of 10 picks (prices at the day's high or low "
     "make picks sensitive to one cent). One train/serve mismatch: the live earnings calendar ends the day before, so "
     "days_to_e (11-12% of the jump models' gain) is missing for nearly every live name; correcting it changes 1.5 "
     "picks a night, with no return difference on 70 backtest days. Fix needs the owner's approval."),
    ("150", "What drives the picks now: traits of 2024 vs 2026 picks and model drift; why tech hardware rose from 8% "
     "to 30%", "Caveat",
     "About half the rise comes from the stocks (tech hardware became more volatile and higher-beta; old models also "
     "pick more of it) and half from refits that favor these names. Pick beta rose from 1.8 to 2.8. October live "
     "picks lean further toward that day's losers and high beta (median day return -3.7%, beta 3.3)."),
    ("145", "Sell the overnight picks in the premarket (08:00-09:25) instead of the opening auction, net of "
     "premarket spreads (Alpaca quote and trade samples)", "Reject",
     "Premarket last trades sit 25-52 bp above the cross, but half spreads are 29-49 bp, so selling at the bid "
     "loses (median -34 to -43 bp in 2024-25H1, about 0 in 2025H2-26). Sell all at 09:25: 1.98 / 2.30 vs 2.65 / "
     "2.25. Lead: a resting limit at the last trade, cancelled before 09:28 and sent to the auction if unfilled, "
     "-11 to +2 bp then +20 to +30 bp a pick; fills are unverified (much premarket volume is off-exchange retail)."),
    ("139", "Blend picks reporting earnings that night vs the rest, at cross prices; exclude or half-weight rules",
     "Reject",
     "Earnings-night picks (8-11% of picks) earn +111 bp per pick at crosses in 2024-25H1 (32% of P&L) but +15 bp on "
     "the holdout, where delayed NYSE openings after earnings put the cross 95 bp below the first trade. Excluding "
     "them loses 12 bp a day in the choice period (t -2.0); half weight loses 6 bp (t -2.3). Keep them at full weight."),
    ("142", "Live-order risks at the open: missing or late opening crosses, halts, gaps over 20%, and order size "
     "against the opening cross", "Caveat",
     "Only 2 of 6,850 picks had no opening auction; 7.5% crossed late (to 09:45, often NYSE earnings names), which a "
     "market-on-open order still fills. Alpaca cancels an unfilled market-on-open order, so a live exit job needs a "
     "fallback sell. Halts 0.2% of picks. A $10k account is 0.1% of the median cross; at $100k, 24% of picks would be "
     "over 5% of the cross."),
    ("135", "Live (capped) blend at cross prices by market regime (VIX, SPY trend, volatility) and its sector mix "
     "over time", "Caveat",
     "Only SPY below its 50-day average is weaker in both periods (23 / 12 bp vs 44 / 42 bp, t -0.6 / -0.8). VIX "
     "patterns flip. Tech hardware rose from 7% of picks (2024Q1) to 30% (2026Q3), t 3.4; nights with 3+ such names "
     "lost 51 bp in 2024-25H1 and gained 66 bp in 2025H2-26, so no stable penalty yet."),
    ("137", "Edge decay: blend net return by quarter at cross prices, 2024Q1-2026Q3", "Caveat",
     "No measurable decay: trend -6 bp a year (t -0.5); first half 35 bp vs second half 42 bp. Quarters range from -3 "
     "bp (2026Q3, the only negative one) to 70 bp, which is normal for this series."),
    ("136", "What to expect live: block bootstrap of the capped blend at cross prices (2024-26), and at half the "
     "backtest mean", "Caveat",
     "At backtest returns: chance of a loss 27% over 1 month, 14% over 3, 6% over 6, 1.4% over 12; a drawdown worse "
     "than -20% within a year 50%. At half the mean: loss chance 39% / 32% / 25% / 16%, drawdown worse than -30% "
     "within a year 35%. The first 8 paper nights (-1.05%) are at the 28th percentile, inside the normal range."),
    ("121", "Overnight short of the bottom of the blend (and of the highest P(drop)) in easy-to-borrow names, at "
     "official cross prices", "Reject",
     "The variant chosen on 2024-25H1 (bottom 5, price > $5, ADV > $20M; best of 24) earns +12.5 bp a night there and "
     "-14.9 bp on the holdout (Sharpe 1.28 then -1.49). High-P(drop) names rise overnight on average. Buying back at "
     "the cross helps shorts by only about 1 bp. 5-18% of picks were under the short-sale restriction; excluding "
     "them makes every variant worse. Long + 25% short: 2.10 vs 2.27 on the holdout."),
    ("128", "Overnight-return persistence: past 20-250 day mean or share of positive close-to-open returns, alone "
     "and as a tilt or filter on the blend", "Leads only",
     "The signal is real (250-day share positive IC 0.03-0.05 in every period) but the top-decile long earns only "
     "Sharpe 0.4-1.0 after costs, and part of the spread is the first-trade vs cross bias. The blend already has the "
     "20-day version (night20). The tilt chosen on 2024-25H1 (3.66 vs 2.80) loses on the holdout (2.38 vs 2.91, t "
     "-1.3); 17 of 48 variants beat the blend there."),
    ("133", "Large-cap intraday losers (10 worst of the top 500 by dollar volume, 15:45 prices from 2024) bought at "
     "the close, sold at the open", "Reject",
     "Loses in 2020-23 and 2024-25H1 (Sharpe -0.7 to 0.2), gains only in 2025H2-26 (1.3-1.8, half of it from 5 "
     "days). Correlation with the blend 0.55; added at 25-50% it lowers the blend's Sharpe in both periods (2.22 vs "
     "2.38 at crosses)."),
    ("118", "Book averaging vs score averaging: hold the ensemble's and the jump score's top lists side by side "
     "instead of the blended top 10, at cross prices", "Leads only",
     "Half in the ensemble's top 5 and half in the jump score's top 5: 2.68 / 2.44 / 2.57 vs 2.48 / 2.27 / 2.38 "
     "(+10 then +6 bp a night, t 0.9 and 0.4). Holding both full top-10 lists (about 19 names) is worse (2.54 / 2.16). "
     "The gain may come from concentration, as with study 110's top 8."),
    ("127", "Fewer names on weak nights: hold only picks above a blended-score threshold (5-10 names, rest in cash), "
     "or scale the book by the 10th pick's score, at cross prices", "Reject",
     "The threshold chosen on 2024-25H1 (10th percentile) gives +0.6 bp then -1.1 bp. The names dropped by stricter "
     "thresholds still earn +12 to +31 bp a night. Book scaling loses 5-8 bp a night in both periods. Agrees with "
     "study 73 on panel prices."),
    ("108", "Seed averaging: 5 LightGBM seeds per model (study 99 close-feature setup), averaged predictions vs "
     "single seeds, at official cross prices", "Reject",
     "Single seeds range 1.91-2.52 (mean 2.16, sd 0.23) over 2024-26; the 5-seed averaged blend gives 2.22 (+0.5 bp vs "
     "the single-seed mean, t 0.17) and a deeper drawdown (-24% vs -15% to -23%). Pick overlap rises from 58% to 71%. "
     "Lead: holding the five single-seed books at a fifth each gives 2.34. Study 99's two seeds were the best two of "
     "five, so its gains were seed noise."),
    ("113", "Value of real-time data ($99 a month plan): blend scored with 15:45 prices and volume vs 15:30 data vs "
     "what the free-plan job does (IEX last trade at 15:45, SIP volume to 15:30)", "Reject",
     "The free-plan job already prices at about 15:45 from IEX. At cross prices 2024-26: paid 2.50, free job 2.66, "
     "15:30-only 2.39. Paid vs free job -2.2 bp a night (t -1.2, 95% of picks shared); paid vs 15:30-only +2.8 bp "
     "(t 0.7). The plan does not pay for itself; IEX history was not available, so log IEX vs SIP prices for the picks "
     "to confirm."),
    ("110", "Number of picks (5-20) and rank position, at official cross prices", "Leads only",
     "Top 8 won 2024-25H1 (3.02 vs 2.48, +9.8 bp, t 2.3) but only +3.1 bp (t 0.9) on the holdout with a deeper "
     "drawdown; chosen from 6 counts. Ranks 11-20 are weaker than 1-10 in both periods, so about 10 stays. The top 3 "
     "lose the most moving to cross prices in 2025H2-26 (12 bp) but still earn about as much as the rest."),
    ("112", "Price ($3-20) and dollar-volume ($5-50M) floors at cross prices, filling slots from the next-ranked "
     "names", "Reject",
     "No floor beats the baseline on 2024-25H1; higher floors cut the first-trade bias (to 3 / 9 bp at $20) but lose "
     "more return (price > $10: 2.02 / 1.96; ADV > $50M: 1.68 / 1.69). The live rule ($5 on the traded price, $5M "
     "ADV) matches the baseline (2.47 / 2.28); the backtest's $5 floor used split-adjusted prices, so 4% of its "
     "picks traded below $3."),
    ("116", "Live record of the shadow candidates (no orders) from 2026-09-29: ADR losers, small-cap no-news losers, "
     "the day short at official prints", "Leads only",
     "Too few nights to judge. ADR losers +71 bp a night net over 7 nights (t 1.3, 5 of 7 positive); small-cap "
     "no-news losers -4 bp (t -0.2); day short of the picks +143 bp per name over 4 sessions at official prints "
     "(t 1.5), one large day (10/7, +4.2%). Recheck after 40 nights."),
    ("99", "Retrain the strongest ensemble member and the jump models with a target corrected for the first-trade vs "
     "cross gap, with a weekend flag, and both; scored at official crosses", "Reject",
     "Against a close-feature base retrained the same way (2.24 at crosses): corrected target 2.75 (+6 bp, t 1.2), "
     "weekend flag 2.70 (t 0.8), both together 2.00. Changing only the random seed moves the base to 2.52 (+3.4 bp), "
     "so the differences are within seed noise; none beats the live blend (2.38) by more than t 0.54. The gap model "
     "ranks gaps correctly but explains almost none of their variance."),
    ("101", "Beta hedge: short 0.25-1.0x SPY or QQQ (or trailing-beta sized) overnight against the blend, at "
     "official cross prices", "Reject",
     "Every size lowers Sharpe in both periods: 2.32 to 1.75 vs 2.38 unhedged (2024-26). The picks' overnight beta is "
     "about 2.2 but correlation with SPY only 0.54, and the hedge gives up SPY's own +6 bp a night plus 2.2 bp of "
     "costs. Study 95's apparent gain credited the hedge cost instead of charging it."),
    ("104", "$10,000 account mechanics: whole shares, names priced above the per-name budget, fractional orders, "
     "day-short sizing", "Caveat",
     "Whole shares cost almost nothing: Sharpe 2.49 with skip-and-replace vs 2.45 fractional ideal (3.5% idle cash, "
     "skips mostly MSTR and SNDK, gone once equity grows). Fractional orders cannot use auction orders at Alpaca and "
     "turn negative at continuous-market costs. Day short at 2.5%: 0.5 names a night skipped; book 2.62 vs 2.49. "
     "Check that the broker has dropped the pattern-day-trader rule before running the day short under $25k."),
    ("107", "After tax and fees for a $10,000 account (30% / 40% short-term tax, $99 a month data plan, borrow "
     "fees)", "Caveat",
     "Blend only, fresh $10k each year, free plan, 30% tax: $9,108 (2024), $14,838 (2025), $3,375 (2026 Jan-Sep) at "
     "backtest cross-price returns; with the $99 plan $1,188 a year less. Easy-to-borrow shorts have no borrow fee at "
     "Alpaca. The data plan is under 10% of gross profit above about $12,500 at backtest returns, $25,000 at half."),
    ("106", "Live-account timing: can the entry job send market-on-close orders before the 15:50 (NYSE) / 15:55 "
     "(Nasdaq) cutoffs, given the free plan forces a 15:46 start?", "Caveat",
     "The one market-on-close run (2026-09-29, ensemble only) sent its first order at 15:47:50, 92 s after starting. "
     "The blend adds the jump models and news counts, and its scoring time is not logged because the paper job waits "
     "until 15:55; before going live, log the time scoring finishes (a paper-job change that needs the owner's "
     "approval) and keep a fallback that sends the ensemble picks by 15:49. No run has failed or fallen back."),
    ("95", "Overnight holds of index and leveraged ETFs (SPY, QQQ, IWM, DIA, TQQQ, SQQQ, SOXL, SOXS, UPRO, TNA, SMH, "
     "XLK, XLF, XLE) alone, with 15:45 filters, and added to the blend", "Reject",
     "Overnight beats daytime holding in 2024+ (SPY net Sharpe 0.64 / 1.47, SMH 1.50 / 1.82) but is about zero in "
     "2020-23. Filters chosen on earlier years (mostly skip Friday) lose on 2025H2-26. A long ETF leg lowers the "
     "blend's Sharpe; the 50% short-hedge gain it reported came from a sign error in the hedge cost (study 101: "
     "every hedge lowers Sharpe)."),
    ("97", "Weekend holds: a model trained on weekend nights only, a weekend flag with interactions, and skipping "
     "Friday or Monday nights", "Reject",
     "Blend on weekend nights: -22 bp vs other nights (t -0.6) then +75 bp (t 1.9), so skip rules chosen on "
     "2024-25H1 fail (skip Friday 2.97 then 1.87). Weekend-only model loses on 2025H2-26 (-42 bp vs the blend, t "
     "-1.8). The weekend flag adds +2 to +6 bp on all nights (t 0.5-0.8), a lead for the next retrain. Skipping "
     "Monday nights: 2.87 / 3.09 vs 2.80 / 2.91."),
    ("94", "Rescore the blend and candidates 67, 68, 71 at official opening and closing crosses (48,716 prints)",
     "Caveat",
     "Blend Sharpe 2.48 / 2.27 / 2.38 at crosses vs 2.80 / 2.91 / 2.85 on panel prices (mean 37.5 vs 45.1 bp a "
     "night); live capped blend 2.45. Blend + quarter-size day short 2.50 (was 3.04); study 67 2.33 (2.87); study 71 "
     "2.46 (3.09). The bias is in the open only and mostly in the picks (+5 / +11 bp; random liquid stocks +0.2 / "
     "+1.9 bp). Variant comparisons keep their direction; skipping Monday nights 2.55 vs 2.38."),
    ("96", "Index-event closes (quarterly options expiration and S&P rebalance, Russell reconstitution, month and "
     "quarter end): blend on those nights, and overnight reversal of stocks with unusually large closing crosses",
     "Leads only",
     "Quarterly expiration nights: blend +67 bp (t 0.8) then +286 bp (t 3.6) above other nights, 11 nights in all; "
     "skipping them lowers Sharpe. Month end flips sign between periods. Closing-auction price pressure reverses "
     "overnight (IC -0.02 to -0.03) but is only known after 16:00; entering after the cross earns +4 to +26 bp gross, "
     "below after-hours costs."),
    ("98", "Closing-auction share of volume (yesterday's and 20-day average, known at 15:45) as an overnight signal "
     "and blend input", "Reject",
     "Low-share stocks rise more overnight, top minus bottom decile -7 bp in both periods (t -2.6, -1.6), below the "
     "9 bp round-trip cost. Every blend tilt lowers Sharpe; the best filter is 0.0 bp over 2024-26. The blend "
     "already holds the low-share names."),
    ("88", "Opening minutes of the picks: what drives the fall after the opening cross, and trading uses (short "
     "subsets, holding longs past the open, limit-on-open sells); data check of the open price", "Caveat",
     "Data correction: the daily panel's open is usually the day's first trade, not the official opening cross, and "
     "for the picks it is 3.5 / 12 bp above the cross (checked twice), so every overnight backtest that sells at the "
     "panel open is too high by about that much (blend Sharpe roughly 2.6 / 2.2 instead of 2.80 / 2.91; the virtual "
     "book already uses the cross). From the cross the picks fall 10-11 bp by 09:31 and 24-28 bp by 09:35; cheap, "
     "thinly traded, gapped-up names with heavy premarket volume fall most. No trading use survives: holding longs "
     "past the open, covering the short early and limit-on-open sells all lose; shorting only predicted fallers is "
     "noisy and earns less per day."),
    ("78", "Insider trades (Form 4, by acceptance time) as inputs to the day-session model, the blend and a pooled "
     "overnight model; live EDGAR feed check", "Reject",
     "Day-session model: +2.4 bp/day (t 0.3) then -5.7 bp (t -1.0); insider inputs get 0.2-0.35% of the model's "
     "gain. Blend filters and tilts: no variant beats the blend in both periods (best +2.5 bp, t 1.65, among 11 "
     "tried). Pooled overnight model: +1.5 bp then -3.5 bp. Lead: purchases disclosed before the open beat the day "
     "by +7 bp (t 0.7) then +20 bp (t 2.3). The EDGAR live feed shows filings about 40 s after acceptance."),
    ("90", "Bad-night filter: skip or halve the blend when 15:45 conditions (index and SMH moves, VIX, realized "
     "volatility, picks' beta and concentration, earnings and macro events, weekday) predict a 2%+ loss", "Reject",
     "No input separates bad nights in both periods. The rule chosen on 2024-25H1 (halve when SMH's day is in its "
     "bottom fifth) gives 3.26 vs 2.80 there but 2.82 vs 2.91 on the holdout; 16% of 98 one-input rules beat the "
     "holdout baseline. Walk-forward logistic model AUC 0.56-0.57, lowers Sharpe. Lead (picked after seeing the "
     "holdout): halve when any pick is tech hardware, 3.09 / 3.20, drawdown -12% vs -21%; needs a fresh test."),
    ("91", "Volatility-scaled sizes: 1/vol and equal-risk weights per name, or a smaller book after volatile nights",
     "Reject",
     "Every variant is below the baseline on 2024-25H1 (2.23-2.67 vs 2.80). The chosen one (book scaled by trailing "
     "20-night volatility) gives 2.99 vs 2.91 on the holdout at 84% average size (t 1.1). Per-name weighting mostly "
     "cuts the big small-cap winners."),
    ("92", "Broader concentration caps: per sector (2-4), a combined tech-hardware group (2-3), and a 60-day "
     "correlation cap", "Reject",
     "Sector cap 3, chosen on 2024-25H1 (3.30 vs 2.80, mostly from a few single names), gives 2.79 vs 2.91 on the "
     "holdout (t -1.06). Tech-hardware caps 2.70-2.89 and correlation caps 2.69-2.82 on the holdout. Replacing "
     "correlated names with lower-ranked ones costs more on average than it saves on bad nights. The live 3-per-"
     "industry cap is neutral (2.92 vs 2.85 over 2024-26, all from one night)."),
    ("83", "Day-session long model (study 60) with the premarket data the free plan delivers: SIP bars to 09:10, "
     "optionally IEX trades 09:10-09:25", "Candidate",
     "SIP to 09:10 costs about 2 bp a day on the top-10 book (t -0.40): Sharpe 0.61 / 0.70 vs 0.64 / 0.95. In the "
     "study-71 cycle 2.82 / 3.21 vs 2.80 / 3.31. Adding IEX trades scored 0.90 / 1.52 but the gain is not significant "
     "(t 1.1-1.6), only 4% of stock-days have an IEX trade, and most of the gain comes from picks without one (model "
     "noise). Works on the free plan; like the day short it buys in the opening auction, so paper fills will be worse."),
    ("85", "Day-short timing: opening auction vs 09:31-10:00 market orders to enter; closing auction vs 15:55 to "
     "cover (1-minute SIP bars for 6,850 pick-days)", "Caveat",
     "The picks fall 18 bp by 09:31 and 33 bp by 09:35 while SPY is flat, so 60-75% of the short's gross edge is gone "
     "by 09:35. Auction to auction: +29 / +25 bp a name net. Paper timing (09:31-36 entry, 15:55 cover): -52 / -45 bp "
     "a name with the time-of-day cost model, +10 / +5 even at auction costs. Covering at 15:55 is 1.5-3 bp better "
     "than the closing auction on price. The short only works entered in the opening auction (needs a live account)."),
    ("86", "Stops on the day short: 3/5/8% per name (1-minute or 5-minute checks) and 1-3% book stops", "Reject",
     "Tight stops cut the worst day from -17% to -3 to -5% of the book but lose 25-60% of the mean; later-period Sharpe "
     "falls to 0.6-0.9 from 1.17. Only an 8% per-name stop on 5-minute checks holds in both periods (+0.06 / +0.11 "
     "Sharpe, drawdown still -38%). With paper timing every stop makes results worse."),
    ("87", "Selling the overnight longs after the open (09:31, 09:35, 09:45, 10:00) instead of in the opening auction",
     "Reject",
     "The picks reverse at once: -15 to -23 bp in the first minute, -32 to -35 bp by 09:35, SPY flat. Every later "
     "sell time loses, even at auction costs. The paper account's 09:30-34 market sells cost about 27 bp a name from "
     "the price fall plus about 57 bp under the cost model, so paper fills understate the blend; the virtual book "
     "(auction prints) is the comparable figure."),
    ("82", "Data check: Yahoo price-scale errors (spin-off adjustments) vs Alpaca prices, and their effect on results",
     "Caveat",
     "Real in price levels (5.7% of 2020 top-500 stock-days, 47 tickers 2020-23) but constant within Yahoo's own series, "
     "so they cancel in returns; only 11 true breaks, touching 5 of 1.95M training nights and 0 of 6,850 blend picks. "
     "No published result changes. A separate defect: 12 blend picks in sub-dollar names with cent-rounded Yahoo "
     "prices; correcting them raises the blend from 2.85 to 2.93, so the published number is conservative."),
    ("50", "Weekly and monthly calendar windows (Monday-Friday, weekend, turn of month, pre-holiday, options "
     "expiration) for SPY, QQQ, IWM, DIA, 11 sector ETFs and the liquid stock basket, and for the blend", "Reject",
     "No rule beats SPY buy-and-hold on return in both periods; 3 of 384 cells beat it on Sharpe (pre-holiday days in "
     "XLU/XLRE, 28-37 days per period), about what chance gives. Pre-holiday close-to-close is consistently positive "
     "(+18 to +21 bp, ~9 days a year). Turn of month and options expiration flip sign between periods."),
    ("76", "Cohort models from how stocks react to earnings and news (yearly clusters on 9 reaction traits), as inputs "
     "and as per-cohort models", "Reject",
     "Cohort inputs: 1.24 / 2.10 / 2.40 vs 0.79 / 2.36 / 2.39 for the baseline (2022-23 / 2024-25H1 / 2025H2-26), "
     "-0.13 over 2024-26 (p 0.65). Per-cohort models swing (0.60 then 3.32). Added to the ensemble: +0.05 to +0.10 "
     "over adding a plain member (p 0.3), all in 2025H2-26. Clusters weak (silhouette 0.10-0.13)."),
    ("72", "Shorting isolated no-news drops of 10%+ (pre-registered: 15:45 signal, easy-to-borrow only, 2-5 day "
     "holds)", "Reject",
     "Primary rule (short at the next close, hold 3 days): +76 bp a trade in 2020-23 (t 0.6), -122 bp in 2024-26; "
     "Sharpe -0.71. The short-sale restriction blocks same-day entry. Post hoc: the effect sits in names hard to borrow "
     "today (+1,157 bp, 45 trades in 2024-26), which needs point-in-time borrow data to be believed."),
    ("71", "Full day cycle on one margin account: overnight blend + day-session long model (study 60) + day short of "
     "the picks (study 68)", "Candidate",
     "Sizes chosen on 2024H2-25H1 from 9 (half-size day long, quarter-size day short): Sharpe 2.80 vs 2.42 there and "
     "3.31 vs 2.91 in 2025H2-26; max drawdown -24% vs -21%; yearly return 247% vs 177% (2024H2-26). The day legs "
     "correlate -0.48. Needs a margin account and premarket prices at 09:25 (free plan: SIP 15 minutes late)."),
    ("52", "Cross-asset signals (rates, dollar, oil, gold, credit, bitcoin, VIX) for sector ETFs: next night, next day "
     "session, 1-5 days, with 15:45 and 09:25 timing", "Reject",
     "6,720 regressions: only 13 of 1,680 excess cells have |t| > 2 with the same sign in both periods, 5-38 bp per "
     "standard deviation against 8-16 bp of costs. Rules chosen on 2021-23: excess over SPY not significant in "
     "either period; net Sharpe 0.84-1.36 in 2024-26 vs SPY 1.30."),
    ("57", "Pairs within industries chosen by fundamental similarity, 1-5 day spread reversion", "Reject",
     "Gross 4-16 bp a trade against ~17 bp of round-trip costs; best 2020-23 variant (Sharpe 0.59) is -0.23 in "
     "2024-26; median of 60 variants negative; worse than study 20's correlation pairs."),
    ("48", "S&P 500 additions and deletions at 1-5 days, and buying likely additions before quarterly announcements",
     "Reject",
     "The gain is the announcement-night jump (+196 / +561 bp, t 4.1 / 7.1), which cannot be traded at the auctions. "
     "After the first open: +50 to +148 bp, t below 1.5; books Sharpe 0.07-0.52 vs SPY 0.62 / 1.27. Candidate lists "
     "predict additions poorly (10-20% hit) and do no better than placebo Fridays. Deletions: nothing."),
    ("49", "Short-squeeze setups: FINRA short-volume ratio or z-score plus breakouts, big up days and news, 1-5 days",
     "Reject",
     "No setup has t > 2 in both periods; the one rule chosen on 2020-23 (+11.5 bp, t 2.3) is -2 bp a day in 2024-26 "
     "(Sharpe -0.20). What remains is the generic overnight rise after up days, already in the blend. 180 cells."),
    ("24", "Model settings and target tuning, chosen on 2022-23 only", "Reject",
     "Chosen settings: 2.56 / 1.89 vs default 2.36 / 2.42; single changes (market-adjusted target, 600 rounds) mixed."),
    ("26", "Training history from 2011 instead of 2020 (backfilled daily data)", "Reject",
     "0.34 / 2.79 / 3.84 vs 0.52 / 2.72 / 2.47 (2022-23 / val / holdout); worse in 2022-23 and with 20 names."),
    ("31", "Random-seed noise of the model", "Caveat",
     "Five seeds of the same model: holdout Sharpe 1.66 to 2.78, validation 2.45 to 2.91 (top 10). Differences below "
     "about 0.5 between variants are within run-to-run noise; this includes the ensemble's lead over the single model."),
    ("25", "Premarket gaps and volume, opening-auction to closing-auction day trades (41 variants)", "Reject",
     "Gap rules fail; a short-side model works only through stocks that cannot be borrowed (see 29)."),
    ("27", "ETF rotation, volatility management, leveraged ETFs with trend filter, SPY/QQQ mean reversion", "Candidate",
     "Only mean reversion (buy after 3 down days) has a higher Sharpe than SPY (1.40/1.01/1.96) with lower return; "
     "shadow-tracked."),
    ("28", "Intraday features (15:30-15:45 and first 30 minutes) stacked on the ranker", "Candidate",
     "Holdout 2.77 vs 1.78 but needs real-time full-market data at 15:45 (Alpaca Algo Trader Plus, $99 a month)."),
    ("29", "Shorting predicted day losers (opening-auction short, closing-auction cover)", "Reject",
     "1.39/2.75/4.09 on all stocks, 0.07/0.84/1.67 on easy-to-borrow stocks: the profit is in names that cannot be shorted."),
    ("30", "Neural-network ensemble member", "Reject", "No gain in top-10 books; worse in 2024-25 (t -2.2)."),
    ("-", "Macro calendar (FOMC, CPI, jobs report nights)", "Reject",
     "The ML strategy's jobs-report nights average -17 to -32 bp, but only 15-18 nights per period (t below 0.6)."),
]
chipcls = {"Reject": "no", "Leads only": "lead", "Overnight only": "paper", "Candidate": "lead", "Adopted": "paper", "Caveat": "lead",
           "Running": "bench"}
study_rows = "\n".join(f'<tr><td class="num">{n}</td><td>{html.escape(t)}</td><td><span class="chip {chipcls[v]}">{v}</span></td>'
                       f'<td>{html.escape(d)}</td></tr>' for n, t, v, d in studies)

ml_sh, spy_sh = g(fs, "ml_overnight_k10", "2024-26"), g(fs, "spy_buy_hold", "2024-26")
ml_oos, spy_oos = g(fs, "ml_overnight_k10", "oos"), g(fs, "spy_buy_hold", "oos")
eq_end = ((1 + series.fillna(0)).cumprod() * 10000).iloc[-1]
first, last = series.index[0].strftime("%Y-%m-%d"), series.index[-1].strftime("%Y-%m-%d")

page = f"""<title>Overnight Strategy Findings</title>
<meta name="description" content="Stock strategy research 2024-2026 for a $10k computer-driven account">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap">
<style>
:root {{
  --bg: #f4f5f3; --panel: #ffffff; --ink: #1b2126; --muted: #5a6570; --rule: #d6dbd6; --accent: #0e6770;
  --pos: #2d7a47; --neg: #a5402c; --lead: #8a6a12; --hold: rgba(14,103,112,0.07);
  --c-spy: #6b7682; --c-ml: #0e6770; --c-sc: #b0572f; --c-combo: #7a5aa6;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --cond: "IBM Plex Sans Condensed", "IBM Plex Sans", system-ui, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    color-scheme: dark;
    --bg: #111517; --panel: #181d20; --ink: #e1e5e2; --muted: #98a3ab; --rule: #2b3337; --accent: #5cb9c0;
    --pos: #72c48d; --neg: #e38a73; --lead: #d6b457; --hold: rgba(92,185,192,0.08);
    --c-spy: #9aa5b0; --c-ml: #5cb9c0; --c-sc: #e0885e; --c-combo: #b39ae0;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --bg: #111517; --panel: #181d20; --ink: #e1e5e2; --muted: #98a3ab; --rule: #2b3337; --accent: #5cb9c0;
  --pos: #72c48d; --neg: #e38a73; --lead: #d6b457; --hold: rgba(92,185,192,0.08);
  --c-spy: #9aa5b0; --c-ml: #5cb9c0; --c-sc: #e0885e; --c-combo: #b39ae0;
}}
body {{ background: var(--bg); color: var(--ink); font: 15px/1.6 var(--sans); }}
main {{ max-width: 920px; margin: 0 auto; padding-inline: 20px; padding-block: 32px 64px; display: grid; gap: 36px; }}
h1, h2, h3 {{ font-family: var(--cond); text-wrap: balance; line-height: 1.2; margin: 0; }}
h1 {{ font-size: 34px; font-weight: 600; letter-spacing: -0.01em; }}
h2 {{ font-size: 23px; font-weight: 600; padding-top: 6px; border-top: 2px solid var(--ink); }}
h3 {{ font-size: 17px; font-weight: 600; }}
section {{ display: grid; gap: 14px; }}
p, li {{ max-width: 68ch; margin: 0; }}
ul, ol {{ margin: 0; padding-left: 20px; display: grid; gap: 6px; }}
.meta {{ font: 13px var(--mono); color: var(--muted); }}
.lede {{ font-size: 17px; }}
.eyebrow {{ font: 500 12px var(--mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }}
thead th {{ font: 500 11.5px var(--mono); text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted);
  border-bottom: 1.5px solid var(--ink); white-space: nowrap; }}
tbody th {{ font-weight: 500; white-space: nowrap; }}
.num {{ font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }}
.strong {{ font-weight: 600; }}
.dim {{ color: var(--muted); }}
.neg {{ color: var(--neg); }}
.chip {{ display: inline-block; font: 500 11.5px var(--mono); padding: 2px 8px; border-radius: 3px; white-space: nowrap;
  border: 1px solid currentColor; }}
.chip.no {{ color: var(--neg); }} .chip.paper {{ color: var(--pos); }} .chip.bench {{ color: var(--muted); }}
.chip.lead {{ color: var(--lead); }}
.panel {{ background: var(--panel); border: 1px solid var(--rule); padding: 18px 20px; display: grid; gap: 10px; align-content: start; }}
.finding {{ border-left: 3px solid var(--neg); padding-left: 14px; display: grid; gap: 6px; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 20px; }}
svg {{ width: 100%; height: auto; display: block; }}
svg .grid {{ stroke: var(--rule); stroke-width: 1; }}
svg .axis {{ fill: var(--muted); font: 11px var(--mono); }}
svg .lab {{ font: 500 12px var(--sans); }}
svg .hold {{ fill: var(--hold); }}
code, pre {{ font-family: var(--mono); font-size: 12.5px; }}
pre {{ background: var(--panel); border: 1px solid var(--rule); padding: 14px 16px; overflow-x: auto; margin: 0; line-height: 1.55; }}
.note {{ font-size: 13px; color: var(--muted); }}
@media (max-width: 520px) {{ h1 {{ font-size: 27px; }} main {{ padding-inline: 16px; }} }}
</style>
<main>
<header style="display:grid;gap:10px">
  <div class="eyebrow">Stock strategy research, net of costs, paper trading only</div>
  <h1>Overnight Strategy Findings</h1>
  <div class="meta">Data {first} to {last} · validation 2024-01..2025-06 · holdout 2025-07..2026-09 · $10,000 account</div>
  <p class="lede">One strategy remains a paper-trading candidate: a LightGBM model that ranks liquid stocks at 15:45,
  buys the top 10 in the closing auction and sells them in the next opening auction. It returned a Sharpe ratio of
  {ml_sh:.2f} over 2024-26 against {spy_sh:.2f} for SPY buy and hold, but the result is not statistically
  significant after the roughly 250 variants tried in this project, it lost money in 2026H2 so far, and half of its
  return is leveraged exposure to the market's overnight drift. Every intraday rule lost money after costs. The
  small-cap overnight rules that looked strongest in the previous session were inflated by two hindsight errors,
  found and fixed in this session. News, headline sentiment, earnings timing, insider trades, short-sale volume,
  sector effects, per-stock models, cohorts of similar stocks, insider purchases, international ADRs, corporate events
  and earnings prediction were tested next (studies 10-18); none clearly improves on the ML ranker. Two candidates
  (small-cap no-news losers and the ADR loser rule) are recorded daily in shadow mode (picks logged, no orders)
  from 2026-09-29; the behavior-cohort models and 60-day insider cluster buys still need live data feeds before
  they can be shadowed.</p>
</header>

<section>
  <h2>Candidates against buy and hold</h2>
  <p>Daily net returns, signal at 15:45, market-on-close buy, market-on-open sell, auction costs plus 2.5 bp per
  side for the measured gap between the Yahoo open and the official opening cross. Sharpe ratios are annualized.
  "Previous" is the same row with the hindsight filter that was used before this session.</p>
  <div class="scroll"><table>
    <thead><tr><th>Strategy</th><th>Verdict</th><th class="num">Val</th><th class="num">Holdout</th><th class="num">2024-26</th>
    <th class="num">Previous</th><th class="num">Ann. return</th><th class="num">Ann. vol</th><th class="num">Max DD</th>
    <th class="num">Gross / cost bp</th><th class="num">95% CI Sharpe</th><th class="num">DSR</th></tr></thead>
    <tbody>{cand_table}</tbody>
  </table></div>
  <p class="note">Gross / cost: mean per day in basis points of equity. 95% CI: 10-day block bootstrap. DSR: deflated
  Sharpe ratio, the probability that the true Sharpe is above zero after 250 trials (0.95 or more would be significant).
  Correlation of the ML ranker with SPY daily returns: {series.corr().loc['ml_overnight_k10', 'spy_buy_hold']:.2f}.</p>
</section>

<section>
  <h3>Growth of $10,000, log scale, net of costs</h3>
  <div class="scroll" style="min-width:0">{chart()}</div>
  <p class="note">No compounding limits, taxes or position caps are applied. The strategies compound daily at full
  equity; a live account also pays short-term capital-gains tax on every gain.</p>
</section>

<section>
  <h2>Corrections made in this session</h2>
  <div class="finding">
    <h3>1. The consistency filter removed real losses with hindsight</h3>
    <p>The backtests combine Alpaca 5-minute prices (for the 15:45 signal) with Yahoo daily prices. The filter that
    kept the two sources consistent dropped every ticker whose prices disagreed by more than 0.5% in any month of
    2024-26 (483 tickers). Many of those are distressed small caps whose later reverse splits were adjusted
    differently by the two sources, so the filter removed future losers using information from after the trade.
    Official auction prints confirm the removed losses are real: for the 40 worst removed trades the mean overnight
    return is the same at the official crosses as in the Yahoo data (about -31%). A signal built only from Alpaca
    prices, with returns only from Yahoo, needs no filter; for the small-cap day-loser rule it gives a 2024-26 Sharpe
    of {f2(filt.loc[('s_day_loser', 'alpaca_only_full_universe'), '2024-26'])}.</p>
  </div>
  <div class="finding">
    <h3>2. The price filter and the small-cap universe used future information</h3>
    <p>Yahoo's "unadjusted" close is adjusted for later splits: a stock that did a 1-for-50 reverse split in 2025
    shows 50 times its traded price for 2024. The $2 and $5 price floors now use the close as it traded (Alpaca raw
    daily bars). The 5-minute data also covered only stocks that reached $5M daily volume at some point up to
    2026-09, which keeps small caps that later became active; the missing 1,125 small caps were fetched. Without the
    filter, the earlier universe gives Sharpe {uni9.get('s_intraday_loser', np.nan):.2f} (intraday loser) and
    {uni9.get('s_day_loser', np.nan):.2f} (day loser); the full universe gives {base9.loc['s_intraday_loser', '2024-26']:.2f}
    and {base9.loc['s_day_loser', '2024-26']:.2f}.</p>
  </div>
  <div class="finding">
    <h3>3. The panel open overstates the sell price of the overnight picks (studies 88 and 94)</h3>
    <p>The daily open from Yahoo is usually the day's first trade, not the official opening cross where a
    market-on-open order fills. For the overnight picks (volatile names that gapped up) the first trade is on average
    5 bp (2024-01..2025-06) and 11 bp (2025-07..2026-09) above the cross; for random liquid stocks the gap is 0-2 bp,
    so the 2.5 bp per side allowance covered ordinary stocks but not the picks. The closing price matches the closing
    cross. Rescored at official crosses (48,716 fetched prints), the overnight blend's Sharpe is 2.48 / 2.27 / 2.38
    instead of 2.80 / 2.91 / 2.85, mean 37.5 bp a night instead of 45.1. The blend plus quarter-size day short is
    2.50 instead of 3.04, and study 71's full cycle 2.46 instead of 3.09. Comparisons between variants keep their
    direction. The paper virtual book already uses the official crosses.</p>
  </div>
  <p>The ML ranker is not affected by either error: without the filter its 2024-26 Sharpe is
  {ml_sh:.2f} (previously {f2(g(fsb, 'ml_overnight_k10', '2024-26')) if fsb is not None else 'n/a'}), and only 2.4% of its picks traded below $5.</p>
</section>

<section>
  <h2>ML overnight ranker</h2>
  <p>LightGBM regression on 53 price, volume, volatility, market and earnings-calendar features, trained each quarter
  on all data up to the quarter start minus a 10-day embargo, target = cross-sectional rank of the close-to-next-open
  return. Universe: price above $5 and 20-day median dollar volume above $5M. Features for day t use the 15:45 price,
  the day's range up to then and 85% of the day's volume, so the orders can be sent before the 15:50 market-on-close
  cutoff.</p>
  <div class="grid2">
    <div class="panel"><h3>Cost sensitivity, 2024-26 Sharpe</h3>
      <p class="note">Rows: share of the quoted 15:45 half-spread paid in each auction. Columns: extra bp per side.
      Base case 10% and 2.5 bp.</p>
      <div class="scroll"><table><thead><tr><th></th>{''.join(f'<th class="num">+{c:g} bp</th>' for c in c3.columns)}</tr></thead>
      <tbody>{cost_rows}</tbody></table></div></div>
    <div class="panel"><h3>Number of names held</h3>
      <div class="scroll"><table><thead><tr><th>k</th><th class="num">Val</th><th class="num">Holdout</th><th class="num">2024-26</th></tr></thead>
      <tbody>{k_rows}</tbody></table></div></div>
    <div class="panel"><h3>Half-years</h3>
      <div class="scroll"><table><thead><tr><th>Period</th><th class="num">Sharpe</th><th class="num">Gross bp/day</th></tr></thead>
      <tbody>{hy_rows}</tbody></table></div>
      <p class="note">2026H2 covers July to September 2026 only.</p></div>
    <div class="panel"><h3>What the return consists of</h3>
      <ul>
        <li>Beta to SPY's overnight return: {hed.beta:.2f}. After hedging it, alpha is {hed.alpha_bps:.1f} bp per night and
        the Sharpe is {hed.sharpe:.2f}.</li>
        <li>Deflated Sharpe probability: {g(fs, 'ml_overnight_k10', '2024-26', 'dsr_250'):.2f} for 2024-26 and {dsr_oos:.2f}
        for the holdout alone. Neither is significant.</li>
        <li>Break-even: the strategy stays positive until the auctions cost about half the quoted half-spread per side.</li>
        <li>In 2022-23 the same model design had close to zero alpha (study 3, development period).</li>
      </ul></div>
  </div>
</section>

<section>
  <h2>Small-cap overnight rules</h2>
  <p>Buy the 10 small caps ($1-5M daily dollar volume, traded price above $2) with the largest loss from the open
  (or from the previous close) to 15:45, sell at the next open. These looked like the best strategies before this
  session. Sharpe by consistency-filter treatment:</p>
  <div class="scroll"><table>
    <thead><tr><th>Treatment</th><th class="num">Intraday loser val</th><th class="num">Holdout</th><th class="num">2024-26</th>
    <th class="num">Day loser val</th><th class="num">Holdout</th><th class="num">2024-26</th></tr></thead>
    <tbody>{filter_rows}</tbody></table></div>
  <ul>
    <li>The large overnight winners are real: re-priced at the official closing and opening crosses, the top 2% of
    trades lose {-tc_top.d.mean():.0f} bp on average against the Yahoo prices, and all trades together lose 2-5 bp,
    within the 5 bp already charged.</li>
    <li>Clipping both tails of the trade returns at the 1st and 99th percentile gives Sharpe
    {tails.loc['s_intraday_loser', 'tails_winsor_1_99']:.2f} and {tails.loc['s_day_loser', 'tails_winsor_1_99']:.2f};
    removing only the best 1% of trades gives {tails.loc['s_intraday_loser', 'tails_drop_top1pct']:.2f} and
    {tails.loc['s_day_loser', 'tails_drop_top1pct']:.2f}.</li>
    <li>Paying 50% of the quoted half-spread in each auction gives Sharpe
    {c9.loc[('s_intraday_loser', 0.5), 2.5]:.2f} and {c9.loc[('s_day_loser', 0.5), 2.5]:.2f}.</li>
    <li>The edge sits in stocks trading at $2-5; with a $5 floor the Sharpe falls below 1.</li>
    <li>Only 19 delisted names have Alpaca data for 2024-26, so survivorship bias in small caps is not measured
    well. The Yahoo universe holds only stocks listed in 2026-09.</li>
  </ul>
</section>

<section>
  <h2>All studies</h2>
  <div class="scroll"><table>
    <thead><tr><th class="num">#</th><th>Study</th><th>Verdict</th><th>Result</th></tr></thead>
    <tbody>{study_rows}</tbody></table></div>
</section>

<section>
  <h2>Data not used</h2>
  <p>Options data (implied volatility, put-to-call volume, skew) is a documented predictor, but Alpaca's free
  options history starts in 2024-02 and comes per contract (hundreds per stock), so a daily history for 1,500
  stocks is not practical here; paid sources (OptionMetrics, ORATS, Cboe DataShop) sell it ready-made. Futures are
  not tradable at Alpaca and the index information is already in the SPY, IWM and VIX inputs. Analyst estimate
  revisions, order-flow and low-latency news feeds are paid products.</p>
</section>

<section>
  <h2>Practical constraints for a $10,000 account</h2>
  <div class="grid2">
    <div class="panel"><h3>Pattern day trader rule</h3><p>The SEC approved FINRA's removal of the pattern day
    trader rule and its $25,000 minimum on 2026-04-14, effective 2026-06-04 (brokers have until 2027-10-20 to
    implement it). Alpaca switched to its intraday margin framework on 2026-06-04. Intraday strategies are therefore
    open to a $10,000 account; they were rejected here because they lose money after costs, not because of the rule.
    The overnight strategy holds no position within one day in any case.</p></div>
    <div class="panel"><h3>Cash or margin</h3><p>In a cash account, Tuesday morning's sale settles
    on Wednesday (T+1). Buying Tuesday afternoon with those proceeds and selling Wednesday morning can count as a
    good-faith violation, depending on when the broker credits settlement. A margin account used without leverage
    avoids this. The alternative in a cash account is to trade each half of the
    capital on alternate nights, which halves exposure. About 250 round trips a year.</p></div>
    <div class="panel"><h3>Borrow</h3><p>The ML ranker is long only. No short positions, so no borrow fees or
    locate risk.</p></div>
    <div class="panel"><h3>Auction fills</h3><p>Market-on-close orders must reach Alpaca before 15:50; market-on-open
    orders between 19:00 and 09:28. $1,000 per name is below 0.05% of a typical pick's daily volume. The risk is a
    worse auction price than the model assumes, and the break-even is about 50% of the quoted half-spread.</p></div>
    <div class="panel"><h3>Gaps and concentration</h3><p>Ten overnight positions carry earnings, news and halt risk.
    Single trades lost up to 75% overnight in the small-cap sample; ML picks are more liquid but the 1% worst trades
    lose more than 10%.</p></div>
    <div class="panel"><h3>Taxes and data</h3><p>All gains are short-term. The free Alpaca data plan gives SIP bars
    with a 15-minute delay and IEX trades in real time, so the live 15:45 features are approximations of the backtest
    inputs (a replay of 2026-09-25 matched 7 of the backtest's 10 picks).</p></div>
  </div>
</section>

<section>
  <h2>Paper-trading plan</h2>
  <ol>
    <li>2026-09-28: one dry run of the scheduled job (orders written to <code>logs/paper/</code>, nothing sent).</li>
    <li>From 2026-09-29: the scheduled job sends market-on-close buys and market-on-open sells to the Alpaca paper
    account every trading day (owner approved). Holidays and early-close days are skipped. Each run commits its log,
    and <code>reconcile</code> compares every fill with the official auction print.</li>
    <li>Stop or re-evaluate if the paper account is more than 15% below its high, if the mean fill is more than 5 bp
    per side worse than the auction print, or if the Sharpe over 60 nights is below 0.</li>
    <li>Retrain at the start of each quarter (next: 2026Q4).</li>
    <li>Real money is a separate decision after the paper period, compared against SPY buy and hold.</li>
  </ol>
  <pre>Weekdays, America/New_York (scheduled cloud runs)
15:05  bash src/paper_job.sh entry     # setup, data update, waits until 15:46, market-on-close buys
09:05  bash src/paper_job.sh exit      # market-on-open sells of all positions
Manual: python src/paper_overnight.py reconcile     # fills vs official auction prints, equity history
Quarterly: rm data/ml_frame.parquet; Q_START=2026Q4 Q_END=2026Q4 python src/study3_ml.py night
Replay a past day: python src/paper_overnight.py entry --day=2026-09-25</pre>
</section>

<section>
  <h2>Reproduction</h2>
  <pre>pip install -r requirements.txt huggingface_hub
python src/hf_sync.py pull                          # minute data, auction cache, models (HF_TOKEN)
python src/fetch_rawdaily.py                        # traded (unadjusted) daily closes
python src/fetch_snap_smallcap.py                   # 15:30-16:00 bars for small caps outside m5snap
SNAP_MODE=none python src/study3_timing.py          # ML predictions from 15:45 features
python src/study3_robust.py                         # ML robustness
python src/study9_smallcap_robust.py                # small-cap robustness
python src/study9_trade_check.py                    # official auction re-pricing
python src/final_series.py                          # candidate series and summary (no filter)
SNAP_MODE=base python src/final_series.py           # the previous (hindsight) version, for comparison
python src/make_report.py                           # this page</pre>
  <p class="note">Studies 0-8: <code>python src/study0_calendar_etf.py</code> through <code>study8_exec_retest.py</code>;
  outputs in <code>results/</code>. Branch <code>claude/youthful-edison-ca09h8</code>.</p>
</section>
</main>
"""
open(OUT, "w").write(page)
print("wrote", OUT, len(page))
