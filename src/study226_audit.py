"""Audit of study 226 (sibling closed-end funds at a wide relative discount).

Independent of src/study226_sibling_cef.py: nothing is imported or copied from it. The rule is re-implemented from
the text of its docstring and from results/study226_frozen.json (groups, term hand list, design constants).
Inputs fetched here: Yahoo chart API (NAV, symbol X<ticker>X as listed in results/study226_groups.csv), Alpaca daily
bars (raw and adjustment="all"), Alpaca cash dividends, Alpaca SIP trades around the close. All Alpaca requests go
through src/alpaca_data.py (its session and its shared rate limiter). Inputs reused from the study's cache after a
sample check against fresh requests (see `cachecheck`): data/local/sib226/bars_*.parquet for funds that no longer
trade (basket (d) of part 3), ca_filings.parquet (SEC filing index), spread.parquet (quoted half-spreads).

    python src/study226_audit.py nav          # Yahoo NAV of every fund with a NAV symbol (audit groups first)
    python src/study226_audit.py bars         # Alpaca bars of the same funds and of the comparison ETFs
    python src/study226_audit.py divs         # Alpaca cash dividends
    python src/study226_audit.py cachecheck   # the study's cached downloads against the fresh ones
    python src/study226_audit.py rule fresh   # the frozen rule from the fresh downloads -> study226_audit_trades_fresh.csv
    python src/study226_audit.py rule cache   # the same code on the study's cached Yahoo files (all groups)
    python src/study226_audit.py compare fresh | cache     # trade by trade against results/study226_trades.csv
    python src/study226_audit.py variants     # part 1: one detail of the rule changed at a time
    python src/study226_audit.py lookahead    # part 1: inputs cut off at a date give the same signals before it
    python src/study226_audit.py navdates     # part 1: date of Yahoo's NAV (N-CSR, ex-dates, index correlation)
    python src/study226_audit.py exgap        # part 1: ex-dates, reverse splits, total returns, cost column
    python src/study226_audit.py bookcheck    # part 1: the $10,000 book recomputed
    python src/study226_audit.py cluster      # part 1: t-statistics with other clusters, calendar-time version
    python src/study226_audit.py proxy        # the price-only survivorship check redone
    python src/study226_audit.py account      # part 3: daily $10,000 account against the comparison portfolios
    python src/study226_audit.py costs        # part 3: the account with higher trading costs
    python src/study226_audit.py auction      # part 3: closing-auction size on the book's entry and exit days
Differences from the study's code found when reconciling (see compare_trades): the study's NAV spike filter needs
the two moves to sum to less than 4% (spike_filter="two-sided-4pct" here); the study drops JFR's prices before 2022
(study 212's date guard: JFR first appears in the SEC lists in 2023), this script does not.
Caches: data/local/sib226_audit/ (not committed). Output: results/study226_audit_*.csv
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import alpaca_data as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
AUD = os.path.join(ROOT, "data", "local", "sib226_audit")
OLD = os.path.join(ROOT, "data", "local", "sib226")            # the study's cache (read only)
UA = "nooptoo-research/1.0 (stock research script)"
YGAP = 5.0          # seconds between Yahoo requests (1.2 s and 3 s drew HTTP 429 on every second request)
FR = json.load(open(os.path.join(RES, "study226_frozen.json")))
DES = FR["design"]
ETFS = ["SPY", "AGG", "BIL", "SGOV", "PCEF", "YYY", "MUB", "HYG"]
# the 8 groups with the most PRIMARY choice-period (2017-2021) trades; places 8 and 9 tie at 20 trades, both kept
AUDIT_GROUPS = ["INV_MUNI", "EV_OPT_US", "BLK_OPT_GL", "CAL_CONV", "GAB_CONV", "BLK_MUNI_LEV", "NUV_CA_LEV",
                "VIR_CONV", "CLOUGH"]


def ap(*a):
    p = os.path.join(AUD, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def groups_csv():
    return pd.read_csv(os.path.join(RES, "study226_groups.csv"))


# ------------------------------------------------------------------ fetching
def yahoo(sym, refresh=False):
    fn = ap("nav", sym + ".json")
    if os.path.exists(fn) and not refresh:
        return json.load(open(fn))
    p1 = int(pd.Timestamp("2015-01-01", tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2027-01-02", tz="UTC").timestamp())
    for k in range(6):
        host = "query%d" % (1 + (len(os.listdir(ap("nav", ""))) + k) % 2)      # the two hosts are used in turn
        url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div"
        t0 = time.time()
        r = subprocess.run(["curl", "-sS", "-m", "60", "-A", UA, "--compressed", url, "-w", "\n%{http_code}"],
                           capture_output=True, text=True)
        time.sleep(max(0.0, YGAP - (time.time() - t0)))               # at most one request every YGAP seconds
        body, _, code = r.stdout.rpartition("\n")
        if code == "200":
            j = json.loads(body)["chart"]["result"][0]
            json.dump(j, open(fn, "w"))
            return j
        if code == "404":
            json.dump({}, open(fn, "w"))
            return {}
        print(sym, "HTTP", code, "waiting", 45 * (k + 1), flush=True)  # HTTP 429: back off
        time.sleep(45 * (k + 1))
    return None


def cmd_nav():
    g = groups_csv()
    first = sorted(set(g.nav_symbol[g.group.isin(AUDIT_GROUPS)].dropna()))
    syms = first + [x for x in sorted(set(g.nav_symbol.dropna())) if x not in first]
    for i, s in enumerate(syms):
        yahoo(s)
        if (i + 1) % 25 == 0:
            print("nav", i + 1, "/", len(syms), flush=True)
    print("nav done", len(syms), flush=True)


def alpaca_bars(tickers, adj, start="2016-01-01", end="2027-01-01", chunk=30):
    rows = []
    for i in range(0, len(tickers), chunk):
        p = dict(symbols=",".join(tickers[i:i + chunk]), timeframe="1Day", start=f"{start}T00:00:00Z",
                 end=f"{end}T00:00:00Z", limit=10000, adjustment=adj, feed="sip", sort="asc")
        while True:
            j = A.get("bars", p)
            for t, bl in (j.get("bars") or {}).items():
                rows += [(t, x["t"], x["c"], x["v"]) for x in bl]
            if not j.get("next_page_token"):
                break
            p["page_token"] = j["next_page_token"]
        print("bars", adj, min(i + chunk, len(tickers)), "/", len(tickers), len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["ticker", "t", "c", "v"])
    d["date"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return d.drop(columns="t")


def cmd_bars():
    g = groups_csv()
    tick = sorted(set(g.ticker[g.has_nav])) + ETFS
    for adj in ["raw", "all"]:
        fn = ap(f"bars_{adj}.parquet")
        if not os.path.exists(fn):
            alpaca_bars(tick, adj).to_parquet(fn, index=False)
    print("bars done", flush=True)


def cmd_divs():
    g = groups_csv()
    tick = sorted(set(g.ticker[g.has_nav]))
    rows = []
    for i in range(0, len(tick), 15):
        p = dict(symbols=",".join(tick[i:i + 15]), types="cash_dividend", start="2015-01-01", end="2026-12-31", limit=1000)
        while True:
            for k in range(6):
                A.RL.wait()
                r = A._sess().get("https://data.alpaca.markets/v1/corporate-actions", params=p, timeout=60)
                if r.status_code == 200:
                    break
                time.sleep(2 ** k)
            else:
                raise RuntimeError(r.text[:200])
            j = r.json()
            for x in (j.get("corporate_actions") or {}).get("cash_dividends", []):
                rows.append((x["symbol"], x["ex_date"], float(x["rate"]), bool(x.get("special"))))
            if not j.get("next_page_token"):
                break
            p["page_token"] = j["next_page_token"]
        print("divs", min(i + 15, len(tick)), "/", len(tick), len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["ticker", "ex_date", "rate", "special"]).drop_duplicates()
    d["ex_date"] = pd.to_datetime(d.ex_date)
    d.to_parquet(ap("divs.parquet"), index=False)


# ------------------------------------------------------------------ the rule, written from the docstring's text
TERM_WORDS = re.compile(r"(?<!LONG )(?<!LONG-)\bTERM\b|\bTARGET\b|\bDEFINED\b|\b20[1-4][0-9]\b")


def nav_series(sym, navdir):
    """Yahoo JSON -> NAV by calendar date. Yahoo stamps each daily value 09:30 New York time (13:30 or 14:30 UTC);
    the date is taken in New York time with the daylight-saving rule (not with the fixed offset of the file)."""
    fn = os.path.join(navdir, sym + ".json")
    if not os.path.exists(fn):
        return None
    j = json.load(open(fn))
    if not j or not j.get("timestamp"):
        return None
    idx = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    x = pd.Series(j["indicators"]["quote"][0]["close"], index=idx, dtype=float)
    x = x[~x.index.duplicated(keep="last")]
    return x[x > 0]


def inputs(navdir=None, spike_filter="two-sided", bars_dir=None, cutoff=None):
    """Panels for the rule. spike_filter: 'two-sided' (the study's text: a move above 8% that reverses the next day,
    which needs the NAV of D+1; "reverses" read as: the second move undoes more than half of the first),
    'two-sided-4pct' (the study's own threshold, found when reconciling: the two moves sum to less than 4%), 'none'."""
    navdir = navdir or ap("nav", "")
    bars_dir = bars_dir or AUD
    g = groups_csv()
    sym = dict(zip(g.ticker[g.has_nav], g.nav_symbol[g.has_nav]))
    raw = pd.read_parquet(os.path.join(bars_dir, "bars_raw.parquet"))
    adj = pd.read_parquet(os.path.join(bars_dir, "bars_all.parquet"))
    if cutoff:                                                     # look-ahead test: nothing dated after `cutoff` is read
        raw, adj = raw[raw.date <= cutoff], adj[adj.date <= cutoff]
    px_adj = adj.pivot(index="date", columns="ticker", values="c").sort_index()
    days = px_adj.index[px_adj["SPY"].notna()]
    px_adj = px_adj.reindex(days)
    px_raw = raw.pivot(index="date", columns="ticker", values="c").reindex(days)
    vol = raw.pivot(index="date", columns="ticker", values="v").reindex(days)
    ser = {t: nav_series(s, navdir) for t, s in sym.items()}
    ser = {t: x for t, x in ser.items() if x is not None and len(x)}
    if cutoff:
        ser = {t: x[x.index <= cutoff] for t, x in ser.items()}
        ser = {t: x for t, x in ser.items() if len(x)}
    cnt = pd.concat(ser, axis=1).notna().sum(axis=1)
    pre = cnt.index[(cnt.index < days[0]) & (cnt >= 0.5 * cnt.max())]
    ndays = pre.union(days)
    nav = pd.DataFrame({t: x.reindex(ndays) for t, x in ser.items()})
    nspike = 0
    if spike_filter in ("two-sided", "two-sided-4pct"):
        l = np.log(nav)
        up, dn = l.diff(), l.shift(-1) - l
        tol = 0.04 if spike_filter == "two-sided-4pct" else 0.5 * up.abs()
        sp = (up.abs() > 0.08) & (dn.abs() > 0.08) & (up * dn < 0) & ((up + dn).abs() < tol)
        nspike = int(sp.sum().sum())
        nav = nav.mask(sp)
    dv = pd.read_parquet(ap("divs.parquet"))
    dv = dv[dv.ticker.isin(nav.columns)]
    pos = ndays.searchsorted(dv.ex_date.values)
    dv = dv[pos < len(ndays)].assign(day=ndays[pos[pos < len(ndays)]])
    dist = dv.groupby(["day", "ticker"]).rate.sum().unstack().reindex(index=ndays, columns=nav.columns).fillna(0.0)
    ntr = (nav + dist) / nav.shift(1) - 1
    ntr = ntr.where(ntr.abs() < 0.25)
    # stale: the NAV equals each of the 9 NAVs before it (10 equal values in a row)
    same = (nav.diff().abs() < 1e-9).astype(int)
    stale = same.rolling(9, min_periods=9).sum() >= 9
    return dict(g=g, days=days, ndays=ndays, px_adj=px_adj, px_raw=px_raw, vol=vol, nav=nav, ntr=ntr, stale=stale,
                dist=dist, nspike=nspike)


def term_funds():
    u = pd.read_csv(os.path.join(RES, "study212_universe.csv"))
    u = u[u.ticker.notna()]
    out = set(FR["term_hand_list"])
    for t, n, an in zip(u.ticker, u.name, u.all_names):
        if TERM_WORDS.search((str(n) + " | " + str(an)).upper()):
            out.add(t)
    return out


def eligible(I, with_term=False):
    """days x ticker: member of an active group in that month. Window: the 252 NAV days before the month's first
    trading day. Also returns the correlation of each eligible member."""
    days, ndays, nav, ntr = I["days"], I["ndays"], I["nav"], I["ntr"]
    term = term_funds()
    chg = (nav.diff().abs() > 1e-9).astype(float).where(nav.notna() & nav.shift(1).notna())
    el = pd.DataFrame(False, index=days, columns=nav.columns)
    first = pd.Series(days, index=days).groupby([days.year, days.month]).min().values
    for gname, mem in FR["groups"].items():
        mem = [t for t in mem if t in nav.columns and (with_term or t not in term)]
        if len(mem) < 2:
            continue
        for d0 in first:
            p = ndays.get_loc(pd.Timestamp(d0))
            if p < DES["z_window"]:
                continue
            w = slice(p - DES["z_window"], p)
            ok = [t for t in mem if nav[t].iloc[w].notna().mean() >= DES["nav_cover_min"]
                  and chg[t].iloc[w].mean() >= DES["nav_moves_min"]]
            r = ntr[ok].iloc[w]
            while len(ok) >= 2:
                c = {}
                for t in ok:
                    o = r[[x for x in ok if x != t]].mean(axis=1)
                    both = r[t].notna() & o.notna()
                    c[t] = r[t][both].corr(o[both]) if both.sum() >= DES["z_min_obs"] else -9.0
                lo = min(ok, key=lambda t: c[t] if np.isfinite(c[t]) else -9.0)
                if not np.isfinite(c[lo]) or c[lo] < DES["nav_corr_min"]:
                    ok.remove(lo)
                else:
                    break
            if len(ok) >= 2:
                mon = (days.year == pd.Timestamp(d0).year) & (days.month == pd.Timestamp(d0).month)
                el.loc[mon, ok] = True
    return el


def signals(I, el, incl_today=False):
    """discount, gap and z for every eligible fund-day. incl_today=True puts day D inside its own window (a test)."""
    days = I["days"]
    cols = [c for c in el.columns if el[c].any()]
    nav = I["nav"].reindex(days)[cols].mask(I["stale"].reindex(days)[cols].fillna(False))
    disc = np.log(I["px_raw"].reindex(columns=cols) / nav).where(el[cols])
    grp = {t: gname for gname, mem in FR["groups"].items() for t in mem}
    gap = pd.DataFrame(np.nan, index=days, columns=cols)
    for gname, mem in FR["groups"].items():
        mem = [t for t in mem if t in cols]
        for t in mem:
            others = [x for x in mem if x != t]
            if others:
                gap[t] = disc[t] - disc[others].median(axis=1)
    W, M = DES["z_window"], DES["z_min_obs"]
    base = gap if incl_today else gap.shift(1)                      # the 252 trading days before D, D itself excluded
    mu = base.rolling(W, min_periods=M).mean()
    sd = base.rolling(W, min_periods=M).std()
    z = (gap - mu) / sd.where(sd > 1e-6)
    return dict(disc=disc, gap=gap, z=z, grp=grp, cols=cols)


def ca_window(days, tickers):
    f = pd.read_parquet(os.path.join(OLD, "ca_filings.parquet"))
    out = pd.DataFrame(False, index=days, columns=tickers)
    for t, d in zip(f.ticker, f.date):
        if t in out.columns:
            out.loc[(days >= d) & (days <= d + pd.Timedelta(days=DES["corporate_action_days"])), t] = True
    return out


def half_spread_bp():
    s = pd.read_parquet(os.path.join(OLD, "spread.parquet")).dropna(subset=["hs_bp"])
    s["year"] = s.day.str[:4].astype(int)
    by = {(t, y): h for t, y, h in zip(s.ticker, s.year, s.hs_bp)}
    med_t, med = s.groupby("ticker").hs_bp.median().to_dict(), float(s.hs_bp.median())
    return lambda t, y: by.get((t, y), med_t.get(t, med))


def run_rule(I, S, el, period, E=None, X=None, dv_lag=1, allow_ca=False, entry_delay=1):
    """Trades with a signal day in `period`. dv_lag=1: the 20-day median dollar volume ends the day before D."""
    E = FR["E"] if E is None else E
    X = FR["X"] if X is None else X
    days, pr, pa = I["days"], I["px_raw"], I["px_adj"]
    paf = pa.ffill()
    dvol = (pr * I["vol"]).fillna(0.0)
    hs = half_spread_bp()
    caw = ca_window(days, S["cols"])
    a = days.searchsorted(pd.Timestamp(period[0]))
    b = days.searchsorted(pd.Timestamp(period[1]), side="right") - 1
    n, H = len(days), DES["max_hold"]
    out = []
    for t in S["cols"]:
        z = S["z"][t].values
        gapok = S["gap"][t].notna().values
        p = pr[t].values
        live = np.where(np.isfinite(pa[t].values))[0]
        if not len(live):
            continue
        last = live[-1]
        med = dvol[t].where(paf[t].notna()).rolling(20, min_periods=20).median().shift(dv_lag).values
        blocked = caw[t].values if not allow_ca else np.zeros(n, bool)
        d, need_reset = a, False
        while d <= b:
            zd = z[d]
            if need_reset:
                if np.isfinite(zd) and zd > X:
                    need_reset = False
                d += 1
                continue
            if not (np.isfinite(zd) and zd < -E and gapok[d] and p[d] > DES["min_px"] and med[d] > DES["min_dollar_volume"]
                    and not blocked[d] and d + entry_delay < n and np.isfinite(p[d + entry_delay])):
                d += 1
                continue
            e = d + entry_delay
            x, why = None, None
            for k in range(e, min(e + H, n - 1)):
                if np.isfinite(z[k]) and z[k] > X:
                    x, why = k + 1, "z"
                    break
            if x is None:
                x, why = (e + H, "time") if e + H <= n - 1 else (n - 1, "end")
            if x > last:
                x, why = last, "last bar"
            if x > e:
                sib = [m for m in S["cols"] if S["grp"][m] == S["grp"][t] and m != t and el.at[days[d], m]
                       and np.isfinite(S["disc"].at[days[d], m]) and np.isfinite(paf.at[days[e], m])]
                if sib:
                    gross = paf[t].iloc[x] / paf[t].iloc[e] - 1
                    bench = float((paf[sib].iloc[x] / paf[sib].iloc[e] - 1).mean())
                    h = hs(t, days[e].year)
                    cost = 2 * (1.3 + 2.5 + 0.1 * h) / 1e4
                    out.append(dict(group=S["grp"][t], ticker=t, sig=days[d], entry=days[e], exit=days[x], why=why,
                                    days=x - e, z=zd, n_sib=len(sib), sibs=" ".join(sib), px_entry=p[e], gross=gross,
                                    bench=bench, hs_bp=h, cost=cost, net=gross - bench - cost, nraw=gross - cost,
                                    net_stress=gross - bench - 2 * (1.3 + 2.5 + h) / 1e4))
            need_reset = why == "time"
            d = max(x, d + 1)
    T = pd.DataFrame(out)
    if len(T):
        T = T.sort_values(["sig", "z", "ticker"]).reset_index(drop=True)
    return T


def tstat(x, cl):
    x = np.asarray(x, float)
    m, n = x.mean(), len(x)
    s = pd.Series(x - m).groupby(np.asarray(cl)).sum()
    G = len(s)
    return m / (np.sqrt((s ** 2).sum() * G / (G - 1)) / n)


def all_trades(navdir=None, tag="", **kw):
    I = inputs(navdir, **{k: v for k, v in kw.items() if k in ("spike_filter", "bars_dir")})
    el = eligible(I)
    S = signals(I, el, kw.get("incl_today", False))
    rk = {k: v for k, v in kw.items() if k in ("dv_lag", "allow_ca", "entry_delay", "E", "X")}
    T = pd.concat([run_rule(I, S, el, DES["choice"], **rk).assign(period="choice"),
                   run_rule(I, S, el, DES["confirm"], **rk).assign(period="confirmation")], ignore_index=True)
    return I, el, S, T


def cmd_rule(src="fresh"):
    """src = fresh (this audit's Yahoo downloads) or cache (the study's Yahoo downloads)."""
    navdir = ap("nav", "") if src == "fresh" else os.path.join(OLD, "nav")
    I, el, S, T = all_trades(navdir)
    print("NAV series", I["nav"].shape[1], "spikes removed", I["nspike"], "funds ever eligible", int(el.any().sum()))
    for c in ["sig", "entry", "exit"]:
        T[c] = T[c].dt.strftime("%Y-%m-%d")
    T.round(6).to_csv(os.path.join(RES, f"study226_audit_trades_{src}.csv"), index=False)
    print(T.groupby("period").net.agg(["size", "mean"]))


def compare_trades(T, groups=None, verbose=True):
    """Mine (T) against the PRIMARY rows of results/study226_trades.csv, matched on fund and signal day."""
    O = pd.read_csv(os.path.join(RES, "study226_trades.csv"))
    O = O[O["sample"] == "primary"]
    T = T.copy()
    for c in ["sig", "entry", "exit"]:
        T[c] = pd.to_datetime(T[c]).dt.strftime("%Y-%m-%d")
    if groups:
        O, T = O[O.group.isin(groups)], T[T.group.isin(groups)]
    rows = []
    for per in ["choice", "confirmation"]:
        o, m = O[O.period == per], T[T.period == per]
        j = o.merge(m, on=["ticker", "sig"], how="outer", suffixes=("_o", "_m"), indicator=True)
        both = j[j._merge == "both"]
        same_dates = (both.entry_o == both.entry_m) & (both.exit_o == both.exit_m)
        dnet = (both.net_o - both.net_m).abs()
        same_net = same_dates & (dnet < 1e-5)
        r = dict(period=per, study=len(o), mine=len(m), same_signal=len(both), same_dates=int(same_dates.sum()),
                 same_dates_and_net=int(same_net.sum()), only_study=int((j._merge == "left_only").sum()),
                 only_mine=int((j._merge == "right_only").sum()), exit_differs=int((~same_dates).sum()),
                 net_differs_same_dates=int((same_dates & ~(dnet < 1e-5)).sum()),
                 max_abs_net_diff_same_dates=float(dnet[same_dates].max()) if same_dates.any() else np.nan,
                 mean_net_study=o.net.mean(), mean_net_mine=m.net.mean(),
                 win_mine=float((m.net > 0).mean()), t_month_mine=tstat(m.net, m.entry.str[:7]) if len(m) > 2 else np.nan,
                 t_month_study=tstat(o.net, o.entry.str[:7]) if len(o) > 2 else np.nan)
        rows.append(r)
        if verbose:
            d = j[(j._merge != "both") | (j.entry_o != j.entry_m) | (j.exit_o != j.exit_m) | ((j.net_o - j.net_m).abs() >= 1e-5)]
            if len(d):
                print(per, "differences:")
                print(d[["ticker", "sig", "_merge", "entry_o", "entry_m", "exit_o", "exit_m", "why_o", "why_m", "z_o", "z_m",
                         "n_sib_o", "n_sib_m", "net_o", "net_m"]].to_string(index=False))
    return pd.DataFrame(rows)


def cmd_compare(src="fresh"):
    T = pd.read_csv(os.path.join(RES, f"study226_audit_trades_{src}.csv"))
    pd.set_option("display.width", 250)
    print("=== the audit groups:", AUDIT_GROUPS)
    a = compare_trades(T, AUDIT_GROUPS)
    print(a.T.to_string())
    g = groups_csv()
    g = g[g.has_nav]
    navdir = ap("nav", "") if src == "fresh" else os.path.join(OLD, "nav")
    have = g.nav_symbol.map(lambda s_: os.path.exists(os.path.join(navdir, s_ + ".json")))
    full = sorted(set(g.group) - set(g.group[~have]))
    print("=== every group whose NAV files are all in", navdir, ":", len(full), "groups,", int(have.sum()), "of", len(g), "NAV files")
    b = compare_trades(T, full)
    print(b.T.to_string())
    pd.concat([a.assign(groups="the 9 audit groups"), b.assign(groups=f"all {len(full)} groups with every NAV file")]).assign(
        nav_source=src, nav_files=int(have.sum())).to_csv(os.path.join(RES, f"study226_audit_compare_{src}.csv"), index=False)
    o = study_trades()
    for lab, grp_ in [("the 9 audit groups", AUDIT_GROUPS), (f"{len(full)} groups", full)]:
        for per in ["choice", "confirmation"]:
            m = T[(T.period == per) & T.group.isin(grp_)]
            print("mine, %s, %s: n %d, gross %.3f%%, siblings %.3f%%, net excess %.3f%% (median %.3f%%), win %.1f%%, t plain %.2f, "
                  "t by entry month %.2f, by entry quarter %.2f, by group %.2f; stress costs %.3f%%; raw after costs %.3f%%"
                  % (lab, per, len(m), 100 * m.gross.mean(), 100 * m.bench.mean(), 100 * m.net.mean(), 100 * m.net.median(),
                     100 * (m.net > 0).mean(), m.net.mean() / (m.net.std(ddof=1) / np.sqrt(len(m))), tstat(m.net, m.entry.str[:7]),
                     tstat(m.net, pd.to_datetime(m.entry).dt.to_period("Q").astype(str)), tstat(m.net, m.group),
                     100 * m.net_stress.mean(), 100 * m.nraw.mean()))


def cmd_variants(src="cache"):
    """Part 1: the rule with one detail changed at a time (same NAV source for every row)."""
    navdir = ap("nav", "") if src == "fresh" else os.path.join(OLD, "nav")
    rows = []
    for lab, kw in [("as specified", {}),
                    ("no NAV spike filter (the filter reads the NAV of D+1)", dict(spike_filter="none")),
                    ("spike filter with the study's 4% threshold", dict(spike_filter="two-sided-4pct")),
                    ("day D inside its own 252-day window", dict(incl_today=True)),
                    ("dollar-volume median includes day D", dict(dv_lag=0)),
                    ("entry at the close of D (no delay; not tradable, shows what the delay costs)", dict(entry_delay=0)),
                    ("entry at the close of D+2", dict(entry_delay=2))]:
        I, el, S, T = all_trades(navdir, **kw)
        for per, d in T.groupby("period"):
            rows.append(dict(variant=lab, period=per, n=len(d), net_mean=d.net.mean(), gross=d.gross.mean(),
                             bench=d.bench.mean(), win=(d.net > 0).mean(), t_month=tstat(d.net, d.entry.dt.strftime("%Y-%m")),
                             spikes_removed=I["nspike"]))
        print(lab, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, f"study226_audit_variants_{src}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(d.round(5).to_string(index=False))


# ------------------------------------------------------------------ the $10,000 book
def take(T, max_pos=None):
    """Which trades the book takes: trades in order of entry day, the lowest z first on a day; at most max_pos open;
    a position sold at a close frees its slot for a buy at that close; one position per fund. Returns a bool array
    aligned with T."""
    max_pos = max_pos or DES["max_positions"]
    T = T.reset_index(drop=True)
    order = T.sort_values(["entry", "z", "ticker"]).index
    held, took = [], np.zeros(len(T), bool)                       # held: (exit day, ticker)
    for i in order:
        r = T.loc[i]
        held = [h for h in held if h[0] > r.entry]
        if len(held) < max_pos and r.px_entry > 0 and np.floor(DES["per_position"] / r.px_entry) >= 1 \
                and all(h[1] != r.ticker for h in held):
            held.append((r.exit, r.ticker))
            took[i] = True
    return took


def study_trades():
    T = pd.read_csv(os.path.join(RES, "study226_trades.csv"), parse_dates=["sig", "entry", "exit"])
    return T[T["sample"] == "primary"].reset_index(drop=True)


def cmd_bookcheck():
    """Part 1 item 5: the book recomputed from results/study226_trades.csv against results/study226_by_year.csv."""
    T = study_trades()
    by = pd.read_csv(os.path.join(RES, "study226_by_year.csv"))
    by = by[by["sample"] == "primary"].set_index("year")
    rows = []
    for per, d in T.groupby("period", sort=False):
        d = d.reset_index(drop=True)
        k = take(d)
        b = d[k]
        sh = np.floor(DES["per_position"] / b.px_entry)
        usd = sh * b.px_entry
        # open positions day by day
        dd = pd.date_range(b.entry.min(), b.exit.max(), freq="D")
        nopen = pd.Series([((b.entry <= x) & (b.exit > x)).sum() for x in dd], index=dd)
        same_close = sum(((b.exit == e) & (b.index != i)).any() for i, e in zip(b.index, b.entry))
        print(per, "taken", int(k.sum()), "skipped", int((~k).sum()), " dollars a position: min %.0f mean %.0f max %.0f"
              % (usd.min(), usd.mean(), usd.max()), " most positions open at once:", int(nopen.max()),
              " entries at a close at which another position was sold:", same_close,
              " $ a year after costs %.0f, after the benchmark %.0f" % ((usd * b.nraw).sum() / 5.0, (usd * b.net).sum() / 4.9973))
        for y, g in b.groupby("year"):
            u = np.floor(DES["per_position"] / g.px_entry) * g.px_entry
            rows.append(dict(period=per, year=y, book_trades=len(g), book_usd=(u * g.nraw).sum(), book_usd_x=(u * g.net).sum(),
                             file_trades=by.book_trades[y], file_usd=by.book_usd[y], file_usd_x=by.book_usd_x[y]))
    print(pd.DataFrame(rows).round(2).to_string(index=False))


# ------------------------------------------------------------------ part 3: the long-only account
def fresh_prices():
    a = pd.read_parquet(ap("bars_all.parquet")).pivot(index="date", columns="ticker", values="c").sort_index()
    r = pd.read_parquet(ap("bars_raw.parquet")).pivot(index="date", columns="ticker", values="c").sort_index()
    days = a.index[a["SPY"].notna()]
    return a.reindex(days), r.reindex(days), days


def run_account(B, pa, pr, days, bil, sizing="fixed", start="2017-01-01", end="2026-12-31"):
    """Daily value of a $10,000 account that takes the trades in B (already chosen by take()). Buys and sells at
    the close, the study's cost per side on each; a position is valued with total-return closes (distributions
    stay in the position); cash earns the BIL total return; a buy never uses more than the cash in the account.
    sizing: 'fixed' = $2,000 a position (the study's book); 'fifth' = one fifth of the account value at the entry."""
    paf = pa.ffill()
    dd = days[(days >= start) & (days <= end)]
    cash, pos, rows, short = DES["account"], [], [], 0
    ent = {d: g for d, g in B.sort_values(["entry", "z", "ticker"]).groupby("entry")}
    for d in dd:
        cash *= 1 + bil.get(d, 0.0)
        for q in pos:
            q["val"] = q["usd"] * paf.at[d, q["t"]] / q["p0"]
        for q in [q for q in pos if q["x"] <= d]:
            cash += q["val"] * (1 - q["c"])
            pos.remove(q)
        if d in ent:
            eq = cash + sum(q["val"] for q in pos)
            for r in ent[d].itertuples():
                c = r.cost / 2
                want = DES["per_position"] if sizing == "fixed" else eq / DES["max_positions"]
                sh = np.floor(min(want, cash / (1 + c)) / r.px_entry)
                if sh < np.floor(want / r.px_entry):
                    short += 1
                if sh < 1:
                    continue
                usd = sh * r.px_entry
                cash -= usd * (1 + c)
                pos.append(dict(t=r.ticker, x=r.exit, usd=usd, val=usd, p0=paf.at[d, r.ticker], c=c))
        inv = sum(q["val"] for q in pos)
        rows.append((d, cash + inv, inv, len(pos)))
    A_ = pd.DataFrame(rows, columns=["date", "value", "invested", "n_open"]).set_index("date")
    A_["ret"] = A_.value.pct_change()
    A_.iloc[0, A_.columns.get_loc("ret")] = A_.value.iloc[0] / DES["account"] - 1
    return A_, short


def cef_basket(days):
    """(d): every fund of results/study226_groups.csv with prices, equal weights set at the last close of each
    month and held through the next month. Bars: the study's cache (it holds the funds that no longer trade, asked
    for under their ticker of the time), each fund between its first_bar and last_bar of the groups file."""
    g = groups_csv()
    g = g[g.first_bar.notna()]
    a = pd.read_parquet(os.path.join(OLD, "bars_all.parquet"))
    a = a[a.ticker.isin(g.ticker)].pivot(index="date", columns="ticker", values="c").reindex(days)
    for t, f, l in zip(g.ticker, g.first_bar, g.last_bar):
        a.loc[(days < f) | (days > l), t] = np.nan
    alive = a.notna()
    af = a.ffill()
    ret = pd.Series(0.0, index=days)
    nf = pd.Series(0, index=days)
    me = pd.Series(days, index=days).groupby([days.year, days.month]).max().values
    for k in range(len(me) - 1):
        d0, d1 = pd.Timestamp(me[k]), pd.Timestamp(me[k + 1])
        mem = alive.columns[alive.loc[d0].values]
        w = af.loc[(days >= d0) & (days <= d1), mem] / af.loc[d0, mem]
        v = w.mean(axis=1)
        ret.loc[v.index[1:]] = v.pct_change().iloc[1:].values
        nf.loc[v.index[1:]] = len(mem)
    return ret, nf


def perf(r, rf, lab, win, inv=None):
    """r, rf: daily returns inside the window."""
    v = (1 + r).cumprod()
    yrs = len(r) / 252.0
    ex = r - rf
    out = dict(portfolio=lab, window=win, days=len(r), ret=v.iloc[-1] - 1, ret_ann=v.iloc[-1] ** (1 / yrs) - 1,
               vol=r.std() * np.sqrt(252), sharpe=ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 1e-9 else np.nan,
               max_dd=float((v / np.maximum.accumulate(np.r_[1.0, v.values])[1:] - 1).min()),
               invested=float(inv.mean()) if inv is not None else np.nan)
    return out


def cmd_account():
    pa, pr, days = fresh_prices()
    T = study_trades()
    k = take(T)                                                   # one book over 2017-2026
    Tc = T[T.period == "confirmation"].reset_index(drop=True)
    kc = take(Tc)                                                 # the study's second book (starts empty in 2022)
    ks = np.concatenate([take(T[T.period == "choice"]), kc])
    print("primary trades", len(T), " one continuous book takes", int(k.sum()), "; the study's two separate books", int(ks.sum()),
          "; taken by both", int((k & ks).sum()))
    B = T[k]
    rall = pa.pct_change(fill_method=None)
    bil = rall["BIL"].fillna(0.0)
    acc, short = run_account(B, pa, pr, days, bil)
    acc5, short5 = run_account(B, pa, pr, days, bil, sizing="fifth")
    accr, shortr = run_account(Tc[kc], pa, pr, days, bil, start="2022-01-01")
    print("buys cut back for lack of cash: $2,000 sizing", short, "; one-fifth sizing", short5, "; restarted in 2022", shortr)
    dd = acc.index
    basket, nf = cef_basket(days)
    print("basket (d): funds held, min %d max %d" % (nf[dd].min(), nf[dd].max()))
    m6040 = pd.Series(0.0, index=days)
    ym = pd.Series(days, index=days).groupby([days.year, days.month]).max().values
    paf = pa.ffill()
    for i in range(len(ym) - 1):
        d0, d1 = pd.Timestamp(ym[i]), pd.Timestamp(ym[i + 1])
        seg = (days >= d0) & (days <= d1)
        v = 0.6 * paf.loc[seg, "SPY"] / paf.at[d0, "SPY"] + 0.4 * paf.loc[seg, "AGG"] / paf.at[d0, "AGG"]
        m6040.loc[v.index[1:]] = v.pct_change().iloc[1:].values
    R = pd.DataFrame({"tbills": bil[dd], "spy": rall["SPY"][dd], "mix6040": m6040[dd], "cef_basket": basket[dd],
                      "pcef": rall["PCEF"][dd], "yyy": rall["YYY"][dd]})
    strat = {"S1 strategy, $2,000 a position, one account from 2017": acc,
             "S2 strategy, $2,000 a position, account restarted at $10,000 in 2022-01": accr,
             "S3 strategy, a fifth of the account a position, one account from 2017": acc5}
    out = acc.assign(invested_share=acc.invested / acc.value, value_fifth=acc5.value,
                     invested_share_fifth=acc5.invested / acc5.value, value_restart_2022=accr.value.reindex(dd),
                     tbills=10000 * (1 + R.tbills).cumprod(), spy=10000 * (1 + R.spy).cumprod(),
                     mix6040=10000 * (1 + R.mix6040).cumprod(), cef_basket=10000 * (1 + R.cef_basket).cumprod(),
                     pcef=10000 * (1 + R.pcef).cumprod())
    out.round(4).to_csv(os.path.join(RES, "study226_audit_account_daily.csv"))
    rows, reg = [], []
    wins = [("2017-2021", "2017-01-01", "2021-12-31"), ("2022-2026", "2022-01-01", "2026-12-31"),
            ("2017-2026", "2017-01-01", "2026-12-31")] + [(str(y), f"{y}-01-01", f"{y}-12-31") for y in range(2017, 2027)]
    for w, a, b in wins:
        m = (dd >= a) & (dd <= b)
        r = R[m]
        for lab, ac in strat.items():
            x = ac[(ac.index >= a) & (ac.index <= b)]
            if len(x) < len(r):
                continue                                          # S2 exists from 2022 only
            inv = x.invested / x.value
            share = float(inv.mean())
            rows.append(perf(x.ret, r.tbills, lab, w, inv))
            sc = share * r.cef_basket + (1 - share) * r.tbills
            rows.append(perf(sc, r.tbills, "(d) sibling-group funds, equal weight, at the invested share of " + lab[:2], w,
                             pd.Series(share, index=r.index)))
            if len(r) > 400:                                      # monthly regressions for the long windows
                z_ = pd.DataFrame({"s": x.ret, "d": sc, "b": r.cef_basket, "f": r.tbills, "spy": r.spy})
                mo = (1 + z_).groupby([z_.index.year, z_.index.month]).prod() - 1
                y, xx = mo.s - mo.f, mo.b - mo.f
                X = np.column_stack([np.ones(len(xx)), xx.values])
                bb = np.linalg.lstsq(X, y.values, rcond=None)[0]
                e = y.values - X @ bb
                se = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * (e @ e) / (len(y) - 2)))
                dif = mo.s - mo.d
                reg.append(dict(strategy=lab, window=w, months=len(y), invested=share, beta=bb[1], alpha_year=12 * bb[0],
                                t_alpha=bb[0] / se[0], r2=1 - (e @ e) / ((y - y.mean()) ** 2).sum(),
                                excess_over_scaled_d_year=12 * dif.mean(),
                                t_excess=dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif))),
                                months_ahead_of_scaled_d=int((dif > 0).sum()), corr_with_spy=np.corrcoef(mo.s, mo.spy)[0, 1]))
        rows.append(perf(r.tbills, r.tbills, "(a) T-bills (BIL)", w))
        rows.append(perf(r.spy, r.tbills, "(b) SPY", w))
        rows.append(perf(r.mix6040, r.tbills, "(c) 60/40 SPY/AGG, rebalanced monthly", w))
        rows.append(perf(r.cef_basket, r.tbills, "(d) sibling-group funds, equal weight, fully invested", w))
        rows.append(perf(r.pcef, r.tbills, "(e) PCEF", w))
    P_ = pd.DataFrame(rows)
    P_.to_csv(os.path.join(RES, "study226_audit_account.csv"), index=False)
    G_ = pd.DataFrame(reg)
    G_.to_csv(os.path.join(RES, "study226_audit_account_regression.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    for c in ["ret", "ret_ann", "vol", "max_dd", "invested"]:
        P_[c] = (100 * P_[c]).round(1)
    P_["sharpe"] = P_.sharpe.round(2)
    for w in ["2017-2021", "2022-2026", "2017-2026"]:
        print(P_[P_.window == w].drop(columns=["days"]).to_string(index=False))
    P_["p"] = P_.portfolio.str[:3].str.strip() + P_.portfolio.str.extract(r"(share of S\d|fully)", expand=False).fillna("").str[-3:]
    yrs = [str(y) for y in range(2017, 2027)]
    for c in ["ret", "vol", "sharpe", "max_dd", "invested"]:
        print(c)
        print(P_[P_.window.isin(yrs)].pivot(index="window", columns="p", values=c).to_string())
    print(G_.round(3).to_string(index=False))
    print("account value at the end: S1 $%.0f, S2 $%.0f, S3 $%.0f; lowest cash in S1 %.0f" % (
        acc.value.iloc[-1], accr.value.iloc[-1], acc5.value.iloc[-1], (acc.value - acc.invested).min()))


# ------------------------------------------------------------------ part 3: the closing auction
def closing_print(t, day):
    """Price, size and exchange of the primary exchange's closing-cross print (SIP condition '6') of ticker t on
    `day`; the same two time windows as alpaca_data._official, requested through alpaca_data.get (that function
    returns the price only)."""
    for wa, wb in [("15:59:59", "16:00:30"), ("16:00:30", "16:15:00")]:
        a = pd.Timestamp(f"{day} {wa}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        b = pd.Timestamp(f"{day} {wb}").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        p = dict(symbols=t, start=a, end=b, limit=10000, feed="sip")
        for _ in range(3):
            j = A.get("trades", p)
            for x in (j.get("trades") or {}).get(t, []):
                if "6" in x.get("c", []):
                    return x["p"], x["s"], x["x"]
            if not j.get("next_page_token"):
                break
            p["page_token"] = j["next_page_token"]
    return np.nan, 0, ""


def cmd_auction():
    from concurrent.futures import ThreadPoolExecutor
    T = study_trades()
    T = T[T.period == "confirmation"].reset_index(drop=True)
    T["book"] = take(T)
    B = T[T.book]
    fn = ap("closing_prints.parquet")
    have = pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame(columns=["ticker", "day", "price", "size", "exch"])
    got = set(zip(have.ticker, have.day))
    pairs = sorted((set(zip(B.ticker, B.entry.dt.strftime("%Y-%m-%d"))) | set(zip(B.ticker, B.exit.dt.strftime("%Y-%m-%d")))) - got)
    print("book trades 2022-2026:", len(B), " fund-days to fetch:", len(pairs), flush=True)

    def one(x):
        try:
            pr_, sz, ex = closing_print(*x)
        except RuntimeError as e:
            print("failed", x, str(e)[:80], flush=True)
            return None
        return dict(ticker=x[0], day=x[1], price=pr_, size=sz, exch=ex)
    for i in range(0, len(pairs), 100):
        with ThreadPoolExecutor(3) as ex:
            new = [r for r in ex.map(one, pairs[i:i + 100]) if r]
        have = pd.concat([have, pd.DataFrame(new)], ignore_index=True)
        have.to_parquet(fn, index=False)
        print("closing prints", min(i + 100, len(pairs)), "/", len(pairs), flush=True)
    cp = {(t, d): (p_, s_) for t, d, p_, s_ in zip(have.ticker, have.day, have.price, have["size"])}
    pa, pr, days = fresh_prices()
    prf = pr.ffill()
    B = B.copy()
    B["sh"] = np.floor(DES["per_position"] / B.px_entry)
    for side in ["entry", "exit"]:
        B[f"{side}_print"] = [cp.get((t, d.strftime("%Y-%m-%d")), (np.nan, 0))[0] for t, d in zip(B.ticker, B[side])]
        B[f"{side}_size"] = [cp.get((t, d.strftime("%Y-%m-%d")), (np.nan, 0))[1] for t, d in zip(B.ticker, B[side])]
        B[f"{side}_bar"] = [prf.at[d, t] for t, d in zip(B.ticker, B[side])]
        B[f"{side}_share"] = np.where(B[f"{side}_size"] > 0, B.sh / B[f"{side}_size"].replace(0, np.nan), np.inf)
    B["worst_share"] = B[["entry_share", "exit_share"]].max(axis=1)
    out = B[["group", "ticker", "sig", "entry", "exit", "why", "px_entry", "sh", "entry_print", "entry_size", "entry_bar",
             "entry_share", "exit_print", "exit_size", "exit_bar", "exit_share", "worst_share", "gross", "bench", "net",
             "nraw", "net_stress", "month"]]
    out.to_csv(os.path.join(RES, "study226_audit_auction.csv"), index=False)
    sides = pd.concat([B.entry_share, B.exit_share])
    sizes = pd.concat([B.entry_size, B.exit_size])
    usd = pd.concat([B.entry_size * B.entry_bar, B.exit_size * B.exit_bar])
    print("entry and exit days: %d; no closing-cross print: %d (%.0f%%)" % (len(sides), (sizes == 0).sum(), 100 * (sizes == 0).mean()))
    ok = sizes > 0
    print("closing-cross size where printed: shares median %.0f, quartiles %.0f / %.0f; dollars median %.0f, quartiles %.0f / %.0f"
          % (sizes[ok].median(), sizes[ok].quantile(.25), sizes[ok].quantile(.75), usd[ok].median(), usd[ok].quantile(.25),
             usd[ok].quantile(.75)))
    print("a $2,000 order as a share of the closing cross (days without a cross count as above every limit):")
    for lim in [0.05, 0.10, 0.20, 0.50, 1.0]:
        print("   more than %3.0f%%: %4d of %d days (%.0f%%); of the days with a cross %.0f%%"
              % (100 * lim, (sides > lim).sum(), len(sides), 100 * (sides > lim).mean(), 100 * (sides[ok] > lim).mean()))
    pe = (B.entry_print / B.entry_bar - 1).abs()
    px = (B.exit_print / B.exit_bar - 1).abs()
    print("cross price equals the bar close (0.5 bp): %d of %d prints" % ((pe < 5e-5).sum() + (px < 5e-5).sum(),
                                                                       pe.notna().sum() + px.notna().sum()))
    rows = []
    for lab, d in [("all book trades 2022-2026", B), ("order under 5% of the cross on both days", B[B.worst_share < 0.05]),
                   ("order under 10% on both days", B[B.worst_share < 0.10]), ("order under 20% on both days", B[B.worst_share < 0.20]),
                   ("order above 20% on a day, or no cross", B[~(B.worst_share < 0.20)]),
                   ("no cross on the entry or the exit day", B[(B.entry_size == 0) | (B.exit_size == 0)])]:
        u = d.sh * d.px_entry
        rows.append(dict(subset=lab, n=len(d), net_excess=d.net.mean() if len(d) else np.nan,
                         t_month=tstat(d.net, d.month) if len(d) > 5 and d.month.nunique() > 2 else np.nan,
                         raw_after_costs=d.nraw.mean() if len(d) else np.nan, win=(d.net > 0).mean() if len(d) else np.nan,
                         usd_year_after_costs=(u * d.nraw).sum() / 5, usd_year_after_benchmark=(u * d.net).sum() / 5,
                         median_dollar_cross=float(np.nanmedian(np.r_[(d.entry_size * d.entry_bar).values,
                                                                      (d.exit_size * d.exit_bar).values])) if len(d) else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "study226_audit_auction_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))


def cmd_lookahead(cutoff="2024-06-28"):
    """Part 1 item 1: the rule run on inputs cut off at `cutoff` against the rule run on all inputs. Every z-score
    and eligibility flag dated up to the cutoff must be the same (the last day can differ: the spike filter reads
    the NAV of the next day; the 2015 NAV calendar uses a count over the funds, which can differ too)."""
    nd = os.path.join(OLD, "nav")
    A_, B_ = inputs(nd), inputs(nd, cutoff=cutoff)
    ea, eb = eligible(A_), eligible(B_)
    sa, sb = signals(A_, ea), signals(B_, eb)
    d = B_["days"]
    cols = [c for c in sb["cols"] if c in sa["cols"]]
    za, zb = sa["z"].loc[d, cols], sb["z"].loc[d, cols]
    dif = ((za - zb).abs() > 1e-9) | (za.isna() != zb.isna())
    print("cutoff", cutoff, " days", len(d), " funds", len(cols), " fund-days with a z-score", int(zb.notna().sum().sum()))
    print("eligibility flags that differ:", int((ea.loc[d, eb.columns] != eb).sum().sum()),
          "; funds eligible only with later data:", sorted(set(sa["cols"]) - set(sb["cols"])))
    print("z-scores that differ:", int(dif.sum().sum()), " of them on the last day before the cutoff:", int(dif.iloc[-1].sum()))
    if dif.sum().sum():
        x = dif.stack()
        print(x[x].index.tolist()[:20])
    ta = run_rule(A_, sa, ea, ("2017-01-01", cutoff))
    tb = run_rule(B_, sb, eb, ("2017-01-01", cutoff))
    j = ta.merge(tb, on=["ticker", "sig"], how="outer", suffixes=("_a", "_b"), indicator=True)
    closed = j[(j._merge == "both") & (j.exit_a < pd.Timestamp(cutoff))]
    print("signals up to the cutoff: all data %d, cut data %d, in both %d; of those closed before the cutoff %d, same entry, "
          "exit and net: %d" % (len(ta), len(tb), (j._merge == "both").sum(), len(closed),
                                ((closed.entry_a == closed.entry_b) & (closed.exit_a == closed.exit_b)
                                 & ((closed.net_a - closed.net_b).abs() < 1e-9)).sum()))


# ------------------------------------------------------------------ part 1 checks
def cmd_cachecheck():
    """The study's cached downloads against this audit's fresh requests: Yahoo NAV files, Alpaca bars and dividends
    of the funds with a NAV, bars of 12 funds that no longer trade (asked for as of 1 December of their first year),
    the SEC filing index of 8 funds (one request each, generic User-Agent), 8 quoted half-spreads."""
    import glob
    rows, hours = [], {}
    for fn in sorted(glob.glob(ap("nav", "*.json"))):
        sy = os.path.basename(fn)[:-5]
        j = json.load(open(fn))
        a, b = nav_series(sy, ap("nav", "")), nav_series(sy, os.path.join(OLD, "nav"))
        if a is None or b is None:
            rows.append(dict(sym=sy, note="no series"))
            continue
        for h in pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").strftime("%H:%M"):
            hours[h] = hours.get(h, 0) + 1
        fixed = pd.to_datetime(np.asarray(j["timestamp"]) + j["meta"].get("gmtoffset", -18000), unit="s").normalize()
        ny = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
        m = pd.concat([a, b], axis=1, keys=["new", "old"])
        both = m.dropna()
        rows.append(dict(sym=sy, n_new=len(a), n_old=len(b), only_new=int(m.old.isna().sum()), only_old=int(m.new.isna().sum()),
                         values_differ=int(((both.new - both.old).abs() > 1e-6).sum()),
                         dates_differ_fixed_offset_vs_new_york=int((fixed != ny).sum()), weekend_dates=int((a.index.dayofweek >= 5).sum()),
                         last=str(a.index.max().date())))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "study226_audit_navfiles.csv"), index=False)
    print("Yahoo NAV files downloaded again:", len(d), " time of day of the stamps (New York):", hours)
    print(d[["only_new", "only_old", "values_differ", "dates_differ_fixed_offset_vs_new_york", "weekend_dates"]].sum().to_dict(),
          " last NAV date:", d["last"].value_counts().to_dict())
    for adj in ["raw", "all"]:
        a, b = pd.read_parquet(ap(f"bars_{adj}.parquet")), pd.read_parquet(os.path.join(OLD, f"bars_{adj}.parquet"))
        m = a[~a.ticker.isin(ETFS)].merge(b, on=["ticker", "date"], how="outer", suffixes=("_n", "_o"), indicator=True)
        m = m[m.ticker.isin(a.ticker.unique())]
        both = m[m._merge == "both"]
        print("bars", adj, ": rows in both", len(both), " closes equal", int(((both.c_n / both.c_o - 1).abs() < 1e-6).sum()),
              " only in one:", m[m._merge != "both"].groupby(["ticker", "_merge"], observed=True).size().to_dict())
    a, b = pd.read_parquet(ap("divs.parquet")), pd.read_parquet(os.path.join(OLD, "divs.parquet"))
    m = a.merge(b[b.ticker.isin(a.ticker.unique())], how="outer", indicator=True)
    print("dividends:", m._merge.value_counts().to_dict())
    g, u = groups_csv(), pd.read_csv(os.path.join(RES, "study212_universe.csv"))
    fy = dict(zip(u.ticker, u.first_year))
    dead = g[g.dead & g.first_bar.notna() & ~g.has_nav].sample(12, random_state=226)
    old = pd.read_parquet(os.path.join(OLD, "bars_all.parquet"))
    for t, fb, lb in zip(dead.ticker, dead.first_bar, dead.last_bar):
        j = A.get("bars", dict(symbols=t, timeframe="1Day", start="2016-01-01T00:00:00Z", end="2027-01-01T00:00:00Z", limit=10000,
                               adjustment="all", feed="sip", sort="asc", asof=f"{max(int(fy.get(t, 2016)), 2016)}-12-01"))
        n = pd.DataFrame([(pd.Timestamp(x["t"]).tz_convert("America/New_York").tz_localize(None).normalize(), x["c"])
                          for x in (j.get("bars") or {}).get(t, [])], columns=["date", "c"])
        o = old[(old.ticker == t) & (old.date >= fb) & (old.date <= lb)].merge(n, on="date", how="left", suffixes=("_o", "_n"))
        print("dead fund", t, fb, lb, "cache rows", len(o), "equal", int(((o.c_n / o.c_o - 1).abs() < 1e-6).sum()))
    ca = pd.read_parquet(os.path.join(OLD, "ca_filings.parquet"))
    sp = pd.read_parquet(os.path.join(OLD, "spread.parquet"))
    uu = u.set_index("ticker")
    eight = ["VKI", "ETY", "BOE", "NCV", "GLO", "BCV", "NAC", "MHD"]
    for t in eight:
        r = subprocess.run(["curl", "-sS", "-m", "60", "-A", UA, "--compressed",
                            f"https://data.sec.gov/submissions/CIK{int(uu.cik[t]):010d}.json", "-w", "\n%{http_code}"],
                           capture_output=True, text=True)
        time.sleep(1.0)
        body, _, code = r.stdout.rpartition("\n")
        if code != "200":
            print("SEC", t, "HTTP", code)
            continue
        rec = json.loads(body)["filings"]["recent"]
        f = pd.DataFrame(dict(form=rec["form"], date=pd.to_datetime(rec["filingDate"])))
        f = f[f.form.str.startswith(tuple(DES["corporate_action_forms"]))]
        o = ca[(ca.ticker == t) & (ca.date >= f.date.min() if len(f) else True)]
        o = ca[(ca.ticker == t) & (ca.date >= pd.to_datetime(min(rec["filingDate"])))]
        print("SEC", t, "corporate-action filings fresh", len(f), "cache", len(o), "same:", set(zip(f.form, f.date)) == set(zip(o.form, o.date)))
    for t, day in sp[sp.ticker.isin(eight)].sample(8, random_state=1)[["ticker", "day"]].values:
        a_ = pd.Timestamp(f"{day} 15:50:00").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        b_ = pd.Timestamp(f"{day} 15:59:00").tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        q = pd.DataFrame(A.get("quotes", dict(symbols=t, start=a_, end=b_, limit=10000, feed="sip"))["quotes"].get(t, []))
        q = q[(q.bp > 0) & (q.ap > q.bp)]
        print("half-spread", t, day, "fresh %.3f cache %.3f" % (((q.ap - q.bp) / (q.ap + q.bp) * 1e4).median(),
                                                                 sp[(sp.ticker == t) & (sp.day == day)].hs_bp.iloc[0]))


def cmd_navdates(src="cache"):
    """Part 1 item 2: is Yahoo's NAV of day D the NAV struck on day D? Three tests.
    (1) NAV per share printed in Form N-CSR / N-CSRS (the study's cached documents) against Yahoo's NAV of the
        report date and of the 3 trading days either side (only where that NAV differs from the report-date NAV).
    (2) Ex-distribution days (Alpaca cash dividends): NAV return and raw price return on the ex-date and the two
        days either side, and the slope of the return on the distribution as a share of NAV.
    (3) Correlation of the NAV return with the SPY (equity funds) or MUB (municipal funds) return of the day
        before, the same day and the day after."""
    import glob
    import html
    navdir = ap("nav", "") if src == "fresh" else os.path.join(OLD, "nav")
    I = inputs(navdir, spike_filter="none")
    days, g = I["days"], I["g"]
    sym = dict(zip(g.ticker[g.has_nav], g.nav_symbol[g.has_nav]))
    nc = pd.read_csv(os.path.join(RES, "study226_navcheck.csv")).dropna(subset=["report"])
    files = glob.glob(os.path.join(OLD, "sec", "ncsr_*.htm"))
    rows = []
    for r in nc.itertuples():
        s_ = nav_series(sym.get(r.ticker, ""), navdir)
        if s_ is None:
            continue
        for f in [f for f in files if os.path.basename(f).startswith(f"ncsr_{r.ticker}_")]:
            x = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", open(f, errors="ignore").read())))
            cand = set()
            for mm in re.finditer(r"(?i)net asset value|NAV per|ending NAV", x):
                cand |= {float(c) for c in re.findall(r"(?<![\d.,])(\d{1,3}\.\d{2})(?![\d%])", x[mm.end():mm.end() + 250])}
            p = s_.index.searchsorted(pd.Timestamp(r.report), side="right") - 1
            row = dict(ticker=r.ticker, report=r.report, file=os.path.basename(f))
            for k in range(-3, 4):
                if 0 <= p + k < len(s_):
                    row[f"v{k}"] = round(float(s_.iloc[p + k]), 2)
                    row[f"m{k}"] = row[f"v{k}"] in cand
            rows.append(row)
    d = pd.DataFrame(rows)
    d["any"] = d[[f"m{k}" for k in range(-3, 4)]].any(axis=1)
    d = d.sort_values(["ticker", "report", "m0", "any"], ascending=[True, True, False, False]).drop_duplicates(["ticker", "report"])
    out = []
    print("(1) N-CSR reports", len(d), "funds", d.ticker.nunique())
    for k in range(-3, 4):
        x = d if k == 0 else d[d[f"v{k}"] != d["v0"]]
        out.append(dict(test="N-CSR NAV printed", offset=k, n=len(x), value=float(x[f"m{k}"].mean())))
        print("   Yahoo NAV of the report date %+d trading days is printed in the report: %d of %d (%.0f%%)"
              % (k, x[f"m{k}"].sum(), len(x), 100 * x[f"m{k}"].mean()))
    nav, pr = I["nav"].reindex(days), I["px_raw"]
    el = eligible(I)
    elig = [c for c in el.columns if el[c].any()]
    dv = pd.read_parquet(ap("divs.parquet"))
    dv = dv[dv.ticker.isin(elig) & (dv.ex_date >= "2016-02-01") & (dv.ex_date <= "2026-12-15")]
    ev = []
    for t, dte, rate in zip(dv.ticker, dv.ex_date, dv.rate):
        if dte not in days:
            continue
        i = days.get_loc(dte)
        n, p = nav[t].values, pr[t].values
        if i < 3 or i + 3 >= len(days) or not np.isfinite(n[i - 3:i + 4]).all() or not np.isfinite(p[i - 3:i + 4]).all():
            continue
        row = dict(ticker=t, y=rate / n[i - 1])
        for k in range(-2, 3):
            row[f"nav{k}"], row[f"px{k}"] = n[i + k] / n[i + k - 1] - 1, p[i + k] / p[i + k - 1] - 1
        ev.append(row)
    E = pd.DataFrame(ev)
    print("(2) ex-dates of funds ever eligible:", len(E), "funds", E.ticker.nunique(), " mean distribution %.3f%% of NAV" % (100 * E.y.mean()))
    for k in range(-2, 3):
        sl_n, sl_p = np.polyfit(E.y, E[f"nav{k}"], 1)[0], np.polyfit(E.y, E[f"px{k}"], 1)[0]
        out.append(dict(test="ex-date: slope of NAV return on distribution/NAV", offset=k, n=len(E), value=sl_n))
        out.append(dict(test="ex-date: slope of price return on distribution/NAV", offset=k, n=len(E), value=sl_p))
        print("   day %+d: mean NAV return %+.3f%%, mean price return %+.3f%%; slope on distribution/NAV: NAV %+.2f, price %+.2f"
              % (k, 100 * E[f"nav{k}"].mean(), 100 * E[f"px{k}"].mean(), sl_n, sl_p))
    nr = nav.pct_change(fill_method=None)
    nr = nr.where(nr.abs() < 0.25)
    muni = set(pd.read_csv(os.path.join(RES, "study212_universe.csv")).query("muni").ticker)
    ref = {False: I["px_adj"]["SPY"].pct_change(), True: I["px_adj"]["MUB"].pct_change()}
    cc = pd.DataFrame([{"ticker": t, "muni": t in muni, **{k: nr[t].corr(ref[t in muni].shift(-k)) for k in (-1, 0, 1)}} for t in elig])
    cc.to_csv(os.path.join(RES, f"study226_audit_navdates_corr_{src}.csv"), index=False)
    for mu_, lab in [(False, "taxable and equity funds with SPY"), (True, "municipal funds with MUB")]:
        x = cc[cc.muni == mu_]
        print("(3) %s, %d funds: median correlation of the NAV return with the index return of the day before %.2f, the same "
              "day %.2f, the day after %.2f; funds whose same-day correlation is the highest of the three: %d"
              % (lab, len(x), x[-1].median(), x[0].median(), x[1].median(), int(((x[0] > x[-1]) & (x[0] > x[1])).sum())))
        for k in (-1, 0, 1):
            out.append(dict(test="median correlation of NAV return with " + ("MUB" if mu_ else "SPY"), offset=k, n=len(x), value=x[k].median()))
    pd.DataFrame(out).to_csv(os.path.join(RES, f"study226_audit_navdates_{src}.csv"), index=False)


def cmd_exgap(src="cache"):
    """Part 1 item 3: does an ex-distribution day create a false gap? Change of the gap and frequency of z < -2 on
    days on which only the fund, only a sibling, or both go ex; the study's trades by the same classes; discounts
    around reverse splits; total return from raw closes plus distributions against the adjusted closes."""
    navdir = ap("nav", "") if src == "fresh" else os.path.join(OLD, "nav")
    I = inputs(navdir, spike_filter="two-sided-4pct")
    days = I["days"]
    el = eligible(I)
    S = signals(I, el)
    gap, z, grp = S["gap"], S["z"], S["grp"]
    dv = pd.read_parquet(ap("divs.parquet"))
    ex = pd.DataFrame(False, index=days, columns=gap.columns)
    for t, d in zip(dv.ticker, dv.ex_date):
        if t in ex.columns and d in ex.index:
            ex.at[d, t] = True
    sib = pd.DataFrame({t: ex[[m for m in gap.columns if grp[m] == grp[t] and m != t]].any(axis=1) for t in gap.columns})
    dg = gap.diff()
    rows = []
    for lab, m in [("no ex-date in the group", ~ex & ~sib), ("fund ex, siblings not", ex & ~sib),
                   ("a sibling ex, fund not", sib & ~ex), ("fund and a sibling ex the same day", ex & sib)]:
        x, zz = dg.where(m).stack().dropna(), z.where(m).stack().dropna()
        rows.append(dict(days=lab, fund_days=len(x), mean_gap_change=x.mean(), sd_gap_change=x.std(), share_z_below_minus2=(zz < -2).mean()))
    T = study_trades()
    T["own"] = [bool(ex.at[d, t]) for t, d in zip(T.ticker, T.sig)]
    T["sibx"] = [bool(sib.at[d, t]) for t, d in zip(T.ticker, T.sig)]
    T["cls"] = np.where(T.own & ~T.sibx, "fund ex only", np.where(T.sibx & ~T.own, "sibling ex only", np.where(T.own, "both ex", "no ex")))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "study226_audit_exgap.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(5).to_string(index=False))
    print("the study's primary trades by what went ex on the signal day:")
    print(T.groupby(["period", "cls"]).net.agg(["size", "mean"]).round(4).to_string())
    x = S["disc"].stack().dropna()
    print("eligible fund-days with a discount:", len(x), " ln(price / NAV): min %.3f, 0.1%% %.3f, median %.3f, 99.9%% %.3f, max %.3f"
          % (x.min(), x.quantile(.001), x.median(), x.quantile(.999), x.max()))
    nav, pr = I["nav"].reindex(days), I["px_raw"]
    rs = []
    for t, d, k in [("DSU", "2016-11-16", 3), ("EMO", "2020-07-28", 5), ("NCV", "2025-02-10", 4), ("NCZ", "2025-02-10", 4),
                    ("DHY", "2026-09-30", 10), ("MGF", "2026-10-08", 5), ("MIN", "2026-10-08", 6), ("MMT", "2026-11-09", 4)]:
        i = days.get_loc(pd.Timestamp(d))
        rs.append(dict(ticker=t, reverse_split=d, ratio=f"1:{k}", raw_close_before=pr[t].iloc[i - 1], raw_close_on=pr[t].iloc[i],
                       yahoo_nav_before=nav[t].iloc[i - 1], yahoo_nav_on=nav[t].iloc[i],
                       ln_price_nav_before=np.log(pr[t].iloc[i - 1] / nav[t].iloc[i - 1]),
                       ln_price_nav_on=np.log(pr[t].iloc[i] / nav[t].iloc[i]),
                       eligible_before=bool(el[t].iloc[i - 1]) if t in el.columns else False,
                       eligible_in_the_252_days_before=bool(el[t].iloc[max(i - 252, 0):i].any()) if t in el.columns else False))
    RS = pd.DataFrame(rs)
    RS.to_csv(os.path.join(RES, "study226_audit_splits.csv"), index=False)
    print("reverse splits of funds with a NAV (Alpaca corporate actions), raw close and Yahoo NAV:")
    print(RS.round(3).to_string(index=False))
    prf, paf = pr.ffill(), I["px_adj"].ffill()
    g1 = np.array([(prf.at[r.exit, r.ticker] + dv[(dv.ticker == r.ticker) & (dv.ex_date > r.entry) & (dv.ex_date <= r.exit)].rate.sum())
                   / prf.at[r.entry, r.ticker] - 1 for r in T.itertuples()])
    g2 = np.array([paf.at[r.exit, r.ticker] / paf.at[r.entry, r.ticker] - 1 for r in T.itertuples()])
    print("trades %d: gross in the study's file against adjusted closes fetched again: max |difference| %.1e" % (len(T), np.abs(T.gross - g2).max()))
    print("gross from raw closes plus cash distributions minus gross from adjusted closes: mean %+.4f%%, mean |difference| %.4f%%, "
          "above 0.25%% for %d trades" % (100 * (g1 - g2).mean(), 100 * np.abs(g1 - g2).mean(), (np.abs(g1 - g2) > 0.0025).sum()))
    c = 2 * (3.8 + 0.1 * T.hs_bp) / 1e4
    print("cost column = 2 x (3.8 + 0.1 x half-spread) bp: max |difference| %.1e; cost per side bp: median %.2f, mean %.2f, max %.2f"
          % ((T.cost - c).abs().max(), (T.cost * 5e3).median(), (T.cost * 5e3).mean(), (T.cost * 5e3).max()))


def cmd_cluster():
    """Part 1 item 6: t-statistics of the mean net excess with other clusters, overlap counts, and a calendar-time
    version (each day the equal-weight mean, over the open trades, of fund return minus sibling return)."""
    T = study_trades()
    M = pd.read_csv(os.path.join(RES, "study226_audit_trades_cache.csv"), parse_dates=["sig", "entry", "exit"])
    pa, pr, days = fresh_prices()
    r = pa.ffill().pct_change(fill_method=None)
    rows = []

    def two_way(x, c1, c2):
        x = np.asarray(x, float)
        e = pd.Series(x - x.mean())

        def V(cl):
            s_ = e.groupby(np.asarray(cl)).sum()
            return (s_ ** 2).sum() * len(s_) / (len(s_) - 1)
        c12 = pd.Series(c1).astype(str).values + "|" + pd.Series(c2).astype(str).values
        return x.mean() / (np.sqrt(V(c1) + V(c2) - V(c12)) / len(x))
    for per in ["choice", "confirmation"]:
        P = T[T.period == per].reset_index(drop=True)
        mth, q, wk = P.entry.dt.strftime("%Y-%m"), P.entry.dt.to_period("Q").astype(str), P.entry.dt.to_period("W").astype(str)
        gw, gm = P.groupby(["group", wk]).size(), P.groupby(["group", mth]).size()
        a = P[["entry", "exit"]].values
        ov = sum((((d.entry.values < e_x) & (d.exit.values > e_n)).sum() - 1) > 0
                 for _, d in P.groupby("group") for e_n, e_x in zip(d.entry.values, d.exit.values))
        row = dict(period=per, n=len(P), mean=P.net.mean(), t_plain=P.net.mean() / (P.net.std(ddof=1) / np.sqrt(len(P))),
                   t_entry_month=tstat(P.net, mth), t_group=tstat(P.net, P.group), t_entry_quarter=tstat(P.net, q),
                   t_fund=tstat(P.net, P.ticker), t_entry_year=tstat(P.net, P.entry.dt.year),
                   t_two_way_month_group=two_way(P.net, mth, P.group), t_two_way_quarter_group=two_way(P.net, q, P.group),
                   t_raw_entry_month=tstat(P.nraw, mth), t_raw_entry_quarter=tstat(P.nraw, q),
                   trades_sharing_group_and_entry_week=int(gw[gw > 1].sum()), trades_sharing_group_and_entry_month=int(gm[gm > 1].sum()),
                   trades_overlapping_a_trade_of_the_same_group=int(ov),
                   mean_trades_open_at_an_entry=float(np.mean([((a[:, 0] <= d) & (a[:, 1] > d)).sum() for d in P.entry.values])),
                   trades_with_one_sibling=int((P.n_sib == 1).sum()))
        m = M[M.period == per]
        num, cnt = pd.Series(0.0, index=days), pd.Series(0, index=days)
        for x in m.itertuples():
            seg = (days > x.entry) & (days <= x.exit)
            ex = r.loc[seg, x.ticker] - r.loc[seg, x.sibs.split()].mean(axis=1)
            ex.iloc[0] -= x.cost / 2
            ex.iloc[-1] -= x.cost / 2
            num.loc[ex.index] += ex.values
            cnt.loc[ex.index] += 1
        dly = (num / cnt)[cnt > 0]
        mo = dly.groupby([dly.index.year, dly.index.month]).sum()
        qq = dly.groupby([dly.index.year, dly.index.quarter]).sum()
        row.update(calendar_days=len(dly), calendar_mean_day=dly.mean(), calendar_t_months=mo.mean() / mo.std() * np.sqrt(len(mo)),
                   calendar_months=len(mo), calendar_months_positive=int((mo > 0).sum()),
                   calendar_t_quarters=qq.mean() / qq.std() * np.sqrt(len(qq)))
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "study226_audit_cluster.csv"), index=False)
    print(d.set_index("period").T.round(4).to_string())


def cmd_proxy():
    """The study's survivorship check redone here: the same rule with z from total-return prices only (log price
    minus the median log price of the other funds of the name-defined group, no NAV, no correlation test, term
    funds left out, corporate-action windows allowed), on every fund of the groups file with bars (cached bars,
    each fund between its first_bar and last_bar)."""
    g = groups_csv()
    g = g[g.first_bar.notna()]
    term = term_funds()
    a, r = pd.read_parquet(os.path.join(OLD, "bars_all.parquet")), pd.read_parquet(os.path.join(OLD, "bars_raw.parquet"))
    keep = list(g.ticker) + ["SPY"]
    pa = a[a.ticker.isin(keep)].pivot(index="date", columns="ticker", values="c").sort_index()
    days = pa.index[pa["SPY"].notna()]
    pa = pa.reindex(days)
    pr = r[r.ticker.isin(keep)].pivot(index="date", columns="ticker", values="c").reindex(days)
    vol = r[r.ticker.isin(keep)].pivot(index="date", columns="ticker", values="v").reindex(days)
    for t, f, l in zip(g.ticker, g.first_bar, g.last_bar):
        bad = (days < f) | (days > l)
        pa.loc[bad, t], pr.loc[bad, t], vol.loc[bad, t] = np.nan, np.nan, np.nan
    cols = [t for t in g.ticker if t not in term]
    lp = np.log(pa[cols])
    grp = {t: gn for gn, mem in FR["groups"].items() for t in mem}
    q = pd.DataFrame(np.nan, index=days, columns=cols)
    for gn, mem in FR["groups"].items():
        mem = [t for t in mem if t in cols]
        for t in mem:
            o = [x for x in mem if x != t]
            if o:
                q[t] = lp[t] - lp[o].median(axis=1)
    sd = q.shift(1).rolling(252, min_periods=200).std()
    z = (q - q.shift(1).rolling(252, min_periods=200).mean()) / sd.where(sd > 1e-6)
    I, S = dict(days=days, px_raw=pr, px_adj=pa, vol=vol), dict(disc=lp, gap=q, z=z, grp=grp, cols=cols)
    dead, hasnav = dict(zip(g.ticker, g.dead)), dict(zip(g.ticker, g.has_nav))
    rows = []
    for per in ["choice", "confirm"]:
        T = run_rule(I, S, q.notna(), DES[per], allow_ca=True)
        T["dead"], T["nonav"] = T.ticker.map(dead), ~T.ticker.map(hasnav)
        for lab, d in [("all funds with bars", T), ("fund trades today", T[~T.dead]), ("fund no longer trades", T[T.dead]),
                       ("fund has no NAV series", T[T.nonav]), ("fund has a NAV series", T[~T.nonav])]:
            rows.append(dict(period=per, trades=lab, n=len(d), funds=d.ticker.nunique(), net_excess=d.net.mean(), raw=d.nraw.mean(),
                             win=(d.net > 0).mean(), t_month=tstat(d.net, d.entry.dt.strftime("%Y-%m"))))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "study226_audit_proxy.csv"), index=False)
    print(d.round(4).to_string(index=False))


def cmd_costs():
    """Part 3: the account's return a year with higher trading costs."""
    pa, pr, days = fresh_prices()
    T = study_trades()
    bil = pa.pct_change(fill_method=None)["BIL"].fillna(0.0)
    Tc = T[T.period == "confirmation"].reset_index(drop=True)
    Bc, B = Tc[take(Tc)], T[take(T)]

    def ann(acc, a, b):
        x = acc[(acc.index >= a) & (acc.index <= b)]
        return (1 + x.ret).prod() ** (252 / len(x)) - 1
    rows = []
    for lab, extra in [("study costs (about 4.6 bp a side)", None), ("a full half-spread a side (the study's stress case)", "stress"),
                       ("study costs + 10 bp a side", 10), ("study costs + 25 bp a side", 25), ("study costs + 50 bp a side", 50)]:
        def adj(D):
            D = D.copy()
            D["cost"] = 2 * (3.8 + D.hs_bp) / 1e4 if extra == "stress" else D.cost + (2 * extra / 1e4 if extra else 0.0)
            return D
        a1, _ = run_account(adj(B), pa, pr, days, bil)
        a2, _ = run_account(adj(Bc), pa, pr, days, bil, start="2022-01-01")
        a3, _ = run_account(adj(B), pa, pr, days, bil, sizing="fifth")
        rows.append(dict(costs=lab, S1_2017_2021=ann(a1, "2017-01-01", "2021-12-31"), S1_2022_2026=ann(a1, "2022-01-01", "2026-12-31"),
                         S2_2022_2026=ann(a2, "2022-01-01", "2026-12-31"), S3_2017_2021=ann(a3, "2017-01-01", "2021-12-31"),
                         S3_2022_2026=ann(a3, "2022-01-01", "2026-12-31")))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "study226_audit_account_costs.csv"), index=False)
    print(d.round(4).to_string(index=False))
    for lab, b in [("2017-2021", B[B.period == "choice"]), ("2022-2026 (the study's second book)", Bc)]:
        print(lab, "book trades %d: return after costs mean %.2f%%, median %.2f%%, above zero %.0f%%, days held %.1f; siblings %.2f%%; "
              "net excess %.2f%%" % (len(b), 100 * b.nraw.mean(), 100 * b.nraw.median(), 100 * (b.nraw > 0).mean(), b.days.mean(),
                                     100 * b.bench.mean(), 100 * b.net.mean()))


if __name__ == "__main__":
    globals()["cmd_" + sys.argv[1]](*sys.argv[2:])
