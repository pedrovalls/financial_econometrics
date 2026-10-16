"""
Tutorial 2 -- Market reaction to firm events and COPOM decisions.

Part A  Firm events: stock splits / stock dividends of B3 stocks
        (market model, AR/CAR/CAAR, Patell, BMP, Kolari-Pynnonen,
        Corrado rank and generalized sign tests)
Part B  Market-wide events: COPOM decisions, dummy-variable regressions
Part C  Long run: buy-and-hold abnormal returns (BHAR)

Data
  * Daily prices: Yahoo Finance (B3 tickers *.SA, index ^BVSP)
  * Split/bonus events: yfinance Ticker(...).splits
  * Selic target: BCB SGS series 432 (a change marks a COPOM decision)

Usage:  python tutorial2.py [--simulate]
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)
EST = (-250, -30)        # estimation window (trading days relative to event)
EVW = (-10, 10)          # event window used for AR paths


# ======================================================================
# core functions
# ======================================================================
def event_ar(r: pd.Series, m: pd.Series, t0: int, est=EST, evw=EVW):
    """Market-model abnormal returns for one event at integer position t0.
    Returns dict with AR (indexed by tau), sigma, estimation-window SAR
    variance factors and estimation-window AR (for rank tests)."""
    i0, i1 = t0 + est[0], t0 + est[1]
    e0, e1 = t0 + evw[0], t0 + evw[1]
    if i0 < 0 or e1 >= len(r):
        return None
    y, x = r.iloc[i0:i1 + 1].values, m.iloc[i0:i1 + 1].values
    ok = ~np.isnan(y) & ~np.isnan(x)
    if ok.sum() < 100:
        return None
    X = sm.add_constant(x[ok])
    fit = sm.OLS(y[ok], X).fit()
    L1 = ok.sum()
    s2 = fit.ssr / (L1 - 2)
    xe = m.iloc[e0:e1 + 1].values
    ar = r.iloc[e0:e1 + 1].values - fit.params[0] - fit.params[1] * xe
    # prediction-error variance factor (Patell): 1 + 1/L1 + (xe - xbar)^2/Sxx
    xbar, sxx = x[ok].mean(), np.sum((x[ok] - x[ok].mean()) ** 2)
    c = 1 + 1 / L1 + (xe - xbar) ** 2 / sxx
    taus = np.arange(evw[0], evw[1] + 1)
    tau_est = np.arange(est[0], est[1] + 1)[ok]
    dates_est = r.index[i0:i1 + 1][ok]
    return {"AR": pd.Series(ar, index=taus), "s": np.sqrt(s2),
            "c": pd.Series(c, index=taus), "L1": L1,
            "AR_est": pd.Series(fit.resid, index=tau_est),
            "AR_est_dates": pd.Series(fit.resid, index=dates_est)}


def event_tests(events: list, w=(0, 1)) -> pd.Series:
    """Test statistics for CAAR over window w = (tau1, tau2)."""
    taus = np.arange(w[0], w[1] + 1)
    L = len(taus)
    N = len(events)
    car = np.array([e["AR"].loc[taus].sum() for e in events])
    s = np.array([e["s"] for e in events])
    L1 = np.array([e["L1"] for e in events])
    # standardized CAR (Patell / BMP)
    scar = np.array([e["AR"].loc[taus].sum() / (e["s"] * np.sqrt(e["c"].loc[taus].sum()))
                     for e in events])
    out = {"N": N, "CAAR (%)": 100 * car.mean()}
    # 1. cross-sectional t-test
    out["t cross-sec."] = car.mean() / (car.std(ddof=1) / np.sqrt(N))
    # 2. Patell (1976): sum of SCARs, variance (L1-2)/(L1-4)
    out["Patell Z"] = scar.sum() / np.sqrt(np.sum((L1 - 2) / (L1 - 4)))
    # 3. BMP (1991): cross-sectional variance of SCAR
    t_bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(N))
    out["BMP t"] = t_bmp
    # 4. Kolari-Pynnonen (2010): adjust BMP for the average cross-correlation
    #    of estimation-window residuals (aligned on calendar dates)
    res = pd.concat([e["AR_est_dates"] for e in events], axis=1)
    C = res.corr(min_periods=60).values
    # CARs of events whose windows do not overlap in calendar time are
    # uncorrelated: keep correlations only for (near-)clustered events
    d = np.array([e["date"] for e in events], dtype="datetime64[D]")
    gap = np.abs((d[:, None] - d[None, :]).astype(int))
    C = np.where(gap <= 1.5 * L, np.nan_to_num(C), 0.0)
    off = C[~np.eye(N, dtype=bool)]
    rbar = np.nanmean(off) if N > 1 and np.isfinite(off).any() else 0.0
    out["avg corr"] = rbar
    out["KP adj. BMP t"] = t_bmp * np.sqrt((1 - rbar) / (1 + (N - 1) * rbar))
    # 5. Corrado (1989) rank test: ranks over estimation + event window,
    #    U_it = K_it/(n_i+1) - 1/2, S(U) from the cross-sectional mean of U_t
    Ulist = []
    for e in events:
        allar = pd.concat([e["AR_est"], e["AR"]])
        Ulist.append(pd.Series(stats.rankdata(allar.values) / (len(allar) + 1) - 0.5,
                               index=allar.index))
    Ubar = pd.concat(Ulist, axis=1).mean(axis=1)
    SU = np.sqrt(np.mean(Ubar ** 2))
    out["Corrado rank z"] = Ubar.loc[taus].sum() / (np.sqrt(L) * SU)
    # 6. generalized sign test (Cowan 1992)
    p_hat = np.mean([np.mean(e["AR_est"] > 0) for e in events])
    w_pos = np.sum(car > 0)
    out["gen. sign z"] = (w_pos - N * p_hat) / np.sqrt(N * p_hat * (1 - p_hat))
    return pd.Series(out)


# ======================================================================
# Part A -- stock splits on B3
# ======================================================================
TICKERS = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA", "WEGE3.SA",
           "B3SA3.SA", "BBAS3.SA", "RENT3.SA", "SUZB3.SA", "LREN3.SA", "RADL3.SA",
           "EQTL3.SA", "GGBR4.SA", "CSAN3.SA", "EMBR3.SA", "TOTS3.SA", "PRIO3.SA",
           "HYPE3.SA", "EGIE3.SA", "CMIG4.SA", "ITSA4.SA", "SBSP3.SA", "KLBN11.SA",
           "MGLU3.SA", "CPLE6.SA", "TAEE11.SA", "VIVT3.SA", "UGPA3.SA", "MULT3.SA"]
if args.simulate:
    n, k = 4000, 30
    R = fu.simulate_garch_t(n=n, k=k + 1, rho=0.35, seed=args.seed) / 100
    mkt = R.iloc[:, 0].rename("IBOV")
    R = R.iloc[:, 1:]
    R.columns = TICKERS[:k]
    R = R.add(0.8 * mkt, axis=0)
    ev_list = []
    for tk in R.columns:                           # 1-2 events per firm
        for t0 in rng.choice(np.arange(400, n - 300), size=rng.integers(1, 3), replace=False):
            R.iloc[t0, R.columns.get_loc(tk)] += 0.01          # +1% on day 0
            R.iloc[t0 + 1, R.columns.get_loc(tk)] += 0.004     # +0.4% day 1
            ev_list.append((tk, R.index[t0]))
else:
    import yfinance as yf
    px = fu.get_prices(TICKERS + ["^BVSP"], start="2005-01-01")
    R = px.pct_change()
    mkt = R.pop("^BVSP").rename("IBOV")
    ev_list = []
    for tk in TICKERS:
        sp = yf.Ticker(tk).splits
        if getattr(sp.index, "tz", None) is not None:
            sp.index = sp.index.tz_localize(None)
        sp.index = sp.index.normalize()
        for d, ratio in sp.items():
            if ratio > 1 and d > pd.Timestamp("2006-01-01"):   # splits/bonus only
                ev_list.append((tk, d))

events = []
for tk, d in ev_list:
    pos = R.index.searchsorted(d)                  # first trading day >= date
    if pos >= len(R):
        continue
    e = event_ar(R[tk], mkt, pos)
    if e is not None:
        e["ticker"], e["date"] = tk, R.index[pos]
        events.append(e)
print(f"Part A: {len(events)} usable events")

AR = pd.concat([e["AR"] for e in events], axis=1)
path = pd.DataFrame({"AAR (%)": 100 * AR.mean(1), "CAAR (%)": 100 * AR.mean(1).cumsum(),
                     "% positive": 100 * (AR > 0).mean(1)})
fu.save_table(path, "t2_aar_path")
tab = pd.DataFrame({f"[{a},{b}]": event_tests(events, (a, b))
                    for a, b in [(0, 0), (0, 1), (-1, 1), (-5, 5), (-10, -2)]})
fu.save_table(tab, "t2_tests")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(path.index, path["CAAR (%)"], marker="o")
ax.axvline(0, ls="--", c="k", lw=0.7); ax.axhline(0, c="k", lw=0.5)
ax.set_xlabel("event day"); ax.set_ylabel("CAAR (%)")
fu.savefig(fig, "t2_caar")

# ======================================================================
# Part B -- COPOM decisions (dummy-variable regression, Hurn et al. Ch. 3)
# ======================================================================
if args.simulate:
    selic = pd.Series(10.0, index=mkt.index)
    for t0 in range(100, len(selic), 30):           # a decision every ~6 weeks
        selic.iloc[t0:] += rng.choice([-0.5, -0.25, 0.25, 0.5, 0, 0])
    world = pd.Series(rng.standard_normal(len(mkt)) / 100, index=mkt.index)
    m_b = mkt + 0.5 * world
else:
    selic = fu.get_bcb_sgs(432, start="01/01/2005")
    selic = selic[~selic.index.duplicated()].reindex(mkt.index).ffill()
    world = fu.get_prices("^GSPC", start="2005-01-01")["^GSPC"].pct_change() \
              .shift(1).reindex(mkt.index)     # previous US close (time zones)
    m_b = mkt
chg = selic.diff()
df = pd.DataFrame({"r": 100 * m_b, "world": 100 * world, "chg": chg}).dropna()
df["hike"] = (df["chg"] > 0).astype(float)
df["cut"] = (df["chg"] < 0).astype(float)
for lag in [-1, 1]:      # hike-1 flags the day before the reaction day, hike+1 the day after
    df[f"hike{lag:+d}"] = df["hike"].shift(lag).fillna(0)
    df[f"cut{lag:+d}"] = df["cut"].shift(lag).fillna(0)
X = sm.add_constant(df[["world", "hike-1", "hike", "hike+1", "cut-1", "cut", "cut+1"]])
ols = sm.OLS(df["r"], X).fit(cov_type="HC1")
fu.save_table(pd.DataFrame({"coef": ols.params, "t (HC1)": ols.tvalues}), "t2_copom")
w = ols.wald_test("hike-1 = hike = hike+1 = 0", scalar=True)
print(f"Joint test hike dummies: F={w.statistic:.2f}, p={w.pvalue:.3f}")

# ======================================================================
# Part C -- 250-day buy-and-hold abnormal returns
# ======================================================================
bh = []
for e in events:
    pos = R.index.get_loc(e["date"])
    if pos + 250 < len(R):
        ri = R[e["ticker"]].iloc[pos + 1:pos + 251].fillna(0)
        rm = mkt.iloc[pos + 1:pos + 251].fillna(0)
        bh.append(np.prod(1 + ri) - np.prod(1 + rm))
bh = np.array(bh)
n_bh = len(bh)
g = stats.skew(bh)
t_conv = bh.mean() / (bh.std(ddof=1) / np.sqrt(n_bh))
S = bh.mean() / bh.std(ddof=1)
t_sa = np.sqrt(n_bh) * (S + g * S**2 / 3 + g / (6 * n_bh))   # Lyon et al. (1999)
fu.save_table(pd.Series({"N": n_bh, "mean BHAR (%)": 100 * bh.mean(),
                         "median BHAR (%)": 100 * np.median(bh), "t": t_conv,
                         "skew-adj. t": t_sa}).to_frame("value"), "t2_bhar")
print("\nDone. Output in", fu.OUT)
