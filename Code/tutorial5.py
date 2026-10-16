"""
Tutorial 5 -- Forecasting the covariance matrix of Brazilian blue chips:
realized measures + HAR vs. DCC-GARCH.

Part A  Realized variance/covariance from 5-minute returns; bipower
        variation and jumps; signature plot
Part B  HAR-RV for each asset; HAR for the realized covariance matrix
Part C  DCC-GARCH on daily returns (two-step QML, own implementation)
Part D  Out-of-sample comparison: QLIKE, Frobenius loss, GMV portfolio
        variance; time-varying beta and MES-type measures

Data
  * Intraday: a CSV Code/data/intraday_5min.csv with columns
    datetime, <ticker1>, <ticker2>, ... (last trade price in each 5-minute
    interval, 10:00-17:00). B3 provides trade-level files (market data
    section of b3.com.br); any vendor export works.
  * Daily: Yahoo Finance for the same tickers.

Usage:  python tutorial5.py [--simulate]
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import optimize

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)
DATA = Path(__file__).resolve().parent / "data"
TICK = ["PETR4", "VALE3", "ITUB4", "BBDC4"]


# ======================================================================
# simulation of intraday prices with stochastic covariance + noise
# ======================================================================
def simulate_intraday(n_days=1500, M=84, k=4, noise=0.0004, seed=0):
    rng = np.random.default_rng(seed)
    logv = np.zeros(k); rho = 0.5
    R = np.full((k, k), rho) + (1 - rho) * np.eye(k)
    L = np.linalg.cholesky(R)
    days = pd.bdate_range("2018-01-02", periods=n_days)
    p = np.zeros(k); rows = []
    for d in days:
        logv = 0.97 * logv + 0.15 * rng.standard_normal(k)     # daily log-vol AR(1)
        sd = 0.015 * np.exp(logv / 2) / np.sqrt(M)
        for j in range(M):
            p = p + sd * (L @ rng.standard_normal(k))
            if rng.random() < 0.002:                           # occasional jump
                p += rng.normal(0, 0.01, k) * (rng.random(k) < 0.5)
            obs = p + noise * rng.standard_normal(k)
            rows.append((d + pd.Timedelta(hours=10, minutes=5 * j), *np.exp(obs) * 30))
    df = pd.DataFrame(rows, columns=["datetime"] + TICK[:k]).set_index("datetime")
    return df


if args.simulate:
    px = simulate_intraday(seed=args.seed)
else:
    px = pd.read_csv(DATA / "intraday_5min.csv", parse_dates=["datetime"],
                     index_col="datetime")[TICK]
px = px.ffill()

# ======================================================================
# Part A -- realized measures
# ======================================================================
r5 = np.log(px).groupby(px.index.date).diff().dropna()          # no overnight
r5.index = pd.to_datetime(r5.index)
day = r5.index.normalize()
RV = (r5 ** 2).groupby(day).sum()
mu1 = np.sqrt(2 / np.pi)
BV = (r5.abs() * r5.abs().groupby(day).shift(1)).groupby(day).sum() / mu1**2
JUMP = np.maximum(RV - BV, 0)
RCov = {d: g.values.T @ g.values for d, g in r5.groupby(day)}
dates = sorted(RCov)
fu.save_table(pd.DataFrame({"mean RV (ann. vol %)": 100 * np.sqrt(252 * RV.mean()),
                            "jump share of RV": JUMP.sum() / RV.sum()}), "t5_realized")

# signature plot: average RV at sampling frequencies 5 ... 60 minutes
sig = {}
for step in [1, 2, 3, 6, 12]:
    sub = px.groupby(px.index.date).apply(lambda g: g.iloc[::step]).droplevel(0)
    rs = np.log(sub).groupby(sub.index.date).diff().dropna()
    sig[5 * step] = (rs ** 2).groupby(pd.to_datetime(rs.index).normalize()).sum().mean()
fu.save_table(pd.DataFrame(sig).T * 1e4, "t5_signature")

# ======================================================================
# Part B -- HAR-RV (Corsi 2009) and HAR for covariances
# ======================================================================
def har_design(x: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"d": x.shift(1), "w": x.rolling(5).mean().shift(1),
                         "m": x.rolling(22).mean().shift(1)})


har_tab = {}
for tk in RV.columns:
    X = sm.add_constant(har_design(RV[tk])).dropna()
    fit = sm.OLS(RV[tk].loc[X.index], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    har_tab[tk] = fit.params.round(4).astype(str) + " (" + fit.tvalues.round(1).astype(str) + ")"
    har_tab[tk]["R2"] = f"{fit.rsquared:.3f}"
fu.save_table(pd.DataFrame(har_tab), "t5_har")

k = len(TICK)
iu = np.triu_indices(k)
V = pd.DataFrame([RCov[d][iu] for d in dates], index=pd.DatetimeIndex(dates))


def har_cov_forecast(V: pd.DataFrame, t_end: int) -> np.ndarray:
    """Element-wise HAR on vech(RCov) estimated on data up to t_end,
    one-step forecast for t_end+1, projected onto the PD cone."""
    fc = np.empty(V.shape[1])
    for j in range(V.shape[1]):
        x = V.iloc[:t_end + 1, j]
        D = sm.add_constant(har_design(x))
        ok = D.notna().all(1)
        b = np.linalg.lstsq(D[ok].values, x[ok].values, rcond=None)[0]
        nxt = np.r_[1, x.iloc[-1], x.iloc[-5:].mean(), x.iloc[-22:].mean()]
        fc[j] = nxt @ b
    H = np.zeros((k, k)); H[iu] = fc; H = H + H.T - np.diag(np.diag(H))
    w, U = np.linalg.eigh(H)
    return U @ np.diag(np.maximum(w, 1e-10)) @ U.T


# ======================================================================
# Part C -- DCC(1,1) on daily close-to-close returns
# ======================================================================
daily_px = px.groupby(px.index.normalize()).last()
rd = 100 * np.log(daily_px).diff().dropna()


def dcc_fit(eps: np.ndarray):
    """Second step of Engle (2002): estimate (a, b) by QML given standardized
    residuals eps (T x k). Returns params and correlation path."""
    T, k = eps.shape
    Qbar = np.cov(eps, rowvar=False)

    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        Q = Qbar.copy(); ll = 0.0
        for t in range(T):
            d = 1 / np.sqrt(np.diag(Q)); Rt = Q * np.outer(d, d)
            _, logdet = np.linalg.slogdet(Rt)
            e = eps[t]
            ll += logdet + e @ np.linalg.solve(Rt, e) - e @ e
            Q = (1 - a - b) * Qbar + a * np.outer(e, e) + b * Q
        return 0.5 * ll

    res = optimize.minimize(nll, [0.03, 0.95], method="Nelder-Mead")
    return res.x, Qbar


def dcc_path(eps, a, b, Qbar):
    T, k = eps.shape
    Q = Qbar.copy(); Rs = []
    for t in range(T + 1):
        d = 1 / np.sqrt(np.diag(Q)); Rs.append(Q * np.outer(d, d))
        if t < T:
            Q = (1 - a - b) * Qbar + a * np.outer(eps[t], eps[t]) + b * Q
    return np.array(Rs)            # Rs[t] = R_{t | t-1}; Rs[T] = forecast


# ======================================================================
# Part D -- out-of-sample comparison (re-estimate every 50 days)
# ======================================================================
start = 1000 if len(rd) > 1100 else int(0.7 * len(rd))
loss = {"HAR": [], "DCC": []}; gmv = {"HAR": [], "DCC": [], "1/N": []}
refit = 50
for t in range(start, len(rd) - 1):
    if (t - start) % refit == 0:
        fits = [arch_model(rd.iloc[:t + 1, j], vol="GARCH", p=1, q=1, dist="normal")
                .fit(disp="off") for j in range(k)]
        eps = np.column_stack([f.std_resid for f in fits])
        (a, b), Qbar = dcc_fit(eps[~np.isnan(eps).any(1)])
    # one-step GARCH variance forecasts with current params
    h = np.array([arch_model(rd.iloc[:t + 1, j], vol="GARCH", p=1, q=1)
                  .fix(fits[j].params).forecast(horizon=1).variance.values[-1, 0]
                  for j in range(k)])
    eps_t = rd.iloc[:t + 1].values / np.sqrt(np.array(
        [arch_model(rd.iloc[:t + 1, j], vol="GARCH", p=1, q=1).fix(fits[j].params)
         .conditional_volatility ** 2 for j in range(k)]).T)
    Rf = dcc_path(eps_t[-250:], a, b, Qbar)[-1]
    H_dcc = np.sqrt(np.outer(h, h)) * Rf / 1e4            # back to decimal^2
    di = rd.index[t]
    pos = V.index.get_loc(di) if di in V.index else None
    if pos is None or pos + 1 >= len(V):
        continue
    H_har = har_cov_forecast(V, pos)
    Sig_next = np.zeros((k, k)); Sig_next[iu] = V.iloc[pos + 1].values
    Sig_next = Sig_next + Sig_next.T - np.diag(np.diag(Sig_next))
    r_next = rd.iloc[t + 1].values / 100
    for name, H in [("HAR", H_har), ("DCC", H_dcc)]:
        Hi = np.linalg.inv(H)
        # QLIKE matrix loss (Patton 2011): log|H| + tr(H^-1 Sigma)
        loss[name].append(np.linalg.slogdet(H)[1] + np.trace(Hi @ Sig_next))
        w = Hi @ np.ones(k) / (np.ones(k) @ Hi @ np.ones(k))
        gmv[name].append(w @ r_next)
    gmv["1/N"].append(r_next.mean())

out = pd.DataFrame({"mean QLIKE": {m: np.mean(v) for m, v in loss.items()}})
out["GMV ann. vol (%)"] = pd.Series({m: 100 * np.std(v) * np.sqrt(252) for m, v in gmv.items()})
d = np.array(loss["HAR"]) - np.array(loss["DCC"])
dm = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
out.loc["DM t (HAR-DCC)", "mean QLIKE"] = dm.tvalues[0]
fu.save_table(out, "t5_oos")
print("\nDone. Output in", fu.OUT)
