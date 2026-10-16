"""
Tutorial 1 -- Is the Brazilian equity market predictable?
Stylized facts, variance ratios and predictive regressions.

Part A  Stylized facts of IBOVESPA daily returns
Part B  Lo-MacKinlay variance-ratio tests (daily and weekly)
Part C  Predictive regressions: dividend-price ratio, Stambaugh bias,
        out-of-sample R^2 (Campbell-Thompson) and Clark-West test

Data
  * IBOVESPA: Yahoo Finance ticker ^BVSP
  * Goyal-Welch predictor data: download "PredictorData20XX.xlsx" from
    Amit Goyal's website and save it as Code/data/PredictorData.xlsx
    (sheet "Monthly": columns yyyymm, Index, D12, Rfree, ...)

Usage:  python tutorial1.py            (real data)
        python tutorial1.py --simulate (synthetic data, offline)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)

# ======================================================================
# Part A -- stylized facts
# ======================================================================
if args.simulate:
    r = fu.simulate_garch_t(n=6000, k=1, seed=args.seed)["A1"].rename("IBOV")
else:
    px = fu.get_prices("^BVSP", start="2000-01-01")["^BVSP"]
    r = fu.log_returns(px.to_frame())["^BVSP"].rename("IBOV")


def describe(x: pd.Series) -> pd.Series:
    jb, jbp = stats.jarque_bera(x)
    return pd.Series({"N": len(x), "mean": x.mean(), "sd": x.std(),
                      "skew": stats.skew(x), "exkurt": stats.kurtosis(x),
                      "min": x.min(), "max": x.max(), "JB": jb, "JB p": jbp})


# aggregational Gaussianity: daily, weekly, monthly log returns
rw = r.resample("W-FRI").sum()
rm = r.resample("ME").sum()
tab_a = pd.DataFrame({"daily": describe(r), "weekly": describe(rw),
                      "monthly": describe(rm)})
fu.save_table(tab_a, "t1_descriptives")

# Ljung-Box on r, r^2, |r|
lb = {}
for name, x in {"r": r, "r^2": r**2, "|r|": r.abs()}.items():
    q = acorr_ljungbox(x, lags=[5, 10, 20], return_df=True)
    lb[name] = q["lb_stat"].round(2).astype(str) + " (" + \
        q["lb_pvalue"].round(3).astype(str) + ")"
fu.save_table(pd.DataFrame(lb), "t1_ljungbox")

# leverage effect: corr(r_t, |r_{t+k}|)
lev = pd.Series({k: r.corr(r.abs().shift(-k)) for k in range(0, 11)},
                name="corr(r_t,|r_t+k|)")
fu.save_table(lev.to_frame(), "t1_leverage")

# figures: returns, ACFs, QQ
fig, ax = plt.subplots(2, 2, figsize=(10, 6))
ax[0, 0].plot(r.index, r.values, lw=0.4)
ax[0, 0].set_title("Daily log returns (%)")
lags = np.arange(1, 51)
for x, lab in [(r, "r"), (r.abs(), "|r|")]:
    ac = [x.autocorr(l) for l in lags]
    ax[0, 1].bar(lags + (0.4 if lab == "|r|" else 0), ac, width=0.4, label=lab)
ax[0, 1].axhline(1.96 / np.sqrt(len(r)), ls="--", c="k", lw=0.6)
ax[0, 1].axhline(-1.96 / np.sqrt(len(r)), ls="--", c="k", lw=0.6)
ax[0, 1].legend(); ax[0, 1].set_title("Sample ACF")
stats.probplot((r - r.mean()) / r.std(), dist="norm", plot=ax[1, 0])
ax[1, 0].set_title("Normal Q-Q plot")
grid = np.linspace(-6, 6, 400)
ax[1, 1].hist((r - r.mean()) / r.std(), bins=120, density=True, alpha=0.5)
ax[1, 1].plot(grid, stats.norm.pdf(grid), label="N(0,1)")
ax[1, 1].set_yscale("log"); ax[1, 1].set_ylim(1e-4, 1)
ax[1, 1].legend(); ax[1, 1].set_title("Density (log scale)")
fu.savefig(fig, "t1_stylized_facts")


# ======================================================================
# Part B -- Lo-MacKinlay (1988) variance ratio
# ======================================================================
def variance_ratio(x: np.ndarray, q: int) -> dict:
    """VR(q) with overlapping q-period sums, bias-adjusted variances,
    homoskedastic z and heteroskedasticity-robust z* statistics."""
    x = np.asarray(x, float)
    nq = len(x)
    mu = x.mean()
    s2a = np.sum((x - mu) ** 2) / (nq - 1)
    xq = np.convolve(x, np.ones(q), "valid")             # overlapping sums
    m = q * (nq - q + 1) * (1 - q / nq)
    s2c = np.sum((xq - q * mu) ** 2) / m
    vr = s2c / s2a
    phi = 2 * (2 * q - 1) * (q - 1) / (3 * q * nq)
    e2 = (x - mu) ** 2
    delta = np.array([np.sum(e2[j:] * e2[:-j]) / np.sum(e2) ** 2
                      for j in range(1, q)])
    theta = np.sum((2 * (q - np.arange(1, q)) / q) ** 2 * delta)
    z = (vr - 1) / np.sqrt(phi)
    zs = (vr - 1) / np.sqrt(theta)
    return {"VR": vr, "z": z, "p(z)": 2 * stats.norm.sf(abs(z)),
            "z*": zs, "p(z*)": 2 * stats.norm.sf(abs(zs))}


rows = {}
for freq, x in [("daily", r), ("weekly", rw)]:
    for q in [2, 4, 8, 16]:
        rows[(freq, q)] = variance_ratio(x.values, q)
tab_b = pd.DataFrame(rows).T
tab_b.index.names = ["freq", "q"]
fu.save_table(tab_b, "t1_variance_ratio")


# ======================================================================
# Part C -- predictive regressions (Goyal-Welch)
# ======================================================================
gw_file = Path(__file__).resolve().parent / "data" / "PredictorData.xlsx"
if args.simulate or not gw_file.exists():
    if not args.simulate:
        print(f"\n[Part C] {gw_file} not found -- using simulated data.")
    # predictive system: r_{t+1} = a + b x_t + u, x_{t+1} = c + rho x_t + v
    T, b, rho, corr_uv = 900, 0.004, 0.985, -0.9
    su, sv = 0.043, 0.045
    cov = [[su**2, corr_uv * su * sv], [corr_uv * su * sv, sv**2]]
    uv = rng.multivariate_normal([0, 0], cov, size=T + 1)
    x = np.empty(T + 1); x[0] = -3.5
    for t in range(T):
        x[t + 1] = -3.5 * (1 - rho) + rho * x[t] + uv[t + 1, 1]
    ret = 0.005 + b * (x[:-1] + 3.5) + uv[1:, 0]
    idx = pd.period_range("1950-01", periods=T, freq="M").to_timestamp("M")
    gw = pd.DataFrame({"ep": ret, "dp": x[:-1]}, index=idx)
else:
    raw = pd.read_excel(gw_file, sheet_name="Monthly")
    raw.index = pd.to_datetime(raw["yyyymm"].astype(str), format="%Y%m")
    raw = raw.loc["1927":]
    idx_ret = np.log(raw["Index"] + raw["D12"] / 12) - np.log(raw["Index"].shift())
    eq_prem = idx_ret - np.log(1 + raw["Rfree"])
    dp = np.log(raw["D12"]) - np.log(raw["Index"])
    gw = pd.DataFrame({"ep": eq_prem.shift(-1), "dp": dp}).dropna()  # x_t -> r_{t+1}

y, xpred = gw["ep"].values, gw["dp"].values
T = len(y)

# in-sample OLS with Newey-West SEs
X = sm.add_constant(xpred)
ols = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
# AR(1) for the predictor and Stambaugh (1999) bias correction
ar = sm.OLS(xpred[1:], sm.add_constant(xpred[:-1])).fit()
rho_hat = ar.params[1]
u_hat, v_hat = ols.resid[:-1], ar.resid
gamma = np.cov(u_hat, v_hat)[0, 1] / np.var(v_hat, ddof=1)
bias_rho = -(1 + 3 * rho_hat) / T                    # Kendall bias
beta_bc = ols.params[1] - gamma * bias_rho
tab_c1 = pd.Series({"beta OLS": ols.params[1], "NW t-stat": ols.tvalues[1],
                    "R2": ols.rsquared, "rho(dp)": rho_hat,
                    "corr(u,v)": np.corrcoef(u_hat, v_hat)[0, 1],
                    "Stambaugh bias": gamma * bias_rho,
                    "beta bias-corrected": beta_bc})
fu.save_table(tab_c1.to_frame("value"), "t1_predictive_insample")

# recursive out-of-sample: expanding window, first forecast after 20 years
t0 = 240
fc_m, fc_h = [], []
for t in range(t0, T):
    b_t = np.linalg.lstsq(X[:t], y[:t], rcond=None)[0]
    fc_m.append(X[t] @ b_t)
    fc_h.append(y[:t].mean())
fc_m, fc_h, yy = map(np.asarray, (fc_m, fc_h, y[t0:]))
e_m, e_h = yy - fc_m, yy - fc_h
r2_os = 1 - np.sum(e_m**2) / np.sum(e_h**2)
fc_ct = np.maximum(fc_m, 0)                          # Campbell-Thompson
r2_os_ct = 1 - np.sum((yy - fc_ct) ** 2) / np.sum(e_h**2)
# Clark-West (2007) MSPE-adjusted
f_cw = e_h**2 - (e_m**2 - (fc_h - fc_m) ** 2)
cw = sm.OLS(f_cw, np.ones_like(f_cw)).fit(cov_type="HAC",
                                          cov_kwds={"maxlags": 12})
tab_c2 = pd.Series({"R2_OS": r2_os, "R2_OS (CT restriction)": r2_os_ct,
                    "Clark-West t": cw.tvalues[0],
                    "CW p (one-sided)": stats.norm.sf(cw.tvalues[0])})
fu.save_table(tab_c2.to_frame("value"), "t1_predictive_oos")

# cumulative SSE difference plot (Goyal-Welch 2008)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(gw.index[t0:], np.cumsum(e_h**2 - e_m**2))
ax.axhline(0, c="k", lw=0.6)
ax.set_title("Cumulative SSE(hist. mean) - SSE(dp model)")
fu.savefig(fig, "t1_cum_sse")
print("\nDone. Output in", fu.OUT)
