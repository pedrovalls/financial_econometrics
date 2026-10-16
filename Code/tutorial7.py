"""
Tutorial 7 -- Tail dependence between Brazil and the US: copula-GARCH portfolio risk.

Part A  Marginals: GJR-GARCH-t for IBOVESPA and S&P 500 (in BRL or USD);
        probability integral transforms (parametric and empirical)
Part B  Copulas by (canonical) maximum likelihood: Gaussian, Student-t,
        Clayton, Gumbel, rotated (survival) Gumbel, Frank; AIC; tail dependence
Part C  Time variation: rolling Kendall tau and t-copula correlation
Part D  Portfolio VaR from copula-GARCH simulation vs. bivariate normal

Data: Yahoo Finance ^BVSP, ^GSPC; FRED DEXBZUS (BRL per USD)
Usage: python tutorial7.py [--simulate]
"""
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import optimize, special, stats

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)
USE_BRL = False          # Task B1(e): set True to measure the S&P 500 in BRL

# ======================================================================
# data
# ======================================================================
if args.simulate:
    n = 4000
    # t-copula dependence (rho=0.6, nu=4) with GARCH-type marginals
    z = rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], n)
    w = np.sqrt(rng.chisquare(4, n) / 4)[:, None]
    u = stats.t.cdf(z / w, 4)
    base = fu.simulate_garch_t(n=n, k=2, rho=0.0, seed=args.seed)
    # impose the copula on GARCH residual ranks (approximate, for testing)
    R = base.copy()
    for j in range(2):
        srt = np.sort(base.iloc[:, j].values)
        R.iloc[:, j] = srt[(stats.rankdata(u[:, j]) - 1).astype(int)]
    R.columns = ["IBOV", "SPX"]
else:
    px = fu.get_prices(["^BVSP", "^GSPC"], start="2000-01-01")
    fx = fu.get_fred("DEXBZUS", start="2000-01-01")["DEXBZUS"]
    px["SPX_BRL"] = px["^GSPC"] * fx.reindex(px.index).ffill()
    # S&P 500 closes after B3: align US return of day t-1 with Brazil day t?
    # here we use same-day closes; Task A2 asks you to examine the alternative.
    R = fu.log_returns(px[["^BVSP", "SPX_BRL" if USE_BRL else "^GSPC"]]).dropna()
    R.columns = ["IBOV", "SPX"]

# ======================================================================
# Part A -- marginals and PITs
# ======================================================================
U_par, U_emp, fits = {}, {}, {}
for c in R.columns:
    m = arch_model(R[c], mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
    fits[c] = m
    zc = m.std_resid.dropna()
    nu = m.params["nu"]
    U_par[c] = stats.t.cdf(zc * np.sqrt(nu / (nu - 2)), nu)          # parametric PIT
    U_emp[c] = stats.rankdata(zc) / (len(zc) + 1)                    # pseudo-observations
U = pd.DataFrame(U_emp, index=R.index[-len(U_emp["IBOV"]):])
fu.save_table(pd.DataFrame({c: fits[c].params for c in R.columns}), "t7_marginals")
# KS test of uniformity of parametric PITs
ks = {c: stats.kstest(U_par[c], "uniform").pvalue for c in R.columns}
print("KS p-values of parametric PITs:", {k: round(v, 3) for k, v in ks.items()})


# ======================================================================
# Part B -- copula log-densities
# ======================================================================
def ll_gauss(p, u, v):
    rho = np.tanh(p[0])
    x, y = stats.norm.ppf(u), stats.norm.ppf(v)
    return np.sum(-0.5 * np.log(1 - rho**2)
                  - (rho**2 * (x**2 + y**2) - 2 * rho * x * y) / (2 * (1 - rho**2)))


def ll_t(p, u, v):
    rho, nu = np.tanh(p[0]), 2.01 + np.exp(p[1])
    x, y = stats.t.ppf(u, nu), stats.t.ppf(v, nu)
    lf2 = (special.gammaln((nu + 2) / 2) - special.gammaln(nu / 2) - np.log(nu * np.pi)
           - 0.5 * np.log(1 - rho**2)
           - (nu + 2) / 2 * np.log1p((x**2 - 2 * rho * x * y + y**2) / (nu * (1 - rho**2))))
    return np.sum(lf2 - stats.t.logpdf(x, nu) - stats.t.logpdf(y, nu))


def ll_clayton(p, u, v):
    th = np.exp(p[0])
    return np.sum(np.log1p(th) - (th + 1) * (np.log(u) + np.log(v))
                  - (2 + 1 / th) * np.log(u ** -th + v ** -th - 1))


def ll_gumbel(p, u, v):
    th = 1 + np.exp(p[0])
    lu, lv = -np.log(u), -np.log(v)
    A = lu**th + lv**th
    return np.sum(-A ** (1 / th) - np.log(u) - np.log(v) + (th - 1) * (np.log(lu) + np.log(lv))
                  + (2 / th - 2) * np.log(A) + np.log1p((th - 1) * A ** (-1 / th)))


def ll_sgumbel(p, u, v):
    return ll_gumbel(p, 1 - u, 1 - v)


def ll_frank(p, u, v):
    th = p[0]
    if abs(th) < 1e-6:
        return 0.0
    num = np.log(abs(th)) + np.log(abs(1 - np.exp(-th))) - th * (u + v)
    den = 2 * np.log(np.abs((1 - np.exp(-th)) - (1 - np.exp(-th * u)) * (1 - np.exp(-th * v))))
    return np.sum(num - den)


COP = {"Gaussian": (ll_gauss, [0.5]), "Student-t": (ll_t, [0.5, 1.5]),
       "Clayton": (ll_clayton, [0.0]), "Gumbel": (ll_gumbel, [-0.5]),
       "Survival Gumbel": (ll_sgumbel, [-0.5]), "Frank": (ll_frank, [3.0])}


def fit_copula(name, u, v):
    f, p0 = COP[name]
    res = optimize.minimize(lambda p: -f(p, u, v), p0, method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
    return res.x, -res.fun


def describe(name, p):
    """natural parameters and tail dependence (lower, upper)"""
    if name == "Gaussian":
        r = np.tanh(p[0]); return f"rho={r:.3f}", 0.0, 0.0
    if name == "Student-t":
        r, nu = np.tanh(p[0]), 2.01 + np.exp(p[1])
        lam = 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
        return f"rho={r:.3f}, nu={nu:.2f}", lam, lam
    if name == "Clayton":
        th = np.exp(p[0]); return f"theta={th:.3f}", 2 ** (-1 / th), 0.0
    if name == "Gumbel":
        th = 1 + np.exp(p[0]); return f"theta={th:.3f}", 0.0, 2 - 2 ** (1 / th)
    if name == "Survival Gumbel":
        th = 1 + np.exp(p[0]); return f"theta={th:.3f}", 2 - 2 ** (1 / th), 0.0
    return f"theta={p[0]:.3f}", 0.0, 0.0


u, v = U["IBOV"].values, U["SPX"].values
rows, params = {}, {}
for name in COP:
    p, ll = fit_copula(name, u, v)
    params[name] = p
    k = len(p)
    par, lo, up = describe(name, p)
    rows[name] = {"params": par, "logL": ll, "AIC": -2 * ll + 2 * k,
                  "lambda_L": lo, "lambda_U": up}
tab = pd.DataFrame(rows).T.sort_values("AIC")
fu.save_table(tab, "t7_copulas")

# empirical tail dependence C(q,q)/q for small q
emp = pd.Series({q: np.mean((u <= q) & (v <= q)) / q for q in [0.10, 0.05, 0.025, 0.01]},
                name="empirical lower")
emp_u = pd.Series({q: np.mean((u > 1 - q) & (v > 1 - q)) / q for q in [0.10, 0.05, 0.025, 0.01]},
                  name="empirical upper")
fu.save_table(pd.concat([emp, emp_u], axis=1), "t7_empirical_tail")
tau, _ = stats.kendalltau(u, v)
print(f"Kendall tau = {tau:.3f}; implied Gaussian rho = {np.sin(np.pi * tau / 2):.3f}")

# ======================================================================
# Part C -- rolling dependence
# ======================================================================
win = 250
roll = pd.Series([stats.kendalltau(u[t - win:t], v[t - win:t])[0]
                  for t in range(win, len(u), 5)],
                 index=U.index[win::5], name="Kendall tau (250d)")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(roll.index, roll.values); ax.set_title("Rolling Kendall tau, IBOV vs S&P 500")
fu.savefig(fig, "t7_rolling_tau")


# ======================================================================
# Part D -- portfolio VaR by simulation from copula-GARCH
# ======================================================================
def sample_copula(name, p, n):
    if name == "Gaussian":
        r = np.tanh(p[0])
        z = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], n)
        return stats.norm.cdf(z)
    if name == "Student-t":
        r, nu = np.tanh(p[0]), 2.01 + np.exp(p[1])
        z = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], n)
        w = np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
        return stats.t.cdf(z / w, nu)
    if name == "Clayton":                                  # Marshall-Olkin
        th = np.exp(p[0])
        g = rng.gamma(1 / th, 1, n)[:, None]
        e = rng.exponential(1, (n, 2))
        return (1 + e / g) ** (-1 / th)
    raise ValueError(name)


nsim, wts = 100_000, np.array([0.5, 0.5])
var_tab = {}
for name in ["Gaussian", "Student-t", "Clayton"]:
    us = sample_copula(name, params[name], nsim)
    sims = np.empty_like(us)
    for j, c in enumerate(R.columns):
        f = fits[c]
        nu = f.params["nu"]
        h = f.forecast(horizon=1).variance.values[-1, 0]
        zq = stats.t.ppf(us[:, j], nu) * np.sqrt((nu - 2) / nu)
        sims[:, j] = f.params["mu"] + np.sqrt(h) * zq
    port = -(sims @ wts)
    var_tab[name] = {f"VaR {p:.1%}": np.quantile(port, 1 - p) for p in [0.05, 0.01, 0.001]} | \
                    {"ES 1%": port[port >= np.quantile(port, 0.99)].mean()}
fu.save_table(pd.DataFrame(var_tab).T, "t7_portfolio_var")
print("\nDone. Output in", fu.OUT)
