"""
Tutorial 6 -- VaR and ES for an IBOVESPA portfolio: GARCH-EVT and backtesting.

Part A  Tail estimation: Hill plot, block maxima (GEV), peaks over threshold (GPD)
Part B  Rolling 1-day VaR/ES at 1% and 2.5%:
        historical simulation (HS), normal GARCH, GJR-GARCH-t,
        filtered HS (FHS), GARCH-EVT (McNeil & Frey 2000)
Part C  Backtesting: Kupiec, Christoffersen (independence and conditional
        coverage), dynamic quantile (Engle-Manganelli), ES exceedance-residual
        test (McNeil-Frey) and Basel traffic light

Data: Yahoo Finance ^BVSP (2000-today)
Usage: python tutorial6.py [--simulate]
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)

if args.simulate:
    r = fu.simulate_garch_t(n=5000, k=1, nu=5, seed=args.seed)["A1"]
else:
    px = fu.get_prices("^BVSP", start="2000-01-01")["^BVSP"]
    r = fu.log_returns(px.to_frame())["^BVSP"]
L = -r                                                # losses in %

# ======================================================================
# Part A -- tail estimation
# ======================================================================
def hill(losses: np.ndarray, k: int) -> float:
    """Hill estimator of xi = 1/alpha from the k largest losses."""
    x = np.sort(losses[losses > 0])[::-1]
    return np.mean(np.log(x[:k])) - np.log(x[k])


ks = np.arange(20, 501, 20)
hill_tab = pd.DataFrame({"xi (Hill)": [hill(L.values, k) for k in ks]}, index=ks)
hill_tab["alpha = 1/xi"] = 1 / hill_tab["xi (Hill)"]
hill_tab["se(xi)"] = hill_tab["xi (Hill)"] / np.sqrt(ks)
fu.save_table(hill_tab.iloc[::3], "t6_hill")

# block maxima: monthly maximum loss -> GEV (scipy: c = -xi)
bm = L.resample("ME").max().dropna()
c, loc, scale = stats.genextreme.fit(bm.values)
# POT: GPD for exceedances over the 95% quantile (scipy genpareto: c = xi)
u = np.quantile(L, 0.95)
exc = L[L > u] - u
xi_g, _, beta_g = stats.genpareto.fit(exc.values, floc=0)
fu.save_table(pd.DataFrame({"xi": [-c, xi_g], "scale": [scale, beta_g],
                            "location / threshold": [loc, u]},
                           index=["GEV (monthly maxima)", "GPD (POT, 95%)"]), "t6_evt")


def pot_var_es(losses: np.ndarray, p: float, q_u=0.90):
    """VaR/ES at tail prob. p from a GPD fitted above the q_u quantile."""
    u = np.quantile(losses, q_u)
    y = losses[losses > u] - u
    xi, _, beta = stats.genpareto.fit(y, floc=0)
    Nu, n = len(y), len(losses)
    var = u + beta / xi * (((n / Nu) * p) ** (-xi) - 1)
    es = var / (1 - xi) + (beta - xi * u) / (1 - xi)
    return var, es


# ======================================================================
# Part B -- rolling forecasts
# ======================================================================
PS = [0.01, 0.025]
W = 1000                      # estimation window
REFIT = 20                    # re-estimate every 20 days
fc = {m: {p: [] for p in PS} for m in ["HS", "N-GARCH", "t-GJR", "FHS", "GARCH-EVT"]}
es = {m: {p: [] for p in PS} for m in fc}
dates = []
for t in range(W, len(r)):
    win = r.iloc[t - W:t]
    if (t - W) % REFIT == 0:
        m_n = arch_model(win, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
        m_t = arch_model(win, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
        pn, pt = m_n.params, m_t.params
        z = (m_t.resid / m_t.conditional_volatility).values     # std. residuals
        nu = pt["nu"]
    # one-step forecasts with fixed parameters
    f_n = arch_model(win, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fix(pn)
    f_t = arch_model(win, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fix(pt)
    s_n = np.sqrt(f_n.forecast(horizon=1).variance.values[-1, 0])
    s_t = np.sqrt(f_t.forecast(horizon=1).variance.values[-1, 0])
    mu_n, mu_t = pn["mu"], pt["mu"]
    lw = -win.values
    for p in PS:
        # historical simulation
        v = np.quantile(lw, 1 - p); fc["HS"][p].append(v); es["HS"][p].append(lw[lw >= v].mean())
        # normal GARCH
        zq = stats.norm.ppf(p)
        fc["N-GARCH"][p].append(-(mu_n + s_n * zq))
        es["N-GARCH"][p].append(-mu_n + s_n * stats.norm.pdf(zq) / p)
        # GJR-GARCH with standardized t
        sc = np.sqrt((nu - 2) / nu)
        tq = stats.t.ppf(p, nu)
        fc["t-GJR"][p].append(-(mu_t + s_t * sc * tq))
        es_t = sc * stats.t.pdf(tq, nu) / p * (nu + tq**2) / (nu - 1)
        es["t-GJR"][p].append(-mu_t + s_t * es_t)
        # filtered historical simulation
        zl = -z
        qz = np.quantile(zl, 1 - p)
        fc["FHS"][p].append(-mu_t + s_t * qz)
        es["FHS"][p].append(-mu_t + s_t * zl[zl >= qz].mean())
        # GARCH-EVT: GPD on standardized losses
        vz, ez = pot_var_es(zl, p)
        fc["GARCH-EVT"][p].append(-mu_t + s_t * vz)
        es["GARCH-EVT"][p].append(-mu_t + s_t * ez)
    dates.append(r.index[t])
    if args.simulate and len(dates) >= 1500:
        break

Lout = L.loc[dates].values


# ======================================================================
# Part C -- backtests
# ======================================================================
def kupiec(hit, p):
    n, x = len(hit), hit.sum()
    pi = x / n
    lr = -2 * (x * np.log(p) + (n - x) * np.log(1 - p)
               - (x * np.log(pi + 1e-12) + (n - x) * np.log(1 - pi + 1e-12)))
    return lr, stats.chi2.sf(lr, 1)


def christoffersen(hit):
    h0, h1 = hit[:-1], hit[1:]
    n00 = np.sum((h0 == 0) & (h1 == 0)); n01 = np.sum((h0 == 0) & (h1 == 1))
    n10 = np.sum((h0 == 1) & (h1 == 0)); n11 = np.sum((h0 == 1) & (h1 == 1))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1)
    p1 = (n01 + n11) / (n00 + n01 + n10 + n11)
    def ll(p, a, b):
        return a * np.log(1 - p + 1e-12) + b * np.log(p + 1e-12)
    lr = -2 * (ll(p1, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return lr, stats.chi2.sf(lr, 1)


def dq_test(hit, var, p, lags=4):
    """Engle-Manganelli (2004) dynamic quantile test."""
    hp = hit - p
    X = np.column_stack([np.ones(len(hp) - lags)] +
                        [hp[lags - j - 1:len(hp) - j - 1] for j in range(lags)] +
                        [var[lags:]])
    y = hp[lags:]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    dq = b @ X.T @ X @ b / (p * (1 - p))
    return dq, stats.chi2.sf(dq, X.shape[1])


def es_exceedance_test(loss, var, es_f, hit):
    """McNeil & Frey (2000): exceedance residuals (L - ES)/sigma-proxy have
    mean zero; here scaled by ES - VaR, one-sided t-test (bootstrap in class)."""
    e = (loss[hit] - es_f[hit]) / (es_f[hit] - var[hit])
    if len(e) < 3:
        return np.nan, np.nan
    t = e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))
    return t, stats.t.sf(t, len(e) - 1)


rows = {}
for m in fc:
    for p in PS:
        v, e_ = np.array(fc[m][p]), np.array(es[m][p])
        hit = (Lout > v).astype(int)
        lr_uc, p_uc = kupiec(hit, p)
        lr_ind, p_ind = christoffersen(hit)
        lr_cc = lr_uc + lr_ind
        dq, p_dq = dq_test(hit, v, p)
        t_es, p_es = es_exceedance_test(Lout, v, e_, hit.astype(bool))
        last250 = hit[-250:].sum()
        zone = "green" if last250 <= 4 else ("yellow" if last250 <= 9 else "red")
        rows[(m, p)] = {"hit rate (%)": 100 * hit.mean(), "p Kupiec": p_uc,
                        "p Ind.": p_ind, "p CC": stats.chi2.sf(lr_cc, 2),
                        "p DQ": p_dq, "p ES test": p_es,
                        "Basel zone (1%)": zone if p == 0.01 else ""}
bt = pd.DataFrame(rows).T
bt.index.names = ["model", "p"]
fu.save_table(bt, "t6_backtests")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(dates, Lout, lw=0.4, c="grey", label="loss")
for m in ["HS", "t-GJR", "GARCH-EVT"]:
    ax.plot(dates, fc[m][0.01], lw=0.8, label=f"VaR 1% {m}")
ax.legend(fontsize=7); ax.set_ylabel("% loss")
fu.savefig(fig, "t6_var_paths")
print("\nDone. Output in", fu.OUT)
