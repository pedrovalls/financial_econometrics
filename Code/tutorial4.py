"""
Tutorial 4 -- GMM and stochastic discount factor models.

Part A  Linear SDF m = 1 - b'(f - E f) for FF3 on 25 size-B/M portfolios:
        first-stage (identity weights) and efficient GMM, J-test,
        Hansen-Jagannathan distance
Part B  Consumption CAPM: Euler equations with power utility,
        iterated GMM with instruments, J-test, HJ volatility bound
Part C  Weak identification: linearized C-CAPM by IV (Hurn et al. Ch. 8)

Data
  * Ken French: 'F-F_Research_Data_Factors', '25_Portfolios_5x5'
  * FRED (quarterly): PCECC96 real PCE, PCECTPI PCE price index,
                      CNP16OV civilian population (monthly -> quarterly)

Usage:  python tutorial4.py [--simulate]
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)


# ======================================================================
# generic GMM
# ======================================================================
def newey_west(g: np.ndarray, lags: int) -> np.ndarray:
    """HAC long-run covariance of the (T x q) moment contributions g."""
    T = g.shape[0]
    gc = g - g.mean(0)
    S = gc.T @ gc / T
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = gc[l:].T @ gc[:-l] / T
        S += w * (G + G.T)
    return S


def gmm(moments, theta0, W=None, steps=2, lags=0, bounds=None):
    """moments(theta) -> (T x q) array of moment contributions.
    steps = 1 (fixed W), 2 (two-step efficient), or 'iterate'."""
    q = moments(theta0).shape[1]
    W = np.eye(q) if W is None else W

    def Q(th, W):
        gbar = moments(th).mean(0)
        return gbar @ W @ gbar

    th = np.asarray(theta0, float)
    n_iter = 50 if steps == "iterate" else steps
    for it in range(n_iter):
        res = optimize.minimize(Q, th, args=(W,), method="L-BFGS-B" if bounds else "BFGS",
                                bounds=bounds)
        th_new = res.x
        if it < n_iter - 1:
            W = np.linalg.inv(newey_west(moments(th_new), lags))
        if steps == "iterate" and it > 0 and np.max(np.abs(th_new - th)) < 1e-7:
            th = th_new
            break
        th = th_new
    g = moments(th)
    T = g.shape[0]
    S = newey_west(g, lags)
    # numerical Jacobian of gbar
    eps = 1e-6
    D = np.column_stack([(moments(th + eps * e).mean(0) - moments(th - eps * e).mean(0)) / (2 * eps)
                         for e in np.eye(len(th))])
    A = np.linalg.inv(D.T @ W @ D)
    V = A @ D.T @ W @ S @ W @ D @ A / T                 # sandwich
    gbar = g.mean(0)
    J = T * gbar @ np.linalg.solve(S, gbar)
    dof = q - len(th)
    return {"theta": th, "se": np.sqrt(np.diag(V)), "J": J, "dof": dof,
            "p(J)": stats.chi2.sf(J, dof) if dof > 0 else np.nan, "W": W, "S": S}


# ======================================================================
# data
# ======================================================================
if args.simulate:
    T, N = 600, 25
    idx = pd.period_range("1970-01", periods=T, freq="M").to_timestamp("M")
    F = pd.DataFrame(rng.normal([0.6, 0.2, 0.3], [4.5, 3.0, 3.0], (T, 3)) / 100,
                     index=idx, columns=["Mkt-RF", "SMB", "HML"])
    B = np.column_stack([rng.normal(1, 0.1, N), np.repeat(np.linspace(1, -0.2, 5), 5),
                         np.tile(np.linspace(-0.4, 0.8, 5), 5)])
    Z = pd.DataFrame(F.values @ B.T + rng.normal(0, 0.015, (T, N)), index=idx)
    RF = pd.Series(0.003, index=idx)
else:
    ff = fu.get_french("F-F_Research_Data_Factors", start="1963-07-01")
    P = fu.get_french("25_Portfolios_5x5", start="1963-07-01")
    ff, P = ff.align(P, join="inner", axis=0)
    F, RF = ff[["Mkt-RF", "SMB", "HML"]], ff["RF"]
    Z = P.sub(RF, axis=0)

# ======================================================================
# Part A -- linear SDF for excess returns: E[Z (1 - b'(f - mu))] = 0
# ======================================================================
Zv, Fv = Z.values, F.values
T, N = Zv.shape
K = Fv.shape[1]


def mom_sdf(theta):
    b, mu = theta[:K], theta[K:]
    m = 1 - (Fv - mu) @ b
    return np.column_stack([Zv * m[:, None], Fv - mu])   # N + K moments


theta0 = np.r_[np.zeros(K), Fv.mean(0)]
# first stage: identity on pricing errors (prices the original assets)
W1 = np.eye(N + K); W1[N:, N:] *= 1e4                   # pin down mu exactly
first = gmm(mom_sdf, theta0, W=W1, steps=1)
eff = gmm(mom_sdf, first["theta"], W=W1, steps=2, lags=3)
Sf = np.cov(Fv, rowvar=False)
tab = pd.DataFrame({"b (1st)": first["theta"][:K], "se": first["se"][:K],
                    "b (eff)": eff["theta"][:K], "se ": eff["se"][:K],
                    "lambda=Sf b": Sf @ eff["theta"][:K], "E(f)": Fv.mean(0)},
                   index=F.columns)
fu.save_table(tab, "t4_sdf_params")
print(f"J-test (efficient GMM): J={eff['J']:.2f}, dof={eff['dof']}, p={eff['p(J)']:.4f}")

# Hansen-Jagannathan distance with gross returns R = Z + 1 + RF
Rg = Zv + 1 + RF.values[:, None]
WHJ = np.linalg.inv(Rg.T @ Rg / T)


def hj_obj(a_b):
    m = a_b[0] - Fv @ a_b[1:]
    e = (Rg * m[:, None]).mean(0) - 1
    return e @ WHJ @ e


res = optimize.minimize(hj_obj, np.r_[1.0, np.zeros(K)], method="BFGS")
print(f"HJ distance (FF3): {np.sqrt(res.fun):.4f}")
res_c = optimize.minimize(lambda ab: hj_obj(np.r_[ab[0], ab[1], 0, 0]), [1.0, 0.0])
print(f"HJ distance (CAPM): {np.sqrt(res_c.fun):.4f}")

# ======================================================================
# Part B -- Consumption CAPM (quarterly)
# ======================================================================
if args.simulate:
    Tq = 280
    dc = 0.005 + 0.005 * rng.standard_normal(Tq)
    rf_q = 1.004 + 0.002 * rng.standard_normal(Tq)
    rm_q = rf_q + 0.017 + 0.08 * rng.standard_normal(Tq) + 2.0 * (dc - 0.005)
    q = pd.DataFrame({"gc": 1 + dc, "Rm": rm_q, "Rf": rf_q})
else:
    macro = fu.get_fred(["PCECC96", "PCECTPI", "CNP16OV"], start="1959-01-01")
    pop = macro["CNP16OV"].resample("QE").mean()
    cons = macro["PCECC96"].resample("QE").last() / pop
    defl = macro["PCECTPI"].resample("QE").last()
    ffm = fu.get_french("F-F_Research_Data_Factors", start="1959-01-01")
    Rm_nom = (1 + ffm["Mkt-RF"] + ffm["RF"]).resample("QE").prod()
    Rf_nom = (1 + ffm["RF"]).resample("QE").prod()
    infl = defl / defl.shift()
    q = pd.DataFrame({"gc": cons / cons.shift(), "Rm": Rm_nom / infl,
                      "Rf": Rf_nom / infl}).dropna()

gc, Rm, Rf = q["gc"].values, q["Rm"].values, q["Rf"].values
# instruments (known at t): constant, lagged consumption growth, lagged market
Zinst = np.column_stack([np.ones(len(q) - 1), gc[:-1], Rm[:-1]])
g1, R1 = gc[1:], np.column_stack([Rm[1:], Rf[1:]])


def mom_ccapm(theta):
    beta, gamma = theta
    m = beta * g1 ** (-gamma)
    e = m[:, None] * R1 - 1                     # T x 2 pricing errors
    return np.einsum("ti,tj->tij", e, Zinst).reshape(len(g1), -1)


cc = gmm(mom_ccapm, [0.99, 2.0], steps="iterate", lags=4,
         bounds=[(0.5, 1.5), (-10, 150)])
fu.save_table(pd.DataFrame({"estimate": cc["theta"], "se": cc["se"]},
                           index=["beta", "gamma"]), "t4_ccapm")
print(f"C-CAPM J={cc['J']:.2f} (dof {cc['dof']}), p={cc['p(J)']:.3f}")

# HJ volatility bound: sigma(m)/E(m) >= |E(Z)|/sigma(Z)
Zq = Rm - Rf
sr = abs(Zq.mean()) / Zq.std()
grid = np.arange(0, 101, 5)
hj = pd.DataFrame({"gamma": grid,
                   "sigma(m)/E(m)": [np.std(0.99 * gc ** (-g)) / np.mean(0.99 * gc ** (-g))
                                     for g in grid]})
hj["SR bound"] = sr
fu.save_table(hj.set_index("gamma"), "t4_hj_bound")

# ======================================================================
# Part C -- linearized C-CAPM by OLS and IV (weak instruments)
# ======================================================================
r_next, dc_next = np.log(Rm[1:]), np.log(gc[1:])
X = sm.add_constant(dc_next)
ols = sm.OLS(r_next, X).fit()
fs = sm.OLS(dc_next, Zinst).fit()                    # first stage
dc_hat = fs.fittedvalues
iv = sm.OLS(r_next, sm.add_constant(dc_hat)).fit()
# IV standard errors using structural residuals
u = r_next - iv.params[0] - iv.params[1] * dc_next
Xh = sm.add_constant(dc_hat)
V = np.var(u, ddof=2) * np.linalg.inv(Xh.T @ Xh)
fF = fs.f_test(np.eye(3)[1:]).fvalue
fu.save_table(pd.DataFrame({"gamma": [ols.params[1], iv.params[1]],
                            "se": [ols.bse[1], np.sqrt(V[1, 1])],
                            "first-stage F": [np.nan, float(np.squeeze(fF))]},
                           index=["OLS", "IV"]), "t4_linear_ccapm")
print("\nDone. Output in", fu.OUT)
