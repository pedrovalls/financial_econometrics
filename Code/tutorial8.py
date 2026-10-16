"""
Tutorial 8 -- Modelling and forecasting the yield curve.

Part A  Principal components of yields: level, slope, curvature
Part B  Diebold-Li two-step dynamic Nelson-Siegel; forecasts vs. random walk
Part C  Dynamic Nelson-Siegel in state-space form estimated by the Kalman filter
Part D  Brazil: Nelson-Siegel-Svensson fits to the ANBIMA DI/pre curve

Data
  * US Treasury constant-maturity yields (FRED): DGS3MO, DGS6MO, DGS1, DGS2,
    DGS3, DGS5, DGS7, DGS10, DGS20, DGS30 (end-of-month)
  * ANBIMA ETTJ (zero-coupon pre-fixed curve, daily): download from
    anbima.com.br (Curvas de juros > ETTJ) and save as Code/data/anbima_ettj.csv
    with columns date, then one column per vertex in business days (21, 42, 63, 126,
    252, 504, 756, 1008, 1260, 1512, 2520 ...), rates in % p.a.

Usage: python tutorial8.py [--simulate]
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize
from statsmodels.tsa.statespace.mlemodel import MLEModel

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)
DATA = Path(__file__).resolve().parent / "data"

SER = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]
TAU = np.array([3, 6, 12, 24, 36, 60, 84, 120, 240, 360], float)       # months


def ns_loadings(tau, lam):
    x = lam * tau
    s = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(tau), s, s - np.exp(-x)])


# ======================================================================
# data
# ======================================================================
if args.simulate:
    T = 420
    idx = pd.period_range("1990-01", periods=T, freq="M").to_timestamp("M")
    A = np.diag([0.99, 0.96, 0.90]); mu = np.array([5.0, -1.5, 0.0])
    f = np.zeros((T, 3)); f[0] = mu
    for t in range(1, T):
        f[t] = mu + A @ (f[t - 1] - mu) + rng.normal(0, [0.25, 0.35, 0.6])
    Y = f @ ns_loadings(TAU, 0.0609).T + rng.normal(0, 0.06, (T, len(TAU)))
    Y = pd.DataFrame(Y, index=idx, columns=SER)
else:
    Y = fu.get_fred(SER, start="1985-01-01").resample("ME").last().dropna()

# ======================================================================
# Part A -- PCA
# ======================================================================
Yc = Y - Y.mean()
ev, V = np.linalg.eigh(np.cov(Yc.values, rowvar=False))
ev, V = ev[::-1], V[:, ::-1]
share = pd.Series(np.cumsum(ev) / ev.sum(), index=[f"PC1..{i+1}" for i in range(len(ev))])
fu.save_table(share.head(4).to_frame("cum. share"), "t8_pca_share")
fu.save_table(pd.DataFrame(V[:, :3], index=SER, columns=["PC1", "PC2", "PC3"]), "t8_pca_loadings")

# ======================================================================
# Part B -- Diebold-Li (2006) two-step
# ======================================================================
LAM = 0.0609                                         # maximizes curvature at 30 months
X = ns_loadings(TAU, LAM)
B = pd.DataFrame(np.linalg.lstsq(X, Y.values.T, rcond=None)[0].T, index=Y.index,
                 columns=["level", "slope", "curvature"])
fit_rmse = np.sqrt(((Y.values - B.values @ X.T) ** 2).mean(0))
fu.save_table(pd.Series(fit_rmse, index=SER).to_frame("in-sample RMSE (pp)"), "t8_ns_fit")
corr = pd.DataFrame({"level vs (y3m+y2y+y10y)/3": [B["level"].corr(Y[["DGS3MO", "DGS2", "DGS10"]].mean(1))],
                     "slope vs y3m-y10y": [B["slope"].corr(Y["DGS3MO"] - Y["DGS10"])],
                     "curv vs 2y2-y3m-y10y": [B["curvature"].corr(2 * Y["DGS2"] - Y["DGS3MO"] - Y["DGS10"])]})
fu.save_table(corr.T.rename(columns={0: "corr"}), "t8_factor_proxies")

# recursive forecasts at h = 1, 6, 12 months: AR(1) on each factor vs random walk
H = [1, 6, 12]
start = int(len(Y) * 0.6)
err = {(m, h): [] for m in ["DNS-AR1", "RW"] for h in H}
for t in range(start, len(Y) - max(H)):
    Bt = B.iloc[:t + 1]
    fc = {}
    for h in H:
        bh = []
        for c in Bt.columns:                         # direct AR(1): b_{t+h} on b_t
            yv, xv = Bt[c].values[h:], Bt[c].values[:-h]
            g = np.linalg.lstsq(np.column_stack([np.ones_like(xv), xv]), yv, rcond=None)[0]
            bh.append(g[0] + g[1] * Bt[c].values[-1])
        err[("DNS-AR1", h)].append(Y.iloc[t + h].values - X @ np.array(bh))
        err[("RW", h)].append(Y.iloc[t + h].values - Y.iloc[t].values)
rm = {k: np.sqrt(np.mean(np.array(v) ** 2, axis=0)) for k, v in err.items()}
tab = pd.DataFrame(rm, index=SER)
fu.save_table(tab, "t8_forecast_rmse")


# ======================================================================
# Part C -- DNS state space (Diebold, Rudebusch & Aruoba 2006)
# ======================================================================
class DNS(MLEModel):
    """y_t = Lambda(lam) f_t + e_t,  f_t - mu = A (f_{t-1} - mu) + eta_t."""

    def __init__(self, endog, tau):
        super().__init__(endog, k_states=3, initialization="stationary")
        self.tau = tau
        self.N = endog.shape[1]
        self["selection"] = np.eye(3)

    @property
    def param_names(self):
        return (["log_lam"] + [f"A{i}{j}" for i in range(3) for j in range(3)] +
                ["mu0", "mu1", "mu2"] + [f"L{i}{j}" for i in range(3) for j in range(i + 1)] +
                [f"log_h{k}" for k in range(self.N)])

    def update(self, params, **kw):
        params = super().update(params, **kw)
        lam = np.exp(params[0])
        A = params[1:10].reshape(3, 3)
        mu = params[10:13]
        L = np.zeros((3, 3)); L[np.tril_indices(3)] = params[13:19]
        h = np.exp(params[19:])
        Lam = ns_loadings(self.tau, lam)
        self["design"] = Lam
        self["obs_cov"] = np.diag(h)
        self["transition"] = A
        self["state_intercept"] = (np.eye(3) - A) @ mu
        self["state_cov"] = L @ L.T


ar = [sm.OLS(B[c].values[1:], sm.add_constant(B[c].values[:-1])).fit() for c in B.columns]
A0 = np.diag([a.params[1] for a in ar]).ravel()
mu0 = B.mean().values
L0 = np.linalg.cholesky(np.cov(np.column_stack([a.resid for a in ar]), rowvar=False))[np.tril_indices(3)]
h0 = np.log(np.maximum(fit_rmse ** 2, 1e-4))
start_params = np.r_[np.log(LAM), A0, mu0, L0, h0]
mod = DNS(Y.values, TAU)
res = mod.fit(start_params=start_params, method="lbfgs", maxiter=500, disp=False)
print(f"DNS Kalman: log-lik = {res.llf:.1f}, lambda = {np.exp(res.params[0]):.4f} "
      f"(two-step fixed: {LAM})")
A_hat = res.params[1:10].reshape(3, 3)
fu.save_table(pd.DataFrame(A_hat, index=["L", "S", "C"], columns=["L(-1)", "S(-1)", "C(-1)"]),
              "t8_dns_transition")
sm_states = pd.DataFrame(res.smoothed_state.T, index=Y.index, columns=["level", "slope", "curvature"])
print("corr(smoothed, two-step factors):",
      np.round([sm_states[c].corr(B[c]) for c in B.columns], 3))

# ======================================================================
# Part D -- Brazil: NSS on the ANBIMA curve
# ======================================================================
def nss(tau, b0, b1, b2, b3, l1, l2):
    x1, x2 = tau / l1, tau / l2
    s1 = (1 - np.exp(-x1)) / x1
    s2 = (1 - np.exp(-x2)) / x2
    return b0 + b1 * s1 + b2 * (s1 - np.exp(-x1)) + b3 * (s2 - np.exp(-x2))


f_an = DATA / "anbima_ettj.csv"
if args.simulate or not f_an.exists():
    if not args.simulate:
        print(f"[Part D] {f_an} not found -- using simulated Brazilian curves.")
    vert = np.array([21, 42, 63, 126, 252, 504, 756, 1008, 1260, 1512, 2520], float)
    dates = pd.bdate_range("2023-01-02", periods=60, freq="5B")
    curves = np.array([nss(vert / 252, 11.5, 2.0 + rng.normal(0, .5), -1.0, 1.0, 0.8, 4.0)
                       + rng.normal(0, 0.03, len(vert)) for _ in dates])
    an = pd.DataFrame(curves, index=dates, columns=vert.astype(int))
else:
    an = pd.read_csv(f_an, parse_dates=["date"], index_col="date")
    an.columns = an.columns.astype(int)
tau_y = an.columns.values / 252
rows = {}
for d, y in an.iterrows():
    obj = lambda p: np.sum((y.values - nss(tau_y, *p)) ** 2)
    p0 = [y.values[-1], y.values[0] - y.values[-1], 0.0, 0.0, 1.0, 5.0]
    r_ = optimize.minimize(obj, p0, method="L-BFGS-B",
                           bounds=[(0, 30), (-20, 20), (-30, 30), (-30, 30), (0.05, 10), (0.05, 20)])
    rows[d] = list(r_.x) + [np.sqrt(r_.fun / len(y))]
nss_tab = pd.DataFrame(rows, index=["b0", "b1", "b2", "b3", "l1", "l2", "RMSE"]).T
fu.save_table(nss_tab.describe().loc[["mean", "std", "min", "max"]], "t8_nss_brazil")
print("\nDone. Output in", fu.OUT)
