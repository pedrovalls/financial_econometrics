"""
Tutorial 3 -- Do risk factors price the cross-section?

Part A  Time-series tests: CAPM and Fama-French 3-factor, GRS test
Part B  Cross-sectional tests: Fama-MacBeth with Shanken correction
Part C  Statistical factors: principal components of portfolio returns
Part D  Brazil: NEFIN factors and B3 stocks

Data
  * Ken French Data Library: '25_Portfolios_5x5', 'F-F_Research_Data_Factors'
    (downloaded automatically through pandas_datareader)
  * NEFIN-USP risk factors (https://nefin.com.br): download the daily
    factor files and save a merged CSV as Code/data/nefin_factors.csv with
    columns date, Rm_minus_Rf, SMB, HML, WML, IML, Risk_free
  * B3 stocks: Yahoo Finance (PETR4.SA, VALE3.SA, ITUB4.SA, ...)

Usage:  python tutorial3.py [--simulate]
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)
DATA = Path(__file__).resolve().parent / "data"


# ----------------------------------------------------------------------
# estimators
# ----------------------------------------------------------------------
def time_series_regressions(R: pd.DataFrame, F: pd.DataFrame):
    """OLS of each excess return on factors. Returns alphas, betas,
    residual covariance (MLE) and alpha t-stats."""
    X = sm.add_constant(F.values)
    B = np.linalg.lstsq(X, R.values, rcond=None)[0]       # (K+1) x N
    E = R.values - X @ B
    T = len(R)
    Sigma = E.T @ E / T
    XtXi = np.linalg.inv(X.T @ X)
    se_a = np.sqrt(np.diag(Sigma) * XtXi[0, 0] * T / (T - X.shape[1]))
    alpha = pd.Series(B[0], index=R.columns)
    beta = pd.DataFrame(B[1:].T, index=R.columns, columns=F.columns)
    return alpha, beta, Sigma, alpha / se_a


def grs_test(R: pd.DataFrame, F: pd.DataFrame) -> dict:
    """Gibbons, Ross and Shanken (1989) test of H0: all alphas = 0."""
    T, N = R.shape
    L = F.shape[1]
    alpha, beta, Sigma, _ = time_series_regressions(R, F)
    Sigma_u = Sigma * T / (T - L - 1)                      # unbiased
    mu_f = F.mean().values
    Omega = np.cov(F.values, rowvar=False, ddof=1).reshape(L, L)
    a = alpha.values
    quad_a = a @ np.linalg.solve(Sigma_u, a)
    sr2_f = mu_f @ np.linalg.solve(Omega, mu_f)
    grs = (T / N) * ((T - N - L) / (T - L - 1)) * quad_a / (1 + sr2_f)
    return {"GRS": grs, "p-value": stats.f.sf(grs, N, T - N - L),
            "mean |alpha|": np.abs(a).mean(), "SR2 factors": sr2_f,
            "SR2 increase": quad_a}


def fama_macbeth(R: pd.DataFrame, betas: pd.DataFrame, F: pd.DataFrame = None,
                 intercept=True) -> pd.DataFrame:
    """Second pass: period-by-period cross-sectional regressions of returns
    on (full-sample) betas. Reports FM and Shanken-corrected t-stats."""
    X = betas.values
    if intercept:
        X = np.column_stack([np.ones(len(X)), X])
    lam = np.array([np.linalg.lstsq(X, R.iloc[t].values, rcond=None)[0]
                    for t in range(len(R))])
    T = len(R)
    lam_bar = lam.mean(0)
    V_fm = np.cov(lam, rowvar=False, ddof=1).reshape(len(lam_bar), -1) / T
    names = (["const"] if intercept else []) + list(betas.columns)
    out = pd.DataFrame({"lambda": lam_bar, "t FM": lam_bar / np.sqrt(np.diag(V_fm))},
                       index=names)
    if F is not None:   # Shanken (1992) errors-in-variables correction
        Sf = np.cov(F.values, rowvar=False, ddof=1).reshape(F.shape[1], -1)
        lf = lam_bar[1:] if intercept else lam_bar
        c = 1 + lf @ np.linalg.solve(Sf, lf)
        add = np.zeros_like(V_fm)
        k0 = 1 if intercept else 0
        add[k0:, k0:] = Sf / T
        V_sh = c * V_fm + add
        out["t Shanken"] = lam_bar / np.sqrt(np.diag(V_sh))
    return out


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
if args.simulate:
    T, N = 720, 25
    idx = pd.period_range("1965-01", periods=T, freq="M").to_timestamp("M")
    mu = np.array([0.6, 0.2, 0.3]) / 100
    sd = np.array([4.5, 3.0, 3.0]) / 100
    F = pd.DataFrame(rng.normal(mu, sd, size=(T, 3)), index=idx,
                     columns=["Mkt-RF", "SMB", "HML"])
    size = np.repeat(np.linspace(1.0, -0.2, 5), 5)
    value = np.tile(np.linspace(-0.4, 0.8, 5), 5)
    B = np.column_stack([rng.normal(1.0, 0.1, N), size, value])
    alpha_true = np.zeros(N); alpha_true[0] = -0.004             # "small growth"
    E = rng.normal(0, 0.015, size=(T, N))
    R = pd.DataFrame(alpha_true + F.values @ B.T + E, index=idx,
                     columns=[f"P{i//5+1}{i%5+1}" for i in range(N)])
    RF = pd.Series(0.003, index=idx)
else:
    ff = fu.get_french("F-F_Research_Data_Factors", start="1963-07-01")
    P = fu.get_french("25_Portfolios_5x5", start="1963-07-01")
    ff, P = ff.align(P, join="inner", axis=0)
    F = ff[["Mkt-RF", "SMB", "HML"]]
    RF = ff["RF"]
    R = P.sub(RF, axis=0)

# ======================================================================
# Part A -- time-series tests
# ======================================================================
rows = {}
for name, cols in {"CAPM": ["Mkt-RF"], "FF3": ["Mkt-RF", "SMB", "HML"]}.items():
    rows[name] = grs_test(R, F[cols])
    a, b, _, ta = time_series_regressions(R, F[cols])
    fu.save_table(pd.DataFrame({"alpha (%/m)": 100 * a, "t(alpha)": ta}),
                  f"t3_alphas_{name}")
fu.save_table(pd.DataFrame(rows).T, "t3_grs")

# ======================================================================
# Part B -- Fama-MacBeth
# ======================================================================
for name, cols in {"CAPM": ["Mkt-RF"], "FF3": ["Mkt-RF", "SMB", "HML"]}.items():
    _, b, _, _ = time_series_regressions(R, F[cols])
    fm = fama_macbeth(R, b, F[cols])
    fm["factor mean"] = [np.nan] + list(F[cols].mean().values)
    fu.save_table(fm, f"t3_famamacbeth_{name}")
    # cross-sectional fit: average returns vs. fitted
    lam = fm["lambda"].values
    fitted = lam[0] + b.values @ lam[1:]
    r2 = 1 - np.var(R.mean().values - fitted) / np.var(R.mean().values)
    print(f"{name}: cross-sectional R2 = {r2:.3f}")

# ======================================================================
# Part C -- principal components
# ======================================================================
Z = (R - R.mean()) / R.std()
eigval, eigvec = np.linalg.eigh(np.corrcoef(Z.values, rowvar=False))
order = np.argsort(eigval)[::-1]
eigval, eigvec = eigval[order], eigvec[:, order]
share = pd.Series(eigval / eigval.sum(), index=[f"PC{i+1}" for i in range(len(eigval))])
fu.save_table(share.head(6).to_frame("variance share"), "t3_pca_share")
PCs = pd.DataFrame(Z.values @ eigvec[:, :3], index=R.index, columns=["PC1", "PC2", "PC3"])
corr = pd.concat([PCs, F], axis=1).corr().loc[["PC1", "PC2", "PC3"], F.columns]
fu.save_table(corr, "t3_pca_vs_ff")

# ======================================================================
# Part D -- Brazil (NEFIN)
# ======================================================================
nefin_file = DATA / "nefin_factors.csv"
tickers = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA",
           "WEGE3.SA", "B3SA3.SA", "BBAS3.SA", "RENT3.SA", "SUZB3.SA"]
if args.simulate or not nefin_file.exists():
    if not args.simulate:
        print(f"\n[Part D] {nefin_file} not found -- using simulated data.")
    T = 3000
    idx = pd.bdate_range("2012-01-02", periods=T)
    nf = pd.DataFrame(rng.normal([0.03, 0.0, 0.02, 0.04, 0.0],
                                 [1.5, 0.7, 0.7, 0.9, 0.7], (T, 5)) / 100,
                      index=idx, columns=["Rm_minus_Rf", "SMB", "HML", "WML", "IML"])
    Bd = rng.normal([1, 0, 0, 0, 0], [0.25, 0.4, 0.4, 0.2, 0.3], (10, 5))
    Rd = pd.DataFrame(nf.values @ Bd.T + rng.normal(0, 0.015, (T, 10)),
                      index=idx, columns=tickers)
else:
    nf = pd.read_csv(nefin_file, parse_dates=["date"], index_col="date")
    px = fu.get_prices(tickers, start=str(nf.index[0].date()))
    Rd = px.pct_change().sub(nf["Risk_free"], axis=0)
    nf, Rd = nf.align(Rd.dropna(), join="inner", axis=0)
    # monthly compounding to reduce microstructure noise
    nf = (1 + nf).resample("ME").prod() - 1
    Rd = (1 + Rd).resample("ME").prod() - 1
fac = ["Rm_minus_Rf", "SMB", "HML", "WML", "IML"]
rows = {"CAPM": grs_test(Rd, nf[["Rm_minus_Rf"]]), "5-factor": grs_test(Rd, nf[fac])}
fu.save_table(pd.DataFrame(rows).T, "t3_grs_brazil")
_, bd, _, _ = time_series_regressions(Rd, nf[fac])
fu.save_table(bd, "t3_betas_brazil")
print("\nDone. Output in", fu.OUT)
