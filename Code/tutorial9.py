"""
Tutorial 9 -- Can machine learning beat the historical mean?

Part A  Time series: monthly equity premium with the Goyal-Welch predictors.
        OLS kitchen sink, forecast combination, ridge/lasso/elastic net,
        PCR, PLS, random forest, gradient boosting. R2_OS, Clark-West, CER.
Part B  Cross-section: panel of stocks and characteristics (Gu, Kelly & Xiu 2020
        design): OLS-3, elastic net, PCR, random forest, gradient boosting and a
        neural network; pooled R2_OS, long-short decile portfolios,
        permutation importance.

Data
  * Code/data/PredictorData.xlsx (Goyal-Welch, sheet "Monthly"), as in Tutorial 1
  * Code/data/panel.csv with columns id, date, ret (excess return in month t+1,
    aligned with characteristics known at the end of month t) and characteristic
    columns. Build it from Open Source Asset Pricing signals (Chen & Zimmermann)
    merged with CRSP returns (WRDS), or from Economatica for B3 stocks.

Usage: python tutorial9.py [--simulate]
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fe_utils as fu

args = fu.parse_args(__doc__)
rng = np.random.default_rng(args.seed)
DATA = Path(__file__).resolve().parent / "data"

# ======================================================================
# Part A -- equity premium
# ======================================================================
gw_file = DATA / "PredictorData.xlsx"
if args.simulate or not gw_file.exists():
    if not args.simulate:
        print(f"[Part A] {gw_file} not found -- simulated data.")
    T, K = 840, 14
    Xp = np.zeros((T, K))
    for t in range(1, T):
        Xp[t] = 0.95 * Xp[t - 1] + rng.standard_normal(K) * np.sqrt(1 - 0.95**2)
    beta = np.zeros(K); beta[:2] = [0.004, -0.003]
    y = 0.005 + Xp @ beta + 0.042 * rng.standard_normal(T)
    idx = pd.period_range("1950-01", periods=T, freq="M").to_timestamp("M")
    A = pd.DataFrame(Xp, index=idx, columns=[f"x{i}" for i in range(K)])
    A["ep"] = np.r_[y[1:], np.nan]
    A = A.dropna()
    rf_m = pd.Series(0.003, index=A.index)
else:
    raw = pd.read_excel(gw_file, sheet_name="Monthly")
    raw.index = pd.to_datetime(raw["yyyymm"].astype(str), format="%Y%m")
    raw = raw.loc["1927":].apply(pd.to_numeric, errors="coerce")
    d = pd.DataFrame(index=raw.index)
    d["dp"] = np.log(raw["D12"]) - np.log(raw["Index"])
    d["dy"] = np.log(raw["D12"]) - np.log(raw["Index"].shift())
    d["ep_ratio"] = np.log(raw["E12"]) - np.log(raw["Index"])
    d["de"] = np.log(raw["D12"]) - np.log(raw["E12"])
    d["svar"] = raw["svar"]; d["bm"] = raw["b/m"]; d["ntis"] = raw["ntis"]
    d["tbl"] = raw["tbl"]; d["lty"] = raw["lty"]; d["ltr"] = raw["ltr"]
    d["tms"] = raw["lty"] - raw["tbl"]; d["dfy"] = raw["BAA"] - raw["AAA"]
    d["dfr"] = raw["corpr"] - raw["ltr"]; d["infl"] = raw["infl"].shift()   # publication lag
    eq = np.log(raw["Index"] + raw["D12"] / 12) - np.log(raw["Index"].shift()) - np.log(1 + raw["Rfree"])
    d["ep"] = eq.shift(-1)                                                  # predict t+1
    A = d.dropna()
    rf_m = raw["Rfree"].reindex(A.index)

Xcols = [c for c in A.columns if c != "ep"]
X, y = A[Xcols].values, A["ep"].values
T = len(y)
t0 = int(0.5 * T) if args.simulate else int(np.where(A.index >= "1965-01-01")[0][0])
tscv = TimeSeriesSplit(n_splits=5)

models = {
    "OLS (kitchen sink)": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))),
    "Lasso": lambda: make_pipeline(StandardScaler(), LassoCV(cv=tscv, alphas=np.logspace(-6, -1, 30), max_iter=5000)),
    "Elastic net": lambda: make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[.1, .5, .9], cv=tscv,
                                                                      alphas=np.logspace(-6, -1, 30), max_iter=5000)),
    "PCR (3)": lambda: make_pipeline(StandardScaler(), PCA(3), LinearRegression()),
    "PLS (1)": lambda: make_pipeline(StandardScaler(), PLSRegression(1)),
    "Random forest": lambda: RandomForestRegressor(300, max_depth=3, min_samples_leaf=20,
                                                   max_features=0.33, random_state=0, n_jobs=-1),
    "Boosting": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.02,
                                                  subsample=0.7, random_state=0),
}
REFIT = 12                                         # re-estimate once a year
fc = {m: np.full(T, np.nan) for m in list(models) + ["Combination", "Hist. mean"]}
fitted = {}
for t in range(t0, T):
    if (t - t0) % REFIT == 0:
        for m, mk in models.items():
            fitted[m] = mk().fit(X[:t], y[:t])
        # univariate regressions for the mean-combination forecast (Rapach et al. 2010)
        uni = [np.linalg.lstsq(np.column_stack([np.ones(t), X[:t, j]]), y[:t], rcond=None)[0]
               for j in range(X.shape[1])]
    for m in models:
        fc[m][t] = float(np.ravel(fitted[m].predict(X[t:t + 1]))[0])
    fc["Combination"][t] = np.mean([b[0] + b[1] * X[t, j] for j, b in enumerate(uni)])
    fc["Hist. mean"][t] = y[:t].mean()

yy = y[t0:]
bench = fc["Hist. mean"][t0:]
rows = {}
gamma = 3.0
var_roll = pd.Series(y).rolling(60).var().shift(1).values[t0:]
rf = rf_m.values[t0:]
for m, f in fc.items():
    f = f[t0:]
    e_m, e_h = yy - f, yy - bench
    r2 = 1 - np.sum(e_m**2) / np.sum(e_h**2)
    adj = e_h**2 - (e_m**2 - (bench - f) ** 2)
    cw = sm.OLS(adj, np.ones_like(adj)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    w = np.clip(f / (gamma * var_roll), 0, 1.5)                  # mean-variance weight
    rp = rf + w * (np.exp(yy) - 1)                               # simple portfolio return
    cer = 12 * (rp.mean() - 0.5 * gamma * rp.var())
    rows[m] = {"R2_OS (%)": 100 * r2, "CW t": cw.tvalues[0] if m != "Hist. mean" else np.nan,
               "CER (% p.a.)": 100 * cer}
tabA = pd.DataFrame(rows)
tabA = tabA.T
tabA["CER gain vs mean"] = tabA["CER (% p.a.)"] - tabA.loc["Hist. mean", "CER (% p.a.)"]
fu.save_table(tabA, "t9_equity_premium")

# ======================================================================
# Part B -- cross-section of stock returns
# ======================================================================
pf = DATA / "panel.csv"
if args.simulate or not pf.exists():
    if not args.simulate:
        print(f"[Part B] {pf} not found -- simulated panel.")
    N, Tm, P = 400, 216, 20
    rows_ = []
    C = rng.standard_normal((N, P))
    for t in range(Tm):
        C = 0.9 * C + np.sqrt(1 - 0.81) * rng.standard_normal((N, P))
        Cr = (stats.rankdata(C, axis=0) / (N + 1) - 0.5) * 2        # ranks in [-1, 1]
        g = 0.006 * Cr[:, 0] + 0.004 * Cr[:, 1] * Cr[:, 2] + 0.005 * np.sign(Cr[:, 3]) \
            - 0.004 * Cr[:, 4] ** 2
        f = 0.045 * rng.standard_normal()
        ret = g + rng.normal(1, 0.3, N) * f + 0.11 * rng.standard_normal(N)
        rows_.append(pd.DataFrame(np.column_stack([np.arange(N), np.full(N, t), ret, Cr]),
                                  columns=["id", "t", "ret"] + [f"c{j}" for j in range(P)]))
    panel = pd.concat(rows_)
    dates = pd.period_range("2000-01", periods=Tm, freq="M").to_timestamp("M")
    panel["date"] = dates[panel["t"].astype(int)]
    panel = panel.drop(columns="t")
else:
    panel = pd.read_csv(pf, parse_dates=["date"])
    char = [c for c in panel.columns if c not in ("id", "date", "ret")]
    # cross-sectional rank transformation to [-1, 1], missing -> 0 (GKX 2020)
    panel[char] = panel.groupby("date")[char].transform(
        lambda s: (s.rank(pct=True) - 0.5) * 2).fillna(0)

char = [c for c in panel.columns if c not in ("id", "date", "ret")]
months = np.sort(panel["date"].unique())
n_train0 = int(0.5 * len(months))
n_val = 24
mB = {
    "OLS-3": None,
    "Elastic net": lambda: ElasticNetCV(l1_ratio=[.1, .5, .9], alphas=np.logspace(-6, -1, 20), cv=3, max_iter=3000),
    "PCR (5)": lambda: make_pipeline(PCA(5), LinearRegression()),
    "Random forest": lambda: RandomForestRegressor(200, max_depth=4, min_samples_leaf=50,
                                                   max_features=0.33, random_state=0, n_jobs=-1),
    "Boosting": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                  subsample=0.5, random_state=0),
    "NN (32-16)": lambda: MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3, max_iter=200,
                                       early_stopping=True, random_state=0),
}
preds = {m: [] for m in mB}
truth, dts = [], []
for k in range(n_train0, len(months), 12):                    # refit yearly, expanding
    tr = panel[panel["date"] < months[k]]
    te = panel[(panel["date"] >= months[k]) & (panel["date"] < months[min(k + 12, len(months) - 1)])] \
        if k + 12 < len(months) else panel[panel["date"] >= months[k]]
    Xtr, ytr, Xte = tr[char].values, tr["ret"].values, te[char].values
    for m, mk in mB.items():
        if m == "OLS-3":
            mod = LinearRegression().fit(Xtr[:, :3], ytr); p = mod.predict(Xte[:, :3])
        else:
            mod = mk().fit(Xtr, ytr); p = mod.predict(Xte)
            if m == "Random forest" and k == n_train0:
                imp = permutation_importance(mod, Xte, te["ret"].values, n_repeats=3,
                                             random_state=0, n_jobs=-1)
                fu.save_table(pd.Series(imp.importances_mean, index=char)
                              .sort_values(ascending=False).head(10).to_frame("perm. importance"),
                              "t9_importance_rf")
        preds[m].append(p)
    truth.append(te["ret"].values); dts.append(te["date"].values)
truth = np.concatenate(truth); dts = np.concatenate(dts)
resB = {}
for m in mB:
    p = np.concatenate(preds[m])
    r2 = 1 - np.sum((truth - p) ** 2) / np.sum(truth ** 2)          # GKX: no demeaning
    df = pd.DataFrame({"date": dts, "p": p, "r": truth})
    df["dec"] = df.groupby("date")["p"].transform(lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    ls = df[df.dec == 9].groupby("date")["r"].mean() - df[df.dec == 0].groupby("date")["r"].mean()
    resB[m] = {"R2_OS pooled (%)": 100 * r2, "L/S mean (%/m)": 100 * ls.mean(),
               "L/S Sharpe (ann.)": np.sqrt(12) * ls.mean() / ls.std()}
fu.save_table(pd.DataFrame(resB).T, "t9_cross_section")
print("\nDone. Output in", fu.OUT)
