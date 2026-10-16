"""
fe_utils.py -- shared helpers for the tutorials of
Financial Econometrics for Business Research (FGV EAESP)
Prof. Pedro Valls Pereira

Every tutorial script can run in two modes:
  * real data  (default): downloads public data (Yahoo Finance, FRED,
    Ken French Data Library, ...). Requires internet access.
  * --simulate          : generates synthetic data with realistic features
    so that the full pipeline can be checked offline (classroom / CI).

Dependencies: numpy, pandas, scipy, statsmodels, arch, scikit-learn,
matplotlib, yfinance, pandas_datareader
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)


# ----------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------
def parse_args(description: str = "") -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--simulate", action="store_true",
                   help="use synthetic data instead of downloading")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


# ----------------------------------------------------------------------
# downloads
# ----------------------------------------------------------------------
def get_prices(tickers, start="2005-01-01", end=None) -> pd.DataFrame:
    """Adjusted close prices from Yahoo Finance (one column per ticker)."""
    import yfinance as yf
    if isinstance(tickers, str):
        tickers = [tickers]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True,
                     progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    return px.dropna(how="all")


def get_fred(series, start="1990-01-01") -> pd.DataFrame:
    """Series from FRED (St. Louis Fed) via pandas_datareader."""
    from pandas_datareader import data as pdr
    return pdr.DataReader(series, "fred", start)


def get_french(name: str, start="1963-07-01") -> pd.DataFrame:
    """Table 0 of a Ken French Data Library file, in decimals.
    e.g. 'F-F_Research_Data_Factors', '25_Portfolios_5x5'."""
    from pandas_datareader import data as pdr
    d = pdr.DataReader(name, "famafrench", start=start)[0] / 100.0
    d.index = d.index.to_timestamp(how="end").normalize() \
        if hasattr(d.index, "to_timestamp") else d.index
    return d


def get_bcb_sgs(code: int, start="01/01/2000") -> pd.Series:
    """Series from the Central Bank of Brazil SGS system.
    e.g. 11 = Selic (daily, % p.d.), 432 = Selic target (% p.a.),
         433 = IPCA monthly (%)."""
    url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
           f"?formato=csv&dataInicial={start}")
    s = pd.read_csv(url, sep=";", decimal=",")
    s["data"] = pd.to_datetime(s["data"], dayfirst=True)
    return s.set_index("data")["valor"].rename(f"sgs{code}")


# ----------------------------------------------------------------------
# simulators (offline mode)
# ----------------------------------------------------------------------
def simulate_garch_t(n=5000, k=1, omega=0.03, alpha=0.04, beta=0.90,
                     gamma=0.08, nu=6.0, rho=0.5, mu=0.03, seed=0,
                     start="2005-01-03") -> pd.DataFrame:
    """k daily return series (in %) from GJR-GARCH(1,1) with Student-t
    shocks and constant correlation rho. Returns a DataFrame of returns."""
    rng = np.random.default_rng(seed)
    R = np.full((k, k), rho) + (1 - rho) * np.eye(k)
    L = np.linalg.cholesky(R)
    z = rng.standard_t(nu, size=(n + 500, k)) / np.sqrt(nu / (nu - 2))
    z = z @ L.T
    h = np.full(k, omega / (1 - alpha - beta - gamma / 2))
    r = np.empty((n + 500, k))
    for t in range(n + 500):
        e = np.sqrt(h) * z[t]
        r[t] = mu + e
        h = omega + (alpha + gamma * (e < 0)) * e**2 + beta * h
    idx = pd.bdate_range(start, periods=n)
    cols = [f"A{i+1}" for i in range(k)]
    return pd.DataFrame(r[500:], index=idx, columns=cols)


def returns_to_prices(r: pd.DataFrame, p0=100.0, log=True) -> pd.DataFrame:
    """Turn returns in % into price levels."""
    if log:
        return p0 * np.exp(r.cumsum() / 100)
    return p0 * (1 + r / 100).cumprod()


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def log_returns(px: pd.DataFrame, scale=100.0) -> pd.DataFrame:
    return scale * np.log(px).diff().dropna(how="all")


def save_table(df: pd.DataFrame, name: str, floatfmt="%.4f"):
    """Save a table to output/ as CSV and LaTeX."""
    df.to_csv(OUT / f"{name}.csv")
    with open(OUT / f"{name}.tex", "w") as f:
        f.write(df.to_latex(float_format=floatfmt.__mod__))
    print(f"\n== {name} ==")
    print(df.round(4).to_string())


def savefig(fig, name: str):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=150)
