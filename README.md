# Financial Econometrics for Business Research

FGV EAESP — São Paulo School of Business Administration  
MSc / PhD in Business Administration  
**Prof. Pedro Valls Pereira** · pedro.valls@fgv.br

Nine lectures on financial econometrics with applications to asset pricing, risk management,
corporate finance and machine learning. The course builds on *Time Series Econometrics for Business Research*
(ARMA, unit roots, VAR/VEC, univariate GARCH are assumed). Each lecture comes with Beamer slides,
article-class lecture notes, and an applied tutorial using publicly available data.

## Citation

To cite this repository, files, or associated materials, use the format shown below, adapting it as needed for the context of your work.

Valls, P. P. (2026). *Financial Econometrics for Business Research*. https://github.com/pedrovalls/financial_econometrics.

> @misc{valls2026FinancialEconometricsforBusinessResearch,  
author = {Valls, Pedro P.},  
title = {Financial Econometrics for Business Research},  
year = {2026},  
howpublished = {\url{https://github.com/pedrovalls/financial_econometrics}}  
}

## Course website

The course page is served by GitHub Pages at:  
<https://pedrovalls.github.io/financial_econometrics/>

## Prerequisites

- *Time Series Econometrics for Business Research* (or equivalent): ARMA, unit roots, VAR, GARCH.
- Probability and matrix algebra at the first-year PhD level.
- Python 3.10+ or R 4.3+ (tutorial code in `Code/` for Python and `Code/R/` for R).

## Course materials

| Lecture | Topic | Slides | Notes | Tutorial |
|---|---|---|---|---|
| 1 | Asset Returns: Stylized Facts, Predictability and Market Efficiency | [PDF](Lectures/lecture1_beamer.pdf) | [PDF](Notes/lecture1_fineco.pdf) | [PDF](Tutorials/tutorial1_fineco.pdf) |
| 2 | Event Studies | [PDF](Lectures/lecture2_beamer.pdf) | [PDF](Notes/lecture2_fineco.pdf) | [PDF](Tutorials/tutorial2_fineco.pdf) |
| 3 | Factor Models: Time-Series and Cross-Sectional Tests (GRS, Fama–MacBeth) | [PDF](Lectures/lecture3_beamer.pdf) | [PDF](Notes/lecture3_fineco.pdf) | [PDF](Tutorials/tutorial3_fineco.pdf) |
| 4 | GMM and Stochastic Discount Factor Models | [PDF](Lectures/lecture4_beamer.pdf) | [PDF](Notes/lecture4_fineco.pdf) | [PDF](Tutorials/tutorial4_fineco.pdf) |
| 5 | Multivariate Volatility: MGARCH, Realized Measures and HAR | [PDF](Lectures/lecture5_beamer.pdf) | [PDF](Notes/lecture5_fineco.pdf) | [PDF](Tutorials/tutorial5_fineco.pdf) |
| 6 | Market Risk: VaR, Expected Shortfall, EVT and Backtesting | [PDF](Lectures/lecture6_beamer.pdf) | [PDF](Notes/lecture6_fineco.pdf) | [PDF](Tutorials/tutorial6_fineco.pdf) |
| 7 | Dependence Modelling: Copulas and Tail Dependence | [PDF](Lectures/lecture7_beamer.pdf) | [PDF](Notes/lecture7_fineco.pdf) | [PDF](Tutorials/tutorial7_fineco.pdf) |
| 8 | Term Structure of Interest Rates: Nelson–Siegel and Dynamic Factor Models | [PDF](Lectures/lecture8_beamer.pdf) | [PDF](Notes/lecture8_fineco.pdf) | [PDF](Tutorials/tutorial8_fineco.pdf) |
| 9 | Machine Learning in Finance: Return Prediction and Empirical Asset Pricing | [PDF](Lectures/lecture9_beamer.pdf) | [PDF](Notes/lecture9_fineco.pdf) | [PDF](Tutorials/tutorial9_fineco.pdf) |

### Lecture contents

1. **Asset returns.** Simple vs. log returns, aggregation; stylized facts (fat tails, volatility
   clustering, leverage effect); autocorrelation and variance-ratio tests (Lo–MacKinlay);
   return predictability regressions, Stambaugh bias, out-of-sample R² (Campbell–Thompson).
2. **Event studies** (following Linton, 2019, Ch. 6). Normal-return models (market model, factor
   models); estimation and event windows; AR/CAR/CAAR; dummy-variable formulation; parametric and
   non-parametric tests (Patell, BMP, Kolari–Pynnönen, Corrado rank, generalized sign);
   event-induced variance and clustering; BHAR and calendar-time portfolios; event-study DiD designs.
3. **Factor models.** CAPM and multifactor models; time-series tests (GRS); cross-sectional
   regressions and Fama–MacBeth with Shanken correction; portfolio sorts; statistical factors (PCA).
4. **GMM and SDF.** Moment conditions, efficient GMM, HAC weighting, J-test; Euler equations and
   the consumption-based model; Hansen–Jagannathan bounds and distance.
5. **Multivariate volatility.** BEKK, CCC/DCC and their estimation; realized variance and
   covariance, microstructure noise, realized kernels; HAR and HAR-type covariance forecasts;
   evaluation with robust loss functions (QLIKE).
6. **Market risk.** Historical simulation, filtered HS, parametric VaR/ES; peaks-over-threshold
   and GPD; backtesting (Kupiec, Christoffersen, dynamic quantile, ES backtests); Basel framework.
7. **Copulas.** Sklar's theorem; elliptical and Archimedean copulas; IFM and canonical ML
   estimation; tail dependence; dynamic copulas; portfolio VaR with copula–GARCH.
8. **Term structure.** Bootstrapping and smoothing; Nelson–Siegel–Svensson; dynamic Nelson–Siegel
   in state-space form (Kalman filter); yield-curve forecasting; brief introduction to affine models.
9. **Machine learning in finance.** Prediction vs. inference; bias–variance trade-off and
   regularization (ridge, LASSO, elastic net); dimension reduction (PCA, PLS, IPCA); trees,
   random forests and boosting; neural networks; time-series cross-validation and look-ahead bias;
   forecast evaluation (out-of-sample R², Diebold–Mariano, Clark–West); economic value via
   portfolio performance; interpretability (variable importance, SHAP).

## Tutorial case studies

| # | Case Study | Area | Data Source |
|---|---|---|---|
| 1 | Is the Brazilian equity market predictable? Stylized facts, variance ratios and dividend-yield regressions | Finance · Equity | Yahoo Finance: `^BVSP`; Goyal–Welch predictor data; BCB SGS 12 (CDI) |
| 2 | Market reaction to stock splits on B3 and to COPOM decisions | Corporate Finance · Events | Yahoo Finance (B3 stocks, split events); BCB SGS 432 (Selic target) |
| 3 | Do risk factors price the cross-section? GRS, Fama–MacBeth, PCA and NEFIN factors | Asset Pricing | Ken French Data Library; NEFIN-USP risk factors; Yahoo Finance |
| 4 | Linear SDFs, HJ distance and the consumption CAPM with GMM | Asset Pricing · Macro-finance | Ken French Data Library; FRED: `PCECC96`, `PCECTPI`, `CNP16OV` |
| 5 | Forecasting the realized covariance of Brazilian blue chips (HAR vs. DCC) | Finance · Volatility | B3 intraday trades (5-minute prices, user-supplied CSV) |
| 6 | VaR and ES for the IBOVESPA: GARCH-EVT and backtesting | Risk Management | Yahoo Finance: `^BVSP` |
| 7 | Tail dependence between Brazil and the US: copula-GARCH portfolio risk | Finance · Contagion | Yahoo Finance: `^BVSP`, `^GSPC`; FRED: `DEXBZUS` |
| 8 | Modelling and forecasting the yield curve (US Treasuries and the Brazilian pre-fixed curve) | Fixed Income | FRED: `DGS3MO`–`DGS30`; ANBIMA ETTJ |
| 9 | Can machine learning beat the historical mean? Equity premium and cross-sectional return prediction | Asset Pricing · ML | Goyal–Welch predictor data; Open Source Asset Pricing (Chen–Zimmermann) + CRSP, or Economatica for B3 |

### Running the code

Every tutorial is available in **Python** (`Code/tutorialN.py`) and in **R** (`Code/R/tutorialN.R`), with the same
steps, outputs and options.

```bash
# Python
cd Code
pip install -r requirements.txt
python tutorial1.py             # downloads public data (internet required)
python tutorial1.py --simulate  # synthetic data with the same structure (offline check)

# R
cd Code/R
Rscript -e 'install.packages(c("quantmod","xts","zoo","sandwich","lmtest","readxl","glmnet","ranger","gbm","nnet","pls","evd"))'
Rscript tutorial1.R
Rscript tutorial1.R --simulate
```

In R, GARCH/DCC, copulas, GMM and the Kalman filter are written out in `Code/R/fe_utils.R` and in the scripts
(no `rugarch`, `copula` or `KFAS` dependency), so every step is visible; those packages are natural extensions.

Every script writes tables (CSV and LaTeX) and figures to `Code/output/` (Python) or `Code/R/output/` (R). Files that cannot be downloaded
automatically (Goyal–Welch `PredictorData.xlsx`, NEFIN factors, B3 intraday prices, ANBIMA ETTJ, stock panel)
go in `Code/data/`; the header of each script describes the expected format. When a file is missing the script
falls back to simulated data for that part and says so.

## Repository structure

```
<repo-name>/
├── index.html          ← course website (served by GitHub Pages)
├── README.md
├── .nojekyll           ← disables Jekyll so PDFs are served directly
├── Lectures/           ← Beamer slide PDFs (lecture1_beamer.pdf … lecture9_beamer.pdf)
├── Notes/              ← Article-class lecture notes PDFs (lecture1_fineco.pdf … )
├── Tutorials/          ← Tutorial PDFs (tutorial1_fineco.pdf … )
└── Code/               ← Python scripts (tutorial1.py … tutorial9.py, fe_utils.py), data/ and output/; R/ (tutorial1.R … tutorial9.R, fe_utils.R)
```

## Rebuilding from source

All materials were compiled from LaTeX (pdfLaTeX, TeX Live 2023). Slides use `Lectures/preamble.tex`
(Beamer, metropolis theme); notes and tutorials use `notes_preamble.tex` in their folder.

```bash
cd Lectures
for i in 1 2 3 4 5 6 7 8 9; do pdflatex lecture${i}_beamer.tex; pdflatex lecture${i}_beamer.tex; done
cd ../Notes
for i in 1 2 3 4 5 6 7 8 9; do pdflatex lecture${i}_fineco.tex; pdflatex lecture${i}_fineco.tex; done
cd ../Tutorials
for i in 1 2 3 4 5 6 7 8 9; do pdflatex tutorial${i}_fineco.tex; pdflatex tutorial${i}_fineco.tex; done
```

## Core references

- Campbell, J. Y., Lo, A. W. & MacKinlay, A. C. (1997). *The Econometrics of Financial Markets*. Princeton University Press.
- Cochrane, J. H. (2005). *Asset Pricing* (rev. ed.). Princeton University Press.
- Tsay, R. S. (2010). *Analysis of Financial Time Series* (3rd ed.). Wiley.
- McNeil, A. J., Frey, R. & Embrechts, P. (2015). *Quantitative Risk Management* (rev. ed.). Princeton University Press.
- Christoffersen, P. F. (2012). *Elements of Financial Risk Management* (2nd ed.). Academic Press.
- Hurn, S., Martin, V., Phillips, P. C. B. & Yu, J. (2020). *Financial Econometric Modeling*. Oxford University Press.
- Linton, O. (2019). *Financial Econometrics: Models and Methods*. Cambridge University Press.
- Morettin, P. A. & Valls Pereira, P. L. (2022). *Econometria Financeira: Um Curso em Séries Temporais Financeiras* (4th ed.).
- Wang, P. (2009). *Financial Econometrics* (2nd ed.). Routledge.
- Diebold, F. X. & Rudebusch, G. D. (2013). *Yield Curve Modeling and Forecasting*. Princeton University Press.
- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Kelly, B. & Xiu, D. (2023). Financial Machine Learning. *Foundations and Trends in Finance*, 13(3–4), 205–363.

## License

© Pedro Valls Pereira · FGV EAESP  
Licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)  
Course material for educational purposes only.
