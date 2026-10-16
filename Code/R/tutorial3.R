# ======================================================================
# Tutorial 3 -- Do risk factors price the cross-section?
#
# Part A  Time-series tests: CAPM and FF3, GRS test
# Part B  Fama-MacBeth with Shanken correction
# Part C  Principal components of portfolio returns
# Part D  Brazil: NEFIN factors and B3 stocks
#
# Data: Ken French Data Library (25_Portfolios_5x5, F-F_Research_Data_Factors);
#       NEFIN factors merged into Code/data/nefin_factors.csv
#       (columns date, Rm_minus_Rf, SMB, HML, WML, IML, Risk_free); Yahoo Finance
# Usage: Rscript tutorial3.R [--simulate]
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages(library(xts))

ts_regressions <- function(R, F) {
  X <- cbind(1, F); B <- solve(crossprod(X), crossprod(X, R))
  E <- R - X %*% B; Tn <- nrow(R)
  Sigma <- crossprod(E) / Tn
  se_a <- sqrt(diag(Sigma) * solve(crossprod(X))[1, 1] * Tn / (Tn - ncol(X)))
  list(alpha = B[1, ], beta = t(B[-1, , drop = FALSE]), Sigma = Sigma, t_alpha = B[1, ] / se_a)
}

grs_test <- function(R, F) {
  R <- as.matrix(R); F <- as.matrix(F); Tn <- nrow(R); N <- ncol(R); L <- ncol(F)
  ts <- ts_regressions(R, F)
  Su <- ts$Sigma * Tn / (Tn - L - 1)
  mu <- colMeans(F); Om <- cov(F)
  qa <- drop(t(ts$alpha) %*% solve(Su, ts$alpha)); sr2 <- drop(t(mu) %*% solve(Om, mu))
  grs <- (Tn / N) * ((Tn - N - L) / (Tn - L - 1)) * qa / (1 + sr2)
  c(GRS = grs, `p-value` = pf(grs, N, Tn - N - L, lower.tail = FALSE),
    `mean |alpha|` = mean(abs(ts$alpha)), `SR2 factors` = sr2, `SR2 increase` = qa)
}

fama_macbeth <- function(R, betas, F) {
  R <- as.matrix(R); X <- cbind(1, betas); Tn <- nrow(R)
  lam <- t(apply(R, 1, function(r) qr.solve(X, r)))
  lb <- colMeans(lam); V <- cov(lam) / Tn
  Sf <- cov(as.matrix(F)); lf <- lb[-1]
  cc <- 1 + drop(t(lf) %*% solve(Sf, lf))
  add <- matrix(0, length(lb), length(lb)); add[-1, -1] <- Sf / Tn
  Vs <- cc * V + add
  data.frame(lambda = lb, `t FM` = lb / sqrt(diag(V)), `t Shanken` = lb / sqrt(diag(Vs)),
             row.names = c("const", colnames(betas)), check.names = FALSE)
}

# ---- data --------------------------------------------------------------------
if (SIMULATE) {
  Tn <- 720; N <- 25
  F <- sapply(1:3, function(j) rnorm(Tn, c(0.6, 0.2, 0.3)[j], c(4.5, 3, 3)[j]) / 100)
  colnames(F) <- c("Mkt-RF", "SMB", "HML")
  B <- cbind(rnorm(N, 1, 0.1), rep(seq(1, -0.2, length.out = 5), each = 5),
             rep(seq(-0.4, 0.8, length.out = 5), 5))
  a <- rep(0, N); a[1] <- -0.004
  R <- matrix(a, Tn, N, byrow = TRUE) + F %*% t(B) + matrix(rnorm(Tn * N, 0, 0.015), Tn)
  colnames(R) <- paste0("P", rep(1:5, each = 5), rep(1:5, 5))
} else {
  ff <- get_french("F-F_Research_Data_Factors")
  P <- get_french("25_Portfolios_5x5")
  m <- merge(ff, P, by = "date"); m <- m[m$date >= as.Date("1963-07-01"), ]
  F <- as.matrix(m[, c("Mkt-RF", "SMB", "HML")])
  R <- as.matrix(m[, names(P)[-1]]) - m$RF
}

# ---- Part A -------------------------------------------------------------------
models <- list(CAPM = "Mkt-RF", FF3 = c("Mkt-RF", "SMB", "HML"))
grs <- t(sapply(models, function(cl) grs_test(R, F[, cl, drop = FALSE])))
for (nm in names(models)) {
  ts <- ts_regressions(R, F[, models[[nm]], drop = FALSE])
  save_table(data.frame(`alpha (%/m)` = 100 * ts$alpha, `t(alpha)` = ts$t_alpha, check.names = FALSE),
             paste0("t3_alphas_", nm))
}
save_table(as.data.frame(grs), "t3_grs")

# ---- Part B -------------------------------------------------------------------
for (nm in names(models)) {
  Fm <- F[, models[[nm]], drop = FALSE]
  b <- ts_regressions(R, Fm)$beta; colnames(b) <- models[[nm]]
  fm <- fama_macbeth(R, b, Fm)
  fm$`factor mean` <- c(NA, colMeans(Fm))
  save_table(fm, paste0("t3_famamacbeth_", nm))
  fitted <- fm$lambda[1] + b %*% fm$lambda[-1]
  cat(sprintf("%s: cross-sectional R2 = %.3f\n", nm, 1 - var(colMeans(R) - fitted) / var(colMeans(R))))
}

# ---- Part C -------------------------------------------------------------------
pc <- prcomp(R, scale. = TRUE)
share <- pc$sdev^2 / sum(pc$sdev^2)
save_table(data.frame(`variance share` = share[1:6], row.names = paste0("PC", 1:6), check.names = FALSE),
           "t3_pca_share")
save_table(as.data.frame(cor(pc$x[, 1:3], F)), "t3_pca_vs_ff")

# ---- Part D: Brazil --------------------------------------------------------------
nefin_file <- file.path(DATA_DIR, "nefin_factors.csv")
tickers <- c("PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA",
             "WEGE3.SA", "B3SA3.SA", "BBAS3.SA", "RENT3.SA", "SUZB3.SA")
fac <- c("Rm_minus_Rf", "SMB", "HML", "WML", "IML")
if (SIMULATE || !file.exists(nefin_file)) {
  if (!SIMULATE) message("[Part D] ", nefin_file, " not found -- simulated data.")
  Tn <- 3000
  nf <- sapply(1:5, function(j) rnorm(Tn, c(.03, 0, .02, .04, 0)[j], c(1.5, .7, .7, .9, .7)[j]) / 100)
  colnames(nf) <- fac
  Bd <- matrix(rnorm(50, rep(c(1, 0, 0, 0, 0), each = 10), rep(c(.25, .4, .4, .2, .3), each = 10)), 10)
  Rd <- nf %*% t(Bd) + matrix(rnorm(Tn * 10, 0, 0.015), Tn); colnames(Rd) <- tickers
} else {
  nfd <- read.csv(nefin_file); nfx <- xts(nfd[, -1], as.Date(nfd$date))
  px <- get_prices(tickers, from = as.character(index(nfx)[1]))
  rd <- diff(px) / stats::lag(px, 1)
  m <- na.omit(merge(nfx, rd, join = "inner"))
  # compound to monthly
  mon <- apply.monthly(m, function(x) apply(1 + x, 2, prod) - 1)
  nf <- as.matrix(mon[, fac]); Rd <- as.matrix(mon[, tickers]) - as.numeric(mon[, "Risk_free"])
}
save_table(as.data.frame(rbind(CAPM = grs_test(Rd, nf[, 1, drop = FALSE]), `5-factor` = grs_test(Rd, nf))),
           "t3_grs_brazil")
bd <- ts_regressions(Rd, nf)$beta; colnames(bd) <- fac; rownames(bd) <- tickers
save_table(as.data.frame(bd), "t3_betas_brazil")
cat("\nDone. Output in", OUT_DIR, "\n")
