# ======================================================================
# Tutorial 5 -- Forecasting the covariance matrix of B3 blue chips:
# realized measures + HAR vs. DCC-GARCH.
#
# Part A  RV, bipower variation, jumps, realized covariance, signature plot
# Part B  HAR-RV per asset; element-wise HAR for vech(RCov)
# Part C  DCC(1,1) by two-step QML (own implementation)
# Part D  Out-of-sample: matrix QLIKE, Diebold-Mariano, GMV portfolio volatility
#
# Data: Code/data/intraday_5min.csv (datetime, PETR4, VALE3, ITUB4, BBDC4)
# Usage: Rscript tutorial5.R [--simulate]
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages({ library(xts); library(sandwich); library(lmtest) })
TICK <- c("PETR4", "VALE3", "ITUB4", "BBDC4"); k <- length(TICK)

simulate_intraday <- function(n_days = 1500, M = 84, noise = 0.0004) {
  R <- matrix(0.5, k, k); diag(R) <- 1; L <- t(chol(R))
  days <- bizdays(as.Date("2018-01-02"), n_days)
  logv <- rep(0, k); p <- rep(0, k)
  out <- matrix(NA, n_days * M, k); tim <- vector("list", n_days)
  row <- 0
  for (d in seq_len(n_days)) {
    logv <- 0.97 * logv + 0.15 * rnorm(k)
    sd <- 0.015 * exp(logv / 2) / sqrt(M)
    for (j in 1:M) {
      p <- p + sd * drop(L %*% rnorm(k))
      if (runif(1) < 0.002) p <- p + rnorm(k, 0, 0.01) * (runif(k) < 0.5)
      row <- row + 1; out[row, ] <- exp(p + noise * rnorm(k)) * 30
    }
    tim[[d]] <- as.POSIXct(days[d]) + 36000 + 300 * (0:(M - 1))
  }
  xts(out, do.call(c, tim), dimnames = list(NULL, TICK))
}

if (SIMULATE) {
  px <- simulate_intraday()
} else {
  raw <- read.csv(file.path(DATA_DIR, "intraday_5min.csv"))
  px <- xts(as.matrix(raw[, TICK]), as.POSIXct(raw$datetime, tz = "America/Sao_Paulo"))
  px <- na.locf(px)
}
day <- as.Date(format(index(px), "%Y-%m-%d"))
lp <- log(coredata(px))

# ---- Part A ---------------------------------------------------------------------
days <- unique(day)
r5 <- lapply(days, function(d) diff(lp[day == d, , drop = FALSE]))      # no overnight
RV <- t(sapply(r5, function(x) colSums(x^2)))
BV <- t(sapply(r5, function(x) colSums(abs(x[-1, , drop = FALSE]) * abs(x[-nrow(x), , drop = FALSE]))) / (2 / pi))
JUMP <- pmax(RV - BV, 0)
RCov <- lapply(r5, crossprod)
colnames(RV) <- TICK
save_table(data.frame(`mean RV (ann. vol %)` = 100 * sqrt(252 * colMeans(RV)),
                      `jump share of RV` = colSums(JUMP) / colSums(RV), check.names = FALSE), "t5_realized")
sig <- t(sapply(c(1, 2, 3, 6, 12), function(s) {
  colMeans(t(sapply(days, function(d) {
    x <- lp[day == d, , drop = FALSE]; x <- x[seq(1, nrow(x), by = s), , drop = FALSE]
    colSums(diff(x)^2) })))
}))
rownames(sig) <- 5 * c(1, 2, 3, 6, 12); colnames(sig) <- TICK
save_table(as.data.frame(sig * 1e4), "t5_signature")

# ---- Part B: HAR ---------------------------------------------------------------
har_X <- function(x) {
  n <- length(x)
  w <- stats::filter(x, rep(1 / 5, 5), sides = 1); m <- stats::filter(x, rep(1 / 22, 22), sides = 1)
  cbind(d = c(NA, x[-n]), w = c(NA, w[-n]), m = c(NA, m[-n]))
}
har_tab <- sapply(TICK, function(tk) {
  X <- har_X(RV[, tk]); ok <- complete.cases(X)
  fit <- lm(RV[ok, tk] ~ X[ok, ])
  ct <- coeftest(fit, vcov = NeweyWest(fit, lag = 5, prewhite = FALSE))
  c(sprintf("%.4f (%.1f)", ct[, 1], ct[, 3]), sprintf("%.3f", summary(fit)$r.squared))
})
rownames(har_tab) <- c("const", "d", "w", "m", "R2")
save_table(as.data.frame(har_tab), "t5_har")

iu <- which(upper.tri(diag(k), diag = TRUE))
V <- t(sapply(RCov, function(S) S[iu]))
unvech <- function(v) { H <- matrix(0, k, k); H[iu] <- v; H + t(H) - diag(diag(H)) }
har_cov_fc <- function(pos) {
  fc <- sapply(seq_len(ncol(V)), function(j) {
    x <- V[1:pos, j]; X <- har_X(x); ok <- complete.cases(X)
    b <- qr.solve(cbind(1, X[ok, ]), x[ok])
    sum(c(1, x[pos], mean(x[(pos - 4):pos]), mean(x[(pos - 21):pos])) * b)
  })
  e <- eigen(unvech(fc), symmetric = TRUE)
  e$vectors %*% diag(pmax(e$values, 1e-10)) %*% t(e$vectors)
}

# ---- Part C: DCC -----------------------------------------------------------------
dcc_nll <- function(p, eps, Qbar) {
  a <- p[1]; b <- p[2]; if (a < 0 || b < 0 || a + b >= 0.999) return(1e10)
  Q <- Qbar; ll <- 0
  for (t in seq_len(nrow(eps))) {
    d <- 1 / sqrt(diag(Q)); Rt <- Q * outer(d, d); e <- eps[t, ]
    ll <- ll + determinant(Rt)$modulus + sum(e * solve(Rt, e)) - sum(e^2)
    Q <- (1 - a - b) * Qbar + a * tcrossprod(e) + b * Q
  }
  0.5 * ll
}
dcc_forecast <- function(eps, a, b, Qbar) {
  Q <- Qbar
  for (t in seq_len(nrow(eps))) Q <- (1 - a - b) * Qbar + a * tcrossprod(eps[t, ]) + b * Q
  d <- 1 / sqrt(diag(Q)); Q * outer(d, d)
}

# ---- Part D: out-of-sample ----------------------------------------------------------
close_px <- t(sapply(days, function(d) lp[max(which(day == d)), ]))
rd <- 100 * diff(close_px)                      # close-to-close, row i = day i+1
start <- if (nrow(rd) > 1100) 1000 else floor(0.7 * nrow(rd))
loss <- list(HAR = c(), DCC = c()); gmv <- list(HAR = c(), DCC = c(), `1/N` = c())
for (t in start:(nrow(rd) - 1)) {
  if ((t - start) %% 50 == 0) {
    fits <- lapply(1:k, function(j) garch_fit(rd[1:t, j], "norm", asym = FALSE))
    eps <- sapply(fits, `[[`, "z"); Qbar <- cov(eps)
    ab <- optim(c(0.03, 0.95), dcc_nll, eps = eps[max(1, t - 999):t, ], Qbar = Qbar)$par
  }
  up <- lapply(1:k, function(j) garch_update(fits[[j]], rd[1:t, j]))
  h <- sapply(up, `[[`, "sigma_next")
  epst <- sapply(up, `[[`, "z")
  Rf <- dcc_forecast(epst[(t - 249):t, ], ab[1], ab[2], Qbar)
  H_dcc <- outer(h, h) * Rf / 1e4
  pos <- t + 1                                   # rd row t corresponds to day t+1
  if (pos + 1 > length(RCov)) next
  H_har <- har_cov_fc(pos)
  Snext <- RCov[[pos + 1]]; rnext <- rd[t + 1, ] / 100
  for (nm in c("HAR", "DCC")) {
    H <- if (nm == "HAR") H_har else H_dcc; Hi <- solve(H)
    loss[[nm]] <- c(loss[[nm]], determinant(H)$modulus + sum(diag(Hi %*% Snext)))
    w <- Hi %*% rep(1, k) / sum(Hi); gmv[[nm]] <- c(gmv[[nm]], sum(w * rnext))
  }
  gmv$`1/N` <- c(gmv$`1/N`, mean(rnext))
}
out <- data.frame(`mean QLIKE` = c(sapply(loss, mean), NA),
                  `GMV ann. vol (%)` = sapply(gmv, function(x) 100 * sd(x) * sqrt(252)),
                  row.names = c("HAR", "DCC", "1/N"), check.names = FALSE)
out["DM t (HAR-DCC)", ] <- c(hac_mean_t(loss$HAR - loss$DCC, 5), NA)
save_table(out, "t5_oos")
cat("\nDone. Output in", OUT_DIR, "\n")
