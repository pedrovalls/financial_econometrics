# ======================================================================
# Tutorial 8 -- Modelling and forecasting the yield curve.
#
# Part A  PCA of yields
# Part B  Diebold-Li two-step DNS; recursive forecasts vs. random walk
# Part C  DNS in state-space form, ML via the Kalman filter (own code)
# Part D  Nelson-Siegel-Svensson fits to the ANBIMA pre-fixed curve
#
# Data: FRED DGS3MO ... DGS30 (end of month);
#       Code/data/anbima_ettj.csv (date, vertices in business days, % p.a.)
# Usage: Rscript tutorial8.R [--simulate]
# (KFAS / dlm offer production Kalman filters; here it is written out.)
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages(library(xts))

SER <- c("DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30")
TAU <- c(3, 6, 12, 24, 36, 60, 84, 120, 240, 360)
ns_load <- function(tau, lam) { x <- lam * tau; s <- (1 - exp(-x)) / x; cbind(1, s, s - exp(-x)) }

if (SIMULATE) {
  Tn <- 420; A <- diag(c(.99, .96, .90)); mu <- c(5, -1.5, 0)
  f <- matrix(0, Tn, 3); f[1, ] <- mu
  for (t in 2:Tn) f[t, ] <- mu + A %*% (f[t - 1, ] - mu) + rnorm(3, 0, c(.25, .35, .6))
  Y <- f %*% t(ns_load(TAU, 0.0609)) + matrix(rnorm(Tn * 10, 0, .06), Tn)
  colnames(Y) <- SER
} else {
  Yx <- na.omit(apply.monthly(get_fred(SER, from = "1985-01-01"), function(x) last(na.locf(x))))
  Y <- coredata(Yx)
}

# ---- Part A ---------------------------------------------------------------------
pc <- prcomp(Y)
save_table(data.frame(`cum. share` = cumsum(pc$sdev^2)[1:4] / sum(pc$sdev^2), row.names = paste0("PC1..", 1:4),
                      check.names = FALSE), "t8_pca_share")
save_table(as.data.frame(pc$rotation[, 1:3]), "t8_pca_loadings")

# ---- Part B: Diebold-Li -----------------------------------------------------------
LAM <- 0.0609; X <- ns_load(TAU, LAM)
B <- t(solve(crossprod(X), t(X) %*% t(Y))); colnames(B) <- c("level", "slope", "curvature")
save_table(data.frame(`in-sample RMSE (pp)` = sqrt(colMeans((Y - B %*% t(X))^2)), row.names = SER,
                      check.names = FALSE), "t8_ns_fit")
save_table(data.frame(corr = c(cor(B[, 1], rowMeans(Y[, c(1, 4, 8)])), cor(B[, 2], Y[, 1] - Y[, 8]),
                               cor(B[, 3], 2 * Y[, 4] - Y[, 1] - Y[, 8])),
                      row.names = c("level vs avg(3m,2y,10y)", "slope vs 3m-10y", "curv vs 2*2y-3m-10y")),
           "t8_factor_proxies")
H <- c(1, 6, 12); start <- floor(0.6 * nrow(Y))
err <- list()
for (t in start:(nrow(Y) - max(H))) for (h in H) {
  bh <- sapply(1:3, function(j) { x <- B[1:t, j]; g <- qr.solve(cbind(1, x[1:(t - h)]), x[(h + 1):t])
    g[1] + g[2] * x[t] })
  err[[paste("DNS", h)]] <- rbind(err[[paste("DNS", h)]], Y[t + h, ] - drop(X %*% bh))
  err[[paste("RW", h)]] <- rbind(err[[paste("RW", h)]], Y[t + h, ] - Y[t, ])
}
save_table(as.data.frame(sapply(err, function(e) sqrt(colMeans(e^2)))), "t8_forecast_rmse")

# ---- Part C: Kalman filter ----------------------------------------------------------
kf_loglik <- function(th, Y, tau) {
  lam <- exp(th[1]); A <- matrix(th[2:10], 3, 3, byrow = TRUE); mu <- th[11:13]
  Lc <- matrix(0, 3, 3); Lc[lower.tri(Lc, diag = TRUE)] <- th[14:19]; Q <- Lc %*% t(Lc)
  Hm <- diag(exp(th[20:length(th)])); Z <- ns_load(tau, lam)
  if (max(Mod(eigen(A, only.values = TRUE)$values)) >= 0.999) return(-1e10)
  a <- mu; P <- matrix(solve(diag(9) - kronecker(A, A), as.vector(Q)), 3)       # stationary init
  ll <- 0; states <- matrix(NA, nrow(Y), 3)
  for (t in seq_len(nrow(Y))) {
    a <- mu + A %*% (a - mu); P <- A %*% P %*% t(A) + Q                          # predict
    v <- Y[t, ] - Z %*% a; Fm <- Z %*% P %*% t(Z) + Hm
    Fi <- solve(Fm); K <- P %*% t(Z) %*% Fi
    ll <- ll - 0.5 * (length(v) * log(2 * pi) + determinant(Fm)$modulus + t(v) %*% Fi %*% v)
    a <- a + K %*% v; P <- (diag(3) - K %*% Z) %*% P                               # update
    states[t, ] <- a
  }
  attr(ll, "states") <- states; ll
}
ar1 <- lapply(1:3, function(j) lm(B[-1, j] ~ B[-nrow(B), j]))
Lc0 <- t(chol(cov(sapply(ar1, resid))))
th0 <- c(log(LAM), as.vector(t(diag(sapply(ar1, function(m) coef(m)[2])))), colMeans(B),
         Lc0[lower.tri(Lc0, diag = TRUE)], log(pmax(colMeans((Y - B %*% t(X))^2), 1e-4)))
o <- optim(th0, function(th) -as.numeric(kf_loglik(th, Y, TAU)), method = "BFGS",
           control = list(maxit = 300))
cat(sprintf("DNS Kalman: log-lik = %.1f, lambda = %.4f (two-step fixed: %.4f)\n", -o$value, exp(o$par[1]), LAM))
Ahat <- matrix(o$par[2:10], 3, 3, byrow = TRUE)
save_table(data.frame(Ahat, row.names = c("L", "S", "C")) |> setNames(c("L(-1)", "S(-1)", "C(-1)")),
           "t8_dns_transition")
st <- attr(kf_loglik(o$par, Y, TAU), "states")
cat("corr(filtered, two-step factors):", round(diag(cor(st, B)), 3), "\n")

# ---- Part D: Brazil, NSS ---------------------------------------------------------------
nss <- function(tau, p) { x1 <- tau / p[5]; x2 <- tau / p[6]; s1 <- (1 - exp(-x1)) / x1; s2 <- (1 - exp(-x2)) / x2
  p[1] + p[2] * s1 + p[3] * (s1 - exp(-x1)) + p[4] * (s2 - exp(-x2)) }
f_an <- file.path(DATA_DIR, "anbima_ettj.csv")
if (SIMULATE || !file.exists(f_an)) {
  if (!SIMULATE) message("[Part D] ", f_an, " not found -- simulated curves.")
  vert <- c(21, 42, 63, 126, 252, 504, 756, 1008, 1260, 1512, 2520)
  an <- t(sapply(1:60, function(i) nss(vert / 252, c(11.5, 2 + rnorm(1, 0, .5), -1, 1, .8, 4)) + rnorm(11, 0, .03)))
} else {
  raw <- read.csv(f_an, check.names = FALSE); vert <- as.numeric(names(raw)[-1]); an <- as.matrix(raw[, -1])
}
tau_y <- vert / 252
fitp <- t(apply(an, 1, function(y) {
  o <- optim(c(y[length(y)], y[1] - y[length(y)], 0, 0, 1, 5), function(p) sum((y - nss(tau_y, p))^2),
             method = "L-BFGS-B", lower = c(0, -20, -30, -30, .05, .05), upper = c(30, 20, 30, 30, 10, 20))
  c(o$par, sqrt(o$value / length(y)))
}))
colnames(fitp) <- c("b0", "b1", "b2", "b3", "l1", "l2", "RMSE")
save_table(as.data.frame(apply(fitp, 2, function(x) c(mean = mean(x), sd = sd(x), min = min(x), max = max(x)))),
           "t8_nss_brazil")
cat("\nDone. Output in", OUT_DIR, "\n")
