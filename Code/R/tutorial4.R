# ======================================================================
# Tutorial 4 -- GMM and stochastic discount factor models.
#
# Part A  Linear SDF m = 1 - b'(f - E f) for FF3 on 25 portfolios:
#         first-stage and efficient GMM, J-test, HJ distance
# Part B  Consumption CAPM Euler equations: iterated GMM, J-test, HJ bound
# Part C  Linearized C-CAPM by OLS and IV (weak instruments; Hurn et al. Ch. 8)
#
# Data: Ken French Data Library; FRED PCECC96, PCECTPI, CNP16OV
# Usage: Rscript tutorial4.R [--simulate]
# (The 'gmm' package on CRAN offers the same estimators; here GMM is coded
#  explicitly so that every step is visible.)
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages(library(xts))

gmm_est <- function(moments, theta0, W = NULL, steps = 2, lags = 0, lower = -Inf, upper = Inf) {
  # moments(theta) -> T x q matrix; steps = 1, 2 or "iterate"
  q <- ncol(moments(theta0)); if (is.null(W)) W <- diag(q)
  Q <- function(th, W) { g <- colMeans(moments(th)); drop(t(g) %*% W %*% g) }
  th <- theta0; n_it <- if (identical(steps, "iterate")) 50 else steps
  for (it in seq_len(n_it)) {
    o <- if (all(is.infinite(c(lower, upper)))) optim(th, Q, W = W, method = "BFGS", control = list(maxit = 1000))
         else optim(th, Q, W = W, method = "L-BFGS-B", lower = lower, upper = upper)
    th_new <- o$par
    if (it < n_it) W <- solve(newey_west(moments(th_new), lags))
    conv <- identical(steps, "iterate") && it > 1 && max(abs(th_new - th)) < 1e-7
    th <- th_new; if (conv) break
  }
  g <- moments(th); Tn <- nrow(g); S <- newey_west(g, lags)
  D <- sapply(seq_along(th), function(k) {
    e <- replace(numeric(length(th)), k, 1e-6)
    (colMeans(moments(th + e)) - colMeans(moments(th - e))) / 2e-6 })
  A <- solve(t(D) %*% W %*% D)
  V <- A %*% t(D) %*% W %*% S %*% W %*% D %*% A / Tn
  gb <- colMeans(g); J <- Tn * drop(t(gb) %*% solve(S, gb)); dof <- q - length(th)
  list(theta = th, se = sqrt(diag(V)), J = J, dof = dof,
       pJ = if (dof > 0) pchisq(J, dof, lower.tail = FALSE) else NA)
}

# ---- data -------------------------------------------------------------------
if (SIMULATE) {
  Tn <- 600; N <- 25
  F <- sapply(1:3, function(j) rnorm(Tn, c(.6, .2, .3)[j], c(4.5, 3, 3)[j]) / 100)
  colnames(F) <- c("Mkt-RF", "SMB", "HML")
  B <- cbind(rnorm(N, 1, .1), rep(seq(1, -.2, length.out = 5), each = 5), rep(seq(-.4, .8, length.out = 5), 5))
  Z <- F %*% t(B) + matrix(rnorm(Tn * N, 0, .015), Tn); RF <- rep(0.003, Tn)
} else {
  ff <- get_french("F-F_Research_Data_Factors"); P <- get_french("25_Portfolios_5x5")
  m <- merge(ff, P, by = "date"); m <- m[m$date >= as.Date("1963-07-01"), ]
  F <- as.matrix(m[, c("Mkt-RF", "SMB", "HML")]); RF <- m$RF
  Z <- as.matrix(m[, names(P)[-1]]) - RF
}
K <- ncol(F); N <- ncol(Z); Tn <- nrow(Z)

# ---- Part A: linear SDF -------------------------------------------------------
mom_sdf <- function(th) {
  b <- th[1:K]; mu <- th[(K + 1):(2 * K)]
  m <- 1 - sweep(F, 2, mu) %*% b
  cbind(Z * drop(m), sweep(F, 2, mu))
}
W1 <- diag(N + K); diag(W1)[(N + 1):(N + K)] <- 1e4       # pin down mu
th0 <- c(rep(0, K), colMeans(F))
first <- gmm_est(mom_sdf, th0, W = W1, steps = 1)
eff <- gmm_est(mom_sdf, first$theta, W = W1, steps = 2, lags = 3)
save_table(data.frame(`b (1st)` = first$theta[1:K], se = first$se[1:K],
                      `b (eff)` = eff$theta[1:K], `se ` = eff$se[1:K],
                      `lambda=Sf b` = drop(cov(F) %*% eff$theta[1:K]), `E(f)` = colMeans(F),
                      row.names = colnames(F), check.names = FALSE), "t4_sdf_params")
cat(sprintf("J-test (efficient GMM): J=%.2f, dof=%d, p=%.4f\n", eff$J, eff$dof, eff$pJ))

Rg <- Z + 1 + RF; WHJ <- solve(crossprod(Rg) / Tn)
hj <- function(ab, Fm) { m <- ab[1] - Fm %*% ab[-1]; e <- colMeans(Rg * drop(m)) - 1; drop(t(e) %*% WHJ %*% e) }
o3 <- optim(c(1, rep(0, K)), hj, Fm = F, method = "BFGS")
o1 <- optim(c(1, 0), hj, Fm = F[, 1, drop = FALSE], method = "BFGS")
cat(sprintf("HJ distance: FF3 %.4f, CAPM %.4f\n", sqrt(o3$value), sqrt(o1$value)))

# ---- Part B: C-CAPM ------------------------------------------------------------
if (SIMULATE) {
  Tq <- 280; dc <- 0.005 + 0.005 * rnorm(Tq); rf_q <- 1.004 + 0.002 * rnorm(Tq)
  q <- data.frame(gc = 1 + dc, Rm = rf_q + 0.017 + 0.08 * rnorm(Tq) + 2 * (dc - 0.005), Rf = rf_q)
} else {
  mac <- get_fred(c("PCECC96", "PCECTPI", "CNP16OV"), from = "1959-01-01")
  pop <- apply.quarterly(na.omit(mac$CNP16OV), mean)
  cons <- na.omit(mac$PCECC96); defl <- na.omit(mac$PCECTPI)
  index(pop) <- as.yearqtr(index(pop)); index(cons) <- as.yearqtr(index(cons)); index(defl) <- as.yearqtr(index(defl))
  ffm <- get_french("F-F_Research_Data_Factors")
  ffx <- xts(ffm[, -1], ffm$date)
  Rm_n <- apply.quarterly(1 + ffx$`Mkt-RF` + ffx$RF, prod); Rf_n <- apply.quarterly(1 + ffx$RF, prod)
  index(Rm_n) <- as.yearqtr(index(Rm_n)); index(Rf_n) <- as.yearqtr(index(Rf_n))
  cpc <- cons / pop; infl <- defl / stats::lag(defl, 1)
  mm <- na.omit(merge(cpc / stats::lag(cpc, 1), Rm_n / infl, Rf_n / infl))
  q <- data.frame(gc = as.numeric(mm[, 1]), Rm = as.numeric(mm[, 2]), Rf = as.numeric(mm[, 3]))
}
n <- nrow(q)
Zi <- cbind(1, q$gc[-n], q$Rm[-n]); g1 <- q$gc[-1]; R1 <- cbind(q$Rm[-1], q$Rf[-1])
mom_cc <- function(th) {
  m <- th[1] * g1^(-th[2]); e <- m * R1 - 1
  cbind(e[, 1] * Zi, e[, 2] * Zi)
}
cc <- gmm_est(mom_cc, c(0.99, 2), steps = "iterate", lags = 4, lower = c(0.5, -10), upper = c(1.5, 150))
save_table(data.frame(estimate = cc$theta, se = cc$se, row.names = c("beta", "gamma")), "t4_ccapm")
cat(sprintf("C-CAPM J=%.2f (dof %d), p=%.3f\n", cc$J, cc$dof, cc$pJ))
Zq <- q$Rm - q$Rf; sr <- abs(mean(Zq)) / sd(Zq)
gr <- seq(0, 100, 5)
save_table(data.frame(`sigma(m)/E(m)` = sapply(gr, function(g) { m <- 0.99 * q$gc^(-g); sd(m) / mean(m) }),
                      `SR bound` = sr, row.names = gr, check.names = FALSE), "t4_hj_bound")

# ---- Part C: linearized C-CAPM, OLS vs IV ----------------------------------------
r_next <- log(q$Rm[-1]); dc_next <- log(g1)
ols <- lm(r_next ~ dc_next)
fs <- lm(dc_next ~ Zi[, -1]); dc_hat <- fitted(fs)
iv <- lm(r_next ~ dc_hat)
u <- r_next - coef(iv)[1] - coef(iv)[2] * dc_next
Xh <- cbind(1, dc_hat); V <- var(u) * solve(crossprod(Xh))
fstat <- summary(fs)$fstatistic[1]
save_table(data.frame(gamma = c(coef(ols)[2], coef(iv)[2]),
                      se = c(summary(ols)$coef[2, 2], sqrt(V[2, 2])),
                      `first-stage F` = c(NA, fstat), row.names = c("OLS", "IV"), check.names = FALSE),
           "t4_linear_ccapm")
cat("\nDone. Output in", OUT_DIR, "\n")
