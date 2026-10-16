# ======================================================================
# Tutorial 1 -- Is the Brazilian equity market predictable?
# Stylized facts, variance ratios and predictive regressions.
#
# Part A  Stylized facts of IBOVESPA daily returns
# Part B  Lo-MacKinlay variance-ratio tests (daily and weekly)
# Part C  Predictive regressions: dividend-price ratio, Stambaugh bias,
#         out-of-sample R^2 (Campbell-Thompson) and Clark-West test
#
# Data: Yahoo Finance ^BVSP; Goyal-Welch file saved as Code/data/PredictorData.xlsx
# Usage: Rscript tutorial1.R [--simulate]
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages({ library(xts); library(sandwich); library(lmtest) })

# ---- Part A -------------------------------------------------------------
if (SIMULATE) {
  r <- simulate_garch_t(n = 6000, k = 1)[, 1]
} else {
  px <- get_prices("^BVSP", from = "2000-01-01")
  r <- na.omit(log_returns(px)[, 1])
}
colnames(r) <- "IBOV"

describe <- function(x) {
  x <- as.numeric(na.omit(x)); n <- length(x); m <- mean(x); s <- sd(x)
  sk <- mean((x - m)^3) / mean((x - m)^2)^1.5
  ku <- mean((x - m)^4) / mean((x - m)^2)^2 - 3
  jb <- n * (sk^2 / 6 + ku^2 / 24)
  c(N = n, mean = m, sd = s, skew = sk, exkurt = ku, min = min(x), max = max(x),
    JB = jb, `JB p` = pchisq(jb, 2, lower.tail = FALSE))
}
rw <- apply.weekly(r, sum)      # log returns add up over time
rm_ <- apply.monthly(r, sum)
save_table(data.frame(daily = describe(r), weekly = describe(rw), monthly = describe(rm_)),
           "t1_descriptives")

lb <- sapply(list(r = r, `r^2` = r^2, `|r|` = abs(r)), function(x)
  sapply(c(5, 10, 20), function(l) {
    b <- Box.test(as.numeric(x), lag = l, type = "Ljung-Box")
    sprintf("%.2f (%.3f)", b$statistic, b$p.value)
  }))
rownames(lb) <- c(5, 10, 20)
save_table(as.data.frame(lb), "t1_ljungbox")

xr <- as.numeric(r)
lev <- sapply(0:10, function(k) cor(xr[1:(length(xr) - k)], abs(xr[(1 + k):length(xr)])))
save_table(data.frame(`corr(r_t,|r_t+k|)` = lev, row.names = 0:10, check.names = FALSE), "t1_leverage")

savefig("t1_stylized_facts", {
  par(mfrow = c(2, 2), mar = c(3, 3, 2, 1))
  plot(index(r), xr, type = "l", lwd = 0.4, main = "Daily log returns (%)", xlab = "", ylab = "")
  a1 <- acf(xr, 50, plot = FALSE)$acf[-1]; a2 <- acf(abs(xr), 50, plot = FALSE)$acf[-1]
  barplot(rbind(a1, a2), beside = TRUE, col = c("grey40", "orange"), main = "ACF of r and |r|")
  abline(h = c(-1, 1) * 1.96 / sqrt(length(xr)), lty = 2)
  z <- (xr - mean(xr)) / sd(xr); qqnorm(z, main = "Normal Q-Q"); qqline(z)
  hist(z, 120, freq = FALSE, main = "Density"); curve(dnorm(x), add = TRUE, col = "blue")
})

# ---- Part B: Lo-MacKinlay (1988) ------------------------------------------
variance_ratio <- function(x, q) {
  x <- as.numeric(x); nq <- length(x); mu <- mean(x)
  s2a <- sum((x - mu)^2) / (nq - 1)
  xq <- stats::filter(x, rep(1, q), sides = 1)[q:nq]          # overlapping q-sums
  m <- q * (nq - q + 1) * (1 - q / nq)
  vr <- sum((xq - q * mu)^2) / m / s2a
  phi <- 2 * (2 * q - 1) * (q - 1) / (3 * q * nq)
  e2 <- (x - mu)^2
  delta <- sapply(1:(q - 1), function(j) sum(e2[(j + 1):nq] * e2[1:(nq - j)]) / sum(e2)^2)
  theta <- sum((2 * (q - 1:(q - 1)) / q)^2 * delta)
  z <- (vr - 1) / sqrt(phi); zs <- (vr - 1) / sqrt(theta)
  c(VR = vr, z = z, `p(z)` = 2 * pnorm(-abs(z)), `z*` = zs, `p(z*)` = 2 * pnorm(-abs(zs)))
}
vrt <- do.call(rbind, lapply(c("daily", "weekly"), function(fq) {
  x <- if (fq == "daily") r else rw
  t(sapply(c(2, 4, 8, 16), function(q) variance_ratio(x, q)))
}))
rownames(vrt) <- paste(rep(c("daily", "weekly"), each = 4), rep(c(2, 4, 8, 16), 2))
save_table(as.data.frame(vrt), "t1_variance_ratio")

# ---- Part C: predictive regressions ----------------------------------------
gw_file <- file.path(DATA_DIR, "PredictorData.xlsx")
if (SIMULATE || !file.exists(gw_file)) {
  if (!SIMULATE) message("[Part C] ", gw_file, " not found -- simulated data.")
  Tn <- 900; b <- 0.004; rho <- 0.985; su <- 0.043; sv <- 0.045; cuv <- -0.9
  S <- matrix(c(su^2, cuv * su * sv, cuv * su * sv, sv^2), 2)
  uv <- matrix(rnorm(2 * (Tn + 1)), ncol = 2) %*% chol(S)
  x <- numeric(Tn + 1); x[1] <- -3.5
  for (t in 1:Tn) x[t + 1] <- -3.5 * (1 - rho) + rho * x[t] + uv[t + 1, 2]
  y <- 0.005 + b * (x[1:Tn] + 3.5) + uv[2:(Tn + 1), 1]
  xpred <- x[1:Tn]
} else {
  raw <- as.data.frame(readxl::read_excel(gw_file, sheet = "Monthly"))
  raw <- raw[raw$yyyymm >= 192701, ]
  num <- function(v) as.numeric(gsub(",", "", v))
  P <- num(raw$Index); D <- num(raw$D12); Rf <- num(raw$Rfree)
  ep <- log(P + D / 12) - log(c(NA, P[-length(P)])) - log(1 + Rf)
  dp <- log(D) - log(P)
  y <- ep[-1]; xpred <- dp[-length(dp)]                 # dp_t predicts r_{t+1}
  ok <- is.finite(y) & is.finite(xpred); y <- y[ok]; xpred <- xpred[ok]
}
Tn <- length(y)
ols <- lm(y ~ xpred)
nw <- coeftest(ols, vcov = NeweyWest(ols, lag = 12, prewhite = FALSE))
ar <- lm(xpred[-1] ~ xpred[-Tn]); rho_hat <- unname(coef(ar)[2])
u <- resid(ols)[-Tn]; v <- resid(ar)
gam <- cov(u, v) / var(v)
bias <- gam * (-(1 + 3 * rho_hat) / Tn)                  # Stambaugh (1999)
b_ols <- unname(coef(ols)[2])
save_table(data.frame(value = c(`beta OLS` = b_ols, `NW t-stat` = nw[2, 3],
                                R2 = summary(ols)$r.squared, `rho(dp)` = rho_hat,
                                `corr(u,v)` = cor(u, v), `Stambaugh bias` = bias,
                                `beta bias-corrected` = b_ols - bias)),
           "t1_predictive_insample")

t0 <- 240
X <- cbind(1, xpred)
fc_m <- fc_h <- rep(NA, Tn)
for (t in (t0 + 1):Tn) {
  bt <- qr.solve(X[1:(t - 1), ], y[1:(t - 1)])
  fc_m[t] <- sum(X[t, ] * bt); fc_h[t] <- mean(y[1:(t - 1)])
}
idx <- (t0 + 1):Tn
e_m <- y[idx] - fc_m[idx]; e_h <- y[idx] - fc_h[idx]
r2os <- 1 - sum(e_m^2) / sum(e_h^2)
r2os_ct <- 1 - sum((y[idx] - pmax(fc_m[idx], 0))^2) / sum(e_h^2)   # Campbell-Thompson
f_cw <- e_h^2 - (e_m^2 - (fc_h[idx] - fc_m[idx])^2)                # Clark-West
cw_t <- hac_mean_t(f_cw, 12)
save_table(data.frame(value = c(R2_OS = r2os, `R2_OS (CT restriction)` = r2os_ct,
                                `Clark-West t` = cw_t, `CW p (one-sided)` = pnorm(-cw_t))),
           "t1_predictive_oos")
savefig("t1_cum_sse", plot(cumsum(e_h^2 - e_m^2), type = "l",
                           main = "Cumulative SSE(hist. mean) - SSE(dp model)", ylab = ""), 8, 3.5)
cat("\nDone. Output in", OUT_DIR, "\n")
