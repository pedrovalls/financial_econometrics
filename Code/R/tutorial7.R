# ======================================================================
# Tutorial 7 -- Tail dependence between Brazil and the US: copula-GARCH.
#
# Part A  GJR-GARCH-t marginals; parametric PITs and pseudo-observations
# Part B  Canonical ML for Gaussian, t, Clayton, Gumbel, survival Gumbel,
#         Frank copulas; AIC; tail dependence; empirical C(q,q)/q
# Part C  Rolling Kendall tau
# Part D  Portfolio VaR/ES by copula-GARCH simulation
#
# Data: Yahoo Finance ^BVSP, ^GSPC; FRED DEXBZUS
# Usage: Rscript tutorial7.R [--simulate]
# (The 'copula' and 'VineCopula' packages implement these models; densities
#  are coded explicitly here.)
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages(library(xts))
USE_BRL <- FALSE           # Task B1(e): S&P 500 measured in BRL

if (SIMULATE) {
  n <- 4000
  z <- matrix(rnorm(2 * n), n) %*% chol(matrix(c(1, .6, .6, 1), 2))
  u0 <- pt(z / sqrt(rchisq(n, 4) / 4), 4)
  base <- simulate_garch_t(n = n, k = 2, rho = 0)
  R <- sapply(1:2, function(j) sort(as.numeric(base[, j]))[rank(u0[, j])])
  R <- xts(R, index(base))
} else {
  px <- get_prices(c("^BVSP", "^GSPC"), from = "2000-01-01")
  if (USE_BRL) {
    fx <- get_fred("DEXBZUS", from = "2000-01-01")
    px[, 2] <- px[, 2] * na.locf(merge(px[, 2], fx, join = "left")[, 2])
  }
  R <- na.omit(log_returns(px))
}
colnames(R) <- c("IBOV", "SPX")

# ---- Part A ------------------------------------------------------------------------
fits <- lapply(1:2, function(j) garch_fit(R[, j], "t", asym = TRUE))
Up <- sapply(fits, function(f) pt(f$z * sqrt(f$nu / (f$nu - 2)), f$nu))
U <- apply(sapply(fits, `[[`, "z"), 2, function(z) rank(z) / (length(z) + 1))
save_table(as.data.frame(sapply(fits, `[[`, "par"), row.names = names(fits[[1]]$par)) |>
             setNames(colnames(R)), "t7_marginals")
cat("KS p-values of parametric PITs:", round(apply(Up, 2, function(x) ks.test(x, "punif")$p.value), 3), "\n")

# ---- Part B: copula log-likelihoods ---------------------------------------------------
ll <- list(
  Gaussian = function(p, u, v) { r <- tanh(p[1]); x <- qnorm(u); y <- qnorm(v)
    sum(-0.5 * log(1 - r^2) - (r^2 * (x^2 + y^2) - 2 * r * x * y) / (2 * (1 - r^2))) },
  `Student-t` = function(p, u, v) { r <- tanh(p[1]); nu <- 2.01 + exp(p[2]); x <- qt(u, nu); y <- qt(v, nu)
    lf2 <- lgamma((nu + 2) / 2) - lgamma(nu / 2) - log(nu * pi) - 0.5 * log(1 - r^2) -
      (nu + 2) / 2 * log1p((x^2 - 2 * r * x * y + y^2) / (nu * (1 - r^2)))
    sum(lf2 - dt(x, nu, log = TRUE) - dt(y, nu, log = TRUE)) },
  Clayton = function(p, u, v) { th <- exp(p[1])
    sum(log1p(th) - (th + 1) * (log(u) + log(v)) - (2 + 1 / th) * log(u^-th + v^-th - 1)) },
  Gumbel = function(p, u, v) { th <- 1 + exp(p[1]); lu <- -log(u); lv <- -log(v); A <- lu^th + lv^th
    sum(-A^(1 / th) - log(u) - log(v) + (th - 1) * (log(lu) + log(lv)) + (2 / th - 2) * log(A) +
          log1p((th - 1) * A^(-1 / th))) },
  `Survival Gumbel` = function(p, u, v) ll$Gumbel(p, 1 - u, 1 - v),
  Frank = function(p, u, v) { th <- p[1]; if (abs(th) < 1e-6) return(0)
    sum(log(abs(th)) + log(abs(1 - exp(-th))) - th * (u + v) -
          2 * log(abs((1 - exp(-th)) - (1 - exp(-th * u)) * (1 - exp(-th * v))))) })
p0 <- list(Gaussian = 0.5, `Student-t` = c(0.5, 1.5), Clayton = 0, Gumbel = -0.5, `Survival Gumbel` = -0.5, Frank = 3)
describe <- function(nm, p) switch(nm,
  Gaussian = list(sprintf("rho=%.3f", tanh(p)), 0, 0),
  `Student-t` = { r <- tanh(p[1]); nu <- 2.01 + exp(p[2]); l <- 2 * pt(-sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
    list(sprintf("rho=%.3f, nu=%.2f", r, nu), l, l) },
  Clayton = { th <- exp(p); list(sprintf("theta=%.3f", th), 2^(-1 / th), 0) },
  Gumbel = { th <- 1 + exp(p); list(sprintf("theta=%.3f", th), 0, 2 - 2^(1 / th)) },
  `Survival Gumbel` = { th <- 1 + exp(p); list(sprintf("theta=%.3f", th), 2 - 2^(1 / th), 0) },
  Frank = list(sprintf("theta=%.3f", p), 0, 0))
u <- U[, 1]; v <- U[, 2]; est <- list()
tab <- do.call(rbind, lapply(names(ll), function(nm) {
  bnd <- list(Gaussian = c(-3, 3), Clayton = log(c(0.01, 30)), Gumbel = log(c(0.01, 30)),
              `Survival Gumbel` = log(c(0.01, 30)), Frank = c(-40, 40))
  o <- if (length(p0[[nm]]) == 1) optim(p0[[nm]], function(p) -ll[[nm]](p, u, v), method = "Brent",
                                        lower = bnd[[nm]][1], upper = bnd[[nm]][2])
       else optim(p0[[nm]], function(p) -ll[[nm]](p, u, v))
  est[[nm]] <<- o$par; d <- describe(nm, o$par)
  data.frame(params = d[[1]], logL = -o$value, AIC = 2 * o$value + 2 * length(o$par),
             lambda_L = d[[2]], lambda_U = d[[3]], row.names = nm)
}))
save_table(tab[order(tab$AIC), ], "t7_copulas")
qs <- c(0.10, 0.05, 0.025, 0.01)
save_table(data.frame(`empirical lower` = sapply(qs, function(q) mean(u <= q & v <= q) / q),
                      `empirical upper` = sapply(qs, function(q) mean(u > 1 - q & v > 1 - q) / q),
                      row.names = qs, check.names = FALSE), "t7_empirical_tail")
tau <- cor(u, v, method = "kendall")
cat(sprintf("Kendall tau = %.3f; implied Gaussian rho = %.3f\n", tau, sin(pi * tau / 2)))

# ---- Part C: rolling Kendall tau -------------------------------------------------------
w <- 250; pts <- seq(w, length(u), 5)
roll <- sapply(pts, function(t) cor(u[(t - w + 1):t], v[(t - w + 1):t], method = "kendall"))
savefig("t7_rolling_tau", plot(index(R)[pts], roll, type = "l", main = "Rolling Kendall tau", xlab = "", ylab = ""), 8, 3.2)

# ---- Part D: portfolio VaR -------------------------------------------------------------
rcop <- function(nm, p, n) switch(nm,
  Gaussian = pnorm(matrix(rnorm(2 * n), n) %*% chol(matrix(c(1, tanh(p), tanh(p), 1), 2))),
  `Student-t` = { r <- tanh(p[1]); nu <- 2.01 + exp(p[2])
    pt(matrix(rnorm(2 * n), n) %*% chol(matrix(c(1, r, r, 1), 2)) / sqrt(rchisq(n, nu) / nu), nu) },
  Clayton = { th <- exp(p); g <- rgamma(n, 1 / th); (1 + matrix(rexp(2 * n), n) / g)^(-1 / th) })
nsim <- 1e5
vt <- do.call(rbind, lapply(c("Gaussian", "Student-t", "Clayton"), function(nm) {
  us <- rcop(nm, est[[nm]], nsim)
  sims <- sapply(1:2, function(j) { f <- fits[[j]]
    f$par["mu"] + f$sigma_next * qt(us[, j], f$nu) * sqrt((f$nu - 2) / f$nu) })
  port <- -(sims %*% c(0.5, 0.5))
  q <- quantile(port, c(0.95, 0.99, 0.999))
  data.frame(`VaR 5%` = q[1], `VaR 1%` = q[2], `VaR 0.1%` = q[3], `ES 1%` = mean(port[port >= q[2]]),
             row.names = nm, check.names = FALSE)
}))
save_table(vt, "t7_portfolio_var")
cat("\nDone. Output in", OUT_DIR, "\n")
