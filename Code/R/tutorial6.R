# ======================================================================
# Tutorial 6 -- VaR and ES for the IBOVESPA: GARCH-EVT and backtesting.
#
# Part A  Hill plot, GEV on monthly maxima, GPD on exceedances
# Part B  Rolling 1-day VaR/ES (1%, 2.5%): HS, normal GARCH, GJR-GARCH-t,
#         filtered HS, GARCH-EVT
# Part C  Kupiec, Christoffersen, DQ, ES exceedance test, Basel traffic light
#
# Data: Yahoo Finance ^BVSP
# Usage: Rscript tutorial6.R [--simulate]
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages({ library(xts); library(evd) })

if (SIMULATE) {
  r <- simulate_garch_t(n = 5000, k = 1, nu = 5)[, 1]
} else {
  r <- na.omit(log_returns(get_prices("^BVSP", from = "2000-01-01"))[, 1])
}
L <- -as.numeric(r)                                  # losses in %

# ---- Part A: tails ------------------------------------------------------------
hill <- function(x, k) { x <- sort(x[x > 0], decreasing = TRUE); mean(log(x[1:k])) - log(x[k + 1]) }
ks <- seq(20, 500, 20); xi_h <- sapply(ks, function(k) hill(L, k))
save_table(data.frame(`xi (Hill)` = xi_h, `alpha = 1/xi` = 1 / xi_h, `se(xi)` = xi_h / sqrt(ks),
                      row.names = ks, check.names = FALSE)[seq(1, length(ks), 3), ], "t6_hill")
bm <- as.numeric(apply.monthly(xts(L, index(r)), max))
gev <- fgev(bm)                                     # evd: shape = xi
u95 <- quantile(L, 0.95)
gpd <- fpot(L, u95)                                 # evd: scale, shape
save_table(data.frame(xi = c(gev$estimate["shape"], gpd$estimate["shape"]),
                      scale = c(gev$estimate["scale"], gpd$estimate["scale"]),
                      `location / threshold` = c(gev$estimate["loc"], u95),
                      row.names = c("GEV (monthly maxima)", "GPD (POT, 95%)"), check.names = FALSE), "t6_evt")

gpd_fit <- function(y) {           # ML for GPD excesses y > 0: returns c(xi, beta)
  nll <- function(p) { xi <- p[1]; be <- exp(p[2]); z <- 1 + xi * y / be
    if (any(z <= 0)) return(1e10); length(y) * log(be) + (1 + 1 / xi) * sum(log(z)) }
  o <- optim(c(0.1, log(mean(y))), nll); c(o$par[1], exp(o$par[2]))
}
pot_var_es <- function(x, p, q_u = 0.90) {
  u <- quantile(x, q_u); y <- x[x > u] - u; g <- gpd_fit(y); xi <- g[1]; be <- g[2]
  v <- u + be / xi * (((length(x) / length(y)) * p)^(-xi) - 1)
  c(v, v / (1 - xi) + (be - xi * u) / (1 - xi))
}

# ---- Part B: rolling forecasts --------------------------------------------------
PS <- c(0.01, 0.025); W <- 1000; REFIT <- 20
meth <- c("HS", "N-GARCH", "t-GJR", "FHS", "GARCH-EVT")
VaR <- ES <- setNames(lapply(meth, function(m) matrix(NA, 0, 2)), meth)
tt <- W:(length(L) - 1); if (SIMULATE) tt <- tt[1:1500]
for (t in tt) {
  win <- -L[(t - W + 1):t]                           # returns
  if ((t - W) %% REFIT == 0) { fn <- garch_fit(win, "norm", asym = FALSE); ft <- garch_fit(win, "t", asym = TRUE) }
  sn <- garch_update(fn, win)$sigma_next; ut <- garch_update(ft, win); st <- ut$sigma_next
  mun <- fn$par["mu"]; mut <- ft$par["mu"]; nu <- ft$nu; zl <- -ut$z; lw <- -win
  rowV <- rowE <- list()
  for (p in PS) {
    v <- quantile(lw, 1 - p); rowV$HS <- c(rowV$HS, v); rowE$HS <- c(rowE$HS, mean(lw[lw >= v]))
    zq <- qnorm(p); rowV$`N-GARCH` <- c(rowV$`N-GARCH`, -(mun + sn * zq))
    rowE$`N-GARCH` <- c(rowE$`N-GARCH`, -mun + sn * dnorm(zq) / p)
    sc <- sqrt((nu - 2) / nu); tq <- qt(p, nu)
    rowV$`t-GJR` <- c(rowV$`t-GJR`, -(mut + st * sc * tq))
    rowE$`t-GJR` <- c(rowE$`t-GJR`, -mut + st * sc * dt(tq, nu) / p * (nu + tq^2) / (nu - 1))
    qz <- quantile(zl, 1 - p)
    rowV$FHS <- c(rowV$FHS, -mut + st * qz); rowE$FHS <- c(rowE$FHS, -mut + st * mean(zl[zl >= qz]))
    pe <- pot_var_es(zl, p)
    rowV$`GARCH-EVT` <- c(rowV$`GARCH-EVT`, -mut + st * pe[1]); rowE$`GARCH-EVT` <- c(rowE$`GARCH-EVT`, -mut + st * pe[2])
  }
  for (m in meth) { VaR[[m]] <- rbind(VaR[[m]], rowV[[m]]); ES[[m]] <- rbind(ES[[m]], rowE[[m]]) }
}
Lout <- L[tt + 1]

# ---- Part C: backtests ---------------------------------------------------------------
kupiec <- function(h, p) { n <- length(h); x <- sum(h); pi <- x / n
  lr <- -2 * (x * log(p) + (n - x) * log(1 - p) - (x * log(pi + 1e-12) + (n - x) * log(1 - pi + 1e-12)))
  c(lr, pchisq(lr, 1, lower.tail = FALSE)) }
christ <- function(h) { a <- h[-length(h)]; b <- h[-1]
  n00 <- sum(a == 0 & b == 0); n01 <- sum(a == 0 & b == 1); n10 <- sum(a == 1 & b == 0); n11 <- sum(a == 1 & b == 1)
  p01 <- n01 / max(n00 + n01, 1); p11 <- n11 / max(n10 + n11, 1); p1 <- (n01 + n11) / (n00 + n01 + n10 + n11)
  ll <- function(p, x0, x1) x0 * log(1 - p + 1e-12) + x1 * log(p + 1e-12)
  lr <- -2 * (ll(p1, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
  c(lr, pchisq(lr, 1, lower.tail = FALSE)) }
dq <- function(h, v, p, lags = 4) { hp <- h - p; n <- length(hp)
  X <- cbind(1, sapply(1:lags, function(j) hp[(lags - j + 1):(n - j)]), v[(lags + 1):n]); y <- hp[(lags + 1):n]
  b <- qr.solve(X, y); s <- drop(t(b) %*% crossprod(X) %*% b) / (p * (1 - p))
  pchisq(s, ncol(X), lower.tail = FALSE) }
rows <- list()
for (m in meth) for (j in 1:2) {
  p <- PS[j]; v <- VaR[[m]][, j]; e <- ES[[m]][, j]; h <- as.integer(Lout > v)
  ku <- kupiec(h, p); ch <- christ(h)
  ee <- (Lout[h == 1] - e[h == 1]) / (e[h == 1] - v[h == 1])
  tes <- if (length(ee) > 2) mean(ee) / (sd(ee) / sqrt(length(ee))) else NA
  x250 <- sum(tail(h, 250))
  rows[[paste(m, p)]] <- data.frame(`hit rate (%)` = 100 * mean(h), `p Kupiec` = ku[2], `p Ind.` = ch[2],
    `p CC` = pchisq(ku[1] + ch[1], 2, lower.tail = FALSE), `p DQ` = dq(h, v, p),
    `p ES test` = pt(tes, length(ee) - 1, lower.tail = FALSE),
    `Basel zone (1%)` = if (p == 0.01) c("green", "yellow", "red")[1 + (x250 > 4) + (x250 > 9)] else "",
    check.names = FALSE)
}
bt <- do.call(rbind, rows); save_table(bt, "t6_backtests")
savefig("t6_var_paths", { plot(Lout, type = "l", col = "grey", ylab = "% loss")
  lines(VaR$HS[, 1], col = 1); lines(VaR$`t-GJR`[, 1], col = 2); lines(VaR$`GARCH-EVT`[, 1], col = 4)
  legend("topleft", c("HS", "t-GJR", "GARCH-EVT"), col = c(1, 2, 4), lty = 1, cex = 0.7) })
cat("\nDone. Output in", OUT_DIR, "\n")
