# ======================================================================
# fe_utils.R -- shared helpers for the tutorials of
# Financial Econometrics for Business Research (FGV EAESP)
# Prof. Pedro Valls Pereira
#
# Every tutorial script runs in two modes:
#   Rscript tutorialN.R             real data (internet access required)
#   Rscript tutorialN.R --simulate  synthetic data, offline pipeline check
#
# Packages (all on CRAN): quantmod, xts, zoo, sandwich, lmtest, readxl,
# glmnet, ranger, gbm, nnet, pls, evd.
# GARCH, DCC, copulas and the Kalman filter are written from scratch here
# so that every step is transparent; rugarch / rmgarch / copula / KFAS are
# natural alternatives once the mechanics are understood.
# ======================================================================

suppressPackageStartupMessages({
  library(stats)
})

# ---- command line, paths ------------------------------------------------
.args <- commandArgs(trailingOnly = TRUE)
SIMULATE <- "--simulate" %in% .args
SEED <- {
  i <- grep("^--seed=", .args)
  if (length(i)) as.integer(sub("--seed=", "", .args[i])) else 2026L
}
set.seed(SEED)

script_dir <- function() {
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f))) else getwd()
}
CODE_DIR <- script_dir()
OUT_DIR <- file.path(CODE_DIR, "output")
DATA_DIR <- file.path(dirname(CODE_DIR), "data")     # Code/data (shared with Python)
dir.create(OUT_DIR, showWarnings = FALSE)

# ---- output -------------------------------------------------------------
to_latex <- function(df, file, digits = 4) {
  df <- as.data.frame(df)
  num <- vapply(df, is.numeric, logical(1))
  df[num] <- lapply(df[num], function(x) formatC(x, digits = digits, format = "f"))
  cols <- c("", names(df))
  lines <- c(paste0("\\begin{tabular}{l", strrep("r", ncol(df)), "}"), "\\toprule",
             paste(paste(cols, collapse = " & "), "\\\\"), "\\midrule",
             apply(cbind(rownames(df), df), 1, function(r) paste(paste(r, collapse = " & "), "\\\\")),
             "\\bottomrule", "\\end{tabular}")
  writeLines(gsub("_", "\\\\_", lines), file)
}

save_table <- function(df, name, digits = 4) {
  df <- as.data.frame(df)
  write.csv(df, file.path(OUT_DIR, paste0(name, ".csv")))
  to_latex(df, file.path(OUT_DIR, paste0(name, ".tex")), digits)
  cat("\n== ", name, " ==\n", sep = "")
  num <- vapply(df, is.numeric, logical(1))
  df[num] <- lapply(df[num], round, digits)
  print(df)
  invisible(df)
}

savefig <- function(name, expr, width = 9, height = 5) {
  pdf(file.path(OUT_DIR, paste0(name, ".pdf")), width = width, height = height)
  on.exit(dev.off())
  force(expr)
}

# ---- downloads ------------------------------------------------------------
get_prices <- function(tickers, from = "2005-01-01") {
  # adjusted close prices from Yahoo Finance, merged as an xts object
  out <- lapply(tickers, function(tk) {
    x <- quantmod::getSymbols(tk, src = "yahoo", from = from, auto.assign = FALSE)
    p <- quantmod::Ad(x); colnames(p) <- tk; p
  })
  do.call(xts::merge.xts, out)
}

get_fred <- function(series, from = "1990-01-01") {
  out <- lapply(series, function(s) quantmod::getSymbols(s, src = "FRED", auto.assign = FALSE))
  x <- do.call(xts::merge.xts, out)
  x[zoo::index(x) >= as.Date(from)]
}

get_french <- function(name) {
  # first (monthly, value-weighted) table of a Ken French Data Library file,
  # returned as a data.frame with column 'date' (month end) and returns in decimals
  url <- paste0("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/", name, "_CSV.zip")
  tmp <- tempfile(fileext = ".zip"); download.file(url, tmp, quiet = TRUE, mode = "wb")
  csv <- unzip(tmp, exdir = tempdir())
  L <- readLines(csv[1], warn = FALSE)
  h <- which(grepl("^\\s*,", L))[1]
  rows <- h + 1
  while (rows <= length(L) && grepl("^\\s*[0-9]{6}\\s*,", L[rows])) rows <- rows + 1
  tab <- read.csv(text = L[h:(rows - 1)], check.names = FALSE, strip.white = TRUE)
  names(tab)[1] <- "yyyymm"
  d <- as.Date(paste0(tab$yyyymm, "01"), "%Y%m%d")
  d <- seq(d[1], by = "month", length.out = length(d) + 1)[-1] - 1        # month end
  data.frame(date = d, tab[-1] / 100, check.names = FALSE)
}

get_bcb_sgs <- function(code, start = "01/01/2000") {
  url <- sprintf("https://api.bcb.gov.br/dados/serie/bcdata.sgs.%d/dados?formato=csv&dataInicial=%s",
                 code, start)
  s <- read.csv(url, sep = ";", dec = ",")
  xts::xts(s$valor, as.Date(s$data, "%d/%m/%Y"))
}

log_returns <- function(px, scale = 100) {
  r <- scale * diff(log(px)); r[-1, ]
}

# ---- simulation -----------------------------------------------------------
simulate_garch_t <- function(n = 5000, k = 1, omega = 0.03, alpha = 0.04, beta = 0.90,
                             gamma = 0.08, nu = 6, rho = 0.5, mu = 0.03,
                             start = as.Date("2005-01-03")) {
  # k daily return series (in %) from GJR-GARCH(1,1) with Student-t shocks
  R <- matrix(rho, k, k); diag(R) <- 1
  L <- t(chol(R))
  z <- matrix(rt((n + 500) * k, nu), ncol = k) / sqrt(nu / (nu - 2))
  z <- z %*% t(L)
  h <- rep(omega / (1 - alpha - beta - gamma / 2), k)
  r <- matrix(NA_real_, n + 500, k)
  for (t in seq_len(n + 500)) {
    e <- sqrt(h) * z[t, ]
    r[t, ] <- mu + e
    h <- omega + (alpha + gamma * (e < 0)) * e^2 + beta * h
  }
  dates <- bizdays(start, n)
  out <- xts::xts(r[-(1:500), , drop = FALSE], dates)
  colnames(out) <- paste0("A", seq_len(k))
  out
}

bizdays <- function(start, n) {
  d <- seq(as.Date(start), by = "day", length.out = ceiling(n * 1.5) + 10)
  d <- d[!format(d, "%u") %in% c("6", "7")]
  d[seq_len(n)]
}

# ---- GJR-GARCH(1,1) by (Q)ML ---------------------------------------------
garch_filter <- function(par, r, asym = TRUE) {
  mu <- par[1]; om <- par[2]; a <- par[3]; g <- if (asym) par[4] else 0
  b <- par[if (asym) 5 else 4]
  e <- r - mu; n <- length(r)
  h <- numeric(n); h[1] <- var(r)
  for (t in 2:n) h[t] <- om + (a + g * (e[t - 1] < 0)) * e[t - 1]^2 + b * h[t - 1]
  list(e = e, h = h,
       h_next = om + (a + g * (e[n] < 0)) * e[n]^2 + b * h[n])
}

garch_fit <- function(r, dist = c("t", "norm"), asym = TRUE) {
  # returns list(par, sigma, z (std. residuals), nu, loglik, sigma_next)
  dist <- match.arg(dist); r <- as.numeric(r)
  tr <- function(th) {                   # unconstrained -> constrained
    mu <- th[1]; om <- exp(th[2]); a <- plogis(th[3]) * 0.3
    g <- if (asym) plogis(th[4]) * 0.3 else 0
    b <- plogis(th[if (asym) 5 else 4]) * (0.999 - a - g / 2)
    nu <- if (dist == "t") 2.05 + exp(th[length(th)]) else NA
    c(mu = mu, omega = om, alpha = a, gamma = if (asym) g else NULL, beta = b,
      nu = if (dist == "t") nu else NULL)
  }
  nll <- function(th) {
    p <- tr(th); f <- garch_filter(p, r, asym)
    if (any(!is.finite(f$h)) || any(f$h <= 0)) return(1e10)
    if (dist == "norm") {
      -sum(dnorm(f$e, 0, sqrt(f$h), log = TRUE))
    } else {
      nu <- p["nu"]; s <- sqrt(f$h * (nu - 2) / nu)
      -sum(dt(f$e / s, nu, log = TRUE) - log(s))
    }
  }
  th0 <- c(mean(r), log(var(r) * 0.05), qlogis(0.05 / 0.3),
           if (asym) qlogis(0.05 / 0.3) else NULL, qlogis(0.9 / 0.95),
           if (dist == "t") log(6 - 2.05) else NULL)
  opt <- optim(th0, nll, method = "BFGS", control = list(maxit = 500))
  p <- tr(opt$par); f <- garch_filter(p, r, asym)
  list(par = p, sigma = sqrt(f$h), z = f$e / sqrt(f$h),
       nu = if (dist == "t") unname(p["nu"]) else Inf,
       loglik = -opt$value, sigma_next = sqrt(f$h_next), asym = asym, dist = dist)
}

garch_update <- function(fit, r) {
  # re-filter new data with fixed parameters; returns sigma path and next sigma
  f <- garch_filter(fit$par, as.numeric(r), fit$asym)
  list(sigma = sqrt(f$h), sigma_next = sqrt(f$h_next), z = f$e / sqrt(f$h))
}

# ---- HAC ----------------------------------------------------------------------
newey_west <- function(g, lags) {
  g <- as.matrix(g); Tn <- nrow(g)
  gc <- sweep(g, 2, colMeans(g))
  S <- crossprod(gc) / Tn
  if (lags > 0) for (l in seq_len(lags)) {
    G <- crossprod(gc[(l + 1):Tn, , drop = FALSE], gc[1:(Tn - l), , drop = FALSE]) / Tn
    S <- S + (1 - l / (lags + 1)) * (G + t(G))
  }
  S
}

hac_mean_t <- function(x, lags = 6) {
  # t-statistic of the mean of x with Newey-West standard error
  x <- as.numeric(x); mean(x) / sqrt(newey_west(matrix(x), lags)[1, 1] / length(x))
}
