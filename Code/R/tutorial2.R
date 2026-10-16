# ======================================================================
# Tutorial 2 -- Market reaction to firm events and COPOM decisions.
#
# Part A  Stock splits / bonus shares on B3: market model, AR/CAR/CAAR,
#         cross-sectional t, Patell, BMP, Kolari-Pynnonen, Corrado rank,
#         generalized sign
# Part B  COPOM decisions: dummy-variable regression (Hurn et al., Ch. 3)
# Part C  250-day buy-and-hold abnormal returns, skewness-adjusted t
#
# Data: Yahoo Finance (B3 tickers, ^BVSP, ^GSPC); quantmod::getSplits;
#       BCB SGS 432 (Selic target)
# Usage: Rscript tutorial2.R [--simulate]
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages({ library(xts); library(sandwich); library(lmtest) })
EST <- c(-250, -30); EVW <- c(-10, 10)

event_ar <- function(r, m, t0, est = EST, evw = EVW) {
  # market-model abnormal returns for one event at integer position t0
  i0 <- t0 + est[1]; i1 <- t0 + est[2]; e0 <- t0 + evw[1]; e1 <- t0 + evw[2]
  if (i0 < 1 || e1 > length(r)) return(NULL)
  y <- r[i0:i1]; x <- m[i0:i1]; ok <- is.finite(y) & is.finite(x)
  if (sum(ok) < 100) return(NULL)
  fit <- lm(y[ok] ~ x[ok]); L1 <- sum(ok); s <- sqrt(sum(resid(fit)^2) / (L1 - 2))
  xe <- m[e0:e1]
  ar <- r[e0:e1] - coef(fit)[1] - coef(fit)[2] * xe
  cfac <- 1 + 1 / L1 + (xe - mean(x[ok]))^2 / sum((x[ok] - mean(x[ok]))^2)
  taus <- evw[1]:evw[2]
  list(AR = setNames(ar, taus), s = s, c = setNames(cfac, taus), L1 = L1,
       AR_est = setNames(resid(fit), (est[1]:est[2])[ok]),
       AR_est_dates = setNames(resid(fit), as.character(dates_all[i0:i1][ok])))
}

event_tests <- function(ev, w) {
  taus <- as.character(w[1]:w[2]); L <- length(taus); N <- length(ev)
  car <- sapply(ev, function(e) sum(e$AR[taus]))
  L1 <- sapply(ev, `[[`, "L1")
  scar <- sapply(ev, function(e) sum(e$AR[taus]) / (e$s * sqrt(sum(e$c[taus]))))
  t_bmp <- mean(scar) / (sd(scar) / sqrt(N))
  # Kolari-Pynnonen: average residual correlation among events with overlapping windows
  dts <- as.Date(sapply(ev, function(e) as.character(e$date)))
  rbar <- 0; cnt <- 0
  for (i in 1:(N - 1)) for (j in (i + 1):N) {
    if (abs(as.numeric(dts[i] - dts[j])) <= 1.5 * L) {
      a <- ev[[i]]$AR_est_dates; b <- ev[[j]]$AR_est_dates
      cm <- intersect(names(a), names(b))
      if (length(cm) >= 60) rbar <- rbar + cor(a[cm], b[cm])
    }
    cnt <- cnt + 1
  }
  rbar <- rbar / cnt
  # Corrado rank test
  U <- lapply(ev, function(e) {
    all <- c(e$AR_est, e$AR); setNames(rank(all) / (length(all) + 1) - 0.5, names(all))
  })
  allt <- sort(unique(as.integer(unlist(lapply(U, names)))))
  Ubar <- sapply(as.character(allt), function(tt) mean(unlist(lapply(U, function(u) u[tt])), na.rm = TRUE))
  SU <- sqrt(mean(Ubar^2))
  p_hat <- mean(sapply(ev, function(e) mean(e$AR_est > 0)))
  c(N = N, `CAAR (%)` = 100 * mean(car),
    `t cross-sec.` = mean(car) / (sd(car) / sqrt(N)),
    `Patell Z` = sum(scar) / sqrt(sum((L1 - 2) / (L1 - 4))),
    `BMP t` = t_bmp, `avg corr` = rbar,
    `KP adj. BMP t` = t_bmp * sqrt((1 - rbar) / (1 + (N - 1) * rbar)),
    `Corrado rank z` = sum(Ubar[taus]) / (sqrt(L) * SU),
    `gen. sign z` = (sum(car > 0) - N * p_hat) / sqrt(N * p_hat * (1 - p_hat)))
}

# ---- Part A ---------------------------------------------------------------
TICKERS <- c("PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA", "WEGE3.SA",
             "B3SA3.SA", "BBAS3.SA", "RENT3.SA", "SUZB3.SA", "LREN3.SA", "RADL3.SA",
             "EQTL3.SA", "GGBR4.SA", "CSAN3.SA", "EMBR3.SA", "TOTS3.SA", "PRIO3.SA",
             "HYPE3.SA", "EGIE3.SA", "CMIG4.SA", "ITSA4.SA", "SBSP3.SA", "KLBN11.SA",
             "MGLU3.SA", "CPLE6.SA", "TAEE11.SA", "VIVT3.SA", "UGPA3.SA", "MULT3.SA")
if (SIMULATE) {
  n <- 4000; k <- 30
  S <- simulate_garch_t(n = n, k = k + 1, rho = 0.35) / 100
  mkt <- as.numeric(S[, 1]); R <- as.matrix(S[, -1]) + 0.8 * mkt
  colnames(R) <- TICKERS; dates_all <- index(S)
  ev_list <- list()
  for (tk in TICKERS) for (t0 in sample(400:(n - 300), sample(1:2, 1))) {
    R[t0, tk] <- R[t0, tk] + 0.01; R[t0 + 1, tk] <- R[t0 + 1, tk] + 0.004
    ev_list[[length(ev_list) + 1]] <- list(tk = tk, d = dates_all[t0])
  }
} else {
  px <- get_prices(c(TICKERS, "^BVSP"), from = "2005-01-01")
  Rx <- diff(px) / stats::lag(px, 1)
  dates_all <- index(Rx)
  mkt <- as.numeric(Rx[, "^BVSP"]); R <- as.matrix(Rx[, TICKERS]); colnames(R) <- TICKERS
  ev_list <- list()
  for (tk in TICKERS) {
    sp <- tryCatch(quantmod::getSplits(tk), error = function(e) NULL)
    if (is.null(sp) || all(is.na(sp))) next
    sp <- sp[index(sp) > as.Date("2006-01-01") & sp < 1]      # < 1: more shares (split/bonus)
    for (i in seq_along(sp)) ev_list[[length(ev_list) + 1]] <- list(tk = tk, d = index(sp)[i])
  }
}
events <- list()
for (e in ev_list) {
  pos <- which(dates_all >= e$d)[1]
  if (is.na(pos)) next
  a <- event_ar(R[, e$tk], mkt, pos)
  if (!is.null(a)) { a$ticker <- e$tk; a$date <- dates_all[pos]; events[[length(events) + 1]] <- a }
}
cat("Part A:", length(events), "usable events\n")
AR <- sapply(events, `[[`, "AR")
save_table(data.frame(`AAR (%)` = 100 * rowMeans(AR), `CAAR (%)` = 100 * cumsum(rowMeans(AR)),
                      `% positive` = 100 * rowMeans(AR > 0), check.names = FALSE), "t2_aar_path")
wins <- list(c(0, 0), c(0, 1), c(-1, 1), c(-5, 5), c(-10, -2))
tab <- sapply(wins, function(w) event_tests(events, w))
colnames(tab) <- sapply(wins, function(w) sprintf("[%d,%d]", w[1], w[2]))
save_table(as.data.frame(tab), "t2_tests")
savefig("t2_caar", { plot(EVW[1]:EVW[2], 100 * cumsum(rowMeans(AR)), type = "b",
                          xlab = "event day", ylab = "CAAR (%)"); abline(v = 0, lty = 2); abline(h = 0) }, 7, 3.5)

# ---- Part B: COPOM ---------------------------------------------------------
if (SIMULATE) {
  selic <- rep(10, length(mkt))
  for (t0 in seq(100, length(selic), 30)) selic[t0:length(selic)] <- selic[t0:length(selic)] +
      sample(c(-0.5, -0.25, 0.25, 0.5, 0, 0), 1)
  world <- rnorm(length(mkt)) / 100; rb <- mkt + 0.5 * world
} else {
  s432 <- get_bcb_sgs(432, "01/01/2005")
  selic <- as.numeric(na.locf(merge(xts(order.by = dates_all), s432, join = "left")))
  spx <- get_prices("^GSPC", from = "2005-01-01"); spr <- diff(log(spx))
  world <- as.numeric(stats::lag(merge(xts(order.by = dates_all), spr, join = "left"), 1))
  rb <- mkt
}
chg <- c(NA, diff(selic))
d <- data.frame(r = 100 * rb, world = 100 * world, hike = as.numeric(chg > 0), cut = as.numeric(chg < 0))
sh <- function(x, k) if (k > 0) c(x[-(1:k)], rep(0, k)) else c(rep(0, -k), x[1:(length(x) + k)])
d$hike_m1 <- sh(d$hike, 1); d$hike_p1 <- sh(d$hike, -1)
d$cut_m1 <- sh(d$cut, 1); d$cut_p1 <- sh(d$cut, -1)
d <- na.omit(d)
fit <- lm(r ~ world + hike_m1 + hike + hike_p1 + cut_m1 + cut + cut_p1, data = d)
V <- vcovHC(fit, type = "HC1")
ct <- coeftest(fit, vcov = V)
save_table(data.frame(coef = ct[, 1], `t (HC1)` = ct[, 3], check.names = FALSE), "t2_copom")
Rm <- matrix(0, 3, length(coef(fit))); Rm[cbind(1:3, match(c("hike_m1", "hike", "hike_p1"), names(coef(fit))))] <- 1
b <- Rm %*% coef(fit); W <- t(b) %*% solve(Rm %*% V %*% t(Rm)) %*% b
cat(sprintf("Joint test hike dummies: Wald=%.2f, p=%.3f\n", W, pchisq(W, 3, lower.tail = FALSE)))

# ---- Part C: BHAR -----------------------------------------------------------
bh <- unlist(lapply(events, function(e) {
  pos <- which(dates_all == e$date)
  if (pos + 250 > nrow(R)) return(NULL)
  ri <- R[(pos + 1):(pos + 250), e$ticker]; rm <- mkt[(pos + 1):(pos + 250)]
  ri[!is.finite(ri)] <- 0; rm[!is.finite(rm)] <- 0
  prod(1 + ri) - prod(1 + rm)
}))
nb <- length(bh); S <- mean(bh) / sd(bh)
g <- mean((bh - mean(bh))^3) / mean((bh - mean(bh))^2)^1.5
save_table(data.frame(value = c(N = nb, `mean BHAR (%)` = 100 * mean(bh), `median BHAR (%)` = 100 * median(bh),
                                t = sqrt(nb) * S,
                                `skew-adj. t` = sqrt(nb) * (S + g * S^2 / 3 + g / (6 * nb)))), "t2_bhar")
cat("\nDone. Output in", OUT_DIR, "\n")
