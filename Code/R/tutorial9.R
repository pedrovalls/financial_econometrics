# ======================================================================
# Tutorial 9 -- Can machine learning beat the historical mean?
#
# Part A  Equity premium with Goyal-Welch predictors: OLS, ridge, lasso,
#         elastic net, PCR, PLS, random forest, boosting, combination;
#         R2_OS, Clark-West, CER
# Part B  Cross-section (Gu, Kelly & Xiu 2020 design): OLS-3, elastic net,
#         PCR, random forest, boosting, neural net; pooled R2_OS,
#         long-short deciles, permutation importance
#
# Data: Code/data/PredictorData.xlsx (sheet "Monthly");
#       Code/data/panel.csv (id, date, ret [= excess return of month t+1], characteristics)
# Usage: Rscript tutorial9.R [--simulate]
# ======================================================================
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "fe_utils.R"))
suppressPackageStartupMessages({ library(glmnet); library(ranger); library(gbm); library(pls); library(nnet) })

# tuning on a time-ordered validation block (last 20% of the training sample)
fit_glmnet <- function(X, y, alpha) {
  n <- nrow(X); cut <- floor(0.8 * n)
  m0 <- glmnet(X[1:cut, ], y[1:cut], alpha = alpha, standardize = TRUE)
  mse <- colMeans((y[(cut + 1):n] - predict(m0, X[(cut + 1):n, ]))^2)
  lam <- m0$lambda[which.min(mse)]
  m <- glmnet(X, y, alpha = alpha, standardize = TRUE)
  function(Xn) as.numeric(predict(m, Xn, s = lam))
}
fit_pcr <- function(X, y, k) {
  mu <- colMeans(X); s <- apply(X, 2, sd); pc <- prcomp(scale(X, mu, s))
  F <- pc$x[, 1:k, drop = FALSE]; b <- coef(lm(y ~ F))
  function(Xn) as.numeric(cbind(1, scale(Xn, mu, s) %*% pc$rotation[, 1:k, drop = FALSE]) %*% b)
}
fit_pls <- function(X, y, k) {
  d <- data.frame(y = y, X = I(X)); m <- plsr(y ~ X, ncomp = k, data = d, scale = TRUE)
  function(Xn) as.numeric(predict(m, newdata = data.frame(X = I(Xn)), ncomp = k))
}
fit_rf <- function(X, y, depth = 3, leaf = 20) {
  m <- ranger(x = X, y = y, num.trees = 200, max.depth = depth, min.node.size = leaf,
              mtry = max(1, floor(ncol(X) / 3)), seed = 1, num.threads = 2)
  function(Xn) predict(m, Xn)$predictions
}
fit_gbm <- function(X, y, n = 200, depth = 2, shrink = 0.02) {
  d <- data.frame(y = y, X); m <- gbm(y ~ ., data = d, distribution = "gaussian", n.trees = n,
                                      interaction.depth = depth, shrinkage = shrink, bag.fraction = 0.7, verbose = FALSE)
  function(Xn) predict(m, data.frame(Xn), n.trees = n)
}
fit_nn <- function(X, y, size = 16) {
  mu <- colMeans(X); s <- apply(X, 2, sd); s[s == 0] <- 1; ym <- mean(y); ys <- sd(y)
  fits <- lapply(1:2, function(k) nnet(scale(X, mu, s), (y - ym) / ys, size = size, linout = TRUE,
                                       decay = 1e-2, maxit = 100, MaxNWts = 5000, trace = FALSE))
  function(Xn) ym + ys * rowMeans(sapply(fits, predict, newdata = scale(Xn, mu, s)))   # ensemble of 2 seeds
}

# ---- Part A: equity premium --------------------------------------------------------
gw_file <- file.path(DATA_DIR, "PredictorData.xlsx")
if (SIMULATE || !file.exists(gw_file)) {
  if (!SIMULATE) message("[Part A] ", gw_file, " not found -- simulated data.")
  Tn <- 840; K <- 14; Xp <- matrix(0, Tn, K)
  for (t in 2:Tn) Xp[t, ] <- 0.95 * Xp[t - 1, ] + rnorm(K) * sqrt(1 - 0.95^2)
  y <- 0.005 + Xp %*% c(0.004, -0.003, rep(0, K - 2)) + 0.042 * rnorm(Tn)
  X <- Xp[-Tn, ]; y <- as.numeric(y[-1]); colnames(X) <- paste0("x", 1:K)
  rf <- rep(0.003, length(y)); dates <- seq(as.Date("1950-01-31"), by = "month", length.out = length(y))
} else {
  raw <- as.data.frame(readxl::read_excel(gw_file, sheet = "Monthly"))
  raw <- raw[raw$yyyymm >= 192701, ]
  num <- function(v) as.numeric(gsub(",", "", v)); g <- function(nm) num(raw[[nm]])
  P <- g("Index"); D <- g("D12"); E <- g("E12"); lagP <- c(NA, P[-length(P)])
  Xall <- cbind(dp = log(D) - log(P), dy = log(D) - log(lagP), ep = log(E) - log(P), de = log(D) - log(E),
                svar = g("svar"), bm = g("b/m"), ntis = g("ntis"), tbl = g("tbl"), lty = g("lty"), ltr = g("ltr"),
                tms = g("lty") - g("tbl"), dfy = g("BAA") - g("AAA"), dfr = g("corpr") - g("ltr"),
                infl = c(NA, g("infl")[-nrow(raw)]))
  eq <- log(P + D / 12) - log(lagP) - log(1 + g("Rfree"))
  y <- c(eq[-1], NA)                                            # predict t+1
  ok <- complete.cases(Xall) & is.finite(y)
  X <- Xall[ok, ]; y <- y[ok]; rf <- c(g("Rfree")[-1], NA)[ok]
  dates <- as.Date(paste0(raw$yyyymm[ok], "01"), "%Y%m%d")
}
Tn <- length(y)
t0 <- if (SIMULATE) floor(Tn / 2) else which(dates >= as.Date("1965-01-01"))[1]
learners <- list(
  `OLS (kitchen sink)` = function(X, y) {     # de = dp - ep and tms = lty - tbl are exact
    b <- lm.fit(cbind(1, X), y)$coefficients    # linear combinations: drop aliased columns
    b[is.na(b)] <- 0; function(Xn) as.numeric(cbind(1, Xn) %*% b) },
  Ridge = function(X, y) fit_glmnet(X, y, 0), Lasso = function(X, y) fit_glmnet(X, y, 1),
  `Elastic net` = function(X, y) fit_glmnet(X, y, 0.5), `PCR (3)` = function(X, y) fit_pcr(X, y, 3),
  `PLS (1)` = function(X, y) fit_pls(X, y, 1), `Random forest` = function(X, y) fit_rf(X, y),
  Boosting = function(X, y) fit_gbm(X, y))
fc <- matrix(NA, Tn, length(learners) + 2, dimnames = list(NULL, c(names(learners), "Combination", "Hist. mean")))
for (t in t0:Tn) {
  if ((t - t0) %% 12 == 0) {
    pred <- lapply(learners, function(f) f(X[1:(t - 1), , drop = FALSE], y[1:(t - 1)]))
    uni <- lapply(1:ncol(X), function(j) qr.solve(cbind(1, X[1:(t - 1), j]), y[1:(t - 1)]))
  }
  for (m in names(learners)) fc[t, m] <- pred[[m]](X[t, , drop = FALSE])
  fc[t, "Combination"] <- mean(sapply(seq_along(uni), function(j) uni[[j]][1] + uni[[j]][2] * X[t, j]))
  fc[t, "Hist. mean"] <- mean(y[1:(t - 1)])
}
idx <- t0:Tn; yy <- y[idx]; bench <- fc[idx, "Hist. mean"]
vr <- sapply(idx, function(t) var(y[max(1, t - 60):(t - 1)]))
tabA <- t(sapply(colnames(fc), function(m) {
  f <- fc[idx, m]; em <- yy - f; eh <- yy - bench
  cw <- if (m == "Hist. mean") NA else hac_mean_t(eh^2 - (em^2 - (bench - f)^2), 6)
  w <- pmin(pmax(f / (3 * vr), 0), 1.5); rp <- rf[idx] + w * (exp(yy) - 1)
  c(`R2_OS (%)` = 100 * (1 - sum(em^2) / sum(eh^2)), `CW t` = cw, `CER (% p.a.)` = 1200 * (mean(rp) - 1.5 * var(rp)))
}))
tabA <- cbind(tabA, `CER gain vs mean` = tabA[, 3] - tabA["Hist. mean", 3])
save_table(as.data.frame(tabA), "t9_equity_premium")

# ---- Part B: cross-section ---------------------------------------------------------
pf <- file.path(DATA_DIR, "panel.csv")
if (SIMULATE || !file.exists(pf)) {
  if (!SIMULATE) message("[Part B] ", pf, " not found -- simulated panel.")
  N <- 300; Tm <- 180; P <- 20; C <- matrix(rnorm(N * P), N); rows <- vector("list", Tm)
  for (t in 1:Tm) {
    C <- 0.9 * C + sqrt(0.19) * matrix(rnorm(N * P), N)
    Cr <- (apply(C, 2, rank) / (N + 1) - 0.5) * 2
    gx <- 0.006 * Cr[, 1] + 0.004 * Cr[, 2] * Cr[, 3] + 0.005 * sign(Cr[, 4]) - 0.004 * Cr[, 5]^2
    ret <- gx + rnorm(N, 1, 0.3) * 0.045 * rnorm(1) + 0.11 * rnorm(N)
    rows[[t]] <- data.frame(id = 1:N, date = t, ret = ret, Cr)
  }
  panel <- do.call(rbind, rows); names(panel)[-(1:3)] <- paste0("c", 0:(P - 1))
} else {
  panel <- read.csv(pf); panel$date <- as.Date(panel$date)
  ch <- setdiff(names(panel), c("id", "date", "ret"))
  for (cn in ch) panel[[cn]] <- ave(panel[[cn]], panel$date, FUN = function(s) {
    r <- (rank(s, na.last = "keep") / (sum(!is.na(s)) + 1) - 0.5) * 2; r[is.na(r)] <- 0; r })
}
ch <- setdiff(names(panel), c("id", "date", "ret"))
months <- sort(unique(panel$date)); k0 <- floor(length(months) / 2)
lrB <- list(`OLS-3` = function(X, y) { b <- qr.solve(cbind(1, X[, 1:3]), y); function(Xn) as.numeric(cbind(1, Xn[, 1:3]) %*% b) },
            `Elastic net` = function(X, y) fit_glmnet(X, y, 0.5), `PCR (5)` = function(X, y) fit_pcr(X, y, 5),
            `Random forest` = function(X, y) fit_rf(X, y, depth = 4, leaf = 50),
            Boosting = function(X, y) fit_gbm(X, y, 150, 2, 0.05), `NN (16)` = function(X, y) fit_nn(X, y, 16))
preds <- setNames(vector("list", length(lrB)), names(lrB)); truth <- dts <- c()
for (k in seq(k0 + 1, length(months), 12)) {
  tr <- panel[panel$date < months[k], ]
  last <- if (k + 12 <= length(months)) months[k + 12] else max(months) + 1
  te <- panel[panel$date >= months[k] & panel$date < last, ]
  Xtr <- as.matrix(tr[, ch]); Xte <- as.matrix(te[, ch])
  for (m in names(lrB)) {
    f <- lrB[[m]](Xtr, tr$ret); preds[[m]] <- c(preds[[m]], f(Xte))
    if (m == "Random forest" && k == k0 + 1) {                 # permutation importance
      base <- mean((te$ret - f(Xte))^2)
      imp <- sapply(ch, function(cn) { Xp <- Xte; Xp[, cn] <- sample(Xp[, cn]); mean((te$ret - f(Xp))^2) - base })
      save_table(data.frame(`perm. importance (MSE x 1e4)` = 1e4 * sort(imp, decreasing = TRUE)[1:10], check.names = FALSE), "t9_importance_rf")
    }
  }
  truth <- c(truth, te$ret); dts <- c(dts, as.character(te$date))
}
resB <- t(sapply(names(lrB), function(m) {
  p <- preds[[m]]; d <- data.frame(date = dts, p = p, r = truth)
  d$dec <- ave(d$p, d$date, FUN = function(s) cut(rank(s), 10, labels = FALSE))
  ls <- tapply(d$r[d$dec == 10], d$date[d$dec == 10], mean) - tapply(d$r[d$dec == 1], d$date[d$dec == 1], mean)
  c(`R2_OS pooled (%)` = 100 * (1 - sum((truth - p)^2) / sum(truth^2)),
    `L/S mean (%/m)` = 100 * mean(ls), `L/S Sharpe (ann.)` = sqrt(12) * mean(ls) / sd(ls))
}))
save_table(as.data.frame(resB), "t9_cross_section")
cat("\nDone. Output in", OUT_DIR, "\n")
