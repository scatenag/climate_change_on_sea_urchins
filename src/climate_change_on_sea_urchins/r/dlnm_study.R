# Distributed-lag non-linear model of one study of the generic engine (M1.9, ADR-0025, PROVISIONAL).
#
# Called by dlnm.py (never by hand, never with Livorno's paths): it reads one CSV the engine wrote and writes its results into
# a folder the engine gave. Livorno's DLNM is scripts/mhw_lag_analysis.R, which this script does not replace.
#
#   Rscript dlnm_study.R INPUT.csv OUT_DIR MAX_LAG VAR_DF LAG_DF SLICE_LAGS(comma separated) SURROGATES SEED
#
# INPUT.csv: one row per month of a contiguous monthly grid, in order, with columns year, month, exposure, response. A missing
# exposure stays missing: the cross-basis row of a month whose last MAX_LAG + 1 months are not all known is missing, and so is
# the month for the model (nothing is set to 0). The response is the measured value only (missing otherwise).
#
# Model: response ~ cross-basis + cyclic spline of the calendar month (k = 6) + linear year; gaussian, REML.
#   Exposure: natural spline with VAR_DF df, its interior knots at quantiles of the positive exposures (a month without a
#   heatwave is 0, and with many such months quantiles of all months would fall on 0); boundary knots 0 and the maximum.
#   Lags 0..MAX_LAG: B-spline with LAG_DF df and an intercept, of degree 3, or 2 when LAG_DF is 3 (a cubic B-spline with an
#   intercept needs at least 4 df). The cross-basis has VAR_DF x LAG_DF columns.
# One test: the likelihood ratio of the model with and without the cross-basis, both fitted by ML on the same months, against
# its distribution under circular time shifts of the exposure (SURROGATES shifts drawn with SEED, each by more than MAX_LAG
# months from the observed alignment). A shift keeps the autocorrelation of the exposure and of the response, which a
# chi-square reference ignores; p = (1 + shifts at least as large) / (1 + SURROGATES).
# Effects are centred at exposure 0 (no heatwave) and are in the units of the response (a gaussian model: not a relative risk).
# Only base R, dlnm and mgcv.

suppressPackageStartupMessages({
  library(dlnm)
  library(mgcv)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 8) stop("usage: dlnm_study.R INPUT.csv OUT_DIR MAX_LAG VAR_DF LAG_DF SLICE_LAGS SURROGATES SEED")
input <- args[1]
out_dir <- args[2]
max_lag <- as.integer(args[3])
var_df <- as.integer(args[4])
lag_df <- as.integer(args[5])
slice_lags <- as.integer(strsplit(args[6], ",")[[1]])
surrogates <- as.integer(args[7])
seed <- as.integer(args[8])

d <- read.csv(input)
x <- d$exposure
n <- nrow(d)

x_top <- max(x, na.rm = TRUE)
positive_all <- x[!is.na(x) & x > 0]
var_knots <- as.numeric(quantile(positive_all, probs = seq_len(var_df - 1) / var_df, names = FALSE))
if (anyDuplicated(var_knots) || any(var_knots <= 0) || any(var_knots >= x_top)) {
  var_knots <- seq(0, x_top, length.out = var_df + 1)[2:var_df]      # ties among the positive values: equally spaced instead
}
lag_degree <- min(3, lag_df - 1)

make_cb <- function(e) {
  crossbasis(e, lag = max_lag,
             argvar = list(fun = "ns", knots = var_knots, Boundary.knots = c(0, x_top)),
             arglag = list(fun = "bs", df = lag_df, degree = lag_degree, intercept = TRUE))
}

# The likelihood ratio of the cross-basis on the months the exposure `e` allows; ML fits with and without it.
likelihood_ratio <- function(e) {
  cbe <- make_cb(e)
  k <- complete.cases(cbe) & !is.na(d$response)
  dk <- d[k, ]
  basis <- unclass(cbe)[k, , drop = FALSE]
  f1 <- gam(response ~ basis + s(month, bs = "cc", k = 6) + year, data = dk, family = gaussian(), method = "ML")
  f0 <- gam(response ~ s(month, bs = "cc", k = 6) + year, data = dk, family = gaussian(), method = "ML")
  l1 <- logLik(f1)
  l0 <- logLik(f0)
  list(lr = max(0, 2 * (as.numeric(l1) - as.numeric(l0))), df = attr(l1, "df") - attr(l0, "df"))
}

cb <- make_cb(x)
if (ncol(cb) != var_df * lag_df) stop("the cross-basis does not have the columns the study asks for")
keep <- complete.cases(cb) & !is.na(d$response)
n_used <- sum(keep)

fit <- gam(response ~ cb + s(month, bs = "cc", k = 6) + year, data = d, family = gaussian(), method = "REML",
           na.action = na.omit)
if (length(fit$y) != n_used) stop("the model did not use the months the cross-basis allows")
if (any(is.na(coef(fit)))) stop("the cross-basis is degenerate: some of its coefficients cannot be estimated")

observed <- likelihood_ratio(x)
set.seed(seed)
shifts <- sample((max_lag + 1):(n - max_lag - 1), surrogates, replace = TRUE)
null_lr <- vapply(shifts, function(s) likelihood_ratio(x[c((s + 1):n, 1:s)])$lr, numeric(1))
p_value <- (1 + sum(null_lr >= observed$lr)) / (1 + surrogates)

# The exposure the model saw: every month in the history (lag 0..max_lag) of a month it used.
rows <- which(keep)
history <- sort(unique(unlist(lapply(rows, function(t) (t - max_lag):t))))
seen <- x[history]
x_max <- max(seen)
positive <- seen[seen > 0]
reference <- mean(positive)

grid <- seq(0, x_max, length.out = 30)
pred <- crosspred(cb, fit, at = grid, cumul = TRUE, cen = 0)
surface <- expand.grid(intensity = grid, lag = 0:max_lag)
surface$fit <- as.vector(pred$matfit)
surface$low <- as.vector(pred$matlow)
surface$high <- as.vector(pred$mathigh)
write.csv(surface, file.path(out_dir, "surface.csv"), row.names = FALSE)

at_ref <- crosspred(cb, fit, at = reference, cumul = TRUE, cen = 0)
profile <- data.frame(
  lag = 0:max_lag,
  effect = as.numeric(at_ref$matfit[1, ]),
  effect_low = as.numeric(at_ref$matlow[1, ]),
  effect_high = as.numeric(at_ref$mathigh[1, ]),
  cumulative_effect = as.numeric(at_ref$cumfit[1, ]),
  ci_lower = as.numeric(at_ref$cumlow[1, ]),
  ci_upper = as.numeric(at_ref$cumhigh[1, ]),
  intensity_ref = reference
)
write.csv(profile, file.path(out_dir, "profile.csv"), row.names = FALSE)

slices <- do.call(rbind, lapply(slice_lags, function(l) {
  column <- paste0("lag", l)
  data.frame(lag = l, intensity = grid, fit = pred$matfit[, column], low = pred$matlow[, column], high = pred$mathigh[, column])
}))
write.csv(slices, file.path(out_dir, "slices.csv"), row.names = FALSE)

summary <- data.frame(n_used = n_used, first_row = min(rows), last_row = max(rows), columns = ncol(cb),
                      lag_degree = lag_degree, exposure_knots = paste(signif(var_knots, 6), collapse = ";"),
                      lr_statistic = observed$lr, lr_df = observed$df, p_value = p_value,
                      surrogates = surrogates, surrogates_at_least = sum(null_lr >= observed$lr),
                      null_median = median(null_lr), intensity_ref = reference, intensity_max = x_max,
                      exposed_months = length(positive), history_months = length(history),
                      history_first_row = min(history), history_last_row = max(history))
write.csv(summary, file.path(out_dir, "summary.csv"), row.names = FALSE)
