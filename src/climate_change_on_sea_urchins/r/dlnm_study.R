# Distributed-lag non-linear model of one study of the generic engine (M1.9, ADR-0025, PROVISIONAL).
#
# Called by dlnm.py (never by hand, never with Livorno's paths): it reads one CSV the engine wrote and writes its results into
# a folder the engine gave. Livorno's DLNM is scripts/mhw_lag_analysis.R, which this script does not replace.
#
#   Rscript dlnm_study.R INPUT.csv OUT_DIR MAX_LAG VAR_DF LAG_DF SLICE_LAGS(comma separated)
#
# INPUT.csv: one row per month of a contiguous monthly grid, in order, with columns year, month, exposure, response. A missing
# exposure stays missing: the cross-basis row of a month whose last MAX_LAG + 1 months are not all known is missing, and so is
# the month for the model (nothing is set to 0). The response is the measured value only (missing otherwise).
#
# Model: response ~ cross-basis(exposure: natural spline with VAR_DF df; lag 0..MAX_LAG: B-spline of degree 3 with LAG_DF df)
#        + cyclic spline of the calendar month (k = 6) + linear year; gaussian, REML.
# One test: likelihood ratio of the model with and without the cross-basis, both fitted by ML on the same months.
# Effects are centred at exposure 0 (no heatwave) and are in the units of the response (a gaussian model: not a relative risk).
# Only base R, dlnm and mgcv.

suppressPackageStartupMessages({
  library(dlnm)
  library(mgcv)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6) stop("usage: dlnm_study.R INPUT.csv OUT_DIR MAX_LAG VAR_DF LAG_DF SLICE_LAGS")
input <- args[1]
out_dir <- args[2]
max_lag <- as.integer(args[3])
var_df <- as.integer(args[4])
lag_df <- as.integer(args[5])
slice_lags <- as.integer(strsplit(args[6], ",")[[1]])

d <- read.csv(input)

cb <- crossbasis(d$exposure, lag = max_lag,
                 argvar = list(fun = "ns", df = var_df),
                 arglag = list(fun = "bs", df = lag_df, degree = 3))
keep <- complete.cases(cb) & !is.na(d$response)
n_used <- sum(keep)

fit <- gam(response ~ cb + s(month, bs = "cc", k = 6) + year, data = d, family = gaussian(), method = "REML",
           na.action = na.omit)
if (length(fit$y) != n_used) stop("the model did not use the months the cross-basis allows")

# The likelihood-ratio test: the same months, with and without the cross-basis, by maximum likelihood.
dk <- d[keep, ]
cbk <- unclass(cb)[keep, , drop = FALSE]
f1 <- gam(response ~ cbk + s(month, bs = "cc", k = 6) + year, data = dk, family = gaussian(), method = "ML")
f0 <- gam(response ~ s(month, bs = "cc", k = 6) + year, data = dk, family = gaussian(), method = "ML")
lr <- max(0, 2 * (as.numeric(logLik(f1)) - as.numeric(logLik(f0))))
lr_df <- attr(logLik(f1), "df") - attr(logLik(f0), "df")
p_value <- pchisq(lr, lr_df, lower.tail = FALSE)

# The exposure the model saw: every month in the history (lag 0..max_lag) of a month it used.
rows <- which(keep)
history <- sort(unique(unlist(lapply(rows, function(t) (t - max_lag):t))))
seen <- d$exposure[history]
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

summary <- data.frame(n_used = n_used, first_row = min(rows), last_row = max(rows), lr_statistic = lr, lr_df = lr_df,
                      p_value = p_value, intensity_ref = reference, intensity_max = x_max,
                      exposed_months = length(positive), history_months = length(history))
write.csv(summary, file.path(out_dir, "summary.csv"), row.names = FALSE)
