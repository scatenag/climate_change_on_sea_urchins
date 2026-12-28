"""
Python port of the SEA and mixed-effects corroborating analyses previously
computed only in scripts/mhw_lag_analysis.R (Superposed Epoch Analysis,
event-based mixed-effects model). DLNM stays in R (scripts/mhw_lag_analysis.R)
since there is no comparably mature Python cross-basis implementation; that
script now only computes DLNM and is triggered automatically by the same
GitHub Action that refreshes the data (see .github/workflows/).

Two deliberate differences from the original R script, both bringing this
module in line with the rest of the Python pipeline and the paper's own
stated methodology (only real bioassays used for hypothesis tests):
  1. Uses only real (non-imputed) EC50 measurements, not the rolling-mean
     gap-filled series in data_extended.csv — matches mhw_analysis.py's
     convention and avoids the imputed series' artificial smoothness
     inflating apparent temporal structure.
  2. The mixed-effects model's season/time covariates are computed from the
     actual EC50 observation date, not the triggering event's end date (the
     original R script held both fixed at the event's end date across all 12
     lag_post_end rows, which leaks the secular EC50 trend into the
     lag_post_end coefficient for events whose 12-month follow-up window
     crosses into the next calendar year — found and confirmed during the
     2026-07 site-coordinate bug investigation).

Outputs (results/, same filenames the dashboard already reads):
    results/sea_results.csv
    results/mixed_effects_predictions.csv
    results/mixed_effects_summary.json
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from .common import load_data, default_results_dir, RESPONSE_COL, default_response_spec
from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note

LAG_MIN, LAG_MAX = -6, 12
N_BOOT = 999
RNG_SEED = 42


# ── A. Superposed Epoch Analysis ────────────────────────────────────────────

def _nearest_ec50(dates: pd.DatetimeIndex, obs_dates: pd.Series, obs_ec50: pd.Series) -> np.ndarray:
    obs_dates = obs_dates.values
    out = np.full(len(dates), np.nan)
    for i, d in enumerate(dates):
        diffs = np.abs((obs_dates - np.datetime64(d)) / np.timedelta64(1, "D"))
        idx = np.where(diffs < 20)[0]
        if len(idx):
            out[i] = obs_ec50.values[idx[0]]
    return out


def run_sea(df_real: pd.DataFrame, events: pd.DataFrame, label: str) -> pd.DataFrame:
    lags = np.arange(LAG_MIN, LAG_MAX + 1)
    obs_dates, obs_ec50 = df_real["Datetime"], df_real[RESPONSE_COL]

    rows = []
    for _, ev in events.iterrows():
        dates = [ev["peak_date"] + pd.DateOffset(months=int(l)) for l in lags]
        vals = _nearest_ec50(pd.DatetimeIndex(dates), obs_dates, obs_ec50)
        for lag, v in zip(lags, vals):
            rows.append((lag, v))
    epoch_df = pd.DataFrame(rows, columns=["lag", RESPONSE_COL])
    composite = _composite(epoch_df)

    rng = np.random.default_rng(RNG_SEED)
    n_events = len(events)
    boot_means = np.full((N_BOOT, len(lags)), np.nan)
    for b in range(N_BOOT):
        rand_peaks = rng.choice(obs_dates.values, size=n_events, replace=False)
        for j, lag in enumerate(lags):
            dates = pd.DatetimeIndex(rand_peaks) + pd.DateOffset(months=int(lag))
            vals = _nearest_ec50(dates, obs_dates, obs_ec50)
            boot_means[b, j] = np.nanmean(vals)

    _against_null(composite, boot_means)
    composite["significant"] = composite["boot_p"] < 0.05
    composite["response_label"] = label
    return composite


def _composite(epoch_df: pd.DataFrame) -> pd.DataFrame:
    """The composite of a superposed epoch analysis: per lag, how many events have a value, their mean, sd, se and the 95%
    interval of the mean. `epoch_df`: one row per event and lag (`lag`, the response; NaN where no value)."""
    # Generic column names (an output key is a schema the dashboard reads);
    # the response's identity is recorded as a value, never in a key.
    composite = (
        epoch_df.groupby("lag")[RESPONSE_COL]
        .agg(n="count", mean_response="mean", sd_response="std")
        .reset_index()
    )
    composite["se_response"] = composite["sd_response"] / np.sqrt(composite["n"])
    composite["ci_lower"] = composite["mean_response"] - 1.96 * composite["se_response"]
    composite["ci_upper"] = composite["mean_response"] + 1.96 * composite["se_response"]
    return composite


def _against_null(composite: pd.DataFrame, boot_means: np.ndarray) -> None:
    """The two-sided p of each lag's composite against the null composites (`boot_means`, draws × lags) and the 2.5-97.5%
    band of the null, added to `composite`."""
    boot_p = []
    for j in range(boot_means.shape[1]):
        obs = composite["mean_response"].iloc[j]
        null = boot_means[:, j]
        null = null[~np.isnan(null)]
        p = 2 * min((null <= obs).mean(), (null >= obs).mean())
        boot_p.append(p)
    composite["boot_p"]     = boot_p
    composite["boot_p025"]  = np.nanquantile(boot_means, 0.025, axis=0)
    composite["boot_p975"]  = np.nanquantile(boot_means, 0.975, axis=0)


# ── B. Event-based mixed-effects model ──────────────────────────────────────

def _season_of(month: int) -> str:
    return ("Winter" if month in (12, 1, 2) else
            "Spring" if month in (3, 4, 5) else
            "Summer" if month in (6, 7, 8) else "Autumn")


def build_post_event_df(df_real: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    obs_dates, obs_ec50 = df_real["Datetime"], df_real[RESPONSE_COL]
    t0 = df_real["Datetime"].min()

    rows = []
    for _, ev in events.iterrows():
        end_date = ev["end_date"]
        lags = np.arange(1, 13)
        dates = pd.DatetimeIndex([end_date + pd.DateOffset(months=int(l)) for l in lags])
        vals = _nearest_ec50(dates, obs_dates, obs_ec50)
        for lag, d, v in zip(lags, dates, vals):
            if np.isnan(v):
                continue
            rows.append({
                "event_id": ev["event_id"], "lag_post_end": int(lag), RESPONSE_COL: v,
                "intensity_max": ev["intensity_max"], "duration_days": ev["duration_days"],
                "season": _season_of(d.month),
                "time_index": (d - t0).days / 365.25,
            })
    return pd.DataFrame(rows)


def run_mixed_effects(df_real: pd.DataFrame, events: pd.DataFrame, response=None) -> tuple[pd.DataFrame, dict]:
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for the predicted-column name below

    post_event_df = build_post_event_df(df_real, events)
    print(f"  Post-event observations (real response only): {len(post_event_df)}")

    fit = _fit(post_event_df)
    print(fit.summary())

    summary = {
        "n_obs": int(len(post_event_df)),
        "n_events": int(post_event_df["event_id"].nunique()),
        "params": {k: float(v) for k, v in fit.params.items()},
        "pvalues": {k: float(v) for k, v in fit.pvalues.items()},
        "tvalues": {k: float(v) for k, v in fit.tvalues.items()},
    }

    intensity_grid = [0.5, 1.0, 1.5, 2.0]
    lag_grid = np.arange(1, 13)
    med_duration = float(events["duration_days"].median())
    pred_rows = []
    for inten in intensity_grid:
        for lag in lag_grid:
            # reference summer for the predicted curve
            pred = _predicted(fit.params, lag, inten, med_duration, post_event_df["time_index"].median(),
                              fit.params.get("C(season)[T.Summer]", 0.0))
            # Output identity: predicted-column name from the display label,
            # never RESPONSE_COL -- for Livorno label == "EC50", so this
            # stays "EC50_pred".
            pred_rows.append({"lag_post_end": lag, "intensity_max": inten, f"{label}_pred": pred})
    predictions = pd.DataFrame(pred_rows)
    return predictions, summary


FORMULA = f"{RESPONSE_COL} ~ lag_post_end * intensity_max + duration_days + C(season) + time_index"


def _fit(post_event_df: pd.DataFrame):
    """The mixed-effects model of the response after the events: a random intercept per event (REML)."""
    model = smf.mixedlm(FORMULA, data=post_event_df, groups=post_event_df["event_id"])
    return model.fit(reml=True)


def _predicted(params, lag, inten, duration, time_index, season_effect) -> float:
    """The fixed-effects prediction at one lag and intensity, for a duration, a time and a season effect."""
    base = params.get("Intercept", 0.0)
    return (base
            + params.get("lag_post_end", 0.0) * lag
            + params.get("intensity_max", 0.0) * inten
            + params.get("lag_post_end:intensity_max", 0.0) * lag * inten
            + params.get("duration_days", 0.0) * duration
            + params.get("time_index", 0.0) * time_index
            + season_effect)


# ── C. The generic engine (M1.9; choices of M1-9-METODO §6, PROVISIONAL) ─────
#
# Same composite, null p and model as above, with three changes for any study: a measurement is matched to the calendar
# month (lag 0 = the month of the peak, never the next one), the null draws the same calendar months of a nearby year, one
# shift per peak year, the heatwave year of the study (ADR-0026: one austral summer moves together; see _null_shifts), so that a
# seasonal response and summer heatwaves cannot pass for an effect, and the lags are
# corrected (Benjamini-Hochberg). The model is fitted with the intensity centred at the events' median and the lag at the
# first month after the event, so its tested terms are the quantities the panel shows. Its predicted curves are for the 10th,
# 50th and 90th percentile of the events' intensity, averaged over the seasons as often as they occur in the measurements; a
# model that does not converge, or whose variance between events is zero, gives no coefficient.

MIN_EVENTS = 10
MIN_REAL_MONTHS = 30
MIN_EVENTS_PER_LAG = 5
MIN_POST_EVENT_OBS = 60       # about 10 per fixed parameter of the model (Harrell 2015)
MIN_PER_SEASON = 5
SEASONS = ("Winter", "Spring", "Summer", "Autumn")       # `_season_of`, the codes of the model's season factor
# The engine names a season by its months, in every file and text it writes (methodologist, 26/12, PROVISIONAL; ADR-0026): the
# model is fitted on the same codes as before, so its numbers do not change, and the names are put in on the way out.
SEASON_NAMES = {"Winter": "Dec–Feb", "Spring": "Mar–May", "Summer": "Jun–Aug", "Autumn": "Sep–Nov"}


def _named(terms: dict) -> dict:
    """The model's coefficients (or p values, standard errors) with each season level named by its months."""
    out = {}
    for k, v in terms.items():
        for code, name in SEASON_NAMES.items():
            k = k.replace(f"C(season)[T.{code}]", f"C(season)[T.{name}]")
        out[k] = v
    return out
INTENSITY_PERCENTILES = (10, 50, 90)
TESTED_TERMS = ("lag_post_end", "intensity_max", "lag_post_end:intensity_max")
NULL_WINDOW_YEARS = 5         # measured on simulations (PR #97): ±3 too liberal without a trend, ±5 near the nominal size
MIN_VARIANCE_RATIO = 1e-4     # variance between events / residual variance below which it is taken as zero
REASON_DEGENERATE = ("the variance between events is estimated at zero, or the data cannot separate the terms of the model: "
                     "its standard errors cannot be computed")


def _month_number(dates) -> np.ndarray:
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    return np.asarray(d.year * 12 + d.month - 1)


def _response_axis(full: pd.DataFrame) -> tuple[np.ndarray, int]:
    """The real measurements of the response on an axis of consecutive month numbers (NaN for a month without one; a filled
    month is not a measurement), and the month number of its first element."""
    num = _month_number(full["Datetime"])
    real = full[RESPONSE_COL].where(~full["response_imputed"].astype(bool)).to_numpy(float)
    base = int(num.min())
    axis = np.full(int(num.max()) - base + 1, np.nan)
    axis[num - base] = real
    return axis, base


def _at(axis: np.ndarray, base: int, months) -> np.ndarray:
    i = np.asarray(months) - base
    ok = (i >= 0) & (i < len(axis))
    out = np.full(i.shape, np.nan)
    out[ok] = axis[i[ok]]
    return out


def sea_in_study(full: pd.DataFrame, events: pd.DataFrame, lags: np.ndarray, n_boot: int, seed: int,
                 alpha: float, start_month: int = 1) -> tuple[pd.DataFrame, dict]:
    """The superposed epoch analysis of one study: the composite of the real measurements at the calendar month of each
    peak + lag, against a seasonal null. Only the events with at least one measurement in their window enter (composite and
    null alike). A lag with fewer than MIN_EVENTS_PER_LAG events is not tested. The null moves the events of one heatwave year
    (from `start_month`; study_frames.heatwave_year_start) together; with 1 it is the calendar year."""
    axis, base = _response_axis(full)
    real = base + np.flatnonzero(~np.isnan(axis))
    first, last = int(real.min()), int(real.max())
    peaks = _month_number(events["peak_date"])
    values = _at(axis, base, peaks[:, None] + lags[None, :])
    used = ~np.isnan(values).all(axis=1)
    peaks, values = peaks[used], values[used]
    if len(peaks) < MIN_EVENTS:
        raise AnalysisNotApplicable(
            f"it needs at least {MIN_EVENTS} heatwave events with a measurement of the response from {lags[0]} to +{lags[-1]} "
            f"months of their peak, and the study has {len(peaks)}")
    composite = _composite(pd.DataFrame({"lag": np.tile(lags, len(peaks)), RESPONSE_COL: values.ravel()}))

    rng = np.random.default_rng(seed)
    hy = lambda month_number: (month_number - (start_month - 1)) // 12      # the heatwave year of a month number
    shifts, edge_years = _null_shifts(hy(peaks), hy(first), hy(last), n_boot, rng)
    draws = peaks[None, :] + 12 * shifts                       # the same calendar month, another year, the year's events together
    null = _at(axis, base, draws[:, :, None] + lags[None, None, :])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        boot_means = np.nanmean(null, axis=1)
        _against_null(composite, boot_means)
        composite["null_mean"] = np.nanmean(boot_means, axis=0)
        composite["boot_p"] = _p_plus_one(composite["mean_response"].to_numpy(float), boot_means)
    composite["tested"] = (composite["n"] >= MIN_EVENTS_PER_LAG) & composite["boot_p"].notna()
    composite.loc[~composite["tested"], "boot_p"] = np.nan
    composite["p_bh"] = np.nan
    if composite["tested"].any():
        composite.loc[composite["tested"], "p_bh"] = multipletests(composite.loc[composite["tested"], "boot_p"], method="fdr_bh")[1]
    composite["significant"] = composite["p_bh"] < alpha
    matched = (peaks[:, None] + lags[None, :])[~np.isnan(values)]
    months, counts = np.unique(matched, return_counts=True)
    peak_years = set(hy(peaks).tolist())
    onto_events = float(np.isin(hy(draws), list(peak_years)).mean())
    info = {"events": int(len(events)), "events_used": int(len(peaks)), "lags": [int(x) for x in lags], "bootstrap": int(n_boot),
            "seed": int(seed), "min_events_per_lag": MIN_EVENTS_PER_LAG, "matching": "calendar month of the peak + lag",
            "null": (f"the same calendar months shifted to another year, up to {NULL_WINDOW_YEARS} years away, the same shift for "
                     "every event of a peak year, the shifts balanced around the year where the record allows it"),
            "null_window_years": NULL_WINDOW_YEARS, "null_edge_years": edge_years,
            "null_draws_onto_event_years": onto_events, "year_start_month": int(start_month),
            "correction": "Benjamini-Hochberg over the lags tested", "shared_measurements": int((counts > 1).sum()),
            "lags_tested": int(composite["tested"].sum())}
    return composite, info


def _null_shifts(peak_years: np.ndarray, first_year: int, last_year: int, n_boot: int, rng) -> tuple[np.ndarray, list[int]]:
    """Shifts in years (draws × events) for the seasonal null: one draw per peak YEAR, so that the events of one summer, which
    share measurements in the composite, move together; the shift within ±NULL_WINDOW_YEARS, 0 excluded (another year) and,
    where the record allows it, from a set balanced around the year (s and -s both inside), so that a trend of the response or
    of the events' frequency does not move the null. A year near an edge of the record without a balanced shift uses the
    one-sided ones within the window (or any other year of the record): the years where that happened are returned."""
    years = np.unique(peak_years)
    by_year = np.empty((n_boot, len(years)), dtype=int)
    edge = []
    for j, y in enumerate(years):
        inside = [s for s in range(-NULL_WINDOW_YEARS, NULL_WINDOW_YEARS + 1) if s and first_year <= y + s <= last_year]
        balanced = [s for s in inside if first_year <= y - s <= last_year]
        if balanced:
            choice = balanced
        else:
            edge.append(int(y))
            choice = inside or [s for s in range(first_year - y, last_year - y + 1) if s]
        by_year[:, j] = rng.choice(choice, size=n_boot)
    return by_year[:, np.searchsorted(years, peak_years)], edge


def _p_plus_one(observed: np.ndarray, boot_means: np.ndarray) -> np.ndarray:
    """Two-sided p of each lag against its null draws, (k + 1) / (B + 1) on each side so that it is never 0, at most 1."""
    out = np.full(len(observed), np.nan)
    for j, obs in enumerate(observed):
        null = boot_means[:, j]
        null = null[~np.isnan(null)]
        if np.isnan(obs) or not len(null):
            continue
        k = min((null <= obs).sum(), (null >= obs).sum())
        out[j] = min(1.0, 2 * (k + 1) / (len(null) + 1))
    return out


def post_event_in_study(full: pd.DataFrame, events: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    """One row per real measurement in the calendar months 1..max_lag after the month an event ends, with the season and the
    time (years since the first measurement) of the measured month."""
    axis, base = _response_axis(full)
    t0 = full.loc[full[RESPONSE_COL].notna() & ~full["response_imputed"].astype(bool), "Datetime"].min()
    rows = []
    for i, ev in enumerate(events.itertuples(index=False)):
        end = int(_month_number([ev.end_date])[0])
        for lag in range(1, max_lag + 1):
            v = _at(axis, base, [end + lag])[0]
            if np.isnan(v):
                continue
            d = pd.Timestamp(year=(end + lag) // 12, month=(end + lag) % 12 + 1, day=1)
            rows.append({"event_id": i, "month": end + lag, "lag_post_end": lag, RESPONSE_COL: float(v),
                         "intensity_max": float(ev.intensity_max), "duration_days": float(ev.duration_days),
                         "season": _season_of(d.month), "time_index": (d - t0).days / 365.25})
    return pd.DataFrame(rows, columns=["event_id", "month", "lag_post_end", RESPONSE_COL, "intensity_max", "duration_days",
                                       "season", "time_index"])


def mixed_in_study(post: pd.DataFrame, max_lag: int, alpha: float) -> tuple[pd.DataFrame | None, dict]:
    """The mixed-effects model of one study, or the reason it is not fitted (too few data, no convergence)."""
    seasons = {s: int((post["season"] == s).sum()) for s in SEASONS}
    out = {"status": "not_fitted", "reason": None, "n_obs": int(len(post)), "n_events": int(post["event_id"].nunique()),
           "max_lag_months": int(max_lag), "seasons": {SEASON_NAMES[s]: n for s, n in seasons.items()}, "alpha": alpha,
           "formula": FORMULA.replace(RESPONSE_COL, "response"),
           "shared_measurements": int((post["month"].value_counts() > 1).sum()) if len(post) else 0}
    short = [s for s, n in seasons.items() if n < MIN_PER_SEASON]
    if out["n_events"] < MIN_EVENTS:
        out["reason"] = f"it needs at least {MIN_EVENTS} events with a measurement after them, and the study has {out['n_events']}"
    elif len(post) < MIN_POST_EVENT_OBS:
        out["reason"] = f"it needs at least {MIN_POST_EVENT_OBS} measurements after the events, and the study has {len(post)}"
    elif short:
        out["reason"] = (f"it needs at least {MIN_PER_SEASON} measurements after the events in every season, and "
                         + ", ".join(f"{SEASON_NAMES[s]} has {seasons[s]}" for s in short))
    if out["reason"]:
        return None, out
    intensities = post.drop_duplicates("event_id")["intensity_max"].to_numpy(float)
    grid = [(p, float(np.percentile(intensities, p))) for p in INTENSITY_PERCENTILES]
    median = grid[1][1]
    # centred, so that the tested terms are the quantities shown: the monthly change at the median intensity, and the effect of
    # intensity in the first month after the event
    centred = post.assign(intensity_max=post["intensity_max"] - median, lag_post_end=post["lag_post_end"] - 1)
    out["centring"] = {"intensity_max": median, "lag_post_end": 1}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = _fit(centred)
    except np.linalg.LinAlgError:
        out["reason"] = REASON_DEGENERATE
        return None, out
    except ValueError:
        out["reason"] = "the model could not be fitted with these data"
        return None, out
    ratio = float(np.asarray(fit.cov_re).ravel()[0]) / float(fit.scale) if float(fit.scale) > 0 else 0.0
    pvalues = {k: float(v) for k, v in fit.pvalues.items()}
    if ratio < MIN_VARIANCE_RATIO or any(not np.isfinite(pvalues.get(t, np.nan)) for t in TESTED_TERMS):
        out["reason"] = REASON_DEGENERATE      # decided on the estimate, the same text whichever way the optimiser stopped
        return None, out
    if not fit.converged:
        out["reason"] = "the fit did not converge, so its coefficients are not reported"
        return None, out
    params = {k: float(v) for k, v in fit.params.items()}
    weights = {s: n / len(post) for s, n in seasons.items()}
    season_effect = sum(w * params.get(f"C(season)[T.{s}]", 0.0) for s, w in weights.items())
    duration, time_index = float(post["duration_days"].median()), float(post["time_index"].median())
    tests = []
    for term in TESTED_TERMS:
        p_bonf = min(1.0, pvalues[term] * len(TESTED_TERMS))
        t = {"term": term, "coef": params[term], "p": pvalues[term], "p_bonferroni": p_bonf, "significant": bool(p_bonf < alpha)}
        tests.append(t)
    rows = [{"lag_post_end": lag, "intensity_percentile": pct, "intensity_max": inten,
             "predicted_response": _predicted(params, lag - 1, inten - median, duration, time_index, season_effect)}
            for pct, inten in grid for lag in range(1, max_lag + 1)]
    out.update(status="fitted", converged=True, params=_named(params), pvalues=_named(pvalues),
               bse=_named({k: float(v) for k, v in fit.bse.items()}), tests=tests, variance_ratio=ratio,
               intensity_grid=[{"percentile": p, "intensity_max": v} for p, v in grid],
               season_weights={SEASON_NAMES[s]: w for s, w in weights.items()},
               duration_days_median=duration, time_index_median=time_index)
    return pd.DataFrame(rows), out


def run_in_study(run):
    """The generic engine (M1.9): the superposed epoch analysis and the mixed-effects model on the study's own heatwaves and
    real measurements. Lags from -`analysis.sea.lags_before_months` to `analysis.max_lag_months`, `analysis.sea.bootstrap`
    draws, seed `analysis.seed`. Writes `sea_results.csv`, `mixed_effects_summary.json` (the model, or why it is not fitted,
    and the settings of the composite) and, when the model is fitted, `mixed_effects_predictions.csv`."""
    f, a = run.frames, run.spec.analysis
    if len(f.events) < MIN_EVENTS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_EVENTS} heatwave events, and the study has {len(f.events)}")
    if len(f.real) < MIN_REAL_MONTHS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_REAL_MONTHS} months with a measurement of the response, and the "
                                    f"study has {len(f.real)}")
    lags = np.arange(-a.sea.lags_before_months, a.max_lag_months + 1)
    sea, info = sea_in_study(f.full, f.events, lags, a.sea.bootstrap, run.seed, a.alpha, run.year_start[0])
    sea["response_label"] = run.response.label
    predictions, summary = mixed_in_study(post_event_in_study(f.full, f.events, a.max_lag_months), a.max_lag_months, a.alpha)
    summary["sea"] = info
    sea.to_csv(run.out / "sea_results.csv", index=False)
    files = ["sea_results.csv", "mixed_effects_summary.json"]
    if predictions is not None:
        predictions.to_csv(run.out / "mixed_effects_predictions.csv", index=False)
        files.append("mixed_effects_predictions.csv")
    (run.out / "mixed_effects_summary.json").write_text(json.dumps(summary, indent=2))
    notes = []
    if info["lags_tested"] < len(lags):
        notes.append(Note(f"superposed epochs: {info['lags_tested']} of {len(lags)} lags tested; the others have fewer than "
                          f"{MIN_EVENTS_PER_LAG} events with a measurement", "data"))
    if info["shared_measurements"]:
        notes.append(Note(f"superposed epochs: {info['shared_measurements']} measurements fall in the window of more than one event "
                          "(events close in time are not independent)", "assumption"))
    if predictions is None:
        notes.append(Note(f"mixed-effects model not fitted: {summary['reason']}", "data"))
    elif summary["shared_measurements"]:
        notes.append(Note(f"mixed-effects model: {summary['shared_measurements']} measurements enter after more than one event "
                          "(the model treats them as separate observations)", "assumption"))
    tests = info["lags_tested"] + (len(TESTED_TERMS) if predictions is not None else 0)
    return AnalysisOutcome(files=files, tests=tests, notes=notes)


# ── Main ──────────────────────────────────────────────────────────────────────

def run(response=None, results=None) -> None:
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()

    df_full, df_real, events, monthly = load_data()

    print("── SEA (Python port, real response only) ───────────────────────────")
    sea = run_sea(df_real, events, response.label)
    sea.to_csv(results / "sea_results.csv", index=False)
    n_sig = int(sea["significant"].sum())
    print(f"✓ SEA: {n_sig}/{len(sea)} lags nominally significant (bootstrap p<0.05) — "
          f"{'diffuse across most lags (trend-confounding signature)' if n_sig > len(sea) * 0.7 else 'localized'}")

    print("\n── Mixed-effects model (Python port, corrected time-indexing) ─────")
    predictions, summary = run_mixed_effects(df_real, events, response=response)
    predictions.to_csv(results / "mixed_effects_predictions.csv", index=False)
    (results / "mixed_effects_summary.json").write_text(json.dumps(summary, indent=2))
    p_lag = summary["pvalues"].get("lag_post_end", float("nan"))
    print(f"✓ mixed-effects: lag_post_end p={p_lag:.4f} "
          f"({'nominally significant' if p_lag < 0.05 else 'not significant'} at alpha=0.05)")


if __name__ == "__main__":
    run()
