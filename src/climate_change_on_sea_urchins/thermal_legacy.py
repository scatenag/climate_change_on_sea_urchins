"""
Thermal-legacy hypothesis: is the 20-year EC50 decline explained by chronic
cumulative heat stress on the WILD adult population from which gametes are drawn?

The bioassay uses gametes from wild-collected adults (not lab-reared), so the
adults integrate the warming of their in-situ environment over years. The
hypothesis (A. Gaion, 2026-07): progressive chronic heat stress erodes the
reproductive condition of the wild population, lowering gamete/larval robustness
and hence the reference-toxicant EC50 — copper is merely the revealer, not the
cause.

Predictor: cumulative thermal dose = degree-days above 24 C summed over a
multi-year window BEFORE each assay, from daily SST. The single 24 C threshold
(D. Sartori, 2026-07-30, replacing two earlier ad hoc 18/20 C proxies with no
clear literature basis) is the chronic exposure level at which P. lividus
gametogenesis has been experimentally shown to collapse: adults held at 24 C
for 6 weeks show gonadal index falling from 5.14 to 1.19 and near-total loss of
germ cells (Amato et al. 2025, J. Mar. Sci. Eng. 13, 2293). Gallo et al. 2023
(Biomolecules 13, 1216) is corroborating but at different temperatures/duration
(17/23/28 C, 7-day ACUTE exposure): significant biomarker shifts and a modest
egg-viability drop (99.6%->~95%) from 23 C, i.e. thermal sensitivity emerging
in that range rather than a direct test of 24 C — cite accordingly, don't
conflate the two as both pinpointing 24 C.

Windows of 12/24/36/48/60 months probe the multi-year integration a wild adult
experiences (60 months ~ the oldest cohort age in the bioassay population).

THE DECISIVE TEST — the predictor must beat a plain time trend. Both EC50 and
cumulative thermal dose trend over two decades, so they correlate "for free".
This module therefore reports, alongside the raw correlation:
  * detrended correlation (residuals of both vs a linear time trend) — does
    thermal dose track the OFF-TREND wiggles of EC50, or only the shared ramp?
  * a nested OLS (EC50 ~ time  vs  EC50 ~ time + dose): delta-R2 and the partial
    p-value of dose given time;
  * the dose~time collinearity, which caps how much independent signal can exist;
  * BH-FDR and Bonferroni correction of the 5 windows, applied to BOTH the
    rank-based (Spearman) and the parametric (OLS partial) test — a window is
    only "robust" if it survives Bonferroni on both; surviving on the rank
    test alone is a fragile, method-dependent result, not a cross-validated
    one (same lag-family-correction principle as the CCF/Granger panels
    elsewhere in this pipeline, extended with a second, independent test).

Honest verdict: with a single observational co-trending series, a raw
correlation cannot distinguish chronic-heat causation from spurious co-trend.
This module makes that explicit rather than reporting the (impressive) raw number
alone — the failure mode the manuscript was criticised for. Verified against our
own data (2026-07-30, re-checked the same day after an initial Spearman-only pass
overstated the 36-month window — see git history): only the 24-month window is
robust to both the rank and the parametric test; 12- and 36-month windows clear
the rank test but fail the parametric one (fragile, not cross-validated); 48/60
month windows clear neither. Dose-time collinearity climbs monotonically with
window length (0.54->0.80), consistent with a real, narrow-window effect being
progressively swamped by shared trend, not an arbitrary cutoff.

Outputs:
    results/thermal_legacy.csv                  — per-assay EC50 + thermal dose per window
    results/thermal_legacy_summary.json         — raw/detrended/nested stats + verdict
    results/thermal_threshold_sensitivity.csv   — Table S2: same detrended/partial
        tests as above, swept over threshold_C instead of window, window fixed
        at the 24-month window found robust above. THRESHOLD_C (24C) stays the
        one a-priori primary threshold (Amato et al. 2025); the other four
        (22/23/25/26C) are a robustness check, not alternatives presented on
        equal footing — see run_threshold_sensitivity().
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from .common import load_data, default_results_dir, RESPONSE_COL, default_response_spec, load_sst_daily

# Windows (V2.2). Construction: the cumulative thermal dose of each assay,
# from daily SST over the dose window BEFORE it -- may reach back before
# the window's start (rule (c): conditioning on the past), and never past
# the assay date, which is inside the window (rule (a)). Statistic: which
# assays enter (those inside the window), the time axis and its linear
# detrending, Spearman, the time/time+dose OLS, VIF and the multiple-
# testing corrections -- all on the window's assays alone (rule (b)).
SUPPORTS_WINDOW = True

THRESHOLD_C = 24.0                 # C, chronic gametogenesis-blocking threshold
                                    # for P. lividus (Amato et al. 2025) -- the
                                    # one a-priori primary threshold (Table S2's
                                    # other four values are a robustness check,
                                    # not alternatives on equal footing)
DOSE_WINDOWS_MONTHS = [12, 24, 36, 48, 60]   # months of cumulative thermal history

# Table S2 robustness check: does the 24-month window's result hold up across
# nearby threshold choices, or is 24C a special-cased cutoff? Not a search for
# a "better" threshold -- THRESHOLD_C stays fixed at 24C regardless of outcome.
THRESHOLD_SENSITIVITY_C = [22.0, 23.0, 24.0, 25.0, 26.0]
SENSITIVITY_DOSE_WINDOW_MONTHS = 24  # the window thermal_legacy_summary.json's
                                     # own verdict found robust to both tests


def _thermal_dose(sst, assay_date, dose_window_months, thr, min_coverage=None):
    """Degree-days above `thr` over the `dose_window_months` before `assay_date`,
    normalised to a per-year rate so windows of different length are comparable.

    `min_coverage` None (Livorno): normalised on the nominal window, whatever part of it
    the daily SST covers. A number (the generic engine): the share of the window's days
    that must have a temperature, else the dose is missing (NaN); when enough are there
    the sum is scaled up to the nominal window."""
    start = assay_date - pd.DateOffset(months=dose_window_months)
    m = (sst["Datetime"] > start) & (sst["Datetime"] <= assay_date)
    exc = (sst.loc[m, "Temperature"] - thr).clip(lower=0)
    if min_coverage is None:
        return exc.sum() / dose_window_months * 12.0
    nominal = (assay_date - start).days
    covered = int(exc.notna().sum())
    if covered < min_coverage * nominal:
        return np.nan
    return exc.sum() * nominal / covered / dose_window_months * 12.0


def doses(dates, sst, dose_window_months, thr, min_coverage=None):
    """The thermal dose of each assay date (`_thermal_dose`)."""
    return dates.apply(lambda d: _thermal_dose(sst, d, dose_window_months, thr, min_coverage)).values


def detrend(x, t):
    """Residuals of x against a linear trend in t."""
    return x - np.polyval(np.polyfit(t, x, 1), t)


def _detrended_corr(x, y, t):
    rx = detrend(x, t)
    ry = detrend(y, t)
    r, p = stats.spearmanr(rx, ry)
    return float(r), float(p)


def window_row(dose, y, t):
    """The tests of one window: raw and detrended Spearman of dose and response, the
    dose-time collinearity and VIF, and the nested OLS (response ~ time vs response ~
    time + dose) with the partial p of the dose."""
    raw_r, raw_p = stats.spearmanr(dose, y)
    det_r, det_p = _detrended_corr(dose, y, t)
    collin = float(stats.spearmanr(dose, t)[0])
    # Variance inflation factor for a two-predictor (time, dose) model:
    # exact from the collinearity above, VIF = 1/(1-r^2) -- do not
    # recompute r with a different "time" (e.g. row index instead of
    # date), which shifts VIF materially.
    vif = float(np.float64(1.0) / (1.0 - collin ** 2))

    X_t = sm.add_constant(t)
    X_td = sm.add_constant(np.column_stack([t, dose]))
    r2_t = sm.OLS(y, X_t).fit().rsquared
    fit_td = sm.OLS(y, X_td).fit()
    return {
        "raw_spearman_r": float(raw_r), "raw_p": float(raw_p),
        "detrended_spearman_r": det_r, "detrended_p": det_p,
        "dose_time_collinearity": collin,
        "vif": vif,
        "r2_time_only": float(r2_t),
        "r2_time_plus_dose": float(fit_td.rsquared),
        "delta_r2": float(fit_td.rsquared - r2_t),
        "dose_coef_given_time": float(fit_td.params[2]),
        "partial_p_dose_given_time": float(fit_td.pvalues[2]),
    }


def classify(res, adverse_sign, alpha=0.05):
    """BH-FDR and Bonferroni over the windows, on both tests, and the windows robust (both
    tests clear Bonferroni in the adverse direction: more dose, worse response), suggestive
    (rank test only) and not surviving. `adverse_sign` -1 when a lower response is worse."""
    res["p_fdr"] = multipletests(res["detrended_p"], method="fdr_bh")[1]
    res["p_bonferroni"] = multipletests(res["detrended_p"], method="bonferroni")[1]
    res["partial_p_fdr"] = multipletests(res["partial_p_dose_given_time"], method="fdr_bh")[1]
    res["partial_p_bonferroni"] = multipletests(res["partial_p_dose_given_time"], method="bonferroni")[1]

    correct_sign = (adverse_sign * res["detrended_spearman_r"] > 0) & (adverse_sign * res["dose_coef_given_time"] > 0)
    rank_survives = correct_sign & (res["p_bonferroni"] < alpha)
    ols_survives = correct_sign & (res["partial_p_bonferroni"] < alpha)

    robust = sorted(int(w) for w in res.loc[rank_survives & ols_survives, "window_months"])
    suggestive = sorted(int(w) for w in res.loc[rank_survives & ~ols_survives, "window_months"])
    not_surviving = sorted(int(w) for w in res["window_months"] if w not in robust and w not in suggestive)

    if robust:
        verdict = "supported_all_windows" if not (suggestive or not_surviving) else "supported_narrow_window"
    elif suggestive:
        verdict = "suggestive_not_cross_validated"
    else:
        verdict = "consistent_but_not_separable_from_trend"
    return robust, suggestive, not_surviving, verdict


def run(response=None, results=None, window=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for thermal_legacy.csv's column below

    _, df_real, _, _ = load_data(window=window)
    real = df_real.dropna(subset=[RESPONSE_COL]).reset_index(drop=True)[["Datetime", RESPONSE_COL]]

    sst = load_sst_daily()
    sst = sst.sort_values("Datetime").reset_index(drop=True)

    t = (real["Datetime"] - real["Datetime"].min()).dt.days.values.astype(float)
    y = real[RESPONSE_COL].values

    # Output identity: rename to the display label, never RESPONSE_COL --
    # for Livorno label == "EC50", so thermal_legacy.csv is unchanged.
    out = real.rename(columns={RESPONSE_COL: label})
    rows = []
    for win in DOSE_WINDOWS_MONTHS:
        col = f"dose_{int(THRESHOLD_C)}C_{win}m"
        dose = doses(real["Datetime"], sst, win, THRESHOLD_C)
        out[col] = dose
        rows.append({"window_months": win, **window_row(dose, y, t)})

    out.to_csv(results / "thermal_legacy.csv", index=False)
    res = pd.DataFrame(rows)

    # BH-FDR and Bonferroni correction across the 5 windows — non-independent
    # tests of the same hypothesis, so no single best-looking window can be
    # reported alone (same principle as the CCF/Granger lag-family corrections
    # elsewhere in this pipeline). Applied to BOTH the rank-based detrended
    # Spearman correlation AND the parametric OLS partial p-value: a window
    # that only clears the rank test but not the parametric one (or vice
    # versa) is a fragile, method-dependent result, not a cross-validated one
    # (caught 2026-07-30 when the initial Spearman-only 36-month "survivor"
    # turned out to fail the OLS partial test even uncorrected, p=0.072).
    # Livorno's response is worse when lower (adverse sign -1): the expected sign is negative.
    robust, suggestive, not_surviving, verdict = classify(res, adverse_sign=-1, alpha=0.05)
    rows = res.to_dict("records")

    def _fmt(ws):
        return ", ".join(f"{w}m" for w in ws) if ws else "none"

    summary = {
        # A description of the method, with the threshold and the response
        # label taken from the values the computation uses -- never typed by
        # hand. The biological hypothesis behind it, and the source of the
        # threshold, are case documentation (examples/livorno_paracentrotus/NOTES.md).
        "hypothesis": (
            f"cumulative heat dose (degree-days above {THRESHOLD_C:g}C over the preceding "
            f"{', '.join(str(m) for m in DOSE_WINDOWS_MONTHS)} months) as a predictor of {label}, "
            "beyond the shared time trend"
        ),
        "threshold_C": THRESHOLD_C,
        "windows_months": DOSE_WINDOWS_MONTHS,
        "verdict": verdict,
        "windows_robust": robust,
        "windows_suggestive_rank_only": suggestive,
        "windows_not_surviving": not_surviving,
        "per_window": rows,
        "interpretation": (
            f"Windows robust to BOTH the rank-based (Spearman, detrended) and the "
            f"parametric (OLS partial) Bonferroni-corrected test, in the biologically "
            f"expected (negative) direction ({_fmt(robust)}): a genuine, "
            f"cross-validated effect of chronic heat dose on {label} beyond the shared "
            f"trend. Windows significant on the rank test alone but NOT corroborated "
            f"by the parametric partial test ({_fmt(suggestive)}) are fragile/"
            f"method-dependent and should be treated as suggestive, not established. "
            f"Windows surviving neither test ({_fmt(not_surviving)}) have dose-time "
            "collinearity high enough that the detrended residuals are mostly noise. "
            "Only claim the robust window(s) as a finding; report the suggestive ones, "
            "if any, explicitly as unconfirmed by the cross-check."
        ),
    }
    with (results / "thermal_legacy_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"✓ thermal_legacy ({THRESHOLD_C:g}C threshold, {len(DOSE_WINDOWS_MONTHS)} windows): "
          f"robust(both tests)={_fmt(robust)}  suggestive(rank-only)={_fmt(suggestive)}  "
          f"not-surviving={_fmt(not_surviving)} → {verdict}")

    run_threshold_sensitivity(results=results, window=window)  # Table S2 -- see its own docstring


def sensitivity_row(dose, t, y, dose_window_months, thr, primary):
    """detrended Spearman + nested-OLS partial test for one (window,
    threshold) pair -- the same two tests as run()'s per-window loop.
    See module docstring for the two outputs."""
    det_r, det_p = _detrended_corr(dose, y, t)
    X_td = sm.add_constant(np.column_stack([t, dose]))
    fit_td = sm.OLS(y, X_td).fit()
    return {
        "threshold_C": thr,
        "is_primary_threshold": thr == primary,
        "window_months": dose_window_months,
        "detrended_spearman_r": det_r,
        "detrended_p": det_p,
        "dose_coef_given_time": float(fit_td.params[2]),
        "partial_p_dose_given_time": float(fit_td.pvalues[2]),
    }


def _sensitivity_row(real, sst, t, y, dose_window_months, thr):
    dose = doses(real["Datetime"], sst, dose_window_months, thr)
    return sensitivity_row(dose, t, y, dose_window_months, thr, THRESHOLD_C)


def sensitivity_survival(res, adverse_sign, alpha=0.05):
    """Bonferroni over the thresholds of one window, and whether both tests clear it in the adverse direction."""
    res["p_bonferroni"] = multipletests(res["detrended_p"], method="bonferroni")[1]
    res["partial_p_bonferroni"] = multipletests(res["partial_p_dose_given_time"], method="bonferroni")[1]
    correct_sign = (adverse_sign * res["detrended_spearman_r"] > 0) & (adverse_sign * res["dose_coef_given_time"] > 0)
    res["bonferroni_survives"] = correct_sign & (res["p_bonferroni"] < alpha) & (res["partial_p_bonferroni"] < alpha)
    return res


def run_threshold_sensitivity(*, results, window=None, thresholds=THRESHOLD_SENSITIVITY_C,
                              dose_window_months=SENSITIVITY_DOSE_WINDOW_MONTHS):
    """Table S2: sweep threshold_C at the fixed 24-month window, Bonferroni-
    correcting across the len(thresholds) tests -- same "survives only if
    both the rank and the parametric test clear Bonferroni" rule run() uses
    across windows, applied here across thresholds instead."""
    _, df_real, _, _ = load_data(window=window)
    real = df_real.dropna(subset=[RESPONSE_COL]).reset_index(drop=True)[["Datetime", RESPONSE_COL]]

    sst = load_sst_daily()
    sst = sst.sort_values("Datetime").reset_index(drop=True)

    t = (real["Datetime"] - real["Datetime"].min()).dt.days.values.astype(float)
    y = real[RESPONSE_COL].values

    res = pd.DataFrame([_sensitivity_row(real, sst, t, y, dose_window_months, thr) for thr in thresholds])
    res = sensitivity_survival(res, adverse_sign=-1, alpha=0.05)

    res.to_csv(results / "thermal_threshold_sensitivity.csv", index=False)

    survived = ", ".join(f"{int(t)}C" for t in res.loc[res["bonferroni_survives"], "threshold_C"])
    print(f"✓ thermal_threshold_sensitivity ({dose_window_months}m window, {len(thresholds)} thresholds): "
          f"Bonferroni-survives={survived or 'none'}")


# --- the generic engine (M1.9, ADR-0025, PROVISIONAL choices of M1-9-METODO §13) ------------------------------------------

MIN_ASSAYS = 30          # assays with the window covered: OLS with 3 parameters and a detrended Spearman need this many
MIN_YEARS_ABOVE = 2      # distinct years with a day above the threshold: otherwise the dose is 0 almost everywhere


def climatology_mmm(sst, baseline):
    """The maximum of the monthly-mean climatology (MMM) of the daily SST over the baseline years: for each calendar month
    the mean of its monthly means, then the largest of the twelve (the reference value of NOAA Coral Reef Watch, Liu et al.
    2003; the dose here is not their Degree Heating Weeks). Returns (MMM, its calendar month, the twelve monthly means);
    None when a calendar month has no value."""
    b = sst[(sst["Datetime"].dt.year >= baseline[0]) & (sst["Datetime"].dt.year <= baseline[1])].dropna(subset=["Temperature"])
    monthly = b.groupby([b["Datetime"].dt.year.rename("year"), b["Datetime"].dt.month.rename("month")])["Temperature"].mean()
    clim = monthly.groupby(level="month").mean()
    if len(clim) < 12:
        return None
    return float(clim.max()), int(clim.idxmax()), {int(m): float(v) for m, v in clim.items()}


def years_above(sst, thr, start, end, start_month: int = 1):
    """The heatwave years (from `start_month`, study_frames.heatwave_year; with 1 the calendar years) with at least one day
    above `thr` in (start, end]."""
    from .study_frames import heatwave_year
    s = sst[(sst["Datetime"] > start) & (sst["Datetime"] <= end)]
    return sorted(int(y) for y in heatwave_year(s.loc[s["Temperature"] > thr, "Datetime"], start_month).unique())


def engine_tests(dose, y, t):
    """The two tests of the generic engine, with p values that allow for autocorrelation (Livorno's ordinary ones reject
    far more than alpha under an autocorrelated null): the detrended Spearman with its p from the effective number of
    pairs (Pyper & Peterman 1998, `correlations.spearman_effective`), and the partial coefficient of the dose given time in
    a regression with AR(1) errors (feasible GLS, statsmodels GLSAR, iterated), on the measured months in date order."""
    from .correlations import spearman_effective
    rank = spearman_effective(detrend(dose, t), detrend(y, t))
    fit = sm.GLSAR(y, sm.add_constant(np.column_stack([t, dose])), rho=1).iterative_fit(maxiter=10)
    return {"detrended_spearman_r": rank["spearman_r"], "detrended_p": rank["p_value"], "detrended_n_eff": rank["n_eff"],
            "dose_coef_given_time": float(fit.params[2]), "partial_p_dose_given_time": float(fit.pvalues[2]),
            "ar1_rho": float(fit.model.rho[0])}


def opposite_windows(res, adverse_sign, alpha):
    """The windows where a test clears Bonferroni with more dose going with a BETTER response (the other way round)."""
    wrong_rank = (adverse_sign * res["detrended_spearman_r"] < 0) & (res["p_bonferroni"] < alpha)
    wrong_partial = (adverse_sign * res["dose_coef_given_time"] < 0) & (res["partial_p_bonferroni"] < alpha)
    return sorted(int(w) for w in res.loc[wrong_rank | wrong_partial, "window_months"])


def engine_classify(res, adverse_sign, alpha):
    """The windows of the generic engine in one bucket each (ADR-0025, F5 and N2 of 31/12), and the verdict. Bonferroni (and BH)
    over the windows on both tests (`classify`, Livorno's function, unchanged). A window is
    - robust: both tests clear Bonferroni, both estimates in the adverse direction (more dose, worse response);
    - rank test only / partial test only: one clears it, both estimates in the adverse direction;
    - opposite: a test clears it with its estimate the other way round (more dose, better response);
    - sign disagreement: a test clears it in the adverse direction while the other's estimate goes the other way, not
      significantly;
    - not surviving: the rest.
    Verdict, in this order: `mixed_directions` (a window holds in the adverse direction, with one test or both, and another is
    significant in the opposite one: the windows are nested, so that is a warning), `robust_in_every_window`,
    `robust_in_some_windows`, `one_test_only` (rank-only windows and partial-only windows), `rank_test_only`,
    `partial_test_only`, `significant_in_the_opposite_direction`, `tests_disagree_in_sign`, `no_window_significant`."""
    classify(res, adverse_sign, alpha)                          # adds the BH and Bonferroni columns
    up_r = adverse_sign * res["detrended_spearman_r"] > 0
    up_c = adverse_sign * res["dose_coef_given_time"] > 0
    rank_sig, part_sig = res["p_bonferroni"] < alpha, res["partial_p_bonferroni"] < alpha
    windows = lambda mask: sorted(int(w) for w in res.loc[mask, "window_months"])
    robust = windows(up_r & up_c & rank_sig & part_sig)
    rank_only = windows(up_r & up_c & rank_sig & ~part_sig)
    partial_only = windows(up_r & up_c & part_sig & ~rank_sig)
    opposite = opposite_windows(res, adverse_sign, alpha)
    down_r = adverse_sign * res["detrended_spearman_r"] < 0           # strictly the other way: 0 or NaN is neither
    down_c = adverse_sign * res["dose_coef_given_time"] < 0
    disagree = [w for w in windows((up_r & rank_sig & down_c) | (up_c & part_sig & down_r)) if w not in opposite]
    taken = set(robust) | set(rank_only) | set(partial_only) | set(opposite) | set(disagree)
    not_surviving = sorted(int(w) for w in res["window_months"] if int(w) not in taken)
    if (robust or rank_only or partial_only) and opposite:
        verdict = "mixed_directions"
    elif robust:
        verdict = "robust_in_every_window" if len(robust) == len(res) else "robust_in_some_windows"
    elif rank_only and partial_only:
        verdict = "one_test_only"
    elif rank_only:
        verdict = "rank_test_only"
    elif partial_only:
        verdict = "partial_test_only"
    elif opposite:
        verdict = "significant_in_the_opposite_direction"
    elif disagree:
        verdict = "tests_disagree_in_sign"
    else:
        verdict = "no_window_significant"
    return {"verdict": verdict, "windows_robust": robust, "windows_suggestive_rank_only": rank_only,
            "windows_partial_only": partial_only, "windows_opposite_direction": opposite,
            "windows_sign_disagreement": disagree, "windows_not_surviving": not_surviving}


def run_in_study(run):
    """The generic engine: the cumulative thermal dose above the study's threshold over each declared trailing window,
    against the response, beyond the shared time trend. The threshold is declared (`analysis.thermal_dose.threshold`), by
    default the site's MMM of the baseline (not a threshold of the species). A dose is missing when the daily SST covers
    less than `min_window_coverage` of its window; a window is tested on the assays where it is covered, with at least
    MIN_ASSAYS of them. Two tests per window (`engine_tests`), Bonferroni and BH over the windows tested; robust only when
    both clear Bonferroni with more dose going with a worse response (the study's adverse direction); a window that clears
    it the other way round is said as such. The thresholds around it (`sensitivity_offsets_degC`) at every window tested:
    descriptive. It needs the SST above the threshold in MIN_YEARS_ABOVE distinct heatwave years (study_frames.heatwave_year_start:
    one summer across the new year counts once); `years_above_threshold` holds their labels."""
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note, year_label
    cfg = run.spec.analysis.thermal_dose
    sign = run.adverse_sign
    clim = run.spec.mhw_climatology
    baseline = (clim.baseline_start_year, clim.baseline_end_year)
    sst = run.frames.sst_daily.sort_values("Datetime").reset_index(drop=True)
    real = run.frames.real.dropna(subset=["response"]).reset_index(drop=True)[["Datetime", "response"]]
    if len(real) < MIN_ASSAYS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_ASSAYS} months with a measured response, and the study has {len(real)}")

    threshold = cfg.threshold
    if threshold.method == "climatology_mmm":
        mmm = climatology_mmm(sst, baseline)
        if mmm is None:
            raise AnalysisNotApplicable(f"the daily SST of the baseline {baseline[0]}–{baseline[1]} does not cover every calendar "
                                        "month, so its monthly climatology has no maximum")
        thr = mmm[0] + threshold.offset_degC
        threshold_doc = {"method": "climatology_mmm", "offset_degC": threshold.offset_degC, "baseline": list(baseline),
                         "mmm_degC": mmm[0], "warmest_month": mmm[1], "monthly_climatology_degC": mmm[2]}
    else:
        thr = threshold.value_degC
        threshold_doc = {"method": "declared", "value_degC": threshold.value_degC, "source": threshold.source}

    longest = max(cfg.windows_months)
    start = run.year_start[0]                   # distinct heatwave years: one summer across the new year is one
    above = years_above(sst, thr, real["Datetime"].min() - pd.DateOffset(months=longest), real["Datetime"].max(), start)
    if len(above) < MIN_YEARS_ABOVE:
        raise AnalysisNotApplicable(f"the daily SST goes above the threshold ({thr:.2f} °C) in {len(above)} heatwave year(s) of "
                                    f"the period the windows cover, fewer than {MIN_YEARS_ABOVE}: the dose would be 0 almost everywhere")
    if start != 1:
        above = [year_label(y, start) for y in above]

    t = (real["Datetime"] - real["Datetime"].min()).dt.days.values.astype(float)
    y = real["response"].values
    out = real.rename(columns={"response": run.response.label})
    rows, not_tested, covered = [], [], {}
    for win in cfg.windows_months:
        dose = doses(real["Datetime"], sst, win, thr, cfg.min_window_coverage)
        out[f"dose_{win}m"] = dose
        ok = ~np.isnan(dose)
        if ok.sum() < MIN_ASSAYS:
            not_tested.append({"window_months": win, "n": int(ok.sum()),
                               "reason": f"fewer than {MIN_ASSAYS} measured months with the window covered by the daily SST ({int(ok.sum())})"})
            continue
        if np.unique(dose[ok]).size < 2:
            not_tested.append({"window_months": win, "n": int(ok.sum()), "reason": "the dose is the same in every measured month"})
            continue
        covered[win] = ok
        row = window_row(dose[ok], y[ok], t[ok])             # raw correlation, collinearity, VIF, R² (descriptive)
        row["ols_slope_given_time"] = row["dose_coef_given_time"]      # the slope of the detrended scatter (Frisch-Waugh-Lovell)
        row.update(engine_tests(dose[ok], y[ok], t[ok]))
        rows.append({"window_months": win, "n": int(ok.sum()), **row})
        # the residuals of the scatter of the panel, on the assays of this window
        out[f"dose_detrended_{win}m"] = np.nan
        out[f"response_detrended_{win}m"] = np.nan
        out.loc[ok, f"dose_detrended_{win}m"] = detrend(dose[ok], t[ok])
        out.loc[ok, f"response_detrended_{win}m"] = detrend(y[ok], t[ok])
    if not rows:
        raise AnalysisNotApplicable("no window can be tested: " + "; ".join(f"{w['window_months']} months: {w['reason']}" for w in not_tested))

    res = pd.DataFrame(rows)
    alpha = run.spec.analysis.alpha
    buckets = engine_classify(res, sign, alpha)
    opposite, partial_only, disagree = (buckets[k] for k in ("windows_opposite_direction", "windows_partial_only",
                                                             "windows_sign_disagreement"))

    sens_rows = []
    for win, ok in covered.items():
        part = []
        for off in cfg.sensitivity_offsets_degC:
            dose = doses(real["Datetime"], sst, win, thr + off, cfg.min_window_coverage)[ok]
            if np.unique(dose).size < 2:
                part.append({"threshold_C": thr + off, "offset_degC": off, "is_primary_threshold": off == 0, "window_months": win,
                             "n": int(ok.sum()), "detrended_spearman_r": np.nan, "detrended_p": np.nan,
                             "dose_coef_given_time": np.nan, "partial_p_dose_given_time": np.nan})
                continue
            r = engine_tests(dose, y[ok], t[ok])
            part.append({"threshold_C": thr + off, "offset_degC": off, "is_primary_threshold": off == 0, "window_months": win,
                         "n": int(ok.sum()), **{k: r[k] for k in ("detrended_spearman_r", "detrended_p", "dose_coef_given_time",
                                                                  "partial_p_dose_given_time")}})
        tab = pd.DataFrame(part)
        tested = tab["detrended_p"].notna()
        if tested.any():
            sub = sensitivity_survival(tab.loc[tested].copy(), sign, alpha)
            tab = tab.join(sub[["p_bonferroni", "partial_p_bonferroni", "bonferroni_survives"]])
        else:
            tab = tab.assign(p_bonferroni=np.nan, partial_p_bonferroni=np.nan, bonferroni_survives=False)
        tab["bonferroni_survives"] = tab["bonferroni_survives"].fillna(False).astype(bool)
        sens_rows.append(tab)
    sens = pd.concat(sens_rows, ignore_index=True)
    sens = sens[["window_months", "offset_degC", "threshold_C", "is_primary_threshold", "n", "detrended_spearman_r", "detrended_p",
                 "dose_coef_given_time", "partial_p_dose_given_time", "p_bonferroni", "partial_p_bonferroni", "bonferroni_survives"]]
    n_sens = int(2 * sens["detrended_p"].notna().sum())

    performed = 2 * len(rows)
    summary = {
        "response_label": run.response.label, "response_unit": run.response.unit,
        "adverse_direction": run.response.adverse_direction,
        "threshold_C": thr, "threshold": threshold_doc,
        "windows_months": list(cfg.windows_months), "windows_tested": [int(r["window_months"]) for r in rows],
        "windows_not_tested": not_tested,
        "min_window_coverage": cfg.min_window_coverage, "alpha": alpha,
        "rank_test": "detrended Spearman, p from the effective number of pairs (Pyper & Peterman 1998)",
        "partial_test": "coefficient of the dose given time, regression with AR(1) errors (GLSAR, iterated)",
        "years_above_threshold": above, "n_assays": int(len(real)),
        **buckets,
        "per_window": res.to_dict("records"),
        "tests": {"declared": 2 * len(cfg.windows_months), "performed": performed,
                  "not_performed": [{"window_months": w["window_months"], "reason": w["reason"]} for w in not_tested],
                  "families": [
                      {"name": "detrended Spearman of dose and response (effective number of pairs)", "tests": len(rows),
                       "inferential": True, "correction": "Bonferroni and Benjamini-Hochberg over the windows"},
                      {"name": "partial p of the dose given time (AR(1) errors)", "tests": len(rows), "inferential": True,
                       "correction": "Bonferroni and Benjamini-Hochberg over the windows"},
                      {"name": "threshold sensitivity", "tests": n_sens, "inferential": False,
                       "correction": "Bonferroni over the thresholds of each window"}]},
    }
    out.to_csv(run.out / "thermal_legacy.csv", index=False)
    (run.out / "thermal_legacy_summary.json").write_text(json.dumps(summary, indent=2))
    sens.to_csv(run.out / "thermal_threshold_sensitivity.csv", index=False)

    if threshold.method == "climatology_mmm":
        how = f"the maximum of the monthly climatology of {baseline[0]}–{baseline[1]} ({threshold_doc['mmm_degC']:.2f} °C)"
        if threshold.offset_degC:
            how += f" {threshold.offset_degC:+g} °C"
    else:
        how = "declared by the study"
    notes = [f"Threshold {thr:.2f} °C: {how}."]
    notes += [Note(f"Window of {w['window_months']} months not tested: {w['reason']}.", "data") for w in not_tested]
    notes.append(Note("Both p values allow for autocorrelation (effective number of pairs; AR(1) errors) on the measured months in "
                      "date order: with months missing between them they are approximate.", "data"))
    if opposite:
        notes.append("Significant in the opposite direction (more heat with a better response): "
                     + ", ".join(f"{w} months" for w in opposite) + ".")
    if partial_only:
        notes.append("Only the partial test (dose given time, AR(1) errors) holds after the correction, not the rank test: "
                     + ", ".join(f"{w} months" for w in partial_only) + ".")
    if disagree:
        notes.append("One test holds after the correction while the other's estimate goes the other way: "
                     + ", ".join(f"{w} months" for w in disagree) + ".")
    notes.append(f"The threshold sensitivity adds {n_sens} descriptive tests, not counted above.")
    return AnalysisOutcome(files=["thermal_legacy.csv", "thermal_legacy_summary.json", "thermal_threshold_sensitivity.csv"],
                           tests=performed, notes=notes)


if __name__ == "__main__":
    run()
