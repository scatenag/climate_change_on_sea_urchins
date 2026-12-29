"""
Annual lagged MHW → EC50 analysis: the one MHW signal that survives detrending.

EXPLORATORY / HYPOTHESIS-GENERATING — read the caveats before citing.

Most apparent MHW–EC50 coupling is a shared secular trend (see thermal_legacy,
regime_shift): raw correlations are strong but collapse once the trend is removed,
and Convergent Cross Mapping does not converge. One exception survives, and only at
a specific scale: the *duration* of heatwave exposure in the PREVIOUS year
(total MHW days, lag 1 yr) predicts the annual-mean EC50 after linear detrending of
both series. The *count* of events (event_count) shows nothing — it is exposure
duration, not event number, and with a ~1-year carry-over consistent with heat
stress during one season degrading the gametes maturing for the next.

This reconciles with the independent 2025 experiment that found NO acute MHW effect
on metal tolerance: that tested the ACUTE effect (a heatwave during the assay); this
is a DELAYED carry-over, a different mechanism the experiment did not probe.

Honest strength (all reported in the summary):
  + survives detrending (Spearman), robust to leave-one-year-out jackknife,
    direction is asymmetric (MHW→EC50, not EC50→MHW);
  - Pearson is weak (rank-driven, not linear), does NOT survive Benjamini-Hochberg
    FDR across the 4×4 predictor×lag grid, n≈22, CCM negative.
Verdict: a suggestive, pre-registration-worthy hypothesis, NOT a demonstrated effect.

Outputs:
    results/mhw_lag_annual.csv          — full predictor×lag grid (raw + detrended)
    results/mhw_lag_annual_summary.json — best signal, robustness battery, verdict
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .common import load_data, default_results_dir, RESPONSE_COL, load_mhw_annual, default_response_spec

PREDICTORS = ["event_count", "total_mhw_days", "cum_intensity_sum", "max_intensity"]
LAGS = [0, 1, 2, 3]
YEAR_MIN, YEAR_MAX = 2004, 2025   # drop incomplete 2003 / partial 2026


MIN_PAIRS = 8                     # a cell of the grid with fewer years is not tested


def _detrend(s: pd.Series) -> pd.Series:
    return pd.Series(s.values - np.polyval(np.polyfit(s.index.values, s.values, 1), s.index.values),
                     index=s.index)


def _lagged(s: pd.Series, lag: int) -> pd.Series:
    """A series indexed by year moved `lag` years later: the value of year t-lag at year t. By the year, not by the row, so
    that a missing year is never filled by the one beyond it."""
    out = s.copy()
    out.index = out.index + lag
    return out


def _pairs(response: pd.Series, metric: pd.Series, lag: int, years) -> pd.DataFrame:
    """The response of year t (`ec`) next to the metric of year t-lag (`m`), for the years t in `years` where both exist."""
    j = pd.concat([response.rename("ec"), _lagged(metric, lag).rename("m")], axis=1).dropna()
    return j[j.index.isin(years)]


def lag_grid(response: pd.Series, annual: pd.DataFrame, predictors, lags, years, min_pairs: int) -> pd.DataFrame:
    """Spearman between the annual response (by year) and each annual heatwave metric lagged 0..k years, raw and after
    removing the linear trend of both; Benjamini-Hochberg over the detrended p of the cells tested (a cell with fewer than
    `min_pairs` years is not)."""
    rows = []
    for pred in predictors:
        for lag in lags:
            j = _pairs(response, annual[pred], lag, years)
            if len(j) < min_pairs:
                continue
            rr, pr = stats.spearmanr(j["ec"], j["m"])
            jd = pd.DataFrame({"ec": _detrend(j["ec"]), "m": _detrend(j["m"])})
            rd, pd_ = stats.spearmanr(jd["ec"], jd["m"])
            rows.append({"predictor": pred, "lag_years": lag, "n": len(j),
                         "rho_raw": float(rr), "p_raw": float(pr),
                         "rho_detrended": float(rd), "p_detrended": float(pd_)})

    grid = pd.DataFrame(rows, columns=["predictor", "lag_years", "n", "rho_raw", "p_raw", "rho_detrended", "p_detrended"])
    # Benjamini-Hochberg FDR across the whole detrended grid (a cell whose p cannot be computed, a constant metric, is not in it)
    ok = grid["p_detrended"].notna()
    grid["p_detrended_fdr"] = np.nan
    if ok.any():
        grid.loc[ok, "p_detrended_fdr"] = multipletests(grid.loc[ok, "p_detrended"], method="fdr_bh")[1]
    return grid


def best_signal(grid: pd.DataFrame, adverse_sign: int):
    """The cell with the smallest detrended p among those where more heatwave exposure goes with a worse response
    (`adverse_sign` * rho > 0: rho < 0 when a lower response is worse); None when no cell goes that way."""
    cand = grid[adverse_sign * grid["rho_detrended"] > 0].sort_values("p_detrended")
    return cand.iloc[0] if len(cand) else None


def robustness(response: pd.Series, annual: pd.DataFrame, predictor: str, lag: int, years) -> dict:
    """Checks on one cell, all on the same data that chose it: Pearson on the detrended series, the leave-one-year-out
    p values, and the reverse direction (the response of year t-lag against the metric of year t)."""
    j = _pairs(response, annual[predictor], lag, years)
    ecr, mr = _detrend(j["ec"]), _detrend(j["m"])
    pear_r, pear_p = stats.pearsonr(ecr, mr)
    # jackknife
    jack_ps = []
    for drop in j.index:
        s = j.drop(drop)
        jack_ps.append(stats.spearmanr(_detrend(s["ec"]), _detrend(s["m"]))[1])
    jack_ps = np.array(jack_ps)
    # reverse direction: does the response at t-lag predict the metric at t?
    jr = pd.concat([annual[predictor].rename("m"), _lagged(response, lag).rename("ec")], axis=1).dropna()
    jr = jr[jr.index.isin(years)]
    rev_r, rev_p = stats.spearmanr(_detrend(jr["m"]), _detrend(jr["ec"]))
    return {"pairs": j, "residuals": pd.DataFrame({"ec": ecr, "m": mr}), "pearson_r": pear_r, "pearson_p": pear_p,
            "jackknife_p": jack_ps, "reverse_r": rev_r, "reverse_p": rev_p}


def verdict_of(p: float, p_fdr: float, alpha: float) -> str:
    return ("confirmatory_survives_fdr" if p_fdr < alpha
            else "exploratory_suggestive" if p < alpha
            else "no_signal_beyond_trend")


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for output text below
    _, df_real, _, _ = load_data()
    real = df_real.dropna(subset=[RESPONSE_COL])
    ec = real.assign(y=real["Datetime"].dt.year).groupby("y")[RESPONSE_COL].mean()
    ann = load_mhw_annual().set_index("year")
    years = range(YEAR_MIN, YEAR_MAX + 1)

    grid = lag_grid(ec, ann, PREDICTORS, LAGS, years, MIN_PAIRS)
    grid.to_csv(results / "mhw_lag_annual.csv", index=False)

    # Best signal = smallest detrended p among the biologically expected (negative) ones
    best = best_signal(grid, -1)

    # --- robustness battery on the best signal ---
    rob = robustness(ec, ann, best["predictor"], int(best["lag_years"]), years)
    pear_r, pear_p, jack_ps = rob["pearson_r"], rob["pearson_p"], rob["jackknife_p"]
    rev_r, rev_p = rob["reverse_r"], rob["reverse_p"]

    best_fdr = float(grid.loc[best.name, "p_detrended_fdr"])
    survives_fdr = bool(best_fdr < 0.05)
    verdict = verdict_of(float(best["p_detrended"]), best_fdr, 0.05)

    count_lag1_p = float(
        grid[(grid.predictor == "event_count") & (grid.lag_years == 1)]["p_detrended"].iloc[0])
    summary = {
        "best_signal": {
            "predictor": best["predictor"], "lag_years": int(best["lag_years"]), "n": int(best["n"]),
            "rho_detrended_spearman": float(best["rho_detrended"]),
            "p_detrended_spearman": float(best["p_detrended"]),
            "p_detrended_fdr_bh": best_fdr,
        },
        "robustness": {
            "pearson_r": float(pear_r), "pearson_p": float(pear_p),
            "jackknife_p_min": float(jack_ps.min()), "jackknife_p_max": float(jack_ps.max()),
            "jackknife_frac_below_0p05": float((jack_ps < 0.05).mean()),
            "reverse_direction_rho": float(rev_r), "reverse_direction_p": float(rev_p),
        },
        "event_count_lag1_detrended_p": count_lag1_p,
        "verdict": verdict,
        # Generated from the values computed above: a fixed conclusion could
        # contradict them on other data.
        "interpretation": (
            f"Strongest detrended association: {best['predictor']} lagged "
            f"{int(best['lag_years'])} yr with annual {label} (Spearman "
            f"rho={best['rho_detrended']:.2f}, p={best['p_detrended']:.3f}; BH-FDR-adjusted "
            f"p={best_fdr:.3f} across the {len(grid)}-test grid, "
            f"{'survives' if survives_fdr else 'does not survive'} FDR). event_count at lag 1: "
            f"detrended p={count_lag1_p:.3f}. Leave-one-year-out jackknife: "
            f"{(jack_ps < 0.05).mean() * 100:.0f}% of p-values below 0.05. Pearson on the "
            f"detrended series: r={pear_r:.2f}, p={pear_p:.3f}. Reverse direction ({label} "
            f"leading MHW): rho={rev_r:.2f}, p={rev_p:.3f}. Verdict: {verdict}."
        ),
    }
    with (results / "mhw_lag_annual_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"✓ mhw_lag_annual: best = {best['predictor']} lag {int(best['lag_years'])}yr "
          f"(detrended rho={best['rho_detrended']:.2f}, p={best['p_detrended']:.3f}, "
          f"FDR={best_fdr:.2f}); jackknife {(jack_ps<0.05).mean()*100:.0f}% <0.05; "
          f"Pearson p={pear_p:.2f} → {verdict}")


# ── The generic engine (M1.9; choices of M1-9-METODO §10, PROVISIONAL) ──────

MIN_YEARS = 12


def response_years(real: pd.DataFrame, complete: set, min_months: int, declared, start_month: int = 1) -> tuple[pd.Series, list[dict]]:
    """The annual response (mean of the real measurements of each heatwave year, from `start_month`) on the years that count:
    the daily SST covers the year in full, the year has at least `min_months` measured months, and it is within the declared
    years if any. The other years with a measurement, each with its reason."""
    from .study_frames import heatwave_year
    year = heatwave_year(real["Datetime"], start_month)
    counts = real.groupby(year)[RESPONSE_COL].count()
    means = real.groupby(year)[RESPONSE_COL].mean()
    used, left = [], []
    for y in sorted(int(x) for x in counts.index):
        if declared is not None and not declared[0] <= y <= declared[1]:
            left.append({"year": y, "reason": "outside the declared years"})
        elif y not in complete:
            left.append({"year": y, "reason": "the daily temperature does not cover it in full"})
        elif counts[y] < min_months:
            left.append({"year": y, "reason": f"{int(counts[y])} measured month{'s' if counts[y] != 1 else ''}, fewer than {min_months}"})
        else:
            used.append(y)
    return means.loc[used], left


def run_in_study(run):
    """The generic engine (M1.9): the four annual heatwave metrics of the complete years (`study_frames.complete_years`: 0
    events in a quiet year) against the annual response lagged 0..`analysis.annual.max_lag_years`, on the series without
    their linear trend, with Benjamini-Hochberg over the grid. The strongest cell is searched in the adverse direction of the
    study only (more exposure, worse response); when no cell goes that way it is said, not forced. Writes `mhw_lag_annual.csv`
    and `mhw_lag_annual_summary.json` (with the years used and left out, and the pairs of the strongest cell)."""
    from .study_frames import (AnalysisNotApplicable, AnalysisOutcome, Note, annual_by_heatwave_year, complete_years, min_detectable_r,
                               year_note)
    f, spec, alpha = run.frames, run.spec.analysis.annual, run.spec.analysis.alpha
    if f.events.empty:      # every metric would be 0 in every year: nothing to correlate
        raise AnalysisNotApplicable("it needs heatwave events, and the study has none")
    start, basis = run.year_start
    annual = complete_years(annual_by_heatwave_year(f.events, start), f.sst_daily, start).set_index("year")
    response, left = response_years(f.real, set(annual.index), spec.min_response_months, spec.years, start)
    if len(response) < MIN_YEARS:
        raise AnalysisNotApplicable(
            f"it needs at least {MIN_YEARS} complete years with at least {spec.min_response_months} measured months of the "
            f"response, and the study has {len(response)}")
    years = [int(y) for y in response.index]
    lags = list(range(spec.max_lag_years + 1))
    grid = lag_grid(response, annual, PREDICTORS, lags, years, MIN_PAIRS)
    done = grid["p_detrended"].notna()
    not_performed = [{"predictor": r.predictor, "lag_years": int(r.lag_years), "n": int(r.n),
                      "reason": "the metric (or the response) is the same in every year"} for r in grid[~done].itertuples()]
    grid = grid[done].reset_index(drop=True)
    tested = set(zip(grid["predictor"], grid["lag_years"])) | {(x["predictor"], x["lag_years"]) for x in not_performed}
    for pred in PREDICTORS:
        for lag in lags:
            if (pred, lag) not in tested:
                n = len(_pairs(response, annual[pred], lag, years))
                not_performed.append({"predictor": pred, "lag_years": lag, "n": n, "reason": f"fewer than {MIN_PAIRS} years ({n})"})
    grid["min_detectable_r"] = [min_detectable_r(int(n), alpha) for n in grid["n"]]
    best = best_signal(grid, run.adverse_sign)
    summary = {"years_used": years, "years_left_out": left, "min_response_months": spec.min_response_months,
               "max_lag_years": spec.max_lag_years, "declared_years": None if spec.years is None else list(spec.years),
               "year_start_month": start, "year_start_basis": basis,
               "predictors": PREDICTORS, "min_pairs": MIN_PAIRS, "alpha": alpha, "tests": int(len(grid)),
               "not_performed": not_performed, "correction": "Benjamini-Hochberg over the cells tested",
               "adverse_direction": run.response.adverse_direction, "best_signal": None, "robustness": None, "pairs": [],
               "verdict": "no_association_in_the_adverse_direction" if len(grid) else "nothing_tested"}
    notes = year_note(run)
    if best is not None:
        lag = int(best["lag_years"])
        rob = robustness(response, annual, best["predictor"], lag, years)
        jack = rob["jackknife_p"]
        summary["best_signal"] = {
            "predictor": best["predictor"], "lag_years": lag, "n": int(best["n"]),
            "rho_detrended_spearman": float(best["rho_detrended"]), "p_detrended_spearman": float(best["p_detrended"]),
            "p_detrended_fdr_bh": float(best["p_detrended_fdr"]), "min_detectable_r": min_detectable_r(int(best["n"]), alpha)}
        summary["robustness"] = {
            "pearson_r": float(rob["pearson_r"]), "pearson_p": float(rob["pearson_p"]),
            "jackknife_p_min": float(jack.min()), "jackknife_p_max": float(jack.max()),
            "jackknife_frac_below_alpha": float((jack < alpha).mean()),
            "reverse_direction_rho": float(rob["reverse_r"]), "reverse_direction_p": float(rob["reverse_p"]),
            "after_selection": True}
        pairs, res = rob["pairs"], rob["residuals"]
        summary["pairs"] = [{"year": int(y), "predictor_year": int(y) - lag, "predictor": float(pairs.loc[y, "m"]),
                             "response": float(pairs.loc[y, "ec"]), "predictor_residual": float(res.loc[y, "m"]),
                             "response_residual": float(res.loc[y, "ec"])} for y in pairs.index]
        summary["verdict"] = verdict_of(float(best["p_detrended"]), float(best["p_detrended_fdr"]), alpha)
        notes.append(Note(f"the strongest cell is chosen among {len(grid)} on the same data: its checks (Pearson, leave-one-year-out, "
                          "reverse direction) are descriptive, not an independent confirmation", "exploratory"))
    elif len(grid):
        notes.append("no cell goes in the adverse direction (more heatwave exposure with a worse response): no strongest cell")
    if left:
        notes.append(Note(f"{len(left)} year{'s' if len(left) != 1 else ''} with measurements left out (incomplete temperature, "
                          "too few measured months, or outside the declared years)", "data"))
    if not_performed:
        notes.append(Note(f"{len(not_performed)} of {len(PREDICTORS) * len(lags)} cells not tested", "data"))
    grid.to_csv(run.out / "mhw_lag_annual.csv", index=False)
    (run.out / "mhw_lag_annual_summary.json").write_text(json.dumps(summary, indent=2))
    return AnalysisOutcome(files=["mhw_lag_annual.csv", "mhw_lag_annual_summary.json"], tests=int(len(grid)), notes=notes)


if __name__ == "__main__":
    run()
