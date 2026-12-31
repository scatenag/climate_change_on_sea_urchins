"""
Changepoint (QLR/AR(1), qlr_ar1_changepoint() from changepoint.py, unchanged)
on an annual MHW-exposure series, computed for every combination of two
series definitions and several year ranges:
  - composite_zscore_4_descriptors: the mean of the per-year z-scores of the
    four annual MHW descriptors (event_count, total_mhw_days, max_intensity,
    cum_intensity_sum), z-scored within the year range;
  - total_mhw_days_only: total MHW days per year.
Every variant is reported side by side; none is marked as primary.

Why this module exists, what it was compared against and what that
comparison found are case documentation, not module output: see
examples/livorno_paracentrotus/NOTES.md.

Output: results/<study_id>/mhw_annual_changepoint.json
"""
import json

import numpy as np
import pandas as pd

from .changepoint import DEFAULT_B, DEFAULT_SEED, TRIM, qlr_ar1_changepoint
from .common import default_results_dir, load_mhw_annual

# Not run for temporal windows (V2.2): this module iterates its own fixed
# year ranges (YEAR_RANGES below), which a window would contradict.
SUPPORTS_WINDOW = False
WINDOW_UNSUPPORTED_REASON = (
    "mhw_annual_changepoint: iterates its own fixed year ranges, which a temporal window "
    "would contradict"
)

# The four annual MHW descriptors section 2.3.3 defines (same columns
# mhw_lag_annual.py's PREDICTORS sweeps individually over lags).
DESCRIPTOR_COLS = ["event_count", "total_mhw_days", "max_intensity", "cum_intensity_sum"]

# Every year range tried, in a fixed alphabetical-by-label order -- not an
# order of preference. "2004-2025" happens to be the range
# mhw_lag_annual.py already uses elsewhere in this pipeline (excludes 2003
# as incomplete, 2026 as still in progress); it is listed here on equal
# footing with the rest, not singled out.
YEAR_RANGES = {
    "2003-2025": (2003, 2025),
    "2003-2026": (2003, 2026),
    "2004-2025": (2004, 2025),
    "2004-2026": (2004, 2026),
}



def _composite_zscore(ann, lo, hi):
    sub = ann.loc[lo:hi, DESCRIPTOR_COLS]
    z = (sub - sub.mean()) / sub.std(ddof=1)
    return z.mean(axis=1)


def _variant(series, metric_label, range_label, B, seed):
    res = qlr_ar1_changepoint(series.values, trim=TRIM, B=B, seed=seed)
    years = series.index
    return {
        "metric": metric_label,
        "year_range": range_label,
        "n": res["n"],
        "phi": res["phi"],
        "F_max": res["F_max"],
        "break_year": int(years[res["break_index"]]),
        "bootstrap_p": res["p_value"],
        "ci90_lo_year": int(years[res["ci90_lo_index"]]),
        "ci90_hi_year": int(years[res["ci90_hi_index"]]),
        "B": res["B"],
        "seed": res["seed"],
        "trim": TRIM,
    }


def run(B=DEFAULT_B, seed=DEFAULT_SEED, results=None):
    results = results if results is not None else default_results_dir()
    ann = load_mhw_annual().set_index("year")

    variants = []
    # Metrics and ranges are each iterated in a fixed, non-suggestive order
    # (alphabetical); nothing here ranks or recommends a variant.
    for metric_label in ("composite_zscore_4_descriptors", "total_mhw_days_only"):
        for range_label in sorted(YEAR_RANGES):
            lo, hi = YEAR_RANGES[range_label]
            if metric_label == "composite_zscore_4_descriptors":
                series = _composite_zscore(ann, lo, hi)
            else:
                series = ann.loc[lo:hi, "total_mhw_days"]
            variants.append(_variant(series, metric_label, range_label, B, seed))

    # Output: values computed in this run and a method description only.
    # What this module was written to reproduce, and what the comparison
    # found, is case documentation (examples/livorno_paracentrotus/NOTES.md).
    summary = {
        "variants": variants,
        "note": (
            "Every (metric, year range) variant is reported side by side, in a "
            "fixed alphabetical order; none is marked as primary or preferred."
        ),
    }

    with (results / "mhw_annual_changepoint.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"✓ mhw_annual_changepoint: {len(variants)} variants computed")


# --- the generic engine (M1.9, family F3; choices PROVISIONAL in ADR-0025) ---------------------------------------------

MIN_YEARS = 15      # with trim 0.15, about 10 candidate years are left
METRICS = ("composite_zscore_4_descriptors", "total_mhw_days_only")


def annual_table(frames, start_month: int) -> pd.DataFrame:
    """The complete heatwave years of the study, from `start_month` (study_frames.annual_by_heatwave_year and
    complete_years), with every descriptor as a column, also when the site had no heatwave at all: then the counts are 0 and
    the intensities missing."""
    from .study_frames import annual_by_heatwave_year, complete_years
    ann = annual_by_heatwave_year(frames.events, start_month)
    if "year" not in ann.columns:
        ann = pd.DataFrame({"year": pd.Series(dtype=int)})
    out = complete_years(ann, frames.sst_daily, start_month)
    for c in DESCRIPTOR_COLS:
        if c not in out.columns:
            out[c] = 0.0 if c != "max_intensity" else np.nan
    return out


def run_in_study(run):
    """The generic engine (M1.9): the QLR/AR(1) change-point test on the study's annual heatwave series, written to
    `mhw_annual_changepoint.json` in `run.out`.

    One year range: the years the daily SST covers in full (study_frames.complete_years, a quiet year counts 0 events and 0
    days), instead of the pipeline's fixed ranges. The same two metrics, neither primary; a Bonferroni p over the two is
    reported next to each, and a break is significant when that p is below `analysis.alpha` (PROVISIONAL, ADR-0025); the raw
    p stays in the file. In the composite a year without an event has no maximum intensity: its mean is over the three
    other descriptors. Bootstrap draws from `analysis.breaks.bootstrap`, seed from `analysis.seed`. With
    `analysis.annual.years` declared, only the complete years within it. The years are heatwave years
    (`study_frames.heatwave_year_start`), each named by the year it starts in."""
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note, year_label, year_note
    alpha, declared = run.spec.analysis.alpha, run.spec.analysis.annual.years
    start, basis = run.year_start
    ann = annual_table(run.frames, start).set_index("year")
    if declared is not None:
        ann = ann.loc[(ann.index >= declared[0]) & (ann.index <= declared[1])]
    if len(ann) < MIN_YEARS:
        within = " within the declared years" if declared is not None else ""
        raise AnalysisNotApplicable(f"it needs at least {MIN_YEARS} years fully covered by the daily sea-surface temperature, "
                                    f"and the study has {len(ann)}{within}")
    if not (ann["total_mhw_days"] > 0).any():
        raise AnalysisNotApplicable(f"no heatwave in the {len(ann)} complete years: the annual series is 0 in every year")
    lo, hi = int(ann.index.min()), int(ann.index.max())
    label = f"{lo}-{hi}" if start == 1 else f"{year_label(lo, start)} to {year_label(hi, start)}"
    B, seed = run.spec.analysis.breaks.bootstrap, run.seed
    variants = []
    for metric in METRICS:
        series = _composite_zscore(ann, lo, hi) if metric == METRICS[0] else ann.loc[lo:hi, "total_mhw_days"]
        v = _variant(series, metric, label, B, seed)
        p_bonferroni = min(1.0, 2 * v["bootstrap_p"])
        v.update(p_bonferroni=p_bonferroni, alpha=alpha, significant=bool(p_bonferroni < alpha),
                 years=[int(y) for y in series.index], values=[float(x) for x in series.values])
        variants.append(v)
    missing = sorted(set(range(lo, hi + 1)) - set(int(y) for y in ann.index))
    summary = {"variants": variants, "years": [lo, hi], "years_left_out": missing,
               "declared_years": None if declared is None else list(declared), "correction": "Bonferroni over the 2 metrics",
               "year_start_month": start, "year_start_basis": basis,
               "note": ("The years the daily sea-surface temperature covers in full; a year without a heatwave counts 0. "
                        "Both metrics are reported side by side, none is primary; the Bonferroni p is over the two.")}
    (run.out / "mhw_annual_changepoint.json").write_text(json.dumps(summary, indent=2))
    notes = year_note(run)
    if missing:
        notes.append(Note(f"{len(missing)} year(s) inside {label} are not complete and are left out: "
                     f"{', '.join(year_label(y, start) for y in missing)}", "data"))
    return AnalysisOutcome(files=["mhw_annual_changepoint.json"], tests=len(variants), notes=notes)


if __name__ == "__main__":
    run()
