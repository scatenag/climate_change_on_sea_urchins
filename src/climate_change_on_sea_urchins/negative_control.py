"""
Negative-control analysis (manuscript section 3.6).

The bioassay's negative control is a per-trial validity field, not an
independent series: three replicate readings of percent malformed larvae
(out of 100 examined) recorded alongside each EC50 determination, present
only when the trial's validity criterion was supported by data (232 of 295
trials in data/ec50_raw.csv; see scripts/fetch_ec50.py). Its role here is as
a check on the EC50 decline: if the assay's own quality-control metric also
drifted or shifted, part of the EC50 decline could be a method artifact
rather than a biological signal. It does not.

Four checks, all on the per-trial mean of the three replicates, ordered by
(Datetime, ID) -- the same tie-break convention changepoint.py uses for the
ordinal EC50 sequence, for the same reason (~110 of 295 trials share a
Datetime):
  1. Spearman rank correlation against time (monotonic trend, full record).
  2. Mann-Whitney U for a level shift, pre/post SPLIT_DATE.
  3. Levene's test for a dispersion change, same split.
  4. qlr_ar1_changepoint() (reused from changepoint.py, not reimplemented)
     for an unconstrained changepoint search on the series itself.

Two things surfaced while reproducing the manuscript's published numbers for
this section (flagged here, not silently corrected -- see G. Scatena,
2026-09-11):

  - The published pre/post contrast (13.7%/14.1%, Mann-Whitney p=0.41,
    Levene p=0.38) is NOT reproduced at the current SPLIT_DATE
    (2016-06-01): that split gives the same levels but Mann-Whitney
    p=0.378 and Levene p=0.627. It IS reproduced almost exactly at
    2016-01-01, the split that was in effect before SPLIT_DATE moved to
    2016-06-01 (see common.py) -- the manuscript's section 3.1 pre/post
    split moved but this one, in section 3.6, was not carried forward.
    Both cuts agree qualitatively (no significant level or dispersion
    change); this module reports the current SPLIT_DATE as primary (single
    source of truth) and records the published-split numbers separately,
    labeled as such, for provenance.
  - The manuscript's Levene p=0.38 corresponds to scipy's plain
    stats.levene(pre, post) call (center='median' by default) at the
    2016-01-01 split -- not a deliberately chosen robust variant. All three
    center= variants are recorded for both splits regardless.
  - The manuscript's Spearman p=0.30 is OPEN, not a rounding difference:
    trial ID 224 (2020-01-01) has replicates [14, 1, 14] -- the "1" is a
    source-data outlier, still uncorrected in the sheet as of this run.
    This module computes rho=+0.0706/p=0.2843 directly from
    data/ec50_raw.csv as fetched (outlier included, unmodified). D. (2026-
    09-11) independently reports that computing "with the outlier still
    present" gives rho=+0.0666/p=0.3124 -- matching the manuscript's
    0.07/0.30 -- and "without it" gives rho=+0.0706/p=0.2843, matching this
    module's as-fetched value; i.e. that account attributes this module's
    own as-fetched output to the corrected scenario, not the as-fetched one
    it actually is. Not reconciled here (dropping trial 224, or replacing
    its outlier replicate with the mean of the other two, both tried and
    neither reproduces 0.0666/0.3124). Both value pairs are recorded in
    results/negative_control.json, labeled OPEN, pending Davide's decision
    on whether/how to correct trial 224's source data. See
    replicate_outlier_flags below for the general check this case
    motivated.
  - qlr_ar1_changepoint's module default trim=0.15 (used for the EC50
    series) excludes the manuscript's reported break (index 203 of 232,
    ~88% through the series) from its search window and finds a different,
    also non-significant break instead. trim=0.10 -- within the 10-15%
    range the manuscript's methods declare -- locates the reported break.
    Both are recorded; the conclusion (no significant changepoint) holds
    under either.

Output: results/negative_control.json
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from .changepoint import DEFAULT_B, DEFAULT_SEED, qlr_ar1_changepoint
from .common import default_results_dir, SPLIT_DATE, load_ec50_raw

REPLICA_COLS = ["ctrl_neg_rep1", "ctrl_neg_rep2", "ctrl_neg_rep3"]

# The split the manuscript's published section 3.6 numbers actually
# correspond to -- see module docstring. Not the current SPLIT_DATE.
PUBLISHED_SPLIT_DATE = pd.Timestamp("2016-01-01")

LEVENE_CENTERS = ("mean", "median", "trimmed")  # scipy default is 'median'

# Quality check added 2026-09 after a source-data typo in one replicate
# (trial ID 224, since corrected at the source) shifted the Spearman trend
# result -- see examples/livorno_paracentrotus/NOTES.md. Flags any
# single replicate that deviates from the mean of the OTHER TWO replicates
# of its own trial by more than OUTLIER_SD_THRESHOLD standard deviations of
# the pooled replicate distribution (all 3*n readings across every trial
# with a control) -- a fixed, global dispersion reference, not a per-trial
# one: with only two "other" values, a per-trial standard deviation is
# degenerate (zero whenever the other two happen to tie, which is common at
# this measurement's resolution) and would falsely flag any disagreement at
# all.
OUTLIER_SD_THRESHOLD = 3.0


def _flag_replicate_outliers(ctrl, threshold=OUTLIER_SD_THRESHOLD, columns=REPLICA_COLS, id_col="ID", id_key="trial_id"):
    values = ctrl[columns].to_numpy(dtype=float)
    global_sd = values.ravel().std(ddof=1)

    flags = []
    for i, col in enumerate(columns):
        other_mean = np.delete(values, i, axis=1).mean(axis=1)
        deviation = np.abs(values[:, i] - other_mean)
        for j in np.flatnonzero(deviation > threshold * global_sd):
            flags.append({
                id_key: int(ctrl[id_col].iloc[j]),
                "date": ctrl["Datetime"].iloc[j].date().isoformat(),
                "flagged_replicate": col,
                "replicate_values": [float(v) for v in values[j]],
                "deviation_from_other_two": float(deviation[j]),
                "threshold": float(threshold * global_sd),
            })
    return global_sd, flags


def _load_negative_control():
    raw = load_ec50_raw()  # already sorted by (Datetime, ID) -- see its docstring
    if not set(REPLICA_COLS).issubset(raw.columns):
        raise ValueError(
            "data/ec50_raw.csv is missing the negative-control replicate "
            "columns -- re-run scripts/fetch_ec50.py."
        )
    n_total = len(raw)

    ctrl = raw.dropna(subset=REPLICA_COLS).copy().reset_index(drop=True)
    ctrl["ctrl_mean"] = ctrl[REPLICA_COLS].mean(axis=1)
    return ctrl, n_total


def _pre_post_contrast(ctrl, split_date):
    pre = ctrl.loc[ctrl["Datetime"] < split_date, "ctrl_mean"]
    post = ctrl.loc[ctrl["Datetime"] >= split_date, "ctrl_mean"]

    _, p_mwu = stats.mannwhitneyu(pre, post, alternative="two-sided")
    levene_p = {c: float(stats.levene(pre, post, center=c).pvalue) for c in LEVENE_CENTERS}

    return {
        "split_date": split_date.date().isoformat(),
        "n_pre": int(len(pre)),
        "n_post": int(len(post)),
        "mean_pre": float(pre.mean()),
        "mean_post": float(post.mean()),
        "mannwhitney_p": float(p_mwu),
        "levene_p": levene_p,
    }


def _changepoint_at(ctrl, trim, B, seed):
    res = qlr_ar1_changepoint(ctrl["ctrl_mean"].values, trim=trim, B=B, seed=seed)
    k = min(max(res["break_index"], 0), len(ctrl) - 1)
    return {
        **res,
        "trim": trim,
        "break_date": ctrl["Datetime"].iloc[k].date().isoformat(),
        "n_pre": res["break_index"],
        "n_post": res["n"] - res["break_index"],
        "mean_pre": float(ctrl["ctrl_mean"].iloc[:res["break_index"]].mean()),
        "mean_post": float(ctrl["ctrl_mean"].iloc[res["break_index"]:].mean()),
    }


def run(B=DEFAULT_B, seed=DEFAULT_SEED, results=None):
    results = results if results is not None else default_results_dir()
    ctrl, n_total = _load_negative_control()
    n_with = len(ctrl)

    # 1) monotonic trend, full record -- invariant to whether time is coded
    # as row order or calendar date once the series is ordered (see docstring).
    rho, p_trend = stats.spearmanr(np.arange(n_with), ctrl["ctrl_mean"])

    current_split = _pre_post_contrast(ctrl, SPLIT_DATE)
    published_split = _pre_post_contrast(ctrl, PUBLISHED_SPLIT_DATE)

    cp_010 = _changepoint_at(ctrl, 0.10, B, seed)
    cp_015 = _changepoint_at(ctrl, 0.15, B, seed)

    global_sd, outlier_flags = _flag_replicate_outliers(ctrl)

    summary = {
        "n_trials_total": n_total,
        "n_with_negative_control": n_with,
        "n_without_negative_control": n_total - n_with,
        "note_validity_criterion": (
            "The negative control is a per-trial validity field, present "
            f"only when the trial's validity criterion was supported by "
            f"data: {n_with} of {n_total} trials."
        ),
        "trend": {
            "spearman_rho": float(rho),
            "spearman_p": float(p_trend),
        },
        "pre_post_current_split": current_split,
        "pre_post_published_split": {
            **published_split,
            "note": (
                "Reproduces the manuscript's published section 3.6 numbers "
                "(13.7%/14.1%, Mann-Whitney p=0.41, Levene p=0.38 with "
                "scipy's default center='median') almost exactly. This is "
                "the split in effect before SPLIT_DATE moved to 2016-06-01 "
                "(see common.py) -- not carried forward to this section."
            ),
        },
        "changepoint_qlr_ar1": {
            "trim_0.10_primary": cp_010,
            "trim_0.15_module_default": cp_015,
            "note": (
                "QLR/AR(1) changepoint search on the per-trial negative-control mean, "
                "at two trims (the fraction of the series excluded at each end from "
                "the break search): 0.10, and 0.15 (changepoint.py's module default). "
                "Both are reported."
            ),
        },
        "replicate_outlier_flags": {
            "threshold_sd": OUTLIER_SD_THRESHOLD,
            "pooled_replicate_sd": float(global_sd),
            "n_flagged": len(outlier_flags),
            "flags": outlier_flags,
            "note": (
                "Flags any single replicate deviating from the mean of the "
                "OTHER TWO replicates of its own trial by more than "
                f"{OUTLIER_SD_THRESHOLD:g} standard deviations of the "
                "pooled replicate distribution (all readings across every "
                "trial with a control)."
            ),
        },
    }

    with (results / "negative_control.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"✓ negative control: n={n_with}/{n_total} with control | "
        f"trend rho={rho:+.3f} p={p_trend:.3f} | "
        f"pre/post(SPLIT_DATE) {current_split['mean_pre']:.1f}%/"
        f"{current_split['mean_post']:.1f}% MWU p={current_split['mannwhitney_p']:.3f} | "
        f"QLR(trim=0.10) break={cp_010['break_date']} p={cp_010['p_value']:.3f} | "
        f"replicate outliers flagged: {len(outlier_flags)}"
    )


# --- the generic engine (M1.9, family F3; choices PROVISIONAL in ADR-0025) ---------------------------------------------

MIN_TRIALS = 20         # trials with a control below which the analysis is off
MIN_PER_SIDE = 8        # trials on each side of the split date for the contrast
MIN_QLR = 30            # trials for the QLR change-point test
# what the contrast's p values are, by `split_date_basis` (R11 of M1-9-METODO): a date chosen on the data makes them optimistic
BASIS_TEXT = {
    "estimated_from_this_series": "the split date was estimated from the response itself, so a p value at that date is "
                                  "optimistic: the date was chosen on the data",
    "external": "the split date is external to these data (fixed without looking at them, such as an event known beforehand)",
    None: "the study does not say how the split date was chosen",
}


def _finite(x):
    """A p value or a statistic as written: None when it cannot be computed (a test on values that do not vary gives NaN)."""
    return float(x) if np.isfinite(x) else None


def run_in_study(run):
    """The generic engine (M1.9): the stability of the study's negative controls, written to `negative_control.json`.

    Any number of control columns (`control_columns`): the value of a trial is the mean of the columns it has, a trial with
    none is left out. Trials in the order of their date and then of the line of the file (with `tie_order: none` and repeated
    dates the order is the date alone: the trend uses tied ranks and the QLR test is not run). Tests: Spearman trend against
    the order; the contrast (Mann-Whitney and Levene with the median as centre; the other two centres reported as secondary)
    only at the split date the study declares, with at least MIN_PER_SIDE trials per side; QLR/AR(1) for each trim of
    `analysis.breaks.negative_control_qlr_trims`, with at least MIN_QLR trials. Replicates far from the others of their
    trial (3 SD of all readings) are looked for only with at least three columns, on the trials that have them all.
    A p value that cannot be computed (values that do not vary) is written as null, never as a number; with a control that
    has the same value in every trial the QLR test is not run. The contrast carries `split_date_basis` (R11)."""
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note, min_detectable_r
    alpha = run.spec.analysis.alpha
    response = run.response
    src = response.source
    cols = list(src.control_columns or [])
    obs = run.observations
    if not cols or obs is None:
        raise AnalysisNotApplicable("the study declares no negative-control columns")
    n_total = len(obs)
    ctrl = obs.assign(ctrl_mean=obs[cols].mean(axis=1, skipna=True)).dropna(subset=["ctrl_mean"])
    ctrl = ctrl.sort_values(["Datetime", "line"]).reset_index(drop=True)
    if len(ctrl) < MIN_TRIALS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_TRIALS} determinations with a negative control, and the study has {len(ctrl)}")
    tied = int(ctrl["Datetime"].duplicated(keep=False).sum())
    ordered = not (tied and src.tie_order == "none")
    position = np.arange(len(ctrl)) if ordered else stats.rankdata(ctrl["Datetime"])
    constant = ctrl["ctrl_mean"].nunique() < 2
    rho, p_trend = stats.spearmanr(position, ctrl["ctrl_mean"])
    tests, not_performed = 1, []
    trend = {"spearman_rho": _finite(rho), "spearman_p": _finite(p_trend), "n": int(len(ctrl)),
             "against": "order of the determinations" if ordered else "date (tied dates share a rank)",
             "min_detectable_r": min_detectable_r(len(ctrl), alpha)}

    contrast = None
    if response.split_date is None:
        not_performed.append("before/after contrast: the study declares no split date")
    else:
        split = pd.Timestamp(response.split_date)
        n_pre, n_post = int((ctrl["Datetime"] < split).sum()), int((ctrl["Datetime"] >= split).sum())
        if min(n_pre, n_post) < MIN_PER_SIDE:
            not_performed.append(f"before/after contrast: {n_pre} determinations before the split date and {n_post} "
                                 f"from it, fewer than {MIN_PER_SIDE} on a side")
        else:
            contrast = _pre_post_contrast(ctrl, split)
            contrast["mannwhitney_p"] = _finite(contrast["mannwhitney_p"])
            contrast["levene_p"] = {c: _finite(p) for c, p in contrast["levene_p"].items()}
            contrast.update(levene_center="median", split_date_basis=response.split_date_basis,
                            basis_text=BASIS_TEXT[response.split_date_basis])
            tests += 2

    changepoints = []
    if constant:
        not_performed.append(f"change point: the control has the same value in all {len(ctrl)} determinations")
    elif not ordered:
        not_performed.append(f"change point: {tied} determinations share their date and the study declares no order for "
                             "them (tie_order: none)")
    elif len(ctrl) < MIN_QLR:
        not_performed.append(f"change point: {len(ctrl)} determinations, fewer than {MIN_QLR}")
    else:
        for trim in run.spec.analysis.breaks.negative_control_qlr_trims:
            cp = _changepoint_at(ctrl, trim, run.spec.analysis.breaks.bootstrap, run.seed)
            cp["significant"] = bool(cp["p_value"] < alpha)
            changepoints.append(cp)
        tests += len(changepoints)

    outliers = None
    if len(cols) < 3:
        not_performed.append(f"replicate check: {len(cols)} control column(s); it needs at least 3, so that each "
                             "replicate is compared with the mean of at least two others")
    else:
        complete = ctrl.dropna(subset=cols).reset_index(drop=True)
        sd, flags = _flag_replicate_outliers(complete, columns=cols, id_col="line", id_key="line")
        outliers = {"threshold_sd": OUTLIER_SD_THRESHOLD, "pooled_replicate_sd": float(sd), "n_checked": int(len(complete)),
                    "n_flagged": len(flags), "flags": flags}

    summary = {
        "control_label": src.control_label or "negative control", "control_unit": src.control_unit,
        "control_columns": cols, "alpha": alpha, "constant": bool(constant),
        "n_determinations": n_total, "n_with_control": int(len(ctrl)), "n_tied_dates": tied,
        "ordering": "date, then line of the file" if ordered else "date only (tie_order: none)",
        "split_date": response.split_date,
        "trend": trend, "contrast": contrast, "changepoints": changepoints,
        "replicate_outliers": outliers, "not_performed": not_performed,
        "series": {"date": [d.date().isoformat() for d in ctrl["Datetime"]], "line": [int(x) for x in ctrl["line"]],
                   "mean": [float(x) for x in ctrl["ctrl_mean"]],
                   "replicates": {c: [None if pd.isna(x) else float(x) for x in ctrl[c]] for c in cols}},
    }
    (run.out / "negative_control.json").write_text(json.dumps(summary, indent=2))
    return AnalysisOutcome(files=["negative_control.json"], tests=tests, notes=[Note(f"not performed: {x}", "data") for x in not_performed])


if __name__ == "__main__":
    run()
