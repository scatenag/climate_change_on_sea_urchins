"""
Pre/Post 2016 statistical comparison.
Outputs: results/kruskal_stats.json, results/period_means.csv,
results/period_contrast_raw.json
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from .common import (
    load_data, load_ec50_raw, default_results_dir, ALL_COLS, MHW_COLS, RESPONSE_COL,
    SPLIT_DATE, default_response_spec, in_window, split_date_in_window,
)

# Windows (V2.2): the whole module is a pre/post contrast -- statistic only,
# on the window's points alone (monthly series, per-trial determinations,
# and the response re-imputed inside the window for the env-means rows).
# When SPLIT_DATE does not leave both a pre and a post side inside the
# window, the module is skipped for that window and writes nothing.
SUPPORTS_WINDOW = True


def mannwhitney_contrast(a: pd.Series, b: pd.Series) -> dict:
    """Two-sided Mann-Whitney test of the values before (`a`) against those after (`b`), with the sizes, means and medians
    of each side. The one implementation of the before/after contrast of the pipeline and of the engine."""
    mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "mannwhitney_stat": float(mwu.statistic),
        "mannwhitney_p":    float(mwu.pvalue),
        "n_pre":  int(len(a)),
        "n_post": int(len(b)),
        "mean_pre":  float(a.mean()),
        "mean_post": float(b.mean()),
        "median_pre":  float(a.median()),
        "median_post": float(b.median()),
    }


def _raw_trial_contrast(window=None):
    """Pre/post SPLIT_DATE contrast on the 295 individual EC50 bioassay
    determinations (data/ec50_raw.csv), as opposed to the monthly series
    used elsewhere in this module. Manuscript section 3.1 reports this
    trial-level contrast alongside the monthly one.
    """
    raw = load_ec50_raw()
    raw = raw[in_window(raw["Datetime"], window)]

    pre = raw.loc[raw["Datetime"] < SPLIT_DATE, RESPONSE_COL]
    post = raw.loc[raw["Datetime"] >= SPLIT_DATE, RESPONSE_COL]
    _, p_mwu = stats.mannwhitneyu(pre, post, alternative="two-sided")

    diff_abs = float(pre.mean() - post.mean())
    return {
        "split_date": SPLIT_DATE.date().isoformat(),
        "n_pre": int(len(pre)),
        "n_post": int(len(post)),
        "mean_pre": float(pre.mean()),
        "mean_post": float(post.mean()),
        "sd_pre": float(pre.std()),
        "sd_post": float(post.std()),
        "median_pre": float(pre.median()),
        "median_post": float(post.median()),
        "diff_abs": diff_abs,
        "decline_pct": 100.0 * diff_abs / pre.mean(),
        "mannwhitney_p": float(p_mwu),
        "note": (
            "The split point (SPLIT_DATE) is estimated from this same "
            f"data, and the {len(pre) + len(post)} trials are serially correlated (not "
            "independent draws) -- this Mann-Whitney p-value is "
            "descriptive, not inferential. The monthly-series contrast in "
            "period_means.csv/kruskal_stats.json is this module's primary "
            "pre/post test; this is a secondary, trial-level view of the "
            "same contrast."
        ),
    }


def run(response=None, results=None, window=None):
    results = results if results is not None else default_results_dir()
    if window is not None and not split_date_in_window(window):
        return {"skipped": f"split_date {SPLIT_DATE.date()} does not leave both a pre and a post "
                           f"side of real response months inside window {window.id!r}"}
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for output filenames/keys below

    df, df_real, events, _ = load_data(window=window)
    df = df.dropna(subset=ALL_COLS)

    pre  = df[df["Datetime"] <  SPLIT_DATE]
    post = df[df["Datetime"] >= SPLIT_DATE]

    # Use real response measurements only for response tests; full series for env vars
    pre_ec50  = df_real[df_real["Datetime"] <  SPLIT_DATE][RESPONSE_COL]
    post_ec50 = df_real[df_real["Datetime"] >= SPLIT_DATE][RESPONSE_COL]

    kruskal = {}
    for col in ALL_COLS:
        if col == RESPONSE_COL:
            a, b = pre_ec50.dropna(), post_ec50.dropna()
        else:
            a, b = pre[col].dropna(), post[col].dropna()

        kw  = stats.kruskal(a, b)
        # Output identity: a per-variable dict keyed by display name, never
        # the internal RESPONSE_COL (see common.py).
        key = label if col == RESPONSE_COL else col
        kruskal[key] = {
            "kruskal_stat": float(kw.statistic),
            "kruskal_p":    float(kw.pvalue),
            **mannwhitney_contrast(a, b),
        }

    (results / "kruskal_stats.json").write_text(json.dumps(kruskal, indent=2))

    # Period means table
    rows = []
    for col in ALL_COLS + MHW_COLS:
        if col not in df.columns:
            continue
        all_val = df[col].mean() if col != RESPONSE_COL else df_real[RESPONSE_COL].mean()
        pre_val = pre[col].mean() if col != RESPONSE_COL else pre_ec50.mean()
        post_val = post[col].mean() if col != RESPONSE_COL else post_ec50.mean()
        var_name = label if col == RESPONSE_COL else col
        rows.append({"variable": var_name, "mean_all": all_val,
                     "mean_pre": pre_val, "mean_post": post_val,
                     "change_pct": 100*(post_val - pre_val)/abs(pre_val) if pre_val else np.nan})
    pd.DataFrame(rows).to_csv(results / "period_means.csv", index=False)

    # Trial-level (295 individual determinations) pre/post contrast --
    # manuscript section 3.1, secondary to the monthly-series test above.
    raw_contrast = _raw_trial_contrast(window)
    (results / "period_contrast_raw.json").write_text(json.dumps(raw_contrast, indent=2))

    # Distribution data for boxplots (Streamlit). Filename AND column header
    # built from the response's display label, never RESPONSE_COL -- for
    # Livorno label == "EC50", so dist_EC50.csv is unchanged.
    # Period labels from the data, never literals, FILE BY FILE: first and
    # last month actually present in this file's rows on each side of the
    # split, year AND month at both ends. A label must be true of every row
    # it is attached to: the response (real months only) and the
    # environmental variables cover different months, so their labels may
    # differ; the window-level response coverage is in window.json.
    def _span(months):
        return f"{months.min():%Y-%m}–{months.max():%Y-%m}"
    for col in ALL_COLS:
        src = df_real if col == RESPONSE_COL else df
        out = src[["Datetime", col]].copy()
        if col == RESPONSE_COL:
            out = out.rename(columns={RESPONSE_COL: label})
        months = out["Datetime"]
        pre_label = _span(months[months < SPLIT_DATE])
        post_label = _span(months[months >= SPLIT_DATE])
        out["period"] = np.where(out["Datetime"] < SPLIT_DATE, pre_label, post_label)
        file_id = label if col == RESPONSE_COL else col
        out.to_csv(results / f"dist_{file_id}.csv", index=False)

    print(f"✓ period_split: stats saved for {len(ALL_COLS)} variables")
    ec50_res = kruskal[label]
    print(f"  {label} KW p={ec50_res['kruskal_p']:.2e}  "
          f"pre_mean={ec50_res['mean_pre']:.2f}  post_mean={ec50_res['mean_post']:.2f}")
    print(f"  {label} raw trials: n={raw_contrast['n_pre']}/{raw_contrast['n_post']}  "
          f"decline={raw_contrast['decline_pct']:.1f}%  MWU p={raw_contrast['mannwhitney_p']:.2e}")

# --- the generic engine (M1.9, ADR-0025: choices PROVISIONAL) -----------------------------------------------------------

MIN_MONTHS_PER_SIDE = 12     # one seasonal cycle on each side
MIN_TRIALS_PER_SIDE = 10
PERIOD_FILES = ("period_tests.json", "period_means.csv", "period_distributions.csv")
BASIS_TEXT = {
    "estimated_from_this_series": "the split date was estimated from this same series: the p values are optimistic, because "
                                  "the date was chosen where the two sides differ most",
    "external": "the split date is external to these data (fixed without looking at them, such as an event known beforehand)",
    None: "the study does not say how the split date was chosen",
}


def _side_label(months: pd.Series) -> str:
    return f"{months.min():%Y-%m}–{months.max():%Y-%m}"


def _contrast_entry(a: pd.Series, b: pd.Series, dates_a: pd.Series, dates_b: pd.Series, minimum: int, unit_word: str) -> dict:
    if len(a) < minimum or len(b) < minimum:
        return {"tested": False, "n_pre": int(len(a)), "n_post": int(len(b)),
                "reason": f"{len(a)} {unit_word} before and {len(b)} after; it needs at least {minimum} on each side"}
    out = {"tested": True, **mannwhitney_contrast(a, b), "sd_pre": float(a.std()), "sd_post": float(b.std()),
           "label_pre": _side_label(dates_a), "label_post": _side_label(dates_b)}
    pre = out["mean_pre"]
    out["change_pct"] = 100 * (out["mean_post"] - pre) / abs(pre) if pre else None
    return out


def run_in_study(run):
    """The generic engine (M1.9): each variable of the study (on its own months), the response (measured months only) and,
    when the response has individual determinations, those, before against after the study's split date. Two-sided
    Mann-Whitney per series; Benjamini-Hochberg over the monthly series, reported without a verdict: the months are
    autocorrelated and the split may come from the same data (descriptive). Writes PERIOD_FILES into `run.out`."""
    from statsmodels.stats.multitest import multipletests
    from .study_frames import MHW_SHOWN, AnalysisNotApplicable, AnalysisOutcome, Note, RESPONSE, catalog_units
    f, spec, response = run.frames, run.spec, run.response
    if not response.split_date:
        raise AnalysisNotApplicable("it needs a split date, and the study declares none")
    split = pd.Timestamp(response.split_date)
    sign = run.adverse_sign
    alpha = spec.analysis.alpha
    tested, dist, notes = {}, [], []
    for col in [*f.variables, RESPONSE]:
        src = (f.real if col == RESPONSE else f.full)[["Datetime", col]].dropna()
        before, after = src[src["Datetime"] < split], src[src["Datetime"] >= split]
        entry = _contrast_entry(before[col], after[col], before["Datetime"], after["Datetime"], MIN_MONTHS_PER_SIDE, "months")
        if entry["tested"]:
            entry["calendar_months_pre"] = int(before["Datetime"].dt.month.nunique())
            entry["calendar_months_post"] = int(after["Datetime"].dt.month.nunique())
            entry["mixes_seasons"] = min(entry["calendar_months_pre"], entry["calendar_months_post"]) < 12
            if col == RESPONSE and entry["change_pct"] is not None:
                entry["change_toward_adverse_pct"] = sign * entry["change_pct"]
            for side, part in (("before", before), ("after", after)):
                dist.append(pd.DataFrame({"series": col, "Datetime": part["Datetime"], "value": part[col], "side": side,
                                          "period": entry["label_pre" if side == "before" else "label_post"]}))
        else:
            notes.append(Note(f"{'the response' if col == RESPONSE else col}: not compared, {entry['reason']}", "data"))
        tested[col] = entry
    done = [c for c, e in tested.items() if e["tested"]]
    if not done:
        raise AnalysisNotApplicable(f"no series has {MIN_MONTHS_PER_SIDE} months on each side of the split date "
                                    f"{response.split_date}")
    for c, q in zip(done, multipletests([tested[c]["mannwhitney_p"] for c in done], method="fdr_bh")[1]):
        tested[c]["p_bh"] = float(q)

    trials = None
    if getattr(response.source, "granularity", None) == "per_trial" and run.observations is not None:
        obs = run.observations[["Datetime", "value"]].dropna()
        before, after = obs[obs["Datetime"] < split], obs[obs["Datetime"] >= split]
        trials = _contrast_entry(before["value"], after["value"], before["Datetime"], after["Datetime"], MIN_TRIALS_PER_SIDE,
                                 "determinations")
        if trials["tested"]:
            if trials["change_pct"] is not None:
                trials["change_toward_adverse_pct"] = sign * trials["change_pct"]
            trials["months_pre"] = int(before["Datetime"].dt.to_period("M").nunique())
            trials["months_post"] = int(after["Datetime"].dt.to_period("M").nunique())
            trials["caveat"] = ("the test treats the determinations as independent, also those of the same month "
                                "(pseudoreplication): its p is lower than one on the months")
            for side, part in (("before", before), ("after", after)):
                dist.append(pd.DataFrame({"series": "response_trials", "Datetime": part["Datetime"], "value": part["value"],
                                          "side": side, "period": trials["label_pre" if side == "before" else "label_post"]}))
        else:
            notes.append(Note(f"individual determinations: not compared, {trials['reason']}", "data"))

    means = []
    for col in [*f.variables, RESPONSE, *[c for c in MHW_SHOWN if c in f.full.columns]]:
        src = (f.real if col == RESPONSE else f.full)[["Datetime", col]].dropna()
        pre, post = src.loc[src["Datetime"] < split, col].mean(), src.loc[src["Datetime"] >= split, col].mean()
        change = 100 * (post - pre) / abs(pre) if pre and not np.isnan(pre) else np.nan
        means.append({"series": col, "mean_all": src[col].mean(), "mean_pre": pre, "mean_post": post, "change_pct": change,
                      "change_toward_adverse_pct": sign * change if col == RESPONSE else np.nan,
                      "tested": bool(tested.get(col, {}).get("tested", False))})
    pd.DataFrame(means).to_csv(run.out / "period_means.csv", index=False)
    pd.concat(dist, ignore_index=True).to_csv(run.out / "period_distributions.csv", index=False)
    summary = {"split_date": response.split_date, "split_date_basis": response.split_date_basis,
               "basis_text": BASIS_TEXT[response.split_date_basis], "alpha": alpha,
               "response_label": response.label, "response_unit": response.unit, "adverse_direction": response.adverse_direction,
               "test": "Mann-Whitney, two-sided", "correction": "Benjamini-Hochberg over the monthly series, without a verdict",
               "inferential": False, "series": tested, "trials": trials, "units": catalog_units(),
               "tests": len(done) + int(bool(trials and trials["tested"]))}
    (run.out / "period_tests.json").write_text(json.dumps(summary, indent=2))
    notes.append(Note("descriptive: " + BASIS_TEXT[response.split_date_basis] + "; consecutive months are not independent", "assumption"))
    return AnalysisOutcome(files=list(PERIOD_FILES), tests=summary["tests"], notes=notes)


if __name__ == "__main__":
    run()
