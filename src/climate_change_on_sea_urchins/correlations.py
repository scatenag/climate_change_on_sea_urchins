"""
Spearman correlation matrices — All / Pre-2016 / Post-2016.

Mirrors the original notebook approach:
  1. EC50 filled with rolling mean (window=12, centered) — same as notebook cell 7
  2. Seasonal decomposition (multiplicative, period=12) on each variable
  3. Spearman r computed on the TREND components — same as notebook cells 25-27

MHW columns (mhw_peak_intensity, mhw_days) are included raw (no decomposition,
as they are already summary metrics without strong seasonality).

Outputs: results/corr_all.csv, results/corr_pre.csv, results/corr_post.csv
         results/corr_pval_all.csv, results/corr_pval_pre.csv, results/corr_pval_post.csv
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from .timeseries import decompose
from .common import load_data, default_results_dir, ALL_COLS, MHW_COLS, RESPONSE_COL, SPLIT_DATE, default_response_spec


def extract_trends(df: pd.DataFrame, cols: list[str], period: int = 12) -> pd.DataFrame:
    """
    Run seasonal decomposition on each column and return a DataFrame of trend components.
    Uses multiplicative model with extrapolate_trend='freq' to avoid edge NaNs.
    Columns with fewer than 2*period non-NaN values are returned as-is.
    """
    trend_df = pd.DataFrame(index=df.index)
    for col in cols:
        series = df[col].copy()
        valid = series.dropna()
        if len(valid) < 2 * period:
            trend_df[col] = series
            continue
        # Decomposed on the observed span only: interpolation fills the gaps
        # inside it, never the months before the first or after the last
        # observed value, which stay missing (tests/test_missing_edges.py).
        span = series.loc[valid.index[0]:valid.index[-1]]
        try:
            dec = decompose(span.interpolate("linear"), "multiplicative", two_sided=False)
            trend_df[col] = dec.trend.reindex(series.index)
        except Exception:
            trend_df[col] = series
    return trend_df


def spearman_matrix(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (r_matrix, p_matrix) for a list of columns."""
    n = len(cols)
    r_mat = np.eye(n)
    p_mat = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            a = df[cols[i]].dropna()
            b = df[cols[j]].dropna()
            common = a.index.intersection(b.index)
            if len(common) < 5:
                r, p = np.nan, np.nan
            else:
                r, p = stats.spearmanr(a[common], b[common])
            r_mat[i, j] = r_mat[j, i] = r
            p_mat[i, j] = p_mat[j, i] = p

    r_df = pd.DataFrame(r_mat, index=cols, columns=cols)
    p_df = pd.DataFrame(p_mat, index=cols, columns=cols)
    return r_df, p_df


def compute_matrices(df: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Trend-based Spearman matrices (r, p) of `df` (load_data's df_full, or
    a date-filtered part of it) for the whole record and before/after
    SPLIT_DATE, keyed "all"/"pre"/"post". Rows and columns carry the
    internal names (RESPONSE_COL). The one implementation: run() writes
    these, the dashboard shows them."""
    df_work = df.set_index("Datetime")

    # Mirror notebook cell 7: apply rolling mean to ALL response values (not
    # just NaN). The original notebook smooths the full series before
    # decomposition, which reduces measurement noise and produces
    # meaningful trend correlations.
    df_work[RESPONSE_COL] = df_work[RESPONSE_COL].rolling(
        window=12, min_periods=1, center=True
    ).mean()

    pre_mask  = df_work.index <  SPLIT_DATE
    post_mask = df_work.index >= SPLIT_DATE

    env_cols = ALL_COLS   # O2, CO2, Temperature, Salinity, pH, response
    mhw_cols = MHW_COLS   # mhw_peak_intensity, mhw_days
    all_cols  = env_cols + mhw_cols

    matrices = {}
    for period, mask in [("all", slice(None)), ("pre", pre_mask), ("post", post_mask)]:
        subset = df_work[mask]

        # Trend components for env variables
        trend_env = extract_trends(subset, env_cols)

        # MHW columns raw (no decomposition)
        trend_mhw = subset[mhw_cols].copy()

        combined = pd.concat([trend_env, trend_mhw], axis=1)

        matrices[period] = spearman_matrix(combined, all_cols)
    return matrices


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for the response row/column below

    df, _, _, _ = load_data()

    matrices = compute_matrices(df)
    for period, (r_df, p_df) in matrices.items():
        # Output identity: the response's row/column name is its display
        # label, never the internal RESPONSE_COL (see common.py).
        r_df = r_df.rename(index={RESPONSE_COL: label}, columns={RESPONSE_COL: label})
        p_df = p_df.rename(index={RESPONSE_COL: label}, columns={RESPONSE_COL: label})
        r_df.to_csv(results / f"corr_{period}.csv")
        p_df.to_csv(results / f"corr_pval_{period}.csv")

    n_vars = len(next(iter(matrices.values()))[0])
    print(f"✓ correlations: trend-based Spearman matrices saved (all/pre/post, {n_vars} vars)")


# --- the generic engine (M1.9, ADR-0025: choices PROVISIONAL) -----------------------------------------------------------

MIN_MONTHS = 36              # months per period and per pair (and per run of a series whose trend is taken)
CORRELATION_FILES = ("corr_pairs.csv", "correlations_summary.json")


def effective_n(a, b) -> float:
    """Effective number of pairs of two autocorrelated series (Pyper & Peterman 1998, CJFAS 55:2127): 1/N* = 1/N +
    (2/N) * sum over j = 1..N/5 of rho_a(j) rho_b(j), the autocorrelations estimated as Chelton (1984) does, here on the
    ranks (the correlation is Spearman's). Never above N."""
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    n = len(ra)

    def acf(x, j):
        xm = x - x.mean()
        den = np.sum(xm ** 2)
        return 0.0 if den == 0 else (n / (n - j)) * np.sum(xm[:-j] * xm[j:]) / den
    inv = 1 / n + (2 / n) * sum(acf(ra, j) * acf(rb, j) for j in range(1, n // 5 + 1))
    return float(n if inv <= 1 / n else min(n, 1 / inv))


def spearman_effective(a, b) -> dict:
    """Spearman's r of two aligned series, with its p from a t test on the effective number of pairs (None below 3)."""
    r = float(stats.spearmanr(a, b)[0])
    n_eff = effective_n(a, b)
    p = None
    if n_eff >= 3 and abs(r) < 1:
        t = r * np.sqrt((n_eff - 2) / (1 - r ** 2))
        p = float(2 * stats.t.sf(abs(t), n_eff - 2))
    elif n_eff >= 3:
        p = 0.0
    return {"spearman_r": r, "n_eff": n_eff, "p_value": p}


def _trend(frame: pd.DataFrame, col: str, model: str, presmooth: int | None):
    """The trend component of `col` on its longest run of consecutive months in `frame` (indexed by the month), or why not."""
    from .study_frames import longest_contiguous_run
    seg = longest_contiguous_run(frame, [col])
    if len(seg) < MIN_MONTHS:
        return None, f"its longest run of consecutive months is {len(seg)}, fewer than {MIN_MONTHS}"
    values = seg.set_index("Datetime")[col].asfreq("MS")
    if presmooth:
        values = values.rolling(presmooth, min_periods=1, center=True).mean()
    if model == "multiplicative" and (values <= 0).any():
        return None, "the multiplicative model needs values above 0, and this series has values of 0 or below"
    return decompose(values, model).trend, None


def run_in_study(run):
    """The generic engine (M1.9): Spearman correlations between the trend components of the study's series (and the raw
    monthly heatwave metrics), for the whole record and, when the study declares a split date, before and after it, with p
    values from the effective number of pairs. Writes CORRELATION_FILES into `run.out`. Descriptive: no correction."""
    from .study_frames import (MHW_SHOWN, AnalysisNotApplicable, AnalysisOutcome, Note, RESPONSE, longest_contiguous_run,
                               min_detectable_r)
    f, spec, response = run.frames, run.spec, run.response
    model, alpha = spec.analysis.decomposition, spec.analysis.alpha
    presmooth = spec.analysis.correlations.response_presmoothing_months
    full = f.full
    trended = [*f.variables, RESPONSE]
    raw = [c for c in MHW_SHOWN if c in full.columns]
    periods = [("all", full)]
    split = pd.Timestamp(response.split_date) if response.split_date else None
    if split is not None:
        periods += [("before", full[full["Datetime"] < split]), ("after", full[full["Datetime"] >= split])]

    rows, summary_periods, notes = [], {}, []
    for period, part in periods:
        info = {"first": f"{part['Datetime'].min():%Y-%m}" if len(part) else None,
                "last": f"{part['Datetime'].max():%Y-%m}" if len(part) else None, "series": {}}
        series = {}
        for col in trended:
            trend, why = _trend(part[["Datetime", col]], col, model, presmooth if col == RESPONSE else None)
            if trend is None:
                info["series"][col] = {"included": False, "reason": why}
            else:
                series[col] = trend.dropna()
                info["series"][col] = {"included": True, "as": "trend", "first": f"{series[col].index[0]:%Y-%m}",
                                       "last": f"{series[col].index[-1]:%Y-%m}"}
        for col in raw:
            # the monthly values on their longest run of consecutive months, as the trends: never months far apart side by side
            s = longest_contiguous_run(part[["Datetime", col]], [col]).set_index("Datetime")[col]
            if len(s) < MIN_MONTHS:
                info["series"][col] = {"included": False, "reason": f"its longest run of consecutive months is {len(s)}, "
                                                                    f"fewer than {MIN_MONTHS}"}
            elif s.nunique() < 2:
                info["series"][col] = {"included": False, "reason": "the same value in every month"}
            else:
                series[col] = s
                info["series"][col] = {"included": True, "as": "raw monthly values", "first": f"{s.index[0]:%Y-%m}",
                                       "last": f"{s.index[-1]:%Y-%m}"}
        names = list(series)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = pd.concat([series[a], series[b]], axis=1, join="inner").dropna()
                row = {"period": period, "a": a, "b": b, "n": int(len(both)),
                       "first": f"{both.index[0]:%Y-%m}" if len(both) else None, "last": f"{both.index[-1]:%Y-%m}" if len(both) else None}
                if len(both) < MIN_MONTHS:
                    rows.append({**row, "spearman_r": np.nan, "n_eff": np.nan, "p_value": np.nan, "r_min_detectable": np.nan,
                                 "reason": f"{len(both)} months in common, fewer than {MIN_MONTHS}"})
                    continue
                res = spearman_effective(both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy())
                r_min = min_detectable_r(int(res["n_eff"]), alpha) if res["n_eff"] >= 4 else None
                rows.append({**row, **{k: (np.nan if v is None else v) for k, v in res.items()},
                             "r_min_detectable": np.nan if r_min is None else r_min,
                             "reason": "" if res["p_value"] is not None else
                             f"{res['n_eff']:.1f} effective pairs, too few for a p value"})
        summary_periods[period] = info
    table = pd.DataFrame(rows, columns=["period", "a", "b", "n", "first", "last", "spearman_r", "n_eff", "p_value",
                                        "r_min_detectable", "reason"])
    done = table[table["p_value"].notna()]
    if table["spearman_r"].notna().sum() == 0:
        reasons = [f"{c}: {v['reason']}" for c, v in summary_periods["all"]["series"].items() if not v["included"]]
        raise AnalysisNotApplicable("no two series have a trend over " + f"{MIN_MONTHS} months in common"
                                    + (" (" + "; ".join(reasons) + ")" if reasons else ""))
    if split is None:
        notes.append("the study declares no split date: the matrix of the whole record only")
    for c, v in summary_periods["all"]["series"].items():
        if not v["included"]:
            notes.append(Note(f"{'the response' if c == RESPONSE else c}: left out, {v['reason']}", "data"))
    table.to_csv(run.out / "corr_pairs.csv", index=False)
    summary = {"model": model, "alpha": alpha, "min_months": MIN_MONTHS, "response_presmoothing_months": presmooth,
               "response_label": response.label, "split_date": response.split_date, "split_date_basis": response.split_date_basis,
               "periods": summary_periods, "tests": int(len(done)), "correction": "none (descriptive)",
               "n_eff_range": [float(done["n_eff"].min()), float(done["n_eff"].max())] if len(done) else None}
    (run.out / "correlations_summary.json").write_text(json.dumps(summary, indent=2))
    return AnalysisOutcome(files=list(CORRELATION_FILES), tests=int(len(done)), notes=notes)


if __name__ == "__main__":
    run()
