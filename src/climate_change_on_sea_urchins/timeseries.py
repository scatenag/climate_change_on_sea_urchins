"""
Time series decomposition, trend extraction, PCA anomaly detection.
Outputs: results/trend_*.csv, results/pca_anomaly.csv

The generic engine (`run_in_study`, M1.9) uses the same functions with the study's choices: the decomposition model the study
declares (additive by default), each series on its longest run of consecutive months (nothing filled that the study does not
declare), a trend test per series (Sen's slope with the Mann-Kendall test modified for autocorrelation, Hamed & Rao 1998), and the
PCA anomaly with blocks of 12 complete months.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import pairwise_distances
from .common import load_data, default_results_dir, ALL_COLS, RESPONSE_COL, SPLIT_DATE, default_response_spec


def decompose(series: pd.Series, model: str, two_sided: bool = True):
    """Classical decomposition with a period of 12 months of a series indexed by month, with the trend extrapolated at the
    ends ('freq'). The one implementation of the decomposition of the pipeline and of the engine."""
    return seasonal_decompose(series, model=model, period=12, extrapolate_trend="freq", two_sided=two_sided)


def decompose_series(df, col, model="multiplicative"):
    s = df.set_index("Datetime")[col].dropna()
    result = decompose(s, model)
    return result.trend, result.seasonal, result.resid


def pca_anomaly(frame: pd.DataFrame, cols, n_splits: int, test_size: int, variance: float = 0.7) -> pd.DataFrame:
    """Cross-validated PCA reconstruction error of the rows of `frame` (in time order): blocks of `test_size` rows, each
    reconstructed by a PCA keeping `variance` of the variance of the standardised rows before it."""
    X = frame[list(cols)].values
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    rec_errors = []
    rec_dates  = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        scaler = StandardScaler().fit(X_train)
        Xt = scaler.transform(X_test)
        Xtr = scaler.transform(X_train)
        pca = PCA(n_components=variance).fit(Xtr)
        Xrec = pca.inverse_transform(pca.transform(Xt))
        err = np.linalg.norm(Xt - Xrec, axis=1)
        rec_errors.extend(err)
        rec_dates.extend(frame["Datetime"].iloc[test_idx].tolist())

    anomaly = pd.DataFrame({"Datetime": rec_dates, "reconstruction_error": rec_errors})
    return anomaly.groupby("Datetime").mean().reset_index().sort_values("Datetime")


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    resp_label = response.label  # display identity for the response variable below

    df, df_real, events, monthly = load_data()
    df = df.dropna(subset=ALL_COLS)

    # ── Decompose full series ──────────────────────────────────────────────
    trends = {}
    for col in ALL_COLS:
        trend, seasonal, resid = decompose_series(df, col)
        # Output identity: the response's column/filename is its display
        # label, never the internal RESPONSE_COL (see common.py).
        var_name = resp_label if col == RESPONSE_COL else col
        trends[var_name] = trend
        out = pd.DataFrame({"Datetime": trend.index, "trend": trend.values,
                            "seasonal": seasonal.values, "residual": resid.values})
        out.to_csv(results / f"trend_{var_name}.csv", index=False)

    trend_df = pd.DataFrame(trends).reset_index().rename(columns={"Datetime": "Datetime"})
    trend_df.to_csv(results / "trends_all.csv", index=False)

    # ── Pre/Post split decompositions ──────────────────────────────────────
    for period_label, mask in [("pre", df["Datetime"] < SPLIT_DATE),
                        ("post", df["Datetime"] >= SPLIT_DATE)]:
        sub = df[mask].dropna(subset=ALL_COLS)
        rows = []
        for col in ALL_COLS:
            try:
                t, s, r = decompose_series(sub, col)
                var_name = resp_label if col == RESPONSE_COL else col
                for dt, tv in zip(t.index, t.values):
                    rows.append({"Datetime": dt, "variable": var_name, "trend": tv})
            except Exception:
                pass
        pd.DataFrame(rows).to_csv(results / f"trends_{period_label}.csv", index=False)

    # ── PCA anomaly detection ──────────────────────────────────────────────
    anomaly = pca_anomaly(df, ALL_COLS, n_splits=20, test_size=11)
    anomaly.to_csv(results / "pca_anomaly.csv", index=False)

    print(f"✓ timeseries: {len(df)} months decomposed, PCA anomaly saved")


# --- the generic engine (M1.9, ADR-0025: choices PROVISIONAL) -----------------------------------------------------------

MIN_RUN_MONTHS = 24          # two full seasonal cycles: what a decomposition with a period of 12 needs
PCA_BLOCK, PCA_MIN_TRAIN, PCA_MIN_SPLITS, PCA_VARIANCE = 12, 60, 5, 0.7
PCA_MIN_MONTHS = PCA_MIN_TRAIN + PCA_MIN_SPLITS * PCA_BLOCK      # 120 complete months
ROLLING_MONTHS, ROLLING_MIN = 13, 6                               # the centred moving average drawn over each series
ACF_ALPHA = 0.05             # level at which a lag of the autocorrelation of the ranks counts in Hamed & Rao (1998)
TIMESERIES_FILES = ("decomposition.csv", "pca_anomaly.csv", "timeseries_series.csv", "timeseries_summary.json")
OBSERVATIONS_FILE = "timeseries_observations.csv"


def sen_mann_kendall(values, times=None) -> dict:
    """Sen's slope (per unit of `times`, by default per step) and the Mann-Kendall trend test modified for the
    autocorrelation of the series (Hamed & Rao 1998, J. Hydrol. 204:182): the variance of S is inflated by the significant lags
    of the autocorrelation of the ranks of the series detrended with Sen's slope. The autocorrelation is taken over the
    sequence of values: with gaps in `times` it is the autocorrelation of the sequence, an approximation."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    t = np.arange(n, dtype=float) if times is None else np.asarray(times, dtype=float)
    i, j = np.triu_indices(n, 1)
    d = x[j] - x[i]
    s = float(np.sign(d).sum())
    slope = float(np.median(d / (t[j] - t[i])))
    intercept = float(np.median(x - slope * (t - t[0])))
    _, ties = np.unique(x, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    ranks = rankdata(x - slope * t)
    y = ranks - ranks.mean()
    acov = np.correlate(y, y, "full")[n - 1:] / n
    acf = acov[1:] / acov[0] if acov[0] > 0 else np.zeros(n - 1)
    k = np.arange(1, n)
    significant = np.abs(acf) > norm.ppf(1 - ACF_ALPHA / 2) / np.sqrt(n)
    n_ns = 1 + 2.0 / (n * (n - 1) * (n - 2)) * float(np.sum(((n - k) * (n - k - 1) * (n - k - 2) * acf)[significant]))
    var_mod = var_s * n_ns
    if var_mod <= 0:
        z, p = None, None
    else:
        z = 0.0 if s == 0 else (s - np.sign(s)) / np.sqrt(var_mod)
        p = float(2 * norm.sf(abs(z)))
    return {"n": n, "sen_slope": slope, "sen_intercept": intercept, "S": s, "var_S": float(var_s), "variance_factor": float(n_ns),
            "z": None if z is None else float(z), "p_value": p}


def _span(frame) -> dict:
    return {"first": f"{frame['Datetime'].iloc[0]:%Y-%m}", "last": f"{frame['Datetime'].iloc[-1]:%Y-%m}", "months": int(len(frame))}


def _decompose_run(frame: pd.DataFrame, col: str, model: str):
    """The decomposition of `col` on its longest run of consecutive months in `frame`, or the reason it is not made."""
    from .study_frames import longest_contiguous_run
    seg = longest_contiguous_run(frame, [col])
    if len(seg) < MIN_RUN_MONTHS:
        return seg, None, f"its longest run of consecutive months is {len(seg)}, fewer than {MIN_RUN_MONTHS}"
    if model == "multiplicative" and (seg[col] <= 0).any():
        return seg, None, "the multiplicative model needs values above 0, and this series has values of 0 or below"
    dec = decompose(seg.set_index("Datetime")[col].asfreq("MS"), model)
    return seg, dec, None


def run_in_study(run):
    """The generic engine (M1.9): decomposition, trend test and PCA anomaly of the study's series. Writes the files of
    TIMESERIES_FILES (and the individual determinations when the response has them) into `run.out`."""
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, IMPUTED, Note, RESPONSE, catalog_units, longest_contiguous_run
    f, spec, response = run.frames, run.spec, run.response
    model, alpha = spec.analysis.decomposition, spec.analysis.alpha
    full = f.full.copy()
    real = ~full[IMPUTED].astype(bool) & full[RESPONSE].notna()
    full["filled"] = full[IMPUTED].astype(bool) & full[RESPONSE].notna()
    columns = [*f.variables, RESPONSE]
    units = {**catalog_units(), RESPONSE: response.unit}

    rows, series, notes = [], {}, []
    for col in columns:
        frame = full[["Datetime", col, "filled"]] if col == RESPONSE else full[["Datetime", col]]
        seg, dec, why = _decompose_run(frame, col, model)
        entry = {"unit": units.get(col), "values": int(full[col].notna().sum())}
        if dec is None:
            series[col] = {**entry, "decomposed": False, "reason": why}
            notes.append(Note(f"{'the response' if col == RESPONSE else col}: not decomposed, {why}", "data"))
            continue
        observed = seg[col].to_numpy()
        deseason = observed - dec.seasonal.to_numpy() if model == "additive" else observed / dec.seasonal.to_numpy()
        part = pd.DataFrame({"period": "all", "series": col, "Datetime": seg["Datetime"], "observed": observed,
                             "trend": dec.trend.to_numpy(), "seasonal": dec.seasonal.to_numpy(), "residual": dec.resid.to_numpy(),
                             "deseasonalised": deseason,
                             "filled": seg["filled"].to_numpy() if col == RESPONSE else False, "sen_fit": np.nan})
        # the trend test runs on measured months only: a filled month of the response is not an observation
        tested = part[~part["filled"].astype(bool)]
        months = (tested["Datetime"].dt.year * 12 + tested["Datetime"].dt.month).to_numpy()
        months = months - months[0]
        entry.update(decomposed=True, run=_span(seg), filled_months=int(seg["filled"].sum()) if col == RESPONSE else 0)
        if len(tested) < MIN_RUN_MONTHS:
            entry["trend_test"] = {"performed": False, "reason": f"{len(tested)} measured months in its decomposed run, "
                                                                 f"fewer than {MIN_RUN_MONTHS}"}
        else:
            mk = sen_mann_kendall(tested["deseasonalised"].to_numpy(), months)
            part.loc[tested.index, "sen_fit"] = mk["sen_intercept"] + mk["sen_slope"] * months
            entry["trend_test"] = {"performed": mk["p_value"] is not None, **_span(tested), **mk,
                                   "gaps": int(months[-1] + 1 - len(tested)),
                                   "sen_slope_per_decade": mk["sen_slope"] * 120,
                                   "change_over_run": mk["sen_slope"] * months[-1]}
            if mk["p_value"] is None:
                entry["trend_test"]["reason"] = "the variance corrected for autocorrelation is not positive"
        series[col] = entry
        rows.append(part)

    if not rows:
        raise AnalysisNotApplicable(f"no series has {MIN_RUN_MONTHS} consecutive months: " + "; ".join(notes))

    tested = [c for c in columns if series[c].get("trend_test", {}).get("performed")]
    if tested:
        p_bh = multipletests([series[c]["trend_test"]["p_value"] for c in tested], method="fdr_bh")[1]
        for c, q in zip(tested, p_bh):
            series[c]["trend_test"]["p_bh"] = float(q)

    # before / after the split date: the decomposition of each side, only when the study declares the date
    split = pd.Timestamp(response.split_date) if response.split_date else None
    sides = {}
    if split is not None:
        for side, mask in (("before", full["Datetime"] < split), ("after", full["Datetime"] >= split)):
            sides[side] = {}
            for col in columns:
                frame = full.loc[mask, ["Datetime", col, "filled"] if col == RESPONSE else ["Datetime", col]]
                seg, dec, why = _decompose_run(frame, col, model)
                if dec is None:
                    sides[side][col] = {"decomposed": False, "reason": why}
                    continue
                sides[side][col] = {"decomposed": True, **_span(seg)}
                rows.append(pd.DataFrame({"period": side, "series": col, "Datetime": seg["Datetime"], "observed": seg[col].to_numpy(),
                                          "trend": dec.trend.to_numpy(), "seasonal": dec.seasonal.to_numpy(),
                                          "residual": dec.resid.to_numpy(), "deseasonalised": np.nan,
                                          "filled": seg["filled"].to_numpy() if col == RESPONSE else False, "sen_fit": np.nan}))
    else:
        notes.append("the study declares no split date: no before/after decomposition")

    # the PCA anomaly: complete months (every variable and a measured response), in time order, blocks of 12
    pca = {"variables": columns, "block_months": PCA_BLOCK, "min_train_months": PCA_MIN_TRAIN, "variance_kept": PCA_VARIANCE}
    complete = full[full[list(f.variables)].notna().all(axis=1) & real].reset_index(drop=True)
    pca["complete_months"] = int(len(complete))
    if len(f.variables) < 2:
        pca.update(performed=False, reason=f"it needs at least 2 environmental variables besides the response, and the study has {len(f.variables)}")
    elif len(complete) < PCA_MIN_MONTHS:
        pca.update(performed=False, reason=f"it needs at least {PCA_MIN_MONTHS} complete months ({PCA_MIN_TRAIN} to learn from and "
                                           f"{PCA_MIN_SPLITS} blocks of {PCA_BLOCK}), and the study has {len(complete)}")
    else:
        n_splits = (len(complete) - PCA_MIN_TRAIN) // PCA_BLOCK
        anomaly = pca_anomaly(complete, columns, n_splits=n_splits, test_size=PCA_BLOCK, variance=PCA_VARIANCE)
        threshold = float(np.percentile(anomaly["reconstruction_error"], 95))
        above = anomaly.loc[anomaly["reconstruction_error"] > threshold, "Datetime"]
        pca.update(performed=True, splits=int(n_splits), months_scored=int(len(anomaly)), threshold_p95=threshold,
                   months_above=[f"{d:%Y-%m}" for d in above], first=f"{anomaly['Datetime'].iloc[0]:%Y-%m}",
                   last=f"{anomaly['Datetime'].iloc[-1]:%Y-%m}")
    if not pca["performed"]:
        anomaly = pd.DataFrame(columns=["Datetime", "reconstruction_error"])
        notes.append(Note(f"PCA anomaly not computed: {pca['reason']}", "data"))

    # the monthly series as measured, with the centred moving average drawn over them
    shown = full[["Datetime", *f.variables]].copy()
    shown[RESPONSE] = full[RESPONSE].where(real)
    shown["response_filled"] = full[RESPONSE].where(full["filled"])
    for c in ("response_ci_lower", "response_ci_upper"):
        if c in full.columns:
            shown[c] = full[c].where(real)
    for c in columns:
        # shown on the months with a value only: never on a month without one, nor beyond the first or the last
        rolling = shown[c].rolling(ROLLING_MONTHS, center=True, min_periods=ROLLING_MIN).mean()
        shown[f"{c}_rolling"] = rolling.where(shown[c].notna())

    files = list(TIMESERIES_FILES)
    has_trials = run.observations is not None and getattr(response.source, "granularity", None) == "per_trial"
    if has_trials:
        run.observations[["Datetime", "value"]].to_csv(run.out / OBSERVATIONS_FILE, index=False)
        files.append(OBSERVATIONS_FILE)
    pd.concat(rows, ignore_index=True).to_csv(run.out / "decomposition.csv", index=False)
    anomaly.to_csv(run.out / "pca_anomaly.csv", index=False)
    shown.to_csv(run.out / "timeseries_series.csv", index=False)
    ev = f.events
    summary = {
        "model": model, "alpha": alpha, "min_run_months": MIN_RUN_MONTHS, "rolling_months": ROLLING_MONTHS,
        "response_label": response.label, "response_unit": response.unit, "adverse_direction": response.adverse_direction,
        "imputation_declared": response.imputation is not None,
        "series": series, "trend_tests": {"performed": len(tested), "correction": "Benjamini-Hochberg over the series",
                                          "significant_bh": sum(series[c]["trend_test"]["p_bh"] < alpha for c in tested)},
        "split_date": response.split_date, "sides": sides, "pca": pca,
        "events": [{"start": f"{a:%Y-%m-%d}", "end": f"{b:%Y-%m-%d}"} for a, b in
                   zip(pd.to_datetime(ev.get("start_date", pd.Series(dtype=str))), pd.to_datetime(ev.get("end_date", pd.Series(dtype=str))))],
    }
    (run.out / "timeseries_summary.json").write_text(json.dumps(summary, indent=2))
    return AnalysisOutcome(files=files, tests=len(tested), notes=notes)


if __name__ == "__main__":
    run()
