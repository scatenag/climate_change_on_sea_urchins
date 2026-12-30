"""
ADF + KPSS stationarity tests for all variables.
Output: results/stationarity_results.json
"""
import json
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from .common import load_data, default_results_dir, ALL_COLS, MHW_COLS, RESPONSE_COL, default_response_spec

# Windows (V2.2): ADF/KPSS are statistic only -- computed on the window's
# points alone; nothing here is a construction step.
SUPPORTS_WINDOW = True


def test_series(series: pd.Series, name: str) -> dict:
    s = series.dropna()
    if len(s) < 10:
        return {"variable": name, "n": len(s), "error": "insufficient data"}

    adf_stat, adf_p, _, _, adf_crit, _ = adfuller(s, autolag="AIC")

    try:
        kpss_stat, kpss_p, _, kpss_crit = kpss(s, regression="c", nlags="auto")
    except Exception:
        kpss_stat, kpss_p, kpss_crit = np.nan, np.nan, {}

    # Interpretation: stationary if ADF p<0.05 AND KPSS p>0.05
    adf_stationary  = bool(adf_p < 0.05)
    kpss_stationary = bool(kpss_p > 0.05) if not np.isnan(kpss_p) else None
    conclusion = "stationary" if (adf_stationary and kpss_stationary) else \
                 "non-stationary" if (not adf_stationary and not kpss_stationary) else \
                 "uncertain"

    return {
        "variable":        name,
        "n":               int(len(s)),
        "adf_stat":        float(adf_stat),
        "adf_p":           float(adf_p),
        "adf_stationary":  adf_stationary,
        "kpss_stat":       float(kpss_stat) if not np.isnan(kpss_stat) else None,
        "kpss_p":          float(kpss_p)    if not np.isnan(kpss_p)    else None,
        "kpss_stationary": kpss_stationary,
        "conclusion":      conclusion,
    }


def run(response=None, results=None, window=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()

    df, df_real, _, _ = load_data(window=window)

    # For the response use real measurements only (no imputed values)
    tested = []
    for col in ALL_COLS + MHW_COLS:
        if col not in df.columns:
            continue
        src = df_real if col == RESPONSE_COL else df
        # Output identity: the response's "variable" name is its display
        # label, never the internal RESPONSE_COL (see common.py).
        name = response.label if col == RESPONSE_COL else col
        tested.append(test_series(src[col], name))

    (results / "stationarity_results.json").write_text(json.dumps(tested, indent=2))

    print(f"✓ stationarity: {len(tested)} variables tested")
    for r in tested:
        if "error" not in r:
            print(f"  {r['variable']:25s}  ADF p={r['adf_p']:.3f}  KPSS p={r['kpss_p']:.3f}  → {r['conclusion']}")


MIN_CONTIGUOUS_MONTHS = 48     # generic engine: with fewer, ADF (autolag up to 12*(n/100)**0.25 lags) has no power (M1-9-METODO §4)


def run_in_study(run):
    """The generic engine (M1.9): ADF and KPSS on each environmental column of the study, the response (real months only) and
    the monthly heatwave metrics, each on its **longest run of consecutive months with a value** (nothing filled, months far
    apart never put side by side), written to `stationarity_results.json` in `run.out` with the period used. A series with
    fewer than MIN_CONTIGUOUS_MONTHS consecutive months, or the same value in every month, is said and not tested. Two tests
    per series (one when KPSS cannot be computed); each p is read on its own: a diagnostic, no correction."""
    from .study_frames import AnalysisOutcome, MHW_METRIC_NAMES, MHW_METRICS, Note, longest_contiguous_run
    f = run.frames
    full = f.full.copy()
    full["_response_real"] = full[RESPONSE_COL].where(~full["response_imputed"].astype(bool))
    columns = [(c, c) for c in f.variables] + [("_response_real", run.response.label)]
    columns += [(c, c) for c in MHW_METRICS if c in full.columns]
    tested, notes, tests = [], [], 0
    for col, name in columns:
        said = ("the response" if col == "_response_real"               # analyses.json never carries a word the study wrote
                else MHW_METRIC_NAMES.get(col, name))                      # a heatwave metric in words, a variable by its column
        span = longest_contiguous_run(full, [col])
        values = span[col]
        if len(span) < MIN_CONTIGUOUS_MONTHS:
            r = {"variable": name, "n": int(len(span)), "error": f"fewer than {MIN_CONTIGUOUS_MONTHS} consecutive months"}
            notes.append(Note(f"{said}: its longest run of consecutive months with a value is {len(span)}, fewer than "
                              f"{MIN_CONTIGUOUS_MONTHS}: not tested", "data"))
        elif values.nunique() == 1:
            r = {"variable": name, "n": int(len(span)), "error": "constant"}
            notes.append(Note(f"{said}: the same value in every month, not tested", "data"))
        else:
            r = test_series(values, name)
            if r["kpss_p"] is None:
                r["conclusion"] = "uncertain"
                notes.append(Note(f"{said}: KPSS could not be computed; ADF alone does not decide, so it is called uncertain", "data"))
            tests += 1 if r["kpss_p"] is None else 2
            zeros = float((values == 0).mean())
            if zeros > 0.5:
                notes.append(Note(f"{said}: {zeros:.0%} of its months are 0; ADF and KPSS are not reliable on a series made mostly of zeros",
                                  "data"))
        r["first"], r["last"] = (f"{span['Datetime'].iloc[0]:%Y-%m}", f"{span['Datetime'].iloc[-1]:%Y-%m}") if len(span) else (None, None)
        tested.append(r)
    (run.out / "stationarity_results.json").write_text(json.dumps(tested, indent=2))
    return AnalysisOutcome(files=["stationarity_results.json"], tests=tests, notes=notes)


if __name__ == "__main__":
    run()
