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


def run_in_study(run):
    """The generic engine (M1.9): the same tests on the environmental columns of the study, the response (real months only) and
    the two monthly heatwave metrics, written to `stationarity_results.json` in `run.out`. Two tests (ADF and KPSS) per series
    with at least 10 values; each p is read on its own: no correction, the result describes the series."""
    from .study_frames import AnalysisOutcome
    f = run.frames
    series = [(f.full[c], c) for c in f.variables]
    series.append((f.real[RESPONSE_COL], run.response.label))
    series += [(f.full[c], c) for c in MHW_COLS if c in f.full.columns]
    # a constant series (a heatwave metric with no event) cannot be tested: said, not raised
    tested = [{"variable": name, "n": int(s.notna().sum()), "error": "constant"} if s.dropna().nunique() == 1 else test_series(s, name)
              for s, name in series]
    (run.out / "stationarity_results.json").write_text(json.dumps(tested, indent=2))
    done = sum(1 for r in tested if "error" not in r)
    notes = [f"{r['variable']}: " + ("the same value in every month" if r["error"] == "constant" else f"fewer than 10 values ({r['n']})")
             + ", not tested" for r in tested if "error" in r]
    return AnalysisOutcome(files=["stationarity_results.json"], tests=2 * done, notes=notes)


if __name__ == "__main__":
    run()
