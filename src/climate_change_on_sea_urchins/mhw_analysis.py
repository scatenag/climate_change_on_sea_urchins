"""
MHW causal analysis:
  - CCF (mhw_peak_intensity → each variable), lags 0–12, raw + two
    stationarity-robust variants (see CCF robustness review)
  - Granger causality (mhw_peak_intensity → each variable)
  - ARDL cumulative response EC50 ~ MHW(t-k)

Outputs:
    results/ccf_results.csv                 (raw levels — Method A, kept for comparison)
    results/ccf_results_diff.csv            (first differences — Method C, primary robust result)
    results/ccf_results_prewhitened.csv     (ARIMA pre-whitening — Method E, cross-check)
    results/prewhitening_diagnostics.json   (ARIMA order/AIC + Ljung-Box per driver)
    results/granger_results.json
    results/ardl_response.csv
"""
import contextlib
import io
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import ccf as sm_ccf, grangercausalitytests
from statsmodels.tsa.ardl import ARDL
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from .common import load_data, default_results_dir, ALL_COLS, MHW_COLS, TAU_MAX, RESPONSE_COL, IMPUTED_COL, default_response_spec


# ── 1. CCF ────────────────────────────────────────────────────────────────────

def ccf_at_lags(df: pd.DataFrame, driver: str, targets: list[str], max_lag: int) -> pd.DataFrame:
    """
    For each target variable: Spearman r between driver(t-k) and target(t)
    at each lag k in 0..max_lag, on the pairs where both are present (at
    least 10, else NaN). Knows nothing about any study: the lags come from
    the caller (the one implementation behind compute_ccf and ccsu-run-study).
    """
    rows = []
    mhw = df[driver].values

    for target in targets:
        src = df[target].values
        for lag in range(0, max_lag + 1):
            if lag == 0:
                x, y = mhw, src
            else:
                x, y = mhw[:-lag], src[lag:]
            # Drop NaN pairs
            mask = ~(np.isnan(x) | np.isnan(y))
            xa, ya = x[mask], y[mask]
            if len(xa) >= 10:
                r, p = stats.spearmanr(xa, ya)
            else:
                r, p = np.nan, np.nan
            rows.append(dict(variable=target, lag=lag, spearman_r=r, p_value=p, n=int(mask.sum())))

    return pd.DataFrame(rows)


def compute_ccf(df: pd.DataFrame, driver: str, targets: list[str]) -> pd.DataFrame:
    """
    For each target variable: Spearman r between driver(t-k) and target(t)
    at each lag k in 0..TAU_MAX (Livorno's lag range).
    Uses only real EC50 measurements for EC50; full series for others.
    """
    return ccf_at_lags(df, driver, targets, TAU_MAX)


def _mask_imputed(df: pd.DataFrame, target: str, values: np.ndarray) -> np.ndarray:
    """NaN out `values` (residuals, or the target column itself) wherever
    `df["{target}_imputed"]` is True -- a structural property (does this
    target have a companion imputed-months column at all?), never a check
    on target's literal name. Not every target has one (e.g. O2, CO2 are
    never flagged imputed the way the response series is): those pass
    through unchanged. Used at every point in this module that restricts a
    target to its real (non-imputed) measurements."""
    imputed_col = f"{target}_imputed"
    if imputed_col not in df.columns:
        return values
    return np.where(df[imputed_col].values, np.nan, values)


def difference_series(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    First-difference each column (month-over-month change), removing a
    linear/stochastic trend before correlating. Mirrors the practice used in
    the 2023 Sartori et al. supplement (analysis.ipynb: differencing EC50 and
    Salinity after the KPSS test flagged them non-stationary, before the
    causal-discovery step) and the differencing already applied to both
    series in compute_granger() below.
    """
    out = df.copy()
    for col in cols:
        out[col] = out[col].diff()
    return out


def _fit_arima_if_converged(series: np.ndarray, order: tuple[int, int, int]):
    """Fit ARIMA(series, order); return the fit, or None if statsmodels
    raised ConvergenceWarning or its own mle_retvals says the optimizer
    didn't converge (or the fit raised outright)."""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = ARIMA(series, order=order).fit()
    except Exception:
        return None
    warned_nonconvergence = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    retvals_converged = fit.mle_retvals.get("converged", True) if getattr(fit, "mle_retvals", None) else True
    if warned_nonconvergence or not retvals_converged:
        return None
    return fit


def _best_arima_order(series: np.ndarray, max_p: int = 3, max_q: int = 3):
    """Grid-search ARIMA(p,0,q) by AIC among candidates that actually
    converge. d=0: MHW driver series are at worst borderline-stationary (ADF
    rejects a unit root; KPSS is ambiguous), so no further differencing is
    imposed — matches the orders used in the CCF robustness review (e.g.
    peak intensity: ARIMA(2,0,1)).

    A candidate is discarded, regardless of its AIC, if it doesn't converge
    (see _fit_arima_if_converged). Picking the AIC-best order without this
    check is how issue #9 happened: on some drivers the lowest-AIC candidate
    is a fit that never converged, and its residuals are then unreliable to
    a degree AIC alone doesn't reveal.

    This discards a bad *reason* to prefer one order over another, but does
    not make the choice itself reproducible across machines: near-degenerate
    driver series (e.g. mostly-zero event counts) can have a *different set*
    of candidates converge on different hardware, which can change which
    order wins by AIC even after this filter -- confirmed on two consecutive
    CI runs of identical code and data (see test_golden_master.py's
    STRUCTURAL_ONLY_FILES and issue #9). Order selection here is best-effort,
    not guaranteed deterministic; nothing downstream should assume it is.
    """
    best_aic, best_order, best_fit = np.inf, None, None
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            fit = _fit_arima_if_converged(series, (p, 0, q))
            if fit is None:
                continue
            if fit.aic < best_aic:
                best_aic, best_order, best_fit = fit.aic, (p, 0, q), fit
    return best_order, best_fit


def _observed_span(df: pd.DataFrame, col: str) -> tuple[int, int]:
    """Positions of `col`'s first and last observed month (end exclusive).
    Months at either edge without a value (for MHW metrics: beyond the SST
    coverage, which arrives months after the response) are never filled
    (tests/test_mhw_missing_sst.py, tests/test_missing_edges.py); gaps
    inside the span are left to the caller."""
    observed = np.flatnonzero(df[col].notna().to_numpy())
    if len(observed) == 0:
        return 0, 0
    return int(observed[0]), int(observed[-1]) + 1


def compute_ccf_prewhitened(df: pd.DataFrame, driver: str, targets: list[str],
                             tau_max: int = TAU_MAX,
                             order: tuple[int, int, int] | None = None,
                             params: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Box-Jenkins pre-whitening CCF (Method E in the CCF robustness review):
    fit the best ARIMA(p,0,q) (by AIC) to the driver, apply that SAME fitted
    filter to each target series (ARIMA(...).filter(), not a fresh fit per
    target), and cross-correlate the two residual series. Ljung-Box on the
    driver's own residuals (lags 6/12/24) checks the filter actually left
    white noise before the CCF is trusted.

    `df` must be the full continuous (imputed) frame — EC50 residuals are
    restricted to real (non-imputed) months only *after* filtering, so the
    filter itself always sees an unbroken monthly series.

    `order`: normally left None (grid-searched by _best_arima_order -- see
    its docstring on why that choice isn't guaranteed reproducible across
    machines for near-degenerate drivers). Passing a fixed low order instead
    skips the search entirely and is what tests/test_mhw_analysis.py uses to
    exercise this function's fit-apply-correlate computation deterministically,
    independent of order selection.

    `params`: with a fixed `order`, the ARIMA parameters too. The driver is
    then filtered with them instead of fitted: no optimizer runs, and
    everything that follows (filters, residuals, masking of imputed months,
    pairs per lag, r, n, p) is deterministic arithmetic. Even with a fixed
    order the maximum likelihood is ill-conditioned on the MHW drivers (a
    1e-10 perturbation of the driver moves r by up to 4%, issue #9), so
    tests/test_mhw_analysis.py passes fixed parameters.
    """
    # The filter is estimated on the driver's observed span only; outside it
    # the driver residuals are missing, so a response month beyond the span
    # still pairs, at lag k, with the driver month k earlier.
    start, end = _observed_span(df, driver)
    driver_full = df[driver].iloc[start:end].ffill().values
    if params is not None:
        driver_fit = ARIMA(driver_full, order=order).filter(params)
    elif order is None:
        order, driver_fit = _best_arima_order(driver_full)
    else:
        driver_fit = _fit_arima_if_converged(driver_full, order)
    if driver_fit is None:
        return pd.DataFrame(), {}

    lb = acorr_ljungbox(driver_fit.resid, lags=[6, 12, 24], return_df=True)
    driver_resid = np.full(len(df), np.nan)
    driver_resid[start:end] = driver_fit.resid
    diagnostics = {
        "driver": driver,
        "order": list(order),
        "aic": float(driver_fit.aic),
        # both fitting paths above only ever return a converged fit; with
        # fixed params nothing was fitted
        "converged": True if params is None else None,
        "ljung_box_p": {int(lag): float(p) for lag, p in zip(lb.index, lb["lb_pvalue"])},
        "white_noise": bool((lb["lb_pvalue"] > 0.05).all()),
    }

    rows = []
    for target in targets:
        # Same for the target: filtered on its observed span, missing outside.
        t_start, t_end = _observed_span(df, target)
        target_full = df[target].iloc[t_start:t_end].ffill().values
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                target_filtered = ARIMA(target_full, order=order).filter(driver_fit.params)
        except Exception:
            continue
        target_resid = np.full(len(df), np.nan)
        target_resid[t_start:t_end] = target_filtered.resid
        target_resid = _mask_imputed(df, target, target_resid)

        for lag in range(0, tau_max + 1):
            if lag == 0:
                xa, ya = driver_resid, target_resid
            else:
                xa, ya = driver_resid[:-lag], target_resid[lag:]
            mask = ~(np.isnan(xa) | np.isnan(ya))
            if mask.sum() >= 10:
                r, p = stats.spearmanr(xa[mask], ya[mask])
            else:
                r, p = np.nan, np.nan
            rows.append(dict(driver=driver, variable=target, lag=lag,
                              spearman_r=r, p_value=p, n=int(mask.sum())))

    return pd.DataFrame(rows), diagnostics


def _print_best_lags(ccf_df: pd.DataFrame, label: str) -> None:
    best = (ccf_df.dropna(subset=["spearman_r"])
            .sort_values("p_value")
            .groupby("variable")
            .first()
            .reset_index()[["variable", "lag", "spearman_r", "p_value"]])
    print(f"✓ CCF ({label}) — best lag per variable:")
    for _, row in best.iterrows():
        print(f"  {row['variable']:25s}  lag={int(row['lag']):2d}  r={row['spearman_r']:+.3f}  p={row['p_value']:.4f}")


# ── 2. Granger causality ──────────────────────────────────────────────────────

def compute_granger(df: pd.DataFrame, driver: str, targets: list[str]) -> dict:
    """
    Granger test: does driver Granger-cause target?
    Returns dict of {variable: {"p": {lag: p_value}, "p_fdr": {lag: p_fdr}}}
    for lags 1..TAU_MAX. Uses first-differenced series for non-stationary
    variables. BH-FDR correction is applied within each variable's own family
    of TAU_MAX lag tests (non-independent tests of the same hypothesis) —
    same principle as the CCF panels' lag-family correction.
    """
    results = {}
    # Granger needs complete, contiguous rows: the series ends where the
    # driver does.
    start, end = _observed_span(df, driver)
    df = df.iloc[start:end]
    x = df[driver].ffill().bfill()

    for target in targets:
        # Filled inside its gaps only; the dropna below ends the series
        # where the target ends.
        y = df[target].ffill(limit_area="inside")
        # Difference both to help stationarity
        data = pd.concat([y.diff(), x.diff()], axis=1).dropna()
        data.columns = ["y", "x"]
        if len(data) < TAU_MAX * 3:
            results[target] = {}
            continue
        try:
            results[target] = granger_pvalues(data, TAU_MAX)
        except Exception as e:
            results[target] = {"error": str(e)}

    return results


def granger_pvalues(data: pd.DataFrame, max_lag: int) -> dict:
    """Granger F-test (ssr) of `x` on `y` (columns of `data`, already differenced, no gap) at lags 1..max_lag, with
    Benjamini-Hochberg over those lags: {"p": {lag: p}, "p_fdr": {lag: p}}. The one implementation behind the pipeline's
    compute_granger and the generic engine. Its printed tables are silenced by swapping sys.stdout for the whole process: it runs
    in the pipeline and in the `ccsu-run-study` subprocess, never inside the Streamlit process, where other threads print."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        # No verbose= kwarg: removed in recent statsmodels, and passing
        # it there raises TypeError instead of a deprecation warning. Without it
        # the test prints its tables: they go nowhere (the p values are returned).
        gc = grangercausalitytests(data[["y", "x"]], maxlag=max_lag)
    p_raw = {lag: float(gc[lag][0]["ssr_ftest"][1]) for lag in range(1, max_lag + 1)}
    p_fdr_arr = multipletests(list(p_raw.values()), method="fdr_bh")[1]
    p_fdr = {lag: float(p) for lag, p in zip(p_raw.keys(), p_fdr_arr)}
    return {"p": p_raw, "p_fdr": p_fdr}


# ── 3. ARDL cumulative response EC50 ~ MHW ───────────────────────────────────

def compute_ardl(df_real: pd.DataFrame, df_full: pd.DataFrame) -> pd.DataFrame:
    """
    Fit ARDL(p, q) for EC50 ~ MHW_peak_intensity using real EC50 measurements only.
    Builds a monthly-indexed series with NaN for missing months, then fits ARDL
    on the merged series. Reports cumulative impulse response (approximate).
    """
    # Monthly index from full series
    idx = df_full["Datetime"].dt.to_period("M")
    mhw_monthly = df_full.set_index(idx)["mhw_peak_intensity"]

    ec50_real = df_real.copy()
    ec50_real["period"] = ec50_real["Datetime"].dt.to_period("M")
    ec50_monthly = ec50_real.set_index("period")[RESPONSE_COL]

    # Align on common monthly periods
    common = mhw_monthly.index.intersection(ec50_monthly.index)
    y = ec50_monthly[common]
    x = mhw_monthly[common]
    data = pd.DataFrame({RESPONSE_COL: y, "MHW": x}).dropna()

    if len(data) < 20:
        print("  ARDL: insufficient aligned data")
        return pd.DataFrame()

    try:
        df_out, _fit, _names = ardl_lag_coefficients(data, RESPONSE_COL, 3, TAU_MAX)
        return df_out

    except Exception as e:
        print(f"  ARDL failed: {e}")
        return pd.DataFrame()


def ardl_lag_coefficients(data: pd.DataFrame, response: str, response_lags: int, max_lag: int):
    """ARDL of `data[response]` on its own `response_lags` lags and on `data["MHW"]` at lags 0..max_lag, HC1 errors; the rows
    are taken as consecutive. Returns the table (lag, coef, se, cumul, n_obs), the fit, and the parameter name of each lag
    (None where none matched). The one implementation behind the pipeline's compute_ardl and the generic engine."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARDL(data[response], lags=response_lags, exog=data[["MHW"]], order={"MHW": max_lag})
        fit   = model.fit(cov_type="HC1")

    # Extract MHW lag coefficients
    rows, names = [], []
    for lag in range(0, max_lag + 1):
        # statsmodels ARDL may name differently; search
        matches = [n for n in fit.params.index if f"MHW" in n and
                   (f".L{lag}" in n if lag > 0 else not any(f".L{k}" in n for k in range(1, max_lag+1)))]
        if matches:
            c = float(fit.params[matches[0]])
            se = float(fit.bse[matches[0]])
        else:
            c, se = np.nan, np.nan
        rows.append(dict(lag=lag, coef=c, se=se))
        names.append(matches[0] if matches else None)

    df_out = pd.DataFrame(rows)
    # Cumulative response
    df_out["cumul"] = df_out["coef"].cumsum()
    df_out["n_obs"] = int(len(data))
    return df_out, fit, names


# ── Main ──────────────────────────────────────────────────────────────────────

def _relabel_variable(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Output identity: the response's "variable" entry is its display
    label, never the internal RESPONSE_COL (see common.py)."""
    if "variable" not in frame.columns:
        return frame
    frame = frame.copy()
    frame["variable"] = frame["variable"].replace({RESPONSE_COL: label})
    return frame


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for "variable" fields below

    df, df_real, _, _ = load_data()

    # For CCF: use real response (NaN for imputed), full series for others
    df_ccf = df.copy()
    df_ccf[RESPONSE_COL] = _mask_imputed(df_ccf, RESPONSE_COL, df_ccf[RESPONSE_COL].values)

    driver  = "mhw_peak_intensity"
    targets = [c for c in ALL_COLS if c in df_ccf.columns]

    # 1a. CCF — raw levels (Method A: current draft method). Flagged in the CCF
    #     robustness review as confounded by shared non-stationary trend (all 13
    #     lags come out significant with no peak — the signature of spurious
    #     correlation, not a localized biological effect). Kept only for comparison.
    ccf_df = _relabel_variable(compute_ccf(df_ccf, driver, targets), label)
    ccf_df.to_csv(results / "ccf_results.csv", index=False)
    _print_best_lags(ccf_df, "raw levels")

    # 1b. CCF — first differences (Method C: primary robust result). Differencing
    #     is applied to the full continuous series first (so month-over-month
    #     deltas are never taken across a real-data gap), and the real-response-only
    #     mask is re-applied afterwards, matching method A's restriction.
    df_diff = difference_series(df, [driver] + targets)
    df_diff[RESPONSE_COL] = _mask_imputed(df, RESPONSE_COL, df_diff[RESPONSE_COL].values)
    ccf_diff_df = _relabel_variable(compute_ccf(df_diff, driver, targets), label)
    ccf_diff_df.to_csv(results / "ccf_results_diff.csv", index=False)
    _print_best_lags(ccf_diff_df, "first differences")

    # 1c. CCF — ARIMA pre-whitening (Method E), cross-checked against the two
    #     other MHW driver metrics (all vs response only, to keep runtime reasonable).
    prewhiten_parts, diagnostics_all = [], {}
    for alt_driver in ["mhw_peak_intensity", "mhw_days", "mhw_cum_intensity"]:
        if alt_driver not in df.columns:
            continue
        pw_targets = targets if alt_driver == driver else [RESPONSE_COL]
        pw_df, diag = compute_ccf_prewhitened(df, alt_driver, pw_targets)
        if not pw_df.empty:
            prewhiten_parts.append(_relabel_variable(pw_df, label))
            diagnostics_all[alt_driver] = diag

    if prewhiten_parts:
        pw_all = pd.concat(prewhiten_parts, ignore_index=True)
        pw_all.to_csv(results / "ccf_results_prewhitened.csv", index=False)
        (results / "prewhitening_diagnostics.json").write_text(json.dumps(diagnostics_all, indent=2))
        print(f"\n✓ CCF (ARIMA pre-whitening) — best lag, driver → {label}:")
        for alt_driver, diag in diagnostics_all.items():
            sub = pw_all[(pw_all["driver"] == alt_driver) & (pw_all["variable"] == label)]
            sub = sub.dropna(subset=["spearman_r"]).sort_values("p_value")
            if not sub.empty:
                b = sub.iloc[0]
                lb_ok = "residuals white noise" if diag["white_noise"] else "residual autocorrelation remains"
                print(f"  {alt_driver:22s} ARIMA{tuple(diag['order'])}  lag={int(b['lag']):2d}  "
                      f"r={b['spearman_r']:+.3f}  p={b['p_value']:.4f}  ({lb_ok})")

    # 2. Granger
    granger = compute_granger(df, driver, targets)
    # Output identity: a per-variable dict keyed by display name, never the
    # internal RESPONSE_COL (see common.py).
    granger = {(label if var == RESPONSE_COL else var): data for var, data in granger.items()}
    (results / "granger_results.json").write_text(json.dumps(granger, indent=2))
    print(f"\n✓ Granger causality saved for {len(granger)} variables")
    for var, lag_data in granger.items():
        if isinstance(lag_data, dict) and lag_data and "error" not in lag_data:
            p_fdr = lag_data["p_fdr"]
            min_p = min(p_fdr.values())
            best_lag = min(p_fdr, key=p_fdr.get)
            sig = "***" if min_p < 0.001 else "**" if min_p < 0.01 else "*" if min_p < 0.05 else "n.s."
            print(f"  MHW → {var:20s}  best lag={best_lag}  min_p_fdr={min_p:.4f}  {sig}")

    # 3. ARDL
    ardl_df = compute_ardl(df_real, df)
    if not ardl_df.empty:
        ardl_df.to_csv(results / "ardl_response.csv", index=False)
        print(f"\n✓ ARDL response saved ({len(ardl_df)} lags)")


# ── The generic engine (M1.9, ADR-0025 family F1, PROVISIONAL) ────────────────

DRIVER = "mhw_peak_intensity"
DRIVER_LABEL = "monthly peak heatwave intensity (°C above the heatwave threshold)"
MIN_EVENTS = 5              # fewer heatwaves: a correlation would measure a handful of months
MIN_DRIVER_SHARE = 0.10     # share of the months with a heatwave value above 0
MIN_PAIRS = 10              # a lag with fewer pairs is not tested (the rule of ccf_at_lags)


def min_ardl_months(max_lag: int) -> int:
    """Consecutive measured months the ARDL needs with lags 0..max_lag: 5(L+5)."""
    return 5 * (max_lag + 5)


# Measured in docs/adr/0000-decisioni-rimandate.md (item 10) and issue #9; the text is shown to the user, so it names neither.
PREWHITENING_REASON = ("not performed in the generic engine: the ARIMA order chosen for the driver, and so the ranks of the "
                       "residuals, are not reproducible across machines; the first differences are the detrended result")


def heatwave_minimums(full: pd.DataFrame, events: pd.DataFrame) -> dict:
    """The counts the heatwave analyses of the engine start from; raises AnalysisNotApplicable below the minimums."""
    from .study_frames import AnalysisNotApplicable
    driver = full[DRIVER] if DRIVER in full.columns else pd.Series(dtype=float)
    months = int(driver.notna().sum())
    nonzero = int((driver > 0).sum())
    if len(events) < MIN_EVENTS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_EVENTS} marine heatwaves, and the study has {len(events)}")
    if months == 0 or nonzero < MIN_DRIVER_SHARE * months:
        raise AnalysisNotApplicable(
            f"it needs a heatwave value above 0 in at least {MIN_DRIVER_SHARE:.0%} of the months, and the study has "
            f"{nonzero} of {months}: a correlation would measure the few months with a heatwave")
    return {"events": int(len(events)), "driver_months": months, "driver_nonzero_months": nonzero}


TEMPERATURE = "Temperature"     # the dataset's monthly mean of the daily SST the heatwaves are detected from
TEMPERATURE_REASON = ("left out: it is the monthly mean of the same daily sea-surface temperature the heatwaves are detected "
                      "from, so its correlation with the heatwave intensity is circular")


def _bh(p: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def _lag_table(raw: pd.DataFrame, adverse_sign: int, *, bh: bool) -> pd.DataFrame:
    """The engine's columns on a ccf_at_lags table (variables by their id; the response is `response`): BH within each
    variable and BH over every test of the table together (when the family is inferential), the smallest detectable |r| for
    the pairs of each lag, r in the adverse direction for the response."""
    from .study_frames import min_detectable_r
    out = raw.copy()
    if bh:
        out["p_bh"] = np.nan
        for _, idx in out.groupby("variable", sort=False).groups.items():
            out.loc[idx, "p_bh"] = _bh(out.loc[idx, "p_value"])
        out["p_bh_all"] = _bh(out["p_value"])
    out["min_detectable_r"] = [min_detectable_r(int(n)) if n >= MIN_PAIRS else np.nan for n in out["n"]]
    out["r_toward_adverse"] = np.where(out["variable"] == RESPONSE_COL, adverse_sign * out["spearman_r"], np.nan)
    return out


ECHO_RULE = ("probable echo (PROVISIONAL, ADR-0025): the lags with corrected p < alpha, by decreasing |r| (on a tie the smaller "
             "lag); the first is kept; each next one is kept when its partial Spearman correlation given the lags already kept "
             "has p < alpha (uncorrected), else it is marked a probable echo of the nearest kept lag (on a tie the stronger); when "
             "the partial cannot be computed (no rows with all the lags, too few degrees of freedom, a constant residual) the lag "
             "is 'not checked': neither kept nor echo, and it conditions no later lag. A reading mark, not a test: it changes no "
             "p, no corrected p and no count")
ECHO_COLUMNS = ("echo_of", "echo_check", "partial_r", "partial_p", "partial_n")
KEPT, ECHO, NOT_CHECKED = "kept", "echo", "not checked"      # the values of `echo_check` on a lag that passes


def _lagged(x: np.ndarray, k: int) -> np.ndarray:
    return x if k == 0 else np.r_[np.full(k, np.nan), x[:-k]]


def _partial_spearman(y: np.ndarray, x: np.ndarray, j: int, kept: list[int]) -> tuple[float, float, int]:
    """Spearman of y(t) with x(t-j) given x(t-s) for every kept s: on the rows where all are present, the OLS residuals of the
    ranks of both on the ranks of the kept lags and an intercept, their Pearson r, p from t with n-2-|kept| degrees of freedom."""
    cols = [_lagged(x, j), *(_lagged(x, s) for s in kept)]
    m = np.isfinite(y)
    for c in cols:
        m &= np.isfinite(c)
    n, dof = int(m.sum()), int(m.sum()) - 2 - len(kept)
    if dof < 1:
        return np.nan, np.nan, n
    ry, rx = stats.rankdata(y[m]), stats.rankdata(cols[0][m])
    z = np.column_stack([np.ones(n), *(stats.rankdata(c[m]) for c in cols[1:])])
    ey = ry - z @ np.linalg.lstsq(z, ry, rcond=None)[0]
    ex = rx - z @ np.linalg.lstsq(z, rx, rcond=None)[0]
    r = float(np.corrcoef(ey, ex)[0, 1])
    t = r * np.sqrt(dof / (1 - r * r)) if abs(r) < 1 else np.inf * np.sign(r)
    return r, float(2 * stats.t.sf(abs(t), dof)), n


def echo_marks(frame: pd.DataFrame, driver: str, target: str, table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """The reading mark "probable echo of lag k" on a first-difference lag table of one target (ECHO_RULE): `frame` holds the
    differenced driver and target on consecutive months, `table` the lags with `spearman_r` and `p_bh`. Returns ECHO_COLUMNS on
    the index of `table`: `echo_check` (KEPT, ECHO or NOT_CHECKED) on every lag that passes, `echo_of` on the ECHO ones, the
    partial correlation, its p and its rows on every passing lag but the first. Never changes `table`. Called by the engine only
    (run_study, run_in_study), never for Livorno's pipeline."""
    out = pd.DataFrame({"echo_of": pd.array([pd.NA] * len(table), dtype="Int64"),
                        "echo_check": pd.Series([None] * len(table), index=table.index, dtype=object),
                        "partial_r": np.nan, "partial_p": np.nan,
                        "partial_n": pd.array([pd.NA] * len(table), dtype="Int64")}, index=table.index)
    passing = table[table["p_bh"] < alpha]
    order = sorted(passing.index, key=lambda i: (-abs(passing.at[i, "spearman_r"]), int(passing.at[i, "lag"])))
    x, y = frame[driver].to_numpy(float), frame[target].to_numpy(float)
    kept: list[int] = []
    for i in order:
        j = int(passing.at[i, "lag"])
        if not kept:
            kept.append(j)
            out.loc[i, "echo_check"] = KEPT
            continue
        r, p, n = _partial_spearman(y, x, j, kept)
        out.loc[i, ["partial_r", "partial_p"]] = r, p
        out.loc[i, "partial_n"] = n
        if not np.isfinite(p):                # no partial: neither kept nor echo, and it conditions no later lag
            out.loc[i, "echo_check"] = NOT_CHECKED
        elif p < alpha:
            kept.append(j)
            out.loc[i, "echo_check"] = KEPT
        else:
            out.loc[i, "echo_check"] = ECHO
            out.loc[i, "echo_of"] = min(kept, key=lambda s: abs(s - j))      # `kept` runs from the strongest: a tie goes to it
    return out


def lag1_autocorrelation(x) -> float | None:
    """The lag-1 autocorrelation of a series (one mean and one variance over the values present), over the consecutive pairs
    both present; None when there is no such pair."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    both = ok[1:] & ok[:-1]
    if not both.any():
        return None
    c = x - x[ok].mean()
    return float((c[1:][both] * c[:-1][both]).sum() / both.sum() / (c[ok] ** 2).mean())


def untested_reason(n: int) -> str:
    """Why a lag with `n` pairs has no p value (shared with the severe arm of mhw_robustness)."""
    return (f"fewer than {MIN_PAIRS} pairs ({n})" if n < MIN_PAIRS else
            f"{n} pairs, but one of the two series has the same value in all of them: no rank correlation")


def _span(run_frame: pd.DataFrame) -> dict:
    if run_frame.empty:
        return {"run_start": None, "run_end": None, "months": 0}
    return {"run_start": f"{run_frame['Datetime'].iloc[0]:%Y-%m}", "run_end": f"{run_frame['Datetime'].iloc[-1]:%Y-%m}",
            "months": int(len(run_frame))}


def run_in_study(run):
    """The generic engine: the monthly peak heatwave intensity against every environmental variable of the study and the
    response (real months only), lags 0..analysis.max_lag_months.

    - lagged Spearman correlation on the levels (`ccf_results.csv`): descriptive, confounded by trend and season;
    - on first differences (`ccf_results_diff.csv`): a response difference only between two consecutive real months;
      Benjamini-Hochberg within each variable; a lag with fewer than MIN_PAIRS pairs is not tested and is said; the lags that
      pass carry the reading mark of a probable echo (`echo_marks`, within each variable), which changes no p and no count;
    - Granger causality on the differences (`granger_results.json`), on the longest run of consecutive months where the driver
      and the variable both have a value (nothing filled), when the run is at least max(3L, 2L+31) months; BH over the lags;
    - ARDL of the response on the driver (`ardl_response.csv`), on the longest run of consecutive real months, when it is at
      least 5(L+5) months: coefficients and the cumulative effect with its 95% interval (descriptive);
    - the ARIMA pre-whitened correlation is not performed (PREWHITENING_REASON).
    What ran and why a part did not is in `mhw_analysis_summary.json`."""
    from .run_study import consecutive_real_difference
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note, longest_contiguous_run
    f, L = run.frames, run.spec.analysis.max_lag_months
    sign, alpha = run.adverse_sign, run.spec.analysis.alpha
    full = f.full.sort_values("Datetime").reset_index(drop=True)
    counts = heatwave_minimums(full, f.events)
    real = full[RESPONSE_COL].where(~full[IMPUTED_COL].astype(bool))
    variables = [c for c in f.variables if c != TEMPERATURE]
    targets = [*variables, RESPONSE_COL]
    excluded = [{"variable": TEMPERATURE, "reason": TEMPERATURE_REASON}] if TEMPERATURE in f.variables else []

    levels = full[["Datetime", DRIVER, *variables]].copy()
    levels[RESPONSE_COL] = real
    diff = levels[["Datetime"]].copy()
    for c in (DRIVER, *variables):
        diff[c] = full[c].diff()          # rows are consecutive months: a difference across a missing month is missing
    diff[RESPONSE_COL] = consecutive_real_difference(full, RESPONSE_COL, IMPUTED_COL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ccf_lev = _lag_table(ccf_at_lags(levels, DRIVER, targets, L), sign, bh=False)
        ccf_dif = _lag_table(ccf_at_lags(diff, DRIVER, targets, L), sign, bh=True)
    if ccf_dif["p_value"].notna().sum() == 0:
        raise AnalysisNotApplicable(f"no lag has {MIN_PAIRS} pairs of consecutive months for any variable")
    # the reading mark of the probable echoes, per variable on its own correction (ECHO_RULE): it changes no column above
    ccf_dif = ccf_dif.join(pd.concat([echo_marks(diff, DRIVER, v, ccf_dif.loc[idx], alpha)
                                      for v, idx in ccf_dif.groupby("variable", sort=False).groups.items()]))
    not_performed = [{"family": f"first differences: {r.variable}", "lag": int(r.lag), "n": int(r.n), "reason": untested_reason(int(r.n))}
                     for r in ccf_dif[ccf_dif["p_value"].isna()].itertuples()]
    families = [{"id": f"first differences: {v}", "inferential": True, "correction": "Benjamini-Hochberg within the family",
                 "declared": L + 1, "performed": int(sub["p_value"].notna().sum()),
                 "significant": int((sub["p_bh"] < alpha).sum())} for v, sub in ccf_dif.groupby("variable", sort=False)]
    families += [{"id": f"levels: {v}", "inferential": False, "correction": None, "declared": 0, "performed": 0,
                  "reason": "descriptive: trend and season are shared"} for v in targets]

    granger, granger_state = {}, {}
    min_granger = max(3 * L, 2 * L + 31)
    for target in targets:
        frame = pd.DataFrame({"Datetime": full["Datetime"], "x": full[DRIVER], "y": real if target == RESPONSE_COL else full[target]})
        stretch = longest_contiguous_run(frame, ["x", "y"])
        state = _span(stretch)
        if len(stretch) < min_granger:
            state.update(status="not_performed", reason=(
                f"the longest run of consecutive months with both values is {len(stretch)} months, and it needs {min_granger} "
                f"(max(3L, 2L+31) with L={L})"))
        else:
            data = pd.concat([stretch["y"].diff(), stretch["x"].diff()], axis=1).dropna()
            data.columns = ["y", "x"]
            try:
                granger[target] = granger_pvalues(data, L)
                state.update(status="runs")
            except Exception as e:          # said on the page, never dropped
                state.update(status="failed", reason=f"{type(e).__name__}: {e}")
        granger_state[target] = state
        g = granger.get(target)
        families.append({"id": f"Granger: {target}", "inferential": True, "correction": "Benjamini-Hochberg within the family",
                         "declared": L, "performed": len(g["p"]) if g else 0,
                         "significant": sum(p < alpha for p in g["p_fdr"].values()) if g else 0})
        if not g:
            not_performed.append({"family": f"Granger: {target}", "lag": None, "n": state["months"], "reason": state["reason"]})

    ardl_state = {"response_lags": run.spec.analysis.mhw_lags.ardl_response_lags, "exog_lags": L}
    min_ardl = min_ardl_months(L)
    stretch = longest_contiguous_run(pd.DataFrame({"Datetime": full["Datetime"], RESPONSE_COL: real, "MHW": full[DRIVER]}),
                                     [RESPONSE_COL, "MHW"])
    ardl_state.update(_span(stretch))
    ardl = None
    if len(stretch) < min_ardl:
        ardl_state.update(status="not_performed", reason=(
            f"the longest run of consecutive months with a measured response and a heatwave value is {len(stretch)} months, "
            f"and it needs {min_ardl} (5(L+5) with L={L})"))
    else:
        try:
            ardl, fit, names = ardl_lag_coefficients(stretch, RESPONSE_COL, ardl_state["response_lags"], L)
            cov = fit.cov_params()
            se = []
            for k in range(len(names)):
                used = [n for n in names[:k + 1] if n is not None]
                se.append(float(np.sqrt(cov.loc[used, used].to_numpy().sum())) if len(used) == k + 1 else np.nan)
            ardl["cumul_se"] = se
            ardl["cumul_ci_low"] = ardl["cumul"] - 1.96 * ardl["cumul_se"]
            ardl["cumul_ci_high"] = ardl["cumul"] + 1.96 * ardl["cumul_se"]   # a 95% interval, whatever alpha the study declares
            ardl_state.update(status="runs")
        except Exception as e:
            ardl_state.update(status="failed", reason=f"{type(e).__name__}: {e}")

    performed_ccf = int(ccf_dif["p_value"].notna().sum())
    performed_granger = sum(len(g["p"]) for g in granger.values())
    summary = {
        "driver": DRIVER, "driver_label": DRIVER_LABEL, "max_lag_months": L, "alpha": alpha, "min_pairs": MIN_PAIRS, **counts,
        "excluded": excluded,
        "ccf_levels": {"inferential": False, "reason": "levels share trend and seasonal cycle: their p values are not a test of "
                                                        "a lagged effect"},
        "ccf_diff": {"inferential": True, "correction": "Benjamini-Hochberg within each variable, and over all its tests together",
                     "pairs": "consecutive months; for the response both months measured", "tests": performed_ccf,
                     "significant_within": int((ccf_dif["p_bh"] < alpha).sum()),
                     "significant_all": int((ccf_dif["p_bh_all"] < alpha).sum())},
        "echo_rule": ECHO_RULE, "driver_diff_acf1": lag1_autocorrelation(diff[DRIVER]),
        "prewhitening": {"status": "not_performed", "reason": PREWHITENING_REASON},
        "granger": {"min_months": min_granger, "correction": "Benjamini-Hochberg within each variable", "tests": performed_granger,
                    "variables": granger_state},
        "ardl": {"min_months": min_ardl, **ardl_state},
        "tests": {"declared": len(targets) * (2 * L + 1), "performed": performed_ccf + performed_granger,
                  "not_performed": not_performed, "families": families},
    }
    ccf_lev.to_csv(run.out / "ccf_results.csv", index=False)
    ccf_dif.to_csv(run.out / "ccf_results_diff.csv", index=False)
    (run.out / "granger_results.json").write_text(json.dumps(granger, indent=2))
    files = ["ccf_results.csv", "ccf_results_diff.csv", "granger_results.json"]
    if ardl is not None:
        ardl.to_csv(run.out / "ardl_response.csv", index=False)
        files.append("ardl_response.csv")
    (run.out / "mhw_analysis_summary.json").write_text(json.dumps(summary, indent=2))
    files.append("mhw_analysis_summary.json")
    notes = ["ARIMA pre-whitened correlation: " + PREWHITENING_REASON + "."]
    if excluded:
        notes.append("The monthly temperature is " + TEMPERATURE_REASON + ".")
    untested = sum(1 for x in not_performed if x["family"].startswith("first differences"))
    if untested:
        notes.append(Note(f"{untested} lag(s) of the first differences not tested (the reasons are in the summary file).", "data"))
    return AnalysisOutcome(files=files, tests=summary["tests"]["performed"], notes=notes)


if __name__ == "__main__":
    run()
