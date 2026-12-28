"""
Robustness battery for the MHW -> EC50 lag hypothesis: a set of methodologically
independent checks beyond the primary CCF/Granger/SEA/DLNM suite, added after
the 2026-07 site-coordinate bug investigation to give the dashboard an honest,
reproducible answer to "is there really no way to find this relationship?"
rather than a one-off exploration that lives only in a chat transcript.

Methods (each answers the same question from a different angle):
  1. Severe/Extreme-only driver CCF — only intense events count, not all MHWs.
  2. Direct summer (JJA) temperature anomaly vs EC50 — bypasses MHW detection
     entirely, tests the more fundamental thermal-stress hypothesis.
  3. Random Forest / Gradient Boosting on all lagged MHW features at once,
     scored with blocked time-series cross-validation — a nonlinear,
     multivariate check for combined/interaction effects a pairwise CCF
     would miss.
  4. Convergent Cross Mapping (Sugihara et al. 2012) — nonlinear dynamical-
     systems causality, doesn't assume linearity or Granger's precedence
     logic.
  5. Wavelet coherence in the 1-8 month band, with circular-shift surrogate
     significance — checks for time-localized coupling that a whole-record
     linear correlation could average away.

Outputs (results/):
    results/robustness_severe_ccf.csv
    results/robustness_summer_temp.csv
    results/robustness_ml_importance.csv
    results/robustness_ml_cv_r2.json
    results/robustness_ccm.csv
    results/robustness_wavelet.json
"""
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import multipletests
from .common import load_data, default_results_dir, TAU_MAX, RESPONSE_COL, IMPUTED_COL, SPLIT_DATE, default_response_spec
from .mhw_analysis import compute_ccf, difference_series, compute_ccf_prewhitened, _mask_imputed

RNG_SEED = 0


# ── 1. Severe/Extreme-only driver ───────────────────────────────────────────

# Why the ARIMA-prewhitened arm is marked not_applicable below -- see issue
# #9, where the investigation behind this choice is documented. The reason
# written to the output is a method description plus counts computed in the
# run, never figures from that investigation.
def _arima_not_applicable_reason(driver_monthly: pd.Series, label: str) -> str:
    nonzero = driver_monthly[driver_monthly > 0]
    after = int((nonzero.index >= SPLIT_DATE).sum())
    return (
        f"{after} of {len(nonzero)} nonzero months of mhw_severe_intensity fall on or after "
        f"the {label} split date ({SPLIT_DATE:%Y-%m}). The ARIMA filter is estimated on the "
        "driver alone and does not remove a structural break in the target, so for an "
        "event driver concentrated on one side of the break the residual correlation can "
        "reflect the break rather than a lagged response. The first-differenced arm "
        "(r_diff/p_diff) does not depend on an estimated filter and is the retained result "
        "for this driver."
    )


SEVERE = ("Severe", "Extreme")       # Hobday et al. (2018) categories 3 and 4


def with_severe_driver(df_full: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """`df_full` with `mhw_severe_intensity`: the largest peak intensity of a Severe or Extreme event peaking in the month,
    0 in a month of the catalogue without one, missing where the catalogue is (a month without heatwave metrics). The one
    implementation behind the pipeline's run_severe_ccf and the generic engine."""
    sev = events[events["category"].isin(list(SEVERE))].copy()
    sev["peak_month"] = pd.to_datetime(sev["peak_date"]).dt.to_period("M").dt.to_timestamp()
    sev_monthly = sev.groupby("peak_month")["intensity_max"].max().rename("mhw_severe_intensity")

    df2 = df_full.merge(sev_monthly, left_on="Datetime", right_index=True, how="left")
    df2["mhw_severe_intensity"] = df2["mhw_severe_intensity"].fillna(0.0)
    # 0 means "no severe event" only where the MHW catalogue exists: months
    # beyond the SST coverage stay missing (tests/test_mhw_missing_sst.py).
    df2.loc[df2["mhw_days"].isna(), "mhw_severe_intensity"] = np.nan
    return df2


def run_severe_ccf(df_full: pd.DataFrame, events: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict]:
    df2 = with_severe_driver(df_full, events)

    driver, targets = "mhw_severe_intensity", [RESPONSE_COL]
    df_ccf = df2.copy()
    df_ccf[RESPONSE_COL] = _mask_imputed(df_ccf, RESPONSE_COL, df_ccf[RESPONSE_COL].values)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = compute_ccf(df_ccf, driver, targets)
        df_diff = difference_series(df2, [driver] + targets)
        df_diff[RESPONSE_COL] = _mask_imputed(df2, RESPONSE_COL, df_diff[RESPONSE_COL].values)
        diff = compute_ccf(df_diff, driver, targets)
        pw, diag = compute_ccf_prewhitened(df2, driver, targets)

    raw = raw.rename(columns={"spearman_r": "r_raw", "p_value": "p_raw"})
    diff = diff.rename(columns={"spearman_r": "r_diff", "p_value": "p_diff"})
    pw = pw.rename(columns={"spearman_r": "r_arima", "p_value": "p_arima"})
    out = raw.merge(diff[["lag", "r_diff", "p_diff"]], on="lag") \
             .merge(pw[["lag", "r_arima", "p_arima"]], on="lag", how="left")
    out = out[["lag", "r_raw", "p_raw", "r_diff", "p_diff", "r_arima", "p_arima", "n"]]

    out["r_arima"] = np.nan
    out["p_arima"] = np.nan
    note = {
        "driver": driver,
        "arm": "arima_prewhitened",
        "status": "not_applicable",
        "reason": _arima_not_applicable_reason(df2.set_index("Datetime")["mhw_severe_intensity"], label),
        "diagnostics": diag,
    }
    return out, note


# ── 2. Direct summer temperature anomaly ────────────────────────────────────

def run_summer_temp(df_full: pd.DataFrame, df_real: pd.DataFrame) -> pd.DataFrame:
    return warm_season_ccf(df_full, df_real, months=(6, 7, 8), max_lag=TAU_MAX, full_season=False)


def season_year(dates: pd.Series, months) -> pd.Series:
    """The year of the central month of the season each date (a month of `months`, three consecutive months) belongs to:
    for June-August the calendar year; for December-February the year of January."""
    pos = dates.dt.month.map({m: i for i, m in enumerate(months)})
    return pd.Series([(d - pd.DateOffset(months=int(k) - 1)).year for d, k in zip(dates, pos)], index=dates.index, dtype=int)


def warm_season_ccf(df_full: pd.DataFrame, df_real: pd.DataFrame, *, months, max_lag: int, full_season: bool) -> pd.DataFrame:
    """Spearman r between the detrended mean temperature of a season (three consecutive `months`; trend: centred 25-month
    mean, at least 12 values) and the response `lag` months after the 15th of the season's central month, lags 0..max_lag, on
    lags with at least 10 pairs. Each season gives at most one pair per lag, so n counts years. With `full_season` a season
    with a month without temperature is left out. The one implementation behind run_summer_temp and the generic engine."""
    d = df_full.sort_values("Datetime").reset_index(drop=True).copy()
    d["temp_trend"] = d["Temperature"].rolling(window=25, center=True, min_periods=12).mean()
    d["temp_detrended"] = d["Temperature"] - d["temp_trend"]
    in_season = d[d["Datetime"].dt.month.isin(list(months))]
    grouped = in_season.groupby(season_year(in_season["Datetime"], months))["temp_detrended"]
    jja = grouped.mean().rename("jja_temp_anom")
    if full_season:
        jja = jja[grouped.count() == len(months)]
    jja.index = jja.index.astype(int)
    ref_month = months[1]

    rows = []
    for _, r in df_real.iterrows():
        dt = r["Datetime"]
        for ref_year in range(dt.year, dt.year - max_lag // 12 - 2, -1):
            ref_date = pd.Timestamp(year=ref_year, month=ref_month, day=15)
            lag_months = (dt.year - ref_date.year) * 12 + (dt.month - ref_date.month)
            if 0 <= lag_months <= max_lag and ref_year in jja.index:
                rows.append({"lag": lag_months, RESPONSE_COL: r[RESPONSE_COL], "jja_anom": jja.loc[ref_year]})
    lag_df = pd.DataFrame(rows, columns=["lag", RESPONSE_COL, "jja_anom"])

    out = []
    for lag in range(max_lag + 1):
        sub = lag_df[lag_df.lag == lag]
        if len(sub) >= 10:
            r, p = stats.spearmanr(sub["jja_anom"], sub[RESPONSE_COL])
            out.append(dict(lag=lag, n=len(sub), r=r, p=p))
    return pd.DataFrame(out, columns=["lag", "n", "r", "p"])


# ── 3. ML: all lags at once, out-of-sample ──────────────────────────────────

def run_ml_battery(df_full: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    return ml_battery(df_full, max_lag=TAU_MAX, seed=RNG_SEED, n_repeats=100)


def ml_battery(df_full: pd.DataFrame, *, max_lag: int, seed: int, n_repeats: int) -> tuple[pd.DataFrame, dict]:
    """Gradient boosting scored out of sample (5 blocked splits) with and without the lagged heatwave features (peak
    intensity and days, lags 0..max_lag), and the permutation importance (n_repeats shuffles per feature) of a random
    forest. The one implementation behind run_ml_battery and the generic engine."""
    d = df_full.sort_values("Datetime").reset_index(drop=True)
    feat = pd.DataFrame({"Datetime": d["Datetime"]})
    for lag in range(0, max_lag + 1):
        feat[f"mhw_peak_lag{lag}"] = d["mhw_peak_intensity"].shift(lag)
        feat[f"mhw_days_lag{lag}"] = d["mhw_days"].shift(lag)
    feat["time_index"] = (d["Datetime"] - d["Datetime"].min()).dt.days / 365.25
    feat["month_sin"] = np.sin(2 * np.pi * d["Datetime"].dt.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * d["Datetime"].dt.month / 12)

    real_mask = ~d[IMPUTED_COL]
    Xr = feat.drop(columns=["Datetime"])[real_mask.values].reset_index(drop=True)
    yr = d[RESPONSE_COL][real_mask.values].reset_index(drop=True)
    Xr = Xr.dropna()
    yr = yr.loc[Xr.index].reset_index(drop=True)
    Xr = Xr.reset_index(drop=True)

    mhw_cols = [c for c in Xr.columns if c.startswith("mhw_")]
    trend_cols = ["time_index", "month_sin", "month_cos"]

    def cv_r2(X, y, n_splits=5):
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []
        for train_idx, test_idx in tscv.split(X):
            if len(train_idx) < 20 or len(test_idx) < 5:
                continue
            m = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=seed)
            m.fit(X.iloc[train_idx], y.iloc[train_idx])
            scores.append(r2_score(y.iloc[test_idx], m.predict(X.iloc[test_idx])))
        return scores

    s_trend = cv_r2(Xr[trend_cols], yr)
    s_full = cv_r2(Xr[trend_cols + mhw_cols], yr)

    rf = RandomForestRegressor(n_estimators=500, max_depth=4, random_state=seed, min_samples_leaf=5)
    rf.fit(Xr[trend_cols + mhw_cols], yr)
    pi = permutation_importance(rf, Xr[trend_cols + mhw_cols], yr, n_repeats=n_repeats,
                                 random_state=seed, scoring="r2")
    imp = pd.Series(pi.importances_mean, index=trend_cols + mhw_cols).sort_values(ascending=False)
    imp_df = imp.reset_index()
    imp_df.columns = ["feature", "permutation_importance"]

    summary = dict(
        n_obs=int(len(Xr)),
        cv_r2_trend_only=[float(s) for s in s_trend],
        cv_r2_trend_only_mean=float(np.mean(s_trend)),
        cv_r2_with_mhw=[float(s) for s in s_full],
        cv_r2_with_mhw_mean=float(np.mean(s_full)),
        mhw_helps_out_of_sample=bool(np.mean(s_full) > np.mean(s_trend)),
    )
    return imp_df, summary


# ── 4. Convergent Cross Mapping ──────────────────────────────────────────────

def run_ccm(df_full: pd.DataFrame, label: str) -> pd.DataFrame:
    # Months beyond the SST coverage have no MHW metrics; they are the last
    # months of the record, so dropping them keeps the series contiguous.
    d = df_full[df_full["mhw_peak_intensity"].notna()]
    return ccm_skill(d, label, E=3, tau=1)


def ccm_skill(d: pd.DataFrame, label: str, *, E: int, tau: int) -> pd.DataFrame:
    """Convergent cross mapping between the monthly peak heatwave intensity and the response of `d` (consecutive months, no
    gap), standardised, embedded with E dimensions `tau` months apart, the last quarter held out; the skill in both
    directions by library length. The one implementation behind run_ccm and the generic engine."""
    import skccm as ccm
    from skccm.utilities import train_test_split

    d = d.sort_values("Datetime").reset_index(drop=True)
    x = d["mhw_peak_intensity"].values.astype(float)
    y = d[RESPONSE_COL].values.astype(float)
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()

    X1 = ccm.Embed(x).embed_vectors_1d(tau, E)
    X2 = ccm.Embed(y).embed_vectors_1d(tau, E)
    x1tr, x1te, x2tr, x2te = train_test_split(X1, X2, percent=0.75)

    model = ccm.CCM()
    lib_lens = np.arange(10, min(len(x1tr), len(x2tr)), 8)
    model.fit(x1tr, x2tr)
    model.predict(x1te, x2te, lib_lengths=lib_lens)
    sc1, sc2 = model.score()

    # Generic column names (an output key is a schema the dashboard reads);
    # the response's identity is recorded as a value, never in a key.
    return pd.DataFrame({
        "lib_length": lib_lens,
        "skill_mhw_to_response": sc1,  # response's manifold recovering MHW info -> evidence MHW drives the response
        "skill_response_to_mhw": sc2,  # reverse direction, should be weaker if causality is one-directional
        "response_label": label,
    })


# ── 5. Wavelet coherence with surrogate significance ────────────────────────

def run_wavelet_coherence(df_full: pd.DataFrame, n_surrogates: int = 100) -> dict:
    # Months beyond the SST coverage have no MHW metrics; they are the last
    # months of the record, so dropping them keeps the series contiguous.
    d = df_full[df_full["mhw_peak_intensity"].notna()]
    observed, null_stats = wavelet_coherence(d, n_surrogates=n_surrogates, band=(1, 8), seed=RNG_SEED)
    p_value = float((null_stats >= observed).mean())

    return dict(
        band_months=[1, 8], observed_mean_coherence=observed,
        null_mean=float(null_stats.mean()), null_sd=float(null_stats.std()),
        n_surrogates=n_surrogates, p_value=p_value,
    )


def wavelet_coherence(d: pd.DataFrame, *, n_surrogates: int, band, seed: int) -> tuple[float, np.ndarray]:
    """Mean Morlet wavelet coherence between the monthly peak heatwave intensity and the response of `d` (consecutive months,
    no gap) over the periods of `band` (months), and the same mean for `n_surrogates` circular shifts of the response by at
    least 12 months (the cross-relation destroyed, each series' own autocorrelation kept). The one implementation behind
    run_wavelet_coherence and the generic engine."""
    import pycwt as wavelet

    d = d.sort_values("Datetime").reset_index(drop=True)
    x = d["mhw_peak_intensity"].values.astype(float)
    y = d[RESPONSE_COL].values.astype(float)
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()

    WCT, _aWCT, _coi, freq, _sig = wavelet.wct(x, y, 1, sig=False, wavelet="morlet")
    period = 1 / freq
    band_mask = (period >= band[0]) & (period <= band[1])
    observed = float(WCT[band_mask, :].mean())

    rng = np.random.default_rng(seed)
    n = len(y)
    null_stats = []
    for _ in range(n_surrogates):
        shift = rng.integers(12, n - 12)
        y_shift = np.roll(y, shift)
        WCT_s, *_ = wavelet.wct(x, y_shift, 1, sig=False, wavelet="morlet")
        null_stats.append(float(WCT_s[band_mask, :].mean()))
    return observed, np.array(null_stats)


# ── Main ──────────────────────────────────────────────────────────────────────

def run(response=None, results=None) -> None:
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for output text and values below
    df_full, df_real, events, monthly = load_data()

    print("── Robustness battery: 5 independent checks on the MHW->EC50 lag hypothesis ──")

    severe, severe_note = run_severe_ccf(df_full, events, label)
    severe.to_csv(results / "robustness_severe_ccf.csv", index=False)
    (results / "robustness_severe_ccf_note.json").write_text(json.dumps(severe_note, indent=2))
    print(f"✓ 1/5 Severe/Extreme-only CCF ({len(events[events.category.isin(['Severe','Extreme'])])} events) "
          f"-- ARIMA arm marked not applicable, see robustness_severe_ccf_note.json")

    summer = run_summer_temp(df_full, df_real)
    summer.to_csv(results / "robustness_summer_temp.csv", index=False)
    print("✓ 2/5 Direct summer-temperature CCF")

    imp_df, ml_summary = run_ml_battery(df_full)
    imp_df.to_csv(results / "robustness_ml_importance.csv", index=False)
    (results / "robustness_ml_cv_r2.json").write_text(json.dumps(ml_summary, indent=2))
    print(f"✓ 3/5 ML battery (RF/GBM, {ml_summary['n_obs']} obs, "
          f"MHW {'helps' if ml_summary['mhw_helps_out_of_sample'] else 'does NOT help'} out-of-sample)")

    try:
        ccm_df = run_ccm(df_full, label)
        ccm_df.to_csv(results / "robustness_ccm.csv", index=False)
        print("✓ 4/5 Convergent Cross Mapping")
    except ImportError:
        print("⚠ 4/5 Convergent Cross Mapping skipped (skccm not installed)")

    try:
        wct = run_wavelet_coherence(df_full)
        (results / "robustness_wavelet.json").write_text(json.dumps(wct, indent=2))
        print(f"✓ 5/5 Wavelet coherence (1-8mo band, surrogate p={wct['p_value']:.3f})")
    except ImportError:
        print("⚠ 5/5 Wavelet coherence skipped (pycwt not installed)")

    print("✓ mhw_robustness complete")


# ── The generic engine (M1.9, ADR-0025 family F1, PROVISIONAL) ────────────────

MIN_SEVERE_EVENTS, MIN_SEVERE_MONTHS = 3, 3     # two events in two months produced tests above Bonferroni (ADR-0024)
MIN_SEVERE_PAIRS = 10                           # pairs of a lag where the severe driver changes: below, the ranks are mostly ties
MIN_ML_MONTHS = 100                             # real months with every lagged feature: 5 blocks, >= 20 to train, >= 5 to test
MIN_RUN_MONTHS = 96                             # consecutive real months for cross mapping and wavelet coherence
FAMILY_OF = {"severe": "severe events: first differences", "summer": "warm season", "ml": "machine learning",
             "ccm": "convergent cross mapping", "wavelet": "wavelet coherence"}
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
               "December")


def monthly_climatology(full: pd.DataFrame, baseline: tuple[int, int]) -> pd.Series:
    """The mean monthly temperature of each calendar month (1-12) over the baseline years."""
    years = full["Datetime"].dt.year
    clim = full[(years >= baseline[0]) & (years <= baseline[1])].groupby(full["Datetime"].dt.month)["Temperature"].mean()
    return clim.reindex(range(1, 13))


def warmest_months(full: pd.DataFrame, baseline: tuple[int, int]) -> list[int]:
    """The three consecutive calendar months (December to February counts) with the highest mean monthly temperature over
    the baseline years; the earliest window when two are equal."""
    clim = monthly_climatology(full, baseline)
    windows = [[(start - 1 + k) % 12 + 1 for k in range(3)] for start in range(1, 13)]
    means = [clim.loc[w].mean() for w in windows]
    return windows[int(np.nanargmax(means))]


def _bh(p: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def run_in_study(run):
    """The generic engine: five checks of the heatwave -> response relation from different angles, each run when the data of
    the study can carry it and otherwise said not run with the reason (`mhw_robustness_summary.json`):

    1. severe events only (Hobday categories Severe and Extreme): the monthly peak intensity of those events against the
       response, first differences (consecutive real months, BH over the lags) and levels (descriptive); at least 3 such
       events in 3 different months. The ARIMA pre-whitened arm is not performed (mhw_analysis.PREWHITENING_REASON);
    2. warm season: the detrended mean temperature of the warm season (declared, or the three warmest months of the baseline
       climatology) against the response 0..L months after the 15th of its central month; BH over the lags; n counts years;
    3. machine learning: out-of-sample R2 with and without the lagged heatwave features (descriptive), at least
       MIN_ML_MONTHS real months with every lag;
    4. convergent cross mapping and 5. wavelet coherence (circular-shift surrogates) on the longest run of consecutive real
       months, at least MIN_RUN_MONTHS; nothing filled.
    The analysis is off when no check can run."""
    from .mhw_analysis import PREWHITENING_REASON, ccf_at_lags, heatwave_minimums, untested_reason
    from .run_study import consecutive_real_difference
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, longest_contiguous_run, min_detectable_r
    f, L, opts = run.frames, run.spec.analysis.max_lag_months, run.spec.analysis.mhw_lags
    label, sign, seed, alpha = run.response.label, run.adverse_sign, run.seed, run.spec.analysis.alpha
    full = f.full.sort_values("Datetime").reset_index(drop=True)
    heatwave_minimums(full, f.events)
    real_flag = ~full[IMPUTED_COL].astype(bool) & full[RESPONSE_COL].notna()
    real = full[RESPONSE_COL].where(real_flag)
    arms, writes, not_performed = {}, {}, []

    # 1. severe events
    sev = f.events[f.events["category"].isin(list(SEVERE))] if not f.events.empty else f.events
    sev_months = int(pd.to_datetime(sev["peak_date"]).dt.to_period("M").nunique()) if len(sev) else 0
    arm = {"events": int(len(sev)), "months": sev_months, "min_pairs_changing": MIN_SEVERE_PAIRS,
           "arima": {"status": "not_performed", "reason": PREWHITENING_REASON}}
    if len(sev) < MIN_SEVERE_EVENTS or sev_months < MIN_SEVERE_MONTHS:
        arm.update(status="not_applicable", reason=(
            f"it needs at least {MIN_SEVERE_EVENTS} Severe or Extreme heatwaves in at least {MIN_SEVERE_MONTHS} different months, "
            f"and the study has {len(sev)} in {sev_months}"))
    else:
        df2 = with_severe_driver(full, f.events)
        lev = pd.DataFrame({"d": df2["mhw_severe_intensity"], RESPONSE_COL: real})
        dif = pd.DataFrame({"d": df2["mhw_severe_intensity"].diff(),
                            RESPONSE_COL: consecutive_real_difference(full, RESPONSE_COL, IMPUTED_COL)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw, diff = ccf_at_lags(lev, "d", [RESPONSE_COL], L), ccf_at_lags(dif, "d", [RESPONSE_COL], L)
        # the pairs of each lag where the severe driver changes: most months have none, and a rank correlation over ties
        # alone measures nothing
        x, y = dif["d"].to_numpy(), dif[RESPONSE_COL].to_numpy()
        moving = []
        for k in range(L + 1):
            xk, yk = (x, y) if k == 0 else (x[:-k], y[k:])
            ok = ~(np.isnan(xk) | np.isnan(yk))
            moving.append(int((xk[ok] != 0).sum()))
        table = pd.DataFrame({"lag": raw["lag"], "r_raw": raw["spearman_r"], "p_raw": raw["p_value"], "n_raw": raw["n"],
                              "r_diff": diff["spearman_r"], "p_diff": diff["p_value"], "n_diff": diff["n"],
                              "n_diff_nonzero": moving})
        short = table["n_diff_nonzero"] < MIN_SEVERE_PAIRS
        for r in table[short | table["p_diff"].isna()].itertuples():
            not_performed.append({"family": "severe events: first differences", "lag": int(r.lag), "n": int(r.n_diff),
                                  "reason": f"{r.n_diff_nonzero} pairs where the severe heatwave value changes, and it needs "
                                            f"{MIN_SEVERE_PAIRS}" if r.n_diff_nonzero < MIN_SEVERE_PAIRS else
                                            untested_reason(int(r.n_diff))})
        table.loc[short, ["r_diff", "p_diff"]] = np.nan
        table["p_diff_bh"] = _bh(table["p_diff"])
        table["r_diff_toward_adverse"] = sign * table["r_diff"]
        table["min_detectable_r"] = [min_detectable_r(int(n)) if n >= MIN_SEVERE_PAIRS else np.nan for n in table["n_diff_nonzero"]]
        tests = int(table["p_diff"].notna().sum())
        if tests == 0:
            not_performed[:] = [e for e in not_performed if e["family"] != "severe events: first differences"]
            arm.update(status="not_applicable", reason=(
                f"no lag has {MIN_SEVERE_PAIRS} pairs of consecutive measured months where the severe heatwave value changes "
                f"(at most {max(moving)})"))
        else:
            arm.update(status="runs", tests=tests, significant_bh=int((table["p_diff_bh"] < alpha).sum()))
            writes["robustness_severe_ccf.csv"] = table
    arms["severe"] = arm

    # 2. warm season
    baseline = (run.spec.mhw_climatology.baseline_start_year, run.spec.mhw_climatology.baseline_end_year)
    declared = opts.warm_season_months is not None
    months = list(opts.warm_season_months) if declared else warmest_months(full, baseline)
    arm = {"months": months, "months_basis": "declared in the study" if declared else
           f"the three warmest months of the {baseline[0]}-{baseline[1]} climatology", "reference_day": f"15 {MONTH_NAMES[months[1] - 1]}"}
    summer = warm_season_ccf(full, f.real, months=months, max_lag=L, full_season=True)
    if summer.empty:
        arm.update(status="not_applicable", reason="no lag has 10 years with a complete warm season and a measured response")
    else:
        summer["p_bh"] = _bh(summer["p"])
        summer["r_toward_adverse"] = sign * summer["r"]
        summer["min_detectable_r"] = [min_detectable_r(int(n)) for n in summer["n"]]
        arm.update(status="runs", tests=int(len(summer)), significant_bh=int((summer["p_bh"] < alpha).sum()))
        writes["robustness_summer_temp.csv"] = summer
        not_performed += [{"family": "warm season", "lag": k, "n": None,
                           "reason": "fewer than 10 years with a complete warm season and a measured response"}
                          for k in range(L + 1) if k not in set(summer["lag"])]
    arms["summer"] = arm

    # 3. machine learning
    usable = real_flag.copy()
    for k in range(L + 1):
        usable &= full["mhw_peak_intensity"].shift(k).notna() & full["mhw_days"].shift(k).notna()
    n_ml = int(usable.sum())
    arm = {"months": n_ml, "lags": L}
    if n_ml < MIN_ML_MONTHS:
        arm.update(status="not_applicable", reason=(
            f"it needs at least {MIN_ML_MONTHS} measured months with every lagged heatwave value (0..{L}), and the study has {n_ml}"))
    else:
        imp, ml = ml_battery(full, max_lag=L, seed=seed, n_repeats=opts.ml_permutation_repeats)
        ml.pop("mhw_helps_out_of_sample")        # a verdict from the means alone; the panel says it from the blocks
        ml["permutation_repeats"] = opts.ml_permutation_repeats
        ml["blocks"] = len(ml["cv_r2_with_mhw"])
        ml["blocks_improved"] = int(sum(a > b for a, b in zip(ml["cv_r2_with_mhw"], ml["cv_r2_trend_only"])))
        ml["r2_change"] = ml["cv_r2_with_mhw_mean"] - ml["cv_r2_trend_only_mean"]
        arm.update(status="runs", **{k: ml[k] for k in ("blocks", "blocks_improved", "r2_change")})
        writes["robustness_ml_importance.csv"] = imp
        writes["robustness_ml_cv_r2.json"] = ml
    arms["ml"] = arm

    # 4-5. on the longest run of consecutive measured months
    stretch = longest_contiguous_run(pd.DataFrame({"Datetime": full["Datetime"], "mhw_peak_intensity": full["mhw_peak_intensity"],
                                                   RESPONSE_COL: real}), ["mhw_peak_intensity", RESPONSE_COL])
    span = {"run_start": f"{stretch['Datetime'].iloc[0]:%Y-%m}" if len(stretch) else None,
            "run_end": f"{stretch['Datetime'].iloc[-1]:%Y-%m}" if len(stretch) else None, "run_months": int(len(stretch))}
    short = (f"the longest run of consecutive months with a measured response and a heatwave value is {len(stretch)} months, "
             f"and it needs {MIN_RUN_MONTHS}")
    E, tau = opts.ccm_embedding.E, opts.ccm_embedding.tau
    arm = {**span, "E": E, "tau": tau}
    if len(stretch) < MIN_RUN_MONTHS:
        arm.update(status="not_applicable", reason=short)
    else:
        ccm_table = ccm_skill(stretch, label, E=E, tau=tau)
        arm.update(status="runs")
        writes["robustness_ccm.csv"] = ccm_table
    arms["ccm"] = arm
    band, n_sur = list(opts.wavelet_band_months), opts.wavelet_surrogates
    arm = {**span, "band_months": band, "n_surrogates": n_sur}
    if len(stretch) < MIN_RUN_MONTHS:
        arm.update(status="not_applicable", reason=short)
    else:
        observed, null = wavelet_coherence(stretch, n_surrogates=n_sur, band=band, seed=seed)
        exceed = int((null >= observed).sum())
        wct = {"band_months": band, "observed_mean_coherence": observed, "null_mean": float(null.mean()),
               "null_sd": float(null.std()), "n_surrogates": n_sur, "surrogates_at_or_above": exceed,
               "p_value": (exceed + 1) / (n_sur + 1), "null_stats": [float(v) for v in null], **span}
        arm.update(status="runs", tests=1, p_value=wct["p_value"])
        writes["robustness_wavelet.json"] = wct
    arms["wavelet"] = arm

    if not writes:
        raise AnalysisNotApplicable("none of its five checks can run on this study: " +
                                    "; ".join(f"{k}: {a['reason']}" for k, a in arms.items()))
    tests = sum(a.get("tests", 0) for a in arms.values() if a["status"] == "runs")
    for k in ("severe", "summer", "wavelet"):
        if arms[k]["status"] != "runs":
            not_performed.append({"family": FAMILY_OF[k], "lag": None, "n": None, "reason": arms[k]["reason"]})

    def family(arm_id, inferential, declared, reason=None):
        a = arms[arm_id]
        out = {"id": FAMILY_OF[arm_id], "inferential": inferential, "declared": declared,
               "performed": a.get("tests", 0) if a["status"] == "runs" else 0}
        if inferential:
            out.update(correction="Benjamini-Hochberg over the lags" if declared > 1 else None,
                       significant=a.get("significant_bh", int(a.get("p_value", 1.0) < alpha)) if a["status"] == "runs" else 0)
        if a["status"] != "runs":
            out["reason"] = a["reason"]
        elif reason:
            out["reason"] = reason
        return out
    families = [family("severe", True, L + 1), family("summer", True, L + 1), family("wavelet", True, 1),
                {"id": "severe events: levels", "inferential": False, "declared": 0, "performed": 0,
                 "reason": "descriptive: trend and season are shared"},
                family("ml", False, 0, "descriptive: out-of-sample R² and importances, no test"),
                family("ccm", False, 0, "descriptive: cross-map skill by library length, no test")]
    summary = {"max_lag_months": L, "alpha": alpha, "seed": seed, "arms": arms,
               "tests": {"declared": 2 * (L + 1) + 1, "performed": tests, "not_performed": not_performed, "families": families}}
    writes["mhw_robustness_summary.json"] = summary
    for name, obj in writes.items():
        if isinstance(obj, pd.DataFrame):
            obj.to_csv(run.out / name, index=False)
        else:
            (run.out / name).write_text(json.dumps(obj, indent=2))
    off = [k for k, a in arms.items() if a["status"] != "runs"]
    notes = [f"Not run for this study: {', '.join(off)} (the reasons are in the panel)."] if off else []
    return AnalysisOutcome(files=list(writes), tests=tests, notes=notes)


if __name__ == "__main__":
    run()
