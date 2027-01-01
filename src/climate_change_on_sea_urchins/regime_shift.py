"""
Regime-shift analysis: when and how did the wild sentinel population change state?

Documents the 2016 shift in copper EC50 and frames it against three things:

 (1) A multifactorial environmental stress index — PC1 of the DESEASONALISED
     monthly anomalies of the five climate-change-sensitive variables
     (T, S, CO2, O2, pH). One coordinated axis (warming + acidification +
     deoxygenation) captures most of their common variance, quantifying
     A. Gaion's "the stress is the combination of parameters" intuition.

 (2) Marine-heatwave EXPOSURE. MHW metrics have their OWN regime shift, and it
     PRECEDES the biological collapse: MHW days / cumulative intensity jump
     ~2013, EC50 collapses ~2016 — a ~3-year, population-scale accumulation lag.
     This is NOT the acute 2-month lag earlier analyses (and an independent 2025
     experiment) reject; it is a multi-year integration by long-lived wild adults.

 (3) Early-warning signals of a dynamical critical transition (rolling variance
     and lag-1 autocorrelation / "critical slowing down"). Reported HONESTLY:
     the canonical precursors are NOT present (absolute variance falls, AR(1)
     does not rise significantly). So this is a documented REGIME SHIFT, not a
     demonstrated tipping point — a distinction a reviewer will demand.

All correlations of the stress index with EC50 are co-trended and cannot prove
causation; the contribution here is timing/state-change description plus the
exclusion of alternatives (see cu_speciation, thermal_legacy), not a causal claim.

Method: Pettitt non-parametric changepoint; PCA (SVD) on deseasonalised anomalies;
EWS via Kendall-tau trend of rolling variance and AR(1) on detrended residuals.

Outputs:
    results/regime_shift_changepoints.csv  — Pettitt break + p per series
    results/regime_shift_summary.json      — stress index, exposure→response lag, EWS verdict
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

from .common import load_data, default_results_dir, SPLIT_YEAR, RESPONSE_COL, default_response_spec, load_mhw_annual

ENV = ["Temperature", "Salinity", "CO2", "O2", "pH"]

# Significance threshold of this module: for the early-warning trends and
# for calling a Pettitt break significant in the verdict text.
ALPHA = 0.05
# Sign of each variable along the climate-change stress axis (stress increases
# with warming, salinification, rising CO2; falling O2, falling pH).
STRESS_SIGN = {"Temperature": 1, "Salinity": 1, "CO2": 1, "O2": -1, "pH": -1}


def pettitt(x):
    """Pettitt (1979) non-parametric single-changepoint test.
    Returns (break_index, approx_two_sided_p)."""
    x = np.asarray(x, float)
    n = len(x)
    r = stats.rankdata(x)
    U = np.array([2 * r[:k].sum() - k * (n + 1) for k in range(1, n + 1)])
    K = np.abs(U)
    k = int(np.argmax(K))
    p = 2.0 * np.exp(-6.0 * K[k] ** 2 / (n ** 3 + n ** 2))
    return k, float(min(p, 1.0))


def _deseasonalise(df, cols):
    """Subtract each variable's month-of-year mean (anomalies)."""
    out = df[["Datetime"]].copy()
    m = df["Datetime"].dt.month
    for c in cols:
        clim = df.groupby(m)[c].transform("mean")
        out[c] = df[c] - clim
    return out


def _stress_index(df_full, cols=ENV, signs=STRESS_SIGN):
    """PC1 of deseasonalised env anomalies, oriented to increase with time/stress.
    `signs` only flips the loadings reported: PC1 itself is fixed, up to its sign, which the correlation with time sets."""
    d = df_full.dropna(subset=cols).copy()
    anom = _deseasonalise(d, cols)
    # orient each variable so 'more stress' is +, then z-score
    Z = anom[cols].mul([signs[c] for c in cols], axis=1)
    Z = (Z - Z.mean()) / Z.std()
    u, s, vt = np.linalg.svd(Z.values, full_matrices=False)
    pc1 = u[:, 0] * s[0]
    t = (d["Datetime"] - d["Datetime"].min()).dt.days.values
    if np.corrcoef(pc1, t)[0, 1] < 0:
        pc1, vt = -pc1, -vt
    var_expl = float((s ** 2 / (s ** 2).sum())[0])
    loadings = {c: float(l) for c, l in zip(cols, vt[0])}
    idx = pd.DataFrame({"Datetime": d["Datetime"].values, "stress_pc1": pc1})
    return idx, var_expl, loadings


def _ews(ec_series):
    """Rolling-variance and AR(1) trend on long-detrended EC50 residuals."""
    trend = ec_series.rolling(25, center=True, min_periods=8).mean()
    resid = (ec_series - trend).dropna()
    W = 30
    rv = resid.rolling(W).var().dropna()
    ar1 = resid.rolling(W).apply(lambda z: pd.Series(z).autocorr(lag=1), raw=False).dropna()
    tv, pv = stats.kendalltau(np.arange(len(rv)), rv.values)
    ta, pa = stats.kendalltau(np.arange(len(ar1)), ar1.values)
    return {
        "variance_kendall_tau": float(tv), "variance_p": float(pv),
        "ar1_kendall_tau": float(ta), "ar1_p": float(pa),
    }


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for the response series below

    df_full, df_real, _, _ = load_data()
    split_year = int(SPLIT_YEAR)

    rows = []

    # --- response changepoint (monthly real measurements) ---
    r = df_real.dropna(subset=[RESPONSE_COL]).reset_index(drop=True)
    k, p = pettitt(r[RESPONSE_COL].values)
    ec50_break = r["Datetime"].iloc[k]
    rows.append({"series": label, "break_date": ec50_break.date().isoformat(),
                 "break_year": int(ec50_break.year), "p_value": p,
                 "pre_mean": float(r[RESPONSE_COL][:k].mean()), "post_mean": float(r[RESPONSE_COL][k:].mean())})

    # --- MHW exposure changepoints (annual) ---
    ann = load_mhw_annual()
    mhw_break_year = mhw_break_p = mhw_first_after = None
    for c in ["total_mhw_days", "cum_intensity_sum", "max_intensity"]:
        s = ann[c].dropna()
        kk, pp = pettitt(s.values)
        by = int(ann["year"].iloc[kk])
        if c == "total_mhw_days":
            mhw_break_year, mhw_break_p = by, pp
            mhw_first_after = int(ann["year"].iloc[kk + 1]) if kk + 1 < len(ann) else None
        rows.append({"series": f"MHW_{c}", "break_date": f"{by}", "break_year": by,
                     "p_value": pp, "pre_mean": float(s.iloc[:kk].mean()),
                     "post_mean": float(s.iloc[kk:].mean())})

    # --- environmental drivers (annual means) changepoints ---
    ann_env = df_full.assign(year=df_full["Datetime"].dt.year).groupby("year")[ENV].mean()
    for c in ENV:
        s = ann_env[c].dropna()
        kk, pp = pettitt(s.values)
        rows.append({"series": c, "break_date": f"{int(s.index[kk])}",
                     "break_year": int(s.index[kk]), "p_value": pp,
                     "pre_mean": float(s.iloc[:kk].mean()), "post_mean": float(s.iloc[kk:].mean())})

    pd.DataFrame(rows).to_csv(results / "regime_shift_changepoints.csv", index=False)

    # --- multifactorial stress index ---
    stress_idx, var_expl, loadings = _stress_index(df_full)
    stress_idx.to_csv(results / "regime_shift_stress_index.csv", index=False)

    # --- early-warning signals ---
    ews = _ews(r.set_index("Datetime")[RESPONSE_COL])
    csd = (ews["variance_kendall_tau"] > 0 and ews["variance_p"] < ALPHA
           and ews["ar1_kendall_tau"] > 0 and ews["ar1_p"] < ALPHA)

    exposure_lag = (int(ec50_break.year) - mhw_break_year) if mhw_break_year else None

    # Every sentence of the verdict is generated from values computed in this
    # run: a fixed conclusion ("NOT present", "BEFORE the collapse") could
    # contradict the values written right next to it on other data. Each
    # break's p is always reported; a distance in years between two breaks
    # is written only when BOTH are significant at ALPHA -- otherwise a
    # non-significant break would read as an established event and the
    # distance as a lag.
    #
    # Date convention: pettitt() returns the index of the LAST observation
    # before the change, and that is the date saved in break/break_date/
    # break_year; the text also gives the first observation after it (e.g.
    # the response's last month before 2016-05, first month after 2016-06 --
    # the one split_date names). The distance in years compares the last
    # period before each break, like exposure_precedes_response_years.
    # Whether to align every module on one convention is deferred:
    # docs/adr/0000, item 9.
    resp_sig = p < ALPHA
    first_after = r["Datetime"].iloc[k + 1] if k + 1 < len(r) else None
    parts = [
        f"Pettitt break in {label}: last month before the change "
        f"{ec50_break:%Y-%m}, first month after "
        f"{first_after:%Y-%m}" if first_after is not None else
        f"Pettitt break in {label}: last month before the change {ec50_break:%Y-%m}",
    ]
    parts[0] += f" (p={p:.1e}, {'significant' if resp_sig else 'not significant'} at {ALPHA:g})."
    if mhw_break_year is None:
        parts.append("No MHW-exposure break was computed.")
    else:
        mhw_sig = mhw_break_p < ALPHA
        after = f", first year after {mhw_first_after}" if mhw_first_after is not None else ""
        parts.append(
            f"MHW exposure (total MHW days): last year before the change {mhw_break_year}{after} "
            f"(p={mhw_break_p:.2g}, {'significant' if mhw_sig else 'not significant'} at {ALPHA:g})."
        )
        if resp_sig and mhw_sig:
            if exposure_lag > 0:
                parts.append(f"Comparing the last period before each break, the MHW-exposure break "
                             f"is {exposure_lag} yr earlier than the {label} break.")
            elif exposure_lag < 0:
                parts.append(f"Comparing the last period before each break, the MHW-exposure break "
                             f"is {-exposure_lag} yr later than the {label} break.")
            else:
                parts.append(f"Comparing the last period before each break, both fall in the same year.")
        else:
            parts.append("No distance between the two breaks is reported: at least one is not significant.")
    parts.append(
        f"PC1 explains {var_expl * 100:.0f}% of the variance of the deseasonalised "
        "T/S/CO2/O2/pH anomalies. Critical-slowing-down early-warning signals (rolling "
        f"variance AND lag-1 autocorrelation both rising, Kendall p<{ALPHA:g}): "
        f"{'detected' if csd else 'not detected'} "
        f"(variance tau={ews['variance_kendall_tau']:+.2f}, p={ews['variance_p']:.2g}; "
        f"AR(1) tau={ews['ar1_kendall_tau']:+.2f}, p={ews['ar1_p']:.2g})."
    )
    verdict = " ".join(parts)
    # Generic key names (an output key is a schema the dashboard reads); the
    # response's identity is recorded as a value, never in a key.
    summary = {
        "response_label": label,
        "response_regime_shift": {"break": ec50_break.date().isoformat(), "p": p,
                                  "pre_mean": float(r[RESPONSE_COL][:k].mean()),
                                  "post_mean": float(r[RESPONSE_COL][k:].mean())},
        "mhw_exposure_break_year": mhw_break_year,
        "exposure_precedes_response_years": exposure_lag,
        "multifactorial_stress_index": {
            "pc1_variance_explained": var_expl,
            "pc1_loadings_stress_oriented": loadings,
            "note": f"PC1 of deseasonalised T/S/CO2/O2/pH anomalies. Its correlation with "
                    f"{label} is co-trended, not causal.",
        },
        "early_warning_signals": ews,
        "critical_slowing_down_detected": bool(csd),
        "verdict": verdict,
    }
    with (results / "regime_shift_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"✓ regime_shift: {label} break {ec50_break.date()} (p={p:.1e}); MHW exposure "
          f"break {mhw_break_year} (~{exposure_lag} yr earlier); stress PC1={var_expl*100:.0f}%; "
          f"critical slowing down: {'YES' if csd else 'NOT detected'}")


# --- the generic engine (M1.9, family F3; choices PROVISIONAL in ADR-0025) ---------------------------------------------

MIN_RESPONSE_MONTHS = 30        # real months for the Pettitt test of the response
MIN_YEARS = 10                  # values of an annual series (complete years) for its Pettitt test
MIN_INDEX_MONTHS = 36           # months with every variable for the PC1 index
EWS_MIN_MONTHS = 60             # consecutive real months for the early-warning indicators
EWS_WINDOW_FRACTION = 0.5       # rolling window, share of the run (Dakos et al. 2012, PLoS ONE 7:e41010)
EWS_BANDWIDTH_FRACTION = 0.1    # Gaussian detrending bandwidth, share of the run (ibid.)
EWS_SURROGATES = 1000           # AR(1) surrogates for the significance of the trends (ibid.)
# The bandwidth of Dakos et al. (their `earlywarnings` package) is that of R's ksmooth(kernel = "normal"), whose quartiles
# are at ±0.25 × bandwidth: the standard deviation of the kernel is 0.3706506 × bandwidth, and ksmooth gives no weight
# beyond 4 standard deviations (R, src/library/stats/src/ksmooth.c).
KSMOOTH_SD_PER_BANDWIDTH = 0.3706506
KSMOOTH_CUTOFF_SD = 4.0
HEAT_SERIES = (("total_mhw_days", "heatwave days per year"), ("cum_intensity_sum", "cumulative intensity per year"),
               ("max_intensity", "highest intensity of the year"))


def _pettitt_row(kind, name, labels, values):
    """One Pettitt test, with the convention of `pettitt`: the break is the last value before the change. The means are of
    the values up to and including it, and of those after it (PETTITT_MEANS). None for a constant series, which has no split
    (every |U_t| is 0)."""
    values = np.asarray(values, float)
    if np.unique(values).size < 2:
        return None
    k, p = pettitt(values)
    return {"kind": kind, "series": name, "n": int(len(values)), "break": str(labels[k]),
            "first_after": str(labels[k + 1]) if k + 1 < len(values) else None, "p_value": p,
            "mean_before": float(values[:k + 1].mean()),
            "mean_after": float(values[k + 1:].mean()) if k + 1 < len(values) else None}


def _gaussian_trend(x, bandwidth):
    """The trend of R's ksmooth(kernel = "normal", bandwidth) at every point of an evenly spaced series."""
    sd = KSMOOTH_SD_PER_BANDWIDTH * bandwidth
    t = np.arange(len(x))
    d = np.abs(t[:, None] - t[None, :])
    w = np.where(d < KSMOOTH_CUTOFF_SD * sd, np.exp(-0.5 * (d / sd) ** 2), 0.0)
    return (w @ x) / w.sum(axis=1)


def _rolling_indicators(z, window):
    """Variance and lag-1 autocorrelation of every window of `window` consecutive values (rows: series, last axis: time)."""
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(z, window, axis=-1)
    var = w.var(axis=-1, ddof=1)
    a, b = w[..., :-1], w[..., 1:]
    a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    ar1 = (a * b).sum(axis=-1) / np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum(axis=-1))
    return var, ar1


def early_warning(values, seed, n_surrogates=EWS_SURROGATES):
    """Rolling variance and lag-1 autocorrelation on a continuous series, after a Gaussian detrending (the kernel of R's
    ksmooth with a bandwidth of EWS_BANDWIDTH_FRACTION of the series, as in Dakos et al. 2012); the trend of each is a
    Kendall tau against time, and its p is the share of AR(1) surrogates (same length, lag-1 coefficient and variance as the
    residuals) whose tau is at least as high: one-sided, a rise is what a critical slowing down predicts (Dakos et al. 2012).
    The p of the Kendall test itself is not used: the windows overlap."""
    x = np.asarray(values, float)
    n = len(x)
    window = int(round(EWS_WINDOW_FRACTION * n))
    bandwidth = max(1.0, EWS_BANDWIDTH_FRACTION * n)
    resid = x - _gaussian_trend(x, bandwidth)
    var, ar1 = _rolling_indicators(resid, window)
    tau = lambda y: stats.kendalltau(np.arange(len(y)), y)[0]
    tv, ta = float(tau(var)), float(tau(ar1))
    phi = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    sigma = float(resid.std(ddof=1) * np.sqrt(max(1 - phi ** 2, 1e-12)))
    rng = np.random.default_rng(seed)
    sims = np.empty((n_surrogates, n))
    sims[:, 0] = rng.normal(0, resid.std(ddof=1), n_surrogates)
    for t in range(1, n):
        sims[:, t] = phi * sims[:, t - 1] + rng.normal(0, sigma, n_surrogates)
    svar, sar1 = _rolling_indicators(sims, window)
    tv_s = np.array([tau(v) for v in svar])
    ta_s = np.array([tau(a) for a in sar1])
    return {"n": n, "window": window, "bandwidth": bandwidth, "surrogates": n_surrogates, "seed": seed, "residual_ar1": phi,
            "variance_kendall_tau": tv, "variance_p": float((np.sum(tv_s >= tv) + 1) / (n_surrogates + 1)),
            "ar1_kendall_tau": ta, "ar1_p": float((np.sum(ta_s >= ta) + 1) / (n_surrogates + 1)),
            "variance": [float(v) for v in var], "ar1": [float(a) for a in ar1]}


DESCRIPTIVE = "descriptive: the Pettitt test treats neighbouring values as independent, so its p is too small"
# How the means around a Pettitt break are taken (ADR-0025, N3 of 31/12): written in the summary.
PETTITT_MEANS = ("the break is the last value before the change (Pettitt 1979 splits x_1..x_t from x_t+1..x_T at the t of the "
                 "largest |U_t|): mean_before is over the values up to and including the break, mean_after over the values after it")


def _verdict(label, response, heat, index, ews, alpha):
    """The text of the panel, from the values only. Pettitt is descriptive (R5): its split is described, never called
    significant; the tests of a break that allow for autocorrelation are those of `changepoint` and `mhw_annual_changepoint`."""
    parts = []
    if response is not None:
        after = f", first month after {response['first_after'][:7]}" if response["first_after"] else ""
        parts.append(f"Largest rank split of the {label}: after {response['break'][:7]}{after} (Pettitt p = "
                     f"{response['p_value']:.2g}, {DESCRIPTIVE}).")
    if heat is not None:
        after = f", first year after {heat['first_after']}" if heat["first_after"] else ""
        parts.append(f"Largest rank split of the heatwave days per year: after {heat['break']}{after} (Pettitt p = "
                     f"{heat['p_value']:.2g}, descriptive).")
    if index is not None:
        parts.append(f"The environmental index (PC1) carries {index['pc1_variance_explained'] * 100:.0f}% of the variance of the "
                     f"deseasonalised anomalies of {', '.join(index['variables'])}.")
    if ews is not None:
        csd = ews["critical_slowing_down_detected"]
        parts.append(f"Early-warning signals of a critical slowing down (variance and lag-1 autocorrelation both rising, "
                     f"surrogate p<{alpha:g}): {'detected' if csd else 'not detected'} (variance tau={ews['variance_kendall_tau']:+.2f}, "
                     f"p={ews['variance_p']:.2g}; autocorrelation tau={ews['ar1_kendall_tau']:+.2f}, p={ews['ar1_p']:.2g}).")
    return " ".join(parts)


def run_in_study(run):
    """The generic engine (M1.9): Pettitt breaks, the environmental index and the early-warning signals of the study,
    written to the three files of the pipeline in `run.out`.

    Pettitt (descriptive: it does not allow for autocorrelation; Benjamini-Hochberg over the tests performed is reported) on
    the response (real months), on three annual heatwave series (complete years, a quiet year counts 0; the highest
    intensity only in years with an event) and on the annual mean of each variable of the study (years with all 12 months);
    the years are heatwave years (`study_frames.heatwave_year_start`), each named by the year it starts in.
    The index is PC1 of the deseasonalised anomalies of the study's variables (at least two), with its sign set by its
    correlation with time: no variable is given a "stress" sign. The early-warning indicators are computed on the longest run
    of consecutive real months (EWS_MIN_MONTHS at least) with surrogates seeded by `analysis.seed`. No distance between
    breaks is computed here: a Pettitt split is not a significant break (R5); the panel gives the distance between the
    breaks of the tests that allow for autocorrelation, when both are significant."""
    from statsmodels.stats.multitest import multipletests

    from .mhw_annual_changepoint import annual_table
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome, Note, heatwave_year, longest_contiguous_run, year_label, year_note
    f, label, alpha = run.frames, run.response.label, run.spec.analysis.alpha
    start, basis = run.year_start
    names = lambda years: [int(y) if start == 1 else year_label(int(y), start) for y in years]    # how the breaks are written
    rows, not_performed = [], []
    real = f.real.sort_values("Datetime")
    response = heat = None
    if len(real) >= MIN_RESPONSE_MONTHS:
        response = _pettitt_row("response", label, [d.date().isoformat() for d in real["Datetime"]], real[RESPONSE_COL])
        if response is None:
            not_performed.append("break of the response: the same value in every measured month")
        else:
            rows.append(response)
    else:
        not_performed.append(f"break of the response: {len(real)} months with a measurement, fewer than {MIN_RESPONSE_MONTHS}")

    ann = annual_table(f, start)
    annual_heat = {}
    if len(ann) < MIN_YEARS:
        not_performed.append(f"breaks of the heatwave series: {len(ann)} complete years, fewer than {MIN_YEARS}")
    else:
        for col, name in HEAT_SERIES:
            s = ann.set_index("year")[col].dropna()
            if len(s) < MIN_YEARS or s.nunique() < 2:
                why = "the same value in every year" if len(s) >= MIN_YEARS else f"{len(s)} years with a value"
                not_performed.append(f"break of {name}: {why}")
                continue
            row = _pettitt_row("heatwaves", name, names(s.index), s.values)
            rows.append(row)
            annual_heat[name] = {"years": [int(y) for y in s.index], "values": [float(v) for v in s.values]}
            if col == "total_mhw_days":
                heat = row

    months = f.full.assign(year=heatwave_year(f.full["Datetime"], start))
    annual_env = {}
    for c in f.variables:
        g = months.groupby("year")[c]
        means = g.mean()[g.count() == 12]
        if len(means) < MIN_YEARS:
            not_performed.append(f"break of {c}: {len(means)} years with all 12 months, fewer than {MIN_YEARS}")
            continue
        row = _pettitt_row("environment", c, names(means.index), means.values)
        if row is None:
            not_performed.append(f"break of {c}: the same value in every year")
            continue
        rows.append(row)
        annual_env[c] = {"years": [int(y) for y in means.index], "values": [float(v) for v in means.values]}

    index = None
    variables = list(f.variables)
    complete = f.full.dropna(subset=variables) if variables else f.full.iloc[0:0]
    if len(variables) < 2:
        not_performed.append(f"environmental index: {len(variables)} variable(s), it needs at least 2")
    elif len(complete) < MIN_INDEX_MONTHS:
        not_performed.append(f"environmental index: {len(complete)} months with every variable, fewer than {MIN_INDEX_MONTHS}")
    else:
        idx, var_expl, loadings = _stress_index(f.full, cols=variables, signs={c: 1 for c in variables})
        index = {"variables": variables, "n_months": int(len(idx)), "first": idx["Datetime"].min().date().isoformat(),
                 "last": idx["Datetime"].max().date().isoformat(), "pc1_variance_explained": var_expl, "pc1_loadings": loadings,
                 "orientation": "the sign of PC1 is set so that it rises with time; no variable is given a stress sign"}

    ews = None
    series = f.full[["Datetime"]].assign(r=f.full[RESPONSE_COL].where(~f.full["response_imputed"].astype(bool)))
    contiguous = longest_contiguous_run(series, ["r"])
    if len(contiguous) < EWS_MIN_MONTHS:
        not_performed.append(f"early-warning signals: the longest run of consecutive months with a measurement is "
                             f"{len(contiguous)}, fewer than {EWS_MIN_MONTHS}")
    else:
        ews = early_warning(contiguous["r"].to_numpy(float), run.seed)
        ews["first"], ews["last"] = (contiguous["Datetime"].iloc[i].date().isoformat() for i in (0, -1))
        ews["dates"] = [d.date().isoformat() for d in contiguous["Datetime"].iloc[ews["window"] - 1:]]
        ews["critical_slowing_down_detected"] = bool(ews["variance_kendall_tau"] > 0 and ews["variance_p"] < alpha
                                                     and ews["ar1_kendall_tau"] > 0 and ews["ar1_p"] < alpha)

    if not rows and index is None and ews is None:
        raise AnalysisNotApplicable("; ".join(not_performed))

    table = pd.DataFrame(rows, columns=["kind", "series", "n", "break", "first_after", "p_value", "mean_before", "mean_after"])
    table["p_bh"] = multipletests(table["p_value"], method="fdr_bh")[1] if len(table) else []
    table.to_csv(run.out / "regime_shift_changepoints.csv", index=False)
    stress = idx if index is not None else pd.DataFrame(columns=["Datetime", "stress_pc1"])
    stress.to_csv(run.out / "regime_shift_stress_index.csv", index=False)

    summary = {
        "response_label": label, "alpha": alpha, "pettitt": DESCRIPTIVE, "pettitt_means": PETTITT_MEANS,
        "response_regime_shift": response, "mhw_exposure_break": heat,
        "multifactorial_stress_index": index, "early_warning_signals": ews,
        "critical_slowing_down_detected": None if ews is None else ews["critical_slowing_down_detected"],
        "response_monthly": {"dates": [d.date().isoformat() for d in real["Datetime"]], "values": [float(v) for v in real[RESPONSE_COL]]},
        "annual_heatwaves": annual_heat, "annual_environment": annual_env,
        "year_start_month": start, "year_start_basis": basis,
        "not_performed": not_performed,
        "verdict": _verdict(label, response, heat, index, ews, alpha),
    }
    (run.out / "regime_shift_summary.json").write_text(json.dumps(summary, indent=2))
    return AnalysisOutcome(files=["regime_shift_changepoints.csv", "regime_shift_stress_index.csv", "regime_shift_summary.json"],
                           tests=len(table) + (2 if ews is not None else 0),
                           notes=year_note(run) + [Note(f"not performed: {x}", "data") for x in not_performed])


if __name__ == "__main__":
    run()
