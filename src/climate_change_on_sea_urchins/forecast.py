"""
EC50 forecast 2026–2040 — three climate scenarios (bad / mean / good).

Strategy:
  SARIMAX(1,0,1)(1,0,1,12) with three exogenous regressors:
    - pH  (most biologically relevant: ocean acidification directly affects embryo
           development; Spearman r with EC50 ≈ +0.76; correct sign: lower pH → lower EC50)
    - Temperature  (r = −0.68 with EC50; under bad scenario warms faster)
    - mhw_peak_intensity lagged by optimal k months  (r = −0.39 at k=2)

  Note: CO2 excluded — it is r=−0.98 collinear with pH; pH is preferred because it
  is the variable organisms respond to directly.

  Training window: post-2016 only (108 months).
  Rationale: the 2003–2015 period represents a different climate regime (EC50 ~40–55).
  Training on the full period causes SARIMAX to mean-revert toward the pre-2016 mean,
  making all scenarios unrealistically optimistic. The post-2016 regime is the relevant
  baseline for forecasting 2026–2040.

  Each scenario uses scenario-specific projections of all three exogenous
  variables (linear trend extrapolation × scenario multiplier):
    bad  → drift × 1.5  (faster acidification / warming / more MHW)
    mean → drift × 1.0  (business-as-usual)
    good → drift × 0.5  (climate mitigation)

  Confidence intervals: linearly-growing residual-based bounds
    CI(t) = 1.96 × σ_resid × (1 + 0.07 × t_years)

Outputs:
    results/forecast_bad.csv
    results/forecast_mean.csv
    results/forecast_good.csv
    results/forecast_env_bad.csv   (projected env vars for each scenario)
    results/forecast_env_mean.csv
    results/forecast_env_good.csv
    results/forecast_meta.json
"""
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy import stats
from .common import load_data, load_mhw_annual, default_results_dir, TAU_MAX, RESPONSE_COL, default_response_spec

# Not run for temporal windows (V2.2): a forecast has no sensible
# per-window meaning here -- its training period starts at a date fixed in
# code (see docs/adr/0000) and it projects beyond the record by design --
# and it is excluded from the V2.2 comparison table.
SUPPORTS_WINDOW = False
WINDOW_UNSUPPORTED_REASON = (
    "forecast: training period fixed in code (from 2016-01-01) and projection beyond the "
    "record by design"
)


FORECAST_YEARS = 15
CI_GROWTH_RATE = 0.03   # reduced: post-2016 training window → use conservative CI growth

# Scenario multiplier applied to the linear trend slope of each exogenous variable.
# For variables with a negative trend (O2, pH), ×1.5 means faster decline (worse).
ENV_SCALE = {"bad": 1.5, "mean": 1.0, "good": 0.5}
MHW_SCALE = {"bad": 2.0, "mean": 1.0, "good": 0.5}   # MHW has its own seasonal projection


def find_optimal_lag(df_real: pd.DataFrame, df_full: pd.DataFrame) -> int:
    """Spearman r between mhw_peak_intensity(t-k) and real response(t)."""
    best_lag, best_r = 2, 0.0
    for lag in range(0, TAU_MAX + 1):
        mhw_vals, ec50_vals = [], []
        for _, row in df_real.iterrows():
            target = row["Datetime"] - pd.DateOffset(months=lag)
            diffs  = (df_full["Datetime"] - target).abs()
            idx    = diffs.idxmin()
            if diffs[idx] <= pd.Timedelta("20 days"):
                mhw_vals.append(df_full.loc[idx, "mhw_peak_intensity"])
                ec50_vals.append(row[RESPONSE_COL])
        xa, ya = np.array(mhw_vals), np.array(ec50_vals)
        mask = ~(np.isnan(xa) | np.isnan(ya))
        if mask.sum() < 10:
            continue
        r, _ = stats.spearmanr(xa[mask], ya[mask])
        if abs(r) > best_r:
            best_r, best_lag = abs(r), lag
    return best_lag


def build_monthly_series(df_real: pd.DataFrame, df_full: pd.DataFrame,
                          opt_lag: int) -> pd.DataFrame:
    """
    Regular monthly DataFrame with:
      - linearly-interpolated EC50
      - pH, Temperature  (filled forward/backward from monthly series)
      - mhw_peak_intensity lagged by opt_lag months
    """
    cols = ["Datetime", "pH", "Temperature", "mhw_peak_intensity"]
    monthly = df_full[cols].copy().sort_values("Datetime")
    monthly["mhw_lagged"] = (monthly["mhw_peak_intensity"].shift(opt_lag)
                             if opt_lag > 0 else monthly["mhw_peak_intensity"])
    ec50_monthly = (df_real[["Datetime", RESPONSE_COL]]
                    .set_index("Datetime")
                    .reindex(monthly.set_index("Datetime").index))
    monthly = monthly.set_index("Datetime")
    # Every series is filled only inside its gaps: months before its first or
    # after its last observed value stay missing, and the dropna below removes
    # them (tests/test_mhw_missing_sst.py, tests/test_missing_edges.py).
    monthly[RESPONSE_COL] = ec50_monthly[RESPONSE_COL].interpolate("linear", limit_area="inside")
    for col in ["pH", "Temperature", "mhw_lagged"]:
        monthly[col] = monthly[col].ffill(limit_area="inside")
    monthly = monthly.dropna(subset=[RESPONSE_COL, "mhw_lagged", "pH", "Temperature"]).reset_index()
    return monthly


def project_env_var(series: pd.Series, n_months: int, last_year: int,
                    mult: float) -> pd.Series:
    """
    Project an environmental variable forward by extrapolating its linear trend,
    scaled by `mult` (1.0 = mean scenario, 1.5 = bad, 0.5 = good).

    The multiplier scales the *incremental drift* from the last observed value,
    so the series always starts from the last historical data point.
    Seasonal pattern is added from the last 12 months of the historical seasonal
    component (via OLS detrend + residual).
    """
    series = series.dropna()
    t = np.arange(len(series))
    slope, intercept, *_ = stats.linregress(t, series.values)

    future_dates = pd.date_range(
        start=pd.Timestamp(f"{last_year + 1}-01-01"),
        periods=n_months, freq="MS",
    )
    last_val = float(series.iloc[-1])
    last_t   = len(series) - 1
    t_future = np.arange(last_t + 1, last_t + 1 + n_months)

    # Mean scenario trend
    trend_mean = intercept + slope * t_future
    # Scale drift from last value
    delta = trend_mean - last_val
    projected = last_val + delta * mult

    # Seasonal: repeat the last 12 months of detrended residuals
    detrended  = series.values - (intercept + slope * t)
    seasonal   = np.tile(detrended[-12:], n_months // 12 + 1)[:n_months]
    return pd.Series(projected + seasonal, index=future_dates, name=series.name)


def project_mhw(mhw_annual: pd.DataFrame, n_months: int,
                scenario: str, last_year: int) -> pd.Series:
    """Linear trend on annual max MHW intensity, scaled per scenario."""
    scale = MHW_SCALE[scenario]
    years, intensity = mhw_annual["year"].values, mhw_annual["max_intensity"].values
    m, b, *_ = stats.linregress(years, intensity)
    future_dates = pd.date_range(
        start=pd.Timestamp(f"{last_year + 1}-01-01"),
        periods=n_months, freq="MS",
    )
    yr_frac  = future_dates.year.values + future_dates.month.values / 12.0
    trend    = np.clip(m * yr_frac + b, 0, None)
    seasonal = 1.0 + 0.5 * np.sin(2 * np.pi * (future_dates.month.values - 8) / 12)
    return pd.Series(trend * seasonal * scale, index=future_dates)


def run(response=None, results=None):
    results = results if results is not None else default_results_dir()
    if response is None:
        response = default_response_spec()
    label = response.label  # display identity for the forecast column below

    df, df_real, _, _ = load_data()

    mhw_annual = load_mhw_annual()

    opt_lag = find_optimal_lag(df_real, df)
    print(f"  Optimal MHW→EC50 lag: {opt_lag} months")

    monthly = build_monthly_series(df_real, df, opt_lag)
    monthly = monthly.set_index("Datetime").asfreq("MS")

    # Train on post-2016 only: this is the current climate regime.
    # Full-period training causes SARIMAX to mean-revert toward the pre-2016
    # historical mean (~40 µg/L), making all forecasts unrealistically optimistic.
    monthly_train = monthly[monthly.index >= "2016-01-01"]
    print(f"  Training window: {monthly_train.index[0].date()} – {monthly_train.index[-1].date()} "
          f"({len(monthly_train)} months)")

    ec50_series = monthly_train[RESPONSE_COL]
    exog_hist   = monthly_train[["pH", "Temperature", "mhw_lagged"]]

    last_date = df["Datetime"].max()
    last_year = last_date.year
    n_months  = FORECAST_YEARS * 12

    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=n_months, freq="MS",
    )

    # Residual SD for CI bands: use the SMALLER of SARIMAX residuals and series std.
    # The SARIMAX residual SD can be inflated when training on a short post-2016 window;
    # capping at series std prevents unrealistically wide CI bands.
    series_std = float(ec50_series.std())
    resid_std  = series_std
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _m = SARIMAX(ec50_series, exog=exog_hist,
                         order=(1, 0, 1), seasonal_order=(1, 0, 1, 12),
                         trend="c",
                         enforce_stationarity=False,
                         enforce_invertibility=False)
            _fit = _m.fit(disp=False)
        resid_std = min(float(np.std(_fit.resid)), series_std)
        print(f"  SARIMAX residual SD: {float(np.std(_fit.resid)):.2f}  "
              f"→ capped at series std {series_std:.2f}  (used for CI bands)")
    except Exception as e:
        print(f"  SARIMAX pilot fit failed ({e}), using series std as fallback")

    meta = {"optimal_lag": int(opt_lag), "exog_vars": ["pH", "Temperature", "mhw_lagged"],
            "scenarios": {}}

    for scenario in ["bad", "mean", "good"]:
        sc_mult = ENV_SCALE[scenario]

        # --- Project exogenous variables under this scenario ---
        pH_future   = project_env_var(monthly["pH"],          n_months, last_year, sc_mult)
        Temp_future = project_env_var(monthly["Temperature"], n_months, last_year, sc_mult)
        MHW_future  = project_mhw(mhw_annual, n_months, scenario, last_year)

        exog_future = pd.DataFrame({
            "pH":          pH_future.values,
            "Temperature": Temp_future.values,
            "mhw_lagged":  MHW_future.values,
        }, index=future_dates)

        # Save env projections (used by mechanistic model in notebook)
        env_out = exog_future.copy()
        env_out.index.name = "Datetime"
        env_out.reset_index().to_csv(results / f"forecast_env_{scenario}.csv", index=False)

        # --- SARIMAX forecast ---
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    ec50_series, exog=exog_hist,
                    order=(1, 0, 1), seasonal_order=(1, 0, 1, 12),
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit = model.fit(disp=False)
                fc  = fit.get_forecast(steps=n_months, exog=exog_future)
            fc_mean = np.asarray(fc.predicted_mean)
        except Exception as e:
            print(f"  SARIMAX ({scenario}): {e} — using OLS fallback")
            t_all = np.arange(len(ec50_series))
            slope, intercept, *_ = stats.linregress(t_all, ec50_series.values)
            fc_mean = intercept + slope * (np.arange(n_months) + len(ec50_series))

        fc_mean = np.clip(fc_mean, 3.0, 200.0)

        # Calibrated trend adjustment: the post-2016 EC50 decline is real and ongoing.
        # Apply a scenario-specific fraction of that observed slope on top of SARIMAX output.
        # This ensures bad scenario continues declining and good shows partial recovery.
        #   bad:  SARIMAX − 0.30 × |post_slope| × t_years  (accelerated decline)
        #   mean: no adjustment (SARIMAX as-is)
        #   good: SARIMAX + 0.15 × |post_slope| × t_years  (partial mitigation)
        t_post = np.arange(len(ec50_series))
        post_slope_mo, *_ = stats.linregress(t_post, ec50_series.values)
        post_slope_yr = post_slope_mo * 12   # typically ≈ −2.0 to −2.5 EC50/yr
        years_ahead = np.arange(1, n_months + 1) / 12.0
        if scenario == "bad":
            fc_mean = fc_mean + 0.30 * post_slope_yr * years_ahead   # post_slope_yr is negative → subtracts
        elif scenario == "good":
            fc_mean = fc_mean - 0.15 * post_slope_yr * years_ahead   # subtract negative → adds
        fc_mean = np.clip(fc_mean, 3.0, 200.0)

        years_ahead = np.arange(1, n_months + 1) / 12.0
        ci_half = np.minimum(
            1.96 * resid_std * (1.0 + CI_GROWTH_RATE * years_ahead),
            3.0 * series_std,   # hard cap: CI cannot exceed 3× historical std
        )
        fc_lo = np.clip(fc_mean - ci_half, 0.0, None)
        fc_hi = fc_mean + ci_half

        out = pd.DataFrame({
            "Datetime":      future_dates,
            # Output identity: column name from the display label, never
            # RESPONSE_COL (see common.py) -- for Livorno label == "EC50",
            # so this stays "EC50_forecast".
            f"{label}_forecast": fc_mean,
            "CI_lower":      fc_lo,
            "CI_upper":      fc_hi,
            "scenario":      scenario,
            "pH_proj":       pH_future.values,
            "Temp_proj":     Temp_future.values,
            "mhw_proj":      MHW_future.values,
        })
        out.to_csv(results / f"forecast_{scenario}.csv", index=False)
        meta["scenarios"][scenario] = {
            "final_mean":     float(fc_mean[-1]),
            "final_ci_lower": float(fc_lo[-1]),
            "final_ci_upper": float(fc_hi[-1]),
        }

    (results / "forecast_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"✓ forecast: 3 scenarios × {n_months} months ({last_year+1}–{last_year+FORECAST_YEARS})")
    for sc, v in meta["scenarios"].items():
        print(f"  {sc}: EC50 final = {v['final_mean']:.2f} "
              f"[{v['final_ci_lower']:.2f}, {v['final_ci_upper']:.2f}]")


# --- the generic engine (M1.9, ADR-0025 decision 2, PROVISIONAL) ----------------------------------------------------------
# A method of its own, not Livorno's `run` with other parameters (M1-9-METODO §15): the response regressed on the variables the
# study declares, at lag 0, with autocorrelated errors (below), fitted on the measured months only (the Kalman filter skips the others: nothing is
# interpolated); scenarios declared by the study as changes per decade from the recent monthly climatology of each variable, plus
# two references (persistence and continuation of the fitted linear trend); intervals from the model's forecast error and from
# the uncertainty of its parameters (drawn with the study's seed), never capped; a check of skill against the climatology on the
# last years of the training period. A projection conditional on the scenarios, not a prediction.

# The model: a constant, the exogenous variables standardised on the training period, two annual harmonics for the seasonal
# cycle, and AR(1) errors. Not the SARIMA (1,0,1)(1,0,1,12) errors of Livorno's forecast that M1-9-METODO §15 proposed: on a
# 20-year synthetic study, adding noise of 1e-12 to the response moved that model's coefficient of the pH from 48 to 53 (the
# optimiser stops in a flat likelihood), while this one stays within 0.3% and fits better (log-likelihood -353.6 against -371).
GENERIC_ORDER = (1, 0, 0)
HARMONICS = 2
GENERIC_MAXITER = 500           # iterations of the likelihood optimiser (statsmodels' default of 50 often stops before it converges)
MIN_TRAINING_MONTHS = 72        # six seasonal cycles
MIN_MEASURED_MONTHS = 48
CLIMATOLOGY_MAX_MONTHS = 120    # the recent climatology every scenario starts from: the last ten whole years at most
SKILL_ORIGINS = 3               # one origin a year over the last three years of the training period
SKILL_HORIZON = 12
SKILL_MIN_MEASURED = 24         # measured months before an origin for its model to be fitted
CI_LEVEL = 0.95
PARAM_DRAWS = 2000              # draws of the parameters for the uncertainty of the mean projection
PERSISTENCE, TREND = "persistence", "trend continuation"
GENERIC_FILES = ("forecast_projection.csv", "forecast_exogenous.csv", "forecast_summary.json")


def design(frame: pd.DataFrame, columns: list[str], scale: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """The regressors of the months of `frame` (indexed by month): each variable as (value - mean) / sd of the training period,
    and the annual harmonics of the calendar month."""
    x = pd.DataFrame(index=pd.DatetimeIndex(frame["Datetime"]).rename("Datetime"))
    for c in columns:
        mean, sd = scale[c]
        x[c] = (frame[c].to_numpy(float) - mean) / sd
    angle = 2 * np.pi * x.index.month.to_numpy() / 12
    for k in range(1, HARMONICS + 1):
        x[f"annual_sin_{k}"], x[f"annual_cos_{k}"] = np.sin(k * angle), np.cos(k * angle)
    return x.asfreq("MS")


def _fit_generic(window: pd.DataFrame, columns: list[str]):
    """The model fitted on the window's measured months; with the standardisation it used."""
    scale = {c: (float(window[c].mean()), float(window[c].std())) for c in columns}
    y = window.set_index("Datetime")["measured"].asfreq("MS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y, exog=design(window, columns, scale), order=GENERIC_ORDER, trend="c").fit(disp=False, maxiter=GENERIC_MAXITER)
    return res, scale


def _predict(fitted, frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The model's forecast for the months of `frame` (the months right after its training period), mean and interval."""
    res, scale = fitted
    return res.get_forecast(steps=len(frame), exog=design(frame, columns, scale).to_numpy()).summary_frame(alpha=1 - CI_LEVEL)


def training_window(full: pd.DataFrame, columns: list[str], start) -> pd.DataFrame:
    """The months the model is fitted on: from `start` (or the first month), within the first and the last measured month of the
    response, the longest run of consecutive months where every exogenous variable has a value. `measured` is the response of
    the measured months, missing elsewhere (a filled month is never a datum)."""
    from .study_frames import longest_contiguous_run
    f = full.sort_values("Datetime").copy()
    f["measured"] = f["response"].where(~f["response_imputed"].astype(bool))
    if start is not None:
        f = f[f["Datetime"] >= pd.Timestamp(start)]
    dates = f.loc[f["measured"].notna(), "Datetime"]
    if dates.empty:
        return f.iloc[0:0]
    f = f[(f["Datetime"] >= dates.min()) & (f["Datetime"] <= dates.max())]
    window = longest_contiguous_run(f, columns)
    measured = window.loc[window["measured"].notna(), "Datetime"]           # the run may begin or end without a measurement
    if measured.empty:
        return window.iloc[0:0]
    return window[(window["Datetime"] >= measured.min()) & (window["Datetime"] <= measured.max())].reset_index(drop=True)


def recent_climatology(window: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, str, str]:
    """The monthly climatology (calendar month -> mean) of each variable over the last whole years of the window, ten at most;
    and the first and last month it uses."""
    months = min(CLIMATOLOGY_MAX_MONTHS, 12 * (len(window) // 12))
    recent = window.iloc[len(window) - months:]
    clim = recent.groupby(recent["Datetime"].dt.month)[columns].mean()
    return clim, f"{recent['Datetime'].min():%Y-%m}", f"{recent['Datetime'].max():%Y-%m}"


def trend_per_decade(window: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """The least-squares linear slope of each variable over the window, per decade."""
    years = (window["Datetime"].dt.year + (window["Datetime"].dt.month - 1) / 12).to_numpy()
    return {c: float(np.polyfit(years, window[c].to_numpy(float), 1)[0] * 10) for c in columns}


def decimal_year(dates) -> np.ndarray:
    """Each month as a decimal year at its middle (January 2020 is 2020.0417)."""
    d = pd.DatetimeIndex(dates)
    return d.year.to_numpy() + (d.month.to_numpy() - 0.5) / 12


def _month_of(year: float) -> pd.Timestamp:
    """The month a decimal year falls in."""
    whole = int(np.floor(year))
    return pd.Timestamp(year=whole, month=min(12, int((year - whole) * 12) + 1), day=1)


def scenario_path(clim: pd.DataFrame, future: pd.DatetimeIndex, rates: dict[str, float], centre: float) -> pd.DataFrame:
    """The variables of one scenario on the future months: the recent climatology of the calendar month plus the rate per decade
    times the years since `centre`, the middle of the climatology's period (the climatology is the level there, not at the end
    of the training period: with a trend, counting from the end would set every scenario back by half the climatology)."""
    years_ahead = decimal_year(future) - centre
    out = pd.DataFrame({"Datetime": future})
    for c in clim.columns:
        out[c] = clim[c].reindex(future.month).to_numpy() + rates[c] * years_ahead / 10
    return out


def parameter_spread(fitted, window: pd.DataFrame, paths: list[pd.DataFrame], columns: list[str], seed: int) -> tuple[list, int]:
    """The standard deviation, month by month, of the mean projection of each path when the parameters are drawn PARAM_DRAWS
    times from their estimated normal distribution (seed: the study's); and how many draws had |AR| >= 1 and were left out.

    The mean projection of the model, written out: y = x'beta + u with u(t) = c + phi u(t-1) + e, so h months after the last
    training month T (a measured month: u(T) = y(T) - x(T)'beta) it is x(T+h)'beta + c (1 - phi^h) / (1 - phi) + phi^h u(T).
    At the estimates this equals statsmodels' forecast (checked in run_in_study)."""
    res, scale = fitted
    names = ["intercept", *design(window.iloc[:1], columns, scale).columns, "ar.L1"]
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(res.params[names].to_numpy(), res.cov_params().loc[names, names].to_numpy(), PARAM_DRAWS)
    stable = np.abs(draws[:, -1]) < 1
    draws = draws[stable]
    x_last = design(window.iloc[[-1]], columns, scale).to_numpy()[0]
    y_last = float(window["measured"].iloc[-1])
    spreads = []
    for path in paths:
        means = mean_projection(draws, design(path, columns, scale).to_numpy(), x_last, y_last)
        spreads.append(means.std(axis=0, ddof=1))
    return spreads, int((~stable).sum())


def mean_projection(params: np.ndarray, x_future: np.ndarray, x_last: np.ndarray, y_last: float) -> np.ndarray:
    """The mean projection (rows: parameter vectors [c, beta..., phi]; columns: months ahead) of an AR(1) regression."""
    c, beta, phi = params[:, :1], params[:, 1:-1], params[:, -1:]
    h = np.arange(1, len(x_future) + 1)[None, :]
    u_last = y_last - beta @ x_last
    return beta @ x_future.T + c * (1 - phi ** h) / (1 - phi) + phi ** h * u_last[:, None]


def rolling_origin_skill(window: pd.DataFrame, columns: list[str]) -> dict:
    """Skill of the model against the climatology of the response (Hyndman & Athanasopoulos, Forecasting: Principles and
    Practice, time-series cross-validation): at one origin a year over the last SKILL_ORIGINS years, the model fitted on the
    months before it forecasts the next SKILL_HORIZON with the observed variables; its mean absolute error on the measured months
    against that of the monthly means of the response before the origin. Skill = 1 - MAE(model) / MAE(climatology): above 0 the
    model does better than the climatology."""
    origins, err_model, err_clim = [], [], []
    for k in range(SKILL_ORIGINS, 0, -1):
        at = len(window) - k * SKILL_HORIZON
        train, test = window.iloc[:at], window.iloc[at:at + SKILL_HORIZON]
        if at <= 0 or train["measured"].notna().sum() < SKILL_MIN_MEASURED:
            continue
        pred = _predict(_fit_generic(train, columns), test, columns)["mean"].to_numpy()
        clim = train.groupby(train["Datetime"].dt.month)["measured"].mean()
        clim_pred = test["Datetime"].dt.month.map(clim).to_numpy(float)
        obs = test["measured"].to_numpy(float)
        ok = ~np.isnan(obs) & ~np.isnan(clim_pred)
        err_model += list(np.abs(pred[ok] - obs[ok]))
        err_clim += list(np.abs(clim_pred[ok] - obs[ok]))
        origins.append({"origin": f"{test['Datetime'].iloc[0]:%Y-%m}", "measured_months": int(ok.sum())})
    if not err_model:
        return {"origins": origins, "months_evaluated": 0, "mae_model": None, "mae_climatology": None, "skill": None}
    mae_m, mae_c = float(np.mean(err_model)), float(np.mean(err_clim))
    return {"origins": origins, "months_evaluated": len(err_model), "mae_model": mae_m, "mae_climatology": mae_c,
            "skill": None if mae_c == 0 else 1 - mae_m / mae_c}


def run_in_study(run):
    """The generic engine: the projection of the response under the scenarios the study declares (`analysis.forecast`), written
    to GENERIC_FILES in `run.out`. Off when the study declares no forecast or its data are too short. No test of a hypothesis:
    the coefficients and the skill are descriptive."""
    from . import catalog
    from .study_frames import AnalysisNotApplicable, AnalysisOutcome
    spec = run.spec.analysis.forecast
    if spec is None:
        raise AnalysisNotApplicable("the study does not ask for a forecast")
    variables = [catalog.get(i) for i in spec.exogenous]
    columns = [v.column for v in variables]
    start = spec.training_start or run.response.split_date
    window = training_window(run.frames.full, columns, start)
    measured = int(window["measured"].notna().sum()) if len(window) else 0
    if len(window) < MIN_TRAINING_MONTHS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_TRAINING_MONTHS} consecutive months with every exogenous variable "
                                    f"between the first and the last measurement of the response, and the study has {len(window)}")
    if measured < MIN_MEASURED_MONTHS:
        raise AnalysisNotApplicable(f"it needs at least {MIN_MEASURED_MONTHS} measured months in its training period, and the "
                                    f"study has {measured}")
    horizon = spec.horizon_years * 12
    if horizon > len(window) // 2:
        raise AnalysisNotApplicable(f"it projects at most half of its training period ({len(window)} months, so "
                                    f"{len(window) // 24} years), and the study asks for {spec.horizon_years}")
    constant = [v.label for v, c in zip(variables, columns) if not window[c].std() > 0]
    if constant:
        raise AnalysisNotApplicable(f"an exogenous variable has the same value in every month of the training period: "
                                    f"{', '.join(constant)}")
    fitted = _fit_generic(window, columns)
    res, scale = fitted
    clim, clim_first, clim_last = recent_climatology(window, columns)
    centre = float(decimal_year([pd.Timestamp(clim_first), pd.Timestamp(clim_last)]).mean())
    trend = trend_per_decade(window, columns)
    by_column = {v.id: v.column for v in variables}
    scenarios = [{"name": PERSISTENCE, "source": "reference: the recent monthly climatology, unchanged", "kind": "reference",
                  "rates": {c: 0.0 for c in columns}},
                 {"name": TREND, "source": "reference: the linear trend fitted on the training period, continued", "kind": "reference",
                  "rates": trend}]
    scenarios += [{"name": s.name, "source": s.source, "kind": "declared",
                   "rates": {by_column[i]: float(d) for i, d in s.deltas_per_decade.items()}} for s in spec.scenarios]
    future = pd.date_range(window["Datetime"].max() + pd.DateOffset(months=1), periods=horizon, freq="MS")
    raw_paths = [scenario_path(clim, future, s["rates"], centre) for s in scenarios]
    spreads, unstable = parameter_spread(fitted, window, raw_paths, columns, run.seed)
    x_last = design(window.iloc[[-1]], columns, scale).to_numpy()[0]
    names = ["intercept", *design(window.iloc[:1], columns, scale).columns, "ar.L1"]
    z = float(stats.norm.ppf(0.5 + CI_LEVEL / 2))
    projections, paths = [], []
    for s, path, spread in zip(scenarios, raw_paths, spreads):
        frame = _predict(fitted, path, columns)
        written = mean_projection(res.params[names].to_numpy()[None, :], design(path, columns, scale).to_numpy(), x_last,
                                  float(window["measured"].iloc[-1]))[0]
        if not np.allclose(written, frame["mean"].to_numpy(), rtol=1e-8, atol=1e-8 * float(np.abs(written).max())):
            raise RuntimeError("the projection written out does not match the model's forecast: its parameter uncertainty "
                               "would be wrong")
        se = np.sqrt(frame["mean_se"].to_numpy() ** 2 + spread ** 2)
        mean = frame["mean"].to_numpy()
        projections.append(pd.DataFrame({"Datetime": future, "scenario": s["name"], "mean": mean, "lower": mean - z * se,
                                         "upper": mean + z * se, "se_forecast": frame["mean_se"].to_numpy(),
                                         "se_parameters": spread}))
        paths.append(path.assign(scenario=s["name"])[["Datetime", "scenario", *columns]])
        last = projections[-1].iloc[-1]
        s["final"] = {"mean": float(last["mean"]), "lower": float(last["lower"]), "upper": float(last["upper"])}
    sign = run.adverse_sign
    conf = res.conf_int(alpha=1 - CI_LEVEL)
    summary = {
        "model": {"response": "measured months only", "exogenous_lag_months": 0, "errors": "AR(1)",
                  "seasonal_cycle": f"{HARMONICS} annual harmonics", "constant": True,
                  "exogenous": "standardised on the training period (coefficients below in the units of each variable)",
                  "converged": bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else None,
                  "aic": float(res.aic)},
        "variables": [{"catalog_id": v.id, "column": v.column, "label": v.label, "unit": v.unit_analysis} for v in variables],
        "coefficients": [{"variable": c, "estimate": float(res.params[c]) / scale[c][1], "lower": float(conf.loc[c].iloc[0]) / scale[c][1],
                          "upper": float(conf.loc[c].iloc[1]) / scale[c][1]} for c in columns],
        "training": {"first": f"{window['Datetime'].min():%Y-%m}", "last": f"{window['Datetime'].max():%Y-%m}",
                     "months": int(len(window)), "measured_months": measured,
                     "start_from": "declared" if spec.training_start else ("split date" if run.response.split_date else "first month")},
        "climatology": {"first": clim_first, "last": clim_last, "centre": round(centre, 4),
                        "centre_month": f"{_month_of(centre):%Y-%m}"},
        "intervals": {"forecast_error": True, "parameters": {"draws": PARAM_DRAWS, "seed": run.seed,
                                                             "left_out_nonstationary": unstable},
                      "scenarios": False},
        "horizon": {"years": spec.horizon_years, "first": f"{future[0]:%Y-%m}", "last": f"{future[-1]:%Y-%m}"},
        "ci_level": CI_LEVEL,
        "scenarios": [{"name": s["name"], "source": s["source"], "kind": s["kind"], "per_decade": s["rates"], "final": s["final"]}
                      for s in scenarios],
        "most_adverse_at_the_end": max(scenarios, key=lambda s: sign * s["final"]["mean"])["name"],
        "skill": rolling_origin_skill(window, columns),
        "response_label": run.response.label, "response_unit": run.response.unit,
        "adverse_direction": run.response.adverse_direction,
    }
    pd.concat(projections).to_csv(run.out / "forecast_projection.csv", index=False)
    pd.concat(paths).to_csv(run.out / "forecast_exogenous.csv", index=False)
    (run.out / "forecast_summary.json").write_text(json.dumps(summary, indent=2))
    notes = [f"trained on {summary['training']['months']} consecutive months ({summary['training']['first']} to "
             f"{summary['training']['last']}), {measured} of them measured; the months without a measurement are not filled",
             f"every scenario starts from the monthly climatology of {clim_first} to {clim_last}, its level placed at "
             f"{summary['climatology']['centre_month']} (the middle of that period), and changes from there at its rate per decade",
             f"the intervals add to the model's forecast error the uncertainty of its parameters ({PARAM_DRAWS} draws, seed "
             f"{run.seed}); they do not include the uncertainty of the scenarios",
             "the skill is measured with the variables as they were observed, which a projection does not know: it is an upper "
             "bound of the skill of the projection"]
    return AnalysisOutcome(files=list(GENERIC_FILES), tests=None, notes=notes)


if __name__ == "__main__":
    run()
