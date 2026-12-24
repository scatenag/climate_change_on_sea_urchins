"""M1.9, family F6 (ADR-0025): the forecast and the DLNM in the generic engine.

The forecast is a method of its own (ADR-0025, decision 2): the response regressed on the variables the study declares with SARIMA
errors, scenarios declared by the study plus two references, the model's intervals, a check of skill. The DLNM runs in R in a
separate process on the study's own files, off with its reason when R or its packages are not here. Livorno's forecast.run and
scripts/mhw_lag_analysis.R are untouched (the golden master says so).

The synthetic study: 20 years of daily SST with an autocorrelated anomaly (so there are heatwaves), a monthly pH, and a monthly
response built from the pH and from the heatwave exposure of two months before (a known truth), with months not measured."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from statsmodels.tsa.statespace.sarimax import SARIMAX

from climate_change_on_sea_urchins import analyses, dataset_builder, dlnm, forecast, panels, run_study, study_frames
from climate_change_on_sea_urchins.panels import dlnm as dlnm_panel, forecast as fc_panel
from climate_change_on_sea_urchins.study_spec import StudySpec
from test_run_study import CLOCK, _write_study

R_HERE = dlnm.r_available()
needs_r = pytest.mark.skipif(not R_HERE, reason="Rscript with the packages dlnm and mgcv is not available here")
SCENARIOS = [{"name": "Acidification", "source": "test: a fall of the pH", "deltas_per_decade": {"ph_monthly": -0.05}},
             {"name": "Recovery", "source": "test: a rise of the pH", "deltas_per_decade": {"ph_monthly": 0.05}}]
FORECAST = {"exogenous": ["ph_monthly"], "horizon_years": 5, "scenarios": SCENARIOS}


# --- a 20-year synthetic study on disk -------------------------------------------------------------------------------------

def _sst(start="2003-01-01", end="2022-12-31", seed=7):
    days = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    noise = np.zeros(len(days))
    shocks = rng.normal(0, 0.35, len(days))
    for i in range(1, len(days)):
        noise[i] = 0.92 * noise[i - 1] + shocks[i]
    years = (days - days[0]).days / 365.25
    t = 17 + 6 * np.sin(2 * np.pi * (days.dayofyear - 110) / 365.25) + 0.03 * years + noise
    return pd.DataFrame({"Datetime": days.strftime("%Y-%m-%d"), "Temperature": t})


def _ph(start="2003-01-01", end="2022-12-01", seed=8):
    months = pd.date_range(start, end, freq="MS")
    rng = np.random.default_rng(seed)
    years = np.arange(len(months)) / 12
    return pd.DataFrame({"Datetime": months, "pH": 8.12 - 0.02 * years / 10 + 0.03 * np.cos(2 * np.pi * (months.month - 2) / 12)
                         + rng.normal(0, 0.01, len(months))})


def _exposure(sst, baseline=(2003, 2012)):
    """The monthly heatwave metrics the engine will compute from this SST (the dataset builder, as run_study calls it)."""
    sst = sst.assign(Datetime=pd.to_datetime(sst["Datetime"]))
    dummy = pd.DataFrame({"Datetime": [pd.Timestamp("2010-01-01")], "value": [1.0], "ci_upper": np.nan, "ci_lower": np.nan, "n": 1})
    ds = dataset_builder.build_dataset(sst=sst, response=dummy, imputation=None, baseline=baseline)
    return ds.mhw_monthly.set_index("Datetime"), ds


def _response(sst, ph, *, heat_effect=-3.0, ph_effect=40.0, missing=0.15, seed=9, lag=2, baseline=(2003, 2012)):
    """One value a month: a seasonal cycle, the pH, and `heat_effect` per degree of peak heatwave intensity `lag` months before."""
    mhw, _ = _exposure(sst, baseline)
    months = ph["Datetime"]
    rng = np.random.default_rng(seed)
    peak = mhw["mhw_peak_intensity"].reindex(months).to_numpy()
    lagged = np.r_[np.full(lag, 0.0), peak[:-lag]]
    value = (30 + 2 * np.sin(2 * np.pi * months.dt.month / 12) + ph_effect * (ph["pH"].to_numpy() - 8.1)
             + heat_effect * lagged + rng.normal(0, 0.6, len(months)))
    keep = rng.random(len(months)) > missing
    keep[-1] = True                                                       # the last month is measured
    return pd.DataFrame({"date": (months + pd.Timedelta(days=14)).dt.strftime("%Y-%m-%d"), "value": value})[keep]


def _write(tmp_path, *, forecast=FORECAST, dlnm_choice=None, adverse="decrease", heat_effect=-3.0, sst=None, ph=None,
           response=None, split_date=None, max_lag=None, environment=("sst_daily", "ph_monthly"), baseline=(2003, 2012)):
    spec = _write_study(tmp_path / "study", baseline=baseline, environment=environment, max_lag=max_lag)
    d = yaml.safe_load(spec.read_text())
    d["responses"][0]["adverse_direction"] = adverse
    d["responses"][0]["unit"] = "mg/L"
    if split_date:
        d["responses"][0]["split_date"] = split_date
    d.setdefault("analysis", {})
    if forecast is not None:
        d["analysis"]["forecast"] = forecast
    if dlnm_choice is not None:
        d["analysis"]["dlnm"] = dlnm_choice
    spec.write_text(yaml.safe_dump(d, sort_keys=False))
    inputs = tmp_path / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sst = _sst() if sst is None else sst
    ph = _ph() if ph is None else ph
    sst.to_csv(inputs / "sst_daily.csv", index=False)
    if "ph_monthly" in environment:
        ph.to_csv(inputs / "ph_monthly.csv", index=False)
    (_response(sst, ph, heat_effect=heat_effect, baseline=baseline) if response is None else response).to_csv(inputs / "response.csv", index=False)
    return spec, inputs, tmp_path / "out"


def _run(paths, **kw):
    spec, inputs, out = paths
    assert run_study.run_study(spec, inputs, out, now=CLOCK, **kw) == 0, json.loads((out / "progress.json").read_text())["error"]
    return out


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


@pytest.fixture(scope="module")
def long_run(tmp_path_factory):
    """One run of the 20-year study, shared by the checks that only read it. The SST stops on 20 December 2022: that month has
    no temperature and no heatwave metric (missing, never 0), while the response and the pH have a value."""
    tmp = tmp_path_factory.mktemp("f6")
    return _run(_write(tmp, sst=_sst(end="2022-12-20")))


def _study_run(paths, **changes):
    """The StudyRun the command would give the analyses, without the command (the dataset builder only)."""
    from climate_change_on_sea_urchins import response_csv
    from climate_change_on_sea_urchins.study_spec import load_study
    spec_path, inputs, out = paths
    spec = load_study(spec_path)
    if changes:
        data = spec.model_dump()
        for path, value in changes.items():
            target = data
            *head, last = path.split(".")
            for k in head:
                target = target[int(k)] if isinstance(target, list) else target[k]
            target[last] = value
        spec = StudySpec.model_validate(data)
    series = response_csv.read_response(inputs / "response.csv", spec.responses[0])
    sst = pd.read_csv(inputs / "sst_daily.csv", parse_dates=["Datetime"])
    variables = {e.catalog_id: pd.read_csv(inputs / f"{e.catalog_id}.csv", parse_dates=["Datetime"])
                 for e in spec.environment if e.catalog_id != "sst_daily"}
    ds = dataset_builder.build_dataset(sst=sst, response=series.series, imputation=spec.responses[0].imputation,
                                       baseline=(spec.mhw_climatology.baseline_start_year, spec.mhw_climatology.baseline_end_year),
                                       variables=variables or None)
    out.mkdir(parents=True, exist_ok=True)
    return study_frames.StudyRun(spec=spec, frames=study_frames.frames_from_dataset(ds, sst), out=out)


def _written(out):
    return pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])


# --- the study format -------------------------------------------------------------------------------------------------

def _spec(analysis, environment=("sst_daily", "ph_monthly")):
    return {"format_version": 2, "id": "s", "description": "d", "mhw_climatology": {"baseline_start_year": 2003, "baseline_end_year": 2012},
            "sites": [{"id": "a", "lat": 43.4, "lon": 10.4, "name": "A", "bbox_delta": 0.1}],
            "environment": [{"catalog_id": c} for c in environment],
            "responses": [{"id": "r", "label": "R", "nature": "index", "adverse_direction": "decrease", "unit": "1",
                           "source": {"type": "csv", "file": "r.csv", "temporal_resolution": "month", "granularity": "aggregated",
                                      "column_map": {"date": "date", "value": "value"}}}],
            "analysis": analysis}


def test_the_new_fields_have_their_documented_defaults_and_livornos_study_still_loads():
    from climate_change_on_sea_urchins.study_spec import load_study
    s = StudySpec.model_validate(_spec({}))
    assert s.analysis.forecast is None                                                    # off unless asked for
    assert (s.analysis.dlnm.exposure, s.analysis.dlnm.var_df, s.analysis.dlnm.lag_df) == ("mhw_peak_intensity", 3, 3)
    livorno = load_study(Path(__file__).resolve().parent.parent / "examples" / "livorno_paracentrotus" / "study.yaml")
    assert livorno.analysis.forecast is None and livorno.analysis.dlnm.var_df == 3


@pytest.mark.parametrize("forecast_spec, words", [
    ({**FORECAST, "exogenous": ["salinity_monthly"]}, "salinity_monthly"),                       # not in environment (and the scenarios)
    ({**FORECAST, "scenarios": [{"name": "A", "source": "x", "deltas_per_decade": {}}]}, "no more and no fewer"),
    ({**FORECAST, "scenarios": [{"name": "A", "source": "x", "deltas_per_decade": {"ph_monthly": 0.1, "sst_daily": 1}}]}, "no more and no fewer"),
    ({**FORECAST, "scenarios": [{"name": "Persistence", "source": "x", "deltas_per_decade": {"ph_monthly": 0.1}}]}, "reference scenario"),
    ({**FORECAST, "scenarios": SCENARIOS + SCENARIOS[:1]}, "same name"),
    ({**FORECAST, "scenarios": []}, "scenarios"),
    ({**FORECAST, "horizon_years": 21}, "horizon_years"),
    ({**FORECAST, "exogenous": ["ph_monthly", "ph_monthly"]}, "more than once"),
    ({**FORECAST, "scenarios": [{**SCENARIOS[0], "source": ""}]}, "source"),
    ({**FORECAST, "typo": 1}, "typo"),
])
def test_a_forecast_that_does_not_say_everything_it_needs_is_refused_with_the_reason(forecast_spec, words):
    with pytest.raises(Exception) as e:
        StudySpec.model_validate(_spec({"forecast": forecast_spec}))
    assert words in str(e.value)


def test_a_forecast_variable_must_be_listed_and_read_by_the_analyses():
    with pytest.raises(Exception, match="environment does not list"):
        StudySpec.model_validate(_spec({"forecast": {**FORECAST, "exogenous": ["sst_daily", "ph_monthly"],
                                                     "scenarios": [{"name": "A", "source": "x", "deltas_per_decade": {"sst_daily": 1, "ph_monthly": 0}}]}},
                                       environment=("ph_monthly",)))
    with pytest.raises(Exception, match="no analysis"):
        StudySpec.model_validate(_spec({"forecast": {**FORECAST, "exogenous": ["temperature_monthly"],
                                                     "scenarios": [{"name": "A", "source": "x", "deltas_per_decade": {"temperature_monthly": 1}}]}},
                                       environment=("sst_daily", "temperature_monthly")))


@pytest.mark.parametrize("choice, words", [({"lag_df": 2}, "lag_df"), ({"var_df": 7}, "var_df"), ({"exposure": "anomaly"}, "exposure"),
                                           ({"cen": 1}, "cen")])
def test_a_dlnm_choice_out_of_range_is_refused(choice, words):
    with pytest.raises(Exception, match=words):
        StudySpec.model_validate(_spec({"dlnm": choice}))


# --- the forecast -------------------------------------------------------------------------------------------------------

def test_the_forecast_is_off_unless_the_study_asks_for_it_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "_r_available", lambda: False)
    out = _run(_write(tmp_path, forecast=None))
    s = _states(out)["forecast"]
    assert s["status"] == "not_applicable" and s["reasons"] == [analyses.DECLARED_REASON.format("forecast")]
    assert not any((out / f).exists() for f in analyses.get("forecast").outputs)


def _independent_window(monthly):
    """The training months, found again: between the first and last measured month, every month with a pH (the synthetic pH has
    no gap, so it is all of them)."""
    measured = monthly["response"].where(~monthly["response_imputed"])
    dates = monthly.loc[measured.notna(), "Datetime"]
    w = monthly[(monthly["Datetime"] >= dates.min()) & (monthly["Datetime"] <= dates.max())].copy()
    assert w["pH"].notna().all() and (w["Datetime"].diff().dropna().dt.days <= 31).all()
    w["measured"] = measured
    return w.reset_index(drop=True)


def _independent_fit(train, columns=("pH",)):
    """The documented model written again: constant, standardised variables, two annual harmonics, AR(1) errors."""
    import warnings
    scale = {c: (train[c].mean(), train[c].std()) for c in columns}

    def regressors(frame):
        x = pd.DataFrame({c: (frame[c].to_numpy() - scale[c][0]) / scale[c][1] for c in columns})
        m = frame["Datetime"].dt.month.to_numpy()
        for k in (1, 2):
            x[f"s{k}"], x[f"c{k}"] = np.sin(2 * np.pi * k * m / 12), np.cos(2 * np.pi * k * m / 12)
        return x.set_index(pd.DatetimeIndex(frame["Datetime"])).asfreq("MS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(train.set_index("Datetime")["measured"].asfreq("MS"), exog=regressors(train), order=(1, 0, 0),
                      trend="c").fit(disp=False, maxiter=500)
    return res, scale, regressors


@pytest.fixture(scope="module")
def long_frames(long_run, tmp_path_factory):
    """The frames the analyses of the long run received (rebuilt from its inputs, the same numbers to the last bit)."""
    return _study_run((long_run.parent / "study" / "study.yaml", long_run.parent / "inputs", tmp_path_factory.mktemp("frames")))


def test_the_projection_is_the_model_of_the_measured_months_with_the_declared_scenarios(long_run, long_frames):
    monthly = long_frames.frames.full
    assert (monthly["response_imputed"] & monthly["response"].notna()).any()      # the study fills months: they must not be data
    w = _independent_window(monthly)
    res, scale, regressors = _independent_fit(w)
    s = json.loads((long_run / "forecast_summary.json").read_text())
    assert s["training"]["months"] == len(w) and s["training"]["measured_months"] == int(w["measured"].notna().sum())
    coef = s["coefficients"][0]
    assert coef["variable"] == "pH" and coef["estimate"] == pytest.approx(res.params["pH"] / scale["pH"][1], rel=1e-6)
    assert coef["lower"] < 40 < coef["upper"]                                          # the known truth: 40 per pH unit
    recent = w.iloc[-120:]
    clim = recent.groupby(recent["Datetime"].dt.month)["pH"].mean()
    future = pd.date_range(w["Datetime"].max() + pd.DateOffset(months=1), periods=60, freq="MS")
    years = (w["Datetime"].dt.year + (w["Datetime"].dt.month - 1) / 12).to_numpy()
    rates = {"persistence": 0.0, "trend continuation": np.polyfit(years, w["pH"].to_numpy(), 1)[0] * 10,
             "Acidification": -0.05, "Recovery": 0.05}
    proj = pd.read_csv(long_run / "forecast_projection.csv", parse_dates=["Datetime"])
    exog = pd.read_csv(long_run / "forecast_exogenous.csv", parse_dates=["Datetime"])
    assert list(proj["scenario"].unique()) == list(rates)
    for name, rate in rates.items():
        path = clim.reindex(future.month).to_numpy() + rate * np.arange(1, 61) / 12 / 10
        np.testing.assert_allclose(exog.loc[exog["scenario"] == name, "pH"], path, rtol=1e-9)
        expected = res.get_forecast(steps=60, exog=regressors(pd.DataFrame({"Datetime": future, "pH": path})).to_numpy()).summary_frame(alpha=0.05)
        got = proj[proj["scenario"] == name]
        assert (got["Datetime"].to_numpy() == future.to_numpy()).all()
        np.testing.assert_allclose(got["mean"], expected["mean"], rtol=1e-6)
        np.testing.assert_allclose(got[["lower", "upper"]].to_numpy(), expected[["mean_ci_lower", "mean_ci_upper"]].to_numpy(), rtol=1e-6)
    by_name = {x["name"]: x for x in s["scenarios"]}
    assert by_name["Acidification"]["source"] == "test: a fall of the pH" and by_name["persistence"]["kind"] == "reference"
    assert s["most_adverse_at_the_end"] == "Acidification"         # lower pH, lower response, and lower is worse here
    assert _states(long_run)["forecast"]["tests"] is None             # descriptive: no test of a hypothesis


def test_the_skill_is_the_models_error_against_the_monthly_means_at_three_yearly_origins(long_run, long_frames):
    w = _independent_window(long_frames.frames.full)
    errs_m, errs_c = [], []
    for k in (3, 2, 1):
        train, test = w.iloc[:len(w) - 12 * k], w.iloc[len(w) - 12 * k:len(w) - 12 * k + 12]
        res, _, regressors = _independent_fit(train)
        pred = np.asarray(res.get_forecast(12, exog=regressors(test).to_numpy()).predicted_mean)
        clim = train.groupby(train["Datetime"].dt.month)["measured"].mean()
        obs = test["measured"].to_numpy()
        ok = ~np.isnan(obs)
        errs_m += list(np.abs(pred - obs)[ok])
        errs_c += list(np.abs(test["Datetime"].dt.month.map(clim).to_numpy() - obs)[ok])
    k = json.loads((long_run / "forecast_summary.json").read_text())["skill"]
    assert k["months_evaluated"] == len(errs_m) and [o["origin"] for o in k["origins"]] == \
        [f"{w['Datetime'].iloc[len(w) - 12 * i]:%Y-%m}" for i in (3, 2, 1)]
    assert k["skill"] == pytest.approx(1 - np.mean(errs_m) / np.mean(errs_c), rel=1e-6)


def test_the_model_is_stable_to_a_change_far_below_the_precision_of_the_data(long_frames):
    """Why the model is not the SARIMA (1,0,1)(1,0,1,12) of Livorno's forecast: there, noise of 1e-12 on the response moved the
    coefficient by several percent. Here it must not move it by more than 1%."""
    w = forecast.training_window(long_frames.frames.full, ["pH"], None)
    base = forecast._fit_generic(w, ["pH"])[0].params["pH"]
    rng = np.random.default_rng(0)
    for _ in range(3):
        noisy = w.assign(measured=w["measured"] + rng.normal(0, 1e-12, len(w)))
        assert forecast._fit_generic(noisy, ["pH"])[0].params["pH"] == pytest.approx(base, rel=1e-2)


def test_the_most_adverse_scenario_follows_the_declared_direction(long_run, tmp_path):
    paths = (long_run.parent / "study" / "study.yaml", long_run.parent / "inputs", tmp_path / "out")
    run = _study_run(paths, **{"responses.0.adverse_direction": "increase"})
    forecast.run_in_study(run)
    s = json.loads((run.out / "forecast_summary.json").read_text())
    assert s["most_adverse_at_the_end"] == "Recovery" and s["adverse_direction"] == "increase"
    finals = {x["name"]: x["final"]["mean"] for x in s["scenarios"]}
    assert finals["Recovery"] == max(finals.values())


def test_the_forecast_is_off_when_the_data_are_too_short_with_the_numbers(tmp_path):
    paths = _write(tmp_path, sst=_sst(end="2008-10-31"), ph=_ph(end="2008-10-01"), baseline=(2003, 2006))
    run = _study_run(paths)
    window = forecast.training_window(run.frames.full, ["pH"], None)
    with pytest.raises(study_frames.AnalysisNotApplicable, match=f"at least {forecast.MIN_TRAINING_MONTHS} consecutive months") as e:
        forecast.run_in_study(run)
    assert len(window) < forecast.MIN_TRAINING_MONTHS and str(e.value).endswith(f"the study has {len(window)}")
    assert not list(run.out.iterdir())                                                  # nothing written


def test_the_forecast_is_off_with_too_few_measured_months_or_a_horizon_beyond_half_the_training(tmp_path):
    sst, ph = _sst(), _ph()
    sparse = _response(sst, ph).iloc[::5]                                               # one month in five measured
    run = _study_run(_write(tmp_path / "a", sst=sst, ph=ph, response=sparse))
    with pytest.raises(study_frames.AnalysisNotApplicable, match=f"at least {forecast.MIN_MEASURED_MONTHS} measured months"):
        forecast.run_in_study(run)
    run = _study_run(_write(tmp_path / "b", sst=sst, ph=ph, forecast={**FORECAST, "horizon_years": 11}))
    months = len(forecast.training_window(run.frames.full, ["pH"], None))
    assert 11 * 12 > months // 2 >= 10 * 12                                             # the premise: 10 years would be allowed
    with pytest.raises(study_frames.AnalysisNotApplicable, match="at most half of its training period") as e:
        forecast.run_in_study(run)
    assert f"({months} months, so {months // 24} years), and the study asks for 11" in str(e.value) and not list(run.out.iterdir())


def test_the_training_starts_at_the_declared_month_or_the_split_date(long_run, tmp_path):
    paths = (long_run.parent / "study" / "study.yaml", long_run.parent / "inputs", tmp_path / "out")
    run = _study_run(paths, **{"responses.0.split_date": "2008-06-01", "analysis.forecast.horizon_years": 3})
    forecast.run_in_study(run)
    s = json.loads((run.out / "forecast_summary.json").read_text())
    measured = run.frames.real["Datetime"]
    assert s["training"]["first"] == f"{measured[measured >= '2008-06-01'].min():%Y-%m}" and s["training"]["start_from"] == "split date"
    run = _study_run(paths, **{"analysis.forecast.training_start": "2010-01-01", "analysis.forecast.horizon_years": 3})
    forecast.run_in_study(run)
    s = json.loads((run.out / "forecast_summary.json").read_text())
    assert s["training"]["first"] == f"{measured[measured >= '2010-01-01'].min():%Y-%m}" and s["training"]["start_from"] == "declared"


def test_the_training_window_is_the_longest_run_with_every_variable_and_ends_at_measured_months():
    months = pd.date_range("2000-01-01", periods=30, freq="MS")
    x = np.ones(30)
    x[10] = np.nan
    resp = np.full(30, np.nan)
    resp[[2, 12, 14, 25, 27]] = 1.0
    full = pd.DataFrame({"Datetime": months, "x": x, "response": resp, "response_imputed": np.isnan(resp)})
    full.loc[20, ["response", "response_imputed"]] = [5.0, True]                    # a filled month is not a measurement
    w = forecast.training_window(full, ["x"], None)
    assert f"{w['Datetime'].min():%Y-%m}" == "2001-01" and f"{w['Datetime'].max():%Y-%m}" == "2002-04"     # months 12..27
    assert np.isnan(w.loc[w["Datetime"] == months[20], "measured"]).all()
    assert len(forecast.training_window(full, ["x"], "2002-03-01")) == 1             # the last measured month only
    assert forecast.training_window(full, ["x"], "2002-05-01").empty                 # no measured month left


# --- the DLNM ------------------------------------------------------------------------------------------------------------

def test_the_model_frame_keeps_a_missing_exposure_missing_and_the_measured_months_only():
    months = pd.date_range("2000-01-01", periods=8, freq="MS")
    full = pd.DataFrame({"Datetime": months, "mhw_peak_intensity": [0.0, 1.0, np.nan, 0.5, 0.0, 0.0, 2.0, 0.0],
                         "response": [1.0, 2, 3, 4, 5, 6, 7, np.nan], "response_imputed": [False, False, False, True, False, False, False, True]})
    f = dlnm.model_frame(full.drop(index=4), "mhw_peak_intensity")                      # a month absent from the table is on the grid
    assert len(f) == 8 and np.isnan(f.loc[4, "exposure"]) and np.isnan(f.loc[4, "response"])
    assert np.isnan(f.loc[2, "exposure"]) and np.isnan(f.loc[3, "response"])          # missing, never 0; filled, not a datum
    assert f["year"].tolist() == [2000] * 8 and f["month"].tolist() == list(range(1, 9))
    ok = dlnm.usable(dlnm.model_frame(full, "mhw_peak_intensity"), 2)
    # lag 2: a month needs its exposure and that of the two before; month 3 (index 2) has none, so 2..4 are out
    assert ok.tolist() == [False, False, False, False, False, True, True, False]


def test_the_minimums_of_the_dlnm_are_said_with_the_numbers():
    months = pd.date_range("2000-01-01", periods=200, freq="MS")
    frame = pd.DataFrame({"Datetime": months, "year": months.year, "month": months.month,
                          "exposure": np.r_[np.full(170, 0.0), np.full(30, 1.0)], "response": 1.0})
    dlnm.check(frame, 12, 10)                                                          # enough of everything: no exception
    with pytest.raises(study_frames.AnalysisNotApplicable, match="at least 120 measured months .* the study has 119"):
        dlnm.check(frame.assign(response=np.r_[np.full(81, np.nan), np.ones(119)]), 12, 10)
    with pytest.raises(study_frames.AnalysisNotApplicable, match="at least 24 months with a heatwave exposure above 0, and the study has 23"):
        dlnm.check(frame.assign(exposure=np.r_[np.zeros(177), np.ones(23)]), 12, 10)
    with pytest.raises(study_frames.AnalysisNotApplicable, match="at least 10 heatwave events, and the study has 9"):
        dlnm.check(frame, 12, 9)


def test_the_slices_are_at_a_quarter_of_the_lags():
    assert dlnm.slice_lags(12) == [0, 3, 6, 9, 12]
    assert dlnm.slice_lags(6) == [0, 2, 3, 4, 6] and dlnm.slice_lags(1) == [0, 1]


def test_without_r_the_dlnm_is_off_with_the_reason_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "_r_available", lambda: False)
    out = _run(_write(tmp_path, forecast=None))
    s = _states(out)["dlnm"]
    assert s["status"] == "not_applicable" and s["reasons"] == [analyses.R_REASON]
    assert not any((out / f).exists() for f in analyses.get("dlnm").outputs)
    assert json.loads((out / "analyses.json").read_text())["machine"] == {"r_available": False}


def test_a_failure_of_the_r_model_is_a_failed_analysis_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "_r_available", lambda: True)

    def broken(frame, **kw):
        raise RuntimeError("the R model failed: Error in gam")
    monkeypatch.setattr(dlnm, "fit", broken)
    out = _run(_write(tmp_path, forecast=None))
    s = _states(out)["dlnm"]
    assert s["status"] == "failed" and s["reasons"] == ["RuntimeError: the R model failed: Error in gam"]
    assert _states(out)["ccf_sst_anomaly"]["status"] == "runs"


def test_a_study_too_short_for_the_dlnm_has_it_off_with_the_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "_r_available", lambda: True)          # the check comes before R is called
    monkeypatch.setattr(dlnm, "fit", lambda *a, **k: pytest.fail("R must not be called"))
    out = _run(_write(tmp_path, forecast=None, sst=_sst(end="2010-12-31"), ph=_ph(end="2010-12-01"), baseline=(2003, 2008)))
    s = _states(out)["dlnm"]
    assert s["status"] == "not_applicable" and "at least 120 measured months" in s["reasons"][0]


def _independent_r(frame_csv: Path, max_lag=12):
    """The same model written again in R, from the documented formula, on a frame built here from the dataset files."""
    code = f"""
suppressPackageStartupMessages({{library(dlnm); library(mgcv)}})
d <- read.csv("{frame_csv}")
cb <- crossbasis(d$x, lag = {max_lag}, argvar = list(fun = "ns", df = 3), arglag = list(fun = "bs", df = 3, degree = 3))
m <- gam(y ~ cb + s(month, bs = "cc", k = 6) + year, data = d, method = "REML")
ok <- complete.cases(cb) & !is.na(d$y)
k <- unclass(cb)[ok, , drop = FALSE]; dd <- d[ok, ]
l1 <- logLik(gam(y ~ k + s(month, bs = "cc", k = 6) + year, data = dd, method = "ML"))
l0 <- logLik(gam(y ~ s(month, bs = "cc", k = 6) + year, data = dd, method = "ML"))
h <- unique(unlist(lapply(which(ok), function(t) (t - {max_lag}):t))); e <- d$x[h]; ref <- mean(e[e > 0])
p <- crosspred(cb, m, at = ref, cumul = TRUE, cen = 0)
cat(sum(ok), 2 * (as.numeric(l1) - as.numeric(l0)), ref, p$cumfit[1, {max_lag} + 1], p$cumlow[1, {max_lag} + 1], "\\n")
"""
    done = subprocess.run([shutil.which("Rscript"), "-e", code], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    return [float(v) for v in done.stdout.split()]


@needs_r
def test_the_dlnm_is_the_documented_model_on_the_measured_months_and_finds_the_known_effect(long_run, tmp_path):
    monthly = _written(long_run)
    mhw = pd.read_csv(long_run / "dataset" / "mhw_monthly.csv", parse_dates=["Datetime"])
    f = monthly[["Datetime"]].merge(mhw[["Datetime", "mhw_peak_intensity"]], on="Datetime", how="left")
    frame = pd.DataFrame({"year": f["Datetime"].dt.year, "month": f["Datetime"].dt.month, "x": f["mhw_peak_intensity"],
                          "y": monthly["response"].where(~monthly["response_imputed"])})
    frame.to_csv(tmp_path / "frame.csv", index=False, na_rep="NA")
    last = frame.iloc[-1]
    assert np.isnan(last["x"]) and not np.isnan(last["y"])           # the premise: December 2022 is measured, its exposure is not
    n, lr, ref, cum, cum_low = _independent_r(tmp_path / "frame.csv")
    s = json.loads((long_run / "dlnm_summary.json").read_text())
    assert s["last_month"] == "2022-11"                                # the month without its exposure is not in the model
    assert s["months_used"] == int(n) and s["test"]["statistic"] == pytest.approx(lr, rel=1e-6)
    assert s["intensity_ref"] == pytest.approx(ref) and s["final_cumulative_effect"] == pytest.approx(cum, rel=1e-6)
    assert s["final_ci"][0] == pytest.approx(cum_low, rel=1e-6)
    # the known truth: -3 per degree of peak intensity two months later
    assert s["test"]["p_value"] < 0.001 and s["final_cumulative_effect"] < 0 and s["final_toward_adverse"]
    assert 2 in s["lags_whose_cumulative_ci_excludes_0"] and 0 not in s["lags_whose_cumulative_ci_excludes_0"]
    state = _states(long_run)["dlnm"]
    assert state["status"] == "runs" and state["tests"] == 1 and state["files"] == list(dlnm.FILES)
    profile = pd.read_csv(long_run / "dlnm_lag_profile.csv")
    assert profile["lag"].tolist() == list(range(13)) and profile["cumulative_effect"].iloc[-1] == pytest.approx(cum, rel=1e-6)
    assert sorted(pd.read_csv(long_run / "dlnm_slice_lag.csv")["lag"].unique()) == [0, 3, 6, 9, 12]
    assert len(pd.read_csv(long_run / "dlnm_results.csv")) == 30 * 13


@needs_r
def test_without_a_heat_effect_the_test_finds_none_and_the_direction_follows_the_study(tmp_path):
    paths = _write(tmp_path, forecast=None, heat_effect=0.0, adverse="increase")
    run = _study_run(paths)
    dlnm.run_in_study(run)
    s = json.loads((run.out / "dlnm_summary.json").read_text())
    assert s["test"]["p_value"] > 0.05 and s["adverse_direction"] == "increase"
    assert s["final_toward_adverse"] == (s["final_cumulative_effect"] > 0)


@needs_r
def test_the_exposure_and_the_degrees_of_freedom_come_from_the_study(long_run, tmp_path):
    paths = (long_run.parent / "study" / "study.yaml", long_run.parent / "inputs", tmp_path / "out")
    run = _study_run(paths, **{"analysis.dlnm": {"exposure": "mhw_days", "var_df": 4, "lag_df": 4}, "analysis.max_lag_months": 6,
                               "analysis.alpha": 0.01})
    dlnm.run_in_study(run)
    s = json.loads((run.out / "dlnm_summary.json").read_text())
    assert (s["exposure"], s["var_df"], s["lag_df"], s["coefficients"], s["max_lag_months"]) == ("mhw_days", 4, 4, 16, 6)
    assert s["alpha"] == 0.01                                                            # the level the panel's verdict uses
    assert pd.read_csv(run.out / "dlnm_lag_profile.csv")["lag"].tolist() == list(range(7))
    assert s["intensity_max"] <= 31


# --- the panels ----------------------------------------------------------------------------------------------------------

def _fc_summary(**over):
    s = {"response_label": "Fertility", "response_unit": "mg/L", "adverse_direction": "decrease", "ci_level": 0.95,
         "training": {"first": "2003-01", "last": "2022-11", "months": 239, "measured_months": 196},
         "horizon": {"years": 5, "first": "2022-12", "last": "2027-11"},
         "variables": [{"catalog_id": "ph_monthly", "column": "pH", "label": "pH (total scale), monthly", "unit": "1"}],
         "coefficients": [{"variable": "pH", "estimate": 38.4, "lower": 20.0, "upper": 56.7}],
         "scenarios": [{"name": "persistence", "kind": "reference", "source": "r", "per_decade": {"pH": 0.0}, "final": {"mean": 27.6, "lower": 24.3, "upper": 30.9}},
                       {"name": "Acid", "kind": "declared", "source": "s", "per_decade": {"pH": -0.05}, "final": {"mean": 26.7, "lower": 23.4, "upper": 29.9}}],
         "most_adverse_at_the_end": "Acid",
         "skill": {"origins": [{"origin": "2019-12"}, {"origin": "2020-12"}, {"origin": "2021-12"}], "months_evaluated": 30,
                   "mae_model": 1.0, "mae_climatology": 1.25, "skill": 0.2}}
    s.update(over)
    return s


def test_the_forecast_sentences_come_from_the_values():
    s = _fc_summary()
    text = fc_panel.summary_sentence(s)
    assert text.startswith("A projection of Fertility under 2 scenarios (persistence, Acid) for 5 years, 2022-12 to 2027-11")
    assert "239 consecutive months (2003-01 to 2022-11, 196 of them measured)" in text
    assert "ranges from 26.7 to 27.6 mg/L" in text and "the lowest, the most adverse for this response, is under \u201cAcid\u201d" in text
    assert "the highest" in fc_panel.summary_sentence(_fc_summary(adverse_direction="increase"))
    good, warn = fc_panel.skill_sentence(s)
    assert not warn and "20% smaller" in good and "skill 0.20" in good and "30 measured months" in good and "last 3 years" in good
    bad, warn = fc_panel.skill_sentence(_fc_summary(skill={**s["skill"], "skill": -0.1}))
    assert warn and bad.startswith("Warning") and "no better than the monthly averages" in bad and "skill -0.10" in bad
    none, warn = fc_panel.skill_sentence(_fc_summary(skill={"origins": [], "months_evaluated": 0, "skill": None}))
    assert warn and "could not be checked" in none
    assert fc_panel.coefficient_sentences(s) == ["Fertility changes by 38.4 mg/L per 1 of pH (total scale), monthly (95% interval 20 to 56.7)."]
    across = _fc_summary(coefficients=[{"variable": "pH", "estimate": 3.0, "lower": -1.0, "upper": 7.0}])
    assert fc_panel.coefficient_sentences(across)[0].endswith("(95% interval -1 to 7; the interval includes 0).")
    proj = pd.DataFrame({"lower": [1.0, -0.5]})
    assert "below 0" in fc_panel.below_zero_sentence(s, proj) and fc_panel.below_zero_sentence(s, proj.abs()) is None


def test_the_forecast_chart_breaks_at_unmeasured_months_and_cuts_at_the_chosen_year():
    s = _fc_summary()
    monthly = pd.DataFrame({"Datetime": pd.date_range("2022-08-01", periods=4, freq="MS"), "response": [1.0, 2.0, 3.0, 4.0],
                            "response_imputed": [False, True, False, False]})
    proj = pd.DataFrame({"Datetime": list(pd.date_range("2022-12-01", periods=24, freq="MS")) * 2,
                         "scenario": ["persistence"] * 24 + ["Acid"] * 24, "mean": 1.0, "lower": 0.5, "upper": 1.5})
    fig = fc_panel.projection_figure(monthly, proj, s, 2023)
    observed = fig.data[0]
    assert np.isnan(observed.y[1]) and not observed.connectgaps                        # a filled month is not shown as measured
    lines = [t for t in fig.data if t.name in ("persistence", "Acid")]
    assert [t.name for t in lines] == ["persistence", "Acid"] and all(len(t.x) == 13 for t in lines)      # Dec 2022 to Dec 2023
    assert lines[0].line.dash == "dot" and lines[1].line.dash == "solid"
    table = fc_panel.scenario_table(s)
    assert table.columns.tolist() == ["scenario", "kind", "source", "pH (total scale), monthly per decade (1)", "Fertility in 2027-11", "interval"]


def _dl_summary(**over):
    s = {"response_label": "Fertility", "response_unit": "mg/L", "adverse_direction": "decrease", "ci_level": 0.95, "alpha": 0.05,
         "exposure_label": "monthly peak heatwave intensity above the threshold (°C)", "max_lag_months": 12,
         "months_used": 185, "first_month": "2004-01", "last_month": "2022-11",
         "test": {"statistic": 61.34, "df": 12.03, "p_value": 1.3e-8}, "intensity_ref": 0.6024,
         "final_cumulative_effect": -2.6, "final_ci": [-4.97, -0.23], "final_toward_adverse": True,
         "lags_whose_cumulative_ci_excludes_0": [1, 2, 3]}
    s.update(over)
    return s


def test_the_dlnm_sentences_come_from_the_values():
    s = _dl_summary()
    t = dlnm_panel.test_sentence(s)
    assert t.startswith("Over 185 measured months (2004-01 to 2022-11), the model with the monthly peak heatwave intensity")
    assert "of the 12 before it fits Fertility better" in t and "likelihood ratio 61.34 on 12.0 degrees of freedom, p < 0.001" in t
    weak = dlnm_panel.test_sentence(_dl_summary(test={"statistic": 8.0, "df": 9.0, "p_value": 0.53}))
    assert "does not fit Fertility detectably better" in weak and "p = 0.53" in weak
    p = dlnm_panel.profile_sentence(s)
    assert p.startswith("At 0.602, the mean exposure of the months with a heatwave, the change in Fertility summed over lags 0 to 12 is -2.6 mg/L")
    assert "(95% interval -4.97 to -0.23), toward the adverse direction (a lower Fertility is worse)" in p
    assert "excludes 0 at lags 1, 2, 3 (descriptive: 13 intervals, not corrected)" in p
    away = dlnm_panel.profile_sentence(_dl_summary(adverse_direction="increase", final_toward_adverse=False))
    assert "away from the adverse direction (a higher Fertility is worse)" in away
    both = dlnm_panel.profile_sentence(_dl_summary(final_ci=[-3.0, 1.0], lags_whose_cumulative_ci_excludes_0=[]))
    assert "; its interval includes 0." in both and "includes 0 at every lag" in both
    assert "at lag 4 (" in dlnm_panel.profile_sentence(_dl_summary(lags_whose_cumulative_ci_excludes_0=[4]))


def test_the_dlnm_charts_are_drawn_from_the_files():
    s = _dl_summary(max_lag_months=2)
    profile = pd.DataFrame({"lag": [0, 1, 2], "effect": [0.1, -1.0, -0.5], "effect_low": [-0.2, -1.5, -1.0], "effect_high": [0.4, -0.5, 0.0],
                            "cumulative_effect": [0.1, -0.9, -1.4], "ci_lower": [-0.2, -1.6, -2.4], "ci_upper": [0.4, -0.2, -0.4]})
    fig = dlnm_panel.profile_figure(profile, s)
    assert list(fig.data[1].y) == [0.1, -0.9, -1.4] and list(fig.data[0].y) == [0.4, -0.2, -0.4, -2.4, -1.6, -0.2]
    bars = dlnm_panel.lag_figure(profile, s).data[0]
    np.testing.assert_allclose(bars.error_y.array, [0.3, 0.5, 0.5]) and np.testing.assert_allclose(bars.error_y.arrayminus, [0.3, 0.5, 0.5])
    slices = pd.DataFrame({"lag": [0, 0, 2, 2], "intensity": [0.0, 1.0, 0.0, 1.0], "fit": [0, 1, 0, -1.0], "low": -2.0, "high": 2.0})
    assert [t.name for t in dlnm_panel.slice_figure(slices, s).data if t.mode == "lines"] == ["lag 0", "lag 2"]
    surface = pd.DataFrame({"intensity": [0.0, 1.0] * 3, "lag": [0, 0, 1, 1, 2, 2], "fit": [0, -1.0, 0, -2.0, 0, 0.5]})
    heat = dlnm_panel.surface_figure(surface, s).data[0]
    assert np.asarray(heat.z).shape == (2, 3) and heat.zmid == 0 and heat.zmax == 2.0 and np.asarray(heat.z)[1, 1] == -2.0


def _strings_shown(source: str) -> list[str]:
    """The string constants of a Python source that are not docstrings: what can reach a file or the page."""
    import ast
    tree = ast.parse(source)
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def test_no_word_of_the_case_in_what_the_panels_and_the_engine_write():
    root = Path(__file__).resolve().parent.parent / "src" / "climate_change_on_sea_urchins"
    generic_forecast = "def design" + (root / "forecast.py").read_text().split("def design", 1)[1]
    texts = [*_strings_shown((root / "panels" / "forecast.py").read_text()), *_strings_shown((root / "panels" / "dlnm.py").read_text()),
             *_strings_shown((root / "dlnm.py").read_text()), *_strings_shown(generic_forecast),
             *[line for line in (root / "r" / "dlnm_study.R").read_text().splitlines() if not line.lstrip().startswith("#")]]
    assert len(texts) > 100
    for text in texts:
        for word in ("EC50", "Livorno", "urchin", "µg/L", "ug/L", "2016", "Paracentrotus"):
            assert word not in text, (word, text)


def test_the_panels_render_from_the_files_of_a_real_run(long_run):
    from streamlit.testing.v1 import AppTest
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(long_run)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Forecast" in at.radio[0].options and "Heatwaves and response" in at.radio[0].options
    at.radio[0].set_value("Forecast").run()
    assert not at.exception, [e.value for e in at.exception]
    s = json.loads((long_run / "forecast_summary.json").read_text())
    shown = " ".join(str(m.value) for m in at.markdown)
    assert fc_panel.summary_sentence(s) in shown
    assert at.slider(key="forecast_last_year").value == int(s["horizon"]["last"][:4])
    at.slider(key="forecast_last_year").set_value(int(s["horizon"]["first"][:4]) + 1).run()
    assert not at.exception
    at.radio[0].set_value("Heatwaves and response").run()
    assert not at.exception, [e.value for e in at.exception]
    shown = " ".join(str(m.value) for m in at.markdown) + " ".join(str(m.value) for m in at.info)
    if R_HERE:
        d = json.loads((long_run / "dlnm_summary.json").read_text())
        assert dlnm_panel.profile_sentence(d) in shown
    else:
        assert analyses.R_REASON in shown


def test_the_runtime_of_the_two_analyses_on_twenty_years(long_run, tmp_path):
    """Measured, not asserted against a tight bound (a shared machine): each well under the 600 s of the command."""
    paths = (long_run.parent / "study" / "study.yaml", long_run.parent / "inputs", tmp_path / "out")
    run = _study_run(paths)
    t0 = time.perf_counter()
    forecast.run_in_study(run)
    took = {"forecast": time.perf_counter() - t0}
    if R_HERE:
        t0 = time.perf_counter()
        dlnm.run_in_study(run)
        took["dlnm"] = time.perf_counter() - t0
    print("runtime (s):", {k: round(v, 1) for k, v in took.items()})
    assert all(v < 300 for v in took.values()), took
