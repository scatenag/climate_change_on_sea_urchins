"""M1.9, the engine: the analyses of the pipeline run by `ccsu-run-study` on a study's own dataset (study_frames.py), each with
its panel on the results page (panels/). Livorno's pipeline is untouched (the golden master says so); here: the frames the
analyses receive, the contract of a runner (files, tests, failure, not applicable), and the panels read from the files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from climate_change_on_sea_urchins import analyses, dataset_builder, panels, run_study, stationarity, step_run, study_frames
from climate_change_on_sea_urchins.panels import data as data_panel, heatwaves as heat_panel, stationarity as stat_panel
from climate_change_on_sea_urchins.study_spec import ImputationSpec
from test_run_study import CLOCK, _sst, _write_inputs, _write_study  # noqa: F401


@pytest.fixture
def study(tmp_path):
    spec = _write_study(tmp_path / "study")
    _write_inputs(tmp_path / "inputs")
    return spec, tmp_path / "inputs", tmp_path / "out"


def _run(study):
    spec, inputs, out = study
    assert run_study.run_study(spec, inputs, out, now=CLOCK) == 0, json.loads((out / "progress.json").read_text())["error"]
    return out


def _states(out):
    return {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}


# --- the frames ------------------------------------------------------------------------------------------------------

def _daily(**kw):
    sst = _sst(**kw)
    sst["Datetime"] = pd.to_datetime(sst["Datetime"])
    return sst


def _dataset(imputation=None, variables=None):
    sst = _daily()
    months = pd.date_range("2003-06-01", "2008-06-01", freq="MS")
    rng = np.random.default_rng(3)
    resp = pd.DataFrame({"Datetime": months, "value": rng.normal(10, 1, len(months)), "ci_upper": np.nan, "ci_lower": np.nan, "n": 2})
    resp = resp[rng.random(len(months)) > 0.4].reset_index(drop=True)
    return dataset_builder.build_dataset(sst=sst, response=resp, imputation=imputation, baseline=(2003, 2004), variables=variables), sst


def test_the_frames_have_the_columns_of_the_pipeline_and_real_months_only_in_real():
    ds, sst = _dataset(imputation=ImputationSpec(method="centered_rolling_mean", window_months=12, min_periods=3, passes=1))
    assert (ds.monthly["response_imputed"] & ds.monthly["response"].notna()).any()      # filled months exist: real must leave them out
    f = study_frames.frames_from_dataset(ds, sst)
    for col in ("Datetime", "Temperature", "response", "response_imputed", *study_frames.MHW_METRICS):
        assert col in f.full.columns, col
    assert len(f.full) == len(ds.monthly)
    assert not f.real["response_imputed"].any() and f.real["response"].notna().all()
    assert len(f.real) == int((~ds.monthly["response_imputed"]).sum())
    assert f.variables == ("Temperature",)


def test_without_a_declared_imputation_a_month_without_a_measurement_stays_empty_in_full():
    ds, sst = _dataset(imputation=None)
    f = study_frames.frames_from_dataset(ds, sst)
    assert f.full.loc[f.full["response_imputed"], "response"].isna().all()


def test_the_heatwave_metrics_of_a_month_the_dataset_left_out_stay_missing_not_zero():
    sst = _daily(end="2008-12-15")                    # December 2008 is incomplete: no monthly temperature, no metrics
    resp = pd.DataFrame({"Datetime": pd.date_range("2004-01-01", "2008-12-01", freq="MS"), "value": 1.0, "ci_upper": np.nan,
                         "ci_lower": np.nan, "n": 1})
    ds = dataset_builder.build_dataset(sst=sst, response=resp, imputation=None, baseline=(2003, 2004))
    f = study_frames.frames_from_dataset(ds, sst)
    dec = f.full[f.full["Datetime"] == "2008-12-01"].iloc[0]
    assert np.isnan(dec["Temperature"]) and all(np.isnan(dec[m]) for m in study_frames.MHW_METRICS)


def test_a_variable_no_analysis_reads_is_not_among_the_variables_of_the_frames():
    months = pd.date_range("2003-01-01", "2008-12-01", freq="MS")
    t010 = pd.DataFrame({"Datetime": months, "Temperature_0_10m": 15.0})
    ds, sst = _dataset(variables={"temperature_monthly": t010})
    f = study_frames.frames_from_dataset(ds, sst)
    assert "Temperature_0_10m" in f.full.columns and "Temperature_0_10m" not in f.variables


# --- an analysis of the engine, end to end ------------------------------------------------------------------------------

def _longest_block(dates: pd.Series, values: pd.Series) -> pd.Series:
    """An independent longest run of consecutive months with a value (for the checks): blocks of a running month number."""
    m = pd.DatetimeIndex(dates)
    ok = values.notna().to_numpy()
    num = (m.year * 12 + m.month).to_numpy()
    block = np.cumsum(~ok | np.r_[True, np.diff(num) != 1])
    sizes = pd.Series(block[ok]).value_counts()
    if sizes.empty:
        return values.iloc[0:0]
    best = min(b for b, n in sizes.items() if n == sizes.max())          # the earliest of the longest
    return values[(block == best) & ok]


def _written(out):
    monthly = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    mhw = pd.read_csv(out / "dataset" / "mhw_monthly.csv", parse_dates=["Datetime"])
    return monthly.merge(mhw[["Datetime", *study_frames.MHW_METRICS]], on="Datetime", how="left")


def test_stationarity_runs_on_the_longest_run_of_consecutive_months_with_the_values_of_the_function(tmp_path):
    spec = _write_study(tmp_path / "study")
    _write_inputs(tmp_path / "inputs", missing=0.0)          # every month measured: the response is long enough to be tested
    out = _run((spec, tmp_path / "inputs", tmp_path / "out"))
    got = {r["variable"]: r for r in json.loads((out / "stationarity_results.json").read_text())}
    full = _written(out)
    real = full["response"].where(~full["response_imputed"])
    for col, name in [("Temperature", "Temperature"), ("response", "Fertility"), ("mhw_peak_intensity", "mhw_peak_intensity")]:
        values = _longest_block(full["Datetime"], real if col == "response" else full[col])
        assert len(values) >= stationarity.MIN_CONTIGUOUS_MONTHS, col
        expected = stationarity.test_series(values, name)
        assert {k: v for k, v in got[name].items() if k not in ("first", "last")} == pytest.approx(expected), name
        dates = full.loc[values.index, "Datetime"]
        assert (got[name]["first"], got[name]["last"]) == (f"{dates.min():%Y-%m}", f"{dates.max():%Y-%m}")
    state = _states(out)["stationarity"]
    assert state["status"] == "runs" and state["files"] == ["stationarity_results.json"]
    assert state["tests"] == sum((1 if r["kpss_p"] is None else 2) for r in got.values() if "error" not in r)
    assert json.loads((out / "run.json").read_text())["analyses_tests"]["stationarity"] == state["tests"]


def test_a_response_with_gaps_is_never_tested_on_months_far_apart(tmp_path):
    spec = _write_study(tmp_path / "study")
    _write_inputs(tmp_path / "inputs", missing=0.12)        # most months measured, a few gaps
    out = _run((spec, tmp_path / "inputs", tmp_path / "out"))
    got = {r["variable"]: r for r in json.loads((out / "stationarity_results.json").read_text())}
    full = _written(out)
    longest = len(_longest_block(full["Datetime"], full["response"].where(~full["response_imputed"])))
    assert longest < stationarity.MIN_CONTIGUOUS_MONTHS < int((~full["response_imputed"]).sum())   # enough months, not in a row
    assert got["Fertility"]["error"] == f"fewer than {stationarity.MIN_CONTIGUOUS_MONTHS} consecutive months"
    assert got["Fertility"]["n"] == longest
    assert any(n.startswith(f"the response: its longest run of consecutive months with a value is {longest},")
               for n in _states(out)["stationarity"]["notes"])


def test_a_failing_analysis_is_written_as_failed_with_its_error_and_its_files_removed_and_the_others_still_run(study, monkeypatch):
    def boom(run):
        (run.out / "stationarity_results.json").write_text("half")
        raise RuntimeError("something broke")
    monkeypatch.setitem(run_study.RUNNERS, "stationarity", boom)
    out = _run(study)
    s = _states(out)
    assert s["stationarity"]["status"] == "failed" and s["stationarity"]["reasons"] == ["RuntimeError: something broke"]
    assert not (out / "stationarity_results.json").exists()
    assert s["ccf_sst_anomaly"]["status"] == "runs" and (out / "ccf.csv").is_file()


def test_an_analysis_the_data_cannot_carry_is_off_with_its_reason_and_writes_nothing(study, monkeypatch):
    def refuse(run):
        raise study_frames.AnalysisNotApplicable("it needs 3 years, the study has 2")
    monkeypatch.setitem(run_study.RUNNERS, "stationarity", refuse)
    out = _run(study)
    assert _states(out)["stationarity"] == {**_states(out)["stationarity"], "status": "not_applicable",
                                             "reasons": ["it needs 3 years, the study has 2"]}
    assert not (out / "stationarity_results.json").exists()


def test_a_file_the_registry_does_not_list_makes_the_analysis_fail(study, monkeypatch):
    def stray(run):
        (run.out / "stray.csv").write_text("x")
        return study_frames.AnalysisOutcome(files=["stray.csv"])
    monkeypatch.setitem(run_study.RUNNERS, "stationarity", stray)
    out = _run(study)
    assert _states(out)["stationarity"]["status"] == "failed" and "stray.csv" in _states(out)["stationarity"]["reasons"][0]
    assert not (out / "stray.csv").exists()


def test_the_files_of_an_earlier_run_do_not_survive_a_run_where_the_analysis_is_off(study, monkeypatch):
    out = _run(study)
    assert (out / "stationarity_results.json").is_file()
    monkeypatch.delitem(run_study.RUNNERS, "stationarity")       # this version does not run it: the old file must not be shown
    _run(study)
    assert not (out / "stationarity_results.json").exists()
    assert _states(out)["stationarity"]["status"] == "pending"                  # in the registry, no runner: not "ran"


def test_the_page_and_the_command_name_the_analysis_steps_the_same_way():
    assert step_run.ANALYSIS_STEP == run_study.ANALYSIS_STEP
    assert step_run.step_words("analysis:stationarity") == analyses.get("stationarity").label
    assert step_run.step_words("correlate") == step_run.STEP_NAMES["correlate"]


# --- the panels ---------------------------------------------------------------------------------------------------------

def test_every_analysis_the_command_runs_has_a_panel_in_a_known_section():
    for analysis_id in [*run_study.RUNNERS, *panels.DATA_PANELS]:
        module = panels.panel(analysis_id)
        assert module is not None, analysis_id
        assert module.SECTION in panels.SECTIONS and callable(module.render)
    assert panels.panel("not_an_analysis") is None


def test_the_sections_follow_the_states_and_skip_what_has_no_panel():
    states = [{"id": "stationarity", "status": "runs"}, {"id": "timeseries", "status": "pending"}, {"id": "no_such_analysis", "status": "runs"}]
    grouped = panels.by_section(states)
    assert grouped["Stationarity"] == [states[0]] and sum(len(v) for v in grouped.values()) == 1
    assert not any(panels.by_section([{"id": "stationarity", "status": "pending"}]).values())     # possible, not run: no panel


def test_the_stationarity_sentence_comes_from_the_values():
    results = [{"variable": "A", "n": 50, "adf_p": 0.01, "kpss_p": 0.1, "conclusion": "stationary"},
               {"variable": "B", "n": 50, "adf_p": 0.5, "kpss_p": 0.01, "conclusion": "non-stationary"},
               {"variable": "C", "n": 3, "error": "insufficient data"}]
    assert stat_panel.summary(results) == "Of 2 series tested: 1 stationary (A); 1 non-stationary (B)."
    assert stat_panel.table(results)["verdict"].tolist() == ["stationary", "non-stationary", "not tested: insufficient data"]
    assert pd.isna(stat_panel.table(results)["ADF p"].iloc[2])                   # no p, the reason is in the verdict
    assert stat_panel.summary(results[2:]) == "No series had enough values to be tested."


def test_the_heatwave_sentence_and_the_days_per_year_come_from_the_events():
    ev = pd.DataFrame({"start_date": pd.to_datetime(["2010-07-01", "2010-08-10", "2012-06-01"]),
                       "peak_date": pd.to_datetime(["2010-07-03", "2010-08-12", "2012-06-05"]),
                       "duration_days": [5, 12, 30], "intensity_max": [1.5, 2.5, 2.0],
                       "category": ["Moderate", "Strong", "Moderate"], "year": [2010, 2010, 2012]})
    t = heat_panel.days_by_year_and_category(ev)
    assert t.loc[2010, "Moderate"] == 5 and t.loc[2010, "Strong"] == 12 and t.loc[2012, "Moderate"] == 30 and t.loc[2012, "Strong"] == 0
    text = heat_panel.summary(ev, [2003, 2012])
    assert text.startswith("3 marine heatwaves against the climatology of 2003–2012, 47 days in all.")
    assert "2.5 °C above the threshold on 12 Aug 2010 (Strong)" in text and "lasted 30 days from 01 Jun 2012" in text
    assert heat_panel.summary(ev.iloc[0:0], [1991, 2020]).startswith("No marine heatwave")


def test_the_response_chart_shows_filled_months_apart_from_measured_ones():
    m = pd.DataFrame({"Datetime": pd.date_range("2020-01-01", periods=4, freq="MS"), "response": [1.0, 2.0, 3.0, np.nan],
                      "response_imputed": [False, True, False, True], "response_ci_upper": np.nan, "response_ci_lower": np.nan})
    fig = data_panel.response_figure(m, "Fertility", "%")
    line, measured, filled = fig.data
    assert list(measured.y) == [1.0, 3.0] and list(filled.y) == [2.0]
    assert np.isnan(line.y[1]) and np.isnan(line.y[3]) and not line.connectgaps        # a month not measured breaks the line
    assert len(data_panel.response_figure(m[~m["response_imputed"]], "F", "%").data) == 2


def test_the_panels_render_from_the_files_of_a_real_run(study):
    from streamlit.testing.v1 import AppTest
    out = _run(study)
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    # only the sections with something to show (before/after is there to say why it is off: this study has no split date; the
    # heatwave and events analyses and the DLNM are off for this short study, and said there; the forecast is not asked for,
    # and said there)
    grouped = panels.by_section(json.loads((out / "analyses.json").read_text())["analyses"])
    assert at.radio[0].options == [s for s in panels.SECTIONS if s in ("Data", "Marine heatwaves") or grouped[s]]
    assert {"Time series", "Heatwaves and response", "Before / after", "Correlations", "Stationarity", "Regime shift",
            "Forecast"} <= set(at.radio[0].options)
    assert [m.label for m in at.metric][:2] == ["Months with a measurement", "Period of the response"]
    at.radio[0].set_value("Stationarity").run()
    shown = " ".join(str(m.value) for m in at.markdown)
    results = json.loads((out / "stationarity_results.json").read_text())
    assert stat_panel.summary(results) in shown
    at.radio[0].set_value("Marine heatwaves").run()
    assert not at.exception


# --- the shared rules of the engine (ADR-0025) ----------------------------------------------------------------------------

def test_the_adverse_sign_follows_the_declared_direction_and_refuses_anything_else():
    assert study_frames.adverse_sign("decrease") == -1 and study_frames.adverse_sign("increase") == 1
    with pytest.raises(ValueError):
        study_frames.adverse_sign("lower")


def test_the_longest_contiguous_run_needs_every_column_and_consecutive_months():
    dates = list(pd.date_range("2020-01-01", periods=6, freq="MS")) + list(pd.date_range("2021-01-01", periods=8, freq="MS"))
    a = [1.0] * 14
    b = [1.0, 1, np.nan, 1, 1, 1] + [1.0] * 3 + [np.nan] + [1.0] * 4
    frame = pd.DataFrame({"Datetime": dates, "a": a, "b": b})
    run = study_frames.longest_contiguous_run(frame, ["a", "b"])
    assert run["Datetime"].dt.strftime("%Y-%m").tolist() == ["2021-05", "2021-06", "2021-07", "2021-08"]
    # three months at the end of 2020 and three at the start of 2021 are not one run: a gap of six months is between them
    two = pd.DataFrame({"Datetime": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-08-01", "2020-09-01", "2020-10-01"]), "a": 1.0})
    assert len(study_frames.longest_contiguous_run(two, ["a"])) == 3
    assert study_frames.longest_contiguous_run(frame.assign(a=np.nan), ["a"]).empty
    # the earliest of two runs as long
    tie = pd.DataFrame({"Datetime": pd.date_range("2020-01-01", periods=5, freq="MS"), "a": [1.0, 1, np.nan, 1, 1]})
    assert study_frames.longest_contiguous_run(tie, ["a"])["Datetime"].dt.month.tolist() == [1, 2]


def test_the_annual_table_has_every_complete_year_with_zero_for_a_quiet_one_and_no_partial_year():
    sst = _daily(start="2003-01-01", end="2008-06-30")        # 2003-2007 complete, 2008 partial
    annual = pd.DataFrame({"year": [2005], "event_count": [2], "total_mhw_days": [20], "mean_duration": [10.0],
                           "max_intensity": [1.5], "mean_intensity": [1.0], "cum_intensity_sum": [25.0],
                           "sst_days": [365], "days_in_year": [365]})
    t = study_frames.complete_years(annual, sst)
    assert t["year"].tolist() == [2003, 2004, 2005, 2006, 2007]
    assert t["event_count"].tolist() == [0, 0, 2, 0, 0] and t["total_mhw_days"].tolist() == [0, 0, 20, 0, 0]
    assert t.loc[t["year"] == 2003, "max_intensity"].isna().all()          # no event: no intensity, not 0
    assert "sst_days" not in t.columns


def test_a_quiet_year_between_two_eventful_ones_has_no_intensity_even_from_the_pipelines_annual_table():
    from climate_change_on_sea_urchins import mhw_detection
    ev = [{"event_id": i, "start_date": pd.Timestamp(f"{y}-07-01"), "end_date": pd.Timestamp(f"{y}-07-10"),
           "peak_date": pd.Timestamp(f"{y}-07-05"), "duration_days": 10, "intensity_max": 2.0, "intensity_mean": 1.0,
           "intensity_cumulative": 10.0, "intensity_norm_max": 1.5, "category": "Moderate", "year": y, "start_month": 7}
          for i, y in enumerate([2005, 2007], start=1)]
    annual = mhw_detection.to_annual(ev)
    assert annual.loc[annual["year"] == 2006, "max_intensity"].iloc[0] == 0      # the premise: the pipeline writes 0 there
    t = study_frames.complete_years(annual, _daily(start="2003-01-01", end="2008-12-31"))
    quiet = t[t["event_count"] == 0]
    assert quiet["year"].tolist() == [2003, 2004, 2006, 2008]
    assert quiet[["mean_duration", "max_intensity", "mean_intensity"]].isna().all().all()
    assert (quiet["total_mhw_days"] == 0).all()


def test_a_year_with_days_without_a_temperature_is_not_complete():
    sst = _daily(start="2003-01-01", end="2005-12-31")
    sst.loc[sst["Datetime"] >= "2005-12-01", "Temperature"] = np.nan
    t = study_frames.complete_years(pd.DataFrame({"year": [2004], "event_count": [1], "total_mhw_days": [5], "cum_intensity_sum": [3.0]}), sst)
    assert t["year"].tolist() == [2003, 2004]


def test_the_minimum_detectable_r_is_fishers():
    assert study_frames.min_detectable_r(3) is None
    assert study_frames.min_detectable_r(30) == pytest.approx(np.tanh(2.8016 / np.sqrt(27)), abs=1e-3)
    assert study_frames.min_detectable_r(100) < study_frames.min_detectable_r(30)


def test_the_seed_is_declared_in_the_study_with_a_default_of_zero(study):
    from climate_change_on_sea_urchins.study_spec import load_study
    spec_path = study[0]
    assert load_study(spec_path).analysis.seed == 0


def test_the_dataset_keeps_the_daily_temperature_with_its_climatology_threshold_and_event_days():
    ds, sst = _dataset()
    d = ds.daily
    assert list(d.columns) == ["Datetime", "Temperature", "climatology", "threshold", "in_event"]
    assert (d["Temperature"].to_numpy() == sst["Temperature"].to_numpy()).all()
    assert (d["threshold"] >= d["climatology"]).all()
    assert int(d["in_event"].sum()) == int(ds.mhw_events["duration_days"].sum()) if not ds.mhw_events.empty else not d["in_event"].any()


def test_the_daily_chart_fills_only_the_heatwave_days():
    d = pd.DataFrame({"Datetime": pd.date_range("2020-07-01", periods=4), "Temperature": [25.0, 27.0, 28.0, 26.0],
                      "climatology": 24.0, "threshold": 26.5, "in_event": [False, True, True, False]})
    fig = heat_panel.daily_figure(d)
    top = next(t for t in fig.data if t.name == "heatwave")
    assert list(top.y) == [26.5, 27.0, 28.0, 26.5] and top.fill == "tonexty"
    assert [t.name for t in fig.data].index("threshold (90th percentile)") == [t.name for t in fig.data].index("heatwave") - 1


def test_events_per_year_and_the_provenance_come_from_the_files():
    annual = pd.DataFrame({"year": [2010, 2011, 2012], "event_count": [2, 0, 1], "max_intensity": [2.0, np.nan, 1.5], "x": 0})
    got = heat_panel.per_year(annual).to_dict("list")
    assert got["year"] == [2010, 2011, 2012] and got["events"] == [2, 0, 1] and got["max_intensity"][0] == 2.0 and np.isnan(got["max_intensity"][1])
    m = {"catalog_id": "sst_daily", "dataset": {"id": "ds-x", "version": "202511", "variable": "thetao", "depth_m": [0, 1.5]},
         "period": {"obtained": {"start": "2003-01-01", "end": "2026-10-31"}}}
    t = data_panel.provenance({"download_manifest": m, "variable_manifests": {"ph_monthly": None}})
    assert t.to_dict("records") == [{"series": "sst_daily", "dataset (Copernicus Marine)": "ds-x", "version": "202511",
                                     "variable": "thetao", "depth (m)": "0–1.5", "from": "2003-01-01", "to": "2026-10-31"}]
    assert data_panel.provenance({"download_manifest": None}).empty


def test_a_path_of_the_session_folder_in_the_error_of_an_analysis_is_not_shown(tmp_path):
    states = [{"id": "x", "reasons": [f"FileNotFoundError: {tmp_path}/run/x.csv"]}, {"id": "y", "reasons": []}]
    shown = step_run.hide_session_paths(states, tmp_path)
    assert shown[0]["reasons"] == ["FileNotFoundError: <session folder>/run/x.csv"] and shown[1]["reasons"] == []
    assert str(tmp_path) in states[0]["reasons"][0]                              # the file's states are not changed


def test_the_data_panel_counts_the_same_variables_as_the_analyses():
    m = pd.DataFrame({"Datetime": [pd.Timestamp("2020-01-01")], "Temperature": [1.0], "Temperature_0_10m": [1.0], "pH": [8.0],
                      "response": [1.0], "response_imputed": [False], "response_ci_upper": [np.nan]})
    assert data_panel.variables_of(m) == ["Temperature", "pH"]
