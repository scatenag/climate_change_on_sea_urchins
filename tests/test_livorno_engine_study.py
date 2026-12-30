"""The Livorno case as a study of the generic engine (M1.9, L0): `examples/livorno_paracentrotus/study_engine.yaml` (format 2)
and `scripts/prepare_livorno_engine_inputs.py`, which makes its inputs from a data folder of the repository.

On the frozen fixture (tests/fixtures/paper_mpb_2026/data, ADR-0004) `ccsu-run-study` runs the study in a temporary folder, and
`analyses.json` says which analyses run and why the others do not: the copper speciation (no `assay_water`, not declared until
the co-authors answer), the forecast (not declared) and the DLNM (R is switched off here, so the result does not depend on the
machine: the CI has no R). The parts that need a continuous response are off with their reason: the longest run of measured
consecutive months of the case is 10.

Nothing here touches the case's pipeline, data/, results/ or the golden master: the inputs and the results go into a temporary
folder.
"""
import importlib.util
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from climate_change_on_sea_urchins import (analyses, catalog, changepoint, common, mhw_lag_annual, mhw_lag_extra,
                                      mhw_robustness, run_study, thermal_legacy)
from climate_change_on_sea_urchins.study_spec import load_study

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "paper_mpb_2026" / "data"
CASE = ROOT / "examples" / "livorno_paracentrotus"
STUDY = CASE / "study_engine.yaml"
_spec = importlib.util.spec_from_file_location("prepare_livorno_engine_inputs", ROOT / "scripts" / "prepare_livorno_engine_inputs.py")
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)

RUNS = {"ccf_sst_anomaly", "timeseries", "period_split", "correlations", "stationarity", "mhw_analysis", "mhw_lag_extra",
        "mhw_robustness", "thermal_legacy", "regime_shift", "changepoint", "negative_control", "mhw_lag_annual",
        "mhw_annual_changepoint"}
NOT_APPLICABLE = {
    "cu_speciation": ["the study does not declare in which water the assays were run (assay_water): the pH of the site is the pH "
                      "of the assays only in natural seawater of the site"],
    "forecast": [analyses.DECLARED_REASON.format("forecast")],
    "dlnm": [analyses.R_REASON],
}
LONGEST_RUN = 10        # measured consecutive months of the response in the fixture (2010-09 -> 2011-06)


@pytest.fixture(scope="module")
def engine_run(tmp_path_factory):
    """The inputs made by the script from the fixture, and `ccsu-run-study` on the study, both in a temporary folder."""
    base = tmp_path_factory.mktemp("livorno_engine")
    prepare.prepare(FIXTURE, base / "inputs")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(run_study, "_r_available", lambda: False)
        code = run_study.main([str(STUDY), "--inputs", str(base / "inputs"), "--out", str(base / "out")])
    return code, base / "inputs", base / "out"


def _states(out):
    return {a["id"]: a for a in json.loads((out / "analyses.json").read_text())["analyses"]}


# --- the study ------------------------------------------------------------------------------------------------------

def test_the_study_declares_what_the_pipeline_does_and_leaves_out_what_waits_for_a_decision():
    engine, case = load_study(STUDY), load_study(CASE / "study.yaml")
    assert engine.format_version == 2 and case.format_version == 1
    # its own id: the command's default output folder (results/<id>) is never the folder of the case's pipeline
    assert engine.id != case.id
    assert (engine.mhw_climatology.baseline_start_year, engine.mhw_climatology.baseline_end_year) == (2003, 2012)
    assert engine.mhw_climatology == case.mhw_climatology
    assert engine.sites == case.sites
    r, c = engine.responses[0], case.responses[0]
    for field in ("id", "label", "nature", "adverse_direction", "unit", "split_date", "aggregation", "imputation", "contaminant"):
        assert getattr(r, field) == getattr(c, field), field
    assert r.assay_water is None                           # until the co-authors answer
    assert engine.analysis.forecast is None                # the case's forecast is not reproduced by the engine
    assert engine.analysis.max_lag_months == case.analysis.max_lag_months == common.TAU_MAX
    listed = [e.catalog_id for e in engine.environment]
    assert len(listed) == len(set(listed)) and set(listed) == {"sst_daily", *catalog.monthly_ids()}


def test_the_parameters_declared_are_the_constants_of_the_pipeline():
    """The parameters the pipeline keeps as module constants or defaults; the literals inside its functions (warm season, cross
    mapping embedding, permutation repeats, ARDL lags, the trims of the negative control, the pre-smoothing) are read, not tested."""
    a = load_study(STUDY).analysis
    assert a.thermal_dose.threshold.value_degC == thermal_legacy.THRESHOLD_C
    assert a.thermal_dose.windows_months == thermal_legacy.DOSE_WINDOWS_MONTHS
    assert [thermal_legacy.THRESHOLD_C + o for o in a.thermal_dose.sensitivity_offsets_degC] == thermal_legacy.THRESHOLD_SENSITIVITY_C
    assert (a.breaks.bootstrap, a.seed) == (changepoint.DEFAULT_B, changepoint.DEFAULT_SEED)
    assert (a.sea.bootstrap, -a.sea.lags_before_months) == (mhw_lag_extra.N_BOOT, mhw_lag_extra.LAG_MIN)
    assert tuple(a.annual.years) == (mhw_lag_annual.YEAR_MIN, mhw_lag_annual.YEAR_MAX)
    assert list(range(a.annual.max_lag_years + 1)) == mhw_lag_annual.LAGS
    assert a.mhw_lags.wavelet_surrogates == inspect.signature(mhw_robustness.run_wavelet_coherence).parameters["n_surrogates"].default


# --- the script -----------------------------------------------------------------------------------------------------

def test_the_script_copies_the_values_unchanged_into_the_folder_it_is_given(tmp_path):
    # the trials shuffled: the order of ties (by date, then ID) must come from the script, not from the file
    data = tmp_path / "data"
    data.mkdir()
    for name in ("sst_daily.csv", "env_copernicus.csv"):
        (data / name).write_bytes((FIXTURE / name).read_bytes())
    pd.read_csv(FIXTURE / "ec50_raw.csv").sample(frac=1, random_state=0).to_csv(data / "ec50_raw.csv", index=False)
    written = prepare.prepare(data, tmp_path / "inputs")
    names = {p.name for p in written}
    assert names == {"ec50_trials.csv", "sst_daily.csv", *(f"{i}.csv" for i in catalog.monthly_ids())}
    assert {p.name for p in (tmp_path / "inputs").iterdir()} == names
    raw = pd.read_csv(FIXTURE / "ec50_raw.csv", parse_dates=["Datetime"])
    trials = pd.read_csv(tmp_path / "inputs" / "ec50_trials.csv", parse_dates=["Datetime"])
    assert len(trials) == len(raw)
    expected = raw.sort_values(["Datetime", "ID"]).reset_index(drop=True)[list(trials.columns)]
    pd.testing.assert_frame_equal(trials, expected)                    # the order of ties: by date, then ID
    assert trials.duplicated("Datetime").any()                         # the fixture has ties to order
    sst = pd.read_csv(tmp_path / "inputs" / "sst_daily.csv")
    assert sst["Temperature"].equals(pd.read_csv(FIXTURE / "sst_daily.csv")["Temperature"])
    env = pd.read_csv(FIXTURE / "env_copernicus.csv")
    for i in catalog.monthly_ids():
        series = pd.read_csv(tmp_path / "inputs" / f"{i}.csv")
        assert list(series.columns) == ["Datetime", catalog.get(i).column]
        assert series["Datetime"].equals(env["Datetime"])
        assert series[catalog.get(i).column].equals(env[prepare.SOURCE_COLUMNS[i]]), i


def test_the_script_refuses_to_write_into_the_data_folder_or_over_another_folder(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("ec50_raw.csv", "sst_daily.csv", "env_copernicus.csv"):
        (data / name).write_bytes((FIXTURE / name).read_bytes())
    before = sorted(p.name for p in data.rglob("*"))
    for out in (data, data / "inputs"):
        with pytest.raises(ValueError, match="data folder"):
            prepare.prepare(data, out)
        assert prepare.main(["--data", str(data), "--out", str(out)]) == 1
    assert sorted(p.name for p in data.rglob("*")) == before
    # another data folder (data/ from the fixture, or the reverse): not empty, refused, nothing overwritten
    other = tmp_path / "other"
    other.mkdir()
    (other / "sst_daily.csv").write_text("kept")
    with pytest.raises(ValueError, match="not empty"):
        prepare.prepare(data, other)
    assert [p.name for p in other.iterdir()] == ["sst_daily.csv"] and (other / "sst_daily.csv").read_text() == "kept"


# --- the run --------------------------------------------------------------------------------------------------------

def test_the_command_runs_the_study_and_says_why_three_analyses_are_off(engine_run):
    code, _, out = engine_run
    assert code == 0, json.loads((out / "progress.json").read_text())["error"]
    states = _states(out)
    assert {i for i, s in states.items() if s["status"] == "runs"} == RUNS
    assert {i: s["reasons"] for i, s in states.items() if s["status"] != "runs"} == NOT_APPLICABLE
    assert {s["status"] for s in states.values() if s["status"] != "runs"} == {"not_applicable"}
    assert all(states[i]["reasons"] == [] and states[i]["files"] for i in RUNS - {"ccf_sst_anomaly"})
    written = {p.name for p in out.iterdir() if p.is_file()}
    assert not written & {f for i in NOT_APPLICABLE for f in states[i]["outputs"]}


def test_every_variable_the_study_lists_reaches_the_dataset_and_the_analyses(engine_run):
    _, inputs, out = engine_run
    monthly = pd.read_csv(out / "dataset" / "monthly.csv")
    run = json.loads((out / "run.json").read_text())
    tested = {r["variable"] for r in json.loads((out / "stationarity_results.json").read_text())}
    for i in catalog.monthly_ids():
        column = catalog.get(i).column
        assert monthly[column].notna().any(), column
        assert f"{i}.csv" in run["inputs"], i
    # the monthly variables the analyses read (the 0-10 m temperature stays in the dataset only: ADR-0022)
    assert {"CO2", "O2", "pH", "Salinity", "Temperature"} <= tested
    assert catalog.get("temperature_monthly").column not in tested


def test_the_parts_that_need_a_continuous_response_are_off_with_the_reason(engine_run):
    _, _, out = engine_run
    states = _states(out)
    longest = f"is {LONGEST_RUN}"
    assert any("the response" in n and longest in n and "not tested" in n for n in states["stationarity"]["notes"])
    assert any("early-warning" in n and longest in n for n in states["regime_shift"]["notes"])
    mhw = json.loads((out / "mhw_analysis_summary.json").read_text())
    for part in (mhw["granger"]["variables"]["response"], mhw["ardl"]):
        assert part["status"] == "not_performed" and part["months"] == LONGEST_RUN and f"{LONGEST_RUN} months" in part["reason"]
    arms = json.loads((out / "mhw_robustness_summary.json").read_text())["arms"]
    for arm in ("ccm", "wavelet"):
        assert arms[arm]["status"] == "not_applicable" and f"is {LONGEST_RUN} months" in arms[arm]["reason"], arm
