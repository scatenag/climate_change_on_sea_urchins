"""The minor defects of the generic app (the owner's request of 30/12: "correggi anche i problemi minori"): the label of the test
series, the depth of a surface variable, readable tables, one rule for the split date of both demos and the date shown in the
advanced options, one wording for the way to the forecast, the pass mark of step 3 at the run's α, the declared count in the
limits, a quiet Granger test, finite numbers in a study, the words of the sea-urchin card, the glossary's labels, and the console
entry point of the dashboard. Through streamlit.testing from app.py where a page is read, with the isolation of the demos' tests
(no download, no Copernicus)."""
from __future__ import annotations

import ast
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from climate_change_on_sea_urchins import (catalog, demo, demo_real, download, glossary, known_truth, landing, panels, run_study,
                                           step_advanced, step_response, step_run, step_site, study_spec)
from climate_change_on_sea_urchins.panels import data as data_panel, heatwaves as heatwaves_panel, theme
from climate_change_on_sea_urchins.study_spec import StudySpec, StudySpecError, load_study
from test_demo import _demo_from_landing, _isolated  # noqa: F401  (autouse: no download, no Copernicus, no credentials)
from test_demo_real import _real_from_landing
from test_step_advanced import _set, _test_branch, _w
from test_step_response import _ctx, _shown

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
LIVORNO = ROOT / "examples" / "livorno_paracentrotus" / "study.yaml"
SPLIT = ("response", "split_date")
DEMOS = (("synthetic", demo), ("real", demo_real))


def _inputs(tmp_path, module) -> tuple[Path, tuple[int, int]]:
    """The environment of a demo written as step 1 writes it, and its baseline."""
    inputs = tmp_path / f"{module.__name__.rsplit('.', 1)[-1]}-in"
    for r in module.environment().values():
        download.write_result(r, inputs)
    return inputs, (demo.BASELINE if module is demo else tuple(demo_real.provenance()["baseline"]))


def _study(tmp_path, module, *, lag=3, truth_given=True) -> tuple[Path, dict]:
    """A test series on a demo's environment, marked as step 2 marks it."""
    inputs, baseline = _inputs(tmp_path, module)
    folder = tmp_path / f"study-{lag}"
    truth = known_truth.make_study(inputs / "sst_daily.csv", folder, seed=1, lat=40.0, lon=5.0, baseline=baseline, lag=lag,
                                   variables=tuple(catalog.monthly_ids()) if module is demo_real else demo.MONTHLY_IDS)
    if module is demo:
        demo.mark_study(folder / "study.yaml", demo.DEMO_SEED, truth if truth_given else None)
    else:
        demo_real.mark_study(folder / "study.yaml", truth if truth_given else None)
    return folder, truth


def _run_only(monkeypatch, folder, out, keep=()):
    """ccsu-run-study with only the analyses of `keep` (the lagged correlation and the dataset always)."""
    for name in [n for n in run_study.RUNNERS if n not in keep]:
        monkeypatch.delitem(run_study.RUNNERS, name)
    assert run_study.run_study(folder / "study.yaml", folder, out) == 0
    return out


# --- 1. the label of the test series ----------------------------------------------------------------------------------

def test_the_test_series_is_labelled_a_test_response_that_is_synthetic_in_both_demos(tmp_path):
    assert known_truth.LABEL == "Test response (synthetic)"
    for name, module in DEMOS:
        folder, _ = _study(tmp_path / name, module)
        label = load_study(folder / "study.yaml").responses[0].label
        assert label == known_truth.LABEL, (name, label)


def test_no_code_of_the_app_types_the_old_label():
    said = [p.name for p in PKG.rglob("*.py") if "Synthetic response" in p.read_text()]
    assert not said, said


# --- 2. the depth of a surface variable -------------------------------------------------------------------------------

def _provenance_of(manifests: dict) -> pd.DataFrame:
    run = {"download_manifest": manifests["sst_daily"], "variable_manifests": {k: v for k, v in manifests.items() if k != "sst_daily"}}
    return data_panel.provenance(run).set_index("series")


def test_the_source_table_says_a_surface_value_for_the_co2_and_the_depth_for_the_others():
    table = _provenance_of({i: r.manifest for i, r in demo_real.environment().items()})
    assert table.at["co2_monthly", "depth (m)"] == data_panel.SURFACE_DEPTH == "surface (no depth axis)"
    assert table.at["ph_monthly", "depth (m)"] == "0–10"
    assert table.at["sst_daily", "depth (m)"] == "0–5"


def test_the_surface_comes_from_the_catalogue_and_the_download_still_asks_for_the_same_depths():
    co2 = catalog.get("co2_monthly")
    assert (co2.depth_min_m, co2.depth_max_m) == (0.0, 10.0)            # what the download sends, unchanged
    assert [s.depth_axis for s in catalog.sources(co2)] == [False, False]
    assert all(s.depth_axis for i in ("ph_monthly", "salinity_monthly", "o2_monthly", "temperature_monthly")
               for s in catalog.sources(catalog.get(i)))
    # the global source of the CO2 asks for no depth at all: also a surface value
    glob = catalog.sources(co2)[1]
    manifest = {"catalog_id": "co2_monthly", "dataset": {"id": glob.dataset_multiyear, "depth_m": [None, None]},
                "product": {"id": glob.product, "resolution": glob.resolution}, "period": {"obtained": {}}}
    assert data_panel.provenance({"download_manifest": manifest}).at[0, "depth (m)"] == data_panel.SURFACE_DEPTH


# --- 3. readable tables -----------------------------------------------------------------------------------------------

def test_the_notes_of_the_stationarity_name_the_heatwave_metrics_in_words(tmp_path, monkeypatch):
    folder, _ = _study(tmp_path, demo)
    out = _run_only(monkeypatch, folder, tmp_path / "out", keep={"stationarity"})
    state = next(s for s in json.loads((out / "analyses.json").read_text())["analyses"] if s["id"] == "stationarity")
    notes = " ".join(state["notes"])
    assert "mhw_" not in notes, notes
    assert "Heatwave days:" in notes and "Heatwave peak intensity:" in notes


def _events() -> pd.DataFrame:
    return pd.DataFrame({"start_date": pd.to_datetime(["2003-06-05", "2004-07-01"]), "end_date": pd.to_datetime(["2003-06-12", "2004-07-09"]),
                         "peak_date": pd.to_datetime(["2003-06-09", "2004-07-04"]), "duration_days": [8, 9],
                         "intensity_max": [1.947, np.nan], "intensity_mean": [1.131, 1.2], "category": ["Strong", None]})


def test_the_events_table_has_plain_names_units_from_the_catalogue_dates_without_a_time_and_no_raw_missing_value():
    t = heatwaves_panel.events_table(_events())
    unit = theme.unit_text(catalog.get("sst_daily").unit_analysis)
    assert list(t.columns) == ["start", "end", "duration (days)", f"peak ({unit} above the threshold)",
                               f"mean ({unit} above the threshold)", "category"]
    assert t["start"].tolist() == ["2003-06-05", "2004-07-01"]
    html = theme.styled(t).to_html()
    assert "nan" not in html.lower() and "None" not in html and "—" in html
    assert len(t) == 2                                           # no row dropped


def test_step_1_and_the_heatwaves_section_show_their_events_with_the_same_table():
    assert step_site.events_table is heatwaves_panel.events_table


def _calls(path: Path, name: str):
    tree = ast.parse(path.read_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == name
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "st"]


def test_every_table_of_a_panel_and_of_step_1_goes_through_the_theme():
    """st.dataframe of a panel or of step 1 shows a Styler from theme.styled (or the theme's own `theme.dataframe`): a missing
    value is "—", never nan or None."""
    raw = []
    for path in [*sorted((PKG / "panels").glob("*.py")), PKG / "step_site.py"]:
        if path.name == "theme.py":
            continue
        for call in _calls(path, "dataframe"):
            source = ast.unparse(call.args[0])
            if "styled(" not in source:
                raw.append(f"{path.name}:{call.lineno}: {source}")
    assert not raw, raw


def test_every_table_of_the_generic_app_names_what_a_missing_cell_shows():
    """The browser draws a missing cell with st.dataframe's `placeholder` ("None" without one), whatever the Styler says: every
    st.dataframe of the generic app gives one."""
    bare = [f"{path.name}:{call.lineno}"
            for path in [*sorted((PKG / "panels").glob("*.py")), PKG / "step_site.py", PKG / "step_run.py", PKG / "step_response.py"]
            for call in _calls(path, "dataframe") if "placeholder" not in {k.arg for k in call.keywords}]
    assert not bare, bare


def test_the_theme_table_shows_a_missing_cell_as_a_dash(monkeypatch):
    seen = {}
    monkeypatch.setattr(theme.st, "dataframe", lambda data, **kw: seen.update(kw))
    theme.dataframe(pd.DataFrame({"p": [0.2, np.nan]}))
    assert seen["placeholder"] == theme.MISSING == "—"


def test_the_step_3_table_says_why_a_lag_was_not_tested_in_a_column_of_text():
    run = {"tests": {"not_performed": [{"lag": 3, "n": 3, "reason": "fewer than 10 pairs (3)"}]}}
    passes = step_run.result_view(_ccf(), run).data.set_index("lag")["passes"]
    assert passes.at[3] == "— (fewer than 10 pairs (3))" and passes.at[1] == f"{theme.STAR} yes"
    assert step_run.result_view(_ccf(), {}).data.set_index("lag").at[3, "passes"] == step_run.NOT_TESTED


# --- 4 and 5. one rule for the split date of both demos, shown in the advanced options ---------------------------------

def test_the_synthetic_demo_types_no_split_date():
    assert not hasattr(demo, "SPLIT_DATE") and not hasattr(demo, "RESPONSE_MARKS")
    assert "2009-01-01" not in (PKG / "demo.py").read_text()


@pytest.mark.parametrize("name, module", DEMOS)
def test_both_demos_give_the_test_series_the_date_of_the_rule_and_say_it_is_for_illustration(tmp_path, name, module):
    folder, truth = _study(tmp_path, module)
    expected = demo.split_date_for(truth["months"]["first"], truth["months"]["last"])
    spec = load_study(folder / "study.yaml")
    assert (spec.responses[0].split_date, spec.responses[0].split_date_basis) == (expected, "external")
    assert demo.split_note(expected) in spec.description and "for illustration" in spec.description
    assert expected == {"synthetic": "2009-01-01", "real": "2015-01-01"}[name]     # the dates of #113, unchanged


@pytest.mark.parametrize("name, module", DEMOS)
def test_without_the_declaration_the_demo_gives_no_split_date(tmp_path, name, module):
    folder, _ = _study(tmp_path, module, truth_given=False)
    spec = load_study(folder / "study.yaml")
    assert spec.responses[0].split_date is None and "for illustration" not in spec.description


@pytest.mark.parametrize("name, module", DEMOS)
def test_the_date_planned_before_the_series_is_the_date_it_gets_and_the_same_for_every_lag(tmp_path, name, module):
    inputs, baseline = _inputs(tmp_path, module)
    planned = {lag: demo.planned_split_date(inputs / "sst_daily.csv", baseline, lag) for lag in range(1, 12)}
    assert len(set(planned.values())) == 1, planned                  # the prefilled widget never goes stale with the lag
    for lag in (1, 5, 11):
        truth = known_truth.make_study(inputs / "sst_daily.csv", tmp_path / f"s{lag}", seed=1, lat=40.0, lon=5.0,
                                       baseline=baseline, lag=lag)
        assert planned[lag] == demo.split_date_for(truth["months"]["first"], truth["months"]["last"]), lag


def _advanced_captions(at) -> str:
    return " ".join(c.value for c in at.caption)


@pytest.mark.parametrize("name", ["synthetic", "real"])
def test_the_advanced_options_show_the_split_date_the_app_sets_and_say_it_is_for_illustration(name):
    at = _test_branch(_demo_from_landing()) if name == "synthetic" else _real_from_landing()
    assert not at.exception, [e.value for e in at.exception]
    expected = {"synthetic": "2009-01-01", "real": "2015-01-01"}[name]
    assert _w(at, SPLIT).value == expected
    assert step_advanced.app_split_caption(expected) in _advanced_captions(at)
    caption = step_advanced.app_split_caption(expected).lower()
    assert "set by the app" in caption and "for illustration" in caption and expected in caption
    next(b for b in at.button if "Generate the test series" in b.label).click().run()
    folder = _ctx(at).workdir / step_response.STUDY_DIR
    spec = load_study(folder / "study.yaml")
    assert spec.responses[0].split_date == expected and demo.split_note(expected) in spec.description
    assert demo.split_note(expected) in _shown(at)                    # step 2 says it when the series is generated


@pytest.mark.parametrize("name", ["synthetic", "real"])
def test_a_split_date_emptied_by_the_user_is_not_said_to_be_the_apps(name):
    at = _test_branch(_demo_from_landing()) if name == "synthetic" else _real_from_landing()
    at = _set(at, SPLIT, "")
    next(b for b in at.button if "Generate the test series" in b.label).click().run()
    spec = load_study(_ctx(at).workdir / step_response.STUDY_DIR / "study.yaml")
    assert spec.responses[0].split_date is None
    assert "for illustration" not in spec.description and "set by the app" not in _shown(at).lower()


BASIS = ("response", "split_date_basis")


def _demo_at(name):
    return _test_branch(_demo_from_landing()) if name == "synthetic" else _real_from_landing()


def _generate(at):
    next(b for b in at.button if "Generate the test series" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return load_study(_ctx(at).workdir / step_response.STUDY_DIR / "study.yaml")


@pytest.mark.parametrize("name", ["synthetic", "real"])
def test_a_date_of_the_user_with_the_basis_left_as_shown_is_written_with_that_basis_and_no_caption_calls_it_the_apps(name):
    at = _set(_demo_at(name), SPLIT, "2012-06-01")
    shown = _shown(at).lower()
    assert "set by the app" not in shown and "gets the split date" not in shown      # the captions go with the app's date
    spec = _generate(at)
    assert (spec.responses[0].split_date, spec.responses[0].split_date_basis) == ("2012-06-01", "external")
    assert "for illustration" not in spec.description and "for illustration" not in _shown(at)


@pytest.mark.parametrize("name", ["synthetic", "real"])
def test_a_basis_of_the_user_with_the_apps_date_is_no_longer_the_apps_rule(name):
    at = _demo_at(name)
    date = _w(at, SPLIT).value
    opt = next(o for o in step_advanced.OPTIONS if o.path == BASIS)
    at = _set(at, BASIS, step_advanced._to_widget(opt, "estimated_from_this_series"))
    assert "gets the split date" not in _shown(at).lower()
    spec = _generate(at)
    assert (spec.responses[0].split_date, spec.responses[0].split_date_basis) == (date, "estimated_from_this_series")
    assert demo.SPLIT_RULE not in spec.description and "for illustration" not in _ctx(at).data["step2"]["text"]
    assert step_advanced.app_split_caption(date) in _shown(at)       # the date is still the one the app set, and says so


@pytest.mark.parametrize("name", ["synthetic", "real"])
def test_an_emptied_date_leaves_no_caption_that_says_the_app_sets_it(name):
    shown = _shown(_set(_demo_at(name), SPLIT, "")).lower()
    assert "set by the app" not in shown and "gets the split date" not in shown


def test_the_results_banner_of_the_synthetic_demo_says_the_split_date_is_for_illustration_only_when_the_app_set_it():
    truth = {"kind": "synthetic_response", "months": {"first": "1991-04", "last": "2025-12"}}
    run = {"download_manifest": {"synthetic": {"seed": 7}}, "response_manifest": truth,
           "parameters": {"split_date": "2009-01-01", "split_date_basis": "external"}}
    assert demo.split_note("2009-01-01") in demo.results_banner(run)
    assert demo.RESULTS_BANNER.format(seed=7) in demo.results_banner(run)
    other = {**run, "parameters": {"split_date": "2012-06-01", "split_date_basis": "external"}}
    assert "for illustration" not in demo.results_banner(other)


# --- 6. one wording for the way to the forecast -----------------------------------------------------------------------

def test_the_way_to_the_forecast_is_one_wording_said_from_one_constant():
    way = panels.FORECAST_WAY
    assert way == f"Step 2 → {step_advanced.EXPANDER.split(' — ')[0]} → Forecast"
    assert "Forecast" in {o.section for o in step_advanced.OPTIONS if o.path[:2] == ("analysis", "forecast")}
    assert way in panels.OFF_HINT_FORECAST and way in panels.TURN_ON["forecast"]
    assert "›" not in panels.OFF_HINT_FORECAST
    assert way in landing.ANALYSIS_LINES["forecast"]


# --- 7a. the pass mark of step 3 at the run's α -----------------------------------------------------------------------

def _ccf() -> pd.DataFrame:
    return pd.DataFrame({"lag": [0, 1, 2, 3], "n": [40, 40, 40, 3], "spearman_r": [0.1, -0.5, -0.3, np.nan],
                         "r_toward_adverse": [-0.1, 0.5, 0.3, np.nan], "p_value": [0.5, 0.001, 0.02, np.nan],
                         "p_bh": [0.5, 0.003, 0.03, np.nan], "echo_of": [np.nan, np.nan, np.nan, np.nan],
                         "echo_check": [None, "kept", "kept", None]})


def test_the_table_of_step_3_marks_the_lags_that_pass_at_the_runs_alpha():
    at_05 = step_run.result_table(_ccf(), 0.05).set_index("lag")["passes"]
    at_01 = step_run.result_table(_ccf(), 0.01).set_index("lag")["passes"]
    assert at_05.tolist() == [step_run.PASS_NO, f"{theme.STAR} yes", f"{theme.STAR} yes", step_run.PASS_UNTESTED]
    assert at_01.tolist() == [step_run.PASS_NO, f"{theme.STAR} yes", step_run.PASS_NO, step_run.PASS_UNTESTED]
    assert "passes" in step_run.RESULT_HELP


def test_the_step_3_view_marks_at_the_alpha_of_the_run():
    view = step_run.result_view(_ccf(), {"parameters": {"alpha": 0.01}})
    assert view.data.set_index("lag").at[2, "passes"] == step_run.PASS_NO
    assert step_run.result_view(_ccf(), {"parameters": {"alpha": 0.05}}).data.set_index("lag").at[2, "passes"] == f"{theme.STAR} yes"


def test_the_pass_mark_says_an_echo_and_an_unchecked_lag_as_the_key_does():
    ccf = _ccf().assign(echo_of=[np.nan, np.nan, 1.0, np.nan], echo_check=[None, "kept", "echo", None])
    assert step_run.result_table(ccf, 0.05).set_index("lag").at[2, "passes"] == f"{theme.ECHO} yes"
    ccf = _ccf().assign(echo_check=[None, "kept", "not checked", None])
    assert step_run.result_table(ccf, 0.05).set_index("lag").at[2, "passes"] == f"{theme.UNCHECKED} yes"


# --- 7b. the declared count in the limits -----------------------------------------------------------------------------

def test_the_limits_say_the_number_of_lags_the_run_declared():
    run = {"parameters": {"driver_diff_acf1": -0.2}, "tests": {"declared": 7, "performed": 6}}
    text = " ".join(step_run.limits({**run, "download_manifest": {"synthetic": {"seed": 7}}}))
    assert "not the 7 declared" in text and "13 declared" not in text
    run["tests"]["declared"] = 13
    assert "not the 13 declared" in " ".join(step_run.limits({**run, "download_manifest": {"synthetic": {"seed": 7}}}))


# --- 7c. a quiet Granger test -----------------------------------------------------------------------------------------

def test_the_granger_test_prints_nothing_and_gives_the_same_p_values(capsys):
    from statsmodels.tsa.stattools import grangercausalitytests
    from climate_change_on_sea_urchins import mhw_analysis
    rng = np.random.default_rng(3)
    data = pd.DataFrame({"y": rng.normal(size=120), "x": rng.normal(size=120)})
    out = mhw_analysis.granger_pvalues(data, 4)
    assert capsys.readouterr().out == ""
    gc = grangercausalitytests(data[["y", "x"]], maxlag=4)          # the same call, printing: the p values are its own
    capsys.readouterr()
    assert out["p"] == {lag: float(gc[lag][0]["ssr_ftest"][1]) for lag in range(1, 5)}


# --- 7d. finite numbers in a study ------------------------------------------------------------------------------------

@pytest.mark.parametrize("where, value", [
    (("sites", 0, "lat"), float("nan")), (("sites", 0, "lon"), float("inf")), (("sites", 0, "bbox_delta"), float("-inf")),
])
def test_a_number_that_is_not_finite_is_refused_with_a_clear_message(tmp_path, where, value):
    raw = yaml.safe_load(LIVORNO.read_text())
    node = raw
    for k in where[:-1]:
        node = node[k]
    node[where[-1]] = value
    (tmp_path / "study.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(StudySpecError, match="finite number"):
        load_study(tmp_path / "study.yaml")


def test_nan_written_in_yaml_in_a_list_or_a_mapping_of_numbers_is_refused():
    raw = yaml.safe_load(LIVORNO.read_text())
    bad = copy.deepcopy(raw)
    bad.setdefault("analysis", {}).setdefault("thermal_dose", {})["sensitivity_offsets_degC"] = yaml.safe_load("[-1.0, .nan]")
    with pytest.raises(Exception, match="finite number"):
        StudySpec.model_validate(bad)
    bad = copy.deepcopy(raw)
    bad.setdefault("analysis", {})["forecast"] = {"exogenous": ["ph_monthly"], "scenarios": [
        {"name": "a", "source": "a choice", "deltas_per_decade": {"ph_monthly": float("inf")}}]}
    with pytest.raises(Exception, match="finite number"):
        StudySpec.model_validate(bad)
    good = copy.deepcopy(bad)
    good["analysis"]["forecast"]["scenarios"][0]["deltas_per_decade"]["ph_monthly"] = -0.02
    try:                                                              # the same scenario with a finite rate: no word of finiteness
        StudySpec.model_validate(good)
    except Exception as e:
        assert "finite number" not in str(e)
    StudySpec.model_validate(raw)                                     # the study of the case stays valid


# --- 7e. the words of the sea-urchin card ------------------------------------------------------------------------------

def test_the_card_of_the_sea_urchin_case_says_it_in_the_words_of_the_generic_app():
    text = landing.CASE_CARD
    assert "response" in text and "bioassays" in text and "worked example" not in text
    assert "already computed" not in text and "computed in advance" in text


# --- 7f. the glossary's labels ----------------------------------------------------------------------------------------

def test_a_short_label_that_could_mean_another_thing_gets_no_generic_tooltip():
    for label in ("p", "r", "Break", "Moderate", "Strong", "Severe", "Extreme"):
        assert glossary.help_for(label) is None, label
    assert glossary.help_for("p_value") == glossary.definition("p value")      # the engine's own names keep theirs


def test_a_table_gives_the_word_of_its_own_short_labels_and_another_table_does_not_get_it():
    frame = pd.DataFrame({"p": [0.1], "p_value": [0.2], "order p": [1]})
    with_terms = theme.column_help(frame, {"p": "p value"})
    assert set(with_terms) == {"p", "p_value"}
    assert with_terms["p"]["help"] == glossary.definition("p value")
    assert set(theme.column_help(frame)) == {"p_value"}


def test_the_panels_that_show_those_labels_give_their_definition_themselves():
    for name, label, term in (("mhw_robustness.py", '"p"', "p value"), ("changepoint.py", '"Break"', "Change point"),
                              ("heatwaves.py", "cat", "Heatwave category")):
        source = (PKG / "panels" / name).read_text()
        assert f'glossary.definition("{term}")' in source, name
        assert f"help_for({label})" not in source, name


# --- 7g. the console entry point of the dashboard ---------------------------------------------------------------------

def test_ccsu_dashboard_runs_app_py_the_file_that_works(monkeypatch, tmp_path):
    from climate_change_on_sea_urchins import _launch_dashboard
    from streamlit.web import cli as stcli
    seen = {}
    monkeypatch.setattr(stcli, "main", lambda: seen.update(argv=list(sys.argv), cwd=Path.cwd()) or 0)
    monkeypatch.setattr(sys, "argv", ["ccsu-dashboard", "--server.headless", "true"])
    monkeypatch.chdir(tmp_path)                                   # launched from elsewhere: it runs from the checkout
    with pytest.raises(SystemExit):
        _launch_dashboard.main()
    argv = seen["argv"]
    assert argv[:2] == ["streamlit", "run"] and Path(argv[2]) == ROOT / "app.py" and argv[3:] == ["--server.headless", "true"]
    assert seen["cwd"] == ROOT and (ROOT / ".streamlit" / "config.toml").is_file()


def test_ccsu_dashboard_says_what_to_do_where_there_is_no_app_py(monkeypatch, tmp_path):
    from climate_change_on_sea_urchins import _launch_dashboard
    monkeypatch.setattr(_launch_dashboard, "APP", tmp_path / "app.py")
    with pytest.raises(SystemExit, match="app.py"):
        _launch_dashboard.main()


# --- after the independent review ---------------------------------------------------------------------------------------

def _lag(at, value):
    next(n for n in at.number_input if n.key == "s2_lag").set_value(value)
    return at.run()


def test_the_split_date_the_app_set_follows_the_lag_and_a_date_of_the_user_stays():
    at = _lag(_demo_at("synthetic"), 27)                          # the rule's year moves with the period of the series
    assert _w(at, SPLIT).value == "2010-01-01"
    at = _lag(_set(_demo_at("synthetic"), SPLIT, "2012-06-01"), 27)
    assert _w(at, SPLIT).value == "2012-06-01"


def test_the_granger_table_has_plain_names_the_state_in_words_and_no_missing_cell():
    from climate_change_on_sea_urchins.panels import mhw_analysis as mhw_panel
    states = {"response": {"status": "runs", "run_start": "2003-01", "run_end": "2020-12", "months": 216},
              "mhw_days": {"status": "not_performed", "run_start": None, "run_end": None, "months": 0,
                           "reason": "the longest run of consecutive months with both values is 0 months"}}
    t = mhw_panel.granger_states_table(states, "Test response (synthetic)")
    assert not [c for c in t.columns if "_" in c] and t["state"].tolist() == ["ran", "not run"]
    assert t["variable"].tolist() == ["Test response (synthetic)", "Heatwave days"]
    cells = t.to_numpy().ravel().tolist()
    assert None not in cells and not any(isinstance(v, float) and math.isnan(v) for v in cells)
    assert t.at[0, "reason"] == t.at[1, "run from"] == theme.MISSING and len(t) == 2


def test_the_summer_table_of_the_robustness_battery_explains_its_r_and_p():
    from climate_change_on_sea_urchins.panels import mhw_robustness as robustness_panel
    frame = pd.DataFrame({"lag": [0], "n": [20], "r": [0.1], "p": [0.5], "p_bh": [0.5], "r_toward_adverse": [-0.1]})
    helps = theme.column_help(frame, robustness_panel.TABLE_TERMS["summer"])
    assert helps["r"]["help"] == glossary.definition("Correlation (Spearman's r)")
    assert helps["p"]["help"] == glossary.definition("p value")


def test_the_limit_of_the_p_values_without_a_declared_count_does_not_invent_one():
    text = step_run.null_rate_limit(None)
    assert "all the lags declared" in text and "the 13 declared" not in text
    assert "the 7 declared" in step_run.null_rate_limit(None, 7)
