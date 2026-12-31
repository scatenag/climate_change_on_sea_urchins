"""M1.7: every analysis declares what it needs, and a study is told which analyses its data allow, which are off and why.

The registry (analyses.py) is declarative; what keeps it honest is checked here against the code and the frozen results: every
module of the pipeline has an entry, every file of the golden master belongs to exactly one analysis, and what an entry says its
module reads (variables, heatwaves, individual determinations, controls, the daily SST) is what the module's source reads."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))      # config.py lives at the repo root, not in the installed package (pipeline imports it)

from climate_change_on_sea_urchins import analyses, catalog, pipeline  # noqa: E402
from climate_change_on_sea_urchins.analyses import ANALYSES, Needs, evaluate  # noqa: E402

PKG = ROOT / "src" / "climate_change_on_sea_urchins"
REFERENCE = ROOT / "tests" / "fixtures" / "results_v1_5_0"
BY_ID = {a.id: a for a in ANALYSES}
ALL_VARS = ("temperature", "salinity", "o2", "ph", "co2")
# The analyses the command runs (M1.9): their registry entry describes the generic version, `run_in_study`, whose source is the one
# the checks on the names it uses (the variables, the split date) read; for the others it is the whole module.
IN_COMMAND = {a.id for a in ANALYSES if a.in_command and a.module}
EVERYTHING = dict(listed={"sst_daily", "salinity_monthly", "o2_monthly", "ph_monthly", "co2_monthly"}, granularity="per_trial",
                  controls=True, split_date=True, contaminant="copper", r_available=True, declared={"forecast"})
# The analyses whose engine version is a method of its own (ADR-0025, decision 2), not the module of Livorno's pipeline with
# other parameters: what the registry says they need is the engine's, so the evidence of Livorno's module does not apply.
OWN_METHOD = {"forecast"}


def _state(states, analysis_id):
    return next(s for s in states if s["id"] == analysis_id)


# --- the registry is complete and consistent --------------------------------------------------------------

def test_every_analysis_module_of_the_pipeline_has_an_entry_and_nothing_else_has_a_module():
    modules = {label for label, _ in pipeline._MODULES if label != "mhw_detection"}      # the heatwave catalogue is built by the dataset builder
    declared = {a.id for a in ANALYSES if a.module}
    assert declared == modules, (sorted(declared ^ modules))


def test_ids_are_unique_and_there_is_one_generic_analysis_the_command_runs_and_one_that_needs_r():
    ids = [a.id for a in ANALYSES]
    assert len(ids) == len(set(ids))
    assert [a.id for a in ANALYSES if a.needs.r] == ["dlnm"]


def test_the_analyses_the_registry_says_the_command_runs_are_exactly_those_it_has_a_runner_for():
    from climate_change_on_sea_urchins import run_study
    assert {a.id for a in ANALYSES if a.in_command} == {"ccf_sst_anomaly"} | set(run_study.RUNNERS)
    # the DLNM has no module in the pipeline (Livorno runs the R script); its runner is dlnm.py
    assert all(analyses.get(i).module == i for i in run_study.RUNNERS if i != "dlnm")
    assert run_study.RUNNERS["dlnm"].__module__.endswith(".dlnm") and analyses.get("dlnm").module is None


def test_every_file_of_the_golden_master_belongs_to_exactly_one_analysis():
    claimed = [f for a in ANALYSES for f in a.outputs]
    assert len(claimed) == len(set(claimed)), "a file claimed by two analyses"
    reference = {p.name for p in REFERENCE.iterdir()}
    own = {f for a in ANALYSES if a.module or a.id == "dlnm" for f in a.outputs}
    assert reference <= own, sorted(reference - own)
    # a file that is not Livorno's is written by the generic version of an analysis the command runs (M1.9)
    generic = {f for a in ANALYSES if a.in_command for f in a.outputs}
    assert own - reference <= generic, sorted(own - reference - generic)


def test_a_generic_output_is_not_a_file_of_livornos_results():
    own = set(BY_ID["ccf_sst_anomaly"].outputs)
    assert own == {"ccf.csv"} and not own & {p.name for p in REFERENCE.iterdir()}


def _source(analysis):
    if analysis.id == "dlnm":
        return (ROOT / "scripts" / "mhw_lag_analysis.R").read_text()
    return (PKG / f"{analysis.module}.py").read_text()


def _declared_source(analysis):
    """The source the registry entry describes: `run_in_study` for an analysis the command runs, the module otherwise."""
    src = _source(analysis)
    if analysis.id not in IN_COMMAND:
        return src
    function = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "run_in_study")
    return ast.get_source_segment(src, function)


def test_the_analyses_whose_generic_version_is_read_are_those_the_command_runs():
    from climate_change_on_sea_urchins import run_study
    assert IN_COMMAND == set(run_study.RUNNERS) - {"dlnm"}          # the DLNM's runner is dlnm.py, not a module of the pipeline
    assert all("run.spec" in _declared_source(BY_ID[i]) or "run.frames" in _declared_source(BY_ID[i]) for i in IN_COMMAND)


def _string_constants(source):
    return {n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


@pytest.mark.parametrize("analysis", [a for a in ANALYSES if a.module and a.id not in OWN_METHOD], ids=lambda a: a.id)
def test_the_declared_variables_cover_the_environment_columns_the_module_names(analysis):
    named = _string_constants(_declared_source(analysis)) & {"pH", "Salinity", "O2", "CO2"}
    wanted = {"pH": "ph", "Salinity": "salinity", "O2": "o2", "CO2": "co2"}
    assert {wanted[c] for c in named} <= set(analysis.needs.variables), (analysis.id, named)


@pytest.mark.parametrize("analysis", [a for a in ANALYSES if a.module and a.id not in OWN_METHOD], ids=lambda a: a.id)
def test_what_the_module_reads_is_declared_and_what_is_declared_is_read(analysis):
    src = _source(analysis).replace("mhw_climatology", "")       # the study's baseline years are not the heatwaves
    heat = "mhw_" in src or "MHW_COLS" in src or "load_mhw_annual" in src
    assert analysis.needs.heatwaves == heat, f"{analysis.id}: heatwaves declared {analysis.needs.heatwaves}, source reads them {heat}"
    reads_trials = "load_ec50_raw" in src
    if analysis.in_command and reads_trials and not analysis.needs.per_trial:
        # M1.9: the generic version reads the determinations of the study as a part of it, said when the study has none
        assert "run.observations" in src, analysis.id
    else:
        assert analysis.needs.per_trial == reads_trials, analysis.id
    assert analysis.needs.daily_sst == ("load_sst_daily" in src), analysis.id
    assert analysis.needs.controls == ("REPLICA_COLS" in src), analysis.id


def test_the_variables_are_the_five_of_livornos_environment_and_come_from_the_catalogue_or_are_planned():
    assert set(analyses.VARIABLE_SOURCES) == set(ALL_VARS)
    for var, ids in analyses.VARIABLE_SOURCES.items():
        for i in ids:
            assert i in catalog.CATALOG or i in analyses.PLANNED_CATALOG_IDS, (var, i)
    assert analyses.VARIABLE_SOURCES == {"temperature": ("sst_daily",), "salinity": ("salinity_monthly",), "o2": ("o2_monthly",),
                                         "ph": ("ph_monthly",), "co2": ("co2_monthly",)}     # the monthly temperature is the monthly mean of the daily SST


# --- what a study is told -----------------------------------------------------------------------------------

def test_with_everything_available_the_analyses_of_the_command_run_and_the_others_are_pending_not_on():
    states = evaluate(**EVERYTHING)
    in_command = [a.id for a in ANALYSES if a.in_command]
    assert [s["id"] for s in states if s["status"] == "runs"] == in_command
    assert all(s["status"] == "pending" and s["reasons"] == [analyses.PENDING_REASON] for s in states if s["id"] not in in_command)
    assert [s["id"] for s in states] == [a.id for a in ANALYSES]


def test_a_study_without_ph_has_the_speciation_off_with_the_reason():
    listed = EVERYTHING["listed"] - {"ph_monthly"}
    states = evaluate(**{**EVERYTHING, "listed": listed})
    s = _state(states, "cu_speciation")
    assert s["status"] == "not_applicable" and any("pH" in r for r in s["reasons"]), s
    # the analyses that use the five variables need pH as well; those of the command run on the variables the study lists (M1.9)
    off = {s["id"] for s in states if s["status"] == "not_applicable"}
    assert "cu_speciation" in off and not off & {"timeseries", "period_split", "correlations", "regime_shift"}
    assert _state(states, "forecast")["status"] == "runs"         # the engine's forecast reads the variables the study declares


def test_the_forecast_is_off_unless_the_study_asks_for_it_and_needs_nothing_else():
    s = _state(evaluate(**{**EVERYTHING, "declared": set()}), "forecast")
    assert s["status"] == "not_applicable" and s["reasons"] == [analyses.DECLARED_REASON.format("forecast")]
    assert "analysis.forecast" in s["reasons"][0]
    only = evaluate(listed={"sst_daily"}, granularity="aggregated", controls=False, split_date=False, contaminant=None,
                    r_available=False, declared={"forecast"})
    assert _state(only, "forecast")["status"] == "runs"
    assert BY_ID["forecast"].needs == Needs(declared="forecast")


def _not_yet_in_the_catalogue():
    """The variables (analysis names) whose planned catalogue id is not in the catalogue yet: M1.8 adds them one at a time."""
    return [v for v, ids in analyses.VARIABLE_SOURCES.items() if not any(i in catalog.CATALOG for i in ids)]


def _reasons_of_one_needing_all_five(monkeypatch):
    """The reasons of an analysis that needs the five variables, with only the daily SST listed: no analysis of the registry needs
    them all since those of the command run on the variables the study lists (M1.9), so one is made to (forecast, as an example)."""
    import dataclasses
    five = tuple(dataclasses.replace(a, needs=a.needs.model_copy(update={"variables": ALL_VARS})) if a.id == "forecast" else a
                 for a in ANALYSES)
    monkeypatch.setattr(analyses, "ANALYSES", five)
    return _state(evaluate(**{**EVERYTHING, "listed": {"sst_daily"}}), "forecast")["reasons"]


def test_the_reason_says_when_the_variable_is_not_in_the_catalogue_yet_and_says_so_no_more_when_it_is(monkeypatch):
    def reason(word):
        return next(r for r in _reasons_of_one_needing_all_five(monkeypatch) if word in r)
    for in_catalogue, word in (("ph_monthly", "pH"), ("salinity_monthly", "salinity"), ("o2_monthly", "dissolved oxygen"), ("co2_monthly", "CO2")):
        assert in_catalogue in catalog.CATALOG                                       # M1.8 added them: no "not in the catalogue" clause
        why = reason(word)
        assert "does not list" in why and "not in the variable catalogue yet" not in why
    only_sst = " ".join(_state(evaluate(**{**EVERYTHING, "listed": {"sst_daily"}}), "cu_speciation")["reasons"])
    assert "salinity" in only_sst and "pH" in only_sst and "temperature" not in only_sst      # the SST provides the temperature and nothing else
    # a variable that is not in the catalogue yet says so, and stops saying it when it is (none is missing now: the clause is shown below)
    model = catalog.CATALOG["ph_monthly"]
    for variable in _not_yet_in_the_catalogue():
        planned_id = analyses.VARIABLE_SOURCES[variable][0]
        why = " ".join(_reasons_of_one_needing_all_five(monkeypatch))
        label = analyses.LABELS[variable]
        assert f"it needs {label}, and the study does not list it (it is not in the variable catalogue yet)" in why
        monkeypatch.setitem(catalog.CATALOG, planned_id, model)                  # as if it had been added
        why = " ".join(_reasons_of_one_needing_all_five(monkeypatch))
        assert f"it needs {label}, and the study does not list it" in why and f"it needs {label}, and the study does not list it (it is not" not in why


def test_each_requirement_turns_its_analyses_off_with_its_own_reason():
    cases = [
        (dict(listed={"salinity_monthly", "o2_monthly", "ph_monthly", "co2_monthly"}), "thermal_legacy", "daily sea-surface temperature"),
        (dict(listed=set()), "mhw_analysis", "heatwave"),
        (dict(granularity="aggregated"), "negative_control", "individual determinations"),
        (dict(granularity=None), "negative_control", "individual determinations"),
        (dict(controls=False), "negative_control", "negative-control"),
        (dict(split_date=False), "period_split", "split date"),
        (dict(contaminant=None), "cu_speciation", "copper"),
        (dict(contaminant="cadmium"), "cu_speciation", "copper"),
        (dict(r_available=False), "dlnm", "Rscript"),
        (dict(r_available=False), "dlnm", "dlnm and mgcv"),
        (dict(declared=set()), "forecast", "analysis.forecast"),
    ]
    for change, analysis_id, phrase in cases:
        s = _state(evaluate(**{**EVERYTHING, **change}), analysis_id)
        assert s["status"] == "not_applicable" and any(phrase in r for r in s["reasons"]), (change, s)


def test_every_unmet_need_is_listed_in_a_fixed_order_and_the_others_do_not_appear():
    s = _state(evaluate(listed={"sst_daily"}, granularity="aggregated", controls=False, split_date=False, contaminant=None, r_available=True), "negative_control")
    assert s["status"] == "not_applicable" and len(s["reasons"]) == 2
    assert ["individual determinations" in s["reasons"][0], "negative-control" in s["reasons"][1]] == [True] * 2
    s = _state(evaluate(listed=set(), granularity="aggregated", controls=False, split_date=False, contaminant=None, r_available=False), "cu_speciation")
    assert [r.split(",")[0] for r in s["reasons"]] == ["it needs pH", "it needs salinity", "it needs temperature", "it needs a split date",
                                                        "it needs the contaminant to be copper"]


def test_a_reason_never_repeats_what_the_study_declares():
    s = _state(evaluate(**{**EVERYTHING, "contaminant": "<b>x</b>[l](http://e)"}), "cu_speciation")
    assert s["status"] == "not_applicable" and "<b>" not in json.dumps(s) and "http" not in json.dumps(s)


def test_the_generic_analysis_itself_is_off_when_the_study_has_no_daily_sst():
    s = _state(evaluate(**{**EVERYTHING, "listed": set()}), "ccf_sst_anomaly")
    assert s["status"] == "not_applicable" and any("daily sea-surface temperature" in r for r in s["reasons"])


def test_a_note_about_a_fixed_choice_travels_with_the_state():
    assert "2600" in (_state(evaluate(**EVERYTHING), "cu_speciation")["note"] or "")
    assert _state(evaluate(**EVERYTHING), "thermal_legacy")["note"] is None          # its threshold is declared in the study now
    assert "fixed" in (_state(evaluate(**EVERYTHING), "forecast")["note"] or "")
    assert _state(evaluate(**EVERYTHING), "changepoint")["note"] is None
    assert "heatwave year" in (_state(evaluate(**EVERYTHING), "mhw_lag_annual")["note"] or "")       # the rule of its year (ADR-0026)


def test_the_document_is_plain_data_with_the_outputs_and_no_path():
    doc = analyses.document(evaluate(**EVERYTHING), r_available=True)
    assert doc["format"] == 1 and doc["machine"] == {"r_available": True} and len(doc["analyses"]) == len(ANALYSES)
    assert all("/" not in f and ".." not in f for a in doc["analyses"] for f in a["outputs"])      # names, never paths
    row = next(a for a in doc["analyses"] if a["id"] == "cu_speciation")
    assert row["outputs"] == ["cu_speciation_decomposition.csv", "cu_speciation_summary.json"] and row["status"] == "runs"


def test_needs_are_data_that_cannot_be_extended_by_a_typo():
    with pytest.raises(Exception):
        Needs(varibles=("ph",))
    with pytest.raises(Exception):
        Needs(variables=("pH",))                              # the analysis names are lower case: a wrong name is an error, not a silent miss


# --- from a loaded study ---------------------------------------------------------------------------------------------

def _spec(*, granularity="per_trial", control_columns=None, split_date=None, contaminant=None, environment=("sst_daily",)):
    from climate_change_on_sea_urchins.study_spec import StudySpec
    source = {"type": "csv", "file": "response.csv", "temporal_resolution": "month", "granularity": granularity,
              "column_map": {"date": "date", "value": "value"}}
    if control_columns:
        source["control_columns"] = control_columns
    response = {"id": "r", "label": "Response", "nature": "index", "adverse_direction": "decrease", "unit": "1", "source": source,
                "aggregation": {"period": "month", "method": "mean", "count_field": "n"}}
    if split_date:
        response["split_date"] = split_date
    if contaminant:
        response["contaminant"] = {"name": contaminant}
    return StudySpec.model_validate({"format_version": 2, "id": "s", "description": "d",
                                     "mhw_climatology": {"baseline_start_year": 2003, "baseline_end_year": 2012},
                                     "sites": [{"id": "a", "lat": 43.4, "lon": 10.4, "name": "A", "bbox_delta": 0.1}],
                                     "environment": [{"catalog_id": c} for c in environment], "responses": [response]})


def _off(states):
    return {s["id"] for s in states if s["status"] == "not_applicable"}


def test_the_contaminant_is_compared_without_regard_to_case_or_spaces():
    for name in ("Copper", " COPPER ", "copper"):
        assert _state(evaluate(**{**EVERYTHING, "contaminant": name}), "cu_speciation")["status"] == "runs", name


def test_a_loaded_study_gives_the_same_states_as_the_values_it_holds():
    base = analyses.evaluate_study(_spec(), r_available=True)
    assert {"cu_speciation", "negative_control", "period_split", "forecast"} <= _off(base)
    assert "changepoint" not in _off(base)                                           # per-trial, the daily SST: those are there
    full = analyses.evaluate_study(_spec(control_columns=["c1", "c2", "c3"], split_date="2016-06-01", contaminant="copper"), r_available=True)
    assert "negative_control" not in _off(full)                                      # per-trial and controls: all declared
    assert "period_split" not in _off(full)                                          # it runs on the variables the study lists (M1.9)
    for analysis_id in ("cu_speciation",):
        why = " ".join(_state(full, analysis_id)["reasons"])
        assert "pH" in why and "split date" not in why and "individual determinations" not in why and "copper" not in why     # only the variables are missing


def test_each_declaration_of_a_loaded_study_matters():
    assert "negative_control" in _off(analyses.evaluate_study(_spec(granularity="aggregated", control_columns=["c1"]), r_available=True))
    assert "changepoint" not in _off(analyses.evaluate_study(_spec(granularity="aggregated"), r_available=True))       # its monthly part
    assert "negative_control" in _off(analyses.evaluate_study(_spec(split_date="2016-06-01"), r_available=True))          # no controls
    assert "negative_control" not in _off(analyses.evaluate_study(_spec(control_columns=["c1"]), r_available=True))       # no split date: trend and QLR
    assert "period_split" in _off(analyses.evaluate_study(_spec(), r_available=True))                                     # no split date
    assert "cu_speciation" in _off(analyses.evaluate_study(_spec(contaminant="cadmium"), r_available=True))
    assert "dlnm" in _off(analyses.evaluate_study(_spec(), r_available=False)) and "dlnm" not in _off(analyses.evaluate_study(_spec(), r_available=True))


# --- the declarations against the evidence: the runs that took one input away, and the sources -------------------------

# What each module cannot do without, found on 2026-11-20 by taking one input at a time from the frozen paper fixture (a column of the
# monthly table, the individual determinations, the control columns, the daily SST) and running the module; the temperature is the
# module's own use of the column (code reading), because every module that goes through load_data fails without it, used or not.
# (variables, per_trial, controls, daily_sst); every other analysis needs none of the four.
# An analysis the command runs (M1.9) declares what its generic version (`run_in_study`) needs: the temperature (the monthly mean of
# the daily SST) and whatever other variable the study lists; the individual determinations of period_split are a part of it, off
# with the reason when the study has none.
EVIDENCE = {
    "timeseries": (("temperature",), False, False, False),
    "period_split": (("temperature",), False, False, False),
    "correlations": (("temperature",), False, False, False),
    "cu_speciation": (("temperature", "salinity", "ph"), False, False, False),
    "thermal_legacy": ((), False, False, True),
    "regime_shift": ((), False, False, False),            # generic: the variables the study lists (Livorno's module reads all five)
    "changepoint": ((), False, False, False),             # generic: its monthly part needs no determination (Livorno's reads them)
    "negative_control": ((), True, True, False),
    "mhw_robustness": (("temperature",), False, False, False),
}


@pytest.mark.parametrize("analysis", [a for a in ANALYSES if a.module and a.id not in OWN_METHOD], ids=lambda a: a.id)
def test_the_registry_says_what_the_runs_found_the_module_cannot_do_without(analysis):
    variables, per_trial, controls, daily = EVIDENCE.get(analysis.id, ((), False, False, False))
    n = analysis.needs
    assert (set(n.variables), n.per_trial, n.controls, n.daily_sst) == (set(variables), per_trial, controls, daily), analysis.id


def _split_uses(source):
    tree = ast.parse(source)
    return [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in {"SPLIT_DATE", "SPLIT_YEAR"} and isinstance(n.ctx, ast.Load)]


@pytest.mark.parametrize("analysis", [a for a in ANALYSES if a.module], ids=lambda a: a.id)
def test_a_module_that_uses_the_split_date_declares_it_or_says_in_a_note_that_part_of_it_does(analysis):
    source = _declared_source(analysis)
    if analysis.id in IN_COMMAND:
        # the generic version never uses Livorno's split date; one that needs a split date reads the study's
        assert not _split_uses(source), analysis.id
        assert not analysis.needs.split_date or "split_date" in source, analysis.id
        return
    uses = bool(_split_uses(source))
    declared = analysis.needs.split_date or "split date" in (analysis.note or "")
    assert uses == declared, f"{analysis.id}: uses the split date {uses}, declares it {declared}"


def _fixed_splits(source):
    out = []
    for n in ast.walk(ast.parse(source)):
        # TimeSeriesSplit itself, or timeseries.pca_anomaly, which passes its splits to it (M1.9)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("TimeSeriesSplit", "pca_anomaly"):
            kw = {k.arg: k.value.value for k in n.keywords if isinstance(k.value, ast.Constant)}
            if isinstance(kw.get("n_splits"), int) and isinstance(kw.get("test_size"), int):
                out.append(kw["n_splits"] * kw["test_size"] + 1)
    return out


@pytest.mark.parametrize("analysis", [a for a in ANALYSES if a.module], ids=lambda a: a.id)
def test_the_months_below_which_a_module_stops_are_declared(analysis):
    fixed = _fixed_splits(_source(analysis))                  # a cross-validation with a fixed number of splits of a fixed size needs this many
    if analysis.in_command and fixed:
        # M1.9: a fixed cross-validation is the one of Livorno's run(); the generic version checks its own minimum with the
        # reason (timeseries: 120 complete months for its PCA, a part of it), so the registry declares none for the command
        assert analysis.needs.min_months is None, analysis.id
    else:
        assert analysis.needs.min_months == (max(fixed) if fixed else None), analysis.id


def test_the_fixed_cross_validation_of_livornos_timeseries_is_still_seen():
    assert _fixed_splits(_source(BY_ID["timeseries"])) == [20 * 11 + 1]


def test_a_study_with_too_few_months_has_the_analysis_off_with_the_numbers_and_one_with_enough_does_not(monkeypatch):
    # no analysis declares a minimum today (the generic timeseries checks its own runs of months, M1.9): the rule on one that would
    import dataclasses
    with_minimum = tuple(dataclasses.replace(a, needs=a.needs.model_copy(update={"min_months": 221}), in_command=False)
                         if a.id == "timeseries" else a for a in ANALYSES)
    monkeypatch.setattr(analyses, "ANALYSES", with_minimum)
    short = _state(evaluate(**{**EVERYTHING, "months": 220}), "timeseries")
    assert short["status"] == "not_applicable" and any("221 months" in r and "study has 220" in r for r in short["reasons"])
    assert _state(evaluate(**{**EVERYTHING, "months": 221}), "timeseries")["status"] == "pending"
    assert _state(evaluate(**EVERYTHING), "timeseries")["status"] == "pending"            # unknown: not checked
    # in the command, with no minimum in the registry: the analysis checks its own data when it runs (M1.9)
    assert _state(evaluate(**{**EVERYTHING, "months": 10}), "mhw_analysis")["status"] == "runs"


def test_the_r_script_is_declared_as_it_reads_the_heatwaves_and_nothing_else():
    src = (ROOT / "scripts" / "mhw_lag_analysis.R").read_text()
    n = BY_ID["dlnm"].needs
    assert n.heatwaves == ("mhw_" in src) and n.per_trial == ("ec50_raw" in src) and n.daily_sst == ("sst_daily" in src)
    assert n.controls == ("ctrl" in src) and not n.variables and n.r


def test_every_variable_the_catalogue_has_is_named_in_the_registry():
    sources = {i for ids in analyses.VARIABLE_SOURCES.values() for i in ids}
    assert set(catalog.CATALOG) <= sources | analyses.IN_DATASET_ONLY, "a catalogue entry the registry does not know"
    assert analyses.IN_DATASET_ONLY <= set(catalog.CATALOG)
    assert analyses.IN_DATASET_ONLY == {"temperature_monthly"} and not sources & analyses.IN_DATASET_ONLY


def test_the_temperature_of_0_10_m_does_not_stand_in_for_the_sea_surface_temperature():
    # no analysis reads it yet: a study that lists it and not the daily SST has no temperature
    states = evaluate(**{**EVERYTHING, "listed": {"temperature_monthly"}})
    why = _state(states, "correlations")["reasons"]
    assert "it needs temperature, and the study does not list it" in why, why            # not the reason of the daily SST
    both = evaluate(**EVERYTHING)
    assert both == evaluate(**{**EVERYTHING, "listed": EVERYTHING["listed"] | {"temperature_monthly"}})


def test_the_notes_say_the_fixed_choices_the_review_found():
    notes = {a.id: a.note or "" for a in ANALYSES}
    for analysis_id in ("mhw_analysis", "mhw_robustness"):     # in the engine (M1.9, F1): the study's lags, the warm season derived
        assert "lags go to 12" not in notes[analysis_id] and "June to August" not in notes[analysis_id], analysis_id
    assert "lags go to 12" not in notes["forecast"] and "AR(1) errors" in notes["forecast"]     # the engine's own method (M1.9)
    assert "alkalinity estimated from salinity with a Mediterranean ratio" in notes["cu_speciation"]      # ADR-0026
    assert "ID column" in notes["period_split"]
    assert "needs no order" in notes["period_split"]         # the generic contrast per determination (M1.9)
    for analysis_id in ("changepoint", "negative_control"):     # their generic version declares what Livorno's fixed in code
        assert not notes[analysis_id], analysis_id
    assert "heatwave year" in notes["regime_shift"]            # its yearly series: the rule of the heatwave year (ADR-0026)


def test_a_study_of_another_format_is_refused_not_guessed():
    from climate_change_on_sea_urchins.study_spec import load_study
    with pytest.raises(ValueError):
        analyses.evaluate_study(load_study(ROOT / "examples" / "livorno_paracentrotus" / "study.yaml"), r_available=True)


def test_every_listed_variable_counts_and_the_cas_of_copper_is_enough():
    assert "cu_speciation" in _off(analyses.evaluate_study(_spec(environment=("sst_daily",)), r_available=True))
    assert "thermal_legacy" not in _off(analyses.evaluate_study(_spec(environment=("sst_daily",)), r_available=True))
    two = analyses.evaluate_study(_spec(environment=("ph_monthly", "sst_daily")), r_available=True)        # the SST is not the first entry
    assert "thermal_legacy" not in _off(two) and not any("pH" in r for r in _state(two, "forecast")["reasons"])
    cas = analyses.evaluate_study(_spec(contaminant="cobre"), r_available=True)
    from climate_change_on_sea_urchins.study_spec import StudySpec
    spec = _spec()
    data = spec.model_dump(); data["responses"][0]["contaminant"] = {"name": "cobre", "cas": "7440-50-8"}
    with_cas = analyses.evaluate_study(StudySpec.model_validate(data), r_available=True)
    assert "cu_speciation" in _off(cas) and not any("copper" in r for r in _state(with_cas, "cu_speciation")["reasons"])


def test_the_analyses_that_need_a_split_date_are_these_two():
    # negative_control of the engine runs its trend and QLR without one (M1.9, ADR-0025)
    assert {a.id for a in ANALYSES if a.needs.split_date} == {"period_split", "cu_speciation"}


def test_a_variable_that_is_removed_from_the_catalogue_says_again_that_it_is_not_in_it_yet(monkeypatch):
    # every planned variable is in the catalogue now (M1.8): the clause is shown with one taken out
    assert _not_yet_in_the_catalogue() == []
    monkeypatch.delitem(catalog.CATALOG, "co2_monthly")
    assert _not_yet_in_the_catalogue() == ["co2"]
    why = " ".join(_reasons_of_one_needing_all_five(monkeypatch))
    assert "it needs CO2, and the study does not list it (it is not in the variable catalogue yet)" in why
