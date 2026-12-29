"""Step 2, advanced options (M1.9, ADR-0025): every choice of the study that the analyses of the engine read can be set in the app,
folded away by default. The defaults are the specification's, only what differs is written, the specification's errors are shown
under their option and stop the build, the options of an analysis that is off are greyed out with the reason and not written, and
the values come back when the step is drawn again. Through streamlit.testing from app.py, as test_step_response."""
from __future__ import annotations

import ast
import re
import typing

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import BaseModel

from climate_change_on_sea_urchins import analyses, glossary, landing, negative_control, panels, step_advanced as sa, step_response
from climate_change_on_sea_urchins.study_spec import (AnalysisSpec, ResponseCsvSourceSpec, ResponseSpec, StudySpec, load_study)
from test_step_response import (PKG, TEST_SERIES, _build, _code, _csv, _ctx, _errors, _fill_answers, _pick, _shown, _start_upload,
                                _study_dir, _trials, _upload, after_step1, _isolated)  # noqa: F401

PER_TRIAL = "One measurement (several in a month are averaged)"
AGGREGATED = "One value per month, already combined"


def _w(at, path):
    key = sa._key(path)
    for kind in (at.number_input, at.selectbox, at.text_input, at.multiselect, at.checkbox):
        found = [w for w in kind if w.key == key]
        if found:
            return found[0]
    raise AssertionError(f"no widget {key}")


def _opt(path):
    return next(o for o in sa.OPTIONS if o.path == path)


def _set(at, path, value):
    _w(at, path).set_value(value)
    return at.run()


def _ready(at, monkeypatch, text=None, **kw):
    """The upload branch with every question answered, the study not built yet."""
    _start_upload(at, monkeypatch, text or _csv(_trials()))
    _fill_answers(at, **kw)
    return at.run()


def _study(at) -> dict:
    return yaml.safe_load((_study_dir(at) / "study.yaml").read_text())


def _test_branch(at):
    _pick(at, "Where does the response series come from?", TEST_SERIES)
    return at.run()


def _generate(at):
    next(b for b in at.button if "Generate the test series" in b.label).click().run()
    return at


# --- folded away, in both ways ---------------------------------------------------------------------------------------

def test_the_options_are_folded_away_in_both_ways_and_grouped_by_the_sections_of_the_results(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    exp = [e for e in at.expander if e.label == sa.EXPANDER]
    assert len(exp) == 1 and exp[0].proto.expanded is False
    labels = [t.label for t in at.tabs]
    assert labels[0] == sa.GENERAL and labels[1:] == [s for s in panels.SECTIONS if s in labels[1:]]
    assert {o.section for o in sa.OPTIONS} == set(labels)
    at = _test_branch(at)
    assert [e.label for e in at.expander if e.label == sa.EXPANDER] == [sa.EXPANDER]


# --- the defaults are the specification's -------------------------------------------------------------------------------

def _spec_default(path):
    """The default of a path read straight from the models (independently of step_advanced)."""
    if path[:3] == ("analysis", "thermal_dose", "threshold"):
        return AnalysisSpec().thermal_dose.threshold.model_dump().get(path[-1])
    if path[0] == "analysis":
        node = AnalysisSpec().model_dump()
        for p in path[1:]:
            node = None if node is None else node[p]
        return node
    if path[1] == "source":
        return ResponseCsvSourceSpec.model_fields[path[2]].default
    if path[1] == "contaminant":
        return None
    return ResponseSpec.model_fields[path[1]].default


def test_every_widget_starts_from_the_default_of_the_specification(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch, rows=PER_TRIAL)
    checked = 0
    for opt in sa.OPTIONS:
        if opt.path[:2] == ("analysis", "forecast"):
            continue                       # off by default: the checkbox below
        default = _spec_default(opt.path)
        assert _w(at, opt.path).value == sa._to_widget(opt, default), opt.path
        checked += 1
    assert checked >= 35 and _w(at, ("analysis", "forecast")).value is False


def test_the_help_of_an_option_states_its_default_its_range_and_its_glossary_word(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    helps = {o.path: _w(at, o.path).help for o in sa.OPTIONS}
    alpha = AnalysisSpec.model_fields["alpha"]
    lo = next(m.ge for m in alpha.metadata if hasattr(m, "ge"))
    hi = next(m.le for m in alpha.metadata if hasattr(m, "le"))
    assert f"Default: {AnalysisSpec().alpha:g}." in helps[("analysis", "alpha")]
    assert f"Accepted: {lo:g} to {hi:g}." in helps[("analysis", "alpha")] and "Glossary: p value." in helps[("analysis", "alpha")]
    assert "Default: Not declared." in helps[("response", "split_date_basis")]
    assert all("Default:" in h for h in helps.values())
    assert _w(at, ("analysis", "alpha")).label.endswith(f"default {AnalysisSpec().alpha:g}")       # short defaults: in the label too
    assert _w(at, ("analysis", "sea", "bootstrap")).label.endswith(f"default {AnalysisSpec().sea.bootstrap}")


def test_the_glossary_words_sections_and_groups_exist():
    terms = dict(glossary.TERMS)
    for opt in sa.OPTIONS:
        assert opt.term is None or opt.term in terms, opt.term
        assert opt.section == sa.GENERAL or opt.section in panels.SECTIONS, opt.section
        assert opt.block is None or analyses.get(opt.block)


def _literal_values(annotation) -> set:
    if typing.get_origin(annotation) is typing.Literal:
        return set(typing.get_args(annotation))
    return {v for a in typing.get_args(annotation) for v in ({None} if a is type(None) else _literal_values(a))}


def test_a_choice_offers_every_value_the_specification_accepts_and_no_other():
    for opt in sa.OPTIONS:
        if opt.kind == "choice" and opt.model is not None:
            assert set(opt.choices) == _literal_values(opt.model.model_fields[opt.field].annotation), opt.path
    method = next(o for o in sa.OPTIONS if o.path[-1] == "method")
    assert set(method.choices) == {"climatology_mmm", "declared"}


# --- every field the analyses read has an option ---------------------------------------------------------------------------

def _models(annotation):
    """The pydantic models inside an annotation (unions, Annotated, lists)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for a in typing.get_args(annotation) for m in _models(a)]


def _leaves(model, prefix):
    for name, f in model.model_fields.items():
        subs = _models(f.annotation)
        if subs:
            for m in subs:
                yield from _leaves(m, prefix + (name,))
        else:
            yield prefix + (name,)


# what the analyses read on the response, besides `analysis` (study_spec), and what step 2 asks elsewhere or leaves out on purpose
RESPONSE_FIELDS = {("response", "split_date"), ("response", "split_date_basis"), ("response", "assay_water"),
                   ("response", "contaminant", "name"), ("response", "contaminant", "cas"),
                   ("response", "source", "control_columns"), ("response", "source", "control_label"),
                   ("response", "source", "control_unit"), ("response", "source", "tie_order")}


def test_every_field_of_the_analysis_part_and_of_the_response_that_the_analyses_read_has_an_option():
    covered = {tuple(p for p in o.path if not isinstance(p, int)) for o in [*sa.OPTIONS, *sa.forecast_options(["sst_daily"], 1)]}
    leaves = set(_leaves(AnalysisSpec, ("analysis",)))
    missing = sorted(l for l in leaves | RESPONSE_FIELDS if not any(c[:len(l)] == l for c in covered))
    assert not missing, missing
    assert len(leaves) >= 35


# --- only what differs is written ------------------------------------------------------------------------------------------

def test_with_the_defaults_the_study_is_the_one_step_2_always_wrote(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _build(at)
    assert not at.error, _errors(at) + _code(at)
    step1 = _ctx(at).data["step1"]
    a = {"delimiter": "comma (,)", "decimal": "point (12.5)", "date_format": "2020-01-31 (year-month-day)", "rows": PER_TRIAL,
         "date_col": "when", "value_col": "ec", "label": "Fertility", "unit": "ug/L", "nature": "An index",
         "adverse": "It goes down (decrease)", "ci_low": None, "ci_high": None}
    assert _study(at) == step_response.study_dict(step1, step_response.response_entry(a))
    assert "analysis" not in _study(at)


def test_only_the_options_that_differ_from_the_default_are_written(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("analysis", "alpha"), 0.01)
    _set(at, ("analysis", "mhw_lags", "ardl_response_lags"), 4)
    _set(at, ("analysis", "decomposition"), _opt(("analysis", "decomposition")).choices["multiplicative"])
    _set(at, ("analysis", "thermal_dose", "windows_months"), "24, 12")
    _set(at, ("analysis", "sea", "bootstrap"), AnalysisSpec().sea.bootstrap)        # typed again as it is: not written
    _set(at, ("analysis", "mhw_lags", "wavelet_band_months", 1), 10)
    _build(at)
    assert not at.error, _errors(at) + _code(at)
    assert _study(at)["analysis"] == {"alpha": 0.01, "mhw_lags": {"ardl_response_lags": 4, "wavelet_band_months": [2, 10]},
                                      "decomposition": "multiplicative", "thermal_dose": {"windows_months": [24, 12]}}
    spec = load_study(_study_dir(at) / "study.yaml")
    assert spec.analysis.thermal_dose.windows_months == [12, 24] and spec.analysis.sea.bootstrap == AnalysisSpec().sea.bootstrap


def test_the_test_series_carries_the_options_and_without_them_is_the_generators_study(after_step1, tmp_path):
    at = _test_branch(after_step1)
    _generate(at)
    assert not at.error and "analysis" not in _study(at)
    _set(at, ("analysis", "alpha"), 0.01)
    _set(at, ("response", "split_date"), "2015-01-01")
    _generate(at)
    assert not at.error, _errors(at) + _code(at)
    s = _study(at)
    assert s["analysis"] == {"alpha": 0.01} and s["responses"][0]["split_date"] == "2015-01-01"
    assert load_study(_study_dir(at) / "study.yaml").responses[0].imputation is None      # the test series declares none (B5b)


# --- the specification's errors -------------------------------------------------------------------------------------------

def _block_after(at, path):
    """The element drawn right after the widget of `path` (where its errors go)."""
    key = sa._key(path)
    for tab in at.tabs:
        kids = list(tab.children.values())
        for i, k in enumerate(kids):
            if getattr(k, "key", None) == key:
                return kids[i + 1]
    raise AssertionError(key)


def _texts(node) -> str:
    out = []
    for k in getattr(node, "children", {}).values():
        if hasattr(k, "value") and isinstance(k.value, str):
            out.append(k.value)
        out.append(_texts(k))
    return " ".join(out)


def test_a_value_the_specification_refuses_is_shown_under_its_option_and_the_study_is_not_built(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("analysis", "alpha"), 0.5)
    _set(at, ("analysis", "thermal_dose", "windows_months"), "18, 24")
    assert "less than or equal to 0.1" in _texts(_block_after(at, ("analysis", "alpha")))
    assert "whole years" in _texts(_block_after(at, ("analysis", "thermal_dose", "windows_months")))
    assert "less than or equal" not in _texts(_block_after(at, ("analysis", "seed")))
    _build(at)
    assert step_response.ADVANCED_ERROR.lower() in _errors(at) and not (_study_dir(at) / "study.yaml").exists()


def test_what_is_not_a_number_and_a_half_declared_range_of_years_are_said_under_the_field(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("analysis", "thermal_dose", "sensitivity_offsets_degC"), "-1; 0")
    _set(at, ("analysis", "annual", "years", 0), "2008")
    assert "separated by commas" in _texts(_block_after(at, ("analysis", "thermal_dose", "sensitivity_offsets_degC")))
    assert "Give both" in _texts(_block_after(at, ("analysis", "annual", "years", 1)))
    _set(at, ("analysis", "annual", "years", 1), "2005")
    assert "after the last" in _texts(_block_after(at, ("analysis", "annual", "years", 0)))


def test_a_typed_value_quoted_by_an_error_is_shown_as_code_not_markdown(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("response", "split_date"), "[x](http://evil.example)")
    assert any("[x](http://evil.example)" in c.value for c in at.code)
    assert "evil.example" not in " ".join(m.value for kind in (at.markdown, at.error, at.caption) for m in kind)


def test_a_name_with_markup_is_refused_like_the_name_of_the_response(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("response", "contaminant", "name"), "<b>copper</b>")
    _set(at, ("response", "contaminant", "cas"), "copper")
    assert "letters, digits" in _texts(_block_after(at, ("response", "contaminant", "name")))
    assert "7440-50-8" in _texts(_block_after(at, ("response", "contaminant", "cas")))


# --- an analysis that is off ---------------------------------------------------------------------------------------------

def test_the_options_of_an_analysis_that_is_off_are_greyed_out_with_the_reason_and_come_on_with_what_it_needs(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    basis = ("response", "split_date_basis")
    assert _w(at, basis).disabled and "it needs a split date, and the study declares none" in _shown(at)
    assert not _w(at, ("response", "split_date")).disabled
    _set(at, ("response", "split_date"), "2007-01-01")
    assert not _w(at, basis).disabled and "it needs a split date, and the study declares none" not in _shown(at)
    _set(at, basis, _opt(basis).choices["external"])
    for path in (("analysis", "forecast", "exogenous"), ("analysis", "forecast", "horizon_years"), ("response", "assay_water")):
        assert _w(at, path).disabled, path
    _build(at)
    assert not at.error, _errors(at) + _code(at)
    r = _study(at)["responses"][0]
    assert (r["split_date"], r["split_date_basis"]) == ("2007-01-01", "external") and "assay_water" not in r


def test_a_disabled_option_is_not_written_even_with_a_value():
    opt = next(o for o in sa.OPTIONS if o.path == ("analysis", "sea", "bootstrap"))
    assert sa.overrides([opt], {opt.path: 5000}, lambda o: False) == {}
    assert sa.overrides([opt], {opt.path: 5000}, lambda o: True) == {"analysis": {"sea": {"bootstrap": 5000}}}


def test_the_controls_are_offered_only_with_one_row_per_measurement_and_turn_the_analysis_on(after_step1, monkeypatch):
    df = _trials(n_months=80)
    rng = np.random.default_rng(3)
    df["c1"], df["c2"] = rng.normal(5, 1, len(df)).round(2), rng.normal(5, 1, len(df)).round(2)
    text = _csv(df)
    at = _ready(after_step1, monkeypatch, text, rows=AGGREGATED)
    cols = ("response", "source", "control_columns")
    assert _w(at, cols).disabled and "one row per measurement" in _shown(at)
    _pick(at, "What does one row of the file hold?", PER_TRIAL); at.run()
    assert not _w(at, cols).disabled and set(_w(at, cols).options) == {"c1", "c2"}       # not the date nor the value
    assert _w(at, ("response", "source", "control_label")).disabled
    _set(at, cols, ["c1", "c2"])
    _set(at, ("response", "source", "control_label"), "Malformed larvae")
    _set(at, ("response", "source", "control_unit"), "%")
    _build(at)
    assert not at.error, _errors(at) + _code(at)
    spec = load_study(_study_dir(at) / "study.yaml")
    src = spec.responses[0].source
    assert (src.control_columns, src.control_label, src.control_unit) == (["c1", "c2"], "Malformed larvae", "%")
    state = {s["id"]: s for s in analyses.evaluate_study(spec, r_available=True)}["negative_control"]
    assert state["status"] == "runs"


def test_the_forecast_can_be_asked_for_with_declared_scenarios(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("analysis", "forecast"), True)
    assert not _w(at, ("analysis", "forecast", "exogenous")).disabled
    assert "This is needed." in _texts(_block_after(at, ("analysis", "forecast", "exogenous")))      # asked for, not yet declared
    _set(at, ("analysis", "forecast", "exogenous"), ["sst_daily"])
    _set(at, ("analysis", "forecast", "scenarios", 0, "name"), "Warmer")
    _set(at, ("analysis", "forecast", "scenarios", 0, "source"), "A regional projection")
    _build(at)                                            # the change per decade is missing: said under it, not built
    assert step_response.ADVANCED_ERROR.lower() in _errors(at)
    assert "change per decade" in _texts(_block_after(at, ("analysis", "forecast", "scenarios", 0, "deltas_per_decade", "sst_daily")))
    _set(at, ("analysis", "forecast", "scenarios", 0, "deltas_per_decade", "sst_daily"), "0.3")
    _build(at)
    assert not at.error, _errors(at) + _code(at)
    f = _study(at)["analysis"]["forecast"]
    assert f == {"exogenous": ["sst_daily"], "scenarios": [{"name": "Warmer", "source": "A regional projection",
                                                            "deltas_per_decade": {"sst_daily": 0.3}}]}
    spec = load_study(_study_dir(at) / "study.yaml")
    assert {s["id"]: s for s in analyses.evaluate_study(spec, r_available=True)}["forecast"]["status"] == "runs"


# --- the values come back ------------------------------------------------------------------------------------------------

SAMPLES = {
    ("analysis", "alpha"): 0.01, ("analysis", "max_lag_months"): 18, ("analysis", "seed"): 7,
    ("analysis", "decomposition"): "multiplicative", ("analysis", "mhw_lags", "ardl_response_lags"): 2,
    ("analysis", "mhw_lags", "warm_season_months"): [12, 1, 2], ("analysis", "mhw_lags", "ccm_embedding", "E"): 4,
    ("analysis", "mhw_lags", "ccm_embedding", "tau"): 2, ("analysis", "mhw_lags", "wavelet_band_months", 0): 3,
    ("analysis", "mhw_lags", "wavelet_band_months", 1): 12, ("analysis", "mhw_lags", "wavelet_surrogates"): 499,
    ("analysis", "mhw_lags", "ml_permutation_repeats"): 10, ("analysis", "sea", "lags_before_months"): 3,
    ("analysis", "sea", "bootstrap"): 499, ("analysis", "annual", "years", 0): 2005, ("analysis", "annual", "years", 1): 2020,
    ("analysis", "annual", "min_response_months"): 4, ("analysis", "annual", "max_lag_years"): 2,
    ("analysis", "annual", "year_start_month"): 7,
    ("analysis", "dlnm", "exposure"): "mhw_days", ("analysis", "dlnm", "var_df"): 4, ("analysis", "dlnm", "lag_df"): 4,
    ("analysis", "dlnm", "surrogates"): 99, ("response", "split_date"): "2012-06-01",
    ("response", "split_date_basis"): "estimated_from_this_series", ("response", "source", "control_columns"): ["c1"],
    ("response", "source", "control_label"): "Malformed larvae", ("response", "source", "control_unit"): "%",
    ("analysis", "breaks", "negative_control_qlr_trims"): [0.1, 0.2],
    ("analysis", "correlations", "response_presmoothing_months"): 12, ("analysis", "breaks", "bootstrap"): 1999,
    ("response", "source", "tie_order"): "none", ("analysis", "thermal_dose", "threshold", "method"): "declared",
    ("analysis", "thermal_dose", "threshold", "offset_degC"): 0.0,
    ("analysis", "thermal_dose", "threshold", "value_degC"): 24.5, ("analysis", "thermal_dose", "threshold", "source"): "A paper",
    ("analysis", "thermal_dose", "windows_months"): [12, 48], ("analysis", "thermal_dose", "min_window_coverage"): 0.9,
    ("analysis", "thermal_dose", "sensitivity_offsets_degC"): [-1.0, 0.0, 1.0], ("response", "contaminant", "name"): "copper",
    ("response", "contaminant", "cas"): "7440-50-8", ("response", "assay_water"): "site_natural_seawater",
    ("analysis", "forecast"): True, ("analysis", "forecast", "exogenous"): ["sst_daily"],
    ("analysis", "forecast", "training_start"): "2006-01-01", ("analysis", "forecast", "horizon_years"): 5,
    ("analysis", "forecast", "scenarios", 0, "name"): "Warmer", ("analysis", "forecast", "scenarios", 0, "source"): "A projection",
    ("analysis", "forecast", "scenarios", 0, "deltas_per_decade", "sst_daily"): 0.25,
}


def test_every_option_goes_into_the_study_and_comes_back_from_it_unchanged():
    options = [*sa.OPTIONS, *sa.forecast_options(["sst_daily"], 1)]
    assert {o.path for o in options} == set(SAMPLES)
    for o in options:
        if o.path != ("analysis", "thermal_dose", "threshold", "offset_degC"):
            assert SAMPLES[o.path] != sa.default_of(o), o.path              # a sample that differs, or nothing would be written
    base = step_response.study_dict({"baseline": (2003, 2012), "site": {"id": "s", "name": "S", "lat": 43.4, "lon": 10.4,
                                                                         "bbox_delta": 0.1}, "variables": {}},
                                    step_response.stand_in("per_trial"))
    ov = sa.overrides(options, SAMPLES, lambda o: True)
    study = sa.apply(base, ov)
    spec = StudySpec.model_validate(yaml.safe_load(yaml.safe_dump(study)))
    assert spec.analysis.dlnm.exposure == "mhw_days" and spec.responses[0].assay_water == "site_natural_seawater"
    back = sa.values_from_study(yaml.safe_load(yaml.safe_dump(study)))
    for o in options:
        if o.path == ("analysis", "thermal_dose", "threshold", "offset_degC"):
            continue                                      # a declared threshold has no offset
        assert back[sa._key(o.path)] == sa._to_widget(o, SAMPLES[o.path]), o.path
        assert sa._from_widget(o, back[sa._key(o.path)]) == SAMPLES[o.path], o.path


def test_the_values_come_back_when_the_step_is_drawn_again(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("analysis", "alpha"), 0.02)
    _set(at, ("analysis", "mhw_lags", "warm_season_months"), "July, August, September")
    _build(at)
    assert not at.error, _errors(at) + _code(at)
    _upload(monkeypatch, _csv(_trials(seed=5)))           # another file: the questions start again from what the file settles
    at.run()                                              # (its separator, ADR-0017 amendment), so the options are drawn at once
    assert _w(at, ("analysis", "alpha")).value == 0.02
    _fill_answers(at); at.run()
    assert _w(at, ("analysis", "alpha")).value == 0.02                                    # from the session
    _upload(monkeypatch, _csv(_trials(seed=6)))
    at.run()
    del _ctx(at).data[sa.VALUES_KEY]                      # nothing in the session: read back from study.yaml
    _fill_answers(at); at.run()
    assert _w(at, ("analysis", "alpha")).value == 0.02
    assert _w(at, ("analysis", "mhw_lags", "warm_season_months")).value == "July, August, September"


# --- the landing page and the guards -------------------------------------------------------------------------------------

def test_the_forecast_card_says_where_to_ask_for_it():
    assert "Advanced options" in landing.ANALYSIS_LINES["forecast"]
    assert "Advanced options" in sa.EXPANDER


@pytest.mark.parametrize("forbidden", [r"\bos\.environ\b", r"\bgetenv\b", r"st\.cache", r"\bprint\(", r"logging", r"\bunsafe_allow_html\b",
                                       r"yaml\.load\(", r"\beval\(", r"\bexec\("])
def test_the_options_read_no_environment_cache_nothing_and_load_no_unsafe_yaml(forbidden):
    tree = ast.parse((PKG / "step_advanced.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    assert not re.search(forbidden, ast.unparse(tree)), forbidden


def test_the_options_do_not_read_the_loaded_study():
    from test_app_entry import FORBIDDEN, _names
    assert not (_names(PKG / "step_advanced.py") & FORBIDDEN)


# --- review of PR #105 -----------------------------------------------------------------------------------------------------

def test_the_help_of_the_significance_level_names_what_stays_at_005():
    h = sa.help_text(_opt(("analysis", "alpha")))
    for part in ("step 3", "test series", "stationarity"):
        assert part in h, part
    assert "0.05" in h and "every section" not in h
    assert "corrections for multiple tests" in h                 # the methodologist, 26/12: what the study's alpha drives
    assert "independent of the study" in h and "KPSS p is tabulated only between 0.01 and 0.10" in h


@pytest.mark.parametrize("branch", ["file", "test"])
def test_changing_an_option_after_the_build_flags_the_study_as_not_matching(after_step1, monkeypatch, branch):
    if branch == "file":
        at = _ready(after_step1, monkeypatch)
        _build(at)
    else:
        at = _generate(_test_branch(after_step1))
    assert not at.error and "answers changed since" not in _shown(at)
    _set(at, ("analysis", "seed"), 5)
    assert "answers changed since" in _shown(at)


def test_a_forecast_with_two_scenarios_is_read_back_with_both():
    base = step_response.study_dict({"baseline": (2003, 2012), "site": {"id": "s", "name": "S", "lat": 43.4, "lon": 10.4,
                                                                         "bbox_delta": 0.1}, "variables": {}},
                                    step_response.stand_in("per_trial"))
    study = sa.apply(base, {"analysis": {"forecast": {"exogenous": ["sst_daily"], "scenarios": [
        {"name": "A", "source": "x", "deltas_per_decade": {"sst_daily": 0.1}},
        {"name": "B", "source": "y", "deltas_per_decade": {"sst_daily": 0.4}}]}}})
    back = sa.values_from_study(study)
    assert back[sa.SCENARIOS_KEY] == 2
    assert back[sa._key(("analysis", "forecast", "scenarios", 1, "name"))] == "B"
    assert back[sa._key(("analysis", "forecast", "scenarios", 1, "deltas_per_decade", "sst_daily"))] == "0.4"


def test_the_default_windows_typed_in_another_order_are_not_written():
    opt = _opt(("analysis", "thermal_dose", "windows_months"))
    shuffled = list(reversed(AnalysisSpec().thermal_dose.windows_months))
    assert shuffled != AnalysisSpec().thermal_dose.windows_months
    assert sa.overrides([opt], {opt.path: shuffled}, lambda o: True) == {}


@pytest.mark.parametrize("typed", ["nan", "inf", "1e400", "1_0", "-inf"])
def test_a_number_that_is_not_finite_or_not_plainly_written_is_refused(typed):
    for path in (("analysis", "thermal_dose", "threshold", "value_degC"), ("analysis", "thermal_dose", "sensitivity_offsets_degC")):
        with pytest.raises(sa._Bad):
            sa._from_widget(_opt(path), typed if path[-1] == "value_degC" else f"0, {typed}")
    with pytest.raises(sa._Bad):
        sa._from_widget(_opt(("analysis", "annual", "years", 0)), "2_005")


def test_a_decimal_comma_in_a_single_number_is_refused_with_the_point_asked_for():
    with pytest.raises(sa._Bad, match="point"):
        sa._from_widget(_opt(("analysis", "thermal_dose", "threshold", "value_degC")), "24,5")
    assert sa._from_widget(_opt(("analysis", "thermal_dose", "threshold", "value_degC")), "24.5") == 24.5
    assert sa._from_widget(_opt(("analysis", "thermal_dose", "sensitivity_offsets_degC")), "-0.5, 0, 0.5") == [-0.5, 0.0, 0.5]


def test_a_number_with_many_digits_comes_back_unchanged():
    for path, v in ((("analysis", "thermal_dose", "threshold", "value_degC"), 24.1234567891),
                    (("analysis", "thermal_dose", "sensitivity_offsets_degC"), [-1.23456789, 0.0])):
        o = _opt(path)
        assert sa._from_widget(o, sa._to_widget(o, v)) == v, path


def test_the_control_columns_survive_a_visit_to_the_test_series(after_step1, monkeypatch):
    df = _trials(n_months=80)
    df["c1"] = np.random.default_rng(1).normal(5, 1, len(df)).round(2)
    at = _ready(after_step1, monkeypatch, _csv(df))
    cols = ("response", "source", "control_columns")
    _set(at, cols, ["c1"])
    at = _test_branch(at)
    assert _w(at, cols).disabled
    _pick(at, "Where does the response series come from?", step_response.SOURCE_UPLOAD); at.run()
    _fill_answers(at); at.run()
    assert _w(at, cols).value == ["c1"]


def test_an_error_opens_the_options_and_is_named_with_its_section_at_the_top(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch)
    _set(at, ("analysis", "thermal_dose", "windows_months"), "18")
    at.run()
    exp = next(e for e in at.expander if e.label == sa.EXPANDER)
    assert exp.proto.expanded is True
    assert "Heat dose › Windows of the dose" in _texts(exp)


def test_the_copper_group_lists_every_condition_and_says_which_the_answers_miss(after_step1, monkeypatch):
    at = _ready(after_step1, monkeypatch, adverse="It goes up (increase)", unit="cells")
    shown = _shown(at)
    for words in ("copper", "natural sea water of the site", "lower value", "concentration", "pH", "salinity", "split date",
                  "alkalinity"):
        assert words in shown, words
    assert "a higher value is worse" in shown and "not a concentration" in shown
    assert analyses.CU_ALKALINITY_NOTE in shown and "fixed value for Mediterranean" not in shown     # #103: it runs anywhere


def test_the_help_texts_named_in_the_review():
    assert "Correlations" in sa.help_text(_opt(("analysis", "decomposition")))
    assert "piecewise cubic" in sa.help_text(_opt(("analysis", "dlnm", "lag_df")))
    assert "degC" not in " ".join(o.label for o in sa.forecast_options(["sst_daily"], 1))
    assert "pairs at the start" in sa.help_text(_opt(("analysis", "max_lag_months")))
    assert analyses.COPPER_CAS in sa.help_text(_opt(("response", "contaminant", "cas")))


def test_with_the_test_series_a_longest_lag_below_the_known_lag_is_warned(after_step1):
    at = _test_branch(after_step1)
    next(n for n in at.number_input if n.label == "Lag (months)").set_value(5).run()
    _set(at, ("analysis", "max_lag_months"), 4)
    assert any("known lag" in w.value for w in at.warning)
    _set(at, ("analysis", "max_lag_months"), 6)
    assert not any("known lag" in w.value for w in at.warning)


def test_a_starting_value_other_than_the_default_is_shown_and_only_a_change_from_it_is_written():
    opt = _opt(("response", "split_date"))
    start = {opt.path: "2015-01-01"}
    assert sa.overrides([opt], {opt.path: "2015-01-01"}, lambda o: True, start) == {}
    assert sa.overrides([opt], {opt.path: "2016-01-01"}, lambda o: True, start) == {"response": {"split_date": "2016-01-01"}}
    assert sa.overrides([opt], {opt.path: None}, lambda o: True, start) == {"response": {"split_date": None}}


# --- the methodologist's decisions of 26/12 (PROVISIONAL) ------------------------------------------------------------

CONTROLS = ("response", "source", "control_columns")
CHOSEN = "The control value of each assay is the mean of the chosen columns it has; an assay with none is left out."


def test_the_help_of_the_controls_says_what_they_are_and_what_not_and_its_minimum_is_the_analysis_constant():
    h = sa.help_text(_opt(CONTROLS))
    for words in ("each row of your file is one assay", "negative control of that same assay", "without the contaminant",
                  "Do not choose replicates of the response, covariates or concentrations", "drift or jump over the years",
                  "a quality check of the assay, not a result about the environment",
                  f"at least {negative_control.MIN_TRIALS} assays with a control"):
        assert words in h, words
    assert "negative_control.MIN_TRIALS" in (PKG / "step_advanced.py").read_text()          # read from the constant, not typed


def test_with_control_columns_chosen_the_page_says_how_the_control_value_is_made(after_step1, monkeypatch):
    df = _trials(n_months=80)
    df["c1"] = np.random.default_rng(1).normal(5, 1, len(df)).round(2)
    at = _ready(after_step1, monkeypatch, _csv(df))
    assert CHOSEN not in _shown(at)
    at = _set(at, CONTROLS, ["c1"])
    assert CHOSEN in _shown(at)


def test_a_control_column_that_is_not_numeric_is_refused_under_its_option(after_step1, monkeypatch):
    df = _trials(n_months=80)
    rng = np.random.default_rng(2)
    df["c1"] = rng.normal(5, 1, len(df)).round(2)
    df["note"] = ["ok"] * len(df)
    at = _ready(after_step1, monkeypatch, _csv(df))
    at = _set(at, CONTROLS, ["c1", "note"])
    under = _texts(_block_after(at, CONTROLS))
    assert "'note'" in under and "is not a number" in under and "line 2" in under and "'c1'" not in under
    assert "Before / after › Columns of the negative controls" in _shown(at)
    _build(at)
    assert step_response.ADVANCED_ERROR.lower() in _errors(at) and not (_study_dir(at) / "study.yaml").exists()
    at = _set(at, CONTROLS, ["c1"])
    assert "is not a number" not in _shown(at)
    _build(at)
    assert not at.error, _errors(at) + _code(at)


def test_the_r_options_are_off_with_the_reason_where_rscript_is_missing_and_as_today_where_it_is(after_step1, monkeypatch):
    paths = [o.path for o in sa.OPTIONS if o.block == "dlnm"]
    monkeypatch.setattr(sa, "_rscript", lambda: None)
    at = _ready(after_step1, monkeypatch)
    assert all(_w(at, p).disabled for p in paths)
    assert sa.R_MISSING in _shown(at) and analyses.R_REASON not in _shown(at)
    monkeypatch.setattr(sa, "_rscript", lambda: "/usr/bin/Rscript")
    at.run()
    assert not any(_w(at, p).disabled for p in paths)
    assert sa.R_MISSING not in _shown(at) and "It runs only on a server with R" in _shown(at)


def test_the_r_check_asks_for_rscript_on_the_path(monkeypatch):
    asked = []
    monkeypatch.setattr(sa.shutil, "which", lambda name: asked.append(name) or None)
    assert sa._rscript() is None and asked == ["Rscript"]
    assert sa.R_MISSING == ("it needs R (≥ 4.4) with the packages dlnm and mgcv, which this server does not have; it runs when "
                            "the app is installed on a computer that has them")
