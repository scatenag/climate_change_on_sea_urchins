"""The charts, tables and texts of the generic app after the UX review of 27/12: one formatter for p values, one key of colours and
marks, units and words instead of column names, legends that nothing sits on, previews on their own scale, the contrast of the
theme's colours, and the texts of the steps that said a wrong or doubled thing. No number of the analyses is touched: these tests
read figures, tables and sentences built from fixed values, and one demo run end to end."""
from __future__ import annotations

import colorsys
import importlib
import io
import itertools
import json
import os
import re
import tomllib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pyarrow as pa
import pytest
from plotly.colors import get_colorscale

from climate_change_on_sea_urchins import app_entry, catalog, chrome, demo, own_data, step_response, step_run, step_site
from climate_change_on_sea_urchins.panels import (correlations, data as data_panel, dlnm, mhw_analysis, mhw_lag_extra, mhw_robustness,
                                                  period_split, stationarity, theme, thermal_legacy)

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"


# --- WCAG 2.1 contrast of the theme ----------------------------------------------------------------------------------

def _luminance(color: str) -> float:
    rgb = [int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_the_contrast_ratio_is_the_wcag_one():
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


def test_the_theme_background_is_the_one_of_the_app():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    assert theme.BACKGROUND.lower() == config["theme"]["backgroundColor"].lower()


@pytest.mark.parametrize("name", ["SEA", "IMPUTED", "PASS", "NOT_PASS_LINE", "OCEAN", "RESPONSE", "DESCRIPTIVE"])
def test_a_colour_that_carries_a_meaning_has_3_to_1_against_the_page(name):
    assert contrast(getattr(theme, name), theme.BACKGROUND) >= 3.0, name


STATES = ("PASS", "PASS_LIGHT", "NOT_PASS")        # passes, passes with a reading mark, does not pass


def test_the_three_states_of_the_key_differ_by_1_5_to_1_from_each_other():
    for a, b in itertools.combinations(STATES, 2):
        assert contrast(getattr(theme, a), getattr(theme, b)) >= 1.5, (a, b)


def test_each_mark_of_the_key_keeps_3_to_1_with_its_outline():
    for name in STATES:
        fill = getattr(theme, name)
        marker = theme.state_marker([fill])
        line = marker["line"]["color"][0]
        assert marker["color"] == [fill] and line == theme.OUTLINE[fill]
        assert max(contrast(fill, theme.BACKGROUND), contrast(line, theme.BACKGROUND)) >= 3.0, name


def _hls(color: str) -> tuple[float, float]:
    """Hue (degrees) and saturation of '#rrggbb' or 'rgb(r,g,b)'."""
    rgb = ([int(x) / 255 for x in re.findall(r"\d+", color)] if color.startswith("rgb") else
           [int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    h, _, sat = colorsys.rgb_to_hls(*rgb)
    return h * 360, sat


def _far_in_hue(a: str, b: str, degrees: float = 30) -> bool:
    (ha, sa), (hb, sb) = _hls(a), _hls(b)
    return sa < 0.15 or sb < 0.15 or min(abs(ha - hb), 360 - abs(ha - hb)) >= degrees     # a grey has no hue


def test_the_pass_hue_is_in_neither_end_of_the_diverging_scale_nor_among_the_colours_of_the_series():
    others = [c for _, c in get_colorscale(theme.DIVERGING)] + list(theme.VARIABLE_COLORS.values())
    for name in ("PASS", "PASS_LIGHT"):
        for other in others:
            assert _far_in_hue(getattr(theme, name), other), (name, other)


def test_the_captions_have_4_5_to_1_and_the_page_uses_that_colour():
    assert contrast(theme.CAPTION, theme.BACKGROUND) >= 4.5
    rule = re.search(r'\[data-testid="stCaptionContainer"\][^{]*\{\{?([^}]*)\}', chrome.CSS)
    assert rule and theme.CAPTION in rule.group(1) and "opacity: 1" in rule.group(1)


# --- one formatter for p values --------------------------------------------------------------------------------------

@pytest.mark.parametrize("p, shown", [(6e-21, "< 0.001"), (0.000999, "< 0.001"), (0.001, "0.001"), (0.012345, "0.0123"),
                                      (0.5, "0.5"), (1.0, "1"), (float("nan"), "—"), (None, "—")])
def test_a_p_value_is_less_than_0_001_or_three_significant_digits(p, shown):
    assert theme.p_text(p) == shown


@pytest.mark.parametrize("p", [None, float("nan"), pd.NA])
def test_a_missing_p_in_a_sentence_is_not_computed(p):
    assert theme.fmt_p(p) == "not computed"


def _displayed(view) -> pd.DataFrame:
    """What a Styler shows, cell by cell, as text."""
    sep = "\x1f"
    lines = view.to_string(delimiter=sep).strip("\n").split("\n")
    return pd.DataFrame([x.split(sep)[1:] for x in lines[1:]], columns=lines[0].split(sep)[1:])


def test_the_p_columns_of_a_table_are_shown_readable_and_stay_numbers():
    frame = pd.DataFrame({"lag": [1, 2], "pairs": [30, 30], "p": [6e-21, 0.04], "p_bh": [1e-5, 0.123456], "ADF p": [0.2, float("nan")],
                          "partial_p": [0.5, None], "boot_p025": [0.1, 0.2], "period used": ["a", "b"], "r": [0.123456, -0.5]})
    view = theme.styled(frame)
    shown = _displayed(view)
    assert shown["p"].tolist() == ["< 0.001", "0.04"] and shown["p_bh"].tolist() == ["< 0.001", "0.123"]
    assert shown["ADF p"].tolist() == ["0.2", "—"] and shown["partial_p"].tolist() == ["0.5", "—"]
    assert shown["lag"].tolist() == ["1", "2"] and shown["period used"].tolist() == ["a", "b"]
    assert "—" not in shown["boot_p025"].tolist()                                             # not a p column
    for c in ("p", "p_bh", "ADF p", "partial_p"):                                             # they sort as numbers
        assert pd.api.types.is_float_dtype(view.data[c]), c
    assert frame["p"].tolist() == [6e-21, 0.04]                                              # the frame itself is not changed
    assert _displayed(theme.styled(frame, p_missing="not computable"))["ADF p"].tolist() == ["0.2", "not computable"]


def _ccf():
    return pd.DataFrame({"lag": [0, 1, 2, 3, 4, 5], "n": [30] * 5 + [3], "spearman_r": [0.1, -0.5, 0.45, 0.3, -0.35, float("nan")],
                         "r_toward_adverse": [-0.1, 0.5, -0.45, -0.3, 0.35, float("nan")],
                         "p_value": [0.5, 6e-21, 0.004, 0.01, 0.009, float("nan")],
                         "p_bh": [0.5, 3e-20, 0.006, 0.012, 0.011, float("nan")],
                         "echo_check": [None, "kept", "kept", "echo", "not checked", None], "echo_of": [None, None, None, 2, None, None]})


RUN_NOT_PERFORMED = {"tests": {"not_performed": [{"lag": 5, "n": 3, "reason": "fewer than 10 pairs (3)"}]}}


def test_the_table_of_step_3_keeps_numbers_shows_readable_p_values_and_the_reason_of_run_json():
    view = step_run.result_view(_ccf(), RUN_NOT_PERFORMED)
    assert pd.api.types.is_float_dtype(view.data["p"]) and pd.api.types.is_float_dtype(view.data["p corrected"])
    shown = _displayed(view)
    assert shown["p"].tolist()[:3] == ["0.5", "< 0.001", "0.004"] and shown["p corrected"].tolist()[1] == "< 0.001"
    assert shown["p"].tolist()[5] == shown["p corrected"].tolist()[5] == "—"                  # the reason is in "passes"
    assert shown["passes"].tolist()[5] == "— (fewer than 10 pairs (3))"
    assert shown["r"].tolist()[1] == "-0.50"
    assert not any("e-" in v or "0.0000" in v for v in shown["p"])


def test_a_lag_not_tested_says_the_reason_of_run_json_and_falls_back_without_one():
    assert step_run.not_tested_text(5, RUN_NOT_PERFORMED) == "— (fewer than 10 pairs (3))"
    assert step_run.not_tested_text(5, {"tests": {"not_performed": [{"lag": 5, "n": 3}]}}) == step_run.NOT_TESTED
    assert step_run.not_tested_text(4, RUN_NOT_PERFORMED) == step_run.NOT_TESTED == "— (too few pairs)"
    assert step_run.not_tested_text(5, None) == step_run.NOT_TESTED


# --- texts of the steps ------------------------------------------------------------------------------------------------

def test_the_running_message_says_running_once():
    for step in ("analysis:stationarity", "correlate", None):
        assert f"Running: {step_run.step_words(step)}".lower().count("running") == 1, step


def test_a_found_lag_is_said_without_repeating_its_number():
    verdict = {"known_lag": 3, "recovered": True, "top_lag": 3, "r_toward_adverse_at_lag": 0.4, "p_bh_at_lag": 0.001,
               "lags_significant_after_bh": [3]}
    text = step_run.describe_verdict(verdict)
    assert "lag 3 = 3" not in text and "at lag 3" in text and "known lag" in text


def test_the_last_hint_of_the_tour_speaks_of_the_known_lag_only_for_a_test_series():
    done = ("done", "done", "done")
    for kind in ({}, {"is_real": True}, {"is_demo": True}):
        assert own_data.KNOWN_LAG_HINT in own_data.tour_hint(done, **kind), kind
        hint = own_data.tour_hint(done, **kind, known_lag=False)
        assert own_data.KNOWN_LAG_HINT not in hint and "known lag" not in hint and "Guided example, done" in hint, kind


def test_the_page_passes_the_kind_of_series_to_the_hint():
    source = (PKG / "own_data.py").read_text()
    assert re.search(r'known_lag=\(ctx\.data\.get\("step2"\) or \{\}\)\.get\("kind"\) == "test"', source)


def test_a_single_choice_of_source_is_selected_and_two_are_not():
    assert step_response.source_index([step_response.SOURCE_TEST]) == 0
    assert step_response.source_index([step_response.SOURCE_UPLOAD, step_response.SOURCE_TEST]) is None


# --- tables: no None, units and plain words -------------------------------------------------------------------------

def test_the_provenance_of_synthetic_data_has_no_none_and_says_why_there_is_no_grid():
    run = {"download_manifest": {"catalog_id": "sst_daily", "product": dict(demo.PRODUCT), "dataset": {"id": None},
                                 "period": {"obtained": {"start": "1991-01-01", "end": "2025-12-31"}}}}
    table = data_panel.provenance(run)
    values = [str(v) for v in table.iloc[0].tolist()]
    assert "None" not in values and "nan" not in values
    assert "synthetic" in table.iloc[0]["resolution"] and table.iloc[0]["resolution"].startswith("—")


def test_the_stationarity_table_puts_the_verdict_first_in_words_and_says_why_a_series_is_not_tested():
    results = [{"variable": "Temperature", "n": 420, "first": "1991-01", "last": "2025-12", "adf_p": 0.000604, "kpss_p": 0.0775,
                "conclusion": "stationary"},
               {"variable": "Synthetic response", "n": 13, "first": "2011-11", "last": "2012-11",
                "error": "fewer than 48 consecutive months"},
               {"variable": "mhw_days", "n": 420, "first": "1991-01", "last": "2025-12", "adf_p": 3e-9, "kpss_p": None,
                "conclusion": "uncertain"}]
    t = stationarity.table(results, "Synthetic response", "µg/L")
    assert t.columns[0] == "verdict" and t["verdict"].tolist()[0] == "stationary"
    assert t["verdict"].tolist()[1] == "not tested: fewer than 48 consecutive months"
    shown = _displayed(theme.styled(t))
    assert shown["ADF p"].tolist() == ["< 0.001", "—", "< 0.001"] and shown["KPSS p"].tolist() == ["0.0775", "—", "—"]
    assert pd.api.types.is_float_dtype(t["ADF p"])
    assert t["series"].tolist() == ["Temperature (°C)", "Synthetic response (µg/L)", "Heatwave days (days)"]
    assert "None" not in shown.to_numpy().ravel().tolist() and "nan" not in shown.to_numpy().ravel().tolist()
    assert "mhw_days" not in stationarity.summary(results) and "Heatwave days" in stationarity.summary(results)


def test_the_heatwaves_of_step_1_show_dates_plain_names_and_the_unit_of_the_catalogue():
    events = pd.DataFrame({"start_date": pd.to_datetime(["2025-12-15", "2024-07-01"]), "end_date": pd.to_datetime(["2025-12-24", "2024-07-09"]),
                           "duration_days": [10, 9], "intensity_max": [2.345, 1.2], "intensity_mean": [1.1, 0.8], "category": ["Strong", "Moderate"]})
    t = step_site.events_table(events)
    assert t["start"].tolist() == ["2025-12-15", "2024-07-01"] and t["end"].tolist()[0] == "2025-12-24"
    assert "duration (days)" in t.columns and "peak (°C above the threshold)" in t.columns
    assert not [c for c in t.columns if "_" in c]
    assert "00:00:00" not in " ".join(t.astype(str).to_numpy().ravel())


@pytest.mark.parametrize("feature, words", [("mhw_peak_lag3", "peak intensity, 3 months before (°C)"),
                                            ("mhw_days_lag0", "heatwave days, the same month (days)"),
                                            ("mhw_days_lag1", "heatwave days, 1 month before (days)"),
                                            ("time_index", "time (years since the first month)"),
                                            ("month_sin", "season (sine of the month)")])
def test_a_feature_of_the_random_forest_is_said_in_words(feature, words):
    assert theme.feature_name(feature) == words


def test_the_importance_chart_names_its_features_in_words():
    imp = pd.DataFrame({"feature": ["mhw_peak_lag3", "time_index", "month_sin", "mhw_days_lag0"],
                        "permutation_importance": [0.3, 0.2, 0.1, 0.05]})
    labels = list(mhw_robustness.importance_figure(imp).data[0].y)
    assert "peak intensity, 3 months before (°C)" in labels and "time (years since the first month)" in labels
    assert not [x for x in labels if "_" in x]


@pytest.mark.parametrize("column, unit", [("CO2", "µatm"), ("O2", "mmol/m³"), ("Temperature", "°C"), ("Salinity", "PSU"),
                                          ("pH", ""), ("mhw_days", "days"), ("mhw_peak_intensity", "°C")])
def test_the_unit_of_a_column_comes_from_the_catalogue_or_the_dataset(column, unit):
    assert theme.column_unit(column) == unit


def test_a_dimensionless_unit_is_not_shown_as_1():
    assert theme.with_unit("Synthetic response", "1") == "Synthetic response"
    assert theme.with_unit("EC50", "µg/L") == "EC50 (µg/L)"
    assert theme.column_unit("response", "1") == ""


def test_the_environment_panels_carry_their_units():
    monthly = pd.DataFrame({"Datetime": pd.date_range("2000-01-01", periods=24, freq="MS"), "CO2": range(24), "O2": range(24),
                            "pH": [8.05 + i / 1000 for i in range(24)]})
    titles = [a.text for a in data_panel.variables_figure(monthly, ["CO2", "O2", "pH"]).layout.annotations]
    assert titles == ["CO2 (µatm)", "O2 (mmol/m³)", "pH"]


def test_the_response_axis_has_no_unit_1():
    monthly = pd.DataFrame({"Datetime": pd.date_range("2000-01-01", periods=3, freq="MS"), "response": [1.0, 2.0, 3.0],
                            "response_imputed": [False, True, False], "response_ci_upper": [float("nan")] * 3,
                            "response_ci_lower": [float("nan")] * 3})
    assert data_panel.response_figure(monthly, "Synthetic response", "1").layout.yaxis.title.text == "Synthetic response"


# --- charts: one key of colours and marks, one diverging scale -------------------------------------------------------

def test_the_lags_of_step_3_use_the_key_of_the_theme():
    fig = step_run.ccf_figure(_ccf(), adverse_direction="decrease", known_lag=2)
    by = {t.marker.color[0]: t for t in fig.data}
    assert set(by[theme.PASS].x) == {1, 2} and list(by[theme.PASS].text) == [theme.STAR, theme.STAR]
    light = [t for t in fig.data if t.marker.color[0] == theme.PASS_LIGHT]
    assert {tuple(t.text) for t in light} == {(theme.ECHO,), (theme.UNCHECKED,)}
    assert set(by[theme.NOT_PASS].x) == {0} and not by[theme.NOT_PASS].text
    for t in fig.data:                                                   # each bar outlined as its state says
        assert list(t.marker.line.color) == [theme.OUTLINE[c] for c in t.marker.color]


def test_the_heatwave_lag_chart_uses_the_same_key():
    diff = _ccf().assign(min_detectable_r=0.3)
    bars = mhw_analysis.profile_figure(diff.iloc[:5], diff.iloc[:5], 0.05, None).data[0]
    assert list(bars.marker.color) == [theme.NOT_PASS, theme.PASS, theme.PASS, theme.PASS_LIGHT, theme.PASS_LIGHT]
    assert list(bars.text) == ["", theme.STAR, theme.STAR, theme.ECHO, theme.UNCHECKED]


def test_the_robustness_lag_chart_uses_the_same_key():
    t = pd.DataFrame({"lag": [0, 1], "r": [0.1, 0.5], "p_bh": [0.5, 0.01]})
    bars = mhw_robustness.lag_figure(t, "r", "p_bh", 0.05).data[0]
    assert list(bars.marker.color) == [theme.NOT_PASS, theme.PASS] and list(bars.text) == ["", theme.STAR]


def test_the_key_of_the_marks_names_each_mark_and_grey():
    key = theme.key_caption()
    for mark in (theme.STAR, theme.ECHO, theme.UNCHECKED, "dark green", "light green", "light grey"):
        assert mark in key
    assert theme.ECHO not in theme.key_caption(echoes=False)


def _dlnm_summary():
    return {"response_label": "Synthetic response", "response_unit": "1", "exposure_label": "heatwave intensity (°C)",
            "max_lag_months": 3}


def test_the_r_heatmaps_and_the_dlnm_surface_share_one_diverging_scale():
    surface = pd.DataFrame([{"intensity": i, "lag": k, "fit": (i - 1) * (k - 1)} for i in range(3) for k in range(4)])
    heat = dlnm.surface_figure(surface, _dlnm_summary()).data[0]
    diff = _ccf().assign(variable="response")
    lagmap = mhw_analysis.heatmap_figure(diff, "Synthetic response", 0.05).data[0]
    assert [c[1] for c in heat.colorscale] == [c[1] for c in lagmap.colorscale]
    rgb = [[int(x) for x in re.findall(r"\d+", c[1])] for c in (heat.colorscale[0], heat.colorscale[-1])]
    assert rgb[0][2] > rgb[0][0] and rgb[1][0] > rgb[1][2]                                     # blue = lower, red = higher
    assert heat.colorbar.title.text != "1" and "change" in heat.colorbar.title.text


def test_the_dlnm_slices_are_small_multiples_one_per_lag():
    slices = pd.DataFrame([{"lag": k, "intensity": i / 2, "fit": k * i, "low": k * i - 1, "high": k * i + 1}
                           for k in (0, 1, 3, 6, 12) for i in range(5)])
    fig = dlnm.slice_figure(slices, _dlnm_summary())
    titles = [a.text for a in fig.layout.annotations]
    assert titles == ["lag 0", "lag 1", "lag 3", "lag 6", "lag 12"]
    lines = [t for t in fig.data if t.mode == "lines"]
    assert len({t.xaxis for t in lines}) == 5 and len({t.line.color for t in lines}) == 1


# --- layout of the charts ---------------------------------------------------------------------------------------------

def test_the_legend_is_under_the_plot_and_the_annotations_above_it():
    fig = theme.style(step_run.ccf_figure(_ccf(), adverse_direction="decrease", known_lag=2))
    legend = fig.layout.legend
    assert legend.orientation == "h" and legend.yanchor == "bottom" and legend.y <= 0 and legend.yref == "container"
    assert all(a.y >= 1 for a in fig.layout.annotations)                     # the known lag's label sits over the plot


def test_a_long_title_wraps_and_gets_room():
    long = "Heatwave intensity (month t−k) and a response with a rather long name (month t)"
    fig = theme.style(go.Figure(), title=long)
    lines = fig.layout.title.text.split("<br>")
    assert len(lines) >= 2 and all(len(x) <= theme.TITLE_WIDTH for x in lines)
    short = theme.style(go.Figure(), title="Short")
    assert fig.layout.margin.t > short.layout.margin.t


def test_small_multiples_scale_each_series_on_its_own_and_keep_the_colours_of_the_results():
    idx = pd.date_range("2000-01-01", periods=12, freq="MS")
    fig = theme.small_multiples([pd.Series(range(12), index=idx, name="pH"), pd.Series(range(12), index=idx, name="Temperature")],
                                ["pH", "Sea surface temperature (°C)"])
    assert [a.text for a in fig.layout.annotations] == ["pH", "Sea surface temperature (°C)"]
    assert [t.line.color for t in fig.data] == [theme.color_of("pH"), theme.color_of("Temperature")]
    for axis in (fig.layout.yaxis, fig.layout.yaxis2):
        assert axis.rangemode != "tozero"


def test_the_previews_of_steps_1_and_2_are_not_streamlit_line_charts():
    for module in ("step_site.py", "step_response.py"):
        assert "st.line_chart" not in (PKG / module).read_text(), module


# --- the texts that do not fit a cell wrap ----------------------------------------------------------------------------

def test_the_long_text_tables_are_drawn_as_tables_that_wrap():
    for module, name in (("step_run.py", "analyses_table(states)"), ("panels/mhw_robustness.py", "table.set_index"),
                         ("step_site.py", "table.set_index")):
        source = (PKG / module).read_text()
        assert re.search(r"st\.table\([^\n]*" + re.escape(name), source), module


# --- one demo run, end to end -----------------------------------------------------------------------------------------

def _shown(element) -> pd.DataFrame:
    """What a table of the page shows: the Styler's display values when there is one, the values otherwise."""
    arrow = getattr(element.proto, "arrow_data", None)
    styler = arrow.styler if arrow is not None and arrow.HasField("styler") else None
    if styler is not None and styler.display_values:
        return pa.ipc.open_stream(io.BytesIO(styler.display_values)).read_all().to_pandas()
    return element.value


@pytest.fixture
def _isolated(monkeypatch, tmp_path):
    for var in [v for v in os.environ if v.startswith("COPERNICUSMARINE")]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(app_entry, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(step_site, "acquisition_available", lambda: False)
    monkeypatch.setattr(step_site, "make_client", lambda: pytest.fail("the demo must not reach Copernicus"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), str(ROOT)]))


def test_the_demo_shows_plotly_previews_a_preselected_source_readable_tables_and_no_none(_isolated):
    from test_demo import _demo_from_landing
    from test_step_response import _ctx, _generate
    at = _demo_from_landing()
    assert at.get("plotly_chart") and not at.get("arrow_vega_lite_chart")                     # step 1: no st.line_chart
    radio = next(r for r in at.radio if r.label == "Where does the response series come from?")
    assert radio.value == step_response.SOURCE_TEST                                             # the one choice is selected
    at = _generate(at)
    next(b for b in at.button if b.label == "Run the analysis").click().run()
    _ctx(at).data["run"]["proc"].wait(timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    lag_table = next(d for d in at.dataframe if {"lag", "pairs"} <= set(d.value.columns))
    assert pd.api.types.is_float_dtype(lag_table.value["p corrected"])                       # sorts as numbers
    assert all(re.fullmatch(r"< 0\.001|\d\.\d+|1|—", v) for v in _shown(lag_table)["p corrected"])
    analyses = next(t.value for t in at.table if t.value.index.name == "analysis")
    doc = json.loads((_ctx(at).workdir / "run" / "analyses.json").read_text())["analyses"]
    assert analyses.index.tolist() == [a["label"] for a in doc]
    section = next(r for r in at.radio if r.key == "s3_section")
    for name in ("Data", "Stationarity"):
        section.set_value(name).run()
        assert not at.exception, (name, [e.value for e in at.exception])
        for d in [*at.dataframe, *at.table]:
            cells = _shown(d).astype(str).to_numpy().ravel().tolist()
            assert "None" not in cells and "nan" not in cells, (name, d.value.columns.tolist())
        section = next(r for r in at.radio if r.key == "s3_section")


# --- after the review of PR #110 -------------------------------------------------------------------------------------

@pytest.mark.parametrize("direction, colour, worse", [("decrease", "blue", "lower"), ("increase", "red", "higher")])
def test_the_adverse_direction_is_said_with_its_colour(direction, colour, worse):
    text = theme.adverse_caption("EC50", direction)
    assert f"a {worse} EC50 is worse" in text and f"{colour} cells go toward the adverse direction" in text
    assert theme.adverse_caption("EC50", None) == ""


def test_the_dlnm_surface_and_the_r_map_say_which_colour_is_adverse():
    for module, call in (("panels/dlnm.py", 'theme.adverse_caption(label, s.get("adverse_direction"))'),
                         ("panels/mhw_analysis.py", "theme.adverse_caption(label, direction")):
        assert call in (PKG / module).read_text(), module


def test_the_bars_of_a_direction_use_the_ends_of_the_diverging_scale():
    ends = get_colorscale(theme.DIVERGING)
    assert theme.LOWER == ends[0][1] and theme.HIGHER == ends[-1][1]
    means = pd.DataFrame({"series": ["response", "Temperature"], "change_pct": [-12.0, 5.0]})
    assert list(period_split.change_figure(means, {}).data[0].marker.color) == [theme.LOWER, theme.HIGHER]


def test_the_descriptive_marks_are_not_drawn_in_the_pass_hue():
    ardl = pd.DataFrame({"lag": [0, 1], "coef": [0.1, -0.2], "cumul": [0.1, -0.1], "cumul_ci_low": [-0.1, -0.3],
                         "cumul_ci_high": [0.3, 0.1]})
    bars = next(t for t in mhw_analysis.ardl_figure(ardl).data if t.type == "bar")
    diff = _ccf().assign(min_detectable_r=0.3)
    levels = next(t for t in mhw_analysis.profile_figure(diff.iloc[:5], diff.iloc[:5], 0.05, None).data
                  if t.name == "levels (descriptive)")
    rob = pd.DataFrame({"lag": [0, 1], "r": [0.1, 0.5], "p_bh": [0.5, 0.01], "lv": [0.2, 0.3]})
    rob_levels = next(t for t in mhw_robustness.lag_figure(rob, "r", "p_bh", 0.05, levels="lv").data
                      if t.name == "levels (descriptive)")
    assert bars.marker.color == theme.RESPONSE and levels.line.color == rob_levels.line.color == theme.DESCRIPTIVE
    for color in (bars.marker.color, levels.line.color):
        assert _far_in_hue(color, theme.PASS) and contrast(color, theme.PASS) >= 1.5, color


def test_the_heatwave_units_come_from_the_catalogue(monkeypatch):
    sst = catalog.get("sst_daily")
    monkeypatch.setitem(catalog.CATALOG, "sst_daily", sst.model_copy(update={"unit_analysis": "K"}))
    try:
        importlib.reload(theme)
        assert theme.SERIES_UNITS["mhw_peak_intensity"] == "K" and theme.SERIES_UNITS["mhw_cum_intensity"] == "K·days"
        assert theme.FEATURE_UNITS["mhw_peak"] == "K" and theme.feature_name("mhw_peak_lag1").endswith("(K)")
    finally:
        monkeypatch.undo()
        importlib.reload(theme)
    assert theme.SERIES_UNITS["mhw_peak_intensity"] == "°C"


def test_the_lag_map_marks_echoes_as_the_profile_does():
    diff = _ccf().assign(variable="response")
    text = mhw_analysis.heatmap_figure(diff, "Synthetic response", 0.05).data[0].text
    assert list(text[0]) == ["", theme.STAR, theme.STAR, theme.ECHO, theme.UNCHECKED, ""]


def _sea():
    return pd.DataFrame({"lag": [-1, 0, 1], "boot_p025": [-1.0] * 3, "boot_p975": [1.0] * 3, "null_mean": [0.0] * 3,
                         "mean_response": [0.1, 0.5, 0.2], "ci_upper": [0.3, 0.7, 0.4], "ci_lower": [-0.1, 0.3, 0.0],
                         "n": [5, 5, 5], "p_bh": [0.5, 0.0001, 0.2], "tested": [True] * 3})


def test_the_superposed_epochs_use_the_key_the_unit_and_readable_p_values():
    fig = mhw_lag_extra.sea_figure(_sea(), "Synthetic response", "1", 0.05)
    assert fig.layout.yaxis.title.text == "Synthetic response"
    assert mhw_lag_extra.sea_figure(_sea(), "EC50", "µg/L", 0.05).layout.yaxis.title.text == "EC50 (µg/L)"
    points = next(t for t in fig.data if t.mode == "lines+markers")
    assert list(points.marker.color) == [theme.NOT_PASS, theme.PASS, theme.NOT_PASS]
    assert list(points.marker.line.color) == [theme.NOT_PASS_LINE, theme.PASS, theme.NOT_PASS_LINE]
    assert [c[1] for c in points.customdata] == ["0.5", "< 0.001", "0.2"]


def test_the_hovers_show_p_values_through_the_same_formatter():
    ccf = step_run.ccf_figure(_ccf())
    kept = next(t for t in ccf.data if t.marker.color[0] == theme.PASS)
    assert [c[0] for c in kept.customdata] == ["< 0.001", "0.006"]
    diff = _ccf().assign(min_detectable_r=0.3)
    bars = mhw_analysis.profile_figure(diff.iloc[:5], diff.iloc[:5], 0.05, None).data[0]
    assert [c[1] for c in bars.customdata][:2] == ["0.5", "< 0.001"] and [c[2] for c in bars.customdata][1] == "< 0.001"
    idx = ["a", "b"]
    m = {"spearman_r": pd.DataFrame([[1.0, 0.4], [0.4, 1.0]], index=idx, columns=idx),
         "n": pd.DataFrame([[30, 30], [30, 30]], index=idx, columns=idx),
         "n_eff": pd.DataFrame([[30.0, 12.5], [12.5, 30.0]], index=idx, columns=idx),
         "p_value": pd.DataFrame([[float("nan"), 2e-5], [2e-5, float("nan")]], index=idx, columns=idx)}
    heat = correlations.heatmap(m, {"a": "A", "b": "B"}).data[0]
    assert heat.customdata[0][1][2] == "< 0.001" and heat.customdata[0][0][2] == "—"
    for fig in (ccf, mhw_analysis.profile_figure(diff.iloc[:5], diff.iloc[:5], 0.05, None), correlations.heatmap(m, {"a": "A", "b": "B"}),
                mhw_lag_extra.sea_figure(_sea(), "EC50", "µg/L", 0.05)):
        for t in fig.data:
            assert not re.search(r"p[^<]*%\{customdata\[\d\]:\.\dg\}", t.hovertemplate or ""), t.hovertemplate


def test_the_thermal_bars_say_their_p_values_are_bonferroni_and_the_caption_states_its_own_key():
    row = {"window_months": 12, "detrended_spearman_r": -0.3, "p_bonferroni": 0.02, "partial_p_bonferroni": 0.0004}
    summary = {"per_window": [row], "windows_robust": [12], "windows_suggestive_rank_only": [], "windows_opposite_direction": [],
               "windows_not_surviving": []}
    text = thermal_legacy.bars_figure(summary).data[0].text[0]
    assert text == "rank p (Bonf.) = 0.02<br>partial p (Bonf.) < 0.001"
    assert "this panel's own key" in (PKG / "panels" / "thermal_legacy.py").read_text()


def test_no_text_calls_the_response_green_now_that_green_means_passes():
    for path in (PKG / "panels").glob("*.py"):
        assert "the green line" not in path.read_text(), path.name


def _lag_annual(p_raw, p_bh):
    best = {"predictor": "mhw_days", "lag_years": 1, "rho_detrended_spearman": -0.7, "p_detrended_spearman": p_raw,
            "p_detrended_fdr_bh": p_bh, "n": 20, "min_detectable_r": None}
    return {"years_used": list(range(2003, 2023)), "tests": 12, "best_signal": best, "alpha": 0.05, "min_pairs": 8}


def test_the_annual_lag_sentence_says_its_p_values_through_the_shared_formatter():
    from climate_change_on_sea_urchins.panels import mhw_lag_annual
    kept = mhw_lag_annual.sentence(_lag_annual(2e-6, 3e-5))
    assert "p < 0.001, 20 years" in kept and "e-0" not in kept
    assert "It survives the Benjamini-Hochberg correction over the 12 tests (p < 0.001)" in kept
    lost = mhw_lag_annual.sentence(_lag_annual(0.004, 0.0612))
    assert "p = 0.004, 20 years" in lost and "does not survive the correction over the 12 tests (p = 0.0612)" in lost


def _change(significant, p_boot, p_bonf):
    v = {"metric": "total_mhw_days_only", "years": list(range(2003, 2023)), "break_year": 2014, "ci90_lo_year": 2012,
         "ci90_hi_year": 2016, "bootstrap_p": p_boot, "B": 999, "p_bonferroni": p_bonf, "alpha": 0.05, "significant": significant}
    return v


def test_the_annual_change_point_keeps_the_wording_of_111_with_the_shared_formatters():
    from climate_change_on_sea_urchins.panels import mhw_annual_changepoint as cp
    yes = cp.summary(_change(True, 0.0004, 0.0008))
    assert "p < 0.001 with 999 bootstrap draws (< 0.001 after Bonferroni over the two metrics, below α)" in yes
    no = cp.summary(_change(False, 0.04, 0.08))
    assert "(p = 0.04 with 999 bootstrap draws, 0.08 after Bonferroni over the two metrics, not below α = 0.05)" in no
