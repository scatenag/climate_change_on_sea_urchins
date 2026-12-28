"""The charts, tables and texts of the generic app after the UX review of 27/12: one formatter for p values, one key of colours and
marks, units and words instead of column names, legends that nothing sits on, previews on their own scale, the contrast of the
theme's colours, and the texts of the steps that said a wrong or doubled thing. No number of the analyses is touched: these tests
read figures, tables and sentences built from fixed values, and one demo run end to end."""
from __future__ import annotations

import json
import os
import re
import tomllib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from climate_change_on_sea_urchins import app_entry, chrome, demo, own_data, step_response, step_run, step_site
from climate_change_on_sea_urchins.panels import data as data_panel, dlnm, mhw_analysis, mhw_robustness, stationarity, theme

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


@pytest.mark.parametrize("name", ["SEA", "OCEAN_LIGHT", "IMPUTED", "PASS", "PASS_LIGHT", "NOT_PASS", "OCEAN", "RESPONSE"])
def test_a_colour_that_carries_a_meaning_has_3_to_1_against_the_page(name):
    assert contrast(getattr(theme, name), theme.BACKGROUND) >= 3.0, name


def test_the_captions_have_4_5_to_1_and_the_page_uses_that_colour():
    assert contrast(theme.CAPTION, theme.BACKGROUND) >= 4.5
    rule = re.search(r'\[data-testid="stCaptionContainer"\][^{]*\{\{?([^}]*)\}', chrome.CSS)
    assert rule and theme.CAPTION in rule.group(1) and "opacity: 1" in rule.group(1)


# --- one formatter for p values --------------------------------------------------------------------------------------

@pytest.mark.parametrize("p, shown", [(6e-21, "< 0.001"), (0.000999, "< 0.001"), (0.001, "0.001"), (0.012345, "0.0123"),
                                      (0.5, "0.5"), (1.0, "1"), (float("nan"), "—"), (None, "—")])
def test_a_p_value_is_less_than_0_001_or_three_significant_digits(p, shown):
    assert theme.p_text(p) == shown


def test_the_p_columns_of_a_table_are_readable_and_the_others_untouched():
    frame = pd.DataFrame({"lag": [1, 2], "pairs": [30, 30], "p": [6e-21, 0.04], "p_bh": [1e-5, 0.123456], "ADF p": [0.2, float("nan")],
                          "partial_p": [0.5, None], "boot_p025": [0.1, 0.2], "period used": ["a", "b"], "r": [0.123456, -0.5]})
    shown = theme.readable(frame)
    assert shown["p"].tolist() == ["< 0.001", "0.04"] and shown["p_bh"].tolist() == ["< 0.001", "0.123"]
    assert shown["ADF p"].tolist() == ["0.2", "—"] and shown["partial_p"].tolist() == ["0.5", "—"]
    for kept in ("lag", "pairs", "boot_p025", "period used", "r"):
        assert shown[kept].tolist() == frame[kept].tolist(), kept
    assert frame["p"].tolist() == [6e-21, 0.04]                                              # the frame itself is not changed


def _ccf():
    return pd.DataFrame({"lag": [0, 1, 2, 3, 4, 5], "n": [30] * 5 + [3], "spearman_r": [0.1, -0.5, 0.45, 0.3, -0.35, float("nan")],
                         "r_toward_adverse": [-0.1, 0.5, -0.45, -0.3, 0.35, float("nan")],
                         "p_value": [0.5, 6e-21, 0.004, 0.01, 0.009, float("nan")],
                         "p_bh": [0.5, 3e-20, 0.006, 0.012, 0.011, float("nan")],
                         "echo_check": [None, "kept", "kept", "echo", "not checked", None], "echo_of": [None, None, None, 2, None, None]})


def test_the_table_of_step_3_shows_readable_p_values_and_says_why_one_is_missing():
    table = step_run.result_table(_ccf())
    assert table["p"].tolist()[:3] == ["0.5", "< 0.001", "0.004"] and table["p corrected"].tolist()[1] == "< 0.001"
    assert "too few pairs" in table["p"].tolist()[5]
    assert not any("e-" in str(v) for v in table["p"]) and not any("0.0000" in str(v) for v in table["p"])


# --- texts of the steps ------------------------------------------------------------------------------------------------

def test_the_running_message_says_running_once():
    for step in ("analysis:stationarity", "correlate", None):
        assert f"Running: {step_run.step_label(step)}".lower().count("running") == 1, step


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
    t = stationarity.table(results)
    assert t.columns[0] == "verdict" and t["verdict"].tolist()[0] == "stationary"
    assert t["verdict"].tolist()[1] == "not tested: fewer than 48 consecutive months"
    assert t["ADF p"].tolist() == ["< 0.001", "—", "< 0.001"] and t["KPSS p"].tolist() == ["0.0775", "—", "—"]
    assert t["series"].tolist()[2] == "Heatwave days (days)"
    assert "None" not in t.astype(str).to_numpy().ravel().tolist()
    assert "mhw_days" not in stationarity.summary(results) and "Heatwave days" in stationarity.summary(results)


def test_the_heatwaves_of_step_1_show_dates_plain_names_and_the_unit_of_the_catalogue():
    events = pd.DataFrame({"start_date": pd.to_datetime(["2025-12-15", "2024-07-01"]), "end_date": pd.to_datetime(["2025-12-24", "2024-07-09"]),
                           "duration_days": [10, 9], "intensity_max": [2.345, 1.2], "category": ["Strong", "Moderate"]})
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
    by = {t.marker.color: t for t in fig.data}
    assert set(by[theme.PASS].x) == {1, 2} and list(by[theme.PASS].text) == [theme.STAR, theme.STAR]
    light = [t for t in fig.data if t.marker.color == theme.PASS_LIGHT]
    assert {tuple(t.text) for t in light} == {(theme.ECHO,), (theme.UNCHECKED,)}
    assert set(by[theme.NOT_PASS].x) == {0} and not by[theme.NOT_PASS].text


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
    for mark in (theme.STAR, theme.ECHO, theme.UNCHECKED, "grey"):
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
    lag_table = next(d.value for d in at.dataframe if {"lag", "pairs"} <= set(d.value.columns))
    assert all(isinstance(v, str) for v in lag_table["p corrected"])
    analyses = next(t.value for t in at.table if t.value.index.name == "analysis")
    doc = json.loads((_ctx(at).workdir / "run" / "analyses.json").read_text())["analyses"]
    assert analyses.index.tolist() == [a["label"] for a in doc]
    section = next(r for r in at.radio if r.key == "s3_section")
    for name in ("Data", "Stationarity"):
        section.set_value(name).run()
        assert not at.exception, (name, [e.value for e in at.exception])
        for d in [*at.dataframe, *at.table]:
            cells = d.value.astype(str).to_numpy().ravel().tolist()
            assert "None" not in cells and "nan" not in cells, (name, d.value.columns.tolist())
        section = next(r for r in at.radio if r.key == "s3_section")
