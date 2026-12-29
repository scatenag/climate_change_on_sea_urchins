"""The heatwave year of the generic engine and the names of its seasons (methodologist, 26/12, PROVISIONAL; ADR-0026).

The annual analyses of the engine count a year from January, unless the three warmest months of the baseline (or the warm season
the study declares) include December or January: then from July, so that a southern summer is not split between two years.
`analysis.annual.year_start_month` overrides the rule. An event counts in the year of its start day; a year is complete when the
daily SST covers its twelve months. The seasons of the engine are named by their months. Livorno's pipeline is untouched: its
annual table (`mhw_detection.to_annual`) and its season names stay; a northern study gets the same tables as before."""
from __future__ import annotations

import calendar
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from climate_change_on_sea_urchins import mhw_detection, mhw_lag_extra, study_frames
from climate_change_on_sea_urchins.study_spec import StudySpecError, load_study
from test_engine_events_years import END, START, _response, _sst, _study
from test_run_study import _write_study

MONTH_SEASONS = ("Dec–Feb", "Mar–May", "Jun–Aug", "Sep–Nov")
DERIVED = "derived from the warmest month"


def _sst_south(seed=5):
    """The northern synthetic SST of F4 six months later in its seasonal cycle, with a heatwave most summers around the turn
    of the year (from mid-December, so that many cross into January)."""
    days = pd.date_range(START, END, freq="D")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.05, len(days))
    anomaly = np.zeros(len(days))
    for i in range(1, len(days)):
        anomaly[i] = 0.9 * anomaly[i - 1] + noise[i]
    t = 18 + 6 * np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 110 + 182.625) / 365.25) + anomaly
    for y in range(2002, 2016):
        start = pd.Timestamp(f"{y}-12-12") + pd.Timedelta(days=int(rng.integers(0, 30)))
        at = (days >= start) & (days < start + pd.Timedelta(days=14))
        t[at] += 2.5 * np.sin(np.linspace(0.2, np.pi - 0.2, int(at.sum())))
    return pd.DataFrame({"Datetime": days.strftime("%Y-%m-%d"), "Temperature": t})


def _events(starts, durations=None):
    starts = pd.to_datetime(list(starts))
    durations = durations or [10] * len(starts)
    return pd.DataFrame({"event_id": range(1, len(starts) + 1), "start_date": starts,
                         "end_date": [s + pd.Timedelta(days=d - 1) for s, d in zip(starts, durations)],
                         "duration_days": durations, "intensity_max": [1.0 + i for i in range(len(starts))],
                         "intensity_mean": 0.5, "intensity_cumulative": [3.0 * d for d in durations],
                         "year": [s.year for s in starts]})


def _daily(start, end):
    return pd.DataFrame({"Datetime": pd.date_range(start, end, freq="D"), "Temperature": 20.0})


def _spec(tmp_path, annual=None, mhw_lags=None, baseline=(1995, 2004)):
    path = _write_study(tmp_path / "spec", imputation=False, baseline=baseline)
    d = yaml.safe_load(path.read_text())
    d["analysis"] = {k: v for k, v in (("annual", annual), ("mhw_lags", mhw_lags)) if v}
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    return load_study(path)


def _monthly_temperature(sst):
    s = sst.assign(Datetime=pd.to_datetime(sst["Datetime"]))
    m = s.groupby(s["Datetime"].dt.to_period("M"))["Temperature"].mean()
    return pd.DataFrame({"Datetime": m.index.to_timestamp(), "Temperature": m.to_numpy()})


# --- the rule ---------------------------------------------------------------------------------------------------------------

def test_an_sst_six_months_later_starts_the_year_in_july(tmp_path):
    spec = _spec(tmp_path)
    assert study_frames.heatwave_year_start(spec, _monthly_temperature(_sst_south())) == (7, DERIVED)
    assert study_frames.heatwave_year_start(spec, _monthly_temperature(_sst())) == (1, DERIVED)


@pytest.mark.parametrize("peak_day, start", [(60, 7), (66, 7), (227, 1), (125, 1), (115, 7)])
def test_the_year_starts_in_july_when_the_warmest_month_of_the_climatology_is_in_november_to_april(tmp_path, monkeypatch,
                                                                                                  peak_day, start):
    """The demo's SST with its seasonal peak moved: 1 and 7 March, mid-August, early May, late April (day of the year)."""
    from climate_change_on_sea_urchins import demo
    monkeypatch.setattr(demo, "SST_PEAK_DAY", peak_day)
    sst = demo.environment()["sst_daily"].series
    spec = _spec(tmp_path, baseline=demo.BASELINE)
    assert study_frames.heatwave_year_start(spec, _monthly_temperature(sst)) == (start, DERIVED)


def test_a_declared_warm_season_does_not_move_the_year_start(tmp_path):
    northern, south = _monthly_temperature(_sst()), _monthly_temperature(_sst_south())
    for i, months in enumerate(([12, 1, 2], [11, 12, 1], [1, 2, 3], [2, 3, 4])):
        assert study_frames.heatwave_year_start(_spec(tmp_path / f"n{i}", mhw_lags={"warm_season_months": months}), northern)[0] == 1
    assert study_frames.heatwave_year_start(_spec(tmp_path / "s", mhw_lags={"warm_season_months": [7, 8, 9]}), south)[0] == 7


def test_a_declared_year_start_month_wins(tmp_path):
    spec = _spec(tmp_path / "a", annual={"year_start_month": 4}, mhw_lags={"warm_season_months": [12, 1, 2]})
    assert study_frames.heatwave_year_start(spec, _monthly_temperature(_sst_south())) == (4, "declared")
    spec = _spec(tmp_path / "b", annual={"year_start_month": 1})
    assert study_frames.heatwave_year_start(spec, _monthly_temperature(_sst_south())) == (1, "declared")


@pytest.mark.parametrize("month", [0, 13])
def test_a_year_start_month_outside_the_calendar_is_refused(tmp_path, month):
    with pytest.raises(StudySpecError):
        _spec(tmp_path, annual={"year_start_month": month})


def test_the_label_of_a_heatwave_year():
    assert study_frames.year_label(2004, 1) == "2004"
    assert study_frames.year_label(2004, 7) == "2004–05"
    assert study_frames.year_label(1999, 7) == "1999–00"


# --- the annual table -------------------------------------------------------------------------------------------------------

def test_with_a_july_start_a_december_and_a_january_event_fall_in_one_year():
    ev = _events(["2005-12-20", "2006-01-25", "2006-06-28", "2006-07-02"], durations=[12, 6, 5, 8])
    t = study_frames.annual_by_heatwave_year(ev, 7).set_index("year")
    assert list(t.index) == [2005, 2006]
    assert t.loc[2005, "event_count"] == 3 and t.loc[2005, "total_mhw_days"] == 23        # by the start day, not the end
    assert t.loc[2006, "event_count"] == 1
    calendar = study_frames.annual_by_heatwave_year(ev, 1).set_index("year")
    assert list(calendar["event_count"]) == [1, 3]


def test_a_heatwave_year_is_complete_when_the_sst_covers_its_twelve_months():
    ev = _events(["2005-12-20", "2007-01-10"])
    sst = _daily("2005-03-01", "2008-09-30")
    t = study_frames.complete_years(study_frames.annual_by_heatwave_year(ev, 7), sst, 7)
    assert list(t["year"]) == [2005, 2006, 2007]          # Jul 2005-Jun 2006 ... Jul 2007-Jun 2008; 2004-05 and 2008-09 partial
    assert list(t["event_count"]) == [1, 1, 0]
    gap = sst[sst["Datetime"] != pd.Timestamp("2007-03-01")]
    assert list(study_frames.complete_years(study_frames.annual_by_heatwave_year(ev, 7), gap, 7)["year"]) == [2005, 2007]
    assert list(study_frames.complete_years(study_frames.annual_by_heatwave_year(ev, 1), sst, 1)["year"]) == [2006, 2007]


def test_with_a_january_start_the_table_is_the_one_of_the_dataset(tmp_path):
    """The invariance on which a northern or Mediterranean study rests: the table from the events by heatwave year, starting
    in January, is the dataset's own (`mhw_detection.to_annual`) taken to the complete years, dtype by dtype."""
    from climate_change_on_sea_urchins import dataset_builder, response_csv
    spec = _spec(tmp_path)
    sst = _sst().assign(Datetime=lambda d: pd.to_datetime(d["Datetime"]))
    path = tmp_path / "response.csv"
    _response().to_csv(path, index=False)
    series = response_csv.read_response(path, spec.responses[0])
    ds = dataset_builder.build_dataset(sst=sst, response=series.series, imputation=None, baseline=(1995, 2004))
    frames = study_frames.frames_from_dataset(ds, sst)
    before = study_frames.complete_years(ds.mhw_annual, frames.sst_daily)
    after = study_frames.complete_years(study_frames.annual_by_heatwave_year(frames.events, 1), frames.sst_daily, 1)
    pd.testing.assert_frame_equal(after, before)
    assert study_frames.heatwave_year_start(spec, frames.full) == (1, DERIVED)


def test_mhw_detection_to_annual_still_counts_by_calendar_year():
    t = mhw_detection.to_annual(_events(["2005-12-20", "2006-01-25"]).to_dict("records"))
    assert list(t["year"]) == [2005, 2006]


# --- the engine on a southern and on a northern study -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def south(tmp_path_factory):
    return _study(tmp_path_factory.mktemp("south"), sst=_sst_south())


@pytest.fixture(scope="module")
def north(tmp_path_factory):
    return _study(tmp_path_factory.mktemp("north"))


def _independent_heatwave_years(out, start):
    """Days of heatwave per complete heatwave year, from the files alone: an event in the year of its start day, a year
    complete when every day from its first month to the month before the next year's first has a temperature."""
    events = pd.read_csv(out / "dataset" / "mhw_events.csv", parse_dates=["start_date"])
    daily = pd.read_csv(out / "dataset" / "daily.csv", parse_dates=["Datetime"]).dropna(subset=["Temperature"])
    days = set(daily["Datetime"])
    years = {}
    for y in range(1990, 2020):
        span = pd.date_range(f"{y}-{start:02d}-01", pd.Timestamp(f"{y + 1}-{start:02d}-01") - pd.Timedelta(days=1), freq="D")
        if all(d in days for d in span):
            years[y] = 0
    for s, d in zip(events["start_date"], events["duration_days"]):
        y = s.year if s.month >= start else s.year - 1
        if y in years:
            years[y] += int(d)
    return years


def test_the_southern_study_runs_its_annual_analyses_on_years_from_july(south):
    expected = _independent_heatwave_years(south, 7)
    cp = json.loads((south / "mhw_annual_changepoint.json").read_text())
    assert (cp["year_start_month"], cp["year_start_basis"]) == (7, DERIVED)
    days = next(v for v in cp["variants"] if v["metric"] == "total_mhw_days_only")
    assert dict(zip(days["years"], days["values"])) == {y: float(n) for y, n in expected.items()}
    lag = json.loads((south / "mhw_lag_annual_summary.json").read_text())
    assert (lag["year_start_month"], lag["year_start_basis"]) == (7, DERIVED)
    rs = json.loads((south / "regime_shift_summary.json").read_text())
    assert (rs["year_start_month"], rs["year_start_basis"]) == (7, DERIVED)
    assert dict(zip(*rs["annual_heatwaves"]["heatwave days per year"].values())) == {y: float(n) for y, n in expected.items()}
    run = json.loads((south / "run.json").read_text())
    assert run["parameters"]["heatwave_year"] == {"year_start_month": 7, "year_start_basis": DERIVED}
    assert json.loads((south / "mixed_effects_summary.json").read_text())["sea"]["year_start_month"] == 7
    thermal = json.loads((south / "thermal_legacy_summary.json").read_text())["years_above_threshold"]
    assert thermal and all(isinstance(y, str) and "–" in y for y in thermal)


def test_the_southern_annual_response_is_the_mean_over_the_same_july_to_june_year(south):
    monthly = pd.read_csv(south / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    real = monthly[~monthly["response_imputed"].astype(bool) & monthly["response"].notna()]
    hy = real["Datetime"].dt.year - (real["Datetime"].dt.month < 7)
    means = real.groupby(hy)["response"].mean()
    lag = json.loads((south / "mhw_lag_annual_summary.json").read_text())
    used = lag["years_used"]
    assert used and set(used) <= set(_independent_heatwave_years(south, 7))
    pairs = {p["year"]: p["response"] for p in lag["pairs"]}
    assert pairs and all(pairs[y] == pytest.approx(means[y], rel=1e-12) for y in pairs)


def test_the_southern_yearly_means_of_the_environment_are_over_july_to_june(south):
    monthly = pd.read_csv(south / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    hy = monthly["Datetime"].dt.year - (monthly["Datetime"].dt.month < 7)
    g = monthly.groupby(hy)["Temperature"]
    expected = g.mean()[g.count() == 12]
    a = json.loads((south / "regime_shift_summary.json").read_text())["annual_environment"]["Temperature"]
    assert a["years"] == [int(y) for y in expected.index]
    assert a["values"] == pytest.approx(list(expected.to_numpy()), rel=1e-12)


def test_the_northern_study_keeps_the_calendar_year(north):
    expected = _independent_heatwave_years(north, 1)
    for name in ("mhw_annual_changepoint.json", "mhw_lag_annual_summary.json", "regime_shift_summary.json"):
        res = json.loads((north / name).read_text())
        assert (res["year_start_month"], res["year_start_basis"]) == (1, DERIVED)
    assert json.loads((north / "mixed_effects_summary.json").read_text())["sea"]["year_start_month"] == 1
    assert all(isinstance(y, int) for y in json.loads((north / "thermal_legacy_summary.json").read_text())["years_above_threshold"])
    cp = json.loads((north / "mhw_annual_changepoint.json").read_text())
    days = next(v for v in cp["variants"] if v["metric"] == "total_mhw_days_only")
    assert dict(zip(days["years"], days["values"])) == {y: float(n) for y, n in expected.items()}
    notes = {s["id"]: s for s in json.loads((north / "analyses.json").read_text())["analyses"]}
    assert not any("July" in n for i in ("mhw_lag_annual", "mhw_annual_changepoint") for n in notes[i]["notes"])


def test_a_southern_run_says_its_year_in_the_notes(south):
    notes = {s["id"]: s for s in json.loads((south / "analyses.json").read_text())["analyses"]}
    clim = _monthly_temperature(pd.read_csv(south / "dataset" / "daily.csv", parse_dates=["Datetime"]))
    base = clim[clim["Datetime"].dt.year.between(1995, 2004)]
    warmest = calendar.month_name[int(base.groupby(base["Datetime"].dt.month)["Temperature"].mean().idxmax())]
    for i in ("mhw_lag_annual", "mhw_annual_changepoint", "regime_shift"):
        said = [n for n in notes[i]["notes"] if "July to June" in n]
        assert said and f"the warmest month of the 1995–2004 climatology is {warmest}" in said[0], notes[i]["notes"]


def test_the_registry_says_the_rule_for_the_three_annual_analyses_and_the_southern_warning_names_them():
    from climate_change_on_sea_urchins import analyses, step_site
    by_id = {a.id: a for a in analyses.ANALYSES}
    for i in ("mhw_lag_annual", "mhw_annual_changepoint", "regime_shift"):
        note = by_id[i].note or ""
        assert "heatwave year" in note and "warmest month" in note and "First month of the year" in note, i
        assert "analysis.annual" not in note                       # the label of the app, not the path in the file
    [south] = step_site.assumption_notes(-33.9, 18.4)                    # the copper note: in its panel (D4 of #109)
    assert all(f"“{by_id[i].label}”" in south for i in ("mhw_lag_annual", "mhw_annual_changepoint", "regime_shift"))


def test_a_quiet_year_stays_on_the_chart_of_days_by_category_of_a_july_start():
    from climate_change_on_sea_urchins.panels import heatwaves as heat_panel
    ev = _events(["2005-12-20", "2008-01-10"]).assign(category="Moderate")
    ev = ev.assign(year=study_frames.heatwave_year(ev["start_date"], 7).to_numpy())
    fig = heat_panel.days_figure(ev, [2005, 2006, 2007], 7)
    [bar] = fig.data
    assert list(bar.x) == ["2005–06", "2006–07", "2007–08"] and list(bar.y) == [10, 0, 10]


def test_the_panels_of_a_run_without_the_heatwave_year_fall_back_to_the_calendar_year(tmp_path, north):
    import shutil
    from streamlit.testing.v1 import AppTest
    out = tmp_path / "old"
    shutil.copytree(north, out)
    for name in ("mhw_annual_changepoint.json", "mhw_lag_annual_summary.json", "regime_shift_summary.json", "run.json",
                 "mixed_effects_summary.json"):
        d = json.loads((out / name).read_text())
        for k in ("year_start_month", "year_start_basis"):
            d.pop(k, None)
            d.get("sea", {}).pop(k, None)
        d.get("parameters", {}).pop("heatwave_year", None)
        (out / name).write_text(json.dumps(d))
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    for section in at.radio[0].options:
        at.radio[0].set_value(section).run()
        assert not at.exception, (section, [e.value for e in at.exception])


# --- the seasons ------------------------------------------------------------------------------------------------------------

def test_the_engine_names_its_seasons_by_their_months(north):
    s = json.loads((north / "mixed_effects_summary.json").read_text())
    assert tuple(s["seasons"]) == MONTH_SEASONS
    if s["status"] == "fitted":
        assert tuple(s["season_weights"]) == MONTH_SEASONS
        named = [k for k in s["params"] if k.startswith("C(season)")]
        assert named and all(k[len("C(season)[T."):-1] in MONTH_SEASONS for k in named)
    assert not any(w in json.dumps(s) for w in ("Winter", "Spring", "Summer", "Autumn"))


def test_a_season_too_short_is_named_by_its_months():
    rows = [{"event_id": e, "month": 24000 + e * 12 + k, "lag_post_end": k, "response": 1.0, "intensity_max": 1.0 + e,
             "duration_days": 10.0, "season": mhw_lag_extra._season_of(k), "time_index": float(e)}
            for e in range(12) for k in (3, 4, 5, 6, 7, 8, 9, 10, 11)]
    post = pd.DataFrame(rows)
    _, out = mhw_lag_extra.mixed_in_study(post, 12, 0.05)
    assert out["status"] == "not_fitted" and "Dec–Feb has 0" in out["reason"], out["reason"]
    assert tuple(out["seasons"]) == MONTH_SEASONS


def test_a_fitted_model_names_its_season_terms_by_their_months_with_the_numbers_of_livornos_codes():
    rng = np.random.default_rng(3)
    rows = []
    for e in range(30):
        level, end = float(rng.normal(0, 2)), 24000 + 7 * e
        for k in range(1, 13):
            m = end + k
            rows.append({"event_id": e, "month": m, "lag_post_end": k, "response": level + 0.1 * k + float(rng.normal(0, 0.5)),
                         "intensity_max": 1.0 + e % 7, "duration_days": 5.0 + e % 4, "season": mhw_lag_extra._season_of(m % 12 + 1),
                         "time_index": e / 3})
    post = pd.DataFrame(rows)
    _, out = mhw_lag_extra.mixed_in_study(post, 12, 0.05)
    assert out["status"] == "fitted", out["reason"]
    assert tuple(out["seasons"]) == tuple(out["season_weights"]) == MONTH_SEASONS
    median = out["centring"]["intensity_max"]
    fit = mhw_lag_extra._fit(post.assign(intensity_max=post["intensity_max"] - median, lag_post_end=post["lag_post_end"] - 1))
    names = dict(zip(("Winter", "Spring", "Summer", "Autumn"), MONTH_SEASONS))
    renamed = {k.replace(k[12:-1], names[k[12:-1]]) if k.startswith("C(season)[T.") else k: float(v) for k, v in fit.params.items()}
    assert out["params"] == renamed                                       # the same numbers, only the names are new
    assert any(k.startswith("C(season)[T.") for k in out["params"]) and not any(n in json.dumps(out) for n in names)


def test_livornos_seasons_and_formula_are_unchanged():
    assert [mhw_lag_extra._season_of(m) for m in range(1, 13)] == (
        ["Winter"] * 2 + ["Spring"] * 3 + ["Summer"] * 3 + ["Autumn"] * 3 + ["Winter"])
    assert mhw_lag_extra.FORMULA == "response ~ lag_post_end * intensity_max + duration_days + C(season) + time_index"


def test_the_southern_run_has_no_failed_analysis_and_its_panels_name_the_years_from_july(south):
    from streamlit.testing.v1 import AppTest
    states = json.loads((south / "analyses.json").read_text())["analyses"]
    assert not [s["id"] for s in states if s["status"] == "failed"], [s.get("reasons") for s in states if s["status"] == "failed"]
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(south)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    shown = {}
    for section in at.radio[0].options:
        at.radio[0].set_value(section).run()
        assert not at.exception, (section, [e.value for e in at.exception])
        shown[section] = " ".join(str(m.value) for m in (*at.markdown, *at.caption))
    text = " ".join(shown.values())
    assert "A year runs from July to June" in shown["Regime shift"]
    from climate_change_on_sea_urchins.panels import mhw_lag_annual as annual_panel
    lag = json.loads((south / "mhw_lag_annual_summary.json").read_text())
    years = lag["years_used"]
    span = f"({study_frames.year_label(years[0], 7)} to {study_frames.year_label(years[-1], 7)})"
    assert span in annual_panel.sentence(lag) and span in text
    first, last = (json.loads((south / "mhw_annual_changepoint.json").read_text())["years"])
    assert f"every year from {study_frames.year_label(first, 7)} to {study_frames.year_label(last, 7)}" in text
    assert "A year runs from July to June" in text
    assert f"Complete years only ({study_frames.year_label(first, 7)} to " in text


def test_on_a_southern_site_the_cards_and_the_panels_name_the_same_years_from_july(south):
    # The results at a glance read the year start the panel reads: the same July-June labels on the card as in the panel.
    import re
    from streamlit.testing.v1 import AppTest
    from climate_change_on_sea_urchins import panels
    from climate_change_on_sea_urchins.panels import glance
    script = (f"from pathlib import Path\nimport json\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(south)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              f"panels.render_sections(out, states)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    text = []
    for section in at.radio[0].options:
        at.radio[0].set_value(section).run()
        text += [str(m.value) for m in (*at.markdown, *at.caption, *at.info, *at.warning)]
    text = " ".join(text)
    labelled = []
    for analysis_id in ("mhw_annual_changepoint", "mhw_lag_annual", "regime_shift"):
        g = panels.glance_of(analysis_id, south)
        assert not g.get("error") and g["headline"] in text, analysis_id         # the card's sentence is the panel's
        labelled += [analysis_id] * bool(re.search(r"\b\d{4}–\d{2}\b", g["headline"]))
    assert {"mhw_annual_changepoint", "mhw_lag_annual"} <= set(labelled), labelled
    states = json.loads((south / "analyses.json").read_text())["analyses"]
    grouped = panels.by_section(states)
    for name in reversed(panels.DATA_PANELS):
        grouped[panels.panel(name).SECTION].insert(0, {"id": name})
    for card in glance.section_cards(south, grouped):
        assert not card["headline"] or card["headline"] in text, card["section"]


# --- the seasonal null of the superposed epoch analysis, by heatwave year ---------------------------------------------------

def _capture_shifts(monkeypatch):
    calls = []
    original = mhw_lag_extra._null_shifts

    def spy(peak_years, first_year, last_year, n_boot, rng):
        shifts, edge = original(peak_years, first_year, last_year, n_boot, rng)
        calls.append({"years": np.asarray(peak_years).copy(), "first": first_year, "last": last_year, "shifts": shifts})
        return shifts, edge
    monkeypatch.setattr(mhw_lag_extra, "_null_shifts", spy)
    return calls


def _frames_of(out):
    full = pd.read_csv(out / "dataset" / "monthly.csv", parse_dates=["Datetime"])
    events = pd.read_csv(out / "dataset" / "mhw_events.csv", parse_dates=["start_date", "end_date", "peak_date"])
    return full, events


def test_with_a_january_start_the_null_groups_the_events_by_calendar_year(monkeypatch, north):
    full, events = _frames_of(north)
    calls = _capture_shifts(monkeypatch)
    lags = np.arange(-3, 13)
    a, info_a = mhw_lag_extra.sea_in_study(full, events, lags, 99, 0, 0.05, start_month=1)
    [c] = calls
    peaks = mhw_lag_extra._month_number(events["peak_date"])
    assert set(c["years"]) <= set(peaks // 12) and c["first"] * 12 <= peaks.min()
    assert info_a["year_start_month"] == 1
    calls.clear()
    b, info_b = mhw_lag_extra.sea_in_study(full, events, lags, 99, 0, 0.05)       # the default: the calendar year
    pd.testing.assert_frame_equal(a, b)
    assert info_a == info_b


def test_one_austral_summer_whose_events_cross_the_new_year_gets_one_shift(monkeypatch, south):
    full, events = _frames_of(south)
    peaks = mhw_lag_extra._month_number(events["peak_date"])
    hy = study_frames.heatwave_year(events["peak_date"], 7).to_numpy()
    crossing = [y for y in set(hy) if len(set(events["peak_date"].dt.year[hy == y])) > 1]
    if not crossing:                                       # make one: a second event of the same summer, in January
        e = events[events["peak_date"].dt.month == 12].iloc[0]
        extra = e.copy()
        for c in ("start_date", "end_date", "peak_date"):
            extra[c] = e[c] + pd.Timedelta(days=25)
        events = pd.concat([events, extra.to_frame().T], ignore_index=True).astype(events.dtypes)
        peaks = mhw_lag_extra._month_number(events["peak_date"])
        hy = study_frames.heatwave_year(events["peak_date"], 7).to_numpy()
        crossing = [y for y in set(hy) if len(set(events["peak_date"].dt.year[hy == y])) > 1]
    calls = _capture_shifts(monkeypatch)
    _, info = mhw_lag_extra.sea_in_study(full, events, np.arange(-3, 13), 99, 0, 0.05, start_month=7)
    assert info["year_start_month"] == 7
    [c] = calls
    y = crossing[0]
    used = [i for i, p in enumerate(peaks) if (p - 6) // 12 in set(c["years"])]
    cols = [k for k, i in enumerate(used) if hy[i] == y]
    assert len(cols) >= 2 and all((c["shifts"][:, cols[0]] == c["shifts"][:, k]).all() for k in cols)


# --- the thermal dose counts heatwave years -------------------------------------------------------------------------------

def test_one_summer_above_the_threshold_across_the_new_year_is_one_heatwave_year(tmp_path):
    from climate_change_on_sea_urchins import dataset_builder, response_csv, thermal_legacy
    path = _write_study(tmp_path / "spec", imputation=False, baseline=(1995, 2004))
    d = yaml.safe_load(path.read_text())
    d["analysis"] = {"thermal_dose": {"threshold": {"method": "declared", "value_degC": 27.0, "source": "test"}}}
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    spec = load_study(path)
    sst = _sst_south().assign(Datetime=lambda x: pd.to_datetime(x["Datetime"]))
    sst["Temperature"] = sst["Temperature"].clip(upper=26.0)
    summer = sst["Datetime"].between("2009-12-20", "2010-01-10")       # one austral summer, two calendar years
    sst.loc[summer, "Temperature"] = 28.0
    resp = tmp_path / "response.csv"
    _response().to_csv(resp, index=False)
    series = response_csv.read_response(resp, spec.responses[0])
    ds = dataset_builder.build_dataset(sst=sst, response=series.series, imputation=None, baseline=(1995, 2004))
    run = study_frames.StudyRun(spec=spec, frames=study_frames.frames_from_dataset(ds, sst), out=tmp_path)
    assert run.year_start[0] == 7
    assert thermal_legacy.years_above(sst, 27.0, pd.Timestamp("1990-01-01"), pd.Timestamp("2020-01-01")) == [2009, 2010]
    with pytest.raises(study_frames.AnalysisNotApplicable, match="1 heatwave year"):
        thermal_legacy.run_in_study(run)
