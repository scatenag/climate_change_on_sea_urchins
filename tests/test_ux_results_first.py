"""The results first (the UX review of 27/12): the steps that are done fold into one line made from their values, the results open
with one card per section counted from analyses.json and the files of the analyses, a section of several analyses folds each one
under its headline, the technical footnotes go under "Technical notes", the demo is said once under the header (and above its
results), the page names no internal document, the wait says its steps, the results download as one ZIP, and deleting the data
asks first. No number of an analysis changes: the counts and the sentences are read from the files a run wrote."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from climate_change_on_sea_urchins import (analyses, app_entry, demo, demo_real, landing, own_data, panels, step_response,
                                           step_run, step_site)
from climate_change_on_sea_urchins.panels import (cu_speciation as cu_panel, glance, mhw_analysis as lag_panel,
                                                  thermal_legacy as thermal_panel, timeseries as ts_panel)
from test_demo import _banner, _demo_from_landing, _isolated  # noqa: F401
from test_demo_real import _real_from_landing
from test_engine import _run, _states, study  # noqa: F401
from test_landing import _app, _button
from test_step_response import _ctx, _generate, _shown

ADR = re.compile(r"ADR-\d{4}|docs/adr|docs/roadmap|STATO\.md")


# --- A1: a step that is done is one line, its content under "Show details" -----------------------------------------------

def _details(at):
    return [e for e in at.expander if e.label == own_data.DETAILS]


def test_a_done_step_is_one_line_from_its_values_with_its_content_under_show_details():
    at = _demo_from_landing()
    ctx = _ctx(at)
    line = step_site.summary_line(ctx)
    assert own_data.done_line(line, []) == f"✓ {line}" in [t.value for t in at.text]
    step1, view = ctx.data["step1"], ctx.data["step1_view"]
    for part in (step1["site"]["name"], f"{step1['start'][:4]}–{step1['end'][:4]}", f"+ {len(step1['variables'])} monthly series",
                 f"{view['n_events']} marine heatwaves", "synthetic"):
        assert part in line, part
    assert len(_details(at)) == 1                                              # step 1 folded, step 2 (to do) open
    assert [s.value for s in _details(at)[0].success]                          # what step 1 showed is under it
    at = _generate(at)
    at.run()                                                                   # the page starts with step 2 done: folded too
    assert len(_details(at)) == 2
    two = step_response.summary_line(_ctx(at))
    assert f"✓ {two}" in [t.value for t in at.text] and "known lag 3 months" in two and "seed 1" in two
    assert next(b for b in at.button if b.label == "Run the analysis")         # step 3 open


def test_the_line_of_the_real_demo_says_the_copy_the_monthly_series_and_the_heatwaves():
    at = _real_from_landing()
    ctx = _ctx(at)
    line = step_site.summary_line(ctx)
    assert line.startswith(demo_real.provenance()["site"]["name"]) and "2003–2026" in line
    assert f"+ {len(ctx.data['step1']['variables'])} monthly series (copy of real data)" in line
    assert f"{ctx.data['step1_view']['n_events']} marine heatwaves" in line


def test_change_choice_still_leaves_a_folded_demo():
    at = _generate(_demo_from_landing())
    at.run()
    _button(at, "Change").click().run()
    assert not at.exception and not _details(at) and at.session_state[app_entry.CHOICE_KEY] is None


# --- D2: the demo said once under the header ----------------------------------------------------------------------------

def test_the_synthetic_demo_is_said_once_under_the_header():
    at = _generate(_demo_from_landing())
    at.run()
    assert len(_banner(at)) == 1


def test_the_real_demo_is_said_once_under_the_header_and_its_banner_text_once_in_step_1():
    at = _generate(_real_from_landing())
    at.run()
    infos = [i.value for i in at.info]
    assert infos.count(demo_real.reminder()) == 1
    assert demo_real.banner(_ctx(at).data["step1"]) not in infos                     # no box: the text of step 1
    assert [m.value for m in at.markdown].count(demo_real.banner(_ctx(at).data["step1"])) == 1


# --- D1: the real demo's step 1, one line per series, the rest one level down ---------------------------------------------

def test_each_series_of_the_copy_is_one_line_and_its_datasets_and_scripts_are_in_where_the_copy_comes_from():
    at = _real_from_landing()
    step1 = _ctx(at).data["step1"]
    said = [s.value for s in at.success]
    assert said[0] == step_site.copy_line(step_site.catalog.get("sst_daily").label, "daily",
                                          step1, f"{step1['n_days']} days", step1["missing_days"])
    assert "daily" in step_site.catalog.get("sst_daily").label and said[0].startswith(step_site.catalog.get("sst_daily").label + ", 2003–2026 · ")
    for s in said:
        assert "cmems_" not in s and "scripts/" not in s and "STATO" not in s and "Copernicus Marine" in s
    where = next(e for e in at.expander if e.label == "Where the copy comes from")
    text = " ".join(m.value for m in where.markdown)
    assert "cmems_mod_med_phy-tem" in text and "scripts/" in text and "/issues/84" in text
    assert "examples/livorno_paracentrotus/study.yaml" in text                          # the study file: one level down too


def test_the_known_issues_are_one_folded_label_in_the_colour_of_a_warning():
    at = _real_from_landing()
    issues = demo_real.provenance()["known_issues"]
    label = step_site.KNOWN_ISSUES_LABEL.format(n=len(issues))
    assert label.startswith(":orange[") and f"({len(issues)})" in label
    [box] = [e for e in at.expander if e.label == label]
    assert not box.proto.expanded
    text = " ".join(m.value for m in box.markdown)
    assert all(demo_real.issue_line(r) in text for r in issues)
    assert not [w for w in at.warning if "/issues/" in w.value]                         # no longer three warnings


# --- D3: no internal reference in the texts of the page ------------------------------------------------------------------

def test_step_1_names_no_internal_document_not_even_where_the_copy_comes_from():
    for at in (_demo_from_landing(), _real_from_landing()):
        shown = " ".join(e.value for kind in (at.markdown, at.text, at.caption, at.warning, at.info, at.success, at.error)
                         for e in kind)
        assert not ADR.search(shown), ADR.search(shown)
    where = next(e for e in at.expander if e.label == "Where the copy comes from")
    assert "the project's working notes, entry of 28/11/2026" in " ".join(m.value for m in where.markdown)


def test_the_forecast_off_says_how_to_turn_it_on_and_the_recorded_reason_goes_to_the_technical_notes():
    reason = analyses.DECLARED_REASON.format("forecast")
    said = panels.user_reason(reason)
    assert "Step 2 → Advanced options → Forecast" in said and "analysis.forecast" not in said
    state = {"id": "forecast", "label": "Projection", "status": "not_applicable", "reasons": [reason], "note": "x", "notes": []}
    table = step_run.analyses_table([state])
    assert "analysis.forecast" not in table.to_string()
    notes = panels.technical_notes(state)
    assert any("analysis.forecast" in n for n in notes) and "Choice fixed in this version: x." in notes


# --- D4: the copper paragraph is not at step 1 ---------------------------------------------------------------------------

def test_outside_the_mediterranean_step_1_says_nothing_of_copper_and_the_copper_panel_does():
    for lat, lon in ((36.6, -122.2), (-33.9, 18.4), (43.4278, 10.3956)):
        assert not [n for n in step_site.assumption_notes(lat, lon) if "opper" in n or "alkalinity" in n]
    s = {"first_month": "2000-01", "last_month": "2003-12", "n_pre": 24, "n_post": 24, "share_reported": True,
         "split_date": "2002-01-01", "split_date_basis": "external"}
    assert analyses.CU_ALKALINITY_NOTE in cu_panel.limits_text(s)


# --- A4: the sections -----------------------------------------------------------------------------------------------------

def test_thermal_dose_and_copper_have_sections_of_their_own_on_the_page_the_landing_and_the_advanced_options():
    assert thermal_panel.SECTION == "Heat dose" and cu_panel.SECTION == "Chemistry"
    assert {"Heat dose", "Chemistry"} <= set(panels.SECTIONS) and set(panels.SECTION_ICONS) == set(panels.SECTIONS)
    cards = {name for name, _, _ in landing.result_sections()}
    assert {"Heat dose", "Chemistry"} <= cards
    from climate_change_on_sea_urchins import step_advanced
    by_block = {o.block: o.section for o in step_advanced.OPTIONS}
    assert by_block["thermal_legacy"] == "Heat dose" and by_block["cu_speciation"] == "Chemistry"


# --- the two demos, run once for this module as the app runs them (step 1 demo, step 2 test series, step 3) -----------------

@pytest.fixture(scope="module")
def demos(tmp_path_factory):
    """The run folders of the synthetic demo and of the demo on the copy of real data, each with the test series of step 2
    (seed 1, lag 3), made as the app makes them; never a download."""
    from climate_change_on_sea_urchins import known_truth, run_study
    from climate_change_on_sea_urchins.app_entry import SessionContext
    root, out = tmp_path_factory.mktemp("demos"), {}
    for name, module in (("synthetic", demo), ("real", demo_real)):
        workdir = root / name
        workdir.mkdir()
        ctx = SessionContext("x" * 32, workdir)
        module.start(ctx)
        s1 = ctx.data["step1"]
        folder = workdir / "study"
        truth = known_truth.make_study(workdir / "inputs" / "sst_daily.csv", folder, seed=1, lat=s1["site"]["lat"],
                                       lon=s1["site"]["lon"], baseline=tuple(s1["baseline"]), lag=3, signal_share=0.5,
                                       name=s1["site"]["name"], variables=tuple(s1.get("variables", {})))
        if module is demo:
            demo.mark_study(folder / "study.yaml", demo.seed_of(ctx), truth)
        else:
            demo_real.mark_study(folder / "study.yaml")
        assert run_study.run_study(folder / "study.yaml", folder, workdir / "run") == 0
        out[name] = workdir / "run"
    return out


def _grouped(out):
    states = json.loads((out / "analyses.json").read_text())["analyses"]
    grouped = panels.by_section(states)
    for name in reversed(panels.DATA_PANELS):
        grouped[panels.panel(name).SECTION].insert(0, {"id": name})
    return states, grouped


def _state_app(out, analysis_id):
    """The panel of one analysis as its section draws it (render_state)."""
    script = ("import json\nfrom pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstate = [s for s in json.loads((out / 'analyses.json').read_text())['analyses'] "
              f"if s['id'] == {analysis_id!r}][0]\npanels.render_state(out, state)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _all_text(at) -> str:
    return " ".join(str(e.value) for kind in (at.markdown, at.caption, at.info, at.warning, at.success, at.error) for e in kind)


# --- A2 and B1: each card counts what its panel counts, from the panel's own glance() -------------------------------------

def _numbers(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", text)]


# For each analysis whose card counts something: what its panel's own sentence says of the count (passing, of), read from the
# sentence the panel shows. The card must say the same.
PANEL_COUNT = {
    "timeseries": lambda h: tuple(map(int, re.search(r"(\d+) of (\d+) tested series have a trend", h).groups())),
    "period_split": lambda h: (lambda m: (int(m.group(2)), int(m.group(1))))(re.search(r"(\d+) of \d+ series compared, (\d+) with", h)),
    "mhw_analysis": lambda h: (0 if "no lag passes" in h else len(_numbers(re.search(r"lags? ([\d, ]+) pass", h).group(1))), None),
    "mhw_lag_extra": lambda h: tuple(map(int, re.search(r"(\d+) of (\d+) lags tested differ", h).groups())),
    "mhw_lag_annual": lambda h: (int(" It survives the Benjamini-Hochberg" in h), 1),
    "mhw_annual_changepoint": lambda h: (h.count("a change of level after"), h.count(": ")),
    "thermal_legacy": lambda h: (lambda w: (0 if w == "none" else w.count("months"), None))(
        re.search(r"Both tests agree after correcting for the windows: ([^;]+);", h).group(1)),
}


@pytest.mark.parametrize("analysis_id", sorted(PANEL_COUNT))
def test_the_card_of_a_counted_analysis_says_what_its_panel_says_on_both_demos(demos, analysis_id):
    for name, out in demos.items():
        state = _states(out)[analysis_id]
        if state["status"] != "runs":
            continue
        g = panels.glance_of(analysis_id, out)
        assert not g.get("error"), g
        assert g["headline"] in _all_text(_state_app(out, analysis_id)), (name, analysis_id)    # the panel shows that sentence
        passing, of = PANEL_COUNT[analysis_id](g["headline"])
        assert g["passing"] == passing, (name, analysis_id, g)
        if of is not None:
            assert g["of"] == of, (name, analysis_id, g)
        line = panels.count_line(g)
        assert f"{g['passing']} of {g['of']} {g['label']}" in line
        cards = {c["section"]: c for c in glance.section_cards(out, _grouped(out)[1])}
        assert (state["label"], line) in cards[panels.panel(analysis_id).SECTION]["lines"]


def test_the_trend_card_counts_the_series_whose_corrected_p_passes(demos, tmp_path):
    # Independent of the panel, which shares the count with the card: the series of the file whose BH p is below alpha. On both
    # demos every series has a trend, so a copy where two of them have none is checked too.
    s = json.loads((demos["synthetic"] / "timeseries_summary.json").read_text())
    tested = [c for c, v in s["series"].items() if (v.get("trend_test") or {}).get("p_bh") is not None]
    for c in tested[:2]:
        s["series"][c]["trend_test"]["p_bh"] = 0.9
    s["trend_tests"]["significant_bh"] = sum(s["series"][c]["trend_test"]["p_bh"] < s["alpha"] for c in tested)
    (tmp_path / "timeseries_summary.json").write_text(json.dumps(s))
    for out in (*demos.values(), tmp_path):
        s = json.loads((out / "timeseries_summary.json").read_text())
        p = [s["series"][c]["trend_test"]["p_bh"] for c in s["series"] if (s["series"][c].get("trend_test") or {}).get("p_bh") is not None]
        g = ts_panel.glance(out)
        assert (g["passing"], g["of"]) == (sum(x < s["alpha"] for x in p), len(p)), (out, g)
    assert g["passing"] == len(p) - 2 > 0


def test_on_the_real_demo_the_heat_dose_card_says_no_robust_window_as_the_panel_does(demos):
    out = demos["real"]
    s = json.loads((out / "thermal_legacy_summary.json").read_text())
    assert s["windows_robust"] == [] and any(w["partial_p_bonferroni"] < s["alpha"] for w in s["per_window"])  # one raw p passes
    g = thermal_panel.glance(out)
    assert g["passing"] == 0 and "Both tests agree after correcting for the windows: none;" in g["headline"]
    assert panels.count_line(g).startswith("0 of 3 windows where both tests agree")
    assert f"rank test only: {len(s['windows_suggestive_rank_only'])}" in panels.count_line(g)


def test_the_heatwaves_and_response_card_counts_only_the_response(tmp_path):
    rows = [{"variable": v, "lag": k, "p_value": 0.001, "p_bh": p, "p_bh_all": p, "spearman_r": -0.5, "n": 40,
             "min_detectable_r": 0.3} for v, p in (("response", 0.2), ("pH", 0.001), ("O2", 0.001)) for k in range(3)]
    pd.DataFrame(rows).to_csv(tmp_path / "ccf_results_diff.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "ccf_results.csv", index=False)
    (tmp_path / "granger_results.json").write_text(json.dumps({"pH": {"p": {"1": 0.001}, "p_fdr": {"1": 0.001}}}))
    (tmp_path / "mhw_analysis_summary.json").write_text(json.dumps({"alpha": 0.05}))
    (tmp_path / "run.json").write_text(json.dumps({"parameters": {"response_label": "R", "adverse_direction": "decrease"}}))
    g = lag_panel.glance(tmp_path)
    assert (g["passing"], g["of"], g["label"]) == (0, 3, "lags of the response")
    assert g["headline"].startswith("R: no lag passes the correction")


def test_the_card_of_the_annual_change_point_reads_the_flag_of_the_panel(tmp_path):
    # Since #111 the flag is the Bonferroni p over the two metrics below alpha; the card reads the flag, not the p values.
    from climate_change_on_sea_urchins.panels import mhw_annual_changepoint as acp
    v = {"metric": "total_mhw_days_only", "years": [2000, 2001, 2002], "values": [1, 2, 9], "break_year": 2002, "ci90_lo_year": 2001,
         "ci90_hi_year": 2002, "alpha": 0.05, "bootstrap_p": 0.01, "p_bonferroni": 0.02, "B": 999, "significant": True}
    w = {**v, "metric": "composite_zscore_4_descriptors", "bootstrap_p": 0.03, "p_bonferroni": 0.06, "significant": False}
    (tmp_path / "mhw_annual_changepoint.json").write_text(json.dumps({"variants": [v, w]}))
    g = acp.glance(tmp_path)
    assert g["passing"] == 1 == sum(acp.changed(x) for x in (v, w))
    assert "a change of level after 2001" in g["headline"] and "no significant change of level" in g["headline"]
    assert panels.count_line(g) == ("1 of 2 annual heatwave series with a change of level significant after the correction for "
                                    "many tests · after Bonferroni over the two metrics")


def test_a_raw_p_below_alpha_that_bonferroni_does_not_keep_is_no_change_on_the_card_as_on_the_panel(demos, tmp_path):
    import shutil
    out = tmp_path / "run"
    shutil.copytree(demos["synthetic"], out)
    res = json.loads((out / "mhw_annual_changepoint.json").read_text())
    for v in res["variants"]:                                  # raw p below alpha, Bonferroni over the two metrics not
        v.update(bootstrap_p=0.03, p_bonferroni=0.06, significant=False)
    (out / "mhw_annual_changepoint.json").write_text(json.dumps(res))
    g = panels.glance_of("mhw_annual_changepoint", out)
    text = _all_text(_state_app(out, "mhw_annual_changepoint"))
    assert g["headline"] in text and "a change of level after" not in g["headline"]
    assert all(f"p = 0.03 with {v['B']} bootstrap draws, 0.06 after Bonferroni" in g["headline"] for v in res["variants"])
    assert (g["passing"], g["of"]) == (0, 2) == (text.count("a change of level after"), len(res["variants"]))
    cards = {c["section"]: c for c in glance.section_cards(out, _grouped(out)[1])}
    section = panels.panel("mhw_annual_changepoint").SECTION
    assert any(line.startswith("0 of 2 annual heatwave series") for _, line in cards[section]["lines"])


def test_the_card_keeps_the_whole_headline_with_its_caveats(demos):
    out = demos["synthetic"]
    cards = {c["section"]: c for c in glance.section_cards(out, _grouped(out)[1])}
    ps = panels.glance_of("period_split", out)["headline"]
    assert cards["Before / after"]["headline"] == ps and ps.count(". ") >= 1 and "Descriptive, not a proof" in ps
    assert cards["Heat dose"]["headline"] == thermal_panel.glance(out)["headline"]
    assert not hasattr(panels, "first_sentence")


def test_the_words_of_the_cards(demos):
    out = demos["synthetic"]
    lines = {label: line for c in glance.section_cards(out, _grouped(out)[1]) for label, line in c["lines"]}
    label = {s["id"]: s["label"] for s in json.loads((out / "analyses.json").read_text())["analyses"]}
    assert lines[label["correlations"]] == "descriptive: no correction for many tests"
    assert lines[label["regime_shift"]] == "descriptive: no correction for many tests"
    for analysis_id in ("changepoint", "stationarity", "mhw_robustness"):
        assert lines[label[analysis_id]].startswith("not counted: ")
    assert "significant after the correction for many tests" in lines[label["timeseries"]]
    assert not any("passing their correction" in x for x in lines.values())
    cu = panels.count_line({"headline": "x", "passing": None, "note": "not counted: its p values are descriptive"})
    assert cu == "not counted: its p values are descriptive"
    assert panels.count_line({"passing": None, "note": "not counted: one test (its p from shifts of the exposure in time), no "
                              "correction for many tests"}).startswith("not counted: one test")


def test_an_exploratory_analysis_is_said_so_on_its_card_and_on_its_label(demos):
    out = demos["synthetic"]
    state = _states(out)["mhw_lag_annual"]
    g = panels.glance_of("mhw_lag_annual", out)
    assert g["exploratory"] and panels.count_line(g).startswith("exploratory · ")
    assert "exploratory" in panels.expander_label(state, out)
    s = json.loads((out / "mhw_lag_annual_summary.json").read_text())
    assert g["of"] == 1 and g["passing"] == int(s["best_signal"]["p_detrended_fdr_bh"] < s["alpha"])   # only what it speaks of


def test_an_error_of_a_panel_stays_on_its_card_and_its_label(demos, monkeypatch):
    out = demos["synthetic"]
    from climate_change_on_sea_urchins.panels import stationarity as st_panel
    monkeypatch.setattr(st_panel, "glance", lambda out: (_ for _ in ()).throw(RuntimeError("boom")))
    lines = {label: line for c in glance.section_cards(out, _grouped(out)[1]) for label, line in c["lines"]}
    state = _states(out)["stationarity"]
    assert lines[state["label"]] == "headline not available: RuntimeError: boom"
    assert panels.expander_label(state, out).endswith("headline not available: RuntimeError: boom")


def test_the_cards_count_the_analyses_and_their_tests_from_analyses_json(demos):
    for out in demos.values():
        states, grouped = _grouped(out)
        cards = {c["section"]: c for c in glance.section_cards(out, grouped)}
        assert list(cards) == [s for s in panels.SECTIONS if grouped[s]]
        for section, card in cards.items():
            here = [s for s in states if panels.panel(s["id"]) and s["id"] not in panels.DATA_PANELS
                    and panels.panel(s["id"]).SECTION == section]
            assert card["ran"] == sum(s["status"] == "runs" for s in here)
            assert card["off"] == sum(s["status"] == "not_applicable" for s in here)
            assert card["tests"] == sum(int(s.get("tests") or 0) for s in here if s["status"] == "runs")
            assert [label for label, _ in card["lines"]] == ([s["label"] for s in here if s["status"] == "runs"]
                                                           + [s["label"] for s in here if panels.off_hint(s)])


def _sections_app(out, states):
    script = ("import json\nfrom pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              "panels.render_sections(out, states)\n")
    return AppTest.from_string(script, default_timeout=120).run()


def test_the_page_opens_with_the_cards_and_a_card_opens_its_section(demos):
    out = demos["synthetic"]
    states, grouped = _grouped(out)
    at = _sections_app(out, states)
    assert not at.exception, [e.value for e in at.exception]
    assert "#### Results at a glance" in [m.value for m in at.markdown]
    section = next(r for r in at.radio if r.key == "s3_section")
    target = [s for s in panels.SECTIONS if grouped[s]][-1]
    assert section.value != target
    next(b for b in at.button if b.key == f"s3_section_open_{target}").click().run()
    assert next(r for r in at.radio if r.key == "s3_section").value == target


def test_a_section_of_several_analyses_folds_each_under_what_its_card_says_the_first_open(demos):
    out = demos["synthetic"]
    states, grouped = _grouped(out)
    at = _sections_app(out, states)
    name = "Heatwaves and response"
    next(r for r in at.radio if r.key == "s3_section").set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    entries = [e for e in grouped[name] if e["id"] not in panels.DATA_PANELS]
    labels = [panels.expander_label(e, out) for e in entries]
    folded = [e for e in at.expander if e.label in labels]
    assert [e.label for e in folded] == labels and len(labels) > 1
    assert folded[0].proto.expanded and not any(e.proto.expanded for e in folded[1:])
    for label, state in zip(labels, entries):     # an analysis that is off (the DLNM without R, as on CI) says so instead
        tail = panels.count_line(panels.glance_of(state["id"], out)) if state["status"] == "runs" else "off for this study"
        assert label == f"**{state['label']}** — " + tail
    assert any(state["status"] == "runs" for state in entries[1:])


# --- B5: the notes, by the kind each one is written with ------------------------------------------------------------------

def test_every_note_of_a_run_has_a_declared_kind(demos):
    from climate_change_on_sea_urchins import study_frames
    for out in demos.values():
        for s in json.loads((out / "analyses.json").read_text())["analyses"]:
            if s["status"] == "runs" and s["id"] != "ccf_sst_anomaly":        # the lag correlation of the command writes no note
                assert len(s["note_kinds"]) == len(s["notes"]) and set(s["note_kinds"]) <= set(study_frames.NOTE_KINDS), s["id"]
            assert s["note_kind"] in ("choice", "assumption")


def test_the_notes_of_the_data_and_the_assumptions_are_shown_with_the_panel_the_others_folded(demos):
    seen = set()
    for out in demos.values():
        for s in json.loads((out / "analyses.json").read_text())["analyses"]:
            if s["status"] != "runs" or not panels.panel(s["id"]):
                continue
            at = _state_app(out, s["id"])
            folded = " ".join(m.value for e in at.expander if e.label == panels.TECHNICAL_NOTES for m in e.markdown)
            outside = " ".join(c.value for c in at.caption) + " " + " ".join(w.value for w in at.warning)
            for note, kind in panels.shown_notes(s):
                assert note in outside and note not in folded, (s["id"], note)
                seen.add(kind)
            for note in panels.technical_notes(s):
                assert note in folded, (s["id"], note)
    assert {"data", "assumption", "exploratory"} <= seen


def test_the_kinds_are_those_of_the_notes_named_by_the_review(demos):
    kinds = {}
    for out in demos.values():
        for s in json.loads((out / "analyses.json").read_text())["analyses"]:
            for n, k in zip(s.get("notes") or [], s.get("note_kinds") or []):
                kinds[n] = k
    def kind_of(words):
        found = {k for n, k in kinds.items() if words in n}
        assert found, words
        return found
    assert kind_of("made mostly of zeros") == {"data"}
    assert kind_of("with months missing between them they are approximate") == {"data"}
    assert kind_of("the strongest cell is chosen among") == {"exploratory"}
    assert analyses.get("mhw_lag_extra").note_kind == "assumption"                         # the hemisphere
    assert analyses.get("mhw_lag_annual").note_kind == analyses.get("mhw_annual_changepoint").note_kind == "assumption"
    assert analyses.get("forecast").note_kind == "choice"


def test_the_table_of_all_the_analyses_has_its_note_column_again():
    state = {"id": "forecast", "label": "Projection", "status": "not_applicable",
             "reasons": [analyses.DECLARED_REASON.format("forecast")], "note": "its model is fixed", "notes": []}
    table = step_run.analyses_table([state])
    assert list(table.columns) == ["analysis", "state", "why", "note"] and table.loc[0, "note"] == "its model is fixed"
    assert "analysis.forecast" not in table.loc[0, "why"]


# --- B6: a folded step says its warnings and opens -----------------------------------------------------------------------

def _folded(at):
    """The lines and the details of the folded steps, in their order."""
    return [t.value for t in at.text if t.value.startswith("✓ ")], [e for e in at.expander if e.label == own_data.DETAILS]


def test_the_real_demo_step_1_marks_its_known_data_issues_and_stays_folded():
    # Decision of the owner (28/12): the known issues of the copy are properties of the data, not warnings about what the user did.
    at = _real_from_landing()
    ctx = _ctx(at)
    issues = demo_real.provenance()["known_issues"]
    assert step_site.step_warnings(ctx) == [] and len(step_site.step_notices(ctx)) == len(issues) > 1
    lines, details = _folded(at)
    assert lines == [own_data.done_line(step_site.summary_line(ctx), [], step_site.step_notices(ctx))]
    assert lines[0].endswith(f" · ⚠ {len(issues)} known data issues, see details") and "warning" not in lines[0]
    assert not details[0].proto.expanded
    assert len([e for e in details[0].expander if e.label == step_site.KNOWN_ISSUES_LABEL.format(n=len(issues))]) == 1


def test_a_short_baseline_still_opens_the_real_demo_step_1_with_its_issues_marked():
    at = _real_from_landing()
    ctx = _ctx(at)
    ctx.data["step1"]["warnings"] = ["The baseline is shorter than 30 years."]
    at.run()
    lines, details = _folded(at)
    assert "⚠ 1 warning, see details" in lines[0] and "known data issues" in lines[0]
    assert details[0].proto.expanded


def test_a_step_1_whose_heatwaves_cannot_be_detected_says_so_and_opens():
    at = _demo_from_landing()
    ctx = _ctx(at)
    ctx.data["step1_view"]["error"] = "the baseline years have no complete year"
    at.run()
    line = step_site.summary_line(ctx)
    assert "heatwave detection failed" in line and "marine heatwave" not in line
    lines, details = _folded(at)
    assert lines == [own_data.done_line(line, step_site.step_warnings(ctx))] and "⚠ 1 warning, see details" in lines[0]
    assert details[0].proto.expanded


def test_the_synthetic_demo_folds_its_steps_with_no_warning():
    at = _generate(_demo_from_landing())
    at.run()
    ctx = _ctx(at)
    assert step_site.step_warnings(ctx) == [] and step_response.step_warnings(ctx) == []
    lines, details = _folded(at)
    assert len(details) == 2 and not any(d.proto.expanded for d in details) and not any("⚠" in x for x in lines)


def test_step_1_counts_the_baseline_warnings_the_later_start_and_the_assumptions(monkeypatch):
    ctx = type("C", (), {})()
    ctx.data = {"step1": {"warnings": ["short baseline"], "start_note": "starts later", "site": {"lat": -33.9, "lon": 18.4},
                          "variables": {"ph_monthly": {"note": "pH starts in 1993"}}}, "step1_view": {"error": None}}
    got = step_site.step_warnings(ctx)
    assert got[:3] == ["short baseline", "starts later", "pH starts in 1993"]
    assert got[3:] == step_site.assumption_notes(-33.9, 18.4) and got[3:]


def _csv_series(months):
    return pd.DataFrame({"Datetime": pd.to_datetime(months), "value": [1.0] * len(months)})


def test_step_2_counts_no_month_in_the_period_too_few_pairs_and_the_suspect_codes():
    step1 = {"start": "2003-01-01", "end": "2010-12-31"}
    ctx = type("C", (), {})()
    ctx.data = {"step1": step1, "step2": {"kind": "csv", "series": _csv_series(["1990-01-01", "1990-02-01"]), "suspects": []}}
    [w] = step_response.step_warnings(ctx)
    assert "no month inside the temperature period" in w
    ctx.data["step2"]["series"] = _csv_series(["2005-01-01", "2005-03-01"])
    [w] = step_response.step_warnings(ctx)
    assert "pairs of consecutive months" in w
    ctx.data["step2"].update(series=_csv_series(pd.date_range("2004-01-01", periods=60, freq="MS")), suspects=["-999 looks like a code"])
    assert step_response.step_warnings(ctx) == ["-999 looks like a code"]


# --- E1: the wait ---------------------------------------------------------------------------------------------------------

def test_the_steps_of_a_run_are_listed_with_the_done_the_current_and_the_names_of_the_registry():
    steps = [{"name": "load_study", "status": "done"}, {"name": "analysis:timeseries", "status": "running"},
             {"name": "analysis:dlnm", "status": "pending"}]
    lines = step_run.steps_markdown(steps).split("  \n")
    assert lines[0] == f"✓ {step_run.STEP_NAMES['load_study']}"
    assert lines[1] == f"⏳ **{analyses.get('timeseries').label}**"
    assert lines[2] == f"· {analyses.get('dlnm').label}"
    assert step_run.step_words(None) == "start" and not hasattr(step_run, "step_label")


def test_while_the_run_goes_the_page_lists_its_steps_and_says_the_usual_time():
    state = {"status": "running", "step": "analysis:timeseries", "elapsed": 12,
             "steps": [{"name": "load_study", "status": "done"}, {"name": "analysis:timeseries", "status": "running"}]}
    script = ("from pathlib import Path\nfrom climate_change_on_sea_urchins import step_run\n"
              "real = step_run.read_state\n"
              f"step_run.read_state = lambda ctx: {state!r}\n"
              "try:\n    step_run._follow(None)\nfinally:\n    step_run.read_state = real\n")
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert step_run.USUAL_TIME in " ".join(i.value for i in at.info)
    assert step_run.steps_markdown(state["steps"]) in [m.value for m in at.markdown]
    assert step_run.read_state.__name__ == "read_state"                                    # put back for the other tests


def test_when_the_run_ends_the_page_goes_to_the_result_once(monkeypatch):
    source = Path(step_run.__file__).read_text()
    assert 'ctx.data["run"]["scroll"] = True' in source and 'pop("scroll", False)' in source
    assert f'id="{step_run.RESULT_ANCHOR}"' in step_run.SCROLL_HTML and "scrollIntoView" in step_run.SCROLL_HTML
    sent = []
    monkeypatch.setattr(step_run.st, "html", lambda body, **kw: sent.append((body, kw)))
    assert step_run.scroll_to_result() and sent == [(step_run.SCROLL_HTML, {"unsafe_allow_javascript": True})]

    def older(body, **kw):
        if kw:
            raise TypeError("html() got an unexpected keyword argument 'unsafe_allow_javascript'")
    monkeypatch.setattr(step_run.st, "html", older)
    assert step_run.scroll_to_result() is False                                            # no scroll, no error


# --- D3: no internal reference on the results page ------------------------------------------------------------------------

def test_the_results_page_names_no_internal_document(demos):
    for out in demos.values():
        states, grouped = _grouped(out)
        at = _sections_app(out, states)
        texts = []
        for section in [s for s in panels.SECTIONS if grouped[s]]:
            next(r for r in at.radio if r.key == "s3_section").set_value(section).run()
            assert not at.exception, [e.value for e in at.exception]
            texts.append(_all_text(at))
        shown = " ".join(texts)
        assert not ADR.search(shown), ADR.search(shown)
    run = json.loads((demos["real"] / "run.json").read_text())
    manifests = [run["download_manifest"], *run["variable_manifests"].values()]
    assert not ADR.search(demo_real.copy_note(manifests))
    assert "the project's working notes" in demo_real.copy_note(manifests)


# --- E2: the ZIP ----------------------------------------------------------------------------------------------------------

def test_the_zip_holds_the_run_and_the_study_with_their_manifests_and_nothing_named_like_a_credential(study, tmp_path):
    spec, inputs, _ = study
    workdir = tmp_path / "session"
    _run((spec, inputs, workdir / step_run.RUN_DIR))
    (workdir / "study").mkdir(exist_ok=True)
    (workdir / "study" / "study.yaml").write_text("x: 1\n")
    (workdir / "study" / "sst_daily.manifest.json").write_text("{}")
    real = {p.relative_to(workdir).as_posix() for f in step_run.ZIP_FOLDERS for p in (workdir / f).rglob("*") if p.is_file()}
    assert not [n for n in real if any(step_run.zip_excluded(part) for part in n.split("/"))]   # none exists in a real run
    for planted in ("run/credentials.json", "run/.netrc", "study/secrets.txt", "run/run.log"):
        (workdir / planted).write_text("secret")
    names = set(zipfile.ZipFile(io.BytesIO(step_run.results_zip(workdir))).namelist())
    assert names == real
    assert {"run/run.json", "run/analyses.json", "run/ccf.csv", "run/dataset/dataset.manifest.json", "study/study.yaml",
            "study/sst_daily.manifest.json"} <= names


def test_the_zip_hides_the_session_folder_in_analyses_json(study, tmp_path):
    spec, inputs, _ = study
    workdir = tmp_path / "session"
    out = _run((spec, inputs, workdir / step_run.RUN_DIR))
    doc = json.loads((out / "analyses.json").read_text())
    doc["analyses"][0]["reasons"] = [f"OSError: {workdir}/run/x.csv not found"]
    (out / "analyses.json").write_text(json.dumps(doc))
    inside = json.loads(zipfile.ZipFile(io.BytesIO(step_run.results_zip(workdir))).read("run/analyses.json"))
    assert inside["analyses"][0]["reasons"] == ["OSError: <session folder>/run/x.csv not found"]
    assert str(workdir) not in json.dumps(inside)


def test_the_name_of_the_zip_comes_from_the_label_and_the_day():
    assert step_run.zip_name("My site / test (2)", "2026-12-27T10:00:00+00:00") == "My-site-test-2_2026-12-27_results.zip"
    assert step_run.zip_name("../../etc", "2026-01-02T00:00") == "etc_2026-01-02_results.zip"
    assert step_run.zip_name(None, "2026-01-02") == "study_2026-01-02_results.zip"


def test_the_zip_is_built_when_pressed_and_never_kept_in_the_session():
    source = Path(step_run.__file__).read_text()
    assert 'run_record["zip"]' not in source and "lambda: results_zip(workdir)" in source


def test_the_dataset_of_the_copy_of_real_data_carries_its_credit(demos):
    real = json.loads((demos["real"] / "dataset" / "dataset.manifest.json").read_text())
    assert real["credit"] == demo_real.credit()
    assert "credit" not in json.loads((demos["synthetic"] / "dataset" / "dataset.manifest.json").read_text())


# --- E3: deleting asks first ----------------------------------------------------------------------------------------------

def test_delete_my_data_asks_first_and_cancel_keeps_everything():
    at = _demo_from_landing()
    folder = _ctx(at).workdir
    _button(at, app_entry.DELETE_BUTTON).click().run()
    assert folder.is_dir() and app_entry.CONFIRM_TEXT in [w.value for w in at.warning]
    _button(at, app_entry.CANCEL_DELETE).click().run()
    assert folder.is_dir() and _button(at, app_entry.DELETE_BUTTON)
    _button(at, app_entry.DELETE_BUTTON).click().run()
    _button(at, app_entry.CONFIRM_DELETE).click().run()
    assert not folder.exists() and _ctx(at).workdir != folder


# --- the way to turn on an analysis that is off only because the study does not ask for it (B5c, PROVISIONAL) -------------------

def test_the_forecast_off_because_not_asked_says_where_to_declare_it_on_its_card_and_in_its_section(tmp_path):
    from climate_change_on_sea_urchins import analyses, panels
    from climate_change_on_sea_urchins.panels import glance
    off = {"id": "forecast", "label": "Forecast", "status": "not_applicable", "reasons": [analyses.DECLARED_REASON.format("forecast")]}
    assert panels.OFF_HINT_FORECAST == "Off: declare it in Step 2 → Advanced options → Forecast (variables, horizon, scenarios)"
    assert panels.off_hint(off) == panels.OFF_HINT_FORECAST
    other = {**off, "reasons": ["it needs at least 72 consecutive months"]}
    both = {**off, "reasons": [*off["reasons"], *other["reasons"]]}
    assert panels.off_hint(other) is None and panels.off_hint(both) is None and panels.off_hint({**off, "status": "runs"}) is None
    card = next(c for c in glance.section_cards(tmp_path, {"Forecast": [off]}))
    assert ("Forecast", panels.OFF_HINT_FORECAST) in card["lines"]
    assert panels.OFF_HINT_FORECAST in panels.glance_text(card)
