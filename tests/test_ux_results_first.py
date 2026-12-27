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
    assert f"✓ {line}" in [t.value for t in at.text]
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

def test_step_1_names_no_internal_document_outside_where_the_copy_comes_from():
    for at in (_demo_from_landing(), _real_from_landing()):
        down = {m.value for e in at.expander if e.label == "Where the copy comes from" for m in e.markdown}
        shown = " ".join(e.value for kind in (at.markdown, at.text, at.caption, at.warning, at.info, at.success, at.error)
                         for e in kind if e.value not in down)
        assert not ADR.search(shown), ADR.search(shown)


def test_the_forecast_off_says_how_to_turn_it_on_and_the_recorded_reason_goes_to_the_technical_notes():
    reason = analyses.DECLARED_REASON.format("forecast")
    said = panels.user_reason(reason)
    assert "Step 2 → Advanced options → Forecast" in said and "analysis.forecast" not in said
    state = {"id": "forecast", "label": "Projection", "status": "not_applicable", "reasons": [reason], "note": "x", "notes": []}
    table = step_run.analyses_table([state])
    assert "analysis.forecast" not in table.to_string() and "note" not in table.columns
    assert any("analysis.forecast" in n for n in panels.technical_notes(state))
    assert any("analysis.forecast" in line and "Choice fixed in this version: x." in line for line in step_run.table_notes([state]))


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


# --- A2 and A3 on a real run ---------------------------------------------------------------------------------------------

def _grouped(out):
    states = json.loads((out / "analyses.json").read_text())["analyses"]
    grouped = panels.by_section(states)
    for name in reversed(panels.DATA_PANELS):
        grouped[panels.panel(name).SECTION].insert(0, {"id": name})
    return states, grouped


def test_the_cards_count_from_analyses_json_and_the_files_and_take_the_first_sentence_of_the_panels(study):
    out = _run(study)
    states, grouped = _grouped(out)
    cards = {c["section"]: c for c in glance.section_cards(out, grouped)}
    assert list(cards) == [s for s in panels.SECTIONS if grouped[s]]
    for section, card in cards.items():
        here = [s for s in states if panels.panel(s["id"]) and s["id"] not in panels.DATA_PANELS
                and panels.panel(s["id"]).SECTION == section]
        assert card["ran"] == sum(s["status"] == "runs" for s in here)
        assert card["off"] == sum(s["status"] == "not_applicable" for s in here)
        assert card["tests"] == sum(int(s.get("tests") or 0) for s in here if s["status"] == "runs")
    by_id = _states(out)
    if by_id["mhw_analysis"]["status"] == "runs":
        summary = json.loads((out / "mhw_analysis_summary.json").read_text())
        assert glance.passing("mhw_analysis", out) == sum(f.get("significant", 0) for f in summary["tests"]["families"]
                                                         if f.get("inferential"))
    if by_id["timeseries"]["status"] == "runs":
        summary = json.loads((out / "timeseries_summary.json").read_text())
        assert glance.passing("timeseries", out) == summary["trend_tests"]["significant_bh"]
        assert cards["Time series"]["headline"] == ts_panel.overview(summary)
    assert glance.passing("correlations", out) is None and glance.passing("regime_shift", out) is None    # descriptive


def test_a_count_of_results_passing_reads_the_corrected_value_not_the_raw_one(tmp_path):
    (tmp_path / "mhw_annual_changepoint.json").write_text(json.dumps({"variants": [
        {"alpha": 0.05, "bootstrap_p": 0.03, "p_bonferroni": 0.06, "significant": True},
        {"alpha": 0.05, "bootstrap_p": 0.01, "p_bonferroni": 0.02, "significant": True}]}))
    assert glance.passing("mhw_annual_changepoint", tmp_path) == 1


def test_the_first_sentence_of_a_headline():
    assert panels.first_sentence("6 of 6 series (Hobday et al. 2016). Then more.") == "6 of 6 series (Hobday et al. 2016)."
    assert panels.first_sentence("p = 0.007 with 999 draws. Mean before 31.4") == "p = 0.007 with 999 draws."
    assert panels.first_sentence("One sentence only") == "One sentence only"


def _sections_app(out, states):
    script = ("import json\nfrom pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstates = json.loads((out / 'analyses.json').read_text())['analyses']\n"
              "panels.render_sections(out, states)\n")
    return AppTest.from_string(script, default_timeout=120).run()


def test_the_page_opens_with_the_cards_and_a_card_opens_its_section(study):
    out = _run(study)
    states, grouped = _grouped(out)
    at = _sections_app(out, states)
    assert not at.exception, [e.value for e in at.exception]
    assert "#### Results at a glance" in [m.value for m in at.markdown]
    section = next(r for r in at.radio if r.key == "s3_section")
    target = [s for s in panels.SECTIONS if grouped[s]][-1]
    assert section.value != target
    next(b for b in at.button if b.key == f"s3_section_open_{target}").click().run()
    assert next(r for r in at.radio if r.key == "s3_section").value == target


def test_a_section_of_several_analyses_folds_each_under_its_headline_the_first_open(study):
    out = _run(study)
    states, grouped = _grouped(out)
    at = _sections_app(out, states)
    name = next(s for s in panels.SECTIONS if len([e for e in grouped[s] if e["id"] not in panels.DATA_PANELS]) > 1)
    next(r for r in at.radio if r.key == "s3_section").set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    entries = [e for e in grouped[name] if e["id"] not in panels.DATA_PANELS]
    labels = [panels.expander_label(e, out) for e in entries]
    folded = [e for e in at.expander if e.label in labels]
    assert [e.label for e in folded] == labels
    assert folded[0].proto.expanded and not any(e.proto.expanded for e in folded[1:])
    for e, state in zip(folded, entries):
        assert e.label.startswith(f"**{state['label']}**")
        head = glance.headline(state["id"], out) if state["status"] == "runs" else None
        if head:
            assert panels.first_sentence(head) in e.label


# --- A5: the technical notes ---------------------------------------------------------------------------------------------

def test_the_footnotes_of_an_analysis_are_under_technical_notes_not_captions(study):
    out = _run(study)
    states, _ = _grouped(out)
    noted = next(s for s in states if s["status"] == "runs" and s.get("note") and panels.panel(s["id"])
                 and s["id"] not in panels.DATA_PANELS)
    script = ("import json\nfrom pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
              f"out = Path({str(out)!r})\nstate = [s for s in json.loads((out / 'analyses.json').read_text())['analyses'] "
              f"if s['id'] == {noted['id']!r}][0]\npanels.render_state(out, state)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    fixed = panels.FIXED_CHOICE.format(noted["note"])
    assert not [c for c in at.caption if "Choice fixed in this version" in c.value]
    [notes] = [e for e in at.expander if e.label == panels.TECHNICAL_NOTES]
    text = " ".join(m.value for m in notes.markdown)
    assert fixed in text and all(n in text for n in noted.get("notes") or [])


# --- E1: the wait ---------------------------------------------------------------------------------------------------------

def test_the_steps_of_a_run_are_listed_with_the_done_the_current_and_the_names_of_the_registry():
    steps = [{"name": "load_study", "status": "done"}, {"name": "analysis:timeseries", "status": "running"},
             {"name": "analysis:dlnm", "status": "pending"}]
    lines = step_run.steps_markdown(steps).split("  \n")
    assert lines[0] == f"✓ {step_run.STEP_NAMES['load_study']}"
    assert lines[1] == f"⏳ **{analyses.get('timeseries').label}**"
    assert lines[2] == f"· {analyses.get('dlnm').label}"


def test_while_the_run_goes_the_page_lists_its_steps_and_says_the_usual_time(tmp_path, monkeypatch):
    state = {"status": "running", "step": "analysis:timeseries", "elapsed": 12,
             "steps": [{"name": "load_study", "status": "done"}, {"name": "analysis:timeseries", "status": "running"}]}
    script = ("from pathlib import Path\nfrom climate_change_on_sea_urchins import step_run\n"
              f"step_run.read_state = lambda ctx: {state!r}\nstep_run._follow(None)\n")
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert step_run.USUAL_TIME in " ".join(i.value for i in at.info)
    assert step_run.steps_markdown(state["steps"]) in [m.value for m in at.markdown]


def test_when_the_run_ends_the_page_goes_to_the_result_once():
    source = Path(step_run.__file__).read_text()
    assert 'ctx.data["run"]["scroll"] = True' in source and 'pop("scroll", False)' in source
    assert step_run.RESULT_ANCHOR in step_run.SCROLL_SCRIPT and "scrollIntoView" in step_run.SCROLL_SCRIPT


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
