"""The presentation of the generic app (M1.9, the step on the experience of use, ADR-0025): the landing page, the guided example,
the glossary and the progress across the three steps. Run through streamlit.testing from app.py, with no credentials and no
toolbox (the download is never reached here)."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from climate_change_on_sea_urchins import app_entry, catalog, chrome, glossary, landing, own_data, panels, step_site

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
TIMEOUT = 120


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for var in [v for v in os.environ if v.startswith("COPERNICUSMARINE")]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(app_entry, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(step_site, "acquisition_available", lambda: False)


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT)


def _texts(at):
    return " ".join(e.value for kind in (at.markdown, at.text, at.caption, at.header, at.subheader, at.info, at.title) for e in kind)


def _button(at, label_part):
    return next(b for b in at.button if label_part in b.label)


# --- the landing page -------------------------------------------------------------------------------------------

def test_the_landing_presents_the_question_the_steps_the_needs_the_results_and_the_limits():
    at = _app().run()
    assert not at.exception, [e.value for e in at.exception]
    text = _texts(at)
    assert "Climate Response Explorer" in text
    assert "<svg" in text and landing.how_it_works_svg() in text                     # the illustration, drawn in code
    for _, title, _ in chrome.STEPS:
        assert title in text
    for need in ("Copernicus Marine", "CSV", "latitude"):
        assert need in text, need
    for section in panels.SECTIONS:
        assert section in text and landing.FAMILIES[section][1] in text, section
    for limit in ("not a cause", "grid cell"):
        assert limit in text, limit
    labels = [b.label for b in at.button]
    assert "The sea-urchin case" in labels and "Your own data" in labels


def test_every_section_of_the_results_page_is_presented_and_nothing_else():
    assert set(landing.FAMILIES) == set(panels.SECTIONS)
    assert all(icon and line for icon, line in landing.FAMILIES.values())


def test_the_environmental_variables_named_on_the_landing_are_the_catalogues():
    text = _texts(_app().run())
    for i in catalog.monthly_ids():
        assert catalog.get(i).label in text, i
    assert catalog.get(step_site.CATALOG_ID).label in text


def test_the_illustration_is_static_svg_with_no_external_resource():
    svg = landing.how_it_works_svg()
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", svg) and "<script" not in svg and "href" not in svg


# --- the guided example ---------------------------------------------------------------------------------------------

def test_the_guided_example_opens_the_own_data_way_with_the_first_hint_and_can_be_ended():
    at = _app().run()
    _button(at, landing.TOUR_BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = _texts(at)
    assert "Step 1" in text and own_data.tour_hint(("current", "todo", "todo")) in text
    _button(at, own_data.END_TOUR_BUTTON).click().run()
    assert not at.exception and own_data.tour_hint(("current", "todo", "todo")) not in _texts(at)


def test_the_guided_example_is_not_shown_on_the_plain_own_data_way():
    at = _app().run()
    _button(at, "Your own data").click().run()
    assert own_data.tour_hint(("current", "todo", "todo")) not in _texts(at)


def test_changing_the_choice_ends_the_guided_example():
    at = _app().run()
    _button(at, landing.TOUR_BUTTON).click().run()
    _button(at, "Change").click().run()
    _button(at, "Your own data").click().run()
    assert own_data.tour_hint(("current", "todo", "todo")) not in _texts(at)


@pytest.mark.parametrize("status, phrase", [
    (("current", "todo", "todo"), "Copernicus"),
    (("done", "current", "todo"), "test series"),
    (("done", "done", "current"), "Run the analysis"),
    (("done", "done", "done"), "glossary"),
])
def test_the_hint_of_the_guided_example_follows_the_steps(status, phrase):
    assert phrase in own_data.tour_hint(status)
    assert len({own_data.tour_hint(s) for s in [("current", "todo", "todo"), ("done", "current", "todo"),
                                                ("done", "done", "current"), ("done", "done", "done")]}) == 4


def test_every_button_a_hint_names_is_a_button_of_the_steps():
    sources = "".join((PKG / f"{m}.py").read_text() for m in ("step_site", "step_response", "step_run"))
    from climate_change_on_sea_urchins import step_response
    named = set()
    for status in [("current", "todo", "todo"), ("done", "current", "todo"), ("done", "done", "current"), ("done", "done", "done")]:
        named |= set(re.findall(r"(?<!\*)\*([^*]+)\*(?!\*)", own_data.tour_hint(status)))
    assert named
    for label in named:
        assert f'"{label}"' in sources or label in (step_response.SOURCE_TEST, step_response.SOURCE_UPLOAD), label


# --- the progress across the steps ------------------------------------------------------------------------------------

def test_the_status_of_the_steps_follows_what_the_session_has_made():
    ctx = app_entry.SessionContext.new()
    assert own_data.step_status(ctx) == ("current", "todo", "todo")
    (ctx.workdir / "inputs").mkdir()
    (ctx.workdir / "inputs" / "sst_daily.csv").write_text("Datetime,Temperature\n")
    ctx.data["step1"] = {"inputs_key": ()}
    assert own_data.step_status(ctx) == ("done", "current", "todo")
    (ctx.workdir / "study").mkdir()
    (ctx.workdir / "study" / "study.yaml").write_text("format_version: 2\n")
    ctx.data["step2"] = {"kind": "test"}
    assert own_data.step_status(ctx) == ("done", "done", "current")
    (ctx.workdir / "inputs" / "sst_daily.csv").unlink()                   # the session folder was swept: back to step 1
    assert own_data.step_status(ctx) == ("current", "todo", "todo")


def test_the_own_data_page_shows_the_progress_of_the_three_steps():
    at = _app().run()
    _button(at, "Your own data").click().run()
    progress = [m.value for m in at.markdown if m.value.startswith("<div class=\"ccsu-progress\"")]
    assert len(progress) == 1 and all(title in progress[0] for _, title, _ in chrome.STEPS)
    assert progress[0].count("ccsu-current") == 1 and "ccsu-done" not in progress[0]


# --- the glossary ------------------------------------------------------------------------------------------------------

def test_the_glossary_explains_the_terms_a_biologist_may_not_know():
    terms = " ".join(t for t, _ in glossary.TERMS).lower()
    for term in ("marine heatwave", "lag", "autocorrelation", "benjamini-hochberg", "change point", "stationarity", "dlnm",
                 "first difference", "baseline", "bonferroni", "superposed epoch", "mixed-effects", "anomaly"):
        assert term in terms, term
    assert len({t for t, _ in glossary.TERMS}) == len(glossary.TERMS)
    assert all(len(d) > 40 for _, d in glossary.TERMS)


def test_the_glossary_says_the_definition_of_a_marine_heatwave_it_uses():
    text = dict(glossary.TERMS)
    mhw = next(d for t, d in glossary.TERMS if t.lower().startswith("marine heatwave"))
    assert "Hobday" in mhw and "90th percentile" in mhw and "5" in mhw
    assert "false discovery rate" in next(d for t, d in text.items() if "Benjamini" in t)


def test_the_landing_offers_the_glossary():
    at = _app().run()
    assert any(glossary.EXPANDER_LABEL == e.label for e in at.expander)
