"""Onboarding and tour of the generic app after the UX review of 27/12 (package B, and E5, E6): one obvious way in from the landing
(*Try it now*, no account), the guided example's hint inside the step to do just above the button it names, the main button of
each step primary, an illustration of what step 3 gives (labelled as one, with no number), the "How it works" drawing readable on a
400 px screen, the glossary's definitions as tooltips where its words are used, long text that wraps, and a map that opens on a
region with a word on checking the pin. No number of any analysis is touched. Through streamlit.testing from app.py, with no
download, no credentials and no Copernicus call."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from climate_change_on_sea_urchins import (app_entry, catalog, chrome, demo, demo_real, glossary, landing, own_data, panels,
                                           step_response, step_run, step_site, tour)

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
TIMEOUT = 180
SOURCE = "Where does the response series come from?"
GENERATE, CHECK, RUN, DOWNLOAD = ("Generate the test series", "Check the file and build the study", "Run the analysis",
                                  "Download the sea-surface temperature")


def _isolate(mp, tmp_path):
    for var in [v for v in os.environ if v.startswith("COPERNICUSMARINE")]:
        mp.delenv(var)
    mp.setattr(app_entry, "SESSIONS_ROOT", tmp_path / "sessions")
    mp.setattr(step_site, "acquisition_available", lambda: False)
    mp.setattr(step_site, "make_client", lambda: pytest.fail("no way in may reach Copernicus here"))
    mp.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), str(ROOT)]))


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT)


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def _ctx(at):
    return at.session_state[app_entry.CONTEXT_KEY]


def _flat(node):
    """The elements of the page in the order the browser draws them."""
    for key in sorted(node.children):
        child = node.children[key]
        yield child
        if hasattr(child, "children"):
            yield from _flat(child)


def _order(at) -> list[tuple[str, str]]:
    """(kind, what it says) of the page's elements, in order: the buttons by label, the boxes and texts by value."""
    out = []
    for e in _flat(at.main):
        kind = getattr(e, "type", "")
        if kind in ("button", "form_submit_button", "text_input", "radio", "subheader", "info", "markdown"):
            out.append((kind, str(getattr(e, "label", None) or getattr(e, "value", ""))))
    return out


def _hints(at) -> list[str]:
    return [i.value for i in at.info if i.value.startswith("**Guided example")]


def _primary(at) -> list[str]:
    """The labels of the primary buttons the page shows, those under a closed expander left out."""
    def walk(node, hidden):
        for key in sorted(node.children):
            child = node.children[key]
            closed = hidden or (getattr(child, "type", "") == "expander" and not child.proto.expanded)
            if getattr(child, "type", "") == "button" and child.proto.type == "primary" and not closed:
                yield child.label
            if hasattr(child, "children"):
                yield from walk(child, closed)
    return list(walk(at.main, False))


def _try_now():
    at = _app().run()
    _button(at, landing.TRY_BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# --- B1: one obvious way in ----------------------------------------------------------------------------------------------

def test_the_landing_has_one_primary_button_try_it_now_then_own_data_then_the_synthetic_demo(isolated):
    at = _app().run()
    assert _primary(at) == [landing.TRY_BUTTON]
    labels = [b.label for b in at.button]
    assert labels.index(landing.TRY_BUTTON) < labels.index(landing.OWN_BUTTON) < labels.index(landing.DEMO_BUTTON)
    assert "about 1 minute" in landing.TRY_BUTTON and "no account" in landing.TRY_BUTTON
    assert not [b for b in labels if "guided example" in b.lower()]                    # merged into Try it now
    synthetic = _button(at, landing.DEMO_BUTTON)
    assert synthetic.proto.type != "primary"                                            # small, under the two


def test_try_it_now_starts_the_real_demo_guided_with_the_test_series_chosen(isolated):
    at = _try_now()
    ctx = _ctx(at)
    assert demo_real.is_real(ctx) and own_data.step_status(ctx) == ("done", "current", "todo")
    assert at.session_state[own_data.TOUR_KEY]
    assert next(r for r in at.radio if r.label == SOURCE).value == step_response.SOURCE_TEST
    assert [b for b in at.button if b.label == GENERATE]


def _downloading(mp, tmp_path):
    """A server that can download (the form of the credentials is drawn), with a client that serves the catalogue only."""
    from test_download import FakeClient
    from test_step_site import COVERAGE_2003
    _isolate(mp, tmp_path)
    mp.setattr(step_site, "acquisition_available", lambda: True)
    mp.setattr(step_site, "make_client", lambda: FakeClient(coverage=COVERAGE_2003))


@pytest.mark.parametrize("label", [landing.TRY_BUTTON, landing.DEMO_BUTTON])
def test_no_way_in_without_an_account_opens_on_the_credentials_form(monkeypatch, tmp_path, label):
    _downloading(monkeypatch, tmp_path)
    at = _app().run()
    _button(at, label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not [t for t in at.text_input if "Copernicus" in t.label]
    assert not [b for b in at.button if b.label == DOWNLOAD]


def test_on_my_own_data_the_ways_without_an_account_come_before_the_credentials(monkeypatch, tmp_path):
    _downloading(monkeypatch, tmp_path)
    at = _app().run()
    _button(at, landing.OWN_BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    order = [what for _, what in _order(at)]
    first_credential = next(i for i, what in enumerate(order) if what == "Copernicus username")
    for demo_button in (step_site.DEMO_BUTTON, demo_real.BUTTON):
        assert order.index(demo_button) < first_credential, demo_button
    assert not _hints(at)                                                                # no guided example on this way


def test_every_text_that_sends_to_the_own_data_way_names_its_button():
    for module in ("own_data.py", "step_site.py", "demo_real.py", "landing.py"):
        source = (PKG / module).read_text()
        assert '\\"Your own data\\"' not in source and "*Your own data*" not in source, module


# --- B2: the hint where the action is ----------------------------------------------------------------------------------

def _between(order, hint: str, button: str) -> list[tuple[str, str]]:
    """The elements from the hint to the button it names (both excluded), checking that the hint comes first."""
    i = next(k for k, (kind, what) in enumerate(order) if kind == "info" and what == hint)
    j = next(k for k, (kind, what) in enumerate(order) if kind == "button" and what == button)
    assert i < j, (hint[:40], button)
    return order[i + 1:j]


def test_the_hint_of_step_2_is_inside_the_step_just_above_its_button(isolated):
    at = _try_now()
    hints = _hints(at)
    assert hints == [own_data.tour_hint(("done", "current", "todo"), is_real=True)]
    order = _order(at)
    step2 = next(k for k, (kind, what) in enumerate(order) if kind == "subheader" and chrome.STEPS[1][1] in what)
    assert step2 < next(k for k, (kind, what) in enumerate(order) if what == hints[0])        # inside step 2, not at the top
    assert _between(order, hints[0], GENERATE) == [("button", own_data.END_TOUR_BUTTON)]
    assert f"*{GENERATE}*" in hints[0]
    assert tour.SLOTS_KEY not in at.session_state.filtered_state                          # the places were for that run only


def test_after_generating_the_hint_moves_above_run_with_no_stale_hint(isolated):
    at = _try_now()
    _button(at, GENERATE).click().run()
    assert not at.exception, [e.value for e in at.exception]
    hints = _hints(at)
    assert hints == [own_data.tour_hint(("done", "done", "current"), is_real=True)]
    assert _between(_order(at), hints[0], RUN) == [("button", own_data.END_TOUR_BUTTON)]
    assert f"*{RUN}*" in hints[0]
    at.run()                                                                              # step 2 folded now
    assert _hints(at) == hints and _primary(at) == [RUN]


def test_with_the_upload_chosen_the_hint_stays_in_step_2_above_the_choice(isolated):
    at = _try_now()
    next(r for r in at.radio if r.label == SOURCE).set_value(step_response.SOURCE_UPLOAD).run()
    hint = _hints(at)[0]
    order = _order(at)
    i = next(k for k, (_, what) in enumerate(order) if what == hint)
    radio = next(k for k, (kind, what) in enumerate(order) if kind == "radio" and what == SOURCE)
    step2 = next(k for k, (kind, what) in enumerate(order) if kind == "subheader" and chrome.STEPS[1][1] in what)
    assert step2 < i < radio
    assert hint == own_data.tour_hint(("done", "current", "todo"), is_real=True, source=step_response.SOURCE_UPLOAD)
    assert f"*{CHECK}*" in hint and f"*{GENERATE}*" not in hint                          # it names what the page shows


def test_the_hint_of_step_2_says_what_to_do_with_each_choice_and_that_of_step_3_follows_the_run():
    status = ("done", "current", "todo")
    test, upload, none = (own_data.tour_hint(status, source=s) for s in (step_response.SOURCE_TEST, step_response.SOURCE_UPLOAD, None))
    assert f"*{GENERATE}*" in test and f"*{CHECK}*" in upload and f"Choose *{step_response.SOURCE_TEST}*" in none
    assert f"*{GENERATE}*" not in none and f"*{CHECK}*" not in none
    three = {r: own_data.tour_hint(("done", "done", "current"), run=r) for r in ("none", "running", "failed", "interrupted")}
    assert f"*{RUN}*" in three["none"] and "is running" in three["running"] and "*Run" not in three["running"]
    assert f"*{RUN} again*" in three["failed"] and f"*{RUN} again*" in three["interrupted"]


def test_the_guided_example_can_be_ended_and_changing_the_choice_ends_it(isolated):
    at = _try_now()
    _button(at, own_data.END_TOUR_BUTTON).click().run()
    assert not _hints(at)
    at = _try_now()
    _button(at, "← Change choice").click().run()
    _button(at, landing.OWN_BUTTON).click().run()
    assert not _hints(at)


@pytest.mark.parametrize("label", [landing.TRY_BUTTON, landing.DEMO_BUTTON])
def test_deleting_the_data_of_a_demo_goes_back_to_the_landing_not_to_the_credentials(monkeypatch, tmp_path, label):
    _downloading(monkeypatch, tmp_path)
    at = _app().run()
    _button(at, label).click().run()
    _button(at, app_entry.DELETE_BUTTON).click().run()
    _button(at, app_entry.CONFIRM_DELETE).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state[app_entry.CHOICE_KEY] is None and not at.session_state[own_data.TOUR_KEY]
    assert [b for b in at.button if b.label == landing.TRY_BUTTON]
    assert not [t for t in at.text_input if "Copernicus" in t.label] and not _hints(at)


def test_the_hint_of_step_1_is_at_its_top(isolated):
    at = _app()
    at.session_state[app_entry.CHOICE_KEY] = app_entry.OWN             # the own-data way with the guided example on
    at.session_state[own_data.TOUR_KEY] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    hint = own_data.tour_hint(("current", "todo", "todo"), download_available=False)
    assert _hints(at) == [hint]
    order = _order(at)
    step1 = next(k for k, (kind, what) in enumerate(order) if kind == "subheader" and chrome.STEPS[0][1] in what)
    assert step1 < next(k for k, (_, what) in enumerate(order) if what == hint) < order.index(("button", step_site.DEMO_BUTTON))


def test_the_main_button_of_each_step_is_primary(monkeypatch, tmp_path):
    _downloading(monkeypatch, tmp_path)
    at = _app().run()
    _button(at, landing.OWN_BUTTON).click().run()
    assert _button(at, DOWNLOAD).proto.type == "primary"                                  # the button of the form, step 1
    at = _try_now()
    assert _button(at, GENERATE).proto.type == "primary"
    _button(at, GENERATE).click().run()
    assert _button(at, RUN).proto.type == "primary"
    # the upload's button shows only with a file, which streamlit.testing cannot upload: read from the source
    assert f'st.button("{CHECK}", type="primary")' in (PKG / "step_response.py").read_text()


def test_the_hint_goes_to_the_step_to_do_or_under_the_progress(isolated):
    script = ("import streamlit as st\nfrom climate_change_on_sea_urchins import own_data, tour\n"
              "st.session_state[own_data.TOUR_KEY] = True\ntour.begin(True)\ntop = st.container()\n"
              "st.markdown('step 2')\ntour.slot(2)\nst.button('two')\nst.markdown('step 3')\ntour.slot(3)\nst.button('three')\n"
              "class C: data = {}\nown_data.hint_step(tuple(st.session_state['status']), C(), top)\n")
    for status, before in ((("done", "current", "todo"), "two"), (("done", "done", "current"), "three"),
                           (("done", "done", "done"), "three"), (("current", "todo", "todo"), "step 2")):
        at = AppTest.from_string(script, default_timeout=60)
        at.session_state["status"] = list(status)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        order = [what for _, what in _order(at)]
        hint = next(k for k, what in enumerate(order) if what.startswith("**Guided example"))
        assert order[hint + 2] == before, status                                           # hint, End, then that


# --- B3 and B4: the drawings of the landing ------------------------------------------------------------------------------

def _svg_sizes(svg: str) -> tuple[float, list[float]]:
    width = float(re.search(r'viewBox="0 0 ([\d.]+) [\d.]+"', svg).group(1))
    return width, [float(f) for f in re.findall(r'font-size="([\d.]+)"', svg)]


@pytest.mark.parametrize("name", ["how_it_works_svg", "what_you_get_svg"])
def test_the_text_of_each_drawing_is_readable_on_a_400_px_screen(name):
    svg = getattr(landing, name)()
    width, sizes = _svg_sizes(svg)
    assert sizes and min(sizes) * 360 / width >= 11, (width, min(sizes))   # 11 px or more in the ~360 px a 400 px phone leaves
    assert 'width="100%"' in svg and svg.startswith("<svg") and svg.endswith("</svg>")
    assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", svg) and "<script" not in svg and "href" not in svg


def _texts_of(svg: str) -> list[str]:
    return re.findall(r"<text[^>]*>([^<]*)</text>", svg)


def test_the_illustration_of_the_result_says_it_is_one_and_holds_no_number():
    svg = landing.what_you_get_svg()
    texts = _texts_of(svg)
    assert landing.ILLUSTRATION_LABEL in texts and "not a result" in landing.ILLUSTRATION_LABEL.lower()
    assert "illustration" in re.search(r'aria-label="([^"]+)"', svg).group(1).lower()
    assert not [t for t in texts if re.search(r"\d", t)], texts                          # nothing that reads as a finding
    assert svg.count("<rect") > 8                                                           # bars, like step 3's chart
    assert theme_colours_in(svg)


def theme_colours_in(svg: str) -> bool:
    from climate_change_on_sea_urchins.panels import theme
    return theme.PASS in svg and theme.NOT_PASS in svg


def test_the_landing_shows_both_drawings(isolated):
    at = _app().run()
    shown = [m.value for m in at.markdown]
    assert landing.how_it_works_svg() in shown and landing.what_you_get_svg() in shown

    def in_column(node, inside=False):
        for key in sorted(node.children):
            child = node.children[key]
            here = inside or getattr(child, "type", "") == "column"
            if getattr(child, "type", "") == "markdown" and child.value in (landing.how_it_works_svg(), landing.what_you_get_svg()):
                yield here
            if hasattr(child, "children"):
                yield from in_column(child, here)
    assert list(in_column(at.main)) == [False, False]                                     # the whole width, not half of it


# --- B6: the words of the glossary where they are used ----------------------------------------------------------------

def test_every_label_with_a_tooltip_names_a_word_of_the_glossary():
    terms = {t for t, _ in glossary.TERMS}
    assert glossary.LABEL_TERMS and set(glossary.LABEL_TERMS.values()) <= terms
    for label, term in glossary.LABEL_TERMS.items():
        assert glossary.help_for(label) == glossary.definition(term)
    assert glossary.help_for("a label nobody wrote") is None


@pytest.fixture(scope="module")
def tried(tmp_path_factory):
    """*Try it now* through to the result: the test series generated, the analysis run, the page drawn again."""
    with pytest.MonkeyPatch.context() as mp:
        _isolate(mp, tmp_path_factory.mktemp("tried"))
        at = _try_now()
        _button(at, GENERATE).click().run()
        _button(at, RUN).click().run()
        _ctx(at).data["run"]["proc"].wait(timeout=300)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        out = _ctx(at).workdir / step_run.RUN_DIR
        keep = tmp_path_factory.mktemp("run") / "run"
        shutil.copytree(out, keep)
        yield at, keep


def test_when_the_example_is_done_its_hint_sits_above_the_result_of_step_3(tried):
    at, _ = tried
    hint = own_data.tour_hint(("done", "done", "done"), is_real=True)
    assert _hints(at) == [hint] and own_data.KNOWN_LAG_HINT in hint
    order = _order(at)
    step3 = next(k for k, (kind, what) in enumerate(order) if kind == "subheader" and chrome.STEPS[2][1] in what)
    i = next(k for k, (_, what) in enumerate(order) if what == hint)
    verdict = next(k for k, (kind, what) in enumerate(order) if kind == "info" and "known lag" in what and k != i)
    assert step3 < i < verdict


def _panel_app(out: Path, analysis_id: str) -> AppTest:
    if analysis_id in panels.DATA_PANELS:
        script = (f"from pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
                  f"panels.panel({analysis_id!r}).render(Path({str(out)!r}), None)\n")
    else:
        script = ("import json\nfrom pathlib import Path\nfrom climate_change_on_sea_urchins import panels\n"
                  f"out = Path({str(out)!r})\nstate = [s for s in json.loads((out / 'analyses.json').read_text())['analyses'] "
                  f"if s['id'] == {analysis_id!r}][0]\npanels.render_state(out, state)\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, (analysis_id, [e.value for e in at.exception])
    return at


def _drawn(out: Path) -> list[str]:
    states = json.loads((out / "analyses.json").read_text())["analyses"]
    return list(panels.DATA_PANELS) + [s["id"] for s in states if s["status"] == "runs" and panels.panel(s["id"])]


def _column_help(element) -> dict[str, str]:
    config = json.loads(element.proto.columns or "{}")
    return {c: v["help"] for c, v in config.items() if isinstance(v, dict) and v.get("help")}


@pytest.fixture(scope="module")
def drawn_panels(tried):
    _, out = tried
    return {i: _panel_app(out, i) for i in _drawn(out)}


def test_the_panels_explain_their_metrics_and_columns_with_the_glossary(drawn_panels):
    metrics = columns = overridden = 0
    definitions = {d for _, d in glossary.TERMS}
    for i, at in drawn_panels.items():
        for m in at.metric:
            if m.label in glossary.LABEL_TERMS:
                assert m.proto.help == glossary.help_for(m.label), (i, m.label)
                metrics += 1
        for d in at.dataframe:
            helps = _column_help(d)
            for c in d.value.columns:
                if c in glossary.LABEL_TERMS:
                    assert helps.get(c) in definitions, (i, c)           # its word's, or a closer one the panel gives
                    overridden += helps[c] != glossary.help_for(c)
                    columns += 1
    assert metrics >= 5 and columns >= 10 and overridden < columns / 4, (metrics, columns, overridden)


def test_no_tooltip_of_the_panels_holds_the_response_label(tried, tmp_path):
    _, out = tried
    copy = tmp_path / "run"
    shutil.copytree(out, copy)
    label = "Zq-label-of-the-user"
    run = json.loads((copy / "run.json").read_text())
    old = run["parameters"]["response_label"]
    for f in copy.rglob("*"):
        if f.is_file() and f.suffix in (".json", ".csv"):
            f.write_text(f.read_text().replace(old, label))
    seen, shown = 0, []
    for i in _drawn(copy):
        at = _panel_app(copy, i)
        shown.append(label in " ".join(str(e.proto) for e in _flat(at.main) if hasattr(e, "proto")))
        helps = [m.proto.help for m in at.metric] + [h for d in at.dataframe for h in _column_help(d).values()]
        assert not [h for h in helps if label in h], i
        seen += len(helps)
    assert seen and sum(shown) >= 5                                                       # the label is on those pages


def test_every_scrolling_table_of_the_panels_gets_the_glossary_tooltips():
    for f in sorted((PKG / "panels").glob("*.py")):
        for call in re.findall(r"st\.dataframe\((?:[^()]|\([^()]*(?:\([^()]*\)[^()]*)*\))*\)", f.read_text()):
            assert "column_help(" in call or (f.name == "theme.py" and "column_help(frame, terms)" in f.read_text()), (f.name, call[:80])


# --- E5: long text wraps -----------------------------------------------------------------------------------------------

def test_no_scrolling_table_of_the_panels_cuts_a_long_text(drawn_panels):
    for i, at in drawn_panels.items():
        for d in at.dataframe:
            v = d.value
            for c in v.columns:
                if v[c].dtype == object:
                    longest = v[c].dropna().astype(str).str.len().max()
                    assert not longest or longest <= 60, (i, c, longest)


# --- E6: the map ---------------------------------------------------------------------------------------------------------

def test_the_map_opens_on_a_region_of_sea_and_on_the_pin_once_there_is_one():
    location, zoom = step_site.map_view(None)
    assert list(location) == list(step_site.DEFAULT_SEA) and zoom == step_site.REGION_ZOOM >= 4
    d = catalog.get(step_site.CATALOG_ID).domain
    assert d.lat_min < location[0] < d.lat_max and d.lon_min < location[1] < d.lon_max     # inside the Mediterranean products
    location, zoom = step_site.map_view((-33.9, 18.4))
    assert list(location) == [-33.9, 18.4] and zoom >= step_site.REGION_ZOOM


def test_with_a_pin_the_map_says_to_check_it_is_on_the_sea(monkeypatch, tmp_path):
    from test_step_site import FakeMap
    _downloading(monkeypatch, tmp_path)
    fake = FakeMap()
    monkeypatch.setattr(step_site, "st_folium", fake)
    at = _app().run()
    _button(at, landing.OWN_BUTTON).click().run()
    fig = fake.calls[-1]["fig"]
    assert fig.location == list(step_site.DEFAULT_SEA) and fig.options["zoom"] == step_site.REGION_ZOOM
    assert step_site.PIN_NOTE not in [c.value for c in at.caption]
    at.session_state["s1_lat"], at.session_state["s1_lon"] = "42.5", "11.0"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert step_site.PIN_NOTE in [c.value for c in at.caption]
    marker = next(c for c in fake.calls[-1]["feature_group_to_add"]._children.values() if type(c).__name__ == "Marker")
    assert [t.text for t in marker._children.values() if type(t).__name__ == "Tooltip"] == [step_site.PIN_NOTE]
    assert "sea" in step_site.PIN_NOTE and "land" in step_site.PIN_NOTE and "refused at the download" in step_site.PIN_NOTE


def test_the_lag_of_the_superposed_epochs_is_explained_as_months_from_the_peak(drawn_panels):
    helps = [_column_help(d).get("lag") for d in drawn_panels["mhw_lag_extra"].dataframe if "mean_response" in d.value.columns]
    assert helps == [glossary.definition("Superposed epoch analysis")]
