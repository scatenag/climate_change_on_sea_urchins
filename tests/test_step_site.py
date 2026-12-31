"""MA.2: step 1 of the user's own data -- site, period and credentials, and the download of the sea-surface temperature.
Run through streamlit.testing from app.py with the Copernicus client replaced by the test client of tests/test_download.py
(a numpy cube in place of the toolbox): no network, no credentials, no variable of the environment. The real toolbox is
checked by scripts/verify_home_clean.py in the manual workflow."""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import climate_change_on_sea_urchins as ccsu
from climate_change_on_sea_urchins import app_entry, catalog, dataset_builder, step_site
from climate_change_on_sea_urchins.download import Coverage
from test_download import FakeClient, PASSWORD, USER

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
FIXTURE_SST = ROOT / "tests" / "fixtures" / "paper_mpb_2026" / "data" / "sst_daily.csv"
COVERAGE_2003 = Coverage(start=dt.date(2003, 1, 1), end=dt.date(2026, 9, 30), version="202511")


@dataclass
class RecordingClient(FakeClient):
    """The test client, recording the credentials it receives, whether the global lock was held, and serving the
    frozen fixture SST (the same value in every cell, so the daily mean is the fixture's)."""
    credentials_seen: list = field(default_factory=list)
    lock_held: list = field(default_factory=list)
    series: pd.Series | None = None

    def subset(self, variable, *, credentials, start, end, **kw):
        self.credentials_seen.append((credentials.username, credentials.password))
        self.lock_held.append(ccsu.RERUN_LOCK.locked())
        cube = super().subset(variable, credentials=credentials, start=start, end=end, **kw)
        if self.series is not None and not self.fail_with:
            days = pd.to_datetime(cube.times.astype("datetime64[ns]"))
            for i, d in enumerate(days):
                cube.values[i] = np.where(np.isnan(cube.values[i]), np.nan, self.series.get(d, np.nan))
        return cube


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for var in [v for v in os.environ if v.startswith("COPERNICUSMARINE")]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(app_entry, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(step_site, "acquisition_available", lambda: True)


@pytest.fixture
def client(monkeypatch):
    c = RecordingClient(coverage=COVERAGE_2003)
    monkeypatch.setattr(step_site, "make_client", lambda: c)
    return c


@pytest.fixture
def fixture_client(client):
    sst = pd.read_csv(FIXTURE_SST, parse_dates=["Datetime"]).set_index("Datetime")["Temperature"]
    client.series = sst
    client.coverage = Coverage(start=dt.date(2003, 1, 1), end=sst.index.max().date(), version="202511")
    return client


def _open():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    next(b for b in at.button if "own data" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _by_label(at, label):
    return next(t for t in at.text_input if t.label == label)


def _fill(at, *, lat="43.4278", lon="10.3956", name="Test site", start=2003, end=2012, first_year="", user=USER, password=PASSWORD):
    _by_label(at, "Latitude (degrees north)").set_value(lat)
    _by_label(at, "Longitude (degrees east)").set_value(lon)
    _by_label(at, "Name of the site").set_value(name)
    next(n for n in at.number_input if n.label == "Baseline: first year").set_value(start)
    next(n for n in at.number_input if n.label == "Baseline: last year").set_value(end)
    _by_label(at, "First year of your measurements (optional)").set_value(first_year)
    _by_label(at, "Copernicus username").set_value(user)
    _by_label(at, "Copernicus password").set_value(password)
    return at


def _submit(at):
    next(b for b in at.button if "Download the sea-surface" in b.label).click().run()
    return at


def _walk(node):
    for child in node.children.values():
        yield child
        if hasattr(child, "children"):
            yield from _walk(child)


def _text(at):
    """Everything the page shows, from the elements' protocol messages (what the browser receives). The value a test
    typed into an input is not in them: streamlit.testing does not emulate the form clearing its fields on submit."""
    return "\n".join(str(e.proto) for tree in (at.main, at.sidebar) for e in _walk(tree) if hasattr(e, "proto"))


def _errors(at):
    return " ".join(e.value for e in at.error).lower()


def _ctx(at):
    return at.session_state[app_entry.CONTEXT_KEY]


def _preview_series(at):
    """How many series the step-1 preview draws: one Plotly chart of small multiples, one trace each."""
    charts = at.get("plotly_chart")
    assert len(charts) == 1 and not at.get("arrow_vega_lite_chart")
    return len(json.loads(charts[0].proto.spec)["data"])


def _regional_only(monkeypatch, *ids):
    """The entries with their own (Mediterranean) product only: since ADR-0026 a point outside it takes the global one
    (tests/test_step_site_world.py), and the refusals of a point no product covers are shown this way."""
    for i in ids:
        monkeypatch.setitem(catalog.CATALOG, i, catalog.get(i).model_copy(update={"other_sources": ()}))


def _files_text(folder: Path) -> str:
    return "\n".join(p.read_bytes().decode("utf-8", "replace") for p in folder.rglob("*") if p.is_file())


# --- the coverage and the baseline proposed -----------------------------------------------------------------

def test_the_coverage_is_read_from_the_catalogue_and_the_baseline_proposed_from_it(client):
    at = _open()
    assert ("coverage", "sst_daily") in client.calls
    assert "2003-01-01" in _text(at) and "2026-09-30" in _text(at)
    start = next(n for n in at.number_input if n.label == "Baseline: first year").value
    end = next(n for n in at.number_input if n.label == "Baseline: last year").value
    assert (start, end) == (2003, 2025) and "shorter than 30 years" in _text(at)      # the product covers 23 years only


def test_a_product_covering_1991_to_2020_proposes_exactly_that(client):
    client.coverage = Coverage(start=dt.date(1987, 1, 1), end=dt.date(2026, 8, 31), version="202511")
    at = _open()
    assert [n.value for n in at.number_input if n.label.startswith("Baseline")] == [1991, 2020]


def test_nothing_about_the_site_is_filled_in_for_the_user(client):
    at = _open()
    assert _by_label(at, "Latitude (degrees north)").value == "" and _by_label(at, "Longitude (degrees east)").value == ""
    assert _by_label(at, "Name of the site").value == ""


def test_without_the_acquisition_extra_the_step_says_so(monkeypatch):
    monkeypatch.setattr(step_site, "acquisition_available", lambda: False)
    at = _open()
    assert "acquisition" in _text(at) and not [b for b in at.button if "Download the sea-surface" in b.label]


def test_a_failure_to_read_the_catalogue_is_shown_with_a_way_to_retry(monkeypatch):
    class Down(FakeClient):
        def coverage_of(self, variable):
            raise RuntimeError("no network")
    monkeypatch.setattr(step_site, "make_client", lambda: Down())
    at = _open()
    assert not at.exception and "catalogue" in _text(at) and any("Try again" in b.label for b in at.button)


# --- the inputs --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lat, lon, name, expect", [
    ("", "10.4", "x", "latitude"),
    ("43.4", "", "x", "longitude"),
    ("43,4", "10.4", "x", "dot"),
    ("abc", "10.4", "x", "plain decimal"),
    ("95", "10.4", "x", "between"),
    ("43.4", "10.4", "  ", "name"),
])
def test_an_input_that_is_missing_or_wrong_is_refused_with_the_reason_and_nothing_is_downloaded(client, lat, lon, name, expect):
    at = _fill(_open(), lat=lat, lon=lon, name=name)
    _submit(at)
    assert not at.exception and expect in _errors(at)
    assert not [c for c in client.calls if c[0] == "subset"] and client.credentials_seen == []


def test_a_site_outside_the_domain_is_refused_before_any_download_call(client, monkeypatch):
    _regional_only(monkeypatch, "sst_daily")
    at = _submit(_fill(_open(), lat="60.0", lon="10.0"))
    assert "outside the domain" in _text(at)
    assert not [c for c in client.calls if c[0] == "subset"] and client.credentials_seen == []


def test_a_baseline_the_product_does_not_cover_is_refused_before_any_download_call(client):
    at = _submit(_fill(_open(), start=1980, end=2005))
    assert "before the first year" in _text(at)
    assert not [c for c in client.calls if c[0] == "subset"]


def test_a_land_cell_and_a_sea_the_product_does_not_cover_are_told_apart(client):
    client.sea = lambda lat, lon: False
    at = _submit(_fill(_open()))
    assert "inland, or in a sea the product does not cover" in _text(at)
    client.sea = lambda lat, lon: lat < 43.0                       # sea only to the south of the box
    at = _submit(_fill(_open()))
    assert "land in the product" in _text(at) and "km away" in _text(at)


def test_a_missing_credential_is_refused_by_the_download_with_a_plain_message(client):
    at = _submit(_fill(_open(), password=""))
    assert not at.exception and "username and password are required" in _text(at)


# --- the site chosen on the map (M1.14) ----------------------------------------------------------------------------

@pytest.mark.parametrize("value, expect", [
    ({"last_clicked": {"lat": 42.512345678, "lng": 11.0}}, ("42.5123", "11.0000")),
    ({"last_clicked": {"lat": -0.00001, "lng": 10.39996}}, ("-0.0000", "10.4000")),
    ({"last_clicked": None}, None),
    ({}, None),
    (None, None),
])
def test_a_click_on_the_map_gives_the_coordinates_as_the_text_of_the_inputs(value, expect):
    assert step_site.clicked_coordinates(value) == expect


def test_a_click_writes_the_two_coordinates_and_nothing_else_in_the_state():
    state = {"s1_lat": "43.4", "s1_lon": "10.4", "s1_name": "Mine", step_site.USER_KEY: "u", step_site.PW_KEY: "p"}
    step_site.apply_click(state, {"last_clicked": {"lat": 42.5, "lng": 11.0}})
    assert state == {"s1_lat": "42.5000", "s1_lon": "11.0000", "s1_name": "Mine", step_site.USER_KEY: "u", step_site.PW_KEY: "p"}
    step_site.apply_click(state, {"last_clicked": None})                        # no click: the inputs stay as they are
    assert state["s1_lat"] == "42.5000" and state["s1_lon"] == "11.0000"


def test_the_step_shows_the_map_component(client):
    at = _open()
    components = [e.proto.component_name for e in _walk(at.main) if getattr(e, "type", None) == "component_instance"]
    assert not at.exception and components == ["streamlit_folium.st_folium"]


@dataclass
class FakeMap:
    """st_folium replaced: records what the page asks of the map and, when given a click, does what the component does on a
    click in the browser (its value under the key, then the callback, before the inputs are drawn)."""
    click: dict | None = None
    last: dict | None = None
    calls: list = field(default_factory=list)

    def __call__(self, fig, *, key, on_change, **kw):
        self.calls.append({"fig": fig, "key": key, **kw})
        if self.click is not None:
            import streamlit as st
            st.session_state[key] = {"last_clicked": self.click}
            self.last, self.click = self.click, None
            on_change()
        return {"last_clicked": self.last}                                        # like the component: the last click, at every run


@pytest.fixture
def fake_map(monkeypatch):
    m = FakeMap()
    monkeypatch.setattr(step_site, "st_folium", m)
    return m


def _children(element):
    return list(element._children.values())


def test_a_click_on_the_map_fills_the_inputs_downloads_nothing_and_a_correction_stays(client, fake_map):
    at = _open()
    fake_map.click = {"lat": 42.51, "lng": 11.02}
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert _by_label(at, "Latitude (degrees north)").value == "42.5100"
    assert _by_label(at, "Longitude (degrees east)").value == "11.0200"
    assert fake_map.calls[-1]["returned_objects"] == ["last_clicked"]            # panning and zooming do not rerun the page
    assert fake_map.calls[-1]["wrap_longitude"] is True                          # a click on a copy of the world stays in ±180
    assert not [c for c in client.calls if c[0] == "subset"] and "step1" not in _ctx(at).data
    _by_label(at, "Latitude (degrees north)").set_value("42.6").run()             # the user corrects the field by hand
    assert _by_label(at, "Latitude (degrees north)").value == "42.6"
    at.run()                                                                      # and the old click is not applied again
    assert _by_label(at, "Latitude (degrees north)").value == "42.6"


def test_a_click_on_the_map_changes_no_other_key_of_the_state(client, fake_map):
    at = _open()
    at.session_state[step_site.USER_KEY], at.session_state[step_site.PW_KEY], at.session_state["s1_name"] = "someone", "secret-value", "Bay"
    at.run()
    before = {k: at.session_state[k] for k in at.session_state.filtered_state}
    fake_map.click = {"lat": 42.51, "lng": 11.02}
    at.run()
    after = {k: at.session_state[k] for k in at.session_state.filtered_state}
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    assert changed <= {"s1_lat", "s1_lon", step_site.MAP_KEY} and {"s1_lat", "s1_lon"} <= changed


def test_the_map_shows_the_point_the_box_averaged_and_the_domain_of_the_product(client, fake_map):
    at = _open()
    at.session_state["s1_lat"], at.session_state["s1_lon"] = "42.5", "11.0"
    at.run()
    assert _by_label(at, "Latitude (degrees north)").value == "42.5"
    call = fake_map.calls[-1]
    d = catalog.get(step_site.CATALOG_ID).domain
    base = [c for c in _children(call["fig"]) if type(c).__name__ == "Rectangle"]
    assert [r.locations for r in base][0] == [[d.lat_min, d.lon_min], [d.lat_max, d.lon_max]]          # then the seas it excludes
    layers = _children(call["feature_group_to_add"])
    marker = next(c for c in layers if type(c).__name__ == "Marker")
    box = next(c for c in layers if type(c).__name__ == "Rectangle")
    δ = step_site.BBOX_DELTA
    assert marker.location == [42.5, 11.0]
    assert box.locations == [[42.5 - δ, 11.0 - δ], [42.5 + δ, 11.0 + δ]]


def test_without_valid_coordinates_the_map_shows_no_point(client, fake_map):
    at = _open()
    at.session_state["s1_lat"], at.session_state["s1_lon"] = "42,5", "11.0"
    at.run()
    assert not at.exception and _children(fake_map.calls[-1]["feature_group_to_add"]) == []


def test_a_click_outside_the_domain_is_refused_by_the_validation_of_the_step(client, fake_map, monkeypatch):
    _regional_only(monkeypatch, "sst_daily")
    at = _open()
    fake_map.click = {"lat": 55.0, "lng": 11.0}                                   # the Baltic: outside the box of the product
    at.run()
    at = _submit(_fill(at, lat=_by_label(at, "Latitude (degrees north)").value, lon=_by_label(at, "Longitude (degrees east)").value))
    assert "outside the domain" in _text(at)
    assert not [c for c in client.calls if c[0] == "subset"] and client.credentials_seen == []


# --- the download ------------------------------------------------------------------------------------------

def test_the_series_and_the_manifest_are_written_in_the_session_folder_with_the_duration(fixture_client):
    at = _submit(_fill(_open()))
    assert not at.exception, [e.value for e in at.exception]
    inputs = _ctx(at).workdir / "inputs"
    series = pd.read_csv(inputs / "sst_daily.csv", parse_dates=["Datetime"])
    manifest = json.loads((inputs / "sst_daily.manifest.json").read_text())
    assert series["Datetime"].min() == pd.Timestamp("2003-01-01") and len(series) == manifest["n_days"]
    assert isinstance(manifest["timing"]["download_seconds"], float) and manifest["site"]["name"] == "Test site"
    assert "seconds" in _text(at) and "days" in _text(at)


def test_the_download_starts_at_the_baseline_or_earlier_for_the_first_measurement(client):
    client.coverage = Coverage(start=dt.date(1987, 1, 1), end=dt.date(2026, 8, 31), version="202511")
    _submit(_fill(_open(), start=1991, end=2020, first_year=""))
    assert min(c[5] for c in client.calls if c[0] == "subset") == dt.date(1991, 1, 1)
    client.calls.clear()
    _submit(_fill(_open(), start=1991, end=2020, first_year="1988"))
    assert min(c[5] for c in client.calls if c[0] == "subset") == dt.date(1987, 1, 1)


def test_the_download_start_leaves_room_for_the_lags_the_specification_allows(client, monkeypatch):
    client.coverage = Coverage(start=dt.date(1987, 1, 1), end=dt.date(2026, 8, 31), version="202511")
    _submit(_fill(_open(), start=1991, end=2020, first_year="1992"))
    assert min(c[5] for c in client.calls if c[0] == "subset") == dt.date(1991, 1, 1)          # 12 months before 1992
    client.calls.clear()
    monkeypatch.setattr(step_site, "max_lag_months", lambda: 24)
    _submit(_fill(_open(), start=1991, end=2020, first_year="1992"))
    assert min(c[5] for c in client.calls if c[0] == "subset") == dt.date(1990, 1, 1)          # 24 months before 1992


def test_the_credentials_reach_the_download_as_the_users_own(fixture_client):
    _submit(_fill(_open()))
    assert set(fixture_client.credentials_seen) == {(USER, PASSWORD)}


def test_the_global_lock_is_not_held_during_the_download(fixture_client):
    _submit(_fill(_open()))
    assert fixture_client.lock_held and not any(fixture_client.lock_held)


def test_the_view_shows_the_heatwaves_the_dataset_builder_finds(fixture_client):
    at = _submit(_fill(_open()))
    sst = pd.read_csv(FIXTURE_SST, parse_dates=["Datetime"])
    expected = len(dataset_builder.environment_dataset(sst, (2003, 2012)).mhw_events)
    assert re.search(rf"(?<!\d){expected} marine heatwave", _text(at))


def test_a_failure_of_the_view_is_shown_not_hidden(fixture_client):
    fixture_client.series = fixture_client.series.copy()
    fixture_client.series[pd.Timestamp("2010-06-15")] = np.nan                # a gap inside the daily SST
    at = _submit(_fill(_open()))
    assert not at.exception and "gap" in _text(at)


def test_changing_the_inputs_after_a_download_says_the_data_are_for_the_earlier_inputs(fixture_client):
    at = _submit(_fill(_open()))
    _by_label(at, "Name of the site").set_value("Another name").run()
    assert "earlier inputs" in _text(at)


def test_another_session_does_not_see_the_download(fixture_client):
    a = _submit(_fill(_open()))
    b = _open()
    assert app_entry.CONTEXT_KEY in b.session_state and _ctx(a).workdir != _ctx(b).workdir
    assert "Test site" not in _text(b) and not (_ctx(b).workdir / "inputs").exists()


# --- the credentials: nowhere -----------------------------------------------------------------------------

def _assert_nowhere(at, capsys, caplog, secret):
    """The credentials are in no place the code controls straight after the submit (the state it can read and write, the
    session state mapping); and in none at all one script run later: Streamlit keeps the request's widget values, which
    the browser has already cleared, until the next run, and streamlit.testing does not emulate the browser's clearing."""
    state = at.session_state
    assert secret not in repr(state.filtered_state) + repr(state._state._old_state) + repr(state._state._new_session_state)
    at.run()
    out, err = capsys.readouterr()
    where = {
        "files of the session folder": _files_text(_ctx(at).workdir),
        "session state": repr(at.session_state._state),          # the raw state, widget values included
        "the context": repr(_ctx(at)),
        "rendered text": _text(at),
        "environment": "\n".join(os.environ.values()),
        "stdout": out, "stderr": err, "log": caplog.text,
    }
    leaks = [k for k, v in where.items() if secret in v]
    assert not leaks, f"credential found in: {leaks}"


def test_the_credentials_are_in_no_file_no_state_no_message_no_environment_no_log(fixture_client, capsys, caplog):
    at = _submit(_fill(_open()))
    assert fixture_client.credentials_seen                                        # the download did run
    for secret in (PASSWORD, USER):
        _assert_nowhere(at, capsys, caplog, secret)


def test_an_error_that_contains_the_credentials_is_masked_everywhere(client, capsys, caplog):
    client.fail_with = f"authentication failed for {USER} with {PASSWORD}"
    at = _submit(_fill(_open()))
    assert not at.exception and "failed" in _text(at) and "***" in _text(at)
    for secret in (PASSWORD, USER):
        _assert_nowhere(at, capsys, caplog, secret)


def test_an_unexpected_error_inside_the_download_is_masked_too(client, capsys, caplog, monkeypatch):
    def boom(*a, **k):
        raise ValueError(f"unexpected {PASSWORD}")
    monkeypatch.setattr(step_site, "download_sst", boom)
    at = _submit(_fill(_open()))
    assert not at.exception and "Unexpected error" in _text(at)
    _assert_nowhere(at, capsys, caplog, PASSWORD)


def _calls(path):
    tree = ast.parse(path.read_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _kwargs(call):
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords if isinstance(k.value, ast.Constant)}


def test_the_credentials_form_is_a_password_field_in_a_self_clearing_form_with_a_callback_that_empties_it():
    calls = _calls(PKG / "step_site.py")
    attr = lambda c, name: isinstance(c.func, ast.Attribute) and c.func.attr == name
    password_fields = [c for c in calls if attr(c, "text_input") and _kwargs(c).get("type") == "password"]
    forms = [c for c in calls if attr(c, "form")]
    submits = [c for c in calls if attr(c, "form_submit_button")]
    assert len(password_fields) == 1 and len(forms) == 1 and _kwargs(forms[0]).get("clear_on_submit") is True
    assert len(submits) == 1 and any(k.arg == "on_click" for k in submits[0].keywords)


@pytest.mark.parametrize("forbidden", [r"\blogin\b", r"\bos\.environ\b", r"\bgetenv\b", r"st\.cache", r"\bprint\(", r"logging", r"\.netrc"])
def test_the_step_never_reads_the_environment_logs_caches_or_logs_in(forbidden):
    tree = ast.parse((PKG / "step_site.py").read_text())
    for node in ast.walk(tree):                      # no docstrings, no comments: only the code and its strings
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    assert not re.search(forbidden, ast.unparse(tree), re.IGNORECASE), forbidden


# --- what the review of the piece found ------------------------------------------------------------------------

def test_the_credential_fields_are_empty_in_the_state_after_the_submit(fixture_client):
    at = _submit(_fill(_open()))
    assert fixture_client.credentials_seen
    assert _by_label(at, "Copernicus username").value == "" and _by_label(at, "Copernicus password").value == ""


def test_credentials_are_stripped_of_the_spaces_pasted_around_them(fixture_client):
    _submit(_fill(_open(), user=f"  {USER} ", password=f" {PASSWORD}  "))
    assert set(fixture_client.credentials_seen) == {(USER, PASSWORD)}


def test_a_credential_too_short_to_mask_withholds_the_whole_error_message(client):
    client.fail_with = "the account ab is not known (reference ZZMARK77)"
    at = _submit(_fill(_open(), user="ab", password="a-long-enough-pass"))
    assert "withheld" in _text(at) and "ZZMARK77" not in _text(at)


@pytest.mark.parametrize("year", ["20030", "1", "2_003", "abc", "２００３", "2003.5", "1850"])
def test_a_first_measurement_year_that_is_not_a_four_digit_year_is_refused_by_the_validation(client, year):
    at = _submit(_fill(_open(), first_year=year))
    assert not at.exception and "first year" in _errors(at) and not [c for c in client.calls if c[0] == "subset"]


def test_a_first_measurement_year_after_the_last_covered_year_is_refused(client):
    at = _submit(_fill(_open(), first_year="2099"))
    assert "first year" in _errors(at) and not [c for c in client.calls if c[0] == "subset"]


@pytest.mark.parametrize("lat", ["1_0.4", "４３.4", "+43.4e1", "43.", "nan", "inf"])
def test_a_coordinate_that_is_not_plain_decimal_is_refused(client, lat):
    at = _submit(_fill(_open(), lat=lat))
    assert not at.exception and "latitude" in _errors(at) and not [c for c in client.calls if c[0] == "subset"]


def test_a_site_name_with_markup_is_refused(client):
    at = _submit(_fill(_open(), name="[x](http://evil.example) **b**"))
    assert "name" in _errors(at) and not [c for c in client.calls if c[0] == "subset"]


def test_a_baseline_of_fewer_than_ten_years_is_refused_before_any_download_call(client):
    at = _submit(_fill(_open(), start=2003, end=2003))
    assert "too short" in _errors(at) and not [c for c in client.calls if c[0] == "subset"]


def test_changing_the_choice_leaves_neither_the_result_nor_the_files(fixture_client):
    at = _submit(_fill(_open()))
    inputs = _ctx(at).workdir / "inputs"
    assert inputs.exists()
    next(b for b in at.button if "Change" in b.label).click().run()
    next(b for b in at.button if "own data" in b.label).click().run()
    assert not at.exception and "downloaded in" not in _text(at) and "no longer there" not in _text(at) and not inputs.exists()
    assert "step1" not in _ctx(at).data and "step1_view" not in _ctx(at).data


def test_a_stale_result_is_flagged_also_when_the_inputs_are_invalid_now(fixture_client):
    at = _submit(_fill(_open()))
    _by_label(at, "Latitude (degrees north)").set_value("").run()
    assert "earlier inputs" in _text(at)


def test_a_failed_new_download_leaves_no_old_series_behind(fixture_client):
    at = _submit(_fill(_open()))
    inputs = _ctx(at).workdir / "inputs"
    assert (inputs / "sst_daily.csv").exists()
    fixture_client.fail_with = "service unavailable"
    at = _submit(_fill(at))
    assert "unavailable" in _text(at) and not (inputs / "sst_daily.csv").exists() and "downloaded in" not in _text(at)


def test_a_session_folder_that_was_swept_while_the_tab_stayed_open_is_said_not_crashed(fixture_client):
    at = _submit(_fill(_open()))
    (_ctx(at).workdir / "inputs" / "sst_daily.csv").unlink()
    at.run()
    assert not at.exception and "no longer" in _text(at)


def test_the_choices_that_are_not_in_the_form_are_shown(fixture_client):
    at = _open()
    text = _text(at)
    assert "0.1 degrees" in text and "0.0" in text and "5.0 m" in text and "12 months" in text


def test_the_view_does_not_recompute_the_heatwaves_at_every_run(fixture_client, monkeypatch):
    calls = []
    real = dataset_builder.environment_dataset
    monkeypatch.setattr(dataset_builder, "environment_dataset", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    at = _submit(_fill(_open()))
    at.run(); _by_label(at, "Name of the site").set_value("Same site again").run()
    assert len(calls) == 1


def test_the_events_are_split_between_the_baseline_years_and_the_years_after(fixture_client):
    at = _submit(_fill(_open()))
    assert re.search(r"\d+ in the baseline years", _text(at)) and re.search(r"\d+ after", _text(at))


def test_the_placeholder_response_of_the_view_is_marked_as_not_real():
    sst = pd.read_csv(FIXTURE_SST, parse_dates=["Datetime"])
    ds = dataset_builder.environment_dataset(sst, (2003, 2012))
    assert ds.monthly["response"].isna().all() and ds.monthly["response_imputed"].all()


# --- a monthly variable chosen in step 1 (M1.8) ----------------------------------------------------------------------

from test_monthly_variable import FakeMonthlyClient  # noqa: E402


@dataclass
class TwoKindClient(RecordingClient):
    """The recording client that also serves the monthly variables (a month-by-month cube, the same value in every cell)."""
    monthly: FakeMonthlyClient = field(default_factory=lambda: FakeMonthlyClient(coverage=Coverage(start=dt.date(1999, 1, 1), end=dt.date(2026, 8, 1), version="202511")))

    def coverage_of(self, variable):
        return self.monthly.coverage_of(variable) if variable.cadence == "P1M" else super().coverage_of(variable)

    def subset(self, variable, *, credentials, start, end, **kw):
        if variable.cadence == "P1M":
            self.credentials_seen.append((credentials.username, credentials.password))
            self.lock_held.append(ccsu.RERUN_LOCK.locked())
            return self.monthly.subset(variable, credentials=credentials, start=start, end=end, **kw)
        return super().subset(variable, credentials=credentials, start=start, end=end, **kw)


@pytest.fixture
def two_kinds(fixture_client, monkeypatch):
    c = TwoKindClient(coverage=fixture_client.coverage, series=fixture_client.series)
    monkeypatch.setattr(step_site, "make_client", lambda: c)
    return c


PH_LABEL = "pH (total scale), monthly"
T_LABEL = "Sea water temperature 0-10 m, monthly"
SAL_LABEL = "Salinity, monthly"
O2_LABEL = "Dissolved oxygen, monthly"
CO2_LABEL = "Surface CO2 partial pressure, monthly"


def _choose_variables(at, *labels):
    next(m for m in at.multiselect if m.label == step_site.VARIABLES_LABEL).set_value(list(labels))
    return at


def test_the_form_offers_the_monthly_variables_of_the_catalogue_and_none_is_chosen_for_the_user(two_kinds):
    at = _open()
    box = next(m for m in at.multiselect if m.label == step_site.VARIABLES_LABEL)
    assert list(box.options) == [T_LABEL, PH_LABEL, SAL_LABEL, O2_LABEL, CO2_LABEL] and box.value == []


def test_a_chosen_variable_is_downloaded_with_the_temperature_in_the_same_submit_and_shown(two_kinds):
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    assert not at.exception, [e.value for e in at.exception]
    inputs = _ctx(at).workdir / "inputs"
    assert sorted(p.name for p in inputs.iterdir()) == ["ph_monthly.csv", "ph_monthly.manifest.json", "sst_daily.csv", "sst_daily.manifest.json"]
    ph = pd.read_csv(inputs / "ph_monthly.csv", parse_dates=["Datetime"])
    manifest = json.loads((inputs / "ph_monthly.manifest.json").read_text())
    assert ph["Datetime"].min() == pd.Timestamp("2003-01-01") and manifest["n_months"] == len(ph) and isinstance(manifest["timing"]["download_seconds"], float)
    done = _ctx(at).data["step1"]["variables"]["ph_monthly"]
    assert done["n_months"] == len(ph) and done["start"] == "2003-01-01" and done["missing_months"] == 0
    assert f"{len(ph)} months of {PH_LABEL}" in " ".join(e.value for e in at.success)
    assert _preview_series(at) == 2                                                          # the temperature and the pH


def test_without_a_choice_nothing_but_the_temperature_is_downloaded(two_kinds):
    at = _submit(_fill(_open()))
    assert sorted(p.name for p in (_ctx(at).workdir / "inputs").iterdir()) == ["sst_daily.csv", "sst_daily.manifest.json"]
    assert _ctx(at).data["step1"]["variables"] == {} and _preview_series(at) == 1


def test_the_credentials_reach_every_download_of_the_submit_and_are_nowhere_after_it(two_kinds, capsys, caplog):
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    assert two_kinds.credentials_seen and set(two_kinds.credentials_seen) == {(USER, PASSWORD)}
    assert not any(two_kinds.lock_held)                                                  # the global lock is not held during any of them
    for secret in (PASSWORD, USER):
        _assert_nowhere(at, capsys, caplog, secret)


def test_a_site_outside_the_domain_of_the_chosen_variable_is_refused_before_any_download_call(two_kinds, monkeypatch):
    _regional_only(monkeypatch, "ph_monthly")
    at = _submit(_choose_variables(_fill(_open(), lon="-5.8"), PH_LABEL))               # inside the temperature product, outside the pH one
    assert "ph_monthly" in _errors(at) and "outside" in _errors(at) and not two_kinds.credentials_seen
    assert not (_ctx(at).workdir / "inputs").exists()


def test_a_failure_of_the_variable_download_leaves_no_temperature_behind_and_masks_the_credentials(two_kinds):
    two_kinds.monthly.fail_with = f"authentication failed for {USER} with password {PASSWORD}"
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    assert "authentication failed" in _errors(at) and PASSWORD not in _errors(at) and USER not in _errors(at)
    assert not (_ctx(at).workdir / "inputs").exists() and "step1" not in _ctx(at).data


def test_changing_the_choice_after_a_download_says_the_data_are_for_the_earlier_inputs(two_kinds):
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    _choose_variables(at).run()
    assert "earlier inputs" in _text(at)


def test_a_new_download_without_the_variable_removes_the_old_file(two_kinds):
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    at = _submit(_choose_variables(_fill(at)))                                            # the choice emptied
    assert not (_ctx(at).workdir / "inputs" / "ph_monthly.csv").exists() and "variables" in _ctx(at).data["step1"] and _ctx(at).data["step1"]["variables"] == {}


def test_a_variable_whose_product_starts_later_is_downloaded_from_its_first_month_and_the_page_says_so(two_kinds):
    two_kinds.monthly.coverage = Coverage(start=dt.date(2005, 1, 1), end=dt.date(2026, 8, 1), version="202511")
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    assert not at.exception, [e.value for e in at.exception]
    ph = pd.read_csv(_ctx(at).workdir / "inputs" / "ph_monthly.csv", parse_dates=["Datetime"])
    sst = pd.read_csv(_ctx(at).workdir / "inputs" / "sst_daily.csv", parse_dates=["Datetime"])
    assert ph["Datetime"].min() == pd.Timestamp("2005-01-01") and sst["Datetime"].min() == pd.Timestamp("2003-01-01")
    note = _ctx(at).data["step1"]["variables"]["ph_monthly"]["note"]
    assert "2005-01" in note and "2003-01" in note
    assert any("2005-01" in e.value for e in at.info)


def test_a_variable_that_ends_before_the_period_is_refused_before_the_temperature_is_downloaded(two_kinds):
    two_kinds.monthly.coverage = Coverage(start=dt.date(1999, 1, 1), end=dt.date(2002, 12, 1), version="202511")
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    assert "ends" in _errors(at) and not two_kinds.credentials_seen and not (_ctx(at).workdir / "inputs").exists()


def test_the_variables_are_kept_in_the_catalogues_order_whatever_the_order_of_the_choice():
    assert step_site.chosen_variables(["Salinity, monthly", PH_LABEL]) == ("ph_monthly", "salinity_monthly")
    assert step_site.chosen_variables([PH_LABEL, "Salinity, monthly"]) == ("ph_monthly", "salinity_monthly")


def test_a_variable_file_swept_while_the_tab_stayed_open_is_said_not_crashed(two_kinds):
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL))
    (_ctx(at).workdir / "inputs" / "ph_monthly.csv").unlink()
    at.run()
    assert not at.exception and "no longer there" in " ".join(w.value for w in at.warning)


def test_two_chosen_variables_are_downloaded_in_the_same_submit_in_the_catalogues_order(two_kinds):
    at = _submit(_choose_variables(_fill(_open()), SAL_LABEL, PH_LABEL))                # chosen in the other order
    assert not at.exception, [e.value for e in at.exception]
    inputs = _ctx(at).workdir / "inputs"
    assert sorted(p.name for p in inputs.iterdir()) == ["ph_monthly.csv", "ph_monthly.manifest.json", "salinity_monthly.csv",
                                                        "salinity_monthly.manifest.json", "sst_daily.csv", "sst_daily.manifest.json"]
    assert list(_ctx(at).data["step1"]["variables"]) == ["ph_monthly", "salinity_monthly"] and _preview_series(at) == 3
    assert set(two_kinds.credentials_seen) == {(USER, PASSWORD)}


def test_a_site_west_of_the_biogeochemical_domain_keeps_the_salinity_and_refuses_the_ph(two_kinds, monkeypatch):
    _regional_only(monkeypatch, "ph_monthly")
    at = _submit(_choose_variables(_fill(_open(), lon="-5.8"), SAL_LABEL))               # the physics box starts at -6.0
    assert not at.exception and _ctx(at).data["step1"]["variables"]["salinity_monthly"]["n_months"] > 0
    at = _submit(_choose_variables(_fill(at, lon="-5.8"), SAL_LABEL, PH_LABEL))
    assert "ph_monthly" in _errors(at) and "salinity_monthly" not in _errors(at)


def test_a_site_outside_the_domain_of_the_salinity_is_refused_before_any_download_call_and_the_error_names_it(two_kinds, monkeypatch):
    # the physics products share one box today, so the check is shown with a narrower box for the salinity alone
    narrow = catalog.CATALOG["salinity_monthly"].model_copy(update={"domain": catalog.Domain(lat_min=30.0, lat_max=46.0, lon_min=11.0, lon_max=36.0), "other_sources": ()})
    monkeypatch.setitem(catalog.CATALOG, "salinity_monthly", narrow)
    at = _submit(_choose_variables(_fill(_open()), SAL_LABEL))                           # the site is at 10.40 east: inside the temperature's box
    assert "salinity_monthly" in _errors(at) and "ph_monthly" not in _errors(at) and "outside" in _errors(at) and not two_kinds.credentials_seen
    assert not (_ctx(at).workdir / "inputs").exists()


def test_every_chosen_variable_is_checked_not_only_the_first(two_kinds, monkeypatch):
    narrow = catalog.CATALOG["salinity_monthly"].model_copy(update={"domain": catalog.Domain(lat_min=30.0, lat_max=46.0, lon_min=11.0, lon_max=36.0), "other_sources": ()})
    monkeypatch.setitem(catalog.CATALOG, "salinity_monthly", narrow)
    at = _submit(_choose_variables(_fill(_open()), PH_LABEL, SAL_LABEL))                 # the pH is fine at this site, the salinity is not
    assert "salinity_monthly" in _errors(at) and "ph_monthly" not in _errors(at) and not two_kinds.credentials_seen


def test_the_oxygen_is_downloaded_with_the_others_in_the_catalogues_order_and_has_the_biogeochemical_box(two_kinds, monkeypatch):
    at = _submit(_choose_variables(_fill(_open()), O2_LABEL, PH_LABEL))
    assert not at.exception, [e.value for e in at.exception]
    assert list(_ctx(at).data["step1"]["variables"]) == ["ph_monthly", "o2_monthly"]
    assert (_ctx(at).workdir / "inputs" / "o2_monthly.csv").is_file() and set(two_kinds.credentials_seen) == {(USER, PASSWORD)}
    _regional_only(monkeypatch, "o2_monthly")
    at = _submit(_choose_variables(_fill(at, lon="-5.8"), O2_LABEL))                    # west of -5.54: inside the temperature's box, outside the oxygen's
    assert "o2_monthly" in _errors(at) and "outside" in _errors(at)


def test_the_co2_is_downloaded_converted_and_the_file_carries_the_converted_values(two_kinds):
    at = _submit(_choose_variables(_fill(_open()), CO2_LABEL))
    assert not at.exception, [e.value for e in at.exception]
    co2 = pd.read_csv(_ctx(at).workdir / "inputs" / "co2_monthly.csv", parse_dates=["Datetime"])
    assert list(co2.columns) == ["Datetime", "CO2"] and co2["CO2"].iloc[0] == pytest.approx((8.0 + 0.001) * 1e6 / 101325, rel=1e-3)
    manifest = json.loads((_ctx(at).workdir / "inputs" / "co2_monthly.manifest.json").read_text())
    assert manifest["conversion"]["factor"] == pytest.approx(1e6 / 101325)


def test_choosing_the_0_10_m_temperature_says_that_no_analysis_reads_it(two_kinds):
    note = "no analysis reads it"
    at = _open()
    assert not any(note in c.value for c in at.caption)
    _choose_variables(at, PH_LABEL).run()
    assert not any(note in c.value for c in at.caption)
    _choose_variables(at, T_LABEL, PH_LABEL).run()
    assert any(note in c.value and T_LABEL in c.value for c in at.caption), [c.value for c in at.caption]
