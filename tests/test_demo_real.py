"""The demo on real environmental data, "Try it with real environmental data (Livorno, Copernicus Marine, no account)": step 1
filled with no download and no credentials from a copy of the real environment of the Livorno site shipped with the package (the
daily sea-surface temperature and the five monthly variables of data/, byte for byte). The response stays the user's choice in
step 2 (their file, for measurements taken at that site, or the test series built on this real temperature); the real response of
the case is not shipped. Everything the demo shows says where the data come from, with the CMEMS credit, the datasets each series
may come from, and the known issues of the copy, which live in its provenance (tied to the sha256 of the file they were checked
against), never in the code. Through streamlit.testing from app.py, with the download made unavailable and the Copernicus client
replaced by one that fails if it is ever called."""
from __future__ import annotations

import copy as copy_module
import fnmatch
import hashlib
import importlib.util
import json
import subprocess
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from climate_change_on_sea_urchins import (catalog, demo, demo_real, download, known_truth, landing, own_data, panels,
                                           step_response, step_run, step_site)
from climate_change_on_sea_urchins.study_spec import load_study
from climate_change_on_sea_urchins.panels import data as data_panel
from test_demo import _isolated  # noqa: F401  (the same isolation: no download, no Copernicus, no credentials)
from test_landing import _app, _button
from test_monthly_variable import _script
from test_step_response import TEST_SERIES, _ctx, _generate, _pick, _shown

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
STUDY = ROOT / "examples" / "livorno_paracentrotus" / "study.yaml"
MONTHLY = tuple(catalog.monthly_ids())
SOURCE = "Where does the response series come from?"


def _real_from_landing():
    at = _app().run()
    _button(at, landing.TRY_BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _banners(at):
    """(the text of the full banner, said in step 1; the badge under the header, in a box)."""
    return ([m.value for m in at.markdown].count(demo_real.banner(_ctx(at).data["step1"])),
            [i.value for i in at.info].count(demo_real.reminder()))


def _where(at):
    """The text of the expander "Where the copy comes from" of step 1."""
    return " ".join(m.value for e in at.expander if e.label == "Where the copy comes from" for m in e.markdown)


def _copy_script():
    spec = importlib.util.spec_from_file_location("copy_demo_environment", ROOT / "scripts" / "copy_demo_environment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the packaged copy -----------------------------------------------------------------------------------------------

def test_the_copy_holds_the_two_files_and_its_provenance_only_and_no_response_of_the_case():
    names = sorted(p.name for p in demo_real.COPY.iterdir() if p.is_file())
    assert names == ["env_copernicus.csv", "provenance.json", "sst_daily.csv"]
    text = " ".join(p.read_text() for p in demo_real.COPY.iterdir() if p.is_file()).lower()
    assert "ec50" not in text and "sheet" not in text


def test_the_copy_is_byte_equal_to_its_recorded_checksums():
    files = demo_real.provenance()["files"]
    assert set(files) == {"sst_daily.csv", "env_copernicus.csv"}
    for name, record in files.items():
        assert hashlib.sha256((demo_real.COPY / name).read_bytes()).hexdigest() == record["sha256"], name


def test_the_copy_is_byte_equal_to_the_file_of_data_at_the_commit_it_was_taken_from():
    for name, record in demo_real.provenance()["files"].items():
        got = subprocess.run(["git", "-C", str(ROOT), "show", f"{record['commit']}:{record['from']}"], capture_output=True)
        if got.returncode != 0:                      # a shallow clone (the CI) has no older commit: the checksum test stands
            pytest.skip(f"commit {record['commit'][:7]} not in this clone")
        assert got.stdout == (demo_real.COPY / name).read_bytes(), name


def test_the_copy_ships_with_the_package():
    patterns = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["climate_change_on_sea_urchins"]
    for p in demo_real.COPY.iterdir():
        rel = Path(p).relative_to(PKG).as_posix()
        assert any(fnmatch.fnmatch(rel, pat) for pat in patterns), rel


def test_the_site_the_baseline_and_the_repository_of_the_copy_are_those_of_the_study_file_and_of_pyproject():
    spec, prov = load_study(STUDY), demo_real.provenance()
    s = spec.sites[0]
    assert prov["site"] == {"id": s.id, "name": s.name, "lat": s.lat, "lon": s.lon, "bbox_delta": s.bbox_delta}
    assert tuple(prov["baseline"]) == (spec.mhw_climatology.baseline_start_year, spec.mhw_climatology.baseline_end_year)
    assert prov["repository"] == tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["urls"]["Repository"]


def test_the_period_of_each_file_is_the_one_of_its_series():
    files = demo_real.provenance()["files"]
    for name, fmt in (("sst_daily.csv", "%Y-%m-%d"), ("env_copernicus.csv", "%Y-%m")):
        days = pd.read_csv(demo_real.COPY / name, parse_dates=["Datetime"])["Datetime"]
        assert files[name]["period"] == {"first": days.min().strftime(fmt), "last": days.max().strftime(fmt)}


def test_each_column_of_the_monthly_file_is_the_catalogue_variable_the_update_script_writes_there():
    _, datasets = _script(ROOT / "scripts" / "fetch_copernicus_update.py")
    by_dataset = {d["my_id"]: d["column"] for d in datasets.values()}
    assert set(demo_real.SOURCE_COLUMNS) == set(MONTHLY)
    for catalog_id, column in demo_real.SOURCE_COLUMNS.items():
        assert by_dataset[catalog.get(catalog_id).dataset_multiyear] == column, catalog_id


def test_the_datasets_of_each_series_are_those_its_scripts_name_multiyear_and_analysis_forecast():
    _, update = _script(ROOT / "scripts" / "fetch_copernicus_update.py")
    anfc = {d["my_id"]: d["anfc_id"] for d in update.values()}
    files = demo_real.provenance()["files"]
    for catalog_id in MONTHLY:
        d = files["env_copernicus.csv"]["datasets"][catalog_id]
        assert d["multiyear"] == catalog.get(catalog_id).dataset_multiyear and d["analysis_forecast"] == anfc[d["multiyear"]]
    sst = files["sst_daily.csv"]["datasets"]["sst_daily"]
    script = (ROOT / "scripts" / "fetch_copernicus_daily.py").read_text()
    assert sst["multiyear"] == catalog.get("sst_daily").dataset_multiyear and f'"{sst["analysis_forecast"]}"' in script


# --- the known issues: in the provenance, tied to the file they were checked against ----------------------------------

def test_every_checked_record_is_tied_to_the_sha256_of_its_file_now():
    prov = demo_real.provenance()
    records = prov["known_issues"] + prov["analysis_forecast"]
    assert {r["issue"] for r in prov["known_issues"]} == {41, 84, 85} and prov["analysis_forecast"]
    for r in records:
        assert r["checked_against_sha256"] == prov["files"][r["file"]]["sha256"], r.get("title")


def test_the_copy_script_keeps_a_record_only_while_its_file_is_unchanged():
    script, prov = _copy_script(), demo_real.provenance()
    kept, dropped = script.carry(prov, prov["files"])
    assert kept == {k: prov[k] for k in script.CHECKED} and not dropped
    files = copy_module.deepcopy(prov["files"])
    files["env_copernicus.csv"]["sha256"] = "0" * 64
    kept, dropped = script.carry(prov, files)
    assert [r["issue"] for r in kept["known_issues"]] == [41] and not kept["analysis_forecast"] and len(dropped) == 3


def test_the_known_issues_say_their_months_and_figures_as_the_issues_do():
    by = {r["issue"]: r for r in demo_real.provenance()["known_issues"]}
    assert by[85]["from_month"] == "2023-06" and by[84]["from_month"] == "2026-02"
    assert "4.6 mmol m-3" in by[85]["text"] and "20.3 µatm" in by[85]["text"]
    assert "for the other variables the difference was not reported" in by[85]["text"]
    assert "depth where the variable has one" in by[84]["text"]                             # the CO2 has no depth
    monthly = [r["issue"] for r in demo_real.known_issues("ph_monthly")]
    assert monthly == [85, 84] and [r["issue"] for r in demo_real.known_issues("sst_daily")] == [41]


def test_an_issue_is_said_with_its_link_and_in_words():
    r = demo_real.known_issues("ph_monthly")[0]
    line = demo_real.issue_line(r)
    assert f"[#{r['issue']}]({demo_real.provenance()['repository']}/issues/{r['issue']})" in line
    assert r["title"] in line and r["text"] in line


def test_the_module_types_no_issue_no_month_and_no_place():
    source = (PKG / "demo_real.py").read_text()
    for typed in ("#84", "#85", "#41", "2023-06", "2026-02", "2026-09", "4.6", "20.3", "off Livorno", "Livorno Sud", "43.4"):
        assert typed not in source, typed


# --- the environment read from it ------------------------------------------------------------------------------------

def test_the_environment_is_the_copy_unchanged_with_a_missing_value_left_missing():
    env = demo_real.environment()
    assert list(env) == ["sst_daily", *MONTHLY]
    sst = pd.read_csv(demo_real.COPY / "sst_daily.csv", parse_dates=["Datetime"])
    pd.testing.assert_frame_equal(env["sst_daily"].series, sst.rename(columns={"Temperature": catalog.get("sst_daily").column}))
    monthly = pd.read_csv(demo_real.COPY / "env_copernicus.csv", parse_dates=["Datetime"])
    for catalog_id, column in demo_real.SOURCE_COLUMNS.items():
        got = env[catalog_id].series
        assert list(got.columns) == ["Datetime", catalog.get(catalog_id).column]
        pd.testing.assert_series_equal(got.iloc[:, 1], monthly[column], check_names=False)
        assert env[catalog_id].manifest["missing_months"]["count"] == int(monthly[column].isna().sum())
    assert env["co2_monthly"].manifest["missing_months"]["months"] == ["2021-07"]       # the one empty cell of the file


def test_every_manifest_names_its_datasets_the_copy_and_its_known_issues_and_no_cell():
    prov = demo_real.provenance()
    for catalog_id, result in demo_real.environment().items():
        v, m = catalog.get(catalog_id), result.manifest
        assert catalog.source_for(v, prov["site"]["lat"], prov["site"]["lon"]) is v           # the Mediterranean product
        assert m["dataset"]["variable"] == v.variable and v.dataset_multiyear in m["dataset"]["id"]
        assert m["product"]["id"] == v.product and m["product"]["resolution"] == v.resolution and m["product"]["kind"] == v.kind
        assert m["site"] == prov["site"] and m["box_half_width_deg"] == prov["site"]["bbox_delta"]
        assert "cells" not in m and "synthetic" not in m and "downloaded_at" not in m
        c = m["copy"]
        name = "sst_daily.csv" if catalog_id == "sst_daily" else "env_copernicus.csv"
        assert c["taken_on"] == prov["taken_on"] and c["file"]["sha256"] == prov["files"][name]["sha256"]
        assert c["known_issues"] == demo_real.known_issues(catalog_id) and c["repository"] == prov["repository"]
        assert c["datasets"]["multiyear"] == v.dataset_multiyear
        assert c["datasets"]["analysis_forecast"] == prov["files"][name]["datasets"][catalog_id]["analysis_forecast"]
    o2 = demo_real.environment()["o2_monthly"].manifest
    assert o2["copy"]["datasets"]["possibly_from"] == "2026-02" and o2["copy"]["datasets"]["known_months"] == ["2026-09"]
    assert o2["copy"]["datasets"]["analysis_forecast"] in o2["dataset"]["id"]                # the dataset id is not the multiyear one alone
    assert demo.run_seed({"download_manifest": demo_real.environment()["sst_daily"].manifest}) is None


def test_the_credit_is_the_cmems_one_with_the_doi_of_each_product():
    # ADR-0025, N6 of 31/12: the wording the licence asks for derived products, then the DOI of every product the copy may come
    # from, the analysis-forecast continuation included (the provenance says its months may be in the copy)
    credit = demo_real.credit()
    assert credit.startswith("Generated using E.U. Copernicus Marine Service Information; ") and "Contains modified" not in credit
    products = {catalog.get(i).product for i in ("sst_daily", *MONTHLY)}
    assert products == {"MEDSEA_MULTIYEAR_PHY_006_004", "MEDSEA_MULTIYEAR_BGC_006_008"}
    for product in products | {demo_real.ANALYSIS_FORECAST_OF[p] for p in products}:
        assert f"{product} (https://doi.org/{demo_real.DOIS[product]})" in credit, product
    assert demo_real.DOIS["MEDSEA_MULTIYEAR_PHY_006_004"] == "10.48670/mds-00375"      # read from the public catalogue, 31/12
    assert demo_real.DOIS["MEDSEA_ANALYSISFORECAST_BGC_006_014"] == "10.48670/mds-00358"
    assert "data.marine.copernicus.eu/product" not in credit


# --- the way in ------------------------------------------------------------------------------------------------------

def test_the_landing_offers_the_real_demo_and_it_fills_step_1_with_no_download_and_no_credentials():
    at = _real_from_landing()
    ctx = _ctx(at)
    assert demo_real.is_real(ctx) and not demo.is_demo(ctx) and own_data.step_status(ctx)[0] == "done"
    assert {p.name for p in (ctx.workdir / "inputs").iterdir()} == {
        n for i in ("sst_daily", *MONTHLY) for n in download.series_files(i)}
    assert _banners(at) == (1, 1)                                            # the text in step 1, the badge under the header
    assert not [t for t in at.text_input if "Copernicus" in t.label]         # no credentials asked
    said = [s.value for s in at.success]
    assert len(said) == 1 + len(MONTHLY) and not [s for s in said if "downloaded" in s]
    assert all("Copernicus Marine" in s for s in said)                       # one line each; the rest one level down
    assert "cells used are not recorded" in _where(at)
    assert all(catalog.get(i).dataset_multiyear in _where(at) for i in ("sst_daily", *MONTHLY))
    assert ctx.label == demo_real.label() and at.session_state[own_data.TOUR_KEY]
    assert demo_real.provenance()["site"]["name"] in ctx.label


def test_step_1_says_how_the_monthly_means_were_made_from_the_month_of_the_issue():
    at = _real_from_landing()
    lines = next(m.value for e in at.expander if e.label == "Where the copy comes from" for m in e.markdown).split("\n")
    r = next(r for r in demo_real.provenance()["known_issues"] if r["issue"] == 84)
    sentence = f"from {r['from_month']} {r['mean_note']}"
    assert "one dimension at a time" in sentence
    assert sentence not in lines[0]                                                   # not for the daily temperature
    assert all(sentence in s and "/issues/84" in s for s in lines[1:1 + len(MONTHLY)])


def test_the_banner_of_step_1_says_the_site_the_periods_of_the_series_the_copy_and_the_credit():
    at = _real_from_landing()
    prov, step1 = demo_real.provenance(), _ctx(at).data["step1"]
    banner = demo_real.banner(step1)
    v = next(iter(step1["variables"].values()))
    for part in (prov["site"]["name"], str(prov["site"]["lat"]), str(prov["site"]["lon"]), prov["taken_on"],
                 f"{step1['start']} to {step1['end']}", f"{v['start'][:7]} to {v['end'][:7]}", demo_real.credit()):
        assert part in banner, part
    assert step1["start"] == "2003-01-01" and step1["end"] == "2026-10-31"                # the series, not typed in the code


def test_step_1_of_the_real_demo_shows_the_provenance_the_datasets_the_known_issues_and_the_heatwave_method():
    at = _real_from_landing()
    prov = demo_real.provenance()
    issues = " ".join(m.value for e in at.expander if e.label == step_site.KNOWN_ISSUES_LABEL.format(n=len(prov["known_issues"]))
                      for m in e.markdown)
    for r in prov["known_issues"]:
        assert demo_real.issue_line(r) in issues, r["issue"]
    text = _shown(at)
    expander = _where(at)
    for catalog_id in ("sst_daily", *MONTHLY):
        assert prov["files"]["env_copernicus.csv" if catalog_id != "sst_daily" else "sst_daily.csv"]["datasets"][catalog_id][
            "analysis_forecast"] in expander, catalog_id
    assert "2026-09" in expander and "possibly from 2026-02" in expander
    assert f"{prov['baseline'][0]}–{prov['baseline'][1]}" in text
    assert "not shipped" in text and demo_real.HEATWAVE_NOTE in text


def test_step_1_offers_both_demos_before_a_download_and_the_real_one_where_the_download_is_unavailable():
    at = _app().run()
    _button(at, landing.OWN_BUTTON).click().run()
    labels = [b.label for b in at.button]
    assert step_site.DEMO_BUTTON in labels and demo_real.BUTTON in labels
    _button(at, demo_real.BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert demo_real.is_real(_ctx(at)) and _banners(at)[0] == 1 and not at.error


def test_the_labels_of_both_demos_say_no_account():
    for label in (landing.DEMO_BUTTON, step_site.DEMO_BUTTON, demo_real.BUTTON):
        assert "no account" in label
    assert "synthetic" in landing.DEMO_BUTTON and "real" in demo_real.BUTTON


def test_step_2_of_the_real_demo_offers_the_users_file_with_a_guard_and_the_test_series():
    at = _real_from_landing()
    radio = next(r for r in at.radio if r.label == SOURCE)
    assert radio.options == [step_response.SOURCE_UPLOAD, TEST_SERIES]
    assert demo_real.upload_guard() not in [w.value for w in at.warning]
    _pick(at, SOURCE, step_response.SOURCE_UPLOAD); at.run()
    assert demo_real.upload_guard() in [w.value for w in at.warning]
    p = demo_real.provenance()["site"]
    assert f"{p['name']} ({p['lat']}, {p['lon']})" in demo_real.upload_guard()


def test_a_study_of_the_users_file_on_the_copy_says_its_environment_is_the_copy():
    at = _real_from_landing()
    step1 = _ctx(at).data["step1"]
    study = step_response.study_dict(step1, step_response.stand_in("aggregated"))
    assert demo_real.study_note() in study["description"]
    assert study["sites"][0]["name"] == demo_real.provenance()["site"]["name"]
    assert [e.get("dataset") for e in study["environment"]] == [catalog.get(i).dataset_multiyear for i in ("sst_daily", *MONTHLY)]


def test_the_test_series_on_the_copy_says_its_environment_is_the_copy_and_gets_the_split_date_of_the_rule():
    at = _generate(_real_from_landing())
    assert not at.exception, [e.value for e in at.exception]
    folder = _ctx(at).workdir / step_response.STUDY_DIR
    spec = load_study(folder / "study.yaml")
    assert demo_real.study_note() in spec.description and "known lag" in spec.description
    truth = json.loads((folder / "response.manifest.json").read_text())
    expected = demo_real.split_date_for(truth["months"]["first"], truth["months"]["last"])
    r = spec.responses[0]
    assert (r.split_date, r.split_date_basis) == (expected, "external")
    assert demo_real.split_note(expected) in spec.description and "for illustration" in spec.description
    assert "not an event" in spec.description
    assert "for illustration" in _shown(at) and expected in _shown(at)        # said when the series is generated
    assert json.loads((folder / "sst_daily.manifest.json").read_text())["copy"]["taken_on"] == demo_real.provenance()["taken_on"]
    assert _ctx(at).label == f"{demo_real.label()}: test series"


@pytest.mark.parametrize("first, last, expected", [
    ("2003-04", "2026-10", "2015-01-01"),      # the copy with lag 3: middle 2015-01-15
    ("2000-01", "2000-12", "2000-01-01"),      # middle 2000-07-02, 183 days from either 1 January: the earlier
    ("2000-03", "2001-02", "2001-01-01"),      # middle 2000-08-30: the next 1 January is nearer
    ("2000-01", "2001-01", "2001-01-01"),      # middle 2000-07-17, counting the whole of the last month (to its 1st: 2000-07-02)
    ("1991-04", "2025-12", "2009-01-01"),      # the synthetic demo with lag 3: middle 2008-08-16, its own 2009-01-01
    ("2010-01", "2010-01", "2010-01-01"),
])
def test_the_split_date_is_1_january_of_the_year_nearest_the_middle_of_the_period(first, last, expected):
    assert demo_real.split_date_for(first, last) == expected


def test_an_uploaded_file_on_the_copy_gets_no_split_date(monkeypatch):
    from test_step_response import _build, _csv, _fill_answers, _trials, _upload
    at = _real_from_landing()
    _upload(monkeypatch, _csv(_trials(n_months=120)))
    _pick(at, SOURCE, step_response.SOURCE_UPLOAD); at.run()
    _fill_answers(at)
    _build(at)
    assert not at.error, [e.value for e in at.error]
    spec = load_study(_ctx(at).workdir / step_response.STUDY_DIR / "study.yaml")
    assert spec.responses[0].split_date is None and spec.responses[0].split_date_basis is None
    assert "for illustration" not in spec.description


def test_a_split_date_the_user_declares_replaces_the_one_of_the_rule_and_its_words():
    at = _real_from_landing()
    _pick(at, SOURCE, TEST_SERIES); at.run()
    next(t for t in at.text_input if t.label.startswith("Date that splits the series")).set_value("2010-06-01")
    next(b for b in at.button if "Generate the test series" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    spec = load_study(_ctx(at).workdir / step_response.STUDY_DIR / "study.yaml")
    assert spec.responses[0].split_date == "2010-06-01" and "for illustration" not in spec.description
    assert "set by the app" not in _shown(at)                    # step 2 does not call the user's date the app's (split_note)


def test_the_results_banner_says_the_split_date_is_for_illustration_only_when_the_app_set_it():
    copy = demo_real.environment()["sst_daily"].manifest["copy"]
    truth = {"kind": "synthetic_response", "months": {"first": "2003-04", "last": "2026-10"}}
    run = {"response_manifest": truth, "parameters": {"split_date": "2015-01-01", "split_date_basis": "external"}}
    said = demo_real.results_banner(copy, run)
    assert demo_real.split_note("2015-01-01") in said and "for illustration" in said
    for other in ({**run, "parameters": {"split_date": "2010-06-01", "split_date_basis": "external"}},
                  {**run, "parameters": {"split_date": None, "split_date_basis": None}},
                  {**run, "response_manifest": None}):
        assert "for illustration" not in demo_real.results_banner(copy, other)


def test_changing_the_choice_leaves_the_real_demo():
    at = _real_from_landing()
    _button(at, "Change").click().run()
    _button(at, landing.OWN_BUTTON).click().run()
    assert not demo_real.is_real(_ctx(at)) and demo_real.reminder() not in [i.value for i in at.info] and _ctx(at).label is None


def test_the_page_of_the_real_demo_is_headed_as_its_demo_and_the_tour_names_its_temperature_and_its_way_out():
    at = _real_from_landing()
    assert own_data.REAL_HEADER in [h.value for h in at.header]
    two = own_data.tour_hint(("done", "current", "todo"), is_real=True)
    assert "the real temperature of the copy" in two and "synthetic" not in two
    done = own_data.tour_hint(("done", "done", "done"), is_real=True)
    assert "← Change choice" in done and step_response.SOURCE_UPLOAD not in done and own_data.KNOWN_LAG_HINT in done
    for available in (True, False):
        one = own_data.tour_hint(("current", "todo", "todo"), download_available=available)
        assert step_site.DEMO_BUTTON in one and demo_real.BUTTON in one


def test_the_limits_of_a_run_on_the_copy_say_its_grid():
    m = demo_real.environment()["sst_daily"].manifest
    lines = step_run.limits({"download_manifest": m})
    assert [line for line in lines if step_run.GRID_LIMIT.split("({grid})")[0] in line and catalog.get("sst_daily").resolution in line]


def test_the_note_of_the_data_section_is_made_from_the_runs_manifests():
    manifests = [r.manifest for r in demo_real.environment().values()]
    other = copy_module.deepcopy(manifests)
    for m in other:
        m["copy"]["taken_on"] = "1999-01-01"
    assert demo_real.provenance()["taken_on"] in demo_real.copy_note(manifests)
    assert "1999-01-01" in demo_real.copy_note(other) and demo_real.credit() in demo_real.copy_note(manifests)


# --- the whole way, run for real -------------------------------------------------------------------------------------

def test_the_real_demo_runs_end_to_end_finds_the_known_lag_and_says_the_copy_in_the_results():
    at = _generate(_real_from_landing())
    next(b for b in at.button if b.label == "Run the analysis").click().run()
    _ctx(at).data["run"]["proc"].wait(timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    out = _ctx(at).workdir / "run"
    run = json.loads((out / "run.json").read_text())
    assert demo_real.run_copy(run) is not None and demo.run_seed(run) is None
    assert all(m["copy"]["known_issues"] for m in run["variable_manifests"].values())
    shown = _shown(at)
    assert demo_real.results_banner(demo_real.run_copy(run), run) in shown and "The known lag was FOUND" in shown
    assert "for illustration" in demo_real.results_banner(demo_real.run_copy(run), run)
    assert known_truth.verify(out)["recovered"]
    states = {s["id"]: s for s in json.loads((out / "analyses.json").read_text())["analyses"]}
    assert states["period_split"]["status"] == "runs"                       # the before/after analyses run with the date
    assert json.loads((out / "period_tests.json").read_text())["split_date"] == run["parameters"]["split_date"]
    assert states["forecast"]["status"] == "not_applicable"
    assert panels.OFF_HINT_FORECAST in _shown(at)                           # on its card
    section = next(r for r in at.radio if r.key == "s3_section")
    section.set_value("Forecast").run()
    assert panels.OFF_HINT_FORECAST in [i.value for i in at.info]          # and in its section
    section = next(r for r in at.radio if r.key == "s3_section")
    section.set_value("Data").run()
    assert not at.exception, [e.value for e in at.exception]
    infos = " ".join(i.value for i in at.info)
    manifests = [run["download_manifest"], *run["variable_manifests"].values()]
    assert demo_real.copy_note(manifests) in infos and "/issues/84" in infos and "/issues/85" in infos
    assert data_panel.SYNTHETIC_NOTE not in [w.value for w in at.warning]
    assert [c for c in at.caption if "Monthly and daily means over the sea cells" in c.value]       # the grid caption


# --- nothing of a credential, nothing of data/ -----------------------------------------------------------------------

def test_the_real_demo_module_reads_no_environment_no_network_and_not_data():
    source = (PKG / "demo_real.py").read_text()
    for forbidden in ("os.environ", "getenv", "copernicusmarine", "requests", "urllib", "Credentials(", "st.cache", '"data"',
                      "common", "examples"):
        assert forbidden not in source, forbidden


def test_the_landing_says_the_real_demo_needs_no_account():
    text = " ".join(e.value for e in _app().run().markdown)
    assert f"Not needed for *{landing.TRY_BUTTON}*, which uses a copy of real data off Livorno" in text
    assert f"Not needed either for *{landing.DEMO_BUTTON}*, which generates synthetic data." in text
