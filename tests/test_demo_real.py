"""The demo on real environmental data, "Try it with real environmental data (Livorno, Copernicus Marine)": step 1 filled with no
download and no credentials from a copy of the real environment of the Livorno site shipped with the package (the daily
sea-surface temperature and the five monthly variables of data/, byte for byte). The response stays the user's choice in step 2
(their file, or the test series built on this real temperature); the real response of the case is not shipped. Everything the
demo shows says where the data come from, and the known issues of the copy (#84, #85). Through streamlit.testing from app.py,
with the download made unavailable and the Copernicus client replaced by one that fails if it is ever called."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import tomllib
from pathlib import Path

import pandas as pd
import pytest
import yaml

from climate_change_on_sea_urchins import (catalog, demo, demo_real, download, known_truth, landing, own_data, step_response,
                                           step_run, step_site)
from climate_change_on_sea_urchins.study_spec import load_study
from climate_change_on_sea_urchins.panels import data as data_panel
from test_demo import _isolated  # noqa: F401  (the same isolation: no download, no Copernicus, no credentials)
from test_landing import _app, _button
from test_monthly_variable import _script
from test_step_response import TEST_SERIES, _ctx, _generate, _shown

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
STUDY = ROOT / "examples" / "livorno_paracentrotus" / "study.yaml"
MONTHLY = tuple(catalog.monthly_ids())


def _real_from_landing():
    at = _app().run()
    _button(at, demo_real.BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _banner(at):
    return [w.value for w in at.info if w.value == demo_real.banner()]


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


def test_the_site_and_the_baseline_of_the_copy_are_those_of_the_study_file_of_the_case():
    spec, prov = load_study(STUDY), demo_real.provenance()
    s = spec.sites[0]
    assert prov["site"] == {"id": s.id, "name": s.name, "lat": s.lat, "lon": s.lon, "bbox_delta": s.bbox_delta}
    assert tuple(prov["baseline"]) == (spec.mhw_climatology.baseline_start_year, spec.mhw_climatology.baseline_end_year)


def test_each_column_of_the_monthly_file_is_the_catalogue_variable_the_update_script_writes_there():
    _, datasets = _script(ROOT / "scripts" / "fetch_copernicus_update.py")
    by_dataset = {d["my_id"]: d["column"] for d in datasets.values()}
    assert set(demo_real.SOURCE_COLUMNS) == set(MONTHLY)
    for catalog_id, column in demo_real.SOURCE_COLUMNS.items():
        assert by_dataset[catalog.get(catalog_id).dataset_multiyear] == column, catalog_id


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


def test_every_manifest_names_the_catalogue_product_the_copy_and_its_known_issues_and_no_cell():
    prov = demo_real.provenance()
    for catalog_id, result in demo_real.environment().items():
        v, m = catalog.get(catalog_id), result.manifest
        assert catalog.source_for(v, prov["site"]["lat"], prov["site"]["lon"]) is v           # the Mediterranean product
        assert m["dataset"]["id"] == v.dataset_multiyear and m["dataset"]["variable"] == v.variable
        assert m["product"]["id"] == v.product and m["product"]["resolution"] == v.resolution and m["product"]["kind"] == v.kind
        assert m["site"] == prov["site"] and m["box_half_width_deg"] == prov["site"]["bbox_delta"]
        assert "cells" not in m and "synthetic" not in m and "downloaded_at" not in m
        copy = m["copy"]
        assert copy["taken_on"] == prov["taken_on"] and copy["file"]["commit"] in {f["commit"] for f in prov["files"].values()}
        assert copy["known_issues"] == demo_real.known_issues(catalog_id)
    assert demo.run_seed({"download_manifest": demo_real.environment()["sst_daily"].manifest}) is None


def test_the_known_issues_are_those_of_the_issues_with_their_months():
    monthly = " ".join(demo_real.known_issues("ph_monthly"))
    assert "2023-06" in monthly and "#85" in monthly and "2026-02" in monthly and "#84" in monthly
    daily = " ".join(demo_real.known_issues("sst_daily"))
    assert "#85" not in daily and "#84" not in daily and "#41" in daily


# --- the way in ------------------------------------------------------------------------------------------------------

def test_the_landing_offers_the_real_demo_and_it_fills_step_1_with_no_download_and_no_credentials():
    at = _real_from_landing()
    ctx = _ctx(at)
    assert demo_real.is_real(ctx) and not demo.is_demo(ctx) and own_data.step_status(ctx)[0] == "done"
    assert {p.name for p in (ctx.workdir / "inputs").iterdir()} == {
        n for i in ("sst_daily", *MONTHLY) for n in download.series_files(i)}
    assert len(_banner(at)) == 3                                             # said in each of the three steps
    assert not [t for t in at.text_input if "Copernicus" in t.label]         # no credentials asked
    said = [s.value for s in at.success]
    assert len(said) == 1 + len(MONTHLY) and not [s for s in said if "downloaded" in s]
    assert all(demo_real.HOW in s and "cells used are not recorded" in s for s in said)
    assert all(catalog.get(i).dataset_multiyear in " ".join(said) for i in ("sst_daily", *MONTHLY))
    assert ctx.label == demo_real.LABEL and at.session_state[own_data.TOUR_KEY]


def test_step_1_of_the_real_demo_shows_the_provenance_the_credit_and_the_known_issues():
    at = _real_from_landing()
    prov = demo_real.provenance()
    warnings = " ".join(w.value for w in at.warning)
    for issue in ("#84", "#85", "2023-06", "2026-02"):
        assert issue in warnings, issue
    text = _shown(at)
    assert demo_real.CREDIT in text and prov["taken_on"] in text and prov["site"]["name"] in text
    assert f"{prov['site']['lat']}" in text and f"{prov['site']['lon']}" in text
    assert f"{prov['baseline'][0]}–{prov['baseline'][1]}" in text
    assert "not shipped" in text                                             # the response of the case is not in the demo


def test_step_1_offers_both_demos_before_a_download_and_the_real_one_where_the_download_is_unavailable():
    at = _app().run()
    _button(at, "Your own data").click().run()
    labels = [b.label for b in at.button]
    assert step_site.DEMO_BUTTON in labels and demo_real.BUTTON in labels
    _button(at, demo_real.BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert demo_real.is_real(_ctx(at)) and _banner(at) and not at.error


def test_step_2_of_the_real_demo_offers_the_users_file_and_the_test_series():
    at = _real_from_landing()
    radio = next(r for r in at.radio if r.label == "Where does the response series come from?")
    assert radio.options == [step_response.SOURCE_UPLOAD, TEST_SERIES]


def test_a_study_of_the_users_file_on_the_copy_says_its_environment_is_the_copy():
    at = _real_from_landing()
    step1 = _ctx(at).data["step1"]
    study = step_response.study_dict(step1, step_response.stand_in("aggregated"))
    assert demo_real.study_note() in study["description"]
    assert study["sites"][0]["name"] == demo_real.provenance()["site"]["name"]
    assert [e.get("dataset") for e in study["environment"]] == [catalog.get(i).dataset_multiyear for i in ("sst_daily", *MONTHLY)]


def test_the_test_series_on_the_copy_says_its_environment_is_the_copy_and_declares_no_split_date():
    at = _generate(_real_from_landing())
    assert not at.exception, [e.value for e in at.exception]
    folder = _ctx(at).workdir / step_response.STUDY_DIR
    spec = load_study(folder / "study.yaml")
    assert demo_real.study_note() in spec.description and "known lag" in spec.description
    assert spec.responses[0].split_date is None                              # no date chosen for the user
    assert json.loads((folder / "sst_daily.manifest.json").read_text())["copy"]["taken_on"] == demo_real.provenance()["taken_on"]
    assert _ctx(at).label == f"{demo_real.LABEL}: test series"


def test_changing_the_choice_leaves_the_real_demo():
    at = _real_from_landing()
    _button(at, "Change").click().run()
    _button(at, "Your own data").click().run()
    assert not demo_real.is_real(_ctx(at)) and not _banner(at) and _ctx(at).label is None


def test_the_page_of_the_real_demo_is_headed_as_its_demo_and_the_tour_names_its_temperature():
    at = _real_from_landing()
    assert own_data.REAL_HEADER in [h.value for h in at.header]
    two = own_data.tour_hint(("done", "current", "todo"), is_real=True)
    assert "the real temperature of the copy off Livorno" in two and "synthetic" not in two
    assert demo_real.BUTTON in own_data.tour_hint(("current", "todo", "todo"), download_available=False)


def test_the_limits_of_a_run_on_the_copy_say_its_grid():
    m = demo_real.environment()["sst_daily"].manifest
    lines = step_run.limits({"download_manifest": m})
    assert [line for line in lines if step_run.GRID_LIMIT.split("({grid})")[0] in line and catalog.get("sst_daily").resolution in line]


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
    assert demo_real.results_banner() in shown and "The known lag was FOUND" in shown
    assert known_truth.verify(out)["recovered"]
    section = next(r for r in at.radio if r.key == "s3_section")
    section.set_value("Data").run()
    assert not at.exception, [e.value for e in at.exception]
    infos = " ".join(i.value for i in at.info)
    assert demo_real.copy_note() in infos and "#84" in infos and "#85" in infos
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
    assert f"Not needed for *{landing.DEMO_BUTTON}*, which generates synthetic data." in text
    assert f"Not needed either for *{demo_real.BUTTON}*, which uses a copy of real data" in text
