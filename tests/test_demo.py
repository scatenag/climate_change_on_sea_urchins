"""The demo of the generic app, "Try it — no account needed" (ADR-0025, the step on the experience of use): a synthetic environment
for a fictitious site, generated at run time with a fixed, exposed seed, that fills step 1 without Copernicus and without
credentials; with the test series of step 2 the user runs step 3 and sees every section of the results. Everything the demo shows
says that the data are synthetic. Through streamlit.testing from app.py, with the download made unavailable and the Copernicus
client replaced by one that fails if it is ever called."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from climate_change_on_sea_urchins import (app_entry, catalog, dataset_builder, demo, download, known_truth, landing, own_data,
                                           panels, step_response, step_site)
from climate_change_on_sea_urchins.study_spec import load_study
from climate_change_on_sea_urchins.panels import data as data_panel
from test_landing import _app, _button, _texts
from test_step_response import TEST_SERIES, _ctx, _generate, _shown

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "climate_change_on_sea_urchins"
EXPECTED_SECTIONS = ("Data", "Time series", "Marine heatwaves", "Heatwaves and response", "Before / after", "Correlations",
                     "Stationarity", "Regime shift")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for var in [v for v in os.environ if v.startswith("COPERNICUSMARINE")]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(app_entry, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(step_site, "acquisition_available", lambda: False)      # a server that cannot download at all
    monkeypatch.setattr(step_site, "make_client", lambda: pytest.fail("the demo must not reach Copernicus"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), str(ROOT)]))


def _demo_from_landing():
    at = _app().run()
    _button(at, landing.DEMO_BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _banner(at, seed=demo.DEMO_SEED):
    return [w.value for w in at.warning if w.value == demo.BANNER.format(seed=seed)]


# --- the synthetic environment ---------------------------------------------------------------------------------------

def test_the_same_seed_gives_the_same_files_and_another_seed_other_ones(tmp_path):
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        for result in demo.environment(seed).values():
            download.write_result(result, tmp_path / name)
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files == sorted(p.name for p in (tmp_path / "b").iterdir())
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files)
    assert (tmp_path / "a" / "sst_daily.csv").read_bytes() != (tmp_path / "c" / "sst_daily.csv").read_bytes()


def test_the_environment_has_the_catalogue_columns_and_every_manifest_says_synthetic_with_its_seed():
    env = demo.environment(11)
    assert list(env) == ["sst_daily", *demo.MONTHLY_IDS]
    for catalog_id, result in env.items():
        v = catalog.get(catalog_id)
        assert list(result.series.columns) == ["Datetime", v.column] and result.series[v.column].notna().all()
        m = result.manifest
        assert m["catalog_id"] == catalog_id and m["synthetic"]["seed"] == 11 and m["synthetic"]["generator"] == demo.GENERATOR
        assert m["dataset"]["id"] not in (v.dataset_multiyear, v.dataset_analysis_forecast)      # never a product's name
        assert "synthetic" in m["dataset"]["id"].lower() and "synthetic" in m["site"]["name"].lower()
        assert "downloaded_at" not in m and "Copernicus" not in json.dumps(m).replace("not a Copernicus Marine product", "")
    assert set(demo.MONTHLY_IDS) == set(catalog.monthly_ids()) - {"temperature_monthly"}      # the variables analyses read


def test_the_synthetic_temperature_has_heatwaves_in_and_after_the_baseline():
    sst = demo.environment()["sst_daily"].series
    ds = dataset_builder.environment_dataset(sst, demo.BASELINE)
    years = pd.to_datetime(ds.mhw_events["start_date"]).dt.year
    assert years.between(*demo.BASELINE).sum() >= 20 and (years > demo.BASELINE[1]).sum() >= 3
    assert not ds.coverage["temperature"]["incomplete_months"]
    assert np.isfinite(sst["Temperature"]).all() and 5 < sst["Temperature"].min() and sst["Temperature"].max() < 35


# --- the way in ------------------------------------------------------------------------------------------------------

def test_the_landing_offers_the_demo_and_it_fills_step_1_with_no_download_and_no_credentials():
    at = _demo_from_landing()
    ctx = _ctx(at)
    assert demo.is_demo(ctx) and own_data.step_status(ctx)[0] == "done"
    assert {p.name for p in (ctx.workdir / "inputs").iterdir()} == {
        n for i in ("sst_daily", *demo.MONTHLY_IDS) for n in download.series_files(i)}
    assert len(_banner(at)) == 3                                             # said in each of the three steps
    assert not [t for t in at.text_input if "Copernicus" in t.label]         # no credentials asked
    assert "downloaded" not in " ".join(s.value for s in at.success)       # it is generated, and said so
    assert at.session_state[own_data.TOUR_KEY]                              # with the guided example's hints


def test_step_1_offers_the_demo_also_where_the_download_is_unavailable():
    at = _app().run()
    _button(at, "Your own data").click().run()
    assert "The download is not available on this server" in " ".join(e.value for e in at.error)
    _button(at, step_site.DEMO_BUTTON).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert demo.is_demo(_ctx(at)) and _banner(at) and not at.error


def test_the_guided_example_points_to_the_demo_when_there_is_no_account_or_no_download():
    for available in (True, False):
        assert step_site.DEMO_BUTTON in own_data.tour_hint(("current", "todo", "todo"), download_available=available)
    done = own_data.tour_hint(("done", "done", "done"), demo=True)
    assert "synthetic" in done and done != own_data.tour_hint(("done", "done", "done"))


def test_step_2_of_the_demo_offers_the_test_series_only_and_says_synthetic():
    at = _demo_from_landing()
    radio = next(r for r in at.radio if r.label == "Where does the response series come from?")
    assert radio.options == [TEST_SERIES]
    assert len(_banner(at)) == 3                                             # steps 1, 2 and 3


def test_the_study_of_the_demo_says_the_environment_is_synthetic_and_declares_a_split_date():
    at = _generate(_demo_from_landing())
    assert not at.exception, [e.value for e in at.exception]
    folder = _ctx(at).workdir / step_response.STUDY_DIR
    raw = yaml.safe_load((folder / "study.yaml").read_text())
    spec = load_study(folder / "study.yaml")
    assert demo.STUDY_NOTE.format(seed=demo.DEMO_SEED) in spec.description and "known lag" in spec.description
    assert spec.responses[0].split_date == demo.SPLIT_DATE and spec.responses[0].split_date_basis == "external"
    assert raw["sites"][0]["name"] == demo.SITE["name"]
    assert json.loads((folder / "sst_daily.manifest.json").read_text())["synthetic"]["seed"] == demo.DEMO_SEED


def test_changing_the_choice_leaves_the_demo():
    at = _demo_from_landing()
    _button(at, "Change").click().run()
    _button(at, "Your own data").click().run()
    assert not demo.is_demo(_ctx(at)) and not _banner(at)


# --- the whole way, run for real -------------------------------------------------------------------------------------

def test_the_demo_runs_end_to_end_and_every_section_is_shown_and_said_synthetic():
    at = _generate(_demo_from_landing())
    next(b for b in at.button if b.label == "Run the analysis").click().run()
    _ctx(at).data["run"]["proc"].wait(timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    out = _ctx(at).workdir / "run"
    run = json.loads((out / "run.json").read_text())
    assert demo.run_seed(run) == demo.DEMO_SEED                              # the provenance of the result says synthetic
    assert all(m["synthetic"]["seed"] == demo.DEMO_SEED for m in run["variable_manifests"].values())
    shown = _shown(at)
    assert demo.RESULTS_BANNER.format(seed=demo.DEMO_SEED) in shown and "The known lag was FOUND" in shown
    assert known_truth.verify(out)["recovered"]
    section = next(r for r in at.radio if r.key == "s3_section")
    assert set(EXPECTED_SECTIONS) <= set(section.options)
    for name in section.options:                                             # every section draws
        section.set_value(name).run()
        assert not at.exception, (name, [e.value for e in at.exception])
        if name == "Data":
            assert data_panel.SYNTHETIC_NOTE in [w.value for w in at.warning]      # the provenance table is said synthetic
        section = next(r for r in at.radio if r.key == "s3_section")
    states = {s["id"]: s["status"] for s in json.loads((out / "analyses.json").read_text())["analyses"]}
    assert states["period_split"] == "runs" and states["forecast"] == "not_applicable"
    assert {panels.panel(i).SECTION for i, s in states.items() if s == "runs" and panels.panel(i)} | {"Data", "Marine heatwaves"} \
        >= set(EXPECTED_SECTIONS)


# --- nothing of a credential, nothing of Copernicus -------------------------------------------------------------------

def test_the_demo_module_reads_no_environment_and_no_network():
    source = (PKG / "demo.py").read_text()
    for forbidden in ("os.environ", "getenv", "copernicusmarine", "requests", "urllib", "Credentials(", "st.cache"):
        assert forbidden not in source, forbidden
