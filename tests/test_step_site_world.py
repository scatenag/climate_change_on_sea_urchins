"""Step 1 on the world ocean (ADR-0026): the map shows the world with the Mediterranean products' box and the seas it excludes,
the page says for the chosen point which product each variable comes from (grid spacing, first day), the baseline is checked
against the first day of that point's temperature product, a monthly product that starts after the baseline is said, and the
study written for the point records the dataset it came from. Run as tests/test_step_site.py runs (streamlit.testing, the test
client, no network, no credentials)."""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field

import pytest

from climate_change_on_sea_urchins import catalog, step_response, step_site
from climate_change_on_sea_urchins.download import Coverage
from test_step_site import (RecordingClient, _by_label, _children, _ctx, _errors, _fill, _isolated, _open, _submit,  # noqa: F401
                            _text, fake_map)

OSTIA = "METOFFICE-GLO-SST-L4-REP-OBS-SST"
MED_SST = "cmems_mod_med_phy-temp_my_4.2km_P1D-m"
COVERAGES = {OSTIA: Coverage(start=dt.date(1981, 10, 1), end=dt.date(2026, 6, 30), version="202003"),
             MED_SST: Coverage(start=dt.date(2003, 1, 1), end=dt.date(2026, 9, 30), version="202511")}
MONTHLY_GLOBAL = Coverage(start=dt.date(1993, 1, 1), end=dt.date(2026, 10, 1), version="202406")
MONTHLY_MED = Coverage(start=dt.date(1999, 1, 1), end=dt.date(2026, 8, 1), version="202511")


@dataclass
class ByDataset(RecordingClient):
    """The recording client whose coverage depends on the dataset asked for, recording the datasets of every call."""
    datasets: list = field(default_factory=list)

    def coverage_of(self, variable):
        self.datasets.append(("coverage", variable.dataset_multiyear))
        if variable.dataset_multiyear in COVERAGES:
            return COVERAGES[variable.dataset_multiyear]
        return MONTHLY_MED if "_med_" in variable.dataset_multiyear else MONTHLY_GLOBAL

    def subset(self, variable, **kw):
        self.datasets.append(("subset", variable.dataset_multiyear))
        return super().subset(variable, **kw)


@pytest.fixture
def world(monkeypatch):
    c = ByDataset(coverage=COVERAGES[MED_SST])
    monkeypatch.setattr(step_site, "make_client", lambda: c)
    return c


def _coverage_of(entry):
    return ByDataset().coverage_of(entry)


# --- the sentences of a point -------------------------------------------------------------------------------------------

def test_at_livorno_every_variable_says_its_mediterranean_product_its_grid_and_its_first_day():
    lines = step_site.source_lines(43.4278, 10.3956, _coverage_of, 1991)
    assert len(lines) == 1 + len(catalog.monthly_ids())
    assert all("Mediterranean product MEDSEA_MULTIYEAR_" in l and "1/24°" in l for l in lines)
    assert "from 2003-01-01" in lines[0] and "depth 0 to 5 m" in lines[0]
    assert all("from 1999-01-01" in l and "starts after the first year of the baseline (1991)" in l for l in lines[1:])


def test_in_the_pacific_every_variable_says_its_global_product_and_the_monthly_ones_that_start_after_the_baseline():
    lines = step_site.source_lines(36.6, -122.2, _coverage_of, 1991)
    assert lines[0].startswith("Sea surface temperature, daily: global product SST_GLO_SST_L4_REP_OBSERVATIONS_010_011")
    assert "0.05°" in lines[0] and "its surface value" in lines[0] and "from 1981-10-01" in lines[0] and "baseline" not in lines[0]
    monthly = dict(zip(catalog.monthly_ids(), lines[1:]))
    assert "GLOBAL_MULTIYEAR_PHY_001_030" in monthly["temperature_monthly"] and "1/12°" in monthly["salinity_monthly"]
    assert "GLOBAL_MULTIYEAR_BGC_001_029" in monthly["ph_monthly"] and "0.25°" in monthly["o2_monthly"]
    assert "its surface value" in monthly["co2_monthly"] and "depth 0 to 10 m" in monthly["ph_monthly"]
    assert all("before 1993-01 will have no value" in l for l in monthly.values())
    assert not any("baseline" in l for l in step_site.source_lines(36.6, -122.2, _coverage_of, 1995))      # a baseline after 1993: nothing to say


def test_south_of_the_models_the_monthly_variables_say_no_product_covers_the_point():
    lines = step_site.source_lines(-85.0, 170.0, _coverage_of)
    assert "global product" in lines[0] and all("no product covers this point" in l for l in lines[1:])


def test_a_first_day_that_cannot_be_read_is_said_not_hidden():
    def down(entry):
        raise RuntimeError("no network")
    assert all("first day not read (RuntimeError: no network)" in l for l in step_site.source_lines(36.6, -122.2, down, 1991))


def test_what_the_analyses_assume_is_said_where_it_does_not_hold():
    assert step_site.assumption_notes(43.4278, 10.3956) == []
    [med] = step_site.assumption_notes(36.6, -122.2)
    assert "outside the Mediterranean" in med and "Copper speciation" in med
    notes = step_site.assumption_notes(-33.9, 18.4)
    assert len(notes) == 2 and "southern hemisphere" in notes[1] and "northern hemisphere" in notes[1]


# --- the page --------------------------------------------------------------------------------------------------------

def test_the_map_shows_the_world_the_mediterranean_box_the_seas_it_excludes_and_the_limit_of_the_models(world, fake_map):
    _open()
    fig = fake_map.calls[-1]["fig"]
    assert fig.location == [25.0, 10.0] and fig.options["zoom"] == 2
    rectangles = [c for c in _children(fig) if type(c).__name__ == "Rectangle"]
    d = catalog.get("sst_daily").domain
    assert [r.locations for r in rectangles] == [[[d.lat_min, d.lon_min], [d.lat_max, d.lon_max]]] + \
        [[[x.lat_min, x.lon_min], [x.lat_max, x.lon_max]] for x in catalog.MED_EXCLUDES]
    [line] = [c for c in _children(fig) if type(c).__name__ == "PolyLine"]
    assert line.locations == [[-80.0, -180.0], [-80.0, 180.0]]


def test_a_click_on_another_copy_of_the_world_gives_the_longitude_in_180():
    assert step_site.clicked_coordinates({"last_clicked": {"lat": 36.6, "lng": 237.8}}) == ("36.6000", "-122.2000")


def test_a_pacific_point_shows_its_products_and_its_baseline_is_checked_on_the_global_sst(world):
    at = _fill(_open(), lat="36.6", lon="-122.2", start=1991, end=2020).run()
    text = _text(at)
    assert "SST_GLO_SST_L4_REP_OBSERVATIONS_010_011" in text and "1981-10-01" in text and "outside the Mediterranean" in text
    _submit(at)
    assert not at.exception and not _errors(at), _errors(at)
    assert {d for kind, d in world.datasets if kind == "subset"} == {OSTIA}
    done = _ctx(at).data["step1"]
    assert done["dataset"] == OSTIA and done["product"]["id"] == "SST_GLO_SST_L4_REP_OBSERVATIONS_010_011"
    assert OSTIA in _text(at) and "0.05°" in _text(at)
    manifest = json.loads((_ctx(at).workdir / "inputs" / "sst_daily.manifest.json").read_text())
    assert manifest["dataset"]["id"] == OSTIA and manifest["product"]["first_day"] == "1981-10-01"


def test_the_same_baseline_at_livorno_is_checked_on_the_mediterranean_sst(world):
    at = _submit(_fill(_open(), start=1991, end=2020))                            # the Mediterranean product (here) from 2003
    assert "before the first year the product covers in full (2003)" in _text(at)
    assert not [d for kind, d in world.datasets if kind == "subset"]


def test_the_study_of_the_point_records_the_dataset_of_each_series():
    step1 = {"baseline": (1991, 2020), "site": {"id": "site", "name": "M", "lat": 36.6, "lon": -122.2, "bbox_delta": 0.1},
             "dataset": OSTIA, "variables": {"ph_monthly": {"dataset": "cmems_mod_glo_bgc_my_0.25deg_P1M-m"}}}
    assert step_response.study_dict(step1, {"id": "r"})["environment"] == [
        {"catalog_id": "sst_daily", "dataset": OSTIA}, {"catalog_id": "ph_monthly", "dataset": "cmems_mod_glo_bgc_my_0.25deg_P1M-m"}]
