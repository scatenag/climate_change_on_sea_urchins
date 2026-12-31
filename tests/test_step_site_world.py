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
from test_step_site import (TwoKindClient, _by_label, _choose_variables, _children, _ctx, _errors, _fill, _isolated, _open, _submit,  # noqa: F401
                            _text, fake_map)

OSTIA = "METOFFICE-GLO-SST-L4-REP-OBS-SST"
MED_SST = "cmems_mod_med_phy-temp_my_4.2km_P1D-m"
COVERAGES = {OSTIA: Coverage(start=dt.date(1981, 10, 1), end=dt.date(2026, 6, 30), version="202003"),
             MED_SST: Coverage(start=dt.date(2003, 1, 1), end=dt.date(2026, 9, 30), version="202511")}
MONTHLY_GLOBAL = Coverage(start=dt.date(1993, 1, 1), end=dt.date(2026, 10, 1), version="202406")
MONTHLY_MED = Coverage(start=dt.date(1999, 1, 1), end=dt.date(2026, 8, 1), version="202511")


@dataclass
class ByDataset(TwoKindClient):
    """The recording client (daily and monthly) whose coverage depends on the dataset asked for, recording the datasets of every
    call."""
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

def test_at_livorno_every_variable_says_its_mediterranean_product_its_grid_and_its_period():
    lines = step_site.source_lines(43.4278, 10.3956, _coverage_of, 1991)
    assert len(lines) == 1 + len(catalog.monthly_ids())
    assert all("Mediterranean product MEDSEA_MULTIYEAR_" in l and "1/24°" in l for l in lines)
    assert "2003-01-01 to 2026-09-30" in lines[0] and "levels from 0 to 5 m" in lines[0] and "model reanalysis" in lines[0]
    assert all("1999-01-01 to 2026-08-01" in l and "starts after the first year of the baseline (1991)" in l for l in lines[1:])


def test_in_the_pacific_every_variable_says_its_global_product_and_the_monthly_ones_that_start_after_the_baseline():
    lines = step_site.source_lines(36.6, -122.2, _coverage_of, 1991)
    assert lines[0].startswith("Sea surface temperature, daily: global product SST_GLO_SST_L4_REP_OBSERVATIONS_010_011")
    assert "0.05°" in lines[0] and "foundation temperature" in lines[0] and "no depth" in lines[0]
    assert "1981-10-01 to 2026-06-30" in lines[0] and "baseline" not in lines[0]
    monthly = dict(zip(catalog.monthly_ids(), lines[1:]))
    assert "GLOBAL_MULTIYEAR_PHY_001_030" in monthly["temperature_monthly"] and "1/12°" in monthly["salinity_monthly"]
    assert "GLOBAL_MULTIYEAR_BGC_001_029" in monthly["ph_monthly"] and "0.25°" in monthly["o2_monthly"]
    assert "a surface value" in monthly["co2_monthly"] and "levels from 0 to 10 m" in monthly["ph_monthly"]
    assert all("before 1993-01 will have no value" in l for l in monthly.values())
    assert not any("baseline" in l for l in step_site.source_lines(36.6, -122.2, _coverage_of, 1995))      # a baseline after 1993: nothing to say


def test_south_of_the_models_the_monthly_variables_say_no_product_covers_the_point():
    lines = step_site.source_lines(-85.0, 170.0, _coverage_of)
    assert "global product" in lines[0] and all("no product covers this point" in l for l in lines[1:])


def test_a_first_day_that_cannot_be_read_is_said_not_hidden():
    def down(entry):
        raise RuntimeError("no network")
    assert all("not read (RuntimeError: no network)" in l for l in step_site.source_lines(36.6, -122.2, down, 1991))


def test_what_the_analyses_assume_is_said_where_it_does_not_hold():
    assert step_site.assumption_notes(43.4278, 10.3956) == []
    assert step_site.assumption_notes(36.6, -122.2) == []                  # the copper's alkalinity: in its panel, not at step 1
    [south] = step_site.assumption_notes(-33.9, 18.4)
    assert "southern hemisphere" in south and "July to June" in south


# --- the page --------------------------------------------------------------------------------------------------------

def test_the_map_shows_the_world_the_mediterranean_box_the_seas_it_excludes_and_the_limit_of_the_models(world, fake_map):
    _open()
    fig = fake_map.calls[-1]["fig"]
    assert fig.location == list(step_site.DEFAULT_SEA) and fig.options["zoom"] == step_site.REGION_ZOOM   # a sea, not the world (UX review E6)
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
    assert "SST_GLO_SST_L4_REP_OBSERVATIONS_010_011" in text and "1981-10-01" in text and "global" in text
    assert "alkalinity" not in text                                     # the copper's assumption is said in its panel only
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


# --- the review of PR #103 -------------------------------------------------------------------------------------------

GLO_BGC = "cmems_mod_glo_bgc_my_0.25deg_P1M-m"
MED_PH = "cmems_mod_med_bgc-car_my_4.2km_P1M-m"
PH_LABEL = "pH (total scale), monthly"


def test_a_monthly_variable_of_a_pacific_site_is_read_and_started_on_its_global_product(world):
    at = _submit(_choose_variables(_fill(_open(), lat="36.6", lon="-122.2", start=1991, end=2020), PH_LABEL))
    assert not at.exception and not _errors(at), _errors(at)
    coverage_read = {d for kind, d in world.datasets if kind == "coverage"}
    assert GLO_BGC in coverage_read and MED_PH not in coverage_read
    assert {d for kind, d in world.datasets if kind == "subset"} == {OSTIA, GLO_BGC}
    done = _ctx(at).data["step1"]["variables"]["ph_monthly"]
    assert done["dataset"] == GLO_BGC and done["start"] == "1993-01-01"
    assert "starts in 1993-01" in done["note"] and any("starts in 1993-01" in e.value for e in at.info)


def _table(at):
    [table] = [t.value for t in at.table if "Source" in t.value.columns]           # a table that wraps its text (UX review)
    return table


def test_the_sources_of_a_point_are_a_table_in_words_with_the_period_and_the_ids_in_an_expander(world):
    at = _fill(_open(), lat="36.6", lon="-122.2", start=1991, end=2020).run()
    table = _table(at)
    sst, ph = catalog.get("sst_daily").label, catalog.get("ph_monthly").label
    assert list(table.index) == [catalog.get(i).label for i in ["sst_daily", *catalog.monthly_ids()]]
    assert table.loc[sst, "Source"] == "global satellite 0.05°" and table.loc[ph, "Source"] == "global model 0.25°"
    assert table.loc[sst, "Period"] == "1981-10-01 to 2026-06-30" and table.loc[ph, "Period"] == "1993-01-01 to 2026-10-01"
    assert "1993-01" in table.loc[ph, "Note"]
    assert "near-real-time continuation" in _text(at) and "is not used" in _text(at)
    [details] = [e for e in at.expander if "Products" in e.label]
    inside = " ".join(m.value for m in details.markdown)
    assert OSTIA in inside and "foundation temperature" in inside and GLO_BGC in inside


def test_at_livorno_the_table_says_the_mediterranean_model(world):
    at = _fill(_open()).run()
    assert set(_table(at)["Source"]) == {"Mediterranean model 1/24°"}


def test_the_map_is_centred_on_the_point_when_there_is_one(world, fake_map):
    at = _fill(_open(), lat="36.6", lon="-122.2").run()
    fig = fake_map.calls[-1]["fig"]
    assert fig.location == [36.6, -122.2] and fig.options["zoom"] >= 8


def test_the_page_says_the_cells_actually_used_and_the_box_widened_on_a_coarser_grid(world):
    from test_world_coverage import GridClient
    world.monthly = GridClient(coverage=Coverage(start=dt.date(1993, 1, 1), end=dt.date(2026, 10, 1), version="202406"))
    at = _submit(_choose_variables(_fill(_open(), lat="36.62", lon="-122.13", start=1991, end=2020), PH_LABEL))
    assert not at.exception and not _errors(at), _errors(at)
    message = next(e.value for e in at.success if PH_LABEL in e.value)
    assert "lat 36.500, lon -122.250" in message and "km from the site" in message and "outside the box" not in message
    assert "box of ±0.125°" in message and "grid step" in message
    sst = next(e.value for e in at.success if "sea-surface temperature" in e.value)
    assert "box of" not in sst                                                          # OSTIA keeps the declared box
    assert "widened to half its grid step" in _text(at)


def test_the_help_of_the_variables_says_the_co2_has_no_depth_in_either_product(world):
    box = next(m for m in _open().multiselect if m.label == step_site.VARIABLES_LABEL)
    assert "CO2 has no depth in either product" in box.help


def _baseline(at):
    return tuple(next(n for n in at.number_input if n.label == f"Baseline: {w} year").value for w in ("first", "last"))


def test_the_proposed_baseline_follows_the_point_until_the_user_changes_it(world):
    at = _open()
    assert _baseline(at) == (2003, 2025)                                                 # no point: the Mediterranean product
    _by_label(at, "Latitude (degrees north)").set_value("36.6")
    _by_label(at, "Longitude (degrees east)").set_value("-122.2")
    assert _baseline(at.run()) == (1991, 2020)                                          # the OSTIA analysis covers 1991-2020
    _by_label(at, "Longitude (degrees east)").set_value("10.3956")
    _by_label(at, "Latitude (degrees north)").set_value("43.4278")
    assert _baseline(at.run()) == (2003, 2025)
    next(n for n in at.number_input if n.label == "Baseline: first year").set_value(2005)
    _by_label(at, "Longitude (degrees east)").set_value("-122.2")
    _by_label(at, "Latitude (degrees north)").set_value("36.6")
    assert _baseline(at.run()) == (2005, 2025)                                          # a year the user chose stays


def test_a_session_describes_each_dataset_of_the_catalogue_once(monkeypatch):
    import types
    from climate_change_on_sea_urchins import download
    described = []
    ms = lambda d: dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp() * 1000

    class Toolbox:
        def describe(self, dataset_id, disable_progress_bar=True):
            described.append(dataset_id)
            ns = types.SimpleNamespace
            return ns(products=[ns(datasets=[ns(versions=[ns(label="202406", parts=[ns(services=[ns(
                service_name="arco-time-series", variables=[ns(short_name=v, coordinates=[
                    ns(coordinate_id="time", minimum_value=ms("1993-01-01"), maximum_value=ms("2026-10-01"))])
                    for v in ("thetao", "so", "ph", "o2", "spco2", "analysed_sst")])])])])])])
    monkeypatch.setattr(step_site, "make_client", lambda: download.CopernicusClient(toolbox=Toolbox(), xarray_module=object()))
    at = _fill(_open(), lat="36.6", lon="-122.2", start=1995, end=2020).run()
    at.run()
    assert not at.exception
    assert sorted(described) == sorted(set(described)) and GLO_BGC in described and OSTIA in described


def test_in_the_southern_hemisphere_the_analyses_by_heatwave_year_are_named():
    from climate_change_on_sea_urchins import analyses
    by_id = {a.id: a for a in analyses.ANALYSES}
    for analysis_id in ("mhw_lag_annual", "mhw_annual_changepoint"):
        assert "heatwave year" in by_id[analysis_id].note and "from July" in by_id[analysis_id].note
    season = by_id["mhw_lag_extra"].note
    assert "averaged over" in season and "Dec–Feb" in season and "hemisphere" not in season
    [south] = step_site.assumption_notes(-33.9, 18.4)
    assert all(f"“{by_id[i].label}”" in south for i in ("mhw_lag_annual", "mhw_annual_changepoint", "regime_shift"))
    assert f"“{by_id['mhw_lag_extra'].label}”" not in south          # its seasons are named by their months: nothing to warn
    assert step_site.assumption_notes(36.6, -122.2) == []                  # the copper's alkalinity: in its panel, not at step 1
