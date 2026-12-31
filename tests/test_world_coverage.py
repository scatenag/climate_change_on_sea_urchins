"""The world ocean (ADR-0026, which revises decision D1 of milestone M1): every variable of the catalogue has the
Mediterranean product first, unchanged, and a global Copernicus Marine product for every other point; one function
(`catalog.source_for`) chooses; the download takes the product chosen, converts its unit in the one named place and says in
the manifest which product it used.

The global entries are compared with what the public Copernicus catalogue said on 2026-12-25 (copernicusmarine 2.3.0,
`describe`, no credentials): frozen values, never read from the network here."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from climate_change_on_sea_urchins import catalog, download
from climate_change_on_sea_urchins.download import Coverage, Credentials, SiteError, fetch_series
from climate_change_on_sea_urchins.study_spec import SiteSpec
from test_download import FakeClient
from test_monthly_variable import FakeMonthlyClient

CREDS = Credentials("mario.rossi-user", "s3cr3t-pa55-w0rd")
CLOCK = lambda: dt.datetime(2026, 12, 25, 12, 0, tzinfo=dt.timezone.utc)
LIVORNO = (43.4278, 10.3956)
ATLANTIC = (38.5, -9.6)              # off Lisbon
PACIFIC = (36.6, -122.2)             # off Monterey
BLACK_SEA = (43.0, 31.0)             # inside the Mediterranean products' box, a sea they do not model
BISCAY = (44.0, -2.0)                # the same, on the Atlantic side
MARMARA = (40.7, 28.5)

# (product, dataset, variable, unit, depth, resolution) of the global product of each entry, as read on 2026-12-25
GLOBAL = {
    "sst_daily": ("SST_GLO_SST_L4_REP_OBSERVATIONS_010_011", "METOFFICE-GLO-SST-L4-REP-OBS-SST", "analysed_sst", "K", (None, None), "0.05°"),
    "temperature_monthly": ("GLOBAL_MULTIYEAR_PHY_001_030", "cmems_mod_glo_phy_my_0.083deg_P1M-m", "thetao", "degC", (0.0, 10.0), "1/12°"),
    "salinity_monthly": ("GLOBAL_MULTIYEAR_PHY_001_030", "cmems_mod_glo_phy_my_0.083deg_P1M-m", "so", "0.001", (0.0, 10.0), "1/12°"),
    "ph_monthly": ("GLOBAL_MULTIYEAR_BGC_001_029", "cmems_mod_glo_bgc_my_0.25deg_P1M-m", "ph", "1", (0.0, 10.0), "0.25°"),
    "o2_monthly": ("GLOBAL_MULTIYEAR_BGC_001_029", "cmems_mod_glo_bgc_my_0.25deg_P1M-m", "o2", "mmol m-3", (0.0, 10.0), "0.25°"),
    "co2_monthly": ("GLOBAL_MULTIYEAR_BGC_001_029", "cmems_mod_glo_bgc_my_0.25deg_P1M-m", "spco2", "Pa", (None, None), "0.25°"),
}
GLOBAL_ANFC = {
    "sst_daily": "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
    "temperature_monthly": "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1M-m",
    "salinity_monthly": "cmems_mod_glo_phy-so_anfc_0.083deg_P1M-m",
    "ph_monthly": "cmems_mod_glo_bgc-car_anfc_0.25deg_P1M-m",
    "o2_monthly": "cmems_mod_glo_bgc-bio_anfc_0.25deg_P1M-m",
    "co2_monthly": "cmems_mod_glo_bgc-co2_anfc_0.25deg_P1M-m",
}
MED_PRODUCT = {"sst_daily": "MEDSEA_MULTIYEAR_PHY_006_004", "temperature_monthly": "MEDSEA_MULTIYEAR_PHY_006_004",
               "salinity_monthly": "MEDSEA_MULTIYEAR_PHY_006_004", "ph_monthly": "MEDSEA_MULTIYEAR_BGC_006_008",
               "o2_monthly": "MEDSEA_MULTIYEAR_BGC_006_008", "co2_monthly": "MEDSEA_MULTIYEAR_BGC_006_008"}


# --- the catalogue ---------------------------------------------------------------------------------------------------

def test_every_variable_has_the_mediterranean_product_first_and_one_global_product_after_it():
    assert set(GLOBAL) == set(catalog.CATALOG)
    for catalog_id, (product, dataset, variable, unit, depth, resolution) in GLOBAL.items():
        med, *rest = catalog.sources(catalog.get(catalog_id))
        assert med is catalog.get(catalog_id) and med.product == MED_PRODUCT[catalog_id] and med.resolution.startswith("1/24°")
        [glo] = rest
        assert (glo.product, glo.dataset_multiyear, glo.variable, glo.unit_native, (glo.depth_min_m, glo.depth_max_m)) == \
            (product, dataset, variable, unit, depth)
        assert glo.resolution.startswith(resolution) and glo.dataset_analysis_forecast == GLOBAL_ANFC[catalog_id]
        assert (glo.id, glo.column, glo.cadence, glo.unit_analysis, glo.label) == (med.id, med.column, med.cadence, med.unit_analysis, med.label)
        assert glo.other_sources == () and glo.excludes == ()


def test_the_global_domains_are_the_ones_the_catalogue_declares():
    for catalog_id in GLOBAL:
        d = catalog.sources(catalog.get(catalog_id))[1].domain
        assert (d.lon_min, d.lon_max) == (-180.0, 180.0)                               # every longitude: the grids wrap
        assert (d.lat_min, d.lat_max) == ((-89.9749984741211, 89.9749984741211) if catalog_id == "sst_daily" else (-80.0, 90.0))


def test_the_kelvin_of_the_global_sst_is_converted_in_the_catalogue_and_the_co2_keeps_the_conversion_of_the_mediterranean_one():
    sst = catalog.sources(catalog.get("sst_daily"))[1]
    assert (sst.conversion.factor, sst.conversion.offset) == (1.0, -273.15) and "kelvin" in sst.conversion.name
    med_co2, glo_co2 = catalog.sources(catalog.get("co2_monthly"))
    assert glo_co2.conversion == med_co2.conversion and glo_co2.unit_analysis == "µatm"
    for catalog_id in ("temperature_monthly", "salinity_monthly", "ph_monthly", "o2_monthly"):
        assert catalog.sources(catalog.get(catalog_id))[1].conversion is None


# --- the one function that chooses ------------------------------------------------------------------------------------

@pytest.mark.parametrize("catalog_id", list(GLOBAL))
def test_a_mediterranean_site_keeps_exactly_the_entry_of_today(catalog_id):
    for lat, lon in (LIVORNO, (45.6, 13.7), (36.0, -4.0), (38.4, 26.9), (31.5, 34.0)):     # Livorno, Trieste, Alboran, Izmir, Gaza
        assert catalog.source_for(catalog.get(catalog_id), lat, lon) is catalog.get(catalog_id)


@pytest.mark.parametrize("catalog_id", list(GLOBAL))
@pytest.mark.parametrize("point", [ATLANTIC, PACIFIC, BLACK_SEA, BISCAY, MARMARA, (-33.9, 18.4), (60.0, 5.0), (-17.5, 178.9)])
def test_a_site_anywhere_else_takes_the_global_product(catalog_id, point):
    chosen = catalog.source_for(catalog.get(catalog_id), *point)
    assert chosen is not None and chosen.dataset_multiyear == GLOBAL[catalog_id][1]


def test_a_longitude_on_another_copy_of_the_world_is_the_same_point():
    sst = catalog.get("sst_daily")
    assert catalog.source_for(sst, 43.4278, 10.3956 + 360) is sst
    assert catalog.source_for(sst, 36.6, -122.2 + 360).dataset_multiyear == GLOBAL["sst_daily"][1]
    assert catalog.wrap_longitude(190.0) == -170.0 and catalog.wrap_longitude(-180.0) == -180.0 and catalog.wrap_longitude(180.0) == 180.0


def test_south_of_the_models_only_the_sst_has_a_product():
    assert catalog.source_for(catalog.get("sst_daily"), -85.0, 0.0).dataset_multiyear == GLOBAL["sst_daily"][1]
    for catalog_id in catalog.monthly_ids():
        assert catalog.source_for(catalog.get(catalog_id), -85.0, 0.0) is None


def test_west_of_the_biogeochemical_box_the_physics_stays_mediterranean_and_the_ph_is_global():
    assert catalog.source_for(catalog.get("salinity_monthly"), 36.0, -5.8) is catalog.get("salinity_monthly")
    assert catalog.source_for(catalog.get("ph_monthly"), 36.0, -5.8).dataset_multiyear == GLOBAL["ph_monthly"][1]


def test_covers_still_tells_the_box_of_the_entrys_own_product():
    assert catalog.covers(catalog.get("sst_daily"), *BLACK_SEA)             # inside the box, although excluded from it
    assert not catalog.covers(catalog.get("sst_daily"), *PACIFIC)


# --- the download ----------------------------------------------------------------------------------------------------

@dataclass
class SourceClient(FakeClient):
    """The test client recording the dataset each call asks for, serving `kelvin` in every sea cell when given."""
    kelvin: float | None = None
    datasets: list = field(default_factory=list)

    def coverage_of(self, variable):
        self.datasets.append(("coverage", variable.dataset_multiyear))
        return super().coverage_of(variable)

    def subset(self, variable, **kw):
        self.datasets.append(("subset", variable.dataset_multiyear, variable.variable, variable.depth_min_m, variable.depth_max_m))
        cube = super().subset(variable, **kw)
        if self.kelvin is not None:
            cube.values = np.where(np.isnan(cube.values), np.nan, self.kelvin)
        return cube


def _site(point, name="Somewhere"):
    return SiteSpec(id="s", lat=point[0], lon=point[1], name=name, bbox_delta=0.1)


def test_a_pacific_site_downloads_the_global_sst_converted_to_celsius_and_the_manifest_names_the_product():
    client = SourceClient(kelvin=288.65, coverage=Coverage(start=dt.date(1981, 10, 1), end=dt.date(2026, 6, 30), version="202003"))
    r = fetch_series(_site(PACIFIC, "Monterey"), catalog_id="sst_daily", start=dt.date(2024, 1, 1), end=dt.date(2024, 1, 10),
                     credentials=CREDS, client=client, now=CLOCK)
    assert r.series["Temperature"].tolist() == pytest.approx([15.5] * 10)
    assert {d[1] for d in client.datasets} == {GLOBAL["sst_daily"][1]}
    assert [d[2:] for d in client.datasets if d[0] == "subset"][0] == ("analysed_sst", None, None)      # no depth is requested
    m = r.manifest
    assert m["dataset"] == {"id": GLOBAL["sst_daily"][1], "version": "202003", "variable": "analysed_sst", "depth_m": [None, None]}
    assert m["product"] == {"id": GLOBAL["sst_daily"][0], "resolution": "0.05° (about 5.5 km)", "unit_native": "K", "first_day": "1981-10-01",
                            "kind": "satellite", "description": catalog.OSTIA_SST.description}
    assert m["conversion"] == {"name": catalog.KELVIN_TO_CELSIUS.name, "factor": 1.0, "offset": -273.15}


def test_a_livorno_download_asks_for_the_mediterranean_dataset_and_its_values_are_not_converted():
    client = SourceClient()
    r = fetch_series(_site(LIVORNO), catalog_id="sst_daily", start=dt.date(2024, 1, 1), end=dt.date(2024, 1, 3),
                     credentials=CREDS, client=client, now=CLOCK)
    assert {d[1] for d in client.datasets} == {"cmems_mod_med_phy-temp_my_4.2km_P1D-m"}
    assert r.series["Temperature"].tolist() == pytest.approx([10.5, 11.5, 12.5])        # the cube's own values (mean of two depths)
    assert r.manifest["conversion"] is None and r.manifest["product"]["id"] == "MEDSEA_MULTIYEAR_PHY_006_004"


@pytest.mark.parametrize("catalog_id", catalog.monthly_ids())
def test_a_monthly_variable_in_the_atlantic_comes_from_its_global_product(catalog_id):

    @dataclass
    class Monthly(FakeMonthlyClient):
        datasets: list = field(default_factory=list)

        def subset(self, variable, **kw):
            self.datasets.append(variable.dataset_multiyear)
            return super().subset(variable, **kw)
    client = Monthly(coverage=Coverage(start=dt.date(1993, 1, 1), end=dt.date(2026, 10, 1), version="202406"))
    r = fetch_series(_site(ATLANTIC), catalog_id=catalog_id, start=dt.date(2024, 1, 1), end=dt.date(2024, 3, 1),
                     credentials=CREDS, client=client, now=CLOCK)
    assert set(client.datasets) == {GLOBAL[catalog_id][1]}
    assert r.manifest["dataset"]["id"] == GLOBAL[catalog_id][1] and r.manifest["product"]["id"] == GLOBAL[catalog_id][0]
    assert r.manifest["product"]["first_day"] == "1993-01-01"
    factor = 1e6 / 101325 if catalog_id == "co2_monthly" else 1.0
    assert r.series[catalog.get(catalog_id).column].iloc[0] == pytest.approx((8.0 + 0.001) * factor)


def test_a_point_no_product_covers_is_refused_before_any_request_naming_every_product():
    client = SourceClient()
    with pytest.raises(SiteError, match=r"Ross Sea.*outside the domain of every product of 'ph_monthly'") as e:
        fetch_series(_site((-85.0, 170.0), "Ross Sea"), catalog_id="ph_monthly", start=dt.date(2024, 1, 1), end=dt.date(2024, 2, 1),
                     credentials=CREDS, client=client, now=CLOCK)
    assert "MEDSEA_MULTIYEAR_BGC_006_008" in str(e.value) and "GLOBAL_MULTIYEAR_BGC_001_029" in str(e.value)
    assert client.calls == [] and client.datasets == []


def test_a_land_cell_of_the_global_product_is_refused_with_the_nearest_sea_cell_named():
    client = SourceClient(sea=lambda lat, lon: lon < -122.4)
    with pytest.raises(SiteError, match="land in the product.*nearest sea cell"):
        fetch_series(_site(PACIFIC), catalog_id="sst_daily", start=dt.date(2024, 1, 1), end=dt.date(2024, 1, 3),
                     credentials=CREDS, client=client, now=CLOCK)
    assert {d[1] for d in client.datasets} == {GLOBAL["sst_daily"][1]}


def test_the_real_client_requests_no_depth_for_a_product_without_one():
    calls = []

    class Toolbox:
        def subset(self, **kw):
            calls.append(kw)
            raise RuntimeError("stop here")
    variable = catalog.source_for(catalog.get("sst_daily"), *PACIFIC)
    with pytest.raises(RuntimeError):
        download.CopernicusClient(toolbox=Toolbox(), xarray_module=object()).subset(
            variable, lat_min=36.5, lat_max=36.7, lon_min=-122.3, lon_max=-122.1, start=dt.date(2024, 1, 1), end=dt.date(2024, 1, 2),
            credentials=CREDS)
    assert calls[0]["dataset_id"] == GLOBAL["sst_daily"][1] and calls[0]["variables"] == ["analysed_sst"]
    assert calls[0]["minimum_depth"] is None and calls[0]["maximum_depth"] is None


def test_the_results_page_says_the_product_and_its_grid_of_each_series():
    from climate_change_on_sea_urchins.panels import data as data_panel
    m = {"catalog_id": "sst_daily", "dataset": {"id": GLOBAL["sst_daily"][1], "version": "202003", "variable": "analysed_sst", "depth_m": [None, None]},
         "product": {"id": GLOBAL["sst_daily"][0], "resolution": "0.05° (about 5.5 km)", "unit_native": "K", "first_day": "1981-10-01"},
         "period": {"obtained": {"start": "2020-01-01", "end": "2026-06-30"}}}
    [row] = data_panel.provenance({"download_manifest": m}).to_dict("records")
    assert (row["product"], row["resolution"], row["depth (m)"]) == (GLOBAL["sst_daily"][0], "0.05° (about 5.5 km)",
                                                                  data_panel.SURFACE_DEPTH)          # a product without a depth axis
    assert list(row)[:3] == ["series", "product", "resolution"]


# --- what each product is, the cells actually used, the seas excluded (the review of PR #103) ------------------------------

KIND = {"sst_daily": ("model", "satellite"), "temperature_monthly": ("model", "model"), "salinity_monthly": ("model", "model"),
        "ph_monthly": ("model", "model"), "o2_monthly": ("model", "model"), "co2_monthly": ("model", "model")}


@pytest.mark.parametrize("catalog_id", list(GLOBAL))
def test_every_product_says_whether_it_is_a_model_or_a_satellite_analysis_and_what_its_value_is(catalog_id):
    med, glo = catalog.sources(catalog.get(catalog_id))
    assert (med.kind, glo.kind) == KIND[catalog_id]
    assert all(s.description for s in (med, glo)) and med.description != glo.description


def test_the_satellite_sst_says_it_is_the_foundation_temperature_and_the_model_one_its_depth():
    med, glo = catalog.sources(catalog.get("sst_daily"))
    assert "foundation temperature" in glo.description and "no daily warming" in glo.description
    assert "0 to 5 m" in med.description and "reanalysis" in med.description
    for catalog_id in ("co2_monthly",):                 # a surface variable in both products: no depth to average
        assert all("surface" in s.description for s in catalog.sources(catalog.get(catalog_id)))


def test_the_manifest_says_what_the_product_is():
    client = SourceClient(kelvin=288.65, coverage=Coverage(start=dt.date(1981, 10, 1), end=dt.date(2026, 6, 30), version="202003"))
    r = fetch_series(_site(PACIFIC), catalog_id="sst_daily", start=dt.date(2024, 1, 1), end=dt.date(2024, 1, 3),
                     credentials=CREDS, client=client, now=CLOCK)
    glo = catalog.sources(catalog.get("sst_daily"))[1]
    assert (r.manifest["product"]["kind"], r.manifest["product"]["description"]) == ("satellite", glo.description)


def test_the_results_page_says_what_each_product_is():
    from climate_change_on_sea_urchins.panels import data as data_panel
    m = {"catalog_id": "sst_daily", "dataset": {"id": GLOBAL["sst_daily"][1], "variable": "analysed_sst", "depth_m": [None, None]},
         "product": {"id": GLOBAL["sst_daily"][0], "resolution": "0.05°", "kind": "satellite", "description": "the foundation temperature"},
         "period": {"obtained": {"start": "2020-01-01", "end": "2026-06-30"}}}
    [row] = data_panel.provenance({"download_manifest": m}).to_dict("records")
    assert (row["kind"], row["what the value is"]) == ("satellite", "the foundation temperature")


@dataclass
class GridClient(FakeMonthlyClient):
    """A 0.25° grid as the toolbox serves it: the cells whose centres (multiples of 0.25°) lie in the box, or, when none does,
    the one cell nearest to the box's south-west corner."""
    requests: list = field(default_factory=list)
    step: float = 0.25

    def subset(self, variable, *, lat_min, lat_max, lon_min, lon_max, **kw):
        self.requests.append((lat_min, lat_max, lon_min, lon_max))
        def centres(lo, hi):
            inside = [c / 4 for c in range(math.ceil(lo * 4 - 1e-9), math.floor(hi * 4 + 1e-9) + 1)]
            return inside or [round(lo * 4) / 4]
        lats, lons = centres(lat_min, lat_max), centres(lon_min, lon_max)
        return super().subset(variable, lat_min=lats[0], lat_max=lats[-1], lon_min=lons[0], lon_max=lons[-1], **kw)


OFF_GRID = SiteSpec(id="s", lat=36.62, lon=-122.13, name="Monterey", bbox_delta=0.1)      # 0.12° from the cell (36.5, -122.25)


def test_on_the_quarter_degree_grid_the_box_is_widened_to_hold_the_nearest_cell():
    client = GridClient(coverage=Coverage(start=dt.date(1993, 1, 1), end=dt.date(2026, 10, 1), version="202406"))
    r = fetch_series(OFF_GRID, catalog_id="ph_monthly", start=dt.date(2024, 1, 1), end=dt.date(2024, 2, 1), credentials=CREDS,
                     client=client, now=CLOCK)
    m = r.manifest
    assert m["box_half_width_deg"] == pytest.approx(0.125001) and "grid step" in m["box_reason"]
    cells = m["cells"]
    assert cells["outside_box"] == 0 and [(c["lat"], c["lon"]) for c in cells["used"]] == [(36.5, -122.25)]
    assert cells["used"][0]["km"] == pytest.approx(download._distance_km(36.62, -122.13, 36.5, -122.25), abs=0.05)
    assert client.requests[0] == pytest.approx((36.62 - 0.125001, 36.62 + 0.125001, -122.13 - 0.125001, -122.13 + 0.125001))


@pytest.mark.parametrize("catalog_id", list(GLOBAL))
def test_wherever_the_grid_is_finer_than_the_box_the_request_is_the_declared_box_exactly(catalog_id):
    entry = catalog.get(catalog_id)
    med, glo = catalog.sources(entry)
    for source, point in [(med, LIVORNO)] + ([(glo, PACIFIC)] if glo.grid_step_deg / 2 < 0.1 else []):
        site = _site(point)
        h, why = download.box_half_width(source, site)
        assert h is site.bbox_delta and why == "the declared half-width"
        client = SourceClient() if entry.cadence == "P1D" else Monthly()
        fetch_series(site, catalog_id=catalog_id, start=dt.date(2024, 1, 1), end=dt.date(2024, 2, 1), credentials=CREDS, client=client,
                     now=CLOCK)
        boxes = {c[1:5] for c in client.calls if c[0] == "subset"}
        assert boxes == {(site.lat - site.bbox_delta, site.lat + site.bbox_delta, site.lon - site.bbox_delta, site.lon + site.bbox_delta)}
    assert (med.grid_step_deg, glo.grid_step_deg) == (1 / 24, GLOBAL_STEP[catalog_id])


GLOBAL_STEP = {"sst_daily": 0.05, "temperature_monthly": 1 / 12, "salinity_monthly": 1 / 12, "ph_monthly": 0.25, "o2_monthly": 0.25,
               "co2_monthly": 0.25}


@dataclass
class Monthly(FakeMonthlyClient):
    """The monthly test client recording each request's box as test_download.FakeClient does."""
    def subset(self, variable, *, lat_min, lat_max, lon_min, lon_max, start, end, credentials, dataset_version=None):
        cube = super().subset(variable, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max, start=start, end=end,
                              credentials=credentials, dataset_version=dataset_version)
        self.calls[-1] = ("subset", lat_min, lat_max, lon_min, lon_max, start, end, dataset_version)
        return cube


def test_the_manifest_records_a_cell_outside_the_box_if_the_product_returns_one():
    cube = download.Cube(times=np.array(["2024-01-01"], dtype="datetime64[D]"), depths=np.array([1.0]), lats=np.array([36.5]),
                         lons=np.array([-122.25]), values=np.full((1, 1, 1, 1), 8.0))
    cells = download._cells(cube, SiteSpec(id="s", lat=36.62, lon=-122.18, name="M", bbox_delta=0.1), 0.1)
    assert cells["returned"] == 1 and cells["sea_with_data"] == 1 and cells["outside_box"] == 1
    [used] = cells["used"]
    assert (used["lat"], used["lon"]) == (36.5, -122.25) and cells["km"] == [used["km"], used["km"]]
    assert used["km"] == pytest.approx(download._distance_km(36.62, -122.18, 36.5, -122.25), abs=0.05)


def test_the_texts_of_the_results_say_the_grid_of_the_manifests_not_a_size_written_by_hand():
    from climate_change_on_sea_urchins import step_run
    from climate_change_on_sea_urchins.panels import data as data_panel
    run = {"download_manifest": {"catalog_id": "sst_daily", "product": {"resolution": "0.05° (about 5.5 km)"}, "box_half_width_deg": 0.1},
           "variable_manifests": {"ph_monthly": {"catalog_id": "ph_monthly", "product": {"resolution": "0.25° (about 28 km)"},
                                                 "box_half_width_deg": 0.125001}}}
    words = data_panel.grid_words(run)
    assert words == "sst_daily: cells of 0.05° (about 5.5 km), box ±0.100°; ph_monthly: cells of 0.25° (about 28 km), box ±0.125°"
    joined = " ".join(step_run.limits(run))
    assert words in joined and "about 4 km" not in joined and "about 4 km" not in " ".join(step_run.LIMITS)
    assert "not recorded" in data_panel.grid_words({"download_manifest": None})


# --- the copper speciation anywhere (ADR-0026, PROVISIONAL) ---------------------------------------------------------------

def _amplification(scale, monkeypatch):
    from climate_change_on_sea_urchins import cu_speciation
    monkeypatch.setattr(cu_speciation, "TA_REF_38", 2.60e-3 * scale)
    months = pd.date_range("2000-01-01", periods=48, freq="MS")
    d = pd.DataFrame({"Datetime": months, "pH": np.where(months < "2002-01-01", 8.10, 8.05), "Temperature": 20.0,
                      "Salinity": 38.0, "response": 10.0})
    _, summary = cu_speciation.decompose(d, pd.Timestamp("2002-01-01"), "response", "R")
    return summary["fCu_amplification_post_carbonate"]


def test_the_copper_correction_barely_depends_on_the_alkalinity(monkeypatch):
    middle = _amplification(1.0, monkeypatch)
    assert 1.05 < middle < 1.15
    for scale in (0.7, 1.3):                                                  # ±30% of the Mediterranean ratio
        assert abs(_amplification(scale, monkeypatch) - middle) * 100 < 0.5   # in points of the free-copper factor
        assert abs(_amplification(scale, monkeypatch) - middle) * 100 < 0.2   # what the note says for these conditions


def test_over_the_range_of_the_carbonate_constants_the_alkalinity_moves_the_factor_by_under_half_a_point():
    from climate_change_on_sea_urchins import cu_speciation as cu
    worst = 0.0
    for t in np.linspace(*cu.LUEKER_TEMPERATURE_C, 6):
        for sal in np.linspace(*cu.LUEKER_SALINITY, 6):
            for ph in (7.8, 8.0, 8.2):
                a = [cu.carbonate_ion(ph, t, sal, TA=cu.TA_REF_38 * sal / 38 * f) / cu.carbonate_ion(ph - 0.05, t, sal, TA=cu.TA_REF_38 * sal / 38 * f)
                     for f in (0.7, 1.0, 1.3)]
                worst = max(worst, abs(a[0] - a[1]) * 100, abs(a[2] - a[1]) * 100)
    assert worst < 0.5


def test_the_copper_note_says_the_alkalinity_and_the_organic_copper_in_the_registry_and_the_panel_not_at_step_one():
    from climate_change_on_sea_urchins import analyses, step_site
    from climate_change_on_sea_urchins.panels import cu_speciation as cu_panel
    from climate_change_on_sea_urchins import cu_speciation
    note = analyses.CU_ALKALINITY_NOTE
    assert f"({cu_speciation.TA_REF_38 * 1e6:.0f} µmol/kg at 38)" in note                    # the constant the code uses
    assert "Mediterranean ratio (2600 µmol/kg at 38)" in note and "±30% alkalinity" in note and "organic matter" in note
    assert note in next(a.note for a in analyses.ANALYSES if a.id == "cu_speciation")
    assert not [n for n in step_site.assumption_notes(*PACIFIC) if note in n]     # said with the results, in the copper panel
    s = {"first_month": "2000-01", "last_month": "2003-12", "n_pre": 24, "n_post": 24, "share_reported": True, "split_date": "2002-01-01",
         "split_date_basis": "external"}
    assert note in cu_panel.limits_text(s)


def test_at_livorno_the_cells_used_are_all_inside_the_box():
    r = fetch_series(_site(LIVORNO), catalog_id="sst_daily", start=dt.date(2024, 1, 1), end=dt.date(2024, 1, 2), credentials=CREDS,
                     client=SourceClient(), now=CLOCK)
    cells = r.manifest["cells"]
    assert cells["outside_box"] == 0 and len(cells["used"]) == cells["sea_with_data"] > 1
    assert max(c["km"] for c in cells["used"]) <= 0.1 * 111 * 1.5 and cells["km"][1] == max(c["km"] for c in cells["used"])


def test_the_mouth_of_the_gironde_is_in_the_bay_of_biscay_not_in_the_mediterranean_product():
    for catalog_id in GLOBAL:
        assert catalog.source_for(catalog.get(catalog_id), 45.3, -0.8).dataset_multiyear == GLOBAL[catalog_id][1]
    assert catalog.source_for(catalog.get("sst_daily"), 42.5, 3.2) is catalog.get("sst_daily")      # the Gulf of Lion stays


# --- the public catalogue is described once per dataset -------------------------------------------------------------------

def test_the_real_client_describes_a_dataset_once_for_all_its_variables():
    import types
    described = []
    ms = lambda d: dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp() * 1000

    class Toolbox:
        def describe(self, dataset_id, disable_progress_bar=True):
            described.append(dataset_id)
            ns = types.SimpleNamespace
            return ns(products=[ns(datasets=[ns(versions=[ns(label="202406", parts=[ns(services=[ns(
                service_name="arco-time-series", variables=[ns(short_name=v, coordinates=[
                    ns(coordinate_id="time", minimum_value=ms("1993-01-01"), maximum_value=ms("2026-10-01"))]) for v in ("ph", "o2", "spco2")])])])])])])
    client = download.CopernicusClient(toolbox=Toolbox(), xarray_module=object())
    for catalog_id in ("ph_monthly", "o2_monthly", "co2_monthly"):
        assert client.coverage_of(catalog.source_for(catalog.get(catalog_id), *PACIFIC)).start == dt.date(1993, 1, 1)
    assert described == [GLOBAL["ph_monthly"][1]]
