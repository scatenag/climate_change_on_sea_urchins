"""The variable catalogue (M1.1): which environmental variables the tool knows how to download,
declared as data.

Each entry says where a variable comes from (provider, dataset, variable name, depth range,
cadence), what unit it arrives in, what unit the analyses use, and the conversion between them,
named and written in one place (the CO2 in Pascal was an error of exactly this kind: the unit was
declared nowhere, 2026-09-10). A study refers to an entry by id (`environment: [{catalog_id: ...}]`
in format 2); it never carries dataset names of its own.

The catalogue holds names, units and numbers only: no field is executable and none is a path
(validated models, extra fields refused). It holds the daily SST and the five monthly variables (M1.8), each with the
Mediterranean product and a global one (ADR-0026).

Domain. Each entry's own fields describe its regional product, the Mediterranean one (decision D1 of the milestone,
unchanged for every Mediterranean site); `other_sources` lists, in order, the products for the points outside it: one
global product per variable (ADR-0026, which revises D1). `covers()` tells whether a point is inside a product's bounding
box; `source_for()` is the one function that chooses the product of a point: the first whose box holds the point and whose
`excludes` (the seas inside the box that the product does not model) do not. Whether the nearest grid cell is sea is
checked when the data are downloaded (M1.2), not here: no land/sea mask is read without credentials.
"""
from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CatalogError(Exception):
    """An id that is not in the catalogue."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Conversion(_Strict):
    """A named, constant conversion from the native unit to the analysis unit: value * factor + offset."""
    name: str
    factor: float
    offset: float = 0.0


class Domain(_Strict):
    """Bounding box of the product, in degrees."""
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


class Source(_Strict):
    """Another product a variable can come from, for the points outside the entry's own domain (ADR-0026). The fields have the
    meaning of the entry's fields of the same name."""
    product: str
    dataset_multiyear: str
    dataset_analysis_forecast: str | None = None
    variable: str
    unit_native: str
    conversion: Conversion | None = None
    depth_min_m: float | None
    depth_max_m: float | None
    depth_axis: bool = True
    resolution: str
    grid_step_deg: float
    kind: Literal["model", "satellite"]
    description: str
    domain: Domain
    excludes: tuple[Domain, ...] = ()


SOURCE_FIELDS = tuple(Source.model_fields)


class CatalogVariable(_Strict):
    id: str
    label: str
    column: str = Field(..., description="The name of the value's column in the series file, and of the variable in the dataset.")
    provider: Literal["copernicus_marine"]
    variable: str = Field(..., description="Variable name inside the dataset (e.g. thetao).")
    cadence: Literal["P1D", "P1M"]
    unit_native: str
    unit_analysis: str
    conversion: Conversion | None = Field(
        default=None, description="From unit_native to unit_analysis; absent when they are the same.")
    depth_min_m: float | None = Field(..., description="None (with depth_max_m) when the product has no depth axis: no depth is requested.")
    depth_max_m: float | None
    depth_axis: bool = Field(default=True, description="False when the product has no depth coordinate: its value is at the surface "
                             "whatever depth range is requested. Shown to the user only; the download sends depth_min_m and "
                             "depth_max_m as they are.")
    product: str = Field(..., description="The Copernicus Marine product the datasets belong to.")
    resolution: str = Field(..., description="The grid spacing, as shown to the user.")
    grid_step_deg: float = Field(..., description="The grid spacing in degrees: the box around a site is at least half of it wide "
                                                 "on each side, so that it holds a cell centre (ADR-0026).")
    kind: Literal["model", "satellite"] = Field(..., description="A model's reanalysis or hindcast, or an analysis of satellite data.")
    description: str = Field(..., description="What the value is, in words, as shown to the user.")
    dataset_multiyear: str = Field(..., description="The reprocessed product, the series' backbone.")
    dataset_analysis_forecast: str | None = Field(
        default=None, description="The product that follows the multiyear one in time, if any.")
    domain: Domain
    excludes: tuple[Domain, ...] = Field(default=(), description="Boxes inside the domain that the product does not cover.")
    other_sources: tuple[Source, ...] = Field(default=(), description="The products for the points outside this one, in order.")

# ── the products for the rest of the world (ADR-0026) ─────────────────────────────────────────────────────────────────────
# Every value below was read from the public Copernicus Marine catalogue on 2026-12-25 with copernicusmarine 2.3.0
# (`copernicusmarine.describe`, no credentials): ids, variable, unit, depth levels, grid spacing, latitude and longitude range.
# The time coverage is never written here: it is read from the same catalogue when it is needed (download.Coverage).

# The seas inside the Mediterranean products' bounding box that those products do not model; Copernicus serves them with other
# regional products (Black Sea, Iberia-Biscay-Ireland). A point there takes the global product. PROVISIONAL (ADR-0026): boxes
# drawn wide on the side of the global product (the head of the Gulf of Saros, east of 26.7 E, falls in the first).
MED_EXCLUDES = (
    Domain(lat_min=40.0, lat_max=46.0, lon_min=26.7, lon_max=36.3),      # Sea of Marmara and Black Sea
    Domain(lat_min=42.0, lat_max=46.0, lon_min=-6.0, lon_max=0.0),       # Bay of Biscay (to the Gironde, 0.8 W)
)
# The global grids cover every longitude (the last column, 179.92 or 179.75 E, is next to the first, 180 W): the box is written
# -180 to 180. The models stop at 80 S (their first row), the OSTIA analysis at 89.975 S and N.
GLOBAL_MODEL_DOMAIN = Domain(lat_min=-80.0, lat_max=90.0, lon_min=-180.0, lon_max=180.0)
OSTIA_DOMAIN = Domain(lat_min=-89.9749984741211, lat_max=89.9749984741211, lon_min=-180.0, lon_max=180.0)
KELVIN_TO_CELSIUS = Conversion(name="analysed_sst from kelvin (K) to degrees Celsius (°C = K - 273.15)", factor=1.0, offset=-273.15)
PA_TO_UATM = Conversion(name="spco2 from pascal (Pa) to µatm (1 atm = 101325 Pa)", factor=1e6 / 101325)

# Daily SST: the OSTIA reprocessed analysis (Met Office), a satellite L4 product, 0.05 degrees. Its variable is the foundation
# temperature (free of the daily warming of the surface), in kelvin; it has no depth axis. The near-real-time OSTIA follows it.
OSTIA_SST = Source(
    product="SST_GLO_SST_L4_REP_OBSERVATIONS_010_011", dataset_multiyear="METOFFICE-GLO-SST-L4-REP-OBS-SST",
    dataset_analysis_forecast="METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2", variable="analysed_sst", unit_native="K",
    conversion=KELVIN_TO_CELSIUS, depth_min_m=None, depth_max_m=None, depth_axis=False, resolution="0.05° (about 5.5 km)", grid_step_deg=0.05, domain=OSTIA_DOMAIN,
    kind="satellite", description="satellite analysis (Met Office OSTIA, gaps filled): the foundation temperature, the "
                                  "temperature under the surface layer, with no daily warming; no depth")
# Monthly physics: the global ocean reanalysis (GLORYS12), 1/12 degree; the 0-10 m levels are 0.49 to 9.57 m (8 levels).
GLOBAL_PHY_MONTHLY = dict(product="GLOBAL_MULTIYEAR_PHY_001_030", dataset_multiyear="cmems_mod_glo_phy_my_0.083deg_P1M-m",
                          depth_min_m=0.0, depth_max_m=10.0, resolution="1/12° (about 9 km)", grid_step_deg=1 / 12, domain=GLOBAL_MODEL_DOMAIN,
                          kind="model", description="model reanalysis (GLORYS12): the mean of the model's levels from 0 to 10 m")
# Monthly biogeochemistry: the global hindcast (PISCES), 0.25 degree; the 0-10 m levels are 0.51 to 9.82 m (8 levels).
GLOBAL_BGC_MONTHLY = dict(product="GLOBAL_MULTIYEAR_BGC_001_029", dataset_multiyear="cmems_mod_glo_bgc_my_0.25deg_P1M-m",
                          depth_min_m=0.0, depth_max_m=10.0, resolution="0.25° (about 28 km)", grid_step_deg=0.25, domain=GLOBAL_MODEL_DOMAIN,
                          kind="model", description="biogeochemical model hindcast (PISCES): the mean of the model's levels "
                                                    "from 0 to 10 m")
MED_PHY = dict(product="MEDSEA_MULTIYEAR_PHY_006_004", resolution="1/24° (about 4.2 km)", grid_step_deg=1 / 24, excludes=MED_EXCLUDES, kind="model",
               description="Mediterranean model reanalysis: the mean of the model's levels from 0 to 10 m")
MED_BGC = dict(product="MEDSEA_MULTIYEAR_BGC_006_008", resolution="1/24° (about 4.2 km)", grid_step_deg=1 / 24, excludes=MED_EXCLUDES, kind="model",
               description="Mediterranean biogeochemical model reanalysis: the mean of the model's levels from 0 to 10 m")
SURFACE = "a surface value: the product has no depth"



CATALOG: dict[str, CatalogVariable] = {
    entry.id: entry for entry in [
        CatalogVariable(
            id="sst_daily",
            label="Sea surface temperature, daily",
            column="Temperature",
            provider="copernicus_marine",
            variable="thetao",
            cadence="P1D",
            unit_native="degC",
            unit_analysis="degC",
            depth_min_m=0.0,
            depth_max_m=5.0,
            dataset_multiyear="cmems_mod_med_phy-temp_my_4.2km_P1D-m",
            # The analysis-forecast temperature as version 202611 names it (read in the Copernicus catalogue on 2026-11-29), the
            # fallback of scripts/fetch_copernicus_daily.py. The identifiers without the "p" exist only in version 202511, which
            # Copernicus retires on 2027-01-12.
            dataset_analysis_forecast="cmems_mod_med_phy-temp_anfc_4.2km_P1D-m",
            # Latitude and longitude range of the multiyear product, read from the Copernicus
            # catalogue on 2026-10-08 (the analysis-forecast product extends further west).
            domain=Domain(lat_min=30.1875, lat_max=45.97916793823242,
                          lon_min=-6.0, lon_max=36.29166793823242),
            **{**MED_PHY, "description": "Mediterranean model reanalysis: the mean of the model's levels from 0 to 5 m"},
            other_sources=(OSTIA_SST,),
        ),
        # The monthly variables are the ones scripts/fetch_copernicus.py downloads for Livorno: the mean over the sea cells
        # of the box and over depth 0-10 m of the multiyear product (tests/test_monthly_variable.py keeps them equal).
        # The temperature of 0-10 m is a variable of its own, next to the daily SST (0-5 m) the heatwaves are computed
        # from (ADR-0022): another column, never a stand-in for it.
        CatalogVariable(
            id="temperature_monthly",
            label="Sea water temperature 0-10 m, monthly",
            column="Temperature_0_10m",
            provider="copernicus_marine",
            variable="thetao",
            cadence="P1M",
            unit_native="degC",
            unit_analysis="degC",
            depth_min_m=0.0,
            depth_max_m=10.0,
            dataset_multiyear="cmems_mod_med_phy-temp_my_4.2km_P1M-m",
            dataset_analysis_forecast="cmems_mod_med_phy-temp_anfc_4.2km_P1M-m",
            # The physics product's domain, read from the Copernicus catalogue for this dataset, 2026-11-28.
            domain=Domain(lat_min=30.1875, lat_max=45.97916793823242,
                          lon_min=-6.0, lon_max=36.29166793823242),
            **MED_PHY,
            other_sources=(Source(**GLOBAL_PHY_MONTHLY, variable="thetao", unit_native="degC", dataset_analysis_forecast="cmems_mod_glo_phy-thetao_anfc_0.083deg_P1M-m"),),
        ),
        CatalogVariable(
            id="ph_monthly",
            label="pH (total scale), monthly",
            column="pH",
            provider="copernicus_marine",
            variable="ph",
            cadence="P1M",
            unit_native="1",
            unit_analysis="1",
            depth_min_m=0.0,
            depth_max_m=10.0,
            dataset_multiyear="cmems_mod_med_bgc-car_my_4.2km_P1M-m",
            dataset_analysis_forecast="cmems_mod_med_bgc-car_anfc_4.2km_P1M-m",
            # The biogeochemical product's own box, read from the Copernicus catalogue on 2026-11-20: it starts east of the
            # physics product's (lon -5.54 against -6.0).
            domain=Domain(lat_min=30.1875, lat_max=45.97916793823242,
                          lon_min=-5.541666507720947, lon_max=36.29166793823242),
            **MED_BGC,
            other_sources=(Source(**GLOBAL_BGC_MONTHLY, variable="ph", unit_native="1", dataset_analysis_forecast="cmems_mod_glo_bgc-car_anfc_0.25deg_P1M-m"),),
        ),
        CatalogVariable(
            id="salinity_monthly",
            label="Salinity, monthly",
            column="Salinity",
            provider="copernicus_marine",
            variable="so",
            cadence="P1M",
            unit_native="0.001",
            unit_analysis="0.001",
            depth_min_m=0.0,
            depth_max_m=10.0,
            dataset_multiyear="cmems_mod_med_phy-sal_my_4.2km_P1M-m",
            dataset_analysis_forecast="cmems_mod_med_phy-sal_anfc_4.2km_P1M-m",
            # The physics product's box, the same as the temperature's (read from the Copernicus catalogue on 2026-11-20).
            domain=Domain(lat_min=30.1875, lat_max=45.97916793823242,
                          lon_min=-6.0, lon_max=36.29166793823242),
            **MED_PHY,
            other_sources=(Source(**GLOBAL_PHY_MONTHLY, variable="so", unit_native="0.001", dataset_analysis_forecast="cmems_mod_glo_phy-so_anfc_0.083deg_P1M-m"),),
        ),
        CatalogVariable(
            id="o2_monthly",
            label="Dissolved oxygen, monthly",
            column="O2",
            provider="copernicus_marine",
            variable="o2",
            cadence="P1M",
            unit_native="mmol m-3",
            unit_analysis="mmol m-3",
            depth_min_m=0.0,
            depth_max_m=10.0,
            dataset_multiyear="cmems_mod_med_bgc-bio_my_4.2km_P1M-m",
            dataset_analysis_forecast="cmems_mod_med_bgc-bio_anfc_4.2km_P1M-m",
            # The biogeochemical product's box, the same as the pH's (read from the Copernicus catalogue on 2026-11-20).
            domain=Domain(lat_min=30.1875, lat_max=45.97916793823242,
                          lon_min=-5.541666507720947, lon_max=36.29166793823242),
            **MED_BGC,
            other_sources=(Source(**GLOBAL_BGC_MONTHLY, variable="o2", unit_native="mmol m-3", dataset_analysis_forecast="cmems_mod_glo_bgc-bio_anfc_0.25deg_P1M-m"),),
        ),
        CatalogVariable(
            id="co2_monthly",
            label="Surface CO2 partial pressure, monthly",
            column="CO2",
            provider="copernicus_marine",
            variable="spco2",
            cadence="P1M",
            # The product delivers the partial pressure in pascal (the CF standard name it carries is the one the CF conventions
            # associate with pascal); the analyses use microatmospheres. config.CO2_PA_TO_UATM is the same constant (a test keeps them equal).
            unit_native="Pa",
            unit_analysis="µatm",
            conversion=PA_TO_UATM,
            # A surface variable: the product has no depth coordinate, and scripts/fetch_copernicus.py asks for depth 0-10 m all the same.
            depth_min_m=0.0,
            depth_max_m=10.0,
            depth_axis=False,
            dataset_multiyear="cmems_mod_med_bgc-co2_my_4.2km_P1M-m",
            dataset_analysis_forecast="cmems_mod_med_bgc-co2_anfc_4.2km_P1M-m",
            domain=Domain(lat_min=30.1875, lat_max=45.97916793823242,
                          lon_min=-5.541666507720947, lon_max=36.29166793823242),
            **{**MED_BGC, "description": f"Mediterranean biogeochemical model reanalysis: {SURFACE}"},
            other_sources=(Source(**{**GLOBAL_BGC_MONTHLY, "depth_min_m": None, "depth_max_m": None, "depth_axis": False,
                                     "description": f"biogeochemical model hindcast (PISCES): {SURFACE}"}, variable="spco2", unit_native="Pa", conversion=PA_TO_UATM, dataset_analysis_forecast="cmems_mod_glo_bgc-co2_anfc_0.25deg_P1M-m"),),
        ),
    ]
}


def known_ids() -> list[str]:
    return sorted(CATALOG)


def monthly_ids() -> list[str]:
    """The ids of the monthly variables, in the catalogue's order."""
    return [i for i, v in CATALOG.items() if v.cadence == "P1M"]


def get(catalog_id: str) -> CatalogVariable:
    try:
        return CATALOG[catalog_id]
    except KeyError:
        raise CatalogError(
            f"{catalog_id!r} is not in the variable catalogue; known ids: {', '.join(known_ids())}"
        ) from None


def covers(variable: CatalogVariable, lat: float, lon: float) -> bool:
    """Whether the point lies inside the product's bounding box."""
    d = variable.domain
    return d.lat_min <= lat <= d.lat_max and d.lon_min <= lon <= d.lon_max


def wrap_longitude(lon: float) -> float:
    """The longitude in -180 to 180 (a point clicked on a copy of the world, or written 0 to 360)."""
    return lon if -180.0 <= lon <= 180.0 else (lon + 180.0) % 360.0 - 180.0


def sources(variable: CatalogVariable) -> list[CatalogVariable]:
    """The products of the entry in order, each as an entry: the entry itself (its own product), then one entry for each of
    `other_sources`, with that product's fields and no other sources."""
    return [variable] + [variable.model_copy(update={**{f: getattr(s, f) for f in SOURCE_FIELDS}, "other_sources": ()})
                         for s in variable.other_sources]


def _excluded(variable: CatalogVariable, lat: float, lon: float) -> bool:
    return any(d.lat_min <= lat <= d.lat_max and d.lon_min <= lon <= d.lon_max for d in variable.excludes)


def source_for(variable: CatalogVariable, lat: float, lon: float) -> CatalogVariable | None:
    """The product a point takes (ADR-0026), as an entry (the entry itself when its own product covers the point): the first of
    `sources()` whose box holds the point outside its `excludes`; None when none does. Whether the grid cell is sea is not known
    here: the download checks it and names the nearest sea cell."""
    lon = wrap_longitude(lon)
    for candidate in sources(variable):
        if covers(candidate, lat, lon) and not _excluded(candidate, lat, lon):
            return candidate
    return None
