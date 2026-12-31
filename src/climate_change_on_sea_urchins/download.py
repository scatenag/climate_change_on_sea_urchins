"""Download of the daily SST for a site, from the variable catalogue (M1.2).

What is downloaded, and where the series ends, come from the catalogue (catalog.py) and from the
Copernicus catalogue's coverage of the product, never from a date written in the code (the daily SST
stopped at a hand-written end date twice, issue #45). The user's credentials are arguments of the calls
that need them: they are never read from the environment, never written to a file, never part of an
error message, and `copernicusmarine login` (which writes them to `~/.copernicusmarine`) is never used
(docs/roadmap/MILESTONE-M1.md, section 3).

The logic here works on a `Cube` (a numpy block of values) obtained from a `client`. The real client,
`CopernicusClient`, is a thin adapter to the Copernicus toolbox, imported only when used; tests and the
CI provide their own client, because the CI has neither copernicusmarine nor xarray.

The product comes from `catalog.source_for`: the Mediterranean one for a Mediterranean site, the global one elsewhere
(ADR-0026); the manifest names the one used (`dataset`, and `product` with its resolution). A site that cannot work is
refused with the reason, before any multi-day download: outside the domain of every product of the variable; a land cell (the
nearest sea cell is named: the site is never moved for the user, provisional, ADR-0026); a point inside the product's bounding
box but in no sea the product covers. A day without data stays missing: no interpolation (a missing day makes
the month missing, decision of 2026-10-03; the dataset builder applies it, M1.4).

The update job keeps its own script (scripts/fetch_copernicus_daily.py) until it moves to ccsu-run-study
(M1.9); a test keeps the two readings of the product's coverage equal.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from . import catalog
from .catalog import CatalogVariable

PROBE_DELTA_DEG = 1.0     # half-width of the box used to tell a land cell from a point outside the product
SERIES_CSV = "sst_daily.csv"
MANIFEST_JSON = "sst_daily.manifest.json"


def series_files(catalog_id: str) -> tuple[str, str]:
    """The names of the series file and of its manifest: the catalogue id (the SST's are the ones above)."""
    return f"{catalog_id}.csv", f"{catalog_id}.manifest.json"
MAX_LISTED_MISSING_DAYS = 200


class DownloadError(Exception):
    """A download that cannot be completed. The message never contains the credentials."""


class SiteError(DownloadError):
    """The site cannot be served by the product."""


@dataclass(frozen=True)
class Credentials:
    username: str | None
    password: str | None

    def __repr__(self) -> str:      # never shown, not even by a log line that prints the object
        return "Credentials(username=***, password=***)"

    __str__ = __repr__


@dataclass(frozen=True)
class Coverage:
    """The time range of the dataset version the toolbox downloads, as the Copernicus catalogue declares
    it, and the coverage of the dataset's other versions (recorded, never merged into this one)."""
    start: dt.date
    end: dt.date
    version: str | None = None
    other_versions: dict = field(default_factory=dict)


@dataclass
class Cube:
    """Values of one variable on a block: (time, depth, latitude, longitude); NaN where there is no sea
    or no value."""
    times: np.ndarray
    depths: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    values: np.ndarray
    dataset_version: str | None = None
    units: str | None = None                  # as the downloaded file declares them
    standard_name: str | None = None


class Client(Protocol):
    def coverage_of(self, variable: CatalogVariable) -> Coverage: ...

    def subset(self, variable: CatalogVariable, *, lat_min: float, lat_max: float, lon_min: float,
               lon_max: float, start: dt.date, end: dt.date, credentials: Credentials,
               dataset_version: str | None = None) -> Cube: ...


@dataclass
class Result:
    series: pd.DataFrame
    manifest: dict


# ── credentials and errors ────────────────────────────────────────────────────────────────────────

def _check_credentials(c: Credentials) -> None:
    ok = all(isinstance(v, str) and v.strip() for v in (c.username, c.password))
    if not ok:
        raise DownloadError(
            "Both the Copernicus username and password are required; they are not read from the "
            "environment or from any file.")


MIN_MASKABLE_LENGTH = 4
WITHHELD = "[message withheld: it may contain the credentials]"


def _mask(text: str, c: Credentials) -> str:
    """The message with the credentials replaced by ***: the longest first (one may contain the other), each also in
    its quoted (`repr`, JSON) and URL-encoded forms. A credential too short to be replaced without mangling the text
    (a one-character password would turn every word into asterisks) withholds the whole message."""
    import json
    from urllib.parse import quote, quote_plus
    secrets = sorted({s for s in (c.username, c.password) if isinstance(s, str) and s}, key=len, reverse=True)
    if any(len(s) < MIN_MASKABLE_LENGTH for s in secrets):
        return WITHHELD
    forms = set()
    for s in secrets:
        forms.update({s, repr(s)[1:-1], json.dumps(s)[1:-1], quote(s, safe=""), quote_plus(s)})
    for form in sorted(forms, key=len, reverse=True):
        if form:
            text = text.replace(form, "***")
    return text


def _call(func: Callable, c: Credentials, what: str):
    """Run a client call; any failure becomes a DownloadError with the credentials masked. The error is
    raised outside the `except` block so no chained exception can carry the original message."""
    message = None
    try:
        return func()
    except DownloadError:
        raise
    except Exception as e:
        message = f"{type(e).__name__}: {e}"
    raise DownloadError(f"{what} failed: {_mask(message, c)}")


# ── the product's coverage ────────────────────────────────────────────────────────────────────────

def _ms_to_date(ms: float) -> dt.date:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date()


def _version_coverage(version, variable: str):
    """(start, end) in ms of `variable` in one dataset version: the stretch every service of it covers
    (latest start, earliest end); None if the version does not list it."""
    starts, ends = [], []
    for part in version.parts:
        for service in part.services:
            for var in service.variables:
                if var.short_name != variable:
                    continue
                for coord in var.coordinates:
                    if coord.coordinate_id == "time":
                        if coord.minimum_value is not None:
                            starts.append(coord.minimum_value)
                        if coord.maximum_value is not None:
                            ends.append(coord.maximum_value)
                        values = getattr(coord, "values", None)         # a monthly product lists its months instead
                        if values and coord.minimum_value is None and coord.maximum_value is None:
                            starts.append(min(values))
                            ends.append(max(values))
    return (max(starts), min(ends)) if starts and ends else None


def coverage_from_description(description, variable: str) -> Coverage:
    """Coverage of `variable` from a copernicusmarine.describe() result, for the dataset version that
    `subset()` downloads: the toolbox takes the first version of the dataset's list unless one is forced
    (it is, below, with the label read here). A merge over versions would let an old version that ended
    earlier cut the series without warning. The other versions are returned as `other_versions`."""
    chosen, others = None, {}
    for product in description.products:
        for dataset in product.datasets:
            for position, version in enumerate(dataset.versions):
                span = _version_coverage(version, variable)
                if span is None:
                    continue
                if position == 0:
                    chosen = (getattr(version, "label", None), span)
                else:
                    others[getattr(version, "label", str(position))] = {
                        "start": _ms_to_date(span[0]).isoformat(), "end": _ms_to_date(span[1]).isoformat()}
    if chosen is None:
        raise DownloadError(f"the Copernicus catalogue reports no time coverage for {variable!r} "
                            "in the version that would be downloaded")
    label, (lo, hi) = chosen
    return Coverage(start=_ms_to_date(lo), end=_ms_to_date(hi), version=label, other_versions=others)


# ── the site ─────────────────────────────────────────────────────────────────────────────────────

def _sea_cells(cube: Cube) -> np.ndarray:
    """Boolean (lat, lon): the cell has a value at some time and depth of the cube."""
    return np.isfinite(cube.values).any(axis=(0, 1))


def _distance_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def box_half_width(variable, site) -> tuple[float, str]:
    """The half-width of the box around the site, in degrees, and why (PROVISIONAL, ADR-0026): the declared one, or half the
    product's grid step (plus 1e-6) when that is larger, so that the box always holds a cell centre. Without it a box of 0.1° on
    a 0.25° grid holds none for about a third of the sites, and the toolbox then takes the cell nearest the box's south-west
    corner. Every Mediterranean product, OSTIA and the global physics keep the declared box."""
    half_step = variable.grid_step_deg / 2 + 1e-6
    if half_step <= site.bbox_delta:
        return site.bbox_delta, "the declared half-width"
    return half_step, (f"half the product's grid step ({variable.resolution}) plus 1e-6, wider than the declared {site.bbox_delta:g}°, "
                       "so that the box holds a cell centre")


def _site_problem(probe: Cube, site, variable: CatalogVariable, half_width: float) -> str | None:
    """None when the probe shows sea inside the site's own box (so an empty first day was a gap in the
    data, not land); otherwise the reason the site cannot be served."""
    sea = _sea_cells(probe)
    la, lo = np.meshgrid(probe.lats, probe.lons, indexing="ij")
    in_box = (np.abs(la - site.lat) <= half_width + 1e-9) & (np.abs(lo - site.lon) <= half_width + 1e-9)
    if (sea & in_box).any():
        return None
    where = f"{site.name!r} (lat {site.lat}, lon {site.lon})"
    if sea.any():
        d = np.array([[_distance_km(site.lat, site.lon, float(a), float(b)) for b in probe.lons] for a in probe.lats])
        d = np.where(sea, d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        return (f"site {where}: the grid cells around it are land in the product ({variable.id}); the nearest sea "
                f"cell is at lat {probe.lats[i]:.3f}, lon {probe.lons[j]:.3f}, about {d[i, j]:.0f} km away. "
                "Move the site to the sea, or to that cell.")
    km = PROBE_DELTA_DEG * 111
    return (f"site {where}: no sea cell of the product ({variable.id}) within about {km:.0f} km. The point is "
            "inland, or in a sea the product does not cover although it lies inside the bounding box of its "
            "domain; the product's land/sea mask cannot tell the two apart (both are non-sea cells), so this "
            "check does not choose.")


# ── the download ─────────────────────────────────────────────────────────────────────────────────

def _factors(variable) -> tuple[float, float]:
    """(factor, offset) of the catalogue's conversion of the entry; (1, 0) without one."""
    c = variable.conversion
    return (1.0, 0.0) if c is None else (c.factor, c.offset)


def _converted(values: np.ndarray, factor: float, offset: float) -> np.ndarray:
    """The catalogue's conversion, applied here and in no other place: value * factor + offset (without a conversion the values
    are returned as they are)."""
    if factor != 1.0:
        values = values * factor
    return values + offset if offset else values


def _daily_series(cube: Cube, start: dt.date, end: dt.date, factor: float = 1.0, offset: float = 0.0) -> pd.Series:
    """Spatial mean per depth, then the mean over depth (as scripts/fetch_copernicus_daily.py does), then the catalogue's
    conversion; a day without any value is NaN, never filled."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN slices are the missing days
        per_depth = np.nanmean(cube.values, axis=(2, 3))
        daily = _converted(np.nanmean(per_depth, axis=1), factor, offset)
    s = pd.Series(daily, index=pd.DatetimeIndex(cube.times.astype("datetime64[ns]")))
    return s.reindex(pd.date_range(start, end, freq="D"))


def _package_version() -> str:
    try:
        return metadata.version("climate_change_on_sea_urchins")
    except metadata.PackageNotFoundError:
        return "unknown"


def outside_message(variable: CatalogVariable) -> str:
    """The domains of every product of the variable, for the message that refuses a point none of them covers."""
    return "; ".join(f"{s.product}: lat {s.domain.lat_min:.2f} to {s.domain.lat_max:.2f}, lon {s.domain.lon_min:.2f} to "
                     f"{s.domain.lon_max:.2f}" for s in catalog.sources(variable))


def _open_product(site, variable: CatalogVariable, *, start, end, credentials: Credentials, client: Client, unit: str):
    """What both kinds of download check before the long request: the credentials, the product of the site
    (`catalog.source_for`), the start and the end against the product's coverage, and one first step (a day or a month) to
    refuse a site that cannot work. Returns the entry of the product used, the coverage, the last date obtained, the version,
    the box and its half-width with the reason (`box_half_width`)."""
    _check_credentials(credentials)
    chosen = catalog.source_for(variable, site.lat, site.lon)
    if chosen is None:
        raise SiteError(f"site {site.name!r} (lat {site.lat}, lon {site.lon}) is outside the domain of every product of "
                        f"{variable.id!r} ({outside_message(variable)}).")
    variable = chosen
    coverage = _call(lambda: client.coverage_of(variable), credentials, "reading the product's coverage")
    if start < coverage.start:
        raise DownloadError(f"the period starts on {start}, before the product's first {unit} {coverage.start}.")
    if start > coverage.end:
        raise DownloadError(f"the period starts on {start}, after the product's last {unit} {coverage.end}.")
    obtained_end = coverage.end if end is None else min(end, coverage.end)
    if obtained_end < start:
        raise DownloadError(f"the period ends on {end}, before it starts on {start}.")

    h, why = box_half_width(variable, site)
    box = dict(lat_min=site.lat - h, lat_max=site.lat + h, lon_min=site.lon - h, lon_max=site.lon + h)
    # One step first: a site that cannot work is refused before a multi-year download.
    ver = coverage.version
    first = _call(lambda: client.subset(variable, start=start, end=start, credentials=credentials,
                                        dataset_version=ver, **box),
                  credentials, f"downloading the first {unit}")
    if not _sea_cells(first).any():
        wide = dict(lat_min=site.lat - PROBE_DELTA_DEG, lat_max=site.lat + PROBE_DELTA_DEG,
                    lon_min=site.lon - PROBE_DELTA_DEG, lon_max=site.lon + PROBE_DELTA_DEG)
        probe = _call(lambda: client.subset(variable, start=start, end=start, credentials=credentials,
                                            dataset_version=ver, **wide),
                      credentials, "probing the surroundings of the site")
        problem = _site_problem(probe, site, variable, h)
        if problem:
            raise SiteError(problem)
    return variable, coverage, obtained_end, ver, box, (h, why)


def _manifest_head(variable, site, coverage, start, end, obtained_end, versions) -> dict:
    return {
        "catalog_id": variable.id,
        "dataset": {"id": variable.dataset_multiyear, "version": coverage.version,
                    "variable": variable.variable, "depth_m": [variable.depth_min_m, variable.depth_max_m]},
        "product": {"id": variable.product, "resolution": variable.resolution, "unit_native": variable.unit_native,
                    "first_day": coverage.start.isoformat(), "kind": variable.kind, "description": variable.description},
        "site": {"id": site.id, "name": site.name, "lat": site.lat, "lon": site.lon, "bbox_delta": site.bbox_delta},
        "period": {
            "requested": {"start": start.isoformat(), "end": end.isoformat() if end else None},
            "obtained": {"start": start.isoformat(), "end": obtained_end.isoformat()},
            "product_coverage": {"start": coverage.start.isoformat(), "end": coverage.end.isoformat(),
                                 "version": coverage.version},
            "other_versions_coverage": coverage.other_versions,
        },
    }


def fetch_daily_sst(site, *, start: dt.date, end: dt.date | None = None, credentials: Credentials,
                    client: Client, catalog_id: str = "sst_daily",
                    now: Callable[[], dt.datetime] | None = None) -> Result:
    """Download and reduce the daily SST of `site`. `end` None means up to the product's last day; an
    `end` beyond it is cut there, and both are recorded in the manifest."""
    now = now or (lambda: dt.datetime.now(dt.timezone.utc))
    variable = catalog.get(catalog_id)
    variable, coverage, obtained_end, ver, box, (h, why) = _open_product(site, variable, start=start, end=end, credentials=credentials,
                                                               client=client, unit="day")
    cube = _call(lambda: client.subset(variable, start=start, end=obtained_end, credentials=credentials,
                                       dataset_version=ver, **box),
                 credentials, "downloading the series")
    series = _daily_series(cube, start, obtained_end, *_factors(variable))
    missing = [x.date().isoformat() for x in series.index[series.isna()]]
    versions = {"climate_change_on_sea_urchins": _package_version()}
    versions.update(getattr(client, "versions", lambda: {})())

    manifest = {"format": 1, "kind": "daily_sst", **_manifest_head(variable, site, coverage, start, end, obtained_end, versions),
                "conversion": _conversion_record(variable),
                "box_half_width_deg": h, "box_reason": why,
                "cells": _cells(cube, site, h),
                "n_days": int(len(series)),
                "missing_days": {"count": len(missing), "days": missing[:MAX_LISTED_MISSING_DAYS],
                                 "truncated": len(missing) > MAX_LISTED_MISSING_DAYS},
                "downloaded_at": now().isoformat(),
                "versions": versions}
    df = pd.DataFrame({"Datetime": series.index, variable.column: series.to_numpy(float)})
    return Result(series=df, manifest=manifest)


def _cells(cube: Cube, site, half_width: float) -> dict:
    """The grid cells of the cube as the manifest records them: how many the product returned, how many are sea with data, and
    those (latitude, longitude, distance from the site in km), with the count outside the box of `half_width` (none is expected:
    the box holds a cell centre of the grid, `box_half_width`; a cell outside would be the toolbox's nearest-cell fallback)."""
    sea = _sea_cells(cube)
    used = [{"lat": float(cube.lats[i]), "lon": float(cube.lons[j]),
             "km": round(_distance_km(site.lat, site.lon, float(cube.lats[i]), float(cube.lons[j])), 1)}
            for i, j in zip(*np.nonzero(sea))]
    outside = sum(abs(c["lat"] - site.lat) > half_width + 1e-9 or abs(c["lon"] - site.lon) > half_width + 1e-9 for c in used)
    km = [c["km"] for c in used]
    return {"returned": int(sea.size), "sea_with_data": len(used), "outside_box": int(outside), "used": used,
            "km": [min(km), max(km)] if km else None}


def _conversion_record(variable) -> dict | None:
    """The conversion as the manifest records it (the offset only when there is one)."""
    return None if variable.conversion is None else variable.conversion.model_dump(exclude_defaults=True)


def _monthly_series(cube: Cube, start: dt.date, end: dt.date, factor: float, offset: float = 0.0) -> pd.Series:
    """Spatial mean per depth, then the mean over depth, for each month; a month without any value is NaN, never filled; the
    catalogue's conversion is applied here, once."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_depth = np.nanmean(cube.values, axis=(2, 3))
        monthly = _converted(np.nanmean(per_depth, axis=1), factor, offset)
    index = pd.DatetimeIndex(cube.times.astype("datetime64[M]").astype("datetime64[ns]"))
    if index.duplicated().any():
        raise DownloadError(f"the product returned more than one time in {index[index.duplicated()][0]:%Y-%m}: it is not a monthly series")
    return pd.Series(monthly, index=index).reindex(pd.date_range(start, end, freq="MS"))


def fetch_monthly(site, *, catalog_id: str, start: dt.date, end: dt.date | None = None, credentials: Credentials,
                  client: Client, now: Callable[[], dt.datetime] | None = None) -> Result:
    """Download and reduce a monthly variable of the catalogue for `site`: one value per month (the mean over the sea cells
    of the box and over depth), from the month of `start` to the product's last month or `end`. A month without a value stays
    missing. The request is recorded as given; the months obtained start on the first of the month."""
    now = now or (lambda: dt.datetime.now(dt.timezone.utc))
    variable = catalog.get(catalog_id)
    if variable.cadence != "P1M":
        raise DownloadError(f"{catalog_id!r} is not a monthly variable")
    first = start.replace(day=1)
    last = None if end is None else end.replace(day=1)
    variable, coverage, obtained_end, ver, box, (h, why) = _open_product(site, variable, start=first, end=last, credentials=credentials,
                                                               client=client, unit="month")
    cube = _call(lambda: client.subset(variable, start=first, end=obtained_end, credentials=credentials,
                                       dataset_version=ver, **box),
                 credentials, "downloading the series")
    series = _monthly_series(cube, first, obtained_end, *_factors(variable))
    missing = [x.strftime("%Y-%m") for x in series.index[series.isna()]]
    versions = {"climate_change_on_sea_urchins": _package_version()}
    versions.update(getattr(client, "versions", lambda: {})())
    head = _manifest_head(variable, site, coverage, first, end, obtained_end, versions)
    head["period"]["requested"]["start"] = start.isoformat()
    manifest = {"format": 1, "kind": "monthly_variable", **head,
                "conversion": _conversion_record(variable),
                "box_half_width_deg": h, "box_reason": why,
                "cells": _cells(cube, site, h),
                "n_months": int(len(series)),
                "missing_months": {"count": len(missing), "months": missing[:MAX_LISTED_MISSING_DAYS],
                                   "truncated": len(missing) > MAX_LISTED_MISSING_DAYS},
                "downloaded_at": now().isoformat(),
                "versions": versions}
    return Result(series=pd.DataFrame({"Datetime": series.index, variable.column: series.to_numpy(float)}), manifest=manifest)


def fetch_series(site, *, catalog_id: str, start: dt.date, end: dt.date | None = None, credentials: Credentials,
                 client: Client, now: Callable[[], dt.datetime] | None = None) -> Result:
    """The download of a catalogue variable, by its cadence."""
    if catalog.get(catalog_id).cadence == "P1D":
        return fetch_daily_sst(site, start=start, end=end, credentials=credentials, client=client, catalog_id=catalog_id, now=now)
    return fetch_monthly(site, catalog_id=catalog_id, start=start, end=end, credentials=credentials, client=client, now=now)


def write_result(result: Result, out_dir: str | Path) -> dict[str, Path]:
    """Write the series and its manifest (with the series' hash) into `out_dir`: nothing else. The files are named after the
    catalogue id (the SST's are sst_daily.csv and sst_daily.manifest.json)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_name, manifest_name = series_files(result.manifest["catalog_id"])
    csv = out / csv_name
    result.series.to_csv(csv, index=False)
    manifest = json.loads(json.dumps(result.manifest))
    manifest["files"] = {csv_name: {"sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                                    "rows": int(len(result.series))}}
    path = out / manifest_name
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {"csv": csv, "manifest": path}


# ── the real client ──────────────────────────────────────────────────────────────────────────────

class CopernicusClient:
    """Adapter to the Copernicus Marine toolbox. The credentials go to `subset()` as arguments: with
    them given the toolbox neither reads nor writes a credentials file."""

    def __init__(self, toolbox=None, xarray_module=None, descriptions: dict | None = None):
        if toolbox is None:
            import copernicusmarine as toolbox     # extra `acquisition`; not installed in the CI
        if xarray_module is None:
            import xarray as xarray_module
        self._tb = toolbox
        self._xr = xarray_module
        # dataset id -> the catalogue's description, read once (public, no credentials); a caller may share it (one per session)
        self.descriptions = {} if descriptions is None else descriptions

    def versions(self) -> dict:
        return {"copernicusmarine": getattr(self._tb, "__version__", "unknown")}

    def coverage_of(self, variable: CatalogVariable) -> Coverage:
        dataset = variable.dataset_multiyear
        if dataset not in self.descriptions:
            self.descriptions[dataset] = self._tb.describe(dataset_id=dataset, disable_progress_bar=True)
        return coverage_from_description(self.descriptions[dataset], variable.variable)

    def subset(self, variable, *, lat_min, lat_max, lon_min, lon_max, start, end, credentials,
               dataset_version=None) -> Cube:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            self._tb.subset(
                dataset_id=variable.dataset_multiyear, dataset_version=dataset_version,
                variables=[variable.variable],
                minimum_latitude=lat_min, maximum_latitude=lat_max,
                minimum_longitude=lon_min, maximum_longitude=lon_max,
                minimum_depth=variable.depth_min_m, maximum_depth=variable.depth_max_m,
                start_datetime=start.isoformat(), end_datetime=end.isoformat(),
                output_filename="cube.nc", output_directory=tmp, overwrite=True,
                disable_progress_bar=True,
                username=credentials.username, password=credentials.password,
            )
            with self._xr.open_dataset(Path(tmp) / "cube.nc", engine="h5netcdf") as ds:
                da = ds[variable.variable]
                if "depth" not in da.dims:
                    da = da.expand_dims("depth")
                da = da.transpose("time", "depth", "latitude", "longitude")
                return Cube(times=np.asarray(da["time"].values).astype("datetime64[D]"),
                            depths=np.asarray(da["depth"].values), lats=np.asarray(da["latitude"].values),
                            lons=np.asarray(da["longitude"].values), values=np.asarray(da.values, dtype=float),
                            dataset_version=ds.attrs.get("product_version") or ds.attrs.get("version"),
                            units=da.attrs.get("units"), standard_name=da.attrs.get("standard_name"))


# ── command line ─────────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None, client: Client | None = None) -> None:
    """`ccsu-download-sst`: download the daily SST of a point into a folder (series + manifest).
    The credentials are asked for here (or taken from this process's own environment), then passed to
    the download as arguments; `copernicusmarine login` is never used."""
    import argparse
    import getpass
    import os
    import sys
    from .study_spec import SiteSpec

    ap = argparse.ArgumentParser(prog="ccsu-download-sst", description=main.__doc__)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--name", default="site")
    ap.add_argument("--bbox-delta", type=float, default=0.1)
    ap.add_argument("--variable", default="sst_daily", choices=catalog.known_ids(), help="a catalogue id (default: the daily SST)")
    ap.add_argument("--start", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--end", type=dt.date.fromisoformat, default=None, help="default: the product's last day")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    user = os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME") or input("Copernicus username: ")
    password = os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD") or getpass.getpass("Copernicus password: ")
    site = SiteSpec(id="site", lat=args.lat, lon=args.lon, name=args.name, bbox_delta=args.bbox_delta)
    try:
        result = fetch_series(site, catalog_id=args.variable, start=args.start, end=args.end, credentials=Credentials(user, password),
                              client=client or CopernicusClient())
    except DownloadError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1)
    paths = write_result(result, args.out)
    m = result.manifest
    n, missing, what = (m["n_days"], m["missing_days"]["count"], "days") if "n_days" in m else (m["n_months"], m["missing_months"]["count"], "months")
    print(f"{n} {what} {m['period']['obtained']['start']} to {m['period']['obtained']['end']}, "
          f"{missing} missing, from {m['dataset']['id']} ({m['product']['id']}); written to {paths['csv']} and {paths['manifest']}")
