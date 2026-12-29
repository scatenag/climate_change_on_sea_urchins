"""Step 1 of the user's own data: site, period and credentials, and the download of the daily sea-surface temperature
(milestone MA.2, docs/roadmap/MILESTONE-M1.md; baseline: ADR-0014; credentials and download: ADR-0016).

Only functions: the interface runs in `render(ctx)` at every run, and what the step produces lives in the session's
context (`ctx.data`), never in the module.

Credentials. They are the user's, typed in a form that clears on submit. The submit button's callback reads them, empties
the two fields in the session state at once, and passes them as arguments to `download.fetch_daily_sst` and to nothing
else: not to a file, not to the context, not to a cache (no st.cache_* here), not to a log or an environment variable, not
into an error message (every message goes through the masking of `download`). The toolbox's own sign-in, which stores
them in a file, is never used. The local variables that hold them are deleted as soon as the call returns. The download
runs in the callback, in this process and in the script thread of the session, and does not hold the global lock (it
lasts tens of seconds); the short numeric work of the view (heatwave detection) takes the lock for its own duration only,
once per download.

The map (M1.14). A click on it writes the clicked latitude and longitude into the two coordinate fields, in the map's own
callback, before the fields are drawn; the fields stay, so the user can correct them, and a point outside the product is
refused by the same validation as a typed one. The map's state holds the last click only: it never sees the credentials.

The world ocean (ADR-0026). The map shows the whole world: the Mediterranean products' box, the seas inside it that they do not
model, and the global products everywhere else, centred on the chosen point once there is one. For that point the page says,
variable by variable, which product `catalog.source_for` takes, whether it is a model or a satellite analysis, its grid spacing and
its period (read from the public Copernicus catalogue; the descriptions are kept in the session's context, one per dataset); the
baseline is proposed from, and checked against, the first day of the temperature product of that point, and a
monthly variable whose product starts after the baseline's first year is said, never cut silently. A point on land is not moved:
the download stops and names the nearest sea cell (provisional, ADR-0026).

The demo. `demo.start` does the step with the synthetic environment of `demo` instead of a download: the same files in the same
folder, no client, no credentials; while it is the session's step 1 the step shows it, said synthetic, and no form."""
from __future__ import annotations

import dataclasses
import importlib.util
import math
import re
import shutil
import time
from dataclasses import dataclass

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from . import RERUN_LOCK, analyses, baseline, catalog, chrome, dataset_builder, demo, demo_real, download, step_run, tour
from .panels import theme
from .study_spec import AnalysisSpec, SiteSpec

CATALOG_ID = "sst_daily"
DEMO_BUTTON = "🧪 Try it with synthetic data (no account)"
# What the demos show (the test series has gaps like a real monitoring series, so some sections may be off: ADR-0013, B5a)
SECTIONS_PROMISE = "every section that your data allow; for each section that is off, the results page says why"
EXTRA_MODULES = ("copernicusmarine", "xarray", "h5netcdf", "h5py")
BBOX_DELTA = 0.1                    # degrees around the site: the temperature is the mean over the sea cells of this box
USER_KEY, PW_KEY = "s1_user", "s1_pw"
VARIABLES_KEY = "s1_variables"
MAP_KEY = "s1_map"
MAP_ZOOM = 9                        # with a point: close enough to see the box of BBOX_DELTA degrees, and the coast
REGION_ZOOM = 4                     # with no point: a sea at a time, not the world (a click at world zoom lands anywhere, on land too)
DEFAULT_SEA = (36.5, 18.0)          # where the map opens with no point: the Ionian Sea, the middle of the finer Mediterranean products
PIN_NOTE = "Check that the pin is on the sea: a point on land with no sea cell in its box is refused at the download"
PROPOSED_KEY = "s1_bl_proposed"     # the baseline last proposed: the fields follow the point while they still hold it
NRT_NOTE = ("Each series is the product's reprocessed (multiyear) series, up to its last month; the near-real-time continuation "
            "(analysis-forecast) is not used.")
VARIABLES_LABEL = "Monthly variables to download with the temperature (optional)"
_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", re.ASCII)
_YEAR = re.compile(r"\d{4}", re.ASCII)
_NAME = re.compile(r"[\w .,'()\-]{1,60}")


class InputError(Exception):
    """An input of the form that is missing or wrong; the message says which and why."""


@dataclass(frozen=True)
class SiteInputs:
    site: SiteSpec
    baseline: tuple[int, int]
    first_year: int | None
    variables: tuple[str, ...] = ()                 # catalogue ids of the monthly variables chosen to download with the SST

    @property
    def key(self) -> tuple:
        return (self.site.lat, self.site.lon, self.site.name, self.baseline, self.first_year, self.variables)


def variable_labels() -> dict[str, str]:
    """The monthly variables the user can choose, by the label shown: the catalogue's, in its order."""
    return {catalog.get(i).label: i for i in catalog.monthly_ids()}


def chosen_variables(labels) -> tuple[str, ...]:
    """The ids of the variables chosen by label, in the catalogue's order (not the order of the choice)."""
    by_label = variable_labels()
    chosen = {by_label[l] for l in (labels or ()) if l in by_label}
    return tuple(i for i in catalog.monthly_ids() if i in chosen)


def with_variables(inputs: SiteInputs, ids: tuple[str, ...]) -> tuple[SiteInputs, list[str]]:
    """The inputs with the chosen variables, and the errors: a site outside the domain of every product of a chosen variable is
    refused before any download."""
    errors = []
    for i in ids:
        v = catalog.get(i)
        if catalog.source_for(v, inputs.site.lat, inputs.site.lon) is None:
            errors.append(f"The site is outside the domain of every {v.label} product ({i}): {download.outside_message(v)}.")
    return dataclasses.replace(inputs, variables=tuple(ids)), errors


def acquisition_available() -> bool:
    """Whether the packages of the `acquisition` extra are installed on this server."""
    return all(importlib.util.find_spec(m) is not None for m in EXTRA_MODULES)


def make_client():
    """The real Copernicus client (replaced by tests)."""
    return download.CopernicusClient()


def max_lag_months() -> int:
    """The longest lag a study tests by default (the specification's own default): the download starts early enough."""
    return AnalysisSpec().max_lag_months


# ── the inputs ───────────────────────────────────────────────────────────────────────────────────

def parse_coordinate(text: str | None, what: str, low: float, high: float) -> float:
    t = (text or "").strip()
    if not t:
        raise InputError(f"Enter the {what}.")
    if "," in t:
        raise InputError(f"The {what} {t!r} uses a comma: write it with a dot as the decimal separator (for example 43.43).")
    if not _DECIMAL.fullmatch(t):
        raise InputError(f"The {what} {t!r} is not a plain decimal number (digits, an optional sign and an optional dot, "
                         "for example 43.43).")
    value = float(t)
    if not math.isfinite(value) or not low <= value <= high:
        raise InputError(f"The {what} must be between {low:g} and {high:g}.")
    return value


def parse_inputs(lat, lon, name, base_start, base_end, first_year, coverage) -> tuple[SiteInputs | None, list[str], list[str]]:
    """(inputs, errors, warnings): everything wrong is reported at once, nothing is filled in for the user."""
    errors, warnings = [], []
    values = {}
    for what, text, lo, hi in (("latitude", lat, -90, 90), ("longitude", lon, -180, 180)):
        try:
            values[what] = parse_coordinate(text, what, lo, hi)
        except InputError as e:
            errors.append(str(e))
    name = (name or "").strip()
    if not name:
        errors.append("Enter a name for the site.")
    elif not _NAME.fullmatch(name):
        errors.append("The name of the site may use letters, digits, spaces and . , ' ( ) - only, up to 60 characters.")
    year = None
    text = (first_year or "").strip()
    if text:
        last = baseline.covered_years(coverage)[1]
        if not _YEAR.fullmatch(text) or not 1900 <= int(text) <= last:
            errors.append(f"The first year of your measurements {text!r} is not a four-digit year up to {last}: write it with "
                          "four digits, or leave it empty.")
        else:
            year = int(text)
    if base_start is None or base_end is None:
        errors.append("Enter both years of the baseline.")
    if "latitude" in values and "longitude" in values:
        variable = catalog.get(CATALOG_ID)
        if catalog.source_for(variable, values["latitude"], values["longitude"]) is None:
            errors.append(f"The site (latitude {values['latitude']}, longitude {values['longitude']}) is outside the domain of "
                          f"every sea-surface temperature product ({download.outside_message(variable)}).")
    if base_start is not None and base_end is not None:
        base_errors, base_warnings = baseline.check_baseline(int(base_start), int(base_end), coverage)
        errors += base_errors
        warnings += base_warnings
    if errors:
        return None, errors, warnings
    site = SiteSpec(id="site", lat=values["latitude"], lon=values["longitude"], name=name, bbox_delta=BBOX_DELTA)
    return SiteInputs(site, (int(base_start), int(base_end)), year), errors, warnings


def clicked_coordinates(value) -> tuple[str, str] | None:
    """The (latitude, longitude) text of the map's last click, as the coordinate fields take it, or None without a click."""
    click = (value or {}).get("last_clicked")
    if not click:
        return None
    return f"{click['lat']:.4f}", f"{catalog.wrap_longitude(click['lng']):.4f}"


def apply_click(state, value) -> None:
    """Write the map's last click into the two coordinate fields of `state`, and nothing else."""
    coordinates = clicked_coordinates(value)
    if coordinates is not None:
        state["s1_lat"], state["s1_lon"] = coordinates


def _on_map_click() -> None:
    apply_click(st.session_state, st.session_state.get(MAP_KEY))


def _point(lat, lon) -> tuple[float, float] | None:
    """The point the coordinate fields hold, if both are valid numbers (the domain is checked by `parse_inputs`)."""
    try:
        return parse_coordinate(lat, "latitude", -90, 90), parse_coordinate(lon, "longitude", -180, 180)
    except InputError:
        return None


def map_view(point) -> tuple[tuple[float, float], int]:
    """Where the map opens: on the chosen point, close enough to see the coast and the box; with no point, on a region of sea."""
    return (DEFAULT_SEA, REGION_ZOOM) if point is None else (tuple(point), MAP_ZOOM)


def _site_map(variable) -> None:
    """The map to click: the whole world, the box of the Mediterranean products (the entry's own) with the seas inside it that
    they do not model, the southern limit of the global models, and the chosen point with the box whose sea cells are averaged."""
    d = variable.domain
    point = _point(st.session_state.get("s1_lat"), st.session_state.get("s1_lon"))
    location, zoom = map_view(point)
    fig = folium.Map(location=list(location), zoom_start=zoom, min_zoom=1)
    folium.Rectangle([[d.lat_min, d.lon_min], [d.lat_max, d.lon_max]], color="#0077b6", weight=2, fill=True, fill_opacity=0.08,
                     tooltip=f"Mediterranean products ({variable.resolution})", interactive=False).add_to(fig)
    for x in variable.excludes:
        folium.Rectangle([[x.lat_min, x.lon_min], [x.lat_max, x.lon_max]], color="#777777", weight=1, dash_array="4",
                         tooltip="Inside the box, not modelled by the Mediterranean products: the global ones", interactive=False).add_to(fig)
    south = min(s.domain.lat_min for i in catalog.monthly_ids() for s in catalog.sources(catalog.get(i))[1:])
    folium.PolyLine([[south, -180.0], [south, 180.0]], color="#777777", weight=1, dash_array="4",
                    tooltip=f"South of {-south:g}° S only the sea-surface temperature has a product", interactive=False).add_to(fig)
    chosen = folium.FeatureGroup(name="site")
    if point is not None:
        lat, lon = point
        folium.Marker([lat, lon], tooltip=PIN_NOTE).add_to(chosen)
        folium.Rectangle([[lat - BBOX_DELTA, lon - BBOX_DELTA], [lat + BBOX_DELTA, lon + BBOX_DELTA]], color="#d62728", weight=2,
                         interactive=False).add_to(chosen)
    st_folium(fig, key=MAP_KEY, feature_group_to_add=chosen, returned_objects=["last_clicked"], on_change=_on_map_click,
              height=450, use_container_width=True, wrap_longitude=True)
    if point is not None:
        st.caption(PIN_NOTE)
    st.caption(f"Click on the sea to choose the site, or type its coordinates below. Inside the blue rectangle the data come "
               f"from the Mediterranean products ({variable.resolution}); everywhere else, and in the seas of the grey dashed "
               f"boxes (the Black Sea, the Bay of Biscay), from the global products, coarser. A point on land is refused at the "
               f"download, which names the nearest sea cell. The red square is the box of {BBOX_DELTA} degrees around the site "
               f"whose sea cells are averaged; where a product's grid is coarser (the global biogeochemistry, 0.25°), the box "
               f"is widened to half its grid step, so that it holds a cell (said after the download).")


def _period(entry, coverage_of) -> str:
    """'<first day> to <last day>' of the entry's product, or why it is not known."""
    try:
        c = coverage_of(entry)
        return f"{c.start} to {c.end}"
    except Exception as e:      # the catalogue is public: nothing secret in the message
        return f"not read ({type(e).__name__}: {e})"


def _late_start(entry, coverage_of, baseline_start) -> str | None:
    """What a monthly product that starts after the first year of the baseline means, or None."""
    try:
        first = coverage_of(entry).start
    except Exception:
        return None
    if baseline_start is None or first.year <= baseline_start:
        return None
    return f"It starts after the first year of the baseline ({baseline_start}): its months before {first:%Y-%m} will have no value."


def _entries(lat: float, lon: float):
    """(catalogue id, the entry, the entry of the point's product or None), the daily temperature first."""
    for catalog_id in [CATALOG_ID, *catalog.monthly_ids()]:
        base = catalog.get(catalog_id)
        yield catalog_id, base, catalog.source_for(base, lat, lon)


def source_lines(lat: float, lon: float, coverage_of, baseline_start: int | None = None) -> list[str]:
    """One sentence per variable of the catalogue for the point: the product `catalog.source_for` takes, with its ids, grid
    spacing, what its value is and its period (`coverage_of(entry)`), or that no product covers the point; a monthly product that
    starts after the first year of the baseline is said (its earlier months will have no value)."""
    lines = []
    for catalog_id, base, entry in _entries(lat, lon):
        if entry is None:
            lines.append(f"{base.label}: no product covers this point ({download.outside_message(base)}).")
            continue
        where = "Mediterranean" if entry is base else "global"
        line = (f"{base.label}: {where} product {entry.product} ({entry.dataset_multiyear}), {entry.resolution}, "
                f"{entry.description}; {_period(entry, coverage_of)}.")
        if catalog_id != CATALOG_ID and (late := _late_start(entry, coverage_of, baseline_start)):
            line += f" {late}"
        lines.append(line)
    return lines


def source_table(lat: float, lon: float, coverage_of, baseline_start: int | None = None) -> pd.DataFrame:
    """The same, as a table in words: the variable, its source (region, kind, grid), the period, and what to know."""
    rows = []
    for catalog_id, base, entry in _entries(lat, lon):
        if entry is None:
            rows.append({"Variable": base.label, "Source": "none", "Period": "—", "Note": "no product covers this point"})
            continue
        where = "Mediterranean" if entry is base else "global"
        late = _late_start(entry, coverage_of, baseline_start) if catalog_id != CATALOG_ID else None
        rows.append({"Variable": base.label, "Source": f"{where} {entry.kind} {entry.resolution.split(' (')[0]}",
                     "Period": _period(entry, coverage_of), "Note": late or ""})
    return pd.DataFrame(rows, columns=["Variable", "Source", "Period", "Note"])


def assumption_notes(lat: float, lon: float) -> list[str]:
    """What the analyses assume that does not hold at the point (from the registry's own notes): in the southern hemisphere, the
    analyses that count heatwave years (their year may start in July). What the copper speciation assumes outside the
    Mediterranean (its alkalinity) is not said here: it runs only for a study that declares copper, and its panel says it with the
    results."""
    def which(word):
        named = [f"“{a.label}”" for a in analyses.ANALYSES if word in (a.note or "")]
        return None if not named else (f"the analysis {named[0]} uses" if len(named) == 1 else f"the analyses {', '.join(named)} use")
    notes = []
    if lat < 0 and (named := which("heatwave year")):
        notes.append(f"This point is in the southern hemisphere: {named} years from July to June when the warmest month "
                     "of the baseline falls in November to April (the results page says which).")
    return notes


# ── the download ─────────────────────────────────────────────────────────────────────────────────

def download_sst(ctx, inputs: SiteInputs, credentials: download.Credentials, client, coverage: download.Coverage) -> dict:
    """Download the series for `inputs` into the session folder and return what the view needs. Whatever an earlier
    download left in the folder is removed first: a failed download leaves nothing that could be mistaken for the new one."""
    shutil.rmtree(ctx.workdir / "inputs", ignore_errors=True)
    start, note = baseline.download_start(inputs.baseline[0], coverage, inputs.first_year, max_lag_months())
    # The coverage of each chosen variable's product is read first (the catalogue is public): a variable that ends before the period
    # is refused before the temperature is downloaded, and one that starts later starts at its product's first month.
    var_starts, var_notes = {}, {}
    for catalog_id in inputs.variables:
        variable = catalog.source_for(catalog.get(catalog_id), inputs.site.lat, inputs.site.lon)      # the product of this site
        cov = download._call(lambda v=variable: client.coverage_of(v), credentials, f"reading the coverage of {variable.label}")
        if cov.end < start:
            raise download.DownloadError(f"The {variable.label} product ends in {cov.end:%Y-%m}, before the period starts ({start:%Y-%m}).")
        var_starts[catalog_id] = max(start, cov.start)
        if cov.start > start:
            var_notes[catalog_id] = (f"The {variable.label} product starts in {cov.start:%Y-%m}, after the temperature ({start:%Y-%m}): "
                                     "the months before have no value, and none is invented.")
    t0 = time.perf_counter()
    result = download.fetch_daily_sst(inputs.site, start=start, credentials=credentials, client=client, catalog_id=CATALOG_ID)
    seconds = time.perf_counter() - t0
    result.manifest["timing"] = {"download_seconds": round(seconds, 1)}
    paths = download.write_result(result, ctx.workdir / "inputs")
    m = result.manifest
    variables = {}
    for catalog_id in inputs.variables:                  # the same credentials, the same submit: one request after the other
        t1 = time.perf_counter()
        got = download.fetch_series(inputs.site, catalog_id=catalog_id, start=var_starts[catalog_id], credentials=credentials, client=client)
        took = time.perf_counter() - t1
        got.manifest["timing"] = {"download_seconds": round(took, 1)}
        written = download.write_result(got, ctx.workdir / "inputs")
        gm = got.manifest
        variables[catalog_id] = {"label": catalog.get(catalog_id).label, "column": catalog.get(catalog_id).column,
                                 "dataset": gm["dataset"]["id"], "product": gm["product"], "cells": gm["cells"],
                                 "box": [gm["box_half_width_deg"], gm["box_reason"]],
                                 "n_months": gm["n_months"], "missing_months": gm["missing_months"]["count"],
                                 "start": gm["period"]["obtained"]["start"], "end": gm["period"]["obtained"]["end"],
                                 "seconds": round(took, 1), "csv": str(written["csv"]), "note": var_notes.get(catalog_id)}
    return {"inputs_key": inputs.key, "site": m["site"], "baseline": inputs.baseline, "start_note": note,
            "dataset": m["dataset"]["id"], "product": m["product"], "cells": m["cells"],
            "box": [m["box_half_width_deg"], m["box_reason"]],
            "n_days": m["n_days"], "missing_days": m["missing_days"]["count"],
            "start": m["period"]["obtained"]["start"], "end": m["period"]["obtained"]["end"],
            "seconds": round(seconds, 1), "csv": str(paths["csv"]), "variables": variables}


def cells_sentence(cells: dict, box, bbox_delta: float) -> str:
    """Which grid cells the series is made of, as the manifest records them: the one cell, or how many and how far, and the
    box when it is wider than the declared one (`box` is [half-width, reason])."""
    used = cells.get("used") or []
    if len(used) == 1:
        c = used[0]
        text = f"the value of the one sea cell at lat {c['lat']:.3f}, lon {c['lon']:.3f}, about {c['km']:.0f} km from the site"
    else:
        lo, hi = cells.get("km") or (None, None)
        text = f"the mean of {len(used)} sea cells" + ("" if lo is None else f", {lo:.0f} to {hi:.0f} km from the site")
    h, why = box
    if h != bbox_delta:
        text += f", in a box of ±{h:.3f}° ({why})"
    if cells.get("outside_box"):
        text += f" ({cells['outside_box']} outside the box: the product returned the cell nearest to it)"
    return text


def build_view(csv_path, baseline_years: tuple[int, int]) -> dict:
    """The heatwaves on the downloaded series, computed once per download (the short numeric work takes the lock)."""
    sst = pd.read_csv(csv_path, parse_dates=["Datetime"])
    try:
        with RERUN_LOCK:
            ds = dataset_builder.environment_dataset(sst, baseline_years)
    except dataset_builder.DatasetError as e:
        return {"error": str(e), "sst": sst}
    events = ds.mhw_events
    years = pd.to_datetime(events["start_date"]).dt.year if len(events) else pd.Series(dtype=int)
    in_base = int(years.between(*baseline_years).sum())
    return {"error": None, "sst": sst, "n_events": int(len(events)), "in_baseline": in_base, "after": int((years > baseline_years[1]).sum()),
            "top": events.sort_values("intensity_max", ascending=False).head(10)[
                ["start_date", "end_date", "duration_days", "intensity_max", "category"]] if len(events) else None,
            "excluded": ds.coverage["temperature"]["incomplete_months"]}


def events_table(events: pd.DataFrame) -> pd.DataFrame:
    """The heatwaves of step 1 as a reader sees them: dates without a time, plain names, the unit of the temperature from the
    catalogue."""
    unit = theme.unit_text(catalog.get(CATALOG_ID).unit_analysis)
    return pd.DataFrame({"start": pd.to_datetime(events["start_date"]).dt.strftime("%Y-%m-%d").to_numpy(),
                         "end": pd.to_datetime(events["end_date"]).dt.strftime("%Y-%m-%d").to_numpy(),
                         "duration (days)": events["duration_days"].astype(int).to_numpy(),
                         f"peak ({unit} above the threshold)": events["intensity_max"].round(2).to_numpy(),
                         "category": events["category"].to_numpy()})


def _safe_message(error: Exception, credentials: download.Credentials) -> str:
    text = str(error) if isinstance(error, download.DownloadError) else f"Unexpected error ({type(error).__name__}): {error}"
    return download._mask(text, credentials)


def _on_submit(ctx) -> None:
    """The submit button's callback: take the credentials out of the session state at once, then validate, download and
    build the view; the outcome goes to `ctx.data` for the page to show."""
    user, password = st.session_state.get(USER_KEY, ""), st.session_state.get(PW_KEY, "")
    st.session_state[USER_KEY] = ""
    st.session_state[PW_KEY] = ""
    credentials = download.Credentials((user or "").strip(), (password or "").strip())
    del user, password
    step_run.reset(ctx)                                                         # and the analysis of it
    for key in ("step1", "step1_view", "step1_error", "step1_errors", "step2"):      # a new series: the study built on the old one goes
        ctx.data.pop(key, None)
    shutil.rmtree(ctx.workdir / "study", ignore_errors=True)
    try:
        coverage = site_coverage(ctx, st.session_state.get("s1_lat"), st.session_state.get("s1_lon"))
    except Exception as e:                                                      # the catalogue is public: nothing secret in it
        ctx.data["step1_errors"] = [f"The Copernicus catalogue could not be read ({type(e).__name__}: {e})."]
        return
    inputs, errors, base_warnings = parse_inputs(st.session_state.get("s1_lat"), st.session_state.get("s1_lon"), st.session_state.get("s1_name"),
                                     st.session_state.get("s1_bl_start"), st.session_state.get("s1_bl_end"),
                                     st.session_state.get("s1_first_year"), coverage)
    if inputs is not None:
        inputs, errors = with_variables(inputs, chosen_variables(st.session_state.get(VARIABLES_KEY)))
        if errors:
            inputs = None
    if inputs is None:
        ctx.data["step1_errors"] = errors
        return
    message = None
    try:
        done = download_sst(ctx, inputs, credentials, make_client(), coverage)
        done["warnings"] = base_warnings                   # those of the baseline, said again on the folded step
        ctx.data["step1"] = done
        ctx.data["step1_view"] = build_view(done["csv"], done["baseline"])
    except Exception as e:
        shutil.rmtree(ctx.workdir / "inputs", ignore_errors=True)
        message = _safe_message(e, credentials)
    del credentials
    if message:
        ctx.data["step1_error"] = message


# ── the interface ────────────────────────────────────────────────────────────────────────────────

def _catalogue_client(ctx):
    """A client for the public catalogue whose descriptions (public, no credentials) are the session's: the real client describes
    each dataset once per session, for all its variables."""
    client = make_client()
    if isinstance(client, download.CopernicusClient):
        client.descriptions = ctx.data.setdefault("descriptions", {})
    return client


def coverage_for(ctx, entry) -> download.Coverage:
    """The coverage of the entry's product, read from the Copernicus catalogue (public: no credentials) once per session; the
    real client describes each dataset once for all its variables. A failure is raised, and read again at the next run."""
    cache = ctx.data.setdefault("coverages", {})
    key = (entry.dataset_multiyear, entry.variable)
    if key not in cache:
        cache[key] = _catalogue_client(ctx).coverage_of(entry)
    return cache[key]


def site_coverage(ctx, lat, lon) -> download.Coverage:
    """The coverage of the temperature product of the point in the coordinate fields: the session's first one (the entry's own
    product) when the point takes it or is not valid, otherwise the one `catalog.source_for` takes there."""
    variable, point = catalog.get(CATALOG_ID), _point(lat, lon)
    entry = catalog.source_for(variable, *point) if point is not None else None
    return ctx.data["coverage"] if entry is None or entry is variable else coverage_for(ctx, entry)


def _coverage(ctx):
    """The product's coverage, read from the Copernicus catalogue once per session (no credentials needed)."""
    if "coverage" in ctx.data:
        return ctx.data["coverage"]
    with st.spinner("Reading the coverage of the sea-surface temperature product from the Copernicus catalogue…"):
        message = None
        try:
            ctx.data["coverage"] = _catalogue_client(ctx).coverage_of(catalog.get(CATALOG_ID))
        except Exception as e:      # the catalogue is public: nothing secret in the message
            message = f"{type(e).__name__}: {e}"
    if message:
        st.error(f"The Copernicus catalogue could not be read ({message}).")
        st.button("Try again")
        return None
    return ctx.data["coverage"]


def _show_result(ctx, current_key) -> None:
    for e in ctx.data.get("step1_errors", []):
        st.error(e)
    if ctx.data.get("step1_error"):
        st.error(ctx.data["step1_error"])
    done, view = ctx.data.get("step1"), ctx.data.get("step1_view")
    if not done or not view:
        return
    if not all((ctx.workdir / "inputs" / f"{i}.csv").is_file() for i in ["sst_daily", *done.get("variables", {})]):
        ctx.data.pop("step1", None); ctx.data.pop("step1_view", None)
        st.warning("The downloaded series is no longer there (the session folder is deleted after 6 hours without use): "
                   "download it again.")
        return
    if current_key != done["inputs_key"]:
        st.warning("The inputs changed since this download (or are not valid now): what is shown below is for the earlier inputs.")
    delta = done["site"]["bbox_delta"]

    def how(seconds) -> str:
        if done.get("synthetic"):
            return "SYNTHETIC, generated by the app for the demo"
        return f"downloaded in {seconds} seconds"

    def where(r) -> str:
        """The product and the grid cells of a download; nothing for the demo's synthetic series, which have neither (the copy of
        the demo on real data says its product in one line, `copy_line`, and the rest under "Where the copy comes from")."""
        if done.get("synthetic"):
            return ""
        return (f", from {r['dataset']} ({r['product']['id']}, {r['product']['resolution']}): "
                f"{cells_sentence(r['cells'], r['box'], delta)}")

    if done.get("copy"):
        st.success(copy_line(catalog.get(CATALOG_ID).label, "daily", done, f"{done['n_days']} days", done["missing_days"]))
    else:
        st.success(f"{done['n_days']} days of daily sea-surface temperature, {done['start']} to {done['end']}, {how(done['seconds'])} "
                   f"({done['missing_days']} days without a value){where(done)}.")
    if done["start_note"]:
        st.info(done["start_note"])
    sst = catalog.get(CATALOG_ID)
    series = [view["sst"].set_index("Datetime")["Temperature"]]
    titles = [theme.with_unit(sst.label, sst.unit_analysis)]
    for catalog_id, v in done.get("variables", {}).items():
        frame = pd.read_csv(v["csv"], parse_dates=["Datetime"])
        if done.get("copy"):
            st.success(copy_line(v["label"], "monthly", v, f"{v['n_months']} months", v["missing_months"]))
        else:
            st.success(f"{v['n_months']} months of {v['label']}, {v['start']} to {v['end']}, {how(v['seconds'])} "
                       f"({v['missing_months']} months without a value){where(v)}.")
        if v.get("note"):
            st.info(v["note"])
        series.append(frame.set_index("Datetime")[v["column"]])
        titles.append(theme.with_unit(v["label"], catalog.get(catalog_id).unit_analysis))
    theme.show(theme.small_multiples(series, titles), height=60 + 160 * len(series), key="s1_preview")
    if view["error"]:
        st.error(heatwave_error(view))
        return
    b0, b1 = done["baseline"]
    n = view["n_events"]
    st.write(f"{n} marine heatwave{'s' if n != 1 else ''} detected against the climatology of {b0}–{b1} "
             f"(the method of Hobday et al. 2016: the 90th percentile of the values within 5 days of each day of those years, "
             f"smoothed over 31 days): {view['in_baseline']} in the baseline years and "
             f"{view['after']} after. The baseline years are, by construction, about one day in ten above the threshold; "
             "with a fixed baseline and a warming sea the later years show more heatwave days partly because of the trend.")
    if view["top"] is not None:
        st.caption("The ten most intense events.")
        st.dataframe(events_table(view["top"]), hide_index=True)
    excluded = view["excluded"]
    if excluded:
        st.caption(f"{len(excluded)} month(s) with a missing day have no monthly temperature: "
                   + ", ".join(m["month"] for m in excluded[:6]) + ("…" if len(excluded) > 6 else "") + ".")


def copy_line(label: str, step: str, r: dict, count: str, missing: int) -> str:
    """One series of the copy in one line, from its record: what it is, how often (unless its label says it), its years, how many
    values and the product."""
    often = "" if step in label else f", {step}"
    return (f"{label}{often}, {r['start'][:4]}–{r['end'][:4]} · {count} ({missing} without a value) · Copernicus Marine "
            f"{r['product']['id']}")


KNOWN_ISSUES_LABEL = ":orange[⚠️ **Known issues of this copy ({n})**]"


def _render_real(ctx) -> None:
    """Step 1 of the demo on real data: what the copy holds, its known issues folded under one label in the colour of a warning,
    where it comes from (datasets, scripts, the records it was checked against), and each series in one line."""
    p = demo_real.provenance()
    st.markdown(demo_real.banner(ctx.data["step1"]))
    with st.expander(KNOWN_ISSUES_LABEL.format(n=len(p["known_issues"]))):
        st.markdown("\n".join(f"- {demo_real.issue_line(record, p['repository'])}" for record in p["known_issues"]))
    with st.expander("Where the copy comes from"):
        st.markdown("\n".join(f"- {line}" for line in real_lines(p, ctx.data["step1"])))
    st.caption(demo_real.HEATWAVE_NOTE)
    st.caption(f"Site: {p['site']['name']} (latitude {p['site']['lat']}, longitude {p['site']['lon']}, from the study file of the "
               f"case). Baseline {p['baseline'][0]}–{p['baseline'][1]}, the one of that study file: the copy starts in "
               f"{ctx.data['step1']['start'][:4]}, so a 30-year baseline is not available. {demo_real.NOT_SHIPPED} To use your own "
               f"site, press \"← Change choice\" at the top and choose \"{chrome.OWN_BUTTON}\".")
    _show_result(ctx, ctx.data["step1"]["inputs_key"])


def real_lines(p: dict, step1: dict | None = None) -> list[str]:
    """One sentence per series of the copy: the catalogue's product and dataset of the Mediterranean, the file of the repository
    it was copied from and, with the step's record, the box it is the mean over and how its mean differs in some months; then the
    study file the site and the baseline come from, and the credit."""
    records = {} if step1 is None else {CATALOG_ID: step1, **step1.get("variables", {})}
    lines = []
    for catalog_id in [CATALOG_ID, *catalog.monthly_ids()]:
        v = catalog.get(catalog_id)
        name = demo_real.SST_FILE if catalog_id == CATALOG_ID else demo_real.MONTHLY_FILE
        f = p["files"][name]
        line = (f"{v.label}: Mediterranean product {v.product}, {v.resolution}, {v.description}; dataset "
                f"{demo_real.dataset_words(demo_real.datasets(catalog_id, p))}; copied from {f['from']} (commit "
                f"{f['commit'][:7]}, {f['commit_date']}), made by {', '.join(f['made_by'])}.")
        r = records.get(catalog_id)
        if r and r.get("copy"):
            line += (f" The mean over the sea cells of the box of ±{r['box'][0]:g}° around the site, as the repository's scripts "
                     f"compute it (the cells used are not recorded in the copy){demo_real.mean_words(r['copy'])}.")
        lines.append(line)
    lines.append(f"Site and baseline: from the study file of the case, {p['study']}.")
    lines.append(demo_real.credit())
    return lines


def heatwave_error(view: dict) -> str:
    return f"The heatwaves cannot be detected on this series: {view['error']}"


def step_warnings(ctx) -> list[str]:
    """What step 1 warns of, from its record: the errors, the warnings of the baseline (kept from the download), a later start of
    a series, what the analyses assume at this point, and a heatwave detection that failed. The folded step says how many and
    opens when there is one. The known issues of the copy of real data are properties of the data, not warnings: `step_notices`."""
    out = list(ctx.data.get("step1_errors", []))
    if ctx.data.get("step1_error"):
        out.append(ctx.data["step1_error"])
    done, view = ctx.data.get("step1") or {}, ctx.data.get("step1_view") or {}
    out += list(done.get("warnings") or [])
    if done.get("start_note"):
        out.append(done["start_note"])
    out += [v["note"] for v in done.get("variables", {}).values() if v.get("note")]
    if done.get("site"):
        out += assumption_notes(done["site"]["lat"], done["site"]["lon"])
    if view.get("error"):
        out.append(heatwave_error(view))
    return out


def step_notices(ctx) -> list[str]:
    """The known issues of the copy of real data: the folded step marks how many and stays folded (the Data section of the
    results says them too)."""
    if not (ctx.data.get("step1") or {}).get("copy"):
        return []
    p = demo_real.provenance()
    return [demo_real.issue_line(r, p["repository"]) for r in p["known_issues"]]


def summary_line(ctx) -> str:
    """Step 1 done, in one line from its record: the site, the years, the series and the heatwaves found (or that their detection
    failed)."""
    done, view = ctx.data["step1"], ctx.data.get("step1_view") or {}
    n = len(done.get("variables", {}))
    parts = [done["site"]["name"], f"{done['start'][:4]}–{done['end'][:4]}",
             "sea-surface temperature" + (f" + {n} monthly series" if n else "")]
    if done.get("synthetic"):
        parts[-1] += " (synthetic)"
    elif done.get("copy"):
        parts[-1] += " (copy of real data)"
    if view.get("error"):
        parts.append("heatwave detection failed")
    elif "n_events" in view:
        parts.append(f"{view['n_events']} marine heatwave{'s' if view['n_events'] != 1 else ''}")
    return " · ".join(parts)


def render(ctx, *, title: bool = True) -> None:
    if title:
        chrome.step_title(1)
    if demo.is_demo(ctx):                         # the demo: no form, no credentials; leaving it is "Change choice"
        st.caption(f"Site of the demo: {demo.SITE['name']} (the coordinates are a placeholder, latitude {demo.SITE['lat']}, "
                   f"longitude {demo.SITE['lon']}). Baseline {demo.BASELINE[0]}–{demo.BASELINE[1]}. To use your own site and "
                   f"measurements, press \"← Change choice\" at the top and choose \"{chrome.OWN_BUTTON}\".")
        _show_result(ctx, ctx.data["step1"]["inputs_key"])
        return
    if demo_real.is_real(ctx):                    # the demo on real data: no form either
        _render_real(ctx)
        return
    tour.slot(1)                                 # the guided example's hint: above the way without an account, then the form
    if "step1" not in ctx.data:                  # never over a completed download, which it would replace
        with st.container(border=True):
            st.markdown("**No account?** Try the three steps with a synthetic environment generated by the app for a fictitious "
                        f"site, and a test series with a known lag, with nothing to download: {SECTIONS_PROMISE}. Or "
                        "with a copy of real Copernicus Marine data off Livorno shipped with the app, and your own file or a test "
                        "series.")
            left, right = st.columns(2)
            left.button(DEMO_BUTTON, on_click=demo.start, args=(ctx,), use_container_width=True)
            right.button(demo_real.BUTTON, on_click=demo_real.start, args=(ctx,), use_container_width=True)
    if not acquisition_available():
        st.error("The download is not available on this server: the packages of the `acquisition` extra "
                 "(copernicusmarine, xarray, h5netcdf, h5py) are not installed.")
        return
    st.write("Your Copernicus Marine credentials are used for this download only: they are passed to the Copernicus "
             "toolbox for the calls of this session, never saved to a file, a cache or a log, and emptied from the page as "
             "soon as you press the button. Free accounts: marine.copernicus.eu.")
    coverage = _coverage(ctx)
    if coverage is None:
        return
    st.write(f"The Mediterranean sea-surface temperature product covers {coverage.start} to {coverage.end} (read from the "
             "Copernicus catalogue); a point elsewhere takes a global product, said below once the point is chosen.")
    variable = catalog.get(CATALOG_ID)

    _site_map(variable)
    lat = st.text_input("Latitude (degrees north)", key="s1_lat", placeholder="e.g. 43.43")
    lon = st.text_input("Longitude (degrees east)", key="s1_lon", placeholder="e.g. 10.40")
    point = _point(lat, lon)
    table = details = None
    try:
        with st.spinner("Reading the coverage of the products of this point from the Copernicus catalogue…"):
            if point is not None:
                coverage = site_coverage(ctx, lat, lon)
            suggestion = baseline.suggest_baseline(coverage)         # from the temperature product of the point, if there is one
            proposed = (suggestion.start, suggestion.end)
            held = (st.session_state.get("s1_bl_start"), st.session_state.get("s1_bl_end"))
            if PROPOSED_KEY not in st.session_state or held == st.session_state[PROPOSED_KEY]:   # not changed by the user: follow
                st.session_state["s1_bl_start"], st.session_state["s1_bl_end"] = proposed
                st.session_state[PROPOSED_KEY] = proposed
            if point is not None:
                first = st.session_state["s1_bl_start"]
                table = source_table(*point, lambda e: coverage_for(ctx, e), first)
                details = source_lines(*point, lambda e: coverage_for(ctx, e), first)
    except Exception as e:                                                      # the catalogue is public: nothing secret in it
        st.error(f"The Copernicus catalogue could not be read for this point ({type(e).__name__}: {e}).")
        st.button("Try again")
        return
    if table is not None:
        st.markdown("**Where the data of this point come from**")
        st.table(table.set_index("Variable"))
        st.caption(NRT_NOTE)
        with st.expander("Products, datasets and what each value is"):
            st.markdown("\n".join(f"- {line}" for line in details))
        for note in assumption_notes(*point):
            st.info(note)
    if suggestion.note:
        st.info(suggestion.note)
    name = st.text_input("Name of the site", key="s1_name")
    c1, c2 = st.columns(2)
    base_start = c1.number_input("Baseline: first year", step=1, key="s1_bl_start")
    base_end = c2.number_input("Baseline: last year", step=1, key="s1_bl_end")
    st.caption("The baseline is the period whose temperatures define 'normal': the anomaly and the heatwaves are measured "
               "against it.")
    first_year = st.text_input("First year of your measurements (optional)", key="s1_first_year",
                               help="If your measurements start before the baseline, the download starts earlier, so the lagged "
                                    "temperature of the first months is available.")
    st.caption(f"The temperature of the site is the mean over the sea cells the product returns for the box of {BBOX_DELTA} degrees "
               f"around it (and over the depths the product has, said above for the point; {variable.depth_min_m} to "
               f"{variable.depth_max_m} m in the Mediterranean). Where the product's grid is coarser "
               f"than the box (the global biogeochemistry, 0.25°), the box is widened to half its grid step on each side, so that "
               f"it holds the nearest cell: the cells actually used, their distance from the site and the box are said after the "
               f"download and recorded with the series. The download starts early enough for lags up to {max_lag_months()} months.")
    labels = variable_labels()
    chosen = st.multiselect(VARIABLES_LABEL, list(labels), key=VARIABLES_KEY,
                            help="Each one is the mean over the sea cells of the same box and over depth 0 to 10 m (the CO2 has no depth "
                                 "in either product: it is a surface value), one value per month. It is downloaded with the temperature, "
                                 "in the same step, with the same credentials.")
    for catalog_id in chosen_variables(chosen):
        if catalog_id in analyses.IN_DATASET_ONLY:
            st.caption(f"{catalog.get(catalog_id).label}: {analyses.IN_DATASET_ONLY_NOTE}.")
    inputs, errors, warnings = parse_inputs(lat, lon, name, base_start, base_end, first_year, coverage)
    if inputs is not None:
        inputs = dataclasses.replace(inputs, variables=chosen_variables(chosen))
    for w in warnings:
        st.warning(w)

    with st.form("s1_credentials", clear_on_submit=True):
        st.text_input("Copernicus username", key=USER_KEY)
        st.text_input("Copernicus password", type="password", key=PW_KEY)
        st.form_submit_button("Download the sea-surface temperature", on_click=_on_submit, args=(ctx,), type="primary")
    _show_result(ctx, inputs.key if inputs is not None else None)
