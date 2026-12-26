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

from . import RERUN_LOCK, analyses, baseline, catalog, chrome, dataset_builder, demo, download, step_run
from .study_spec import AnalysisSpec, SiteSpec

CATALOG_ID = "sst_daily"
DEMO_BUTTON = "🧪 Try it with synthetic data"
EXTRA_MODULES = ("copernicusmarine", "xarray", "h5netcdf", "h5py")
BBOX_DELTA = 0.1                    # degrees around the site: the temperature is the mean over the sea cells of this box
USER_KEY, PW_KEY = "s1_user", "s1_pw"
VARIABLES_KEY = "s1_variables"
MAP_KEY = "s1_map"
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
    """The inputs with the chosen variables, and the errors: a site outside the domain of a chosen variable's product is refused
    before any download."""
    errors = []
    for i in ids:
        v = catalog.get(i)
        if not catalog.covers(v, inputs.site.lat, inputs.site.lon):
            d = v.domain
            errors.append(f"The site is outside the domain of the {v.label} product ({i}): latitude {d.lat_min:.2f} to {d.lat_max:.2f}, "
                          f"longitude {d.lon_min:.2f} to {d.lon_max:.2f}.")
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
        if not catalog.covers(variable, values["latitude"], values["longitude"]):
            d = variable.domain
            errors.append(f"The site (latitude {values['latitude']}, longitude {values['longitude']}) is outside the domain of "
                          f"the sea-surface temperature product (latitude {d.lat_min:.2f} to {d.lat_max:.2f}, longitude "
                          f"{d.lon_min:.2f} to {d.lon_max:.2f}): this version covers the Mediterranean only.")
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
    return f"{click['lat']:.4f}", f"{click['lng']:.4f}"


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


def _site_map(variable) -> None:
    """The map to click: the product's domain, and the chosen point with the box whose sea cells are averaged."""
    d = variable.domain
    fig = folium.Map(location=[(d.lat_min + d.lat_max) / 2, (d.lon_min + d.lon_max) / 2], zoom_start=5)
    folium.Rectangle([[d.lat_min, d.lon_min], [d.lat_max, d.lon_max]], color="#555555", weight=2, dash_array="6",
                     interactive=False).add_to(fig)
    chosen = folium.FeatureGroup(name="site")
    point = _point(st.session_state.get("s1_lat"), st.session_state.get("s1_lon"))
    if point is not None:
        lat, lon = point
        folium.Marker([lat, lon]).add_to(chosen)
        folium.Rectangle([[lat - BBOX_DELTA, lon - BBOX_DELTA], [lat + BBOX_DELTA, lon + BBOX_DELTA]], color="#d62728", weight=2,
                         interactive=False).add_to(chosen)
    st_folium(fig, key=MAP_KEY, feature_group_to_add=chosen, returned_objects=["last_clicked"], on_change=_on_map_click,
              height=450, use_container_width=True, wrap_longitude=True)
    st.caption(f"Click on the sea to choose the site, or type its coordinates below. The dashed rectangle is the domain of the "
               f"product: a point outside it is refused, and so is, inside it, a point on land or in a sea the product does not "
               f"cover (the Black Sea, for example). The red square is the box of {BBOX_DELTA} degrees around the site whose "
               f"sea cells are averaged.")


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
        variable = catalog.get(catalog_id)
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
                                 "n_months": gm["n_months"], "missing_months": gm["missing_months"]["count"],
                                 "start": gm["period"]["obtained"]["start"], "end": gm["period"]["obtained"]["end"],
                                 "seconds": round(took, 1), "csv": str(written["csv"]), "note": var_notes.get(catalog_id)}
    return {"inputs_key": inputs.key, "site": m["site"], "baseline": inputs.baseline, "start_note": note,
            "n_days": m["n_days"], "missing_days": m["missing_days"]["count"],
            "start": m["period"]["obtained"]["start"], "end": m["period"]["obtained"]["end"],
            "seconds": round(seconds, 1), "csv": str(paths["csv"]), "variables": variables}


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
    coverage = ctx.data["coverage"]
    inputs, errors, _ = parse_inputs(st.session_state.get("s1_lat"), st.session_state.get("s1_lon"), st.session_state.get("s1_name"),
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
        ctx.data["step1"] = done
        ctx.data["step1_view"] = build_view(done["csv"], done["baseline"])
    except Exception as e:
        shutil.rmtree(ctx.workdir / "inputs", ignore_errors=True)
        message = _safe_message(e, credentials)
    del credentials
    if message:
        ctx.data["step1_error"] = message


# ── the interface ────────────────────────────────────────────────────────────────────────────────

def _coverage(ctx):
    """The product's coverage, read from the Copernicus catalogue once per session (no credentials needed)."""
    if "coverage" in ctx.data:
        return ctx.data["coverage"]
    with st.spinner("Reading the coverage of the sea-surface temperature product from the Copernicus catalogue…"):
        message = None
        try:
            ctx.data["coverage"] = make_client().coverage_of(catalog.get(CATALOG_ID))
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
    def how(seconds) -> str:
        return "SYNTHETIC, generated by the app for the demo" if done.get("synthetic") else f"downloaded in {seconds} seconds"

    st.success(f"{done['n_days']} days of daily sea-surface temperature, {done['start']} to {done['end']}, {how(done['seconds'])} "
               f"({done['missing_days']} days without a value).")
    if done["start_note"]:
        st.info(done["start_note"])
    st.line_chart(view["sst"].set_index("Datetime")["Temperature"], height=220)
    for v in done.get("variables", {}).values():
        series = pd.read_csv(v["csv"], parse_dates=["Datetime"])
        st.success(f"{v['n_months']} months of {v['label']}, {v['start']} to {v['end']}, {how(v['seconds'])} "
                   f"({v['missing_months']} months without a value).")
        if v.get("note"):
            st.info(v["note"])
        st.line_chart(series.set_index("Datetime")[v["column"]], height=180)
    if view["error"]:
        st.error(f"The heatwaves cannot be detected on this series: {view['error']}")
        return
    b0, b1 = done["baseline"]
    n = view["n_events"]
    st.write(f"{n} marine heatwave{'s' if n != 1 else ''} detected against the climatology of {b0}–{b1} "
             f"(the method of Hobday et al. 2016: the 90th percentile of the values within 5 days of each day of those years, "
             f"smoothed over 31 days; ADR-0019): {view['in_baseline']} in the baseline years and "
             f"{view['after']} after. The baseline years are, by construction, about one day in ten above the threshold; "
             "with a fixed baseline and a warming sea the later years show more heatwave days partly because of the trend "
             "(ADR-0014).")
    if view["top"] is not None:
        st.caption("The ten most intense events.")
        st.dataframe(view["top"], hide_index=True)
    excluded = view["excluded"]
    if excluded:
        st.caption(f"{len(excluded)} month(s) with a missing day have no monthly temperature: "
                   + ", ".join(m["month"] for m in excluded[:6]) + ("…" if len(excluded) > 6 else "") + ".")


def render(ctx) -> None:
    chrome.step_title(1)
    if demo.is_demo(ctx):                         # the demo: no form, no credentials; leaving it is "Change choice"
        st.warning(demo.BANNER.format(seed=demo.seed_of(ctx)), icon="🧪")
        st.caption(f"Site of the demo: {demo.SITE['name']} (the coordinates are a placeholder, latitude {demo.SITE['lat']}, "
                   f"longitude {demo.SITE['lon']}). Baseline {demo.BASELINE[0]}–{demo.BASELINE[1]}. To use your own site and "
                   "measurements, press \"← Change choice\" at the top and choose \"Your own data\".")
        _show_result(ctx, ctx.data["step1"]["inputs_key"])
        return
    if "step1" not in ctx.data:                  # never over a completed download, which it would replace
        with st.container(border=True):
            st.markdown("**No account?** Try the three steps with a synthetic environment generated by the app for a fictitious "
                        "site, and a test series with a known lag: every section of the results, and nothing to download.")
            st.button(DEMO_BUTTON, on_click=demo.start, args=(ctx,))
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
    st.write(f"The sea-surface temperature product covers {coverage.start} to {coverage.end} (read from the Copernicus catalogue).")
    suggestion = baseline.suggest_baseline(coverage)
    if suggestion.note:
        st.info(suggestion.note)
    variable = catalog.get(CATALOG_ID)

    _site_map(variable)
    lat = st.text_input("Latitude (degrees north)", key="s1_lat", placeholder="e.g. 43.43")
    lon = st.text_input("Longitude (degrees east)", key="s1_lon", placeholder="e.g. 10.40")
    name = st.text_input("Name of the site", key="s1_name")
    c1, c2 = st.columns(2)
    base_start = c1.number_input("Baseline: first year", value=suggestion.start, step=1, key="s1_bl_start")
    base_end = c2.number_input("Baseline: last year", value=suggestion.end, step=1, key="s1_bl_end")
    st.caption("The baseline is the period whose temperatures define 'normal': the anomaly and the heatwaves are measured "
               "against it (ADR-0014).")
    first_year = st.text_input("First year of your measurements (optional)", key="s1_first_year",
                               help="If your measurements start before the baseline, the download starts earlier, so the lagged "
                                    "temperature of the first months is available.")
    st.caption(f"The temperature of the site is the mean over the sea cells within {BBOX_DELTA} degrees of it and over depth "
               f"{variable.depth_min_m} to {variable.depth_max_m} m (from the catalogue). The download starts early enough "
               f"for lags up to {max_lag_months()} months.")
    labels = variable_labels()
    chosen = st.multiselect(VARIABLES_LABEL, list(labels), key=VARIABLES_KEY,
                            help="Each one is the mean over the sea cells within the same box and over depth 0 to 10 m, one value per "
                                 "month. It is downloaded with the temperature, in the same step, with the same credentials.")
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
        st.form_submit_button("Download the sea-surface temperature", on_click=_on_submit, args=(ctx,))
    _show_result(ctx, inputs.key if inputs is not None else None)
