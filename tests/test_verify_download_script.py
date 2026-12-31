"""The comparison and the expectations of scripts/verify_download.py (the manual check of M1.2 against the
real service), tested on synthetic outputs: the check must flag what the milestone says it must flag."""
import datetime as dt
import importlib.util
import json
import logging
import sys
from pathlib import Path
from urllib.parse import quote, quote_plus

import numpy as np
import pandas as pd
import pytest

from climate_change_on_sea_urchins import catalog, download

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verify_download.py"
spec = importlib.util.spec_from_file_location("verify_download", SCRIPT)
vd = importlib.util.module_from_spec(spec); spec.loader.exec_module(vd)


@pytest.fixture(autouse=True)
def _credentials_to_look_for(monkeypatch):
    """The script allows publication only with both credentials to look for, as in the workflow; the tests that need others set them."""
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "fixture-user-name")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "fixture-pass-word")

PISA = ("error: site 'Pisa' (lat 43.72, lon 10.45): the grid cells around it are land in the product (sst_daily); "
        "the nearest sea cell is at lat 43.7, lon 10.3, about 11 km away. Move the site to the sea, or to that cell.")
SEA = ("error: site 'Anatolia' (lat 39.0, lon 33.0): no sea cell of the product (sst_daily) within about 111 km. The point is "
       "inland, or in a sea the product does not cover although it lies inside the bounding box of its domain; the "
       "product's land/sea mask cannot tell the two apart (both are non-sea cells), so this check does not choose.")


def _write(path, days, values):
    pd.DataFrame({"Datetime": pd.to_datetime(days), "Temperature": values}).to_csv(path, index=False)


def test_compare_uses_only_days_with_a_value_in_both(tmp_path):
    _write(tmp_path / "a.csv", ["2024-01-01", "2024-01-02", "2024-01-03"], [10.0, None, 12.0])
    _write(tmp_path / "b.csv", ["2024-01-01", "2024-01-02", "2024-01-03"], [10.00004, 99.0, 12.0])
    r = vd.compare_series(tmp_path / "a.csv", tmp_path / "b.csv")
    assert r["common_days"] == 2 and r["max_abs_diff"] == pytest.approx(4e-5)


def test_distance_is_read_from_the_message():
    assert vd.nearest_sea_km(PISA) == 11
    assert vd.nearest_sea_km(SEA) is None


def _ok_results():
    return {"livorno": {"returncode": 0, "stderr": "", "stdout": "", "seconds": 60.0},
            "pisa": {"returncode": 1, "stderr": PISA, "stdout": "", "seconds": 5.0},
            "anatolia": {"returncode": 1, "stderr": SEA, "stdout": "", "seconds": 5.0}}


GOOD = {"common_days": 8000, "max_abs_diff": 2e-5}


def test_all_three_as_expected():
    assert vd.check(_ok_results(), GOOD) == []


def test_a_livorno_difference_above_the_limit_is_flagged():
    assert any("Livorno" in f for f in vd.check(_ok_results(), {"common_days": 8000, "max_abs_diff": 3e-4}))


def test_the_inland_point_returning_data_is_flagged():
    r = _ok_results(); r["anatolia"].update(returncode=0, stderr="")
    assert any("RETURNED DATA" in f for f in vd.check(r, GOOD))


def test_pisa_with_the_wrong_distance_or_the_wrong_kind_of_refusal_is_flagged():
    r = _ok_results(); r["pisa"]["stderr"] = PISA.replace("about 11 km", "about 70 km")
    assert any("Pisa" in f for f in vd.check(r, GOOD))
    r = _ok_results(); r["pisa"]["stderr"] = SEA
    assert any("not as a land cell" in f for f in vd.check(r, GOOD))


def test_the_inland_point_with_a_message_that_chooses_is_flagged():
    r = _ok_results(); r["anatolia"]["stderr"] = "error: it is outside the area the product covers"
    assert any("another message" in f for f in vd.check(r, GOOD))


# --- the monthly variables against data/env_copernicus.csv (M1.8) ------------------------------------------------------

CASES = vd.MONTHLY_CASES


def _monthly(path, months, values, column="pH"):
    pd.DataFrame({"Datetime": pd.to_datetime(months), column: values}).to_csv(path, index=False)


def test_the_comparison_can_name_the_column_and_counts_the_months_that_differ(tmp_path):
    _monthly(tmp_path / "a.csv", ["2024-01-01", "2024-02-01", "2024-03-01"], [8.10, 8.11, None])
    _monthly(tmp_path / "b.csv", ["2024-01-01", "2024-02-01", "2024-03-01"], [8.10, 8.1102, 8.2])
    r = vd.compare_series(tmp_path / "a.csv", tmp_path / "b.csv", column="pH")
    assert r["common_days"] == 2 and r["max_abs_diff"] == pytest.approx(2e-4) and r["over_1e-4"] == 1


def test_the_cases_are_the_catalogue_variables_at_livorno_from_the_start_of_the_series():
    assert list(CASES) == ["temperature", "ph", "salinity", "o2", "co2"]
    for key, case in CASES.items():
        assert (case["lat"], case["lon"]) == (43.4278, 10.3956) and case["start"] == "2003-01-01" and case["name"] == f"{key}_livorno"
    assert (CASES["temperature"]["variable"], CASES["temperature"]["column"], CASES["temperature"]["reference_column"]) == ("temperature_monthly", "Temperature_0_10m", "Temperature")
    assert not any("reference_column" in c for k, c in CASES.items() if k != "temperature")       # the others have the file's own name
    assert (CASES["ph"]["variable"], CASES["ph"]["column"]) == ("ph_monthly", "pH")
    assert (CASES["salinity"]["variable"], CASES["salinity"]["column"]) == ("salinity_monthly", "Salinity")
    assert (CASES["o2"]["variable"], CASES["o2"]["column"]) == ("o2_monthly", "O2")
    assert (CASES["co2"]["variable"], CASES["co2"]["column"]) == ("co2_monthly", "CO2")


def test_the_limits_are_one_strict_until_2023_05_and_one_wide_per_variable_from_2023_06():
    # the wide limits are the largest |month-to-month change| of data/env_copernicus.csv, measured 2026-11-28
    # (temperature 5.58, pH 0.0751, salinity 0.7401, oxygen 22.99, CO2 99.58)
    assert vd.MAX_DIFF_UNTIL_SPLIT == 1e-3 and vd.SPLIT_MONTH == "2023-06-01" and vd.MIN_COMMON_MONTHS == 12
    assert {k: c["max_diff_after"] for k, c in CASES.items()} == {"temperature": 5.6, "ph": 0.075, "salinity": 0.74, "o2": 23.0, "co2": 100.0}


def test_the_comparison_is_split_with_may_2023_in_the_first_interval_and_june_2023_in_the_second(tmp_path):
    months = ["2023-04-01", "2023-05-01", "2023-06-01", "2023-07-01", "2023-08-01"]
    _monthly(tmp_path / "a.csv", months, [8.10, 8.10, 8.10, 8.10, 8.10])
    _monthly(tmp_path / "b.csv", months, [8.10, 8.1005, 8.13, 8.10, 8.10])
    r = vd.compare_intervals(tmp_path / "a.csv", tmp_path / "b.csv", "pH")
    assert list(r) == ["until_2023_05", "from_2023_06"]
    first, second = r["until_2023_05"], r["from_2023_06"]
    assert (first["common_days"], second["common_days"]) == (2, 3)
    assert first["max_abs_diff"] == pytest.approx(5e-4) and second["max_abs_diff"] == pytest.approx(0.03)
    assert (first["over_1e-4"], second["over_1e-4"]) == (1, 1)


def _interval(n=40, diff=0.0, over=0):
    return {"common_days": n, "max_abs_diff": diff if n else None, "over_1e-4": over,
            "downloaded_days": 285, "reference_days": 285, "downloaded_end": "2026-09-01"}


@pytest.mark.parametrize("key", ["temperature", "ph", "salinity", "o2", "co2"])
def test_each_interval_has_its_own_limit_and_its_own_failure(key):
    case, ok = CASES[key], {"returncode": 0, "stderr": ""}
    wide = case["max_diff_after"]
    good = {"until_2023_05": _interval(245, 0.99e-3, 3), "from_2023_06": _interval(40, wide * 0.99, 40)}
    assert vd.check_monthly(case, ok, good) == []
    f = vd.check_monthly(case, ok, {**good, "until_2023_05": _interval(245, 1e-3)})
    assert len(f) == 1 and case["column"] in f[0] and "until 2023-05" in f[0]
    f = vd.check_monthly(case, ok, {**good, "from_2023_06": _interval(40, wide)})
    assert len(f) == 1 and case["column"] in f[0] and "from 2023-06" in f[0]
    both = vd.check_monthly(case, ok, {"until_2023_05": _interval(245, 1.0e3), "from_2023_06": _interval(40, 1.0e3)})
    assert len(both) == 2 and "until 2023-05" in both[0] and "from 2023-06" in both[1]


@pytest.mark.parametrize("interval,label", [("until_2023_05", "until 2023-05"), ("from_2023_06", "from 2023-06")])
def test_each_interval_needs_twelve_common_months(interval, label):
    case, ok = CASES["ph"], {"returncode": 0, "stderr": ""}
    good = {"until_2023_05": _interval(), "from_2023_06": _interval()}
    assert vd.check_monthly(case, ok, {**good, interval: _interval(12)}) == []
    for n in (11, 0):
        f = vd.check_monthly(case, ok, {**good, interval: _interval(n)})
        assert len(f) == 1 and label in f[0] and f"only {n} common months" in f[0]


def test_a_monthly_download_that_failed_or_gave_no_series_is_a_failure():
    case = CASES["ph"]
    assert any("pH: download failed" in f for f in vd.check_monthly(case, {"returncode": 1, "stderr": "boom"}, None))
    assert any("pH: no series" in f for f in vd.check_monthly(case, {"returncode": 0, "stderr": ""}, None))


MONTHS = pd.date_range("2021-06-01", periods=48, freq="MS")     # 24 months up to 2023-05 and 24 from 2023-06
REFERENCE = {"Temperature": 18.0, "pH": 8.10, "Salinity": 38.0, "O2": 240.0, "CO2": 400.0}
DOWNLOADED = {"Temperature": "Temperature_0_10m"}      # the name in the downloaded file, when it is not the reference's


def _values(**changes):
    """The reference values on every month; changes[column] = (index of the month, amount added there)."""
    out = {c: [v] * 48 for c, v in REFERENCE.items()}
    for column, (i, amount) in changes.items():
        out[column][i] += amount
    return out


def _fake_run_case(values):
    def run_case(case, out):
        folder = out / case["name"]; folder.mkdir(parents=True, exist_ok=True)
        ok = {"returncode": 0, "stderr": "", "stdout": "", "seconds": 1.0}
        if case["name"] == "livorno":
            _write(folder / "sst_daily.csv", ["2024-01-01"], [10.0])
            return ok
        for c in CASES.values():
            if case["name"] == c["name"]:
                name = c.get("reference_column", c["column"])
                _monthly(folder / f"{c['variable']}.csv", MONTHS, values[name], column=DOWNLOADED.get(name, name))
                return {**ok, "seconds": {"Temperature": 6.0, "pH": 2.0, "Salinity": 3.0, "O2": 4.0, "CO2": 5.0}[name]}
        if case in vd.GLOBAL_CASES + vd.GLOBAL_MONTHLY_CASES:
            _global_series(folder, case)
            return ok
        return {"returncode": 1, "stderr": PISA if case["name"] == "pisa" else SEA, "stdout": "", "seconds": 1.0}
    return run_case


def _global_series(folder, case, value=None, dataset=None):
    """What ccsu-download-sst writes for a case of the global products: the series (a plausible value unless given) and the
    manifest naming the dataset (the global one unless given)."""
    entry = catalog.get(case["variable"])
    chosen = catalog.source_for(entry, case["lat"], case["lon"])
    low, high = vd.PLAUSIBLE[case["variable"]]
    days = pd.date_range("2020-01-01", periods=400, freq="D" if entry.cadence == "P1D" else "MS")
    csv, manifest = download.series_files(case["variable"])
    pd.DataFrame({"Datetime": days, entry.column: (low + high) / 2 if value is None else value}).to_csv(folder / csv, index=False)
    (folder / manifest).write_text(json.dumps({"dataset": {"id": dataset or chosen.dataset_multiyear}, "product": {"id": chosen.product}}))


def _inputs(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _write(tmp_path / "sst.csv", ["2024-01-01"], [10.0])
    pd.DataFrame({"Datetime": MONTHS, **REFERENCE}).to_csv(tmp_path / "env.csv", index=False)


# the grid: 2 depths, 2 latitudes, 2 longitudes with land; the mean at once is 4.25, the update script's (depth, latitude, longitude) 4.625
GRID = np.array([[[1.0, np.nan], [3.0, 5.0]], [[2.0, np.nan], [np.nan, 9.0]]])
AT_ONCE, ONE_DIM = 4.25, 4.625
VARIABLE_COLUMN = {c["variable"]: c.get("reference_column", c["column"]) for c in CASES.values()}


class _FakeClient:
    """Gives, for each month asked, GRID shifted so that its mean at once is the downloaded value of that month (values[column]),
    divided by the catalogue's conversion factor, as the product delivers it."""
    def __init__(self, values, error=None, offset=0.0, keep=None, noise=None, only_error=None):
        self.values, self.error, self.offset, self.calls = values, error, offset, []
        self.keep, self.noise, self.only_error = keep, noise, only_error
        self.successor_calls, self.gone, self.change = [], (), {}

    def versions(self):
        return {"copernicusmarine": "9.9-test"}

    def coverage_of(self, variable):
        dataset = variable.dataset_multiyear
        if "_anfc_" in dataset:
            if dataset in self.gone:
                raise RuntimeError(f"DatasetNotFound {dataset}")
            old = "phy-tem_" in dataset
            return download.Coverage(start=dt.date(2023, 11, 1) if old else dt.date(2024, 11, 1),
                                     end=dt.date(2026, 10, 1) if old else dt.date(2026, 11, 1), version="202511" if old else "202611")
        return download.Coverage(start=dt.date(1987, 1, 1), end=dt.date(2025, 5, 1), version="v-test")

    def successor_cube(self, variable, kw):
        """The same temperature under both identifiers; `change` alters what the successor gives."""
        self.successor_calls.append((variable.dataset_multiyear, variable.id, kw))
        if self.noise:
            print(self.noise)
            logging.getLogger("copernicusmarine").error(self.noise)
        change = self.change if "phy-temp_" in variable.dataset_multiyear else {}
        times = pd.date_range(kw["start"], kw["end"], freq="MS" if variable.cadence == "P1M" else "D")
        if "times" in change:
            times = times[:change["times"]]
        if self.change.get("both_times") is not None:
            times = times[:self.change["both_times"]]
        if "drop" in change:
            times = times.delete(change["drop"])
        values = np.array([GRID + 10.0 + i for i in range(len(times))]).reshape(len(times), *GRID.shape)
        if len(times):
            values[change.get("at", 0), 0, 0, 0] += change.get("one_value", 0.0)
        if change.get("extra_sea"):
            values[:, 0, 0, 1] = 1.0
        if self.change.get("empty") or change.get("no_value"):      # no value under either identifier, or under the successor
            values[:] = np.nan
        both = {k: self.change[f"both_{k}"] for k in ("units", "standard_name") if f"both_{k}" in self.change}
        change = {**change, **both}
        return download.Cube(times=times.to_numpy().astype("datetime64[D]"), depths=np.array([1.0, change.get("depth", 5.0)]),
                             lats=np.array([43.4, change.get("lat", 43.5)]), lons=np.array([10.3, change.get("lon", 10.4)]), values=values,
                             dataset_version=None, units=change.get("units", "degrees_C"),
                             standard_name=change.get("standard_name", "sea_water_potential_temperature"))

    def subset(self, variable, **kw):
        if "_anfc_" in variable.dataset_multiyear:
            return self.successor_cube(variable, kw)
        self.calls.append((variable.id, kw))
        if self.noise:            # what a toolbox could write while downloading
            print(self.noise)
            print(self.noise, file=sys.stderr)
            logging.getLogger("copernicusmarine").error(self.noise)
        if self.error and self.only_error in (None, variable.id):
            raise RuntimeError(self.error)
        months = pd.date_range(kw["start"], kw["end"], freq="MS")
        factor = variable.conversion.factor if variable.conversion else 1.0
        today = pd.Series(self.values[VARIABLE_COLUMN[variable.id]], index=MONTHS)[months]
        blocks = np.stack([GRID - AT_ONCE + (v + self.offset) / factor for v in today])
        return download.Cube(times=months.to_numpy().astype("datetime64[D]"), depths=np.array([1.0, 5.0]),
                             lats=np.array([43.4, 43.5]), lons=np.array([10.3, 10.4]),
                             values=np.where(np.arange(len(months))[:, None, None, None] < (len(months) if self.keep is None else self.keep), blocks, np.nan))


def _main(tmp_path, monkeypatch, values, third=True, client=None):
    _inputs(tmp_path)
    monkeypatch.setattr(vd, "run_case", _fake_run_case(values))
    args = [str(tmp_path / "out"), str(tmp_path / "sst.csv")] + ([str(tmp_path / "env.csv")] if third else [])
    return vd.main(args, client=client or _FakeClient(values)), tmp_path / "out"


def test_main_downloads_every_monthly_variable_and_reports_each_interval(tmp_path, monkeypatch):
    import json
    # the differences the owner measured after May 2023 (oxygen 4.6, CO2 20.3) are inside the wide limits
    code, out = _main(tmp_path, monkeypatch, _values(O2=(30, 4.6), CO2=(40, 20.3)))
    assert code == 0
    text = (out / "summary.md").read_text()
    assert "- every case as expected" in text      # seven cases, not the three of M1.2
    for column, seconds in (("Temperature_0_10m", 6.0), ("pH", 2.0), ("Salinity", 3.0), ("O2", 4.0), ("CO2", 5.0)):
        assert f"### Monthly {column} of Livorno against `data/env_copernicus.csv` (M1.8)" in text
        assert f"- download time: **{seconds} s**" in text
    for wide in ("5.6", "0.075", "0.74", "23.0", "100.0"):
        assert f"| {wide} |" in text
    section = text[text.index("### Monthly O2"):text.index("### Monthly CO2")]
    assert "| until 2023-05 | 24 | 0.0 | 0.001 | 0 |" in section
    assert "| from 2023-06 | 24 | " in section and " | 23.0 | 1 |" in section
    monthly = json.loads((out / "summary.json").read_text())["monthly"]
    assert list(monthly) == ["temperature", "ph", "salinity", "o2", "co2"]
    for key in monthly:
        assert [monthly[key][i]["common_days"] for i in ("until_2023_05", "from_2023_06")] == [24, 24]
    assert monthly["o2"]["from_2023_06"]["max_abs_diff"] == pytest.approx(4.6)
    assert monthly["o2"]["until_2023_05"]["max_abs_diff"] == 0.0


@pytest.mark.parametrize("change,column,failed,silent", [
    ({"Salinity": (23, 2e-3)}, "Salinity", "until 2023-05", "from 2023-06"),       # the last month of the first interval
    ({"Salinity": (24, 0.8)}, "Salinity", "from 2023-06", "until 2023-05"),        # the first month of the second
])
def test_main_fails_naming_the_variable_and_the_interval(tmp_path, monkeypatch, change, column, failed, silent):
    import json
    code, out = _main(tmp_path, monkeypatch, _values(**change))
    failures = json.loads((out / "summary.json").read_text())["failures"]
    assert code == 1 and len(failures) == 1 and failures[0].startswith(f"{column}, {failed}:") and silent not in failures[0]
    assert f"- FAIL: {failures[0]}" in (out / "summary.md").read_text()


def test_without_the_third_argument_no_monthly_variable_is_downloaded_and_the_old_check_is_unchanged(tmp_path, monkeypatch):
    code, out = _main(tmp_path, monkeypatch, _values(), third=False)
    assert code == 0 and "Monthly" not in (out / "summary.md").read_text()
    assert not any((out / c["name"]).exists() for c in CASES.values())


def test_a_monthly_download_that_failed_is_said_in_the_summary_and_fails_the_check(tmp_path, monkeypatch):
    import json
    _inputs(tmp_path)
    good = _fake_run_case(_values())
    monkeypatch.setattr(vd, "run_case", lambda case, out: {"returncode": 1, "stderr": "boom", "stdout": "", "seconds": 2.0} if case["name"] == "salinity_livorno" else good(case, out))
    code = vd.main([str(tmp_path / "out"), str(tmp_path / "sst.csv"), str(tmp_path / "env.csv")], client=_FakeClient(_values()))
    text = (tmp_path / "out" / "summary.md").read_text()
    assert code == 1 and "Monthly Salinity of Livorno (M1.8)" in text and "no comparison (download failed)" in text
    assert any("Salinity: download failed" in f for f in json.loads((tmp_path / "out" / "summary.json").read_text())["failures"])


def test_the_downloaded_temperature_is_compared_with_the_temperature_column_of_the_file_not_with_a_column_of_its_own_name(tmp_path, monkeypatch):
    import json
    code, out = _main(tmp_path, monkeypatch, _values(Temperature=(0, 2e-3)))
    failures = json.loads((out / "summary.json").read_text())["failures"]
    assert code == 1 and len(failures) == 1 and failures[0].startswith("Temperature_0_10m, until 2023-05:"), failures
    assert "### Monthly Temperature_0_10m of Livorno against `data/env_copernicus.csv` (M1.8)" in (out / "summary.md").read_text()


# --- the two means and the file against today's product (data issues, 28/11) --------------------------------------------

def test_the_two_means_of_a_grid_are_the_packages_and_the_update_scripts():
    cube = download.Cube(times=np.array(["2026-02-01"], dtype="datetime64[D]"), depths=np.array([1.0, 5.0]),
                         lats=np.array([43.4, 43.5]), lons=np.array([10.3, 10.4]), values=GRID[None])
    both = vd.reduce_both(cube, 2.0)
    assert list(both.columns) == ["grid_at_once", "grid_one_dim"] and list(both.index) == [pd.Timestamp("2026-02-01")]
    assert both["grid_at_once"].iloc[0] == pytest.approx(2 * AT_ONCE)       # depth by depth over the sea cells, then the depths
    assert both["grid_one_dim"].iloc[0] == pytest.approx(2 * ONE_DIM)       # depth, then latitude, then longitude (3.25 the other way)


def test_the_update_script_still_averages_one_dimension_at_a_time():
    # reduce_both repeats it: if the script changes, the comparison has to be looked at again
    text = (SCRIPT.parent / "fetch_copernicus_update.py").read_text()
    assert ('for dim in [d for d in da.dims if d in ("latitude","longitude","lat","lon","depth","elevation")]:\n'
            '                    da = da.mean(dim=dim)') in text
    assert vd.UPDATE_FROM == "2026-02-01"


def _row(rows, period, what):
    found = [r for r in rows if r["period"] == period and r["what"] == what]
    assert len(found) == 1, rows
    return found[0]


def test_main_reports_for_each_variable_the_two_means_and_the_file_against_today(tmp_path, monkeypatch):
    # today = the reference, except: the file is 0.5 above it on one month before February 2026 and 0.25 above on one month after
    months = pd.date_range("2023-04-01", "2026-05-01", freq="MS")
    monkeypatch.setattr(__import__(__name__), "MONTHS", months)
    values = {c: [v] * len(months) for c, v in REFERENCE.items()}
    env_values = {c: list(v) for c, v in values.items()}
    env_values["O2"][months.get_loc("2023-05-01")] += 100.0      # before June 2023: not in these tables
    env_values["O2"][months.get_loc("2023-06-01")] += 0.5
    env_values["O2"][months.get_loc("2026-02-01")] += 0.25
    _inputs(tmp_path)
    pd.DataFrame({"Datetime": months, **env_values}).to_csv(tmp_path / "env.csv", index=False)
    monkeypatch.setattr(vd, "run_case", _fake_run_case(values))
    client = _FakeClient(values)
    vd.main([str(tmp_path / "out"), str(tmp_path / "sst.csv"), str(tmp_path / "env.csv")], client=client)

    assert [c[0] for c in client.calls] == [c["variable"] for c in CASES.values()]
    kw = client.calls[0][1]
    assert (kw["start"], kw["end"], kw["dataset_version"]) == (dt.date(2026, 2, 1), dt.date(2026, 5, 1), "v-test")
    assert (kw["lat_min"], kw["lat_max"], kw["lon_min"], kw["lon_max"]) == pytest.approx((43.3278, 43.5278, 10.2956, 10.4956))

    report = json.loads((tmp_path / "out" / "summary.json").read_text())["two_means"]
    assert list(report) == ["temperature", "ph", "salinity", "o2", "co2"]
    o2 = report["o2"]
    old = _row(o2, "2023-06 to 2026-01", "file - today, mean at once")
    assert (old["n"], old["max_abs"]) == (32, pytest.approx(0.5)) and old["mean"] == pytest.approx(0.5 / 32)
    d = ONE_DIM - AT_ONCE
    methods = _row(o2, "from 2026-02", "today: update-script mean - mean at once")
    assert (methods["n"], methods["max_abs"], methods["mean"], methods["mean_abs"]) == (4, pytest.approx(d), pytest.approx(d), pytest.approx(d))
    update = _row(o2, "from 2026-02", "file - today, update-script mean")
    assert update["max_abs"] == pytest.approx(d) and update["mean"] == pytest.approx(0.25 / 4 - d)
    assert _row(o2, "from 2026-02", "file - today, mean at once")["max_abs"] == pytest.approx(0.25)
    assert _row(o2, "from 2026-02", "check: grid mean at once - downloaded series")["max_abs"] == pytest.approx(0.0, abs=1e-9)
    # CO2: the grid is in Pa, the conversion of the catalogue is applied to it
    assert _row(report["co2"], "from 2026-02", "check: grid mean at once - downloaded series")["max_abs"] == pytest.approx(0.0, abs=1e-6)

    table = pd.read_csv(tmp_path / "out" / "o2_livorno" / "months.csv", parse_dates=["Datetime"])
    assert list(table.columns) == ["Datetime", "file", "today_at_once", "grid_at_once", "grid_one_dim"]
    assert table["Datetime"].iloc[0] == pd.Timestamp("2023-06-01") and table["Datetime"].iloc[-1] == pd.Timestamp("2026-05-01")
    assert table["grid_one_dim"].isna().sum() == 32
    text = (tmp_path / "out" / "summary.md").read_text()
    assert "### O2: file, today's product and the two means" in text
    assert "| from 2026-02 | today: update-script mean - mean at once | 4 | 0.375 | 0.375 | 0.375 |" in text


def test_a_grid_that_does_not_give_the_downloaded_series_is_a_failure(tmp_path, monkeypatch):
    months = pd.date_range("2025-01-01", periods=18, freq="MS")
    monkeypatch.setattr(__import__(__name__), "MONTHS", months)
    values = {c: [v] * 18 for c, v in REFERENCE.items()}
    code, out = _main(tmp_path, monkeypatch, values, client=_FakeClient(values, offset=2e-3))
    failures = json.loads((out / "summary.json").read_text())["failures"]
    assert code == 1 and any(f.startswith("pH: the grid does not give the downloaded series") for f in failures), failures


def test_a_grid_that_cannot_be_downloaded_is_a_failure_without_the_credentials(tmp_path, monkeypatch):
    months = pd.date_range("2025-01-01", periods=18, freq="MS")
    monkeypatch.setattr(__import__(__name__), "MONTHS", months)
    values = {c: [v] * 18 for c, v in REFERENCE.items()}
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "someone-secret")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "pass-word-secret")
    code, out = _main(tmp_path, monkeypatch, values, client=_FakeClient(values, error="denied someone-secret pass-word-secret"))
    failures = json.loads((out / "summary.json").read_text())["failures"]
    mine = [f for f in failures if "two means" in f]
    assert code == 1 and len(mine) == 5 and all("***" in f and "secret" not in f for f in mine), failures


# --- nothing is published unless the outputs were checked ---------------------------------------------------------------

USER, PASSWORD = "someone@example.org", 'p"ss w&rd\\x'


def _leaking_run_case(content):
    def run_case(case, out):
        folder = out / case["name"]; folder.mkdir(parents=True, exist_ok=True)
        if case["name"] == "pisa":
            (folder / "toolbox.bin").write_bytes(content)
        return _fake_run_case(_values())(case, out)
    return run_case


def _published(tmp_path, monkeypatch, run_case):
    _inputs(tmp_path)
    monkeypatch.setattr(vd, "run_case", run_case)
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", USER)
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", PASSWORD)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "gh_summary"))
    code = vd.main([str(tmp_path / "out"), str(tmp_path / "sst.csv")], client=_FakeClient(_values()))
    out = tmp_path / "gh_output"
    return code, out.read_text() if out.exists() else "", (tmp_path / "gh_summary").exists()


@pytest.mark.parametrize("content", [
    PASSWORD.encode(), USER.encode(), b"\x00\xff" + PASSWORD.encode() + b"\xfe",
    json.dumps(PASSWORD).encode(), repr(PASSWORD).encode(), quote(PASSWORD, safe="").encode(), quote_plus(PASSWORD).encode(),
    quote(USER, safe="").encode(),
], ids=["password", "username", "binary", "json", "repr", "url", "url-plus", "url-username"])
def test_a_credential_in_any_output_keeps_everything_unpublished(tmp_path, monkeypatch, content):
    code, output, summary = _published(tmp_path, monkeypatch, _leaking_run_case(b"before " + content + b" after"))
    assert code == 2 and "publish" not in output and not summary


@pytest.mark.parametrize("expected", [0, 1])
def test_checked_outputs_are_published_whether_the_expectations_are_met_or_not(tmp_path, monkeypatch, expected):
    good = _leaking_run_case(b"nothing here")
    def run_case(case, out):
        r = good(case, out)
        return {**r, "returncode": 0, "stderr": ""} if expected and case["name"] == "anatolia" else r
    code, output, summary = _published(tmp_path, monkeypatch, run_case)
    assert code == expected and output == "publish=true\n" and summary


def test_a_script_that_stops_before_the_check_publishes_nothing(tmp_path, monkeypatch):
    def run_case(case, out):
        raise RuntimeError("stopped")
    with pytest.raises(RuntimeError):
        _published(tmp_path, monkeypatch, run_case)
    assert not (tmp_path / "gh_output").exists()


# --- after the independent review (28/11) ------------------------------------------------------------------------------

def _long(monkeypatch, start, periods):
    months = pd.date_range(start, periods=periods, freq="MS")
    monkeypatch.setattr(__import__(__name__), "MONTHS", months)
    return months, {c: [v] * periods for c, v in REFERENCE.items()}


def _report(out):
    return json.loads((out / "summary.json").read_text())


def test_the_analysis_forecast_months_of_the_file_are_on_a_row_of_their_own(tmp_path, monkeypatch):
    assert vd.ANFC_MONTHS == {"o2": ("2026-09-01",), "ph": ("2026-09-01",), "co2": ("2026-09-01",)}
    months, values = _long(monkeypatch, "2025-01-01", 22)                          # to 2026-10: 9 months from 2026-02
    env = {c: list(v) for c, v in values.items()}
    env["O2"][months.get_loc("2026-09-01")] += 3.0
    _inputs(tmp_path)
    pd.DataFrame({"Datetime": months, **env}).to_csv(tmp_path / "env.csv", index=False)
    monkeypatch.setattr(vd, "run_case", _fake_run_case(values))
    vd.main([str(tmp_path / "out"), str(tmp_path / "sst.csv"), str(tmp_path / "env.csv")], client=_FakeClient(values))
    o2 = _report(tmp_path / "out")["two_means"]["o2"]
    d = ONE_DIM - AT_ONCE
    for what in ("file - today, update-script mean", "file - today, mean at once"):
        r = _row(o2, "from 2026-02", what)
        assert r["n"] == 8 and r["max_abs"] <= d + 1e-9, r                           # September is not in it
    own = _row(o2, "from 2026-02", "file (analysis-forecast months) - today, update-script mean")
    assert own["n"] == 1 and own["max_abs"] == pytest.approx(3.0 - d)
    assert _row(o2, "from 2026-02", "today: update-script mean - mean at once")["n"] == 9      # computed on today's grid: all months
    temperature = _report(tmp_path / "out")["two_means"]["temperature"]
    assert not [r for r in temperature if "analysis-forecast" in r["what"]]
    assert _row(temperature, "from 2026-02", "file - today, mean at once")["n"] == 9
    text = (tmp_path / "out" / "summary.md").read_text()
    section = text[text.index("### O2: "):text.index("### CO2: ")]
    assert "- months the update job took from the analysis-forecast product (its logs): 2026-09" in section


def test_the_report_says_which_product_today_is_and_which_months_of_the_file_it_cannot_compare(tmp_path, monkeypatch):
    months, values = _long(monkeypatch, "2022-01-01", 56)                          # today ends in 2026-08
    _inputs(tmp_path)
    longer = pd.date_range("2022-01-01", periods=57, freq="MS")                     # the file goes to 2026-09
    pd.DataFrame({"Datetime": longer, **REFERENCE}).to_csv(tmp_path / "env.csv", index=False)
    monkeypatch.setattr(vd, "run_case", _fake_run_case(values))
    code = vd.main([str(tmp_path / "out"), str(tmp_path / "sst.csv"), str(tmp_path / "env.csv")], client=_FakeClient(values))
    assert code == 0
    about = _report(tmp_path / "out")["two_means_about"]
    assert about["co2"] == {"dataset": "cmems_mod_med_bgc-co2_my_4.2km_P1M-m", "version": "v-test", "last_month": "2026-08",
                            "unit": catalog.get("co2_monthly").unit_analysis, "toolbox": "9.9-test", "not_compared": ["2026-09"]}
    assert about["temperature"]["dataset"] == "cmems_mod_med_phy-temp_my_4.2km_P1M-m"
    text = (tmp_path / "out" / "summary.md").read_text()
    section = text[text.index("### CO2: "):]
    assert ("- today: `cmems_mod_med_bgc-co2_my_4.2km_P1M-m` version `v-test` (multiyear only), last month 2026-08; "
            f"unit {catalog.get('co2_monthly').unit_analysis}; copernicusmarine 9.9-test") in section
    assert "- months of the file from 2026-02 not compared (no value today): 2026-09" in section
    assert "**mean at once**: the sea cells of the box at each depth, then the depths" in text
    assert "**update-script mean**: depth, then latitude, then longitude" in text
    assert "The `from 2023-06` row of the tables above also covers the months written by the update script" in text


@pytest.mark.parametrize("keep", [0, 3])
def test_a_grid_that_lacks_months_is_a_failure(tmp_path, monkeypatch, keep):
    _, values = _long(monkeypatch, "2022-01-01", 54)                               # to 2026-06: 5 months from 2026-02
    code, out = _main(tmp_path, monkeypatch, values, client=_FakeClient(values, keep=keep))
    failures = _report(out)["failures"]
    assert code == 1 and f"pH: the grid gives {keep} of the 5 months from 2026-02" in failures, failures
    assert len(failures) == 5


def test_a_grid_that_fails_keeps_what_does_not_need_it(tmp_path, monkeypatch):
    _, values = _long(monkeypatch, "2022-01-01", 54)
    client = _FakeClient(values, error="boom", only_error="co2_monthly")
    code, out = _main(tmp_path, monkeypatch, values, client=client)
    report = _report(out)
    assert code == 1 and len(report["failures"]) == 1 and report["failures"][0].startswith("CO2: the two means from 2026-02")
    co2 = report["two_means"]["co2"]
    assert _row(co2, "2023-06 to 2026-01", "file - today, mean at once")["n"] == 32
    assert _row(co2, "from 2026-02", "today: update-script mean - mean at once")["n"] == 0
    assert report["two_means_about"]["co2"]["version"] is None
    table = pd.read_csv(out / "co2_livorno" / "months.csv")
    assert len(table) == 37 and table["grid_at_once"].isna().all() and table["file"].notna().all()


def test_what_the_download_writes_while_it_runs_in_this_process_is_discarded(tmp_path, monkeypatch, capsys):
    import io
    _, values = _long(monkeypatch, "2022-01-01", 54)
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    logging.getLogger("copernicusmarine").addHandler(handler)
    try:
        code, _ = _main(tmp_path, monkeypatch, values, client=_FakeClient(values, noise="TOOLBOX-NOISE"))
    finally:
        logging.getLogger("copernicusmarine").removeHandler(handler)
    seen = capsys.readouterr()
    assert code == 0 and "TOOLBOX-NOISE" not in seen.out + seen.err + buffer.getvalue()
    assert "## Download check" in seen.out                       # the report itself is still printed
    assert logging.root.manager.disable == logging.NOTSET        # and logging is back as it was


def test_a_credential_that_is_only_in_the_report_keeps_everything_unpublished(tmp_path, monkeypatch):
    good = _fake_run_case(_values())
    def run_case(case, out):
        r = good(case, out)
        return {**r, "stderr": r["stderr"] + " " + PASSWORD} if case["name"] == "pisa" else r
    code, output, summary = _published(tmp_path, monkeypatch, run_case)
    assert code == 2 and "publish" not in output and not summary


@pytest.mark.parametrize("missing", ["COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD"])
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "absent"])
def test_without_both_credentials_nothing_is_published(tmp_path, monkeypatch, missing, empty):
    monkeypatch.setenv(missing, "") if empty else monkeypatch.delenv(missing)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "gh_summary"))
    _inputs(tmp_path)
    monkeypatch.setattr(vd, "run_case", _fake_run_case(_values()))
    assert vd.main([str(tmp_path / "out"), str(tmp_path / "sst.csv")], client=_FakeClient(_values())) == 2
    assert not (tmp_path / "gh_output").exists() and not (tmp_path / "gh_summary").exists()


# --- the global products (ADR-0026) -------------------------------------------------------------------------------------

def test_the_global_cases_are_the_black_sea_the_atlantic_and_the_pacific_and_take_the_global_products():
    assert [(c["name"], c["lat"], c["lon"], c["variable"]) for c in vd.GLOBAL_CASES] == [
        ("mar_nero", 43.0, 31.0, "sst_daily"), ("atlantico", 38.5, -9.6, "sst_daily"), ("pacifico", 36.6, -122.2, "sst_daily")]
    assert [c["variable"] for c in vd.GLOBAL_MONTHLY_CASES] == [c["variable"] for c in CASES.values()]
    for case in vd.GLOBAL_CASES + vd.GLOBAL_MONTHLY_CASES:
        entry = catalog.get(case["variable"])
        assert catalog.source_for(entry, case["lat"], case["lon"]) is not entry          # not the Mediterranean product
    assert ("anatolia", 39.0, 33.0) in [(c["name"], c["lat"], c["lon"]) for c in vd.CASES]
    assert catalog.source_for(catalog.get("sst_daily"), 39.0, 33.0) is catalog.get("sst_daily")       # inside the box, not excluded


@pytest.mark.parametrize("change, expected", [
    (dict(value=288.15), "outside the plausible"),                                     # left in kelvin
    (dict(dataset="cmems_mod_med_phy-temp_my_4.2km_P1D-m"), "not from the global dataset"),
])
def test_a_global_case_from_the_wrong_dataset_or_in_the_wrong_unit_is_a_failure(tmp_path, change, expected):
    case = vd.GLOBAL_CASES[2]
    (tmp_path / case["name"]).mkdir()
    _global_series(tmp_path / case["name"], case, **change)
    failures, stats = vd.check_global(case, {"returncode": 0, "stderr": ""}, tmp_path)
    assert len(failures) == 1 and expected in failures[0] and failures[0].startswith("Pacifico (sst_daily)")
    _global_series(tmp_path / case["name"], case)
    assert vd.check_global(case, {"returncode": 0, "stderr": ""}, tmp_path) == ([], {**stats, "min": 16.5, "max": 16.5,
                                                                                    "dataset": "METOFFICE-GLO-SST-L4-REP-OBS-SST"})


def test_a_global_case_that_failed_or_has_too_few_values_is_a_failure(tmp_path):
    case = vd.GLOBAL_MONTHLY_CASES[1]
    assert vd.check_global(case, {"returncode": 1, "stderr": "boom"}, tmp_path) == (["Atlantico (ph_monthly): download failed (boom)"], None)
    (tmp_path / case["name"]).mkdir()
    _global_series(tmp_path / case["name"], case, value=float("nan"))
    [failure] = vd.check_global(case, {"returncode": 0, "stderr": ""}, tmp_path)[0]
    assert "only 0 values" in failure


def test_main_runs_the_global_cases_and_the_monthly_ones_only_with_the_third_argument(tmp_path, monkeypatch):
    code, out = _main(tmp_path, monkeypatch, _values())
    report = _report(out)
    assert code == 0 and list(report["global"]) == [c["name"] for c in vd.GLOBAL_CASES + vd.GLOBAL_MONTHLY_CASES]
    text = (out / "summary.md").read_text()
    assert "### Global products (ADR-0026)" in text and "| Pacifico (36.6, -122.2) | sst_daily | 0 |" in text
    assert "`cmems_mod_glo_bgc_my_0.25deg_P1M-m`" in text and "### Anatolia (39.0, 33.0)" in text
    code, out = _main(tmp_path / "second", monkeypatch, _values(), third=False)
    assert code == 0 and list(_report(out)["global"]) == [c["name"] for c in vd.GLOBAL_CASES]


def test_the_two_means_of_a_grid_apply_the_whole_conversion_of_the_catalogue(monkeypatch):
    cube = download.Cube(times=np.array(["2026-02-01"], dtype="datetime64[D]"), depths=np.array([1.0, 5.0]),
                         lats=np.array([43.4, 43.5]), lons=np.array([10.3, 10.4]), values=GRID[None])
    both = vd.reduce_both(cube, 2.0, -273.15)
    assert both["grid_at_once"].iloc[0] == pytest.approx(2 * AT_ONCE - 273.15)
    assert both["grid_one_dim"].iloc[0] == pytest.approx(2 * ONE_DIM - 273.15)
    seen = []
    monkeypatch.setattr(vd, "reduce_both", lambda cube, factor, offset=0.0: seen.append((factor, offset)) or pd.DataFrame())
    sst = catalog.get("sst_daily")
    kelvin = sst.model_copy(update={"conversion": catalog.KELVIN_TO_CELSIUS})
    monkeypatch.setitem(catalog.CATALOG, "sst_daily", kelvin)

    class Client:
        def coverage_of(self, variable):
            return download.Coverage(start=dt.date(1987, 1, 1), end=dt.date(2026, 9, 30), version="v")

        def subset(self, variable, **kw):
            return cube
    vd.grid_means({"variable": "sst_daily", "lat": 43.4278, "lon": 10.3956}, Client(), download.Credentials("u", "p"), "2026-03-01")
    assert seen == [(1.0, -273.15)]


# --- the successor of the analysis-forecast temperature (issue #88, 29/11) ----------------------------------------------

BEFORE = dt.date(2026, 12, 1)
CREDS = download.Credentials("fixture-user-name", "fixture-pass-word")


def _successor(key, change=None, gone=(), today=BEFORE):
    client = _FakeClient(_values())
    client.change, client.gone = change or {}, gone
    report = vd.compare_successor(key, client, CREDS, today)
    return report, vd.check_successor(key, report, today), client


def test_the_successor_cases_are_the_two_temperatures_against_the_retiring_identifiers():
    assert vd.RETIRING == {"temperature_monthly": "cmems_mod_med_phy-tem_anfc_4.2km_P1M-m",
                           "sst_daily": "cmems_mod_med_phy-tem_anfc_4.2km_P1D-m"}
    assert vd.RETIRED_ON == dt.date(2027, 1, 12) and vd.MIN_COMMON_TIMES == {"temperature_monthly": 12, "sst_daily": 365}


def test_the_limit_on_the_values_is_the_wide_one_of_adr_0021():
    # D1b, 31/12, by delegation of the owner: the largest change between consecutive times of the file the script writes
    # (data/env_copernicus.csv 5.58 degC, data/sst_daily.csv 3.55 degC), rounded up; the monthly one is ADR-0021's for the temperature
    assert vd.SUCCESSOR_MAX_DIFF == {"temperature_monthly": 5.6, "sst_daily": 3.6}
    assert vd.SUCCESSOR_MAX_DIFF["temperature_monthly"] == vd.MONTHLY_CASES["temperature"]["max_diff_after"]


@pytest.mark.parametrize("key,step,common", [("temperature_monthly", "M", 24), ("sst_daily", "D", 700)])
def test_both_identifiers_are_downloaded_on_the_box_the_catalogue_depths_and_the_common_period(key, step, common):
    report, failures, client = _successor(key)
    assert failures == [], failures
    variable = catalog.get(key)
    assert [c[:2] for c in client.successor_calls] == [(vd.RETIRING[key], key), (variable.dataset_analysis_forecast, key)]
    for (_, _, kw), version in zip(client.successor_calls, ("202511", "202611")):
        assert (kw["start"], kw["end"], kw["dataset_version"]) == (dt.date(2024, 11, 1), dt.date(2026, 10, 1), version)
        assert (kw["lat_min"], kw["lat_max"], kw["lon_min"], kw["lon_max"]) == pytest.approx((43.3278, 43.5278, 10.2956, 10.4956))
    assert (report["old"]["dataset"], report["new"]["dataset"]) == (vd.RETIRING[key], variable.dataset_analysis_forecast)
    assert (report["old"]["version"], report["new"]["version"]) == ("202511", "202611")
    assert report["new"]["units"] == "degrees_C" and report["new"]["depths"] == [1.0, 5.0]
    c = report["comparison"]
    assert c["common_times"] >= common and c["same_grid"] and c["mask_differs"] == 0
    assert (c["max_abs_cell"], c["max_abs_box"], c["mean_box"]) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("sign", [1, -1])
def test_one_value_that_differs_is_measured_cell_and_box(sign):
    report, failures, _ = _successor("temperature_monthly", {"one_value": sign * 0.3, "at": 3})
    c = report["comparison"]
    # month 3: depth 1 has three sea cells, so its mean moves by 0.1 and the mean of the two depths by 0.05; 24 months
    assert c["max_abs_cell"] == pytest.approx(0.3) and c["max_abs_box"] == pytest.approx(0.05)
    assert c["mean_box"] == pytest.approx(sign * 0.05 / 24)             # new - old, with its sign
    assert c["max_abs_cell_at"] == "2025-02-01"
    assert failures == [], failures                                     # reported, below the wide limit


@pytest.mark.parametrize("key,cell,fails", [
    ("temperature_monthly", 33.0, False), ("temperature_monthly", 34.0, True),       # box mean 5.5 and 5.67 against 5.6
    ("sst_daily", 21.0, False), ("sst_daily", 22.0, True),                           # box mean 3.5 and 3.67 against 3.6
])
def test_only_a_box_mean_that_differs_by_the_wide_limit_or_more_fails(key, cell, fails):
    report, failures, _ = _successor(key, {"one_value": -cell, "at": 2})
    box = report["comparison"]["max_abs_box"]
    assert box == pytest.approx(cell / 6)
    expected = [f"{key}, successor: max |diff| of the box mean {box:.3g} is not below {vd.SUCCESSOR_MAX_DIFF[key]}"]
    assert failures == (expected if fails else []), failures


def test_a_box_mean_that_differs_by_exactly_the_limit_fails(monkeypatch):
    monkeypatch.setitem(vd.SUCCESSOR_MAX_DIFF, "temperature_monthly", 0.5)
    report, failures, _ = _successor("temperature_monthly", {"one_value": -3.0, "at": 0})       # box means 14.25 and 13.75, exactly
    assert report["comparison"]["max_abs_box"] == 0.5
    assert failures == ["temperature_monthly, successor: max |diff| of the box mean 0.5 is not below 0.5"], failures


@pytest.mark.parametrize("change,said", [
    ({"units": "K"}, "units differ"),
    ({"standard_name": "sea_water_temperature"}, "standard names differ"),
    ({"depth": 6.0}, "grids differ"),
    ({"lon": 10.45}, "grids differ"),
    ({"lat": 43.55}, "grids differ"),
    ({"extra_sea": True}, "sea cells"),
    ({"times": 5}, "only 5 common times"),
    ({"times": 0}, "only 0 common times"),
    ({"empty": True}, "no value to compare"),
    ({"drop": 3}, "1 times are there for one identifier only"),
    ({"both_units": None}, "the new identifier gives units None"),
    ({"both_standard_name": None}, "the new identifier gives standard name None"),
])
def test_what_makes_the_successor_another_product_is_a_failure(change, said):
    _, failures, _ = _successor("temperature_monthly", change)
    assert any(said in f and f.startswith("temperature_monthly, successor:") for f in failures), failures


def test_a_successor_that_cannot_be_downloaded_is_a_failure_at_any_date():
    new = catalog.get("sst_daily").dataset_analysis_forecast
    for today in (BEFORE, dt.date(2027, 3, 1)):
        report, failures, _ = _successor("sst_daily", gone=(new,), today=today)
        assert any(f.startswith("sst_daily, successor: the new identifier could not be downloaded") for f in failures), failures


def test_the_retiring_identifier_may_be_gone_only_from_the_retirement_date():
    old = vd.RETIRING["temperature_monthly"]
    report, failures, _ = _successor("temperature_monthly", gone=(old,), today=dt.date(2027, 1, 11))
    assert any("the retiring identifier could not be downloaded" in f for f in failures), failures
    report, failures, client = _successor("temperature_monthly", gone=(old,), today=dt.date(2027, 1, 12))
    assert failures == [] and report["comparison"] is None and report["new"]["units"] == "degrees_C"
    assert [c[0] for c in client.successor_calls] == [catalog.get("temperature_monthly").dataset_analysis_forecast]


@pytest.mark.parametrize("change,said", [
    ({"units": "K"}, "the new identifier gives units K"),
    ({"standard_name": "sea_water_temperature"}, "the new identifier gives standard name sea_water_temperature"),
    ({"no_value": True}, "the new identifier gives no value"),
    ({"times": 5}, "the new identifier gives only 5 times"),
    ({"times": 0}, "the new identifier gives only 0 times"),
])
def test_after_the_retirement_the_successor_is_still_checked_on_its_own(change, said):
    _, failures, _ = _successor("temperature_monthly", change, gone=(vd.RETIRING["temperature_monthly"],), today=dt.date(2027, 3, 1))
    assert any(said in f and f.startswith("temperature_monthly, successor:") for f in failures), failures


@pytest.mark.parametrize("key", ["temperature_monthly", "sst_daily"])
def test_the_comparison_stops_at_yesterday_forecast_days_are_not_compared(key):
    _, _, client = _successor(key, today=dt.date(2026, 5, 15))
    assert [c[2]["end"] for c in client.successor_calls] == [dt.date(2026, 5, 14)] * 2


def test_the_report_gives_each_identifiers_coverage_and_the_time_of_the_largest_difference(tmp_path, monkeypatch):
    client = _FakeClient(_values())
    client.change = {"one_value": 0.3}
    _, out = _main(tmp_path, monkeypatch, _values(), client=client)
    r = _report(out)["successor"]["temperature_monthly"]
    assert (r["old"]["coverage"], r["new"]["coverage"]) == ("2023-11-01 to 2026-10-01", "2024-11-01 to 2026-11-01")
    text = (out / "summary.md").read_text()
    assert "| 2023-11-01 to 2026-10-01 |" in text and "| 0.3 | 2024-11-01 |" in text


def test_main_reports_the_successor_cases_and_fails_on_them(tmp_path, monkeypatch):
    client = _FakeClient(_values())
    client.change = {"units": "K"}
    code, out = _main(tmp_path, monkeypatch, _values(), client=client)
    report = _report(out)
    assert code == 1 and list(report["successor"]) == ["temperature_monthly", "sst_daily"]
    assert [f for f in report["failures"] if "successor" in f] == [
        f"{k}, successor: {said}" for k in report["successor"]
        for said in ("the new identifier gives units K (expected degrees_C)", "units differ (degrees_C, K)")]
    text = (out / "summary.md").read_text()
    assert "## Analysis-forecast temperature: the successor identifier (issue #88)" in text
    assert "- FAIL: sst_daily, successor: the new identifier gives units K" in text
    new = catalog.get("temperature_monthly").dataset_analysis_forecast
    assert f"`{new}`" in text and f"`{vd.RETIRING['temperature_monthly']}`" in text and "- FAIL: sst_daily, successor: units differ" in text


def test_main_says_every_case_is_as_expected_with_identical_successors(tmp_path, monkeypatch):
    code, out = _main(tmp_path, monkeypatch, _values())
    text = (out / "summary.md").read_text()
    assert code == 0 and "| sst_daily |" in text and "- every case as expected" in text


def test_without_the_third_argument_the_successor_cases_do_not_run(tmp_path, monkeypatch):
    client = _FakeClient(_values())
    code, out = _main(tmp_path, monkeypatch, _values(), third=False, client=client)
    assert code == 0 and client.successor_calls == [] and "successor identifier" not in (out / "summary.md").read_text()


def test_the_summary_shows_the_measured_differences(tmp_path, monkeypatch):
    client = _FakeClient(_values())
    client.change = {"one_value": 0.3}
    code, out = _main(tmp_path, monkeypatch, _values(), client=client)
    text = (out / "summary.md").read_text()
    assert code == 0 and "| temperature_monthly | 24 | 0 | 2024-11-01 | 2026-10-01 | True | 0 | 120 | 0.3 | 2024-11-01 | 0.05 | 0.002083 |" in text
    assert "limit on the box mean temperature_monthly 5.6, sst_daily 3.6 (provisional)" in text
    assert _report(out)["successor"]["temperature_monthly"]["comparison"]["values_compared"] == 120      # 24 months x 5 sea values


def test_the_error_of_a_successor_download_does_not_carry_the_credentials(tmp_path, monkeypatch):
    class Denied(_FakeClient):
        def successor_cube(self, variable, kw):
            raise RuntimeError("denied fixture-user-name fixture-pass-word")
    code, out = _main(tmp_path, monkeypatch, _values(), client=Denied(_values()))
    failures = [f for f in _report(out)["failures"] if "successor" in f]
    assert code == 1 and failures and all("***" in f and "fixture-pass" not in f for f in failures), failures
