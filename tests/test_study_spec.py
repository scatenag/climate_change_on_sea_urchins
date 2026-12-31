"""
Tests for the declarative study specification (study_spec.py) -- the
contract V2.1 introduces. Written before config.py's inversion, per
CLAUDE.md's "test prima dell'implementazione per ogni contratto o
interfaccia nuova".
"""
import textwrap
from pathlib import Path

import pytest
import yaml

from climate_change_on_sea_urchins import catalog
from climate_change_on_sea_urchins.study_spec import (
    StudySpec, StudySpecError, export_schema, load_study,
)

EXAMPLE = Path(__file__).parent.parent / "examples" / "livorno_paracentrotus" / "study.yaml"


def test_loads_the_livorno_example():
    spec = load_study(EXAMPLE)
    assert isinstance(spec, StudySpec)
    assert len(spec.sites) == 1
    assert len(spec.responses) == 1


def test_site_matches_current_config_values():
    import config
    site = load_study(EXAMPLE).sites[0]
    assert site.lat == config.SITE_LAT
    assert site.lon == config.SITE_LON
    assert site.name == config.SITE_NAME
    assert site.bbox_delta == config.BBOX_DELTA


def test_response_sheet_id_matches_current_config():
    import config
    response = load_study(EXAMPLE).responses[0]
    assert response.source.sheet_id == config.EC50_SHEET_ID
    assert config.EC50_EXPORT_URL == (
        f"https://docs.google.com/spreadsheets/d/{config.EC50_SHEET_ID}/export?format=csv"
    )


def test_response_column_map_is_explicit_not_deduced():
    # note-dati-sorgente.md: pos/neg are NOT controls -- the mapping must be
    # explicit (date/value/ci_low/ci_high), never inferred from column names.
    cm = load_study(EXAMPLE).responses[0].source.column_map
    assert cm.date == "DATE"
    assert cm.value == "EC50"
    assert cm.ci_low == "LL"
    assert cm.ci_high == "UL"


def test_response_source_temporal_resolution_declared():
    source = load_study(EXAMPLE).responses[0].source
    assert source.temporal_resolution == "month"


def test_response_control_columns_are_per_trial_not_a_separate_series():
    controls = load_study(EXAMPLE).responses[0].source.control_columns
    assert controls is not None
    assert len(controls) == 3


def test_response_aggregation_is_distinct_from_source():
    # The per-trial source and the period-level aggregation are two
    # different representations: n_assays exists only in the aggregation,
    # control_columns only in the source.
    response = load_study(EXAMPLE).responses[0]
    assert response.aggregation.period == "month"
    assert response.aggregation.method == "mean"
    assert response.aggregation.count_field == "n_assays"
    assert not hasattr(response.source, "count_field")
    assert not hasattr(response.aggregation, "control_columns")


def test_response_adverse_direction_is_decrease_for_ec50():
    # Lower EC50 = more sensitive = worse -- adverse_direction says which
    # way the value moves when things get worse, not "higher/lower is
    # better" (that flips meaning depending on who's asking).
    assert load_study(EXAMPLE).responses[0].adverse_direction == "decrease"


def test_response_unit_is_microgram_per_liter():
    # The manuscript reports 46.54 ug/L. dashboard.py labeled it mg/L until
    # issue #3 -- a factor-1000 labeling bug, never the source of truth.
    assert load_study(EXAMPLE).responses[0].unit == "ug/L"


def test_response_nature_is_not_biomarker():
    assert load_study(EXAMPLE).responses[0].nature == "population_proxy"


def test_response_split_date_matches_common_split_date():
    # docs/adr/0001: SPLIT_DATE is a regime-shift estimate for THIS response
    # series, so it lives per-response, not as a bare module constant.
    assert load_study(EXAMPLE).responses[0].split_date == "2016-06-01"


def test_study_data_dir_resolves_to_the_repo_data_directory():
    # Relative to the study.yaml's own location, resolved to an absolute
    # path by load_study() -- for Livorno this is today's data/, so nothing
    # moves and the auto-update workflow is unaffected.
    resolved = Path(load_study(EXAMPLE).data_dir)
    assert resolved.is_absolute()
    assert resolved == (Path(__file__).parent.parent / "data").resolve()


def test_study_data_dir_must_exist(tmp_path):
    bad = tmp_path / "study.yaml"
    bad.write_text(EXAMPLE.read_text().replace("data_dir: ../../data", "data_dir: ../../no-such-dir"))
    with pytest.raises(StudySpecError, match="data_dir"):
        load_study(bad)


def test_study_mhw_climatology_baseline():
    # A scientific choice (Hobday et al. 2016 baseline period), not a code
    # default -- CLAUDE.md invariant #6.
    clim = load_study(EXAMPLE).mhw_climatology
    assert clim.baseline_start_year == 2003
    assert clim.baseline_end_year == 2012


def test_response_label_matches_ec50_for_output_identity():
    # Invariant #4 (CLAUDE.md): artifact identity (results/ CSV headers,
    # dashboard labels) is derived from the spec, never a hardcoded literal.
    # For Livorno this equals "EC50", so existing outputs stay byte-identical
    # once modules read it from here instead of the string "EC50".
    assert load_study(EXAMPLE).responses[0].label == "EC50"


def test_missing_file_raises_study_spec_error_not_a_bare_traceback(tmp_path):
    with pytest.raises(StudySpecError, match="no such file"):
        load_study(tmp_path / "does_not_exist.yaml")


def test_rejects_malformed_yaml_with_line_number(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\n  bad_indent: [1, 2\n")
    with pytest.raises(StudySpecError, match=r"line \d+"):
        load_study(bad)


def test_rejects_missing_required_field_with_field_path(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(textwrap.dedent("""\
        id: x
        description: y
        sites:
          - id: s1
            lat: 1.0
            lon: 2.0
            name: n
            # bbox_delta missing on purpose
        responses: []
    """))
    with pytest.raises(StudySpecError, match=r"bbox_delta"):
        load_study(bad)


def test_json_schema_exports_without_error():
    schema = StudySpec.model_json_schema()
    assert schema["title"] == "StudySpec"


def test_export_schema_writes_file(tmp_path):
    out = tmp_path / "study.schema.json"
    export_schema(out)
    assert out.exists()
    assert '"title": "StudySpec"' in out.read_text()


def test_committed_schema_is_up_to_date():
    """docs/schema/study.schema.json is a committed, static export -- guard
    against it silently going stale the next time a field changes."""
    import json
    committed = Path(__file__).parent.parent / "docs" / "schema" / "study.schema.json"
    assert json.loads(committed.read_text()) == StudySpec.model_json_schema()


# --- which temperature the analyses read (ADR-0022) ---------------------------------------------------------------

DECLARED = "  environment_id: medsea-temperature\n  missing_months: daily_sst_monthly_mean\n"


def _with_covariate(tmp_path, block: str):
    text = EXAMPLE.read_text().replace("data_dir: ../../data", f"data_dir: {EXAMPLE.parent.parent.parent / 'data'}")
    assert text.count("temperature_covariate:\n" + DECLARED) == 1
    p = tmp_path / "study.yaml"
    p.write_text(text.replace("temperature_covariate:\n" + DECLARED, block))
    return p


def test_livorno_declares_the_monthly_0_10_m_temperature_as_the_covariate():
    spec = load_study(EXAMPLE)
    chosen = spec.temperature_covariate
    assert (chosen.environment_id, chosen.missing_months) == ("medsea-temperature", "daily_sst_monthly_mean")
    entry = next(e for e in spec.environment if e.id == chosen.environment_id)
    from climate_change_on_sea_urchins import catalog
    monthly = catalog.get("temperature_monthly")
    assert (entry.dataset, entry.variable) == (monthly.dataset_multiyear, monthly.variable)      # the 0-10 m product, not the daily SST
    assert entry.dataset != catalog.get("sst_daily").dataset_multiyear


@pytest.mark.parametrize("block,message", [
    ("temperature_covariate:\n  environment_id: nope\n  missing_months: daily_sst_monthly_mean\n", "environment does not list"),
    ("temperature_covariate:\n  environment_id: medsea-salinity\n  missing_months: daily_sst_monthly_mean\n", "monthly sea-water temperature"),
    ("temperature_covariate:\n  environment_id: medsea-temperature\n  missing_months: zero\n", "missing_months"),
    ("temperature_covariate:\n  environment_id: medsea-temperature\n", "missing_months"),
    (f"temperature_covariate:\n{DECLARED}  depth: 5\n", "depth"),
])
def test_a_covariate_the_code_does_not_implement_is_refused(tmp_path, block, message):
    with pytest.raises(StudySpecError, match=message):
        load_study(_with_covariate(tmp_path, block))


def test_a_daily_product_cannot_be_declared_as_the_monthly_covariate(tmp_path):
    p = _with_covariate(tmp_path, "temperature_covariate:\n" + DECLARED)
    p.write_text(p.read_text().replace("cmems_mod_med_phy-temp_my_4.2km_P1M-m", "cmems_mod_med_phy-temp_my_4.2km_P1D-m"))
    with pytest.raises(StudySpecError, match="monthly sea-water temperature"):
        load_study(p)


@pytest.mark.parametrize("change", [
    {"dataset": "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1M-m"},        # monthly thetao of another product
    {"dataset": "anything_P1M-m"},
    {"dataset": "cmems_mod_med_phy-sal_my_4.2km_P1M-m"},
    {"dataset": catalog.get("temperature_monthly").dataset_analysis_forecast},              # the product that follows, not the series' backbone
    {"provider": "somebody_else"},
    {"unit": "K"},
    {"variable": "bottomT"},                                            # another variable of the same product
])
def test_an_entry_that_differs_from_what_the_code_reads_is_refused(tmp_path, change):
    p = _with_covariate(tmp_path, "temperature_covariate:\n" + DECLARED)
    d = yaml.safe_load(p.read_text())
    next(e for e in d["environment"] if e["id"] == "medsea-temperature").update(change)
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    with pytest.raises(StudySpecError, match="monthly sea-water temperature"):
        load_study(p)


def test_a_covariate_that_names_two_entries_is_refused(tmp_path):
    p = _with_covariate(tmp_path, "temperature_covariate:\n" + DECLARED)
    d = yaml.safe_load(p.read_text())
    d["environment"].append(dict(d["environment"][0]))
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    with pytest.raises(StudySpecError, match="lists more than once"):
        load_study(p)


def test_a_format_1_study_that_does_not_declare_it_still_loads(tmp_path):
    assert load_study(_with_covariate(tmp_path, "")).temperature_covariate is None


@pytest.mark.parametrize("blanked", [False, True])
def test_the_declaration_says_what_load_data_does(tmp_path, monkeypatch, blanked):
    import shutil
    import pandas as pd
    from climate_change_on_sea_urchins import common
    data = tmp_path / "data"
    shutil.copytree(Path(__file__).parent / "fixtures" / "paper_mpb_2026" / "data", data)
    monthly = pd.read_csv(data / "data_extended.csv")
    month = monthly["Datetime"].iloc[100]
    sst = pd.read_csv(data / "sst_daily.csv", parse_dates=["Datetime"])
    sst_mean = sst[sst["Datetime"].dt.strftime("%Y-%m") == month[:7]]["Temperature"].mean()
    from_file = monthly["Temperature"].iloc[100]
    assert abs(sst_mean - from_file) > 1e-3                      # otherwise this test could not tell the two apart
    if blanked:
        monthly.loc[100, "Temperature"] = float("nan")
        monthly.to_csv(data / "data_extended.csv", index=False)
    monkeypatch.setattr(common, "DATA", data)
    df = common.load_data()[0].set_index("Datetime")
    assert df.loc[pd.Timestamp(month), "Temperature"] == pytest.approx(sst_mean if blanked else from_file, abs=1e-9)


# --- windows (V2.2 5b-1): the id becomes a directory name under
# results/<study_id>/, so it is validated as a slug; dates are real dates. ---

def _with_windows(tmp_path, windows_yaml: str) -> Path:
    text = EXAMPLE.read_text().replace(
        "data_dir: ../../data", f"data_dir: {EXAMPLE.parent.parent.parent / 'data'}"
    ).replace("windows: []", windows_yaml)
    p = tmp_path / "study.yaml"
    p.write_text(text)
    return p


def test_windows_parse_with_real_dates(tmp_path):
    import datetime as dt
    p = _with_windows(tmp_path, textwrap.dedent("""\
        windows:
          - id: early
            start: 2004-01-01
            end: 2015-12-31
        """))
    (w,) = load_study(p).windows
    assert (w.id, w.start, w.end) == ("early", dt.date(2004, 1, 1), dt.date(2015, 12, 31))


@pytest.mark.parametrize("bad_id", ["Early", "with space", "../escape", "-lead", ""])
def test_window_id_must_be_a_slug(tmp_path, bad_id):
    p = _with_windows(tmp_path, f'windows:\n  - {{id: "{bad_id}", start: 2004-01-01, end: 2015-12-31}}\n')
    with pytest.raises(StudySpecError):
        load_study(p)


def test_window_start_must_precede_end(tmp_path):
    p = _with_windows(tmp_path, "windows:\n  - {id: w, start: 2015-12-31, end: 2004-01-01}\n")
    with pytest.raises(StudySpecError, match="start"):
        load_study(p)


def test_window_ids_must_be_unique(tmp_path):
    p = _with_windows(tmp_path, textwrap.dedent("""\
        windows:
          - {id: w, start: 2004-01-01, end: 2010-12-31}
          - {id: w, start: 2011-01-01, end: 2015-12-31}
        """))
    with pytest.raises(StudySpecError, match="unique"):
        load_study(p)
