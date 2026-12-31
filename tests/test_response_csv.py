"""The CSV response source (M1.3): a response series in a file the user provides, read strictly.

The format is declared in the study (delimiter, decimal separator, date format), never guessed: a
European CSV (';' and decimal commas, 31/01/2020) must not be read wrongly in silence, so a file that does
not match its declaration is refused, naming the line, the column, what was found and what the file looks
like. A missing measurement stays missing. One test per class of error.
"""
import io
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from climate_change_on_sea_urchins import common
from climate_change_on_sea_urchins.response_csv import (
    ResponseCsvError, read_response, read_response_text, suggest_format,
)
from climate_change_on_sea_urchins.study_spec import StudySpec, StudySpecError, load_study

FIXTURE = Path(__file__).parent / "fixtures" / "paper_mpb_2026" / "data"


def _response(**source_overrides):
    """A ResponseSpec (format 2, csv source, per-trial values aggregated by month)."""
    source = {"type": "csv", "file": "response.csv", "temporal_resolution": "month", "granularity": "per_trial",
              "column_map": {"date": "date", "value": "value"}}
    aggregation = source_overrides.pop("_aggregation", {"period": "month", "method": "mean", "count_field": "n_assays"})
    column_map = source_overrides.pop("column_map", None)
    source.update(source_overrides)
    if column_map:
        source["column_map"] = column_map
    d = {"format_version": 2, "id": "s", "description": "d", "sites": [{"id": "x", "lat": 43.4, "lon": 10.4, "name": "n", "bbox_delta": 0.1}],
         "mhw_climatology": {"baseline_start_year": 2003, "baseline_end_year": 2012},
         "environment": [{"catalog_id": "sst_daily"}],
         "responses": [{"id": "r", "label": "R", "nature": "index", "adverse_direction": "decrease", "unit": "1",
                        "source": source, **({"aggregation": aggregation} if aggregation else {})}]}
    return StudySpec.model_validate(d).responses[0]


CSV = textwrap.dedent("""\
    date,value
    2020-01-05,10
    2020-01-20,14
    2020-03-02,8.5
    """)


# --- the declared format -------------------------------------------------------------------------

def test_defaults_are_iso_comma_and_point():
    src = _response().source
    assert (src.delimiter, src.decimal, src.date_format) == (",", ".", "%Y-%m-%d")


def test_a_european_file_is_read_when_it_is_declared():
    text = "data;valore\n31/01/2020;12,5\n15/01/2020;7,5\n02/03/2020;8,25\n"
    r = _response(delimiter=";", decimal=",", date_format="%d/%m/%Y", column_map={"date": "data", "value": "valore"})
    data = read_response_text(text, r)
    assert data.series["Datetime"].tolist() == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-01")]
    assert data.series["value"].tolist() == pytest.approx([10.0, 8.25])
    assert data.series["n"].tolist() == [2, 1]


@pytest.mark.parametrize("bad", [
    {"delimiter": "x"}, {"decimal": ";"}, {"date_format": "%Q"}, {"date_format": "%d/%m"}, {"date_format": "$(rm)"},
    {"temporal_resolution": "day", "date_format": "%Y-%m"},
])
def test_invalid_format_declarations_are_refused(bad):
    with pytest.raises((StudySpecError, ValueError)):
        _response(**bad)


def test_the_delimiter_cannot_also_be_the_decimal_separator():
    with pytest.raises((StudySpecError, ValueError), match="decimal"):
        _response(delimiter=",", decimal=",")


# --- the suggestions and the validator say the same thing ----------------------------------------------

def test_every_format_suggest_format_can_propose_is_accepted_by_the_validator():
    from climate_change_on_sea_urchins import response_csv
    for fmt in response_csv._DATE_CANDIDATES:
        assert _response(date_format=fmt).source.date_format == fmt, fmt


def test_the_month_name_stands_for_the_month_in_the_validator():
    assert _response(date_format="%d-%b-%Y").source.date_format == "%d-%b-%Y"
    assert _response(date_format="%d %B %Y").source.date_format == "%d %B %Y"


@pytest.mark.parametrize("bad", ["%d-%b-%y", "%d/%m/%y", "%Y", "%d-%Y"])
def test_two_digit_years_and_dates_without_a_month_are_refused_by_the_validator(bad):
    with pytest.raises((StudySpecError, ValueError)) as e:
        _response(date_format=bad)
    if bad.endswith("%y"):
        assert "two-digit" in str(e.value) and "four-digit" in str(e.value)


def test_the_date_format_description_says_month_names_are_english():
    from climate_change_on_sea_urchins.study_spec import ResponseCsvSourceSpec
    assert "English" in ResponseCsvSourceSpec.model_fields["date_format"].description


SHEET_STYLE = "when,value\n16-Jan-2008,10\n03-Feb-2008,12\n21-Mar-2008,8\n"


def test_the_sheets_date_style_with_a_four_digit_year_is_suggested_and_read():
    fmt = suggest_format(SHEET_STYLE, date_column="when", value_column="value")
    assert fmt["date_formats"] == ["%d-%b-%Y"] and fmt["date_ambiguous"] is False and fmt["two_digit_year"] is False
    r = _response(date_format="%d-%b-%Y", column_map={"date": "when", "value": "value"})
    data = read_response_text(SHEET_STYLE, r)
    assert data.series["Datetime"].tolist() == [pd.Timestamp("2008-01-01"), pd.Timestamp("2008-02-01"), pd.Timestamp("2008-03-01")]


def test_a_two_digit_year_is_never_proposed_and_the_message_asks_for_four_digits():
    text = "when,value\n16-Jan-08,10\n03-Feb-08,12\n"
    fmt = suggest_format(text, date_column="when", value_column="value")
    assert fmt["date_formats"] == [] and fmt["two_digit_year"] is True
    r = _response(date_format="%d-%b-%Y", column_map={"date": "when", "value": "value"})
    with pytest.raises(ResponseCsvError) as e:
        read_response_text(text, r)
    assert "four-digit" in str(e.value) and "line 2" in str(e.value)


def test_two_digit_numeric_years_get_the_same_message():
    with pytest.raises(ResponseCsvError, match="four-digit"):
        read_response_text("date,value\n16/01/08,10\n", _response(date_format="%d/%m/%Y"))


@pytest.mark.parametrize("name", ["Jan", "JAN", "jan", "January"])
def test_english_month_names_are_read_whatever_their_case(name):
    r = _response(date_format="%d-%B-%Y" if len(name) > 3 else "%d-%b-%Y", column_map={"date": "when", "value": "value"})
    assert len(read_response_text(f"when,value\n16-{name}-2008,1\n", r).series) == 1


def test_month_names_do_not_depend_on_the_system_locale(monkeypatch):
    # strptime's %b follows the locale (LC_TIME); the reader's must not. Make strptime believe it runs in
    # an Italian locale and check that English names are still read.
    import _strptime
    lt = _strptime.LocaleTime()
    lt.a_month = ["", "gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]
    lt.f_month = ["", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"]
    monkeypatch.setattr(_strptime, "_TimeRE_cache", _strptime.TimeRE(lt))
    monkeypatch.setattr(_strptime, "_regex_cache", {})
    with pytest.raises(ValueError):                         # the premise: plain strptime now fails on "Jan"
        __import__("datetime").datetime.strptime("16-Jan-2008", "%d-%b-%Y")
    r = _response(date_format="%d-%b-%Y", column_map={"date": "when", "value": "value"})
    assert len(read_response_text("when,value\n16-Jan-2008,1\n", r).series) == 1


def test_italian_month_names_are_refused_and_the_message_says_english():
    r = _response(date_format="%d-%b-%Y", column_map={"date": "when", "value": "value"})
    with pytest.raises(ResponseCsvError) as e:
        read_response_text("when,value\n16-Gen-2008,1\n", r)
    assert "English" in str(e.value) and "line 2" in str(e.value)


def test_the_non_utf8_message_names_the_excel_option():
    with pytest.raises(ResponseCsvError) as e:
        read_response_text(b"date,value\n2020-01-05,\xe91\n", _response())
    msg = str(e.value)
    assert "CSV UTF-8 (Comma delimited)" in msg and "delimitato da virgole" in msg and "Excel" in msg
    assert "delimiter ';'" in msg   # Excel writes the separator of the system settings


# --- one test per class of error ------------------------------------------------------------------

def _problems(text, **kw):
    with pytest.raises(ResponseCsvError) as e:
        read_response_text(text, _response(**kw))
    return str(e.value)


def test_empty_file():
    assert "empty" in _problems("")


def test_header_only_has_no_data():
    assert "no data rows" in _problems("date,value\n")


def test_missing_column_names_what_the_file_has():
    msg = _problems("when,value\n2020-01-01,1\n")
    assert "'date'" in msg and "when" in msg and "value" in msg


def test_duplicate_header_names():
    assert "twice" in _problems("date,value,value\n2020-01-01,1,2\n")


def test_semicolon_file_declared_as_comma_is_recognised_not_misread():
    msg = _problems("date;value\n2020-01-01;1\n2020-01-02;2\n")
    assert "';'" in msg and "delimiter" in msg


def test_wrong_number_of_fields_names_the_line():
    msg = _problems("date,value\n2020-01-01,1\n2020-01-02,2,3\n")
    assert "line 3" in msg and "3 fields" in msg


def test_unparsable_date_names_line_column_value_and_what_the_dates_look_like():
    msg = _problems("date,value\n31/01/2020,1\n15/02/2020,2\n")
    assert "line 2" in msg and "'date'" in msg and "'31/01/2020'" in msg and "%d/%m/%Y" in msg


def test_ambiguous_dates_are_said_to_be_ambiguous():
    fmt = suggest_format("date,value\n01/02/2020,1\n03/04/2020,2\n", date_column="date", value_column="value")
    assert set(fmt["date_formats"]) == {"%d/%m/%Y", "%m/%d/%Y"} and fmt["date_ambiguous"] is True


def test_a_date_with_a_time_is_refused_not_truncated():
    assert "line 2" in _problems("date,value\n2020-01-05 10:30,1\n")


def test_non_numeric_value():
    msg = _problems("date,value\n2020-01-05,abc\n")
    assert "line 2" in msg and "'value'" in msg and "'abc'" in msg and "not a number" in msg


def test_decimal_comma_in_a_point_file_is_recognised():
    msg = _problems('date,value\n2020-01-05,"12,5"\n')
    assert "line 2" in msg and "decimal" in msg and "','" in msg


def test_decimal_point_in_a_comma_file_is_recognised():
    msg = _problems("date;value\n2020-01-05;12.5\n", delimiter=";", decimal=",")
    assert "line 2" in msg and "decimal" in msg


@pytest.mark.parametrize("token", ["nan", "inf", "-inf", "Infinity", "1e999"])
def test_not_a_finite_number(token):
    assert "finite" in _problems(f"date,value\n2020-01-05,{token}\n")


def test_not_utf8():
    with pytest.raises(ResponseCsvError, match="UTF-8"):
        read_response_text("date,value\n2020-01-05,1\n".encode("latin-1").replace(b"2020", b"\xe92020"), _response())


def test_a_utf8_bom_is_accepted():
    data = read_response_text(b"\xef\xbb\xbfdate,value\n2020-01-05,1\n", _response())
    assert len(data.series) == 1


def test_too_large_a_file_is_refused():
    big = "date,value\n" + "2020-01-05,1\n" * 300_000
    assert "rows" in _problems(big)


def test_problems_are_collected_and_capped():
    rows = "".join(f"2020-01-05,x{i}\n" for i in range(50))
    msg = _problems("date,value\n" + rows)
    assert "50 problems" in msg and msg.count("line ") <= 21


# --- missing measurements and the confidence interval ---------------------------------------------

def test_an_empty_value_stays_missing_and_is_counted():
    data = read_response_text("date,value\n2020-01-05,\n2020-01-20,4\n2020-02-03,\n", _response())
    assert data.notes["missing_values"] == 2
    s = data.series.set_index("Datetime")
    assert s.loc[pd.Timestamp("2020-01-01"), "value"] == 4 and s.loc[pd.Timestamp("2020-01-01"), "n"] == 1
    assert np.isnan(s.loc[pd.Timestamp("2020-02-01"), "value"]) and s.loc[pd.Timestamp("2020-02-01"), "n"] == 0


def test_months_without_any_row_are_not_invented():
    data = read_response_text(CSV, _response())
    assert data.series["Datetime"].tolist() == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-01")]


def test_confidence_interval_columns_come_in_the_series():
    text = "date,value,lo,hi\n2020-01-05,10,8,13\n2020-01-20,14,12,15\n"
    r = _response(column_map={"date": "date", "value": "value", "ci_low": "lo", "ci_high": "hi"})
    s = read_response_text(text, r).series
    assert s["ci_upper"].notna().all() and (s["ci_upper"] >= s["value"]).all() and (s["ci_lower"] <= s["value"]).all()


def test_a_value_outside_its_own_interval_is_refused():
    r = dict(column_map={"date": "date", "value": "value", "ci_low": "lo", "ci_high": "hi"})
    msg = _problems("date,value,lo,hi\n2020-01-05,10,11,13\n", **r)
    assert "line 2" in msg and "interval" in msg


def test_without_an_interval_there_is_none_made_up():
    s = read_response_text(CSV, _response()).series
    assert s["ci_upper"].isna().all() and s["ci_lower"].isna().all()


def test_control_columns_are_kept_with_the_observation():
    r = _response(control_columns=["c1", "c2"])
    data = read_response_text("date,value,c1,c2\n2020-01-05,10,3,\n", r)
    assert data.observations[["c1", "c2"]].iloc[0].isna().tolist() == [False, True]


# --- aggregated input -----------------------------------------------------------------------------

def test_already_aggregated_rows_pass_through():
    r = _response(granularity="aggregated", _aggregation=None)
    data = read_response_text("date,value\n2020-01-15,5\n2020-02-15,6\n", r)
    assert data.series["value"].tolist() == [5, 6]
    assert data.series["Datetime"].tolist() == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")]


def test_two_aggregated_rows_in_the_same_period_are_refused():
    r = dict(granularity="aggregated", _aggregation=None)
    msg = _problems("date,value\n2020-01-05,5\n2020-01-20,6\n", **r)
    assert "line 2" in msg and "line 3" in msg and "same" in msg


# --- the same series as Livorno's ----------------------------------------------------------------

def test_livorno_trials_exported_and_read_back_give_the_same_monthly_series(tmp_path):
    raw = pd.read_csv(FIXTURE / "ec50_raw.csv", parse_dates=["Datetime"]).sort_values(["Datetime", "ID"])
    expected = pd.read_csv(FIXTURE / "ec50_sheets.csv", parse_dates=["Datetime"])
    for delimiter, decimal, fmt, render in [(",", ".", "%Y-%m-%d", lambda d: d.strftime("%Y-%m-%d")),
                                            (";", ",", "%d/%m/%Y", lambda d: d.strftime("%d/%m/%Y"))]:
        out = pd.DataFrame({"when": raw["Datetime"].map(render), "ec50": raw["EC50"]})
        path = tmp_path / "response.csv"
        out.to_csv(path, index=False, sep=delimiter, decimal=decimal)
        r = _response(delimiter=delimiter, decimal=decimal, date_format=fmt, column_map={"date": "when", "value": "ec50"})
        got = read_response(path, r).series
        assert got["Datetime"].tolist() == expected["Datetime"].tolist()
        np.testing.assert_allclose(got["value"], expected["EC50"], rtol=0, atol=1e-12)
        assert got["n"].tolist() == expected["EC50_n"].tolist()


def test_the_file_is_read_through_the_boundary_by_name_only(tmp_path):
    (tmp_path / "response.csv").write_text(CSV)
    data = read_response(tmp_path / "response.csv", _response())
    assert len(data.series) == 2


# --- the aggregation is the one implementation ---------------------------------------------------

def _old_aggregate_monthly(raw):
    """Frozen copy of common.aggregate_monthly as it was before the neutral core was extracted."""
    raw = raw.copy()
    raw["DATE"] = pd.to_datetime(raw["DATE"], dayfirst=False)
    raw["Datetime"] = raw["DATE"].dt.to_period("M").dt.to_timestamp()
    raw["hw_upper"] = raw["UL"] - raw["EC50"]
    raw["hw_lower"] = raw["EC50"] - raw["LL"]
    agg = raw.groupby("Datetime").agg(EC50=("EC50", "mean"), EC50_std=("EC50", "std"), EC50_n=("EC50", "count"),
                                       mean_hw_upper=("hw_upper", "mean"), mean_hw_lower=("hw_lower", "mean")).reset_index()
    agg["se"] = agg["EC50_std"] / np.sqrt(agg["EC50_n"])
    agg["EC50_ci_upper"] = agg["EC50"] + np.maximum(agg["mean_hw_upper"], 1.96 * agg["se"].fillna(0))
    agg["EC50_ci_lower"] = agg["EC50"] - np.maximum(agg["mean_hw_lower"], 1.96 * agg["se"].fillna(0))
    return agg[["Datetime", "EC50", "EC50_ci_upper", "EC50_ci_lower", "EC50_n"]].sort_values("Datetime").reset_index(drop=True)


def _synthetic_trials(seed=0):
    rng = np.random.default_rng(seed)
    n = 300
    ec = rng.uniform(5, 60, n)
    dates = pd.to_datetime("2003-01-01") + pd.to_timedelta(rng.integers(0, 365 * 20, n), unit="D")
    raw = pd.DataFrame({"DATE": dates.strftime("%d-%b-%y"), "EC50": ec, "UL": ec + rng.uniform(1, 9, n), "LL": ec - rng.uniform(1, 9, n)})
    raw.loc[rng.choice(n, 20, replace=False), ["UL", "LL"]] = np.nan
    raw.loc[rng.choice(n, 10, replace=False), "EC50"] = np.nan
    return raw


def test_aggregate_monthly_is_unchanged_by_extracting_the_neutral_core():
    raw = _synthetic_trials()
    pd.testing.assert_frame_equal(common.aggregate_monthly(raw), _old_aggregate_monthly(raw), check_exact=True)


def test_the_neutral_core_gives_the_same_numbers_under_neutral_names():
    raw = _synthetic_trials(1)
    old = _old_aggregate_monthly(raw)
    new = common.aggregate_period(raw.assign(DATE=pd.to_datetime(raw["DATE"], format="%d-%b-%y")),
                                  date="DATE", value="EC50", ci_low="LL", ci_high="UL")
    assert list(new.columns) == ["Datetime", "value", "ci_upper", "ci_lower", "n"]
    for a, b in zip(["EC50", "EC50_ci_upper", "EC50_ci_lower", "EC50_n"], ["value", "ci_upper", "ci_lower", "n"]):
        pd.testing.assert_series_equal(old[a].reset_index(drop=True), new[b].reset_index(drop=True), check_names=False, check_exact=True)


def test_through_the_csv_with_intervals_the_series_equals_livornos_aggregation(tmp_path):
    raw = _synthetic_trials(2).dropna(subset=["EC50", "UL", "LL"])
    raw["DATE"] = pd.to_datetime(raw["DATE"], format="%d-%b-%y")
    csv = raw.assign(DATE=raw["DATE"].dt.strftime("%Y-%m-%d"))
    path = tmp_path / "r.csv"; csv.to_csv(path, index=False)
    r = _response(column_map={"date": "DATE", "value": "EC50", "ci_low": "LL", "ci_high": "UL"})
    got = read_response(path, r).series
    ref = common.aggregate_monthly(raw.assign(DATE=raw["DATE"].dt.strftime("%d-%b-%y")))
    np.testing.assert_allclose(got["value"], ref["EC50"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["ci_upper"], ref["EC50_ci_upper"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["ci_lower"], ref["EC50_ci_lower"], rtol=0, atol=1e-12)
    assert got["n"].tolist() == ref["EC50_n"].tolist()


# --- found by the independent review of MA.3 -----------------------------------------------------------

def test_an_unterminated_quote_beyond_the_csv_field_limit_is_a_problem_of_the_file_not_a_crash():
    text = '"when,ec\n' + "\n".join("x" * 200 for _ in range(1000)) + "\n"
    with pytest.raises(ResponseCsvError, match="cannot be parsed as CSV"):
        read_response_text(text, _response())
    with pytest.raises(ResponseCsvError, match="cannot be parsed as CSV"):
        suggest_format(text, date_column="when", value_column="ec")


@pytest.mark.parametrize("token", ["1600-01-05", "2300-01-05", "0001-01-01"])
def test_a_date_pandas_cannot_hold_is_a_problem_with_its_line(token):
    with pytest.raises(ResponseCsvError, match=r"line 2.*1678"):
        read_response_text(f"date,value\n{token},10\n", _response())
    aggregated = _response(granularity="aggregated", _aggregation=None)
    with pytest.raises(ResponseCsvError, match=r"line 2.*1678"):
        read_response_text(f"date,value\n{token},10\n", aggregated)


# --- values that look like codes for "missing" (a warning, never a refusal) ---------------------------------------

from climate_change_on_sea_urchins.response_csv import missing_code_suspects


def _col(values, delimiter=",", decimal="."):
    rows = "\n".join(f"2010-{1 + i % 12:02d}-{1 + i // 12:02d},{str(v).replace('.', decimal)}" for i, v in enumerate(values))
    return f"date,value\n{rows}\n"


def _find(values, **kw):
    return missing_code_suspects(_col(values, **kw), ",", kw.get("decimal", "."), "value")


def test_a_typical_missing_code_among_ordinary_values_is_reported_with_its_lines():
    values = [20.5, 22.1, -999, 21.3, 19.8, 23.0, -999, 22.2, 20.1, 21.0]
    found = _find(values)
    code = next(f for f in found if f["kind"] == "code")
    assert code["value"] == -999 and code["count"] == 2 and code["lines"] == [4, 8] and code["of"] == 10


@pytest.mark.parametrize("code", [-99999, -9999, -999, -99, 99999, 9999])
def test_each_typical_code_is_recognised_when_it_stands_out(code):
    assert any(f["kind"] == "code" and f["value"] == code for f in _find([20.5, 22.1, code, 21.3, 19.8, 23.0, 22.2, 20.1]))


def test_a_value_equal_to_a_code_but_inside_the_range_of_the_others_is_not_reported_once():
    # 99 is a plausible measurement here (the others run from 60 to 140): one occurrence is not a warning
    assert not [f for f in _find([60, 75, 99, 110, 130, 140, 85, 92]) if f["kind"] == "code"]


def test_a_negative_code_twice_inside_the_range_is_reported_and_a_positive_one_is_not():
    assert any(f["kind"] == "code" and f["value"] == -99 for f in _find([-150, -99, -75, 10, -99, 90, -85, 40]))
    # 99 twice among percentages or counts is ordinary data, not a code
    assert _find([95, 99, 100, 98, 99, 97, 100, 96, 94, 99, 100, 93]) == []
    assert _find([12, 45, 99, 130, 99, 170, 23, 88, 150, 60, 7, 77]) == []


def test_a_negative_code_in_a_column_of_non_negative_values_is_certain_even_once_and_with_a_wide_spread():
    assert any(f["value"] == -999 for f in _find([1200, 45000, -999, 67000, 23000, 31000]))


def test_a_constant_column_is_not_a_false_alarm_for_a_value_next_to_it_but_a_code_is_found():
    assert _find([98, 100, 100, 100, 100, 99]) == []
    assert _find([100, 100, 100, 100, 100, 99]) == []
    assert any(f["value"] == -999 for f in _find([5, 5, 5, 5, 5, -999]))


def test_four_numbers_are_enough_and_three_are_not():
    assert any(f["value"] == -999 for f in _find([20.5, 22.1, -999, 21.3]))
    assert _find([20.5, -999, 21.3]) == []


def test_many_zeros_are_reported_and_a_single_one_is_not():
    assert any(f["kind"] == "zeros" and f["count"] == 4 for f in _find([0, 12, 0, 15, 14, 0, 13, 16, 0, 17]))
    assert not [f for f in _find([0, 12, 14, 15, 14, 11, 13, 16, 18, 17, 12, 13, 15, 16, 14, 13, 12, 15, 17, 18, 14]) if f["kind"] == "zeros"]


def test_two_zeros_are_not_enough_and_three_of_a_long_column_are():
    base = [12.1, 14.2, 15.3, 14.4, 11.5, 13.6, 16.7, 18.8, 17.9, 12.2, 13.3, 15.4, 16.5, 14.6, 13.7, 12.8, 15.9, 17.1, 18.2, 14.3]
    assert not [f for f in _find([0, 0] + base) if f["kind"] == "zeros"]
    assert [f for f in _find([0, 0, 0] + base) if f["kind"] == "zeros"]
    assert not [f for f in _find([0, 0, 0] + base * 3) if f["kind"] == "zeros"]       # 3 of 63 is under 5%


def test_whole_numbers_repeat_legitimately_and_are_not_a_filler():
    assert _find([100, 100, 100, 98, 97, 100, 99, 95, 100, 100, 96, 100]) == []
    assert _find([10, 12, 11, 10, 10, 13, 10, 14, 10, 15, 10, 16]) == []


def test_a_repeat_needs_five_rows_and_a_fifth_of_the_column():
    few = [12.3] * 4 + [10.1, 11.7, 13.2, 14.8, 9.9, 15.5]            # 4 of 10 is a share but under 5 rows
    assert not [f for f in _find(few) if f["kind"] == "repeated"]
    spread = [12.3] * 5 + [10.1 + 0.1 * i for i in range(30)]          # 5 of 35 is under a fifth
    assert not [f for f in _find(spread) if f["kind"] == "repeated"]


def test_a_code_that_is_also_the_repeat_is_reported_once():
    found = _find([-999] * 6 + [10.1, 11.7, 13.2, 14.8, 9.9, 15.5, 16.1, 10.8])
    assert [f["kind"] for f in found] == ["code"]


def test_a_short_row_and_a_huge_number_do_not_crash():
    text = "date,value\n2010-01-01\n2010-01-02,1e308\n2010-01-03,-1e308\n2010-01-04,5\n2010-01-05,6\n2010-01-06,7\n"
    missing_code_suspects(text, ",", ".", "value")


def test_only_the_first_lines_are_listed():
    found = _find([20.5, 22.1, 21.3, 19.8, 23.0, 22.2, 20.1, 21.0, 20.9] + [-999] * 8)
    code = next(f for f in found if f["kind"] == "code")
    assert code["count"] == 8 and len(code["lines"]) == 5 and code["lines"] == [11, 12, 13, 14, 15]


def test_how_far_outside_the_others_a_code_must_lie():
    assert any(f["value"] == 99 for f in _find([10, 12, 14, 16, 18, 20, 99]))           # 79 away from a spread of 5
    assert not [f for f in _find([10, 30, 50, 70, 90, 99])]                              # 9 beyond the largest, spread 40
    assert not [f for f in _find([10, 11, 12, 13, 14, 15, 200, 99])]                     # beyond the quartiles, inside the range


def test_a_column_with_few_distinct_non_integer_values_is_not_a_repeat_warning():
    assert not [f for f in _find([1.5, 2.5, 3.5] * 6) if f["kind"] == "repeated"]


def test_a_value_repeated_in_a_large_share_of_a_continuous_column_is_reported():
    vals = [12.3] * 6 + [10.1, 11.7, 13.2, 14.8, 9.9, 15.5, 16.1, 10.8, 12.9, 13.7, 11.2, 14.1]
    found = _find(vals)
    rep = next(f for f in found if f["kind"] == "repeated")
    assert rep["value"] == 12.3 and rep["count"] == 6 and rep["of"] == 18


def test_a_categorical_column_with_few_distinct_values_is_not_a_repeat_warning():
    assert not [f for f in _find([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]) if f["kind"] == "repeated"]


def test_ordinary_measurements_give_no_finding():
    rng = __import__("numpy").random.default_rng(0)
    assert _find([round(float(x), 2) for x in rng.normal(30, 5, 200)]) == []


def test_the_decimal_comma_is_read_as_declared():
    assert isinstance(missing_code_suspects(_col([20.5, 22.1, -999, 21.3], decimal=","), ",", ",", "value"), list)    # a comma that is also the delimiter: no crash
    text = "date;value\n" + "\n".join(f"2010-01-{i + 1:02d};{v}" for i, v in enumerate(["20,5", "22,1", "-999", "21,3", "19,8", "23,0", "22,2"])) + "\n"
    assert any(f["kind"] == "code" and f["value"] == -999 for f in missing_code_suspects(text, ";", ",", "value"))


def test_empty_cells_and_words_are_ignored_not_errors():
    text = "date,value\n2010-01-01,\n2010-01-02,abc\n2010-01-03,12\n2010-01-04,13\n"
    assert missing_code_suspects(text, ",", ".", "value") == []


def test_an_unknown_column_or_an_unparsable_file_gives_nothing_to_say_not_a_crash():
    assert missing_code_suspects("date,value\n2010-01-01,1\n", ",", ".", "nope") == []
    assert missing_code_suspects('"unterminated,x\n' + "y" * 200000, ",", ".", "value") == []


# --- E7: what is preselected in step 2 (PROVISIONAL, amendment to ADR-0017) -------------------------------------------------

def _pre(text, date="when", value="ec", delimiter=None):
    return suggest_format(text, date_column=date, value_column=value, delimiter=delimiter)["preselect"]


@pytest.mark.parametrize("text, delimiter", [
    ("when,ec\n2010-01-31,12.5\n", ","), ("when;ec\n2010-01-31;12,5\n", ";"), ("when\tec\n2010-01-31\t12.5\n", "\t"),
    ("when|ec\n2010-01-31|12.5\n", "|")])
def test_the_separator_is_preselected_only_when_one_candidate_alone_is_in_the_header(text, delimiter):
    assert _pre(text)["delimiter"] == delimiter


@pytest.mark.parametrize("header", ["when;ec,unit", "when,ec;x", "when|ec,x", "whenec"])
def test_a_header_with_two_candidates_or_none_preselects_no_separator(header):
    assert _pre(header + "\n2010-01-31,1\n")["delimiter"] is None


@pytest.mark.parametrize("values, mark", [
    (["12.5", "13.25", "9"], "."), (["12,5", "13,25", "9"], ","), (["1.5", "1.234"], "."), (["0,5", "1,234", "2,75"], ",")])
def test_the_decimal_mark_is_preselected_when_every_decimal_value_uses_it_and_not_all_have_three_digits(values, mark):
    sep = ";" if mark == "," else ","
    text = f"when{sep}ec\n" + "".join(f"2010-{i + 1:02d}-15{sep}{v}\n" for i, v in enumerate(values))
    assert _pre(text)["decimal"] == mark


@pytest.mark.parametrize("values", [
    ["1,234", "2,500", "3,001"],          # a thousands separator or a decimal comma: the values do not say
    ["1.234", "2.500"],                   # the same with a point
    ["12", "13", "9"],                    # no decimal at all
    ["12.5", "13,25"],                    # both marks
    ["1.234,5", "2.000,25"],              # thousands and decimal
])
def test_a_decimal_mark_the_values_do_not_settle_is_not_preselected(values):
    text = "when;ec\n" + "".join(f"2010-{i + 1:02d}-15;{v}\n" for i, v in enumerate(values))
    assert _pre(text)["decimal"] is None


@pytest.mark.parametrize("dates, fmt", [
    (["2010-01-31", "2010-02-15"], "%Y-%m-%d"), (["31/01/2010", "02/02/2010"], "%d/%m/%Y"),
    (["01/31/2010", "02/02/2010"], "%m/%d/%Y"), (["16-Jan-2008", "03-Feb-2008"], "%d-%b-%Y")])
def test_the_date_format_is_preselected_when_exactly_one_candidate_reads_every_date(dates, fmt):
    text = "when,ec\n" + "".join(f"{d},1.5\n" for d in dates)
    assert _pre(text)["date_format"] == fmt


@pytest.mark.parametrize("dates", [
    ["01/02/2020", "03/04/2020"],         # day/month or month/day: only the user knows
    ["16-Jan-08", "03-Feb-08"],           # a two-digit year
    ["01/02/20", "03/04/20"],
    ["2010-13-01"],                       # no candidate at all
])
def test_a_date_format_the_dates_do_not_settle_is_not_preselected(dates):
    text = "when,ec\n" + "".join(f"{d},1.5\n" for d in dates)
    assert _pre(text)["date_format"] is None


def test_the_suggestion_reads_the_columns_with_the_separator_the_user_chose():
    text = "when;ec,unit\n2010-01-31;12,5\n2010-02-28;13,5\n"          # the header has both: the user chose ';'
    assert _pre(text)["decimal"] is None                                 # with the header's guess the columns are not found
    p = _pre(text, value="ec,unit", delimiter=";")
    assert p["delimiter"] is None and p["decimal"] == "," and p["date_format"] == "%Y-%m-%d"


def test_the_preview_reads_the_first_rows_as_the_reader_will():
    from climate_change_on_sea_urchins.response_csv import preview_rows
    text = "when;ec\n31/01/2010;12,5\n15/02/2010;\n01/03/2010;abc\n13/13/2010;4\n01/05/2010;5,25\n01/06/2010;6\n"
    rows = preview_rows(text, delimiter=";", decimal=",", date_format="%d/%m/%Y", date_column="when", value_column="ec")
    assert [r["line"] for r in rows] == [2, 3, 4, 5, 6]
    assert rows[0]["date"] == "2010-01-31" and rows[0]["value"] == 12.5 and rows[0]["problem"] is None
    assert rows[1]["value"] is None and rows[1]["problem"] is None                 # an empty value is a missing measurement
    assert rows[2]["value"] is None and "not a number" in rows[2]["problem"]
    assert rows[3]["date"] is None and "date format" in rows[3]["problem"]
    assert rows[4]["value"] == 5.25 and rows[0]["date_in_file"] == "31/01/2010" and rows[0]["value_in_file"] == "12,5"


def test_the_preview_says_a_row_the_reader_refuses_for_its_number_of_fields():
    from climate_change_on_sea_urchins.response_csv import preview_rows
    text = "d;v\n2020-01-01;1\n2020-02-01\n2020-03-01;2;9\n"
    rows = preview_rows(text, delimiter=";", decimal=".", date_format="%Y-%m-%d", date_column="d", value_column="v")
    assert rows[0]["problem"] is None and rows[0]["value"] == 1.0
    assert rows[1]["problem"] == "1 fields, the header has 2" and rows[1]["value"] is None and rows[1]["date"] is None
    assert rows[2]["problem"] == "3 fields, the header has 2" and rows[2]["value"] is None
    with pytest.raises(ResponseCsvError, match="line 3: 1 fields, the header has 2"):              # the reader agrees
        read_response_text(text, _response(delimiter=";", column_map={"date": "d", "value": "v"}))


def test_the_decimal_mark_is_not_preselected_when_it_is_the_separator_of_the_columns():
    text = 'when,ec\n2010-01-31,"1,5"\n2010-02-28,"2,25"\n'
    p = _pre(text)
    assert p["delimiter"] == "," and p["decimal"] is None
