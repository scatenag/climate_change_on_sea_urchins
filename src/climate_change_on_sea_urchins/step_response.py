"""Step 2 of the user's own data: the response series (milestone MA.3, docs/roadmap/MILESTONE-M1.md; ADR-0011 for the
format, ADR-0013 for the test series).

Two ways in. A CSV file the user uploads: the app says what the file looks like (`response_csv.suggest_format`) and then
ASKS for the separator, the columns, the decimal separator and the date format. Only the answers the file settles beyond doubt
start chosen, each with "detected from the file -- check it" (PROVISIONAL, amendment to ADR-0017); what it does not settle
starts unanswered -- a dd/mm file read as mm/dd, or a decimal comma read as a point, would be misread without a sign
(ADR-0011) -- and a preview shows the first rows as they will be read. The specification's questions (what one row holds,
name, unit, what kind of quantity, which way the value moves when the organisms do worse) always start unanswered. Or a test
series with a known lag, generated from the temperature of step 1 (`known_truth`), with or without monitoring-like gaps.

The outcome is a study folder in the session: `study.yaml` (format 2, written with `yaml.safe_dump`, loaded back with the
study loader), `response.csv` (the uploaded bytes, under a fixed name: the name of the uploaded file decides nothing), and
the SST with its manifest. `ccsu-run-study` runs it (step 3).

What comes from the user's file or typing is untrusted: the problems of the reader, which quote cells of the file, are shown
as code, never as Markdown; names and units are limited to plain characters; nothing is cached; the only YAML is the one the
app writes. Only functions here; what the step produces lives in `ctx.data`."""
from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from . import (RERUN_LOCK, chrome, correlations, dataset_builder, demo, demo_real, known_truth, mhw_analysis, mhw_robustness,
               regime_shift, response_csv, stationarity, step_advanced, step_run, step_site, timeseries, tour)
from .panels import theme
from .study_spec import AnalysisSpec, StudySpec, StudySpecError, load_study

SOURCE_UPLOAD = "Upload a CSV file"
SOURCE_TEST = "A test series with a known lag"
SOURCE_KEY = "s2_source"
DELIMITERS = {"comma (,)": ",", "semicolon (;)": ";", "tab": "\t", "vertical bar (|)": "|"}
DECIMALS = {"point (12.5)": ".", "comma (12,5)": ","}
DATE_FORMATS = {
    "%Y-%m-%d": "2020-01-31 (year-month-day)", "%d/%m/%Y": "31/01/2020 (day/month/year)",
    "%m/%d/%Y": "01/31/2020 (month/day/year)", "%d-%m-%Y": "31-01-2020 (day-month-year)",
    "%d.%m.%Y": "31.01.2020 (day.month.year)", "%Y/%m/%d": "2020/01/31 (year/month/day)",
    "%Y-%m": "2020-01 (year-month)", "%d-%b-%Y": "31-Jan-2020 (day-month name-year)",
}
ROWS = {"One measurement (several in a month are averaged)": "per_trial", "One value per month, already combined": "aggregated"}
NATURES = {"A proxy of the state of a population": "population_proxy", "An index": "index",
           "A toxicological endpoint (for example an EC50)": "toxicological_endpoint",
           "A biomarker measured on individuals": "biomarker"}
ADVERSE = {"It goes down (decrease)": "decrease", "It goes up (increase)": "increase"}
NO_COLUMN = "(none)"
DETECTED = "detected from the file — check it"
PREVIEW_ROWS = 5
PREVIEW_COLUMNS = ("line", "date in the file", "date as read", "value in the file", "value as read", "problem")
GAPS_LABEL = "Months without a measurement"
GAPS = {"like_monitoring": f"Like a real monitoring series (about {known_truth.MISSING_SHARE:.0%} missing, as measured on a real "
                           "sheet) — default",
        "none": "Every month measured (shows the sections that need long unbroken series)"}
MAX_COLUMNS = 200
MIN_PAIRS = 10                       # the command's own minimum (run_study.MIN_PAIRS: a test keeps the two equal)
STUDY_DIR = "study"
RESPONSE_FILE = "response.csv"
_LABEL = re.compile(r"[\w .,'()\-]{1,60}")
_UNIT = re.compile(r"[\w /.^%()*\-µ]{1,30}")
assert set(DATE_FORMATS) == set(response_csv._DATE_CANDIDATES)      # the formats the reader can suggest are all offered


# ── what a file is ───────────────────────────────────────────────────────────────────────────────

def header_columns(text: str, delimiter: str) -> list[str]:
    """The names in the header (the first line with something in it), stripped."""
    for row in csv.reader(io.StringIO(text), delimiter=delimiter):
        if any(c.strip() for c in row):
            return [c.strip() for c in row]
    return []


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:10]


def validate_answers(a: dict) -> list[str]:
    """What is missing or wrong in the answers, all at once, in words; nothing is filled in for the user."""
    e = []
    for key, text in (("delimiter", "Choose the field separator of the file."), ("date_col", "Choose the column with the date."),
                      ("value_col", "Choose the column with the measurement value."), ("decimal", "Choose the decimal separator of the numbers."),
                      ("date_format", "Choose the format of the dates."), ("rows", "Say what one row of the file holds."),
                      ("nature", "Say what kind of quantity the response is."),
                      ("adverse", "Say which way the value moves when the organisms do worse.")):
        if not a.get(key):
            e.append(text)
    label, unit = (a.get("label") or "").strip(), (a.get("unit") or "").strip()
    if not label:
        e.append("Enter a name for the response.")
    elif not _LABEL.fullmatch(label):
        e.append("The name of the response may use letters, digits, spaces and . , ' ( ) - only, up to 60 characters.")
    if not unit:
        e.append("Enter the unit of the response.")
    elif not _UNIT.fullmatch(unit):
        e.append("The unit may use letters, digits, spaces and / . ^ % ( ) * - µ only, up to 30 characters.")
    if a.get("delimiter") and a.get("decimal") and DELIMITERS[a["delimiter"]] == DECIMALS[a["decimal"]]:
        e.append("The field separator and the decimal separator cannot be the same character.")
    if a.get("date_col") and a.get("date_col") == a.get("value_col"):
        e.append("Choose different columns for the date and for the value.")
    lo, hi = a.get("ci_low"), a.get("ci_high")
    if (lo is None) != (hi is None):
        e.append("Give both ends of the confidence interval, or neither.")
    elif lo is not None and len({lo, hi, a.get("date_col"), a.get("value_col")}) < 4:
        e.append("The columns of the interval must be different from each other and from the date and the value.")
    return e


def response_entry(a: dict) -> dict:
    """The response of the specification from the answers (already validated)."""
    cmap = {"date": a["date_col"], "value": a["value_col"]}
    if a.get("ci_low"):
        cmap.update(ci_low=a["ci_low"], ci_high=a["ci_high"])
    per_trial = ROWS[a["rows"]] == "per_trial"
    entry = {"id": "response", "label": a["label"].strip(), "nature": NATURES[a["nature"]], "adverse_direction": ADVERSE[a["adverse"]],
             "unit": a["unit"].strip(),
             "source": {"type": "csv", "file": RESPONSE_FILE, "temporal_resolution": "month",
                        "granularity": "per_trial" if per_trial else "aggregated", "column_map": cmap,
                        "delimiter": DELIMITERS[a["delimiter"]], "decimal": DECIMALS[a["decimal"]],
                        "date_format": next(f for f, label in DATE_FORMATS.items() if label == a["date_format"])}}
    if per_trial:
        entry["aggregation"] = {"period": "month", "method": "mean", "count_field": "n_assays"}
    return entry


def _ref(catalog_id: str, dataset: str | None) -> dict:
    """An environment entry of the study: the catalogue id, and the dataset the series came from when step 1 recorded it (ADR-0026)."""
    return {"catalog_id": catalog_id} if dataset is None else {"catalog_id": catalog_id, "dataset": dataset}


def study_dict(step1: dict, response: dict) -> dict:
    b0, b1 = step1["baseline"]
    site = step1["site"]
    description = "A study built in the app from the user's own data."
    if step1.get("copy"):                       # the demo on real data: the study says where its environment comes from
        description += " " + demo_real.study_note()
    return {"format_version": 2, "id": "own-study", "description": description,
            "mhw_climatology": {"baseline_start_year": b0, "baseline_end_year": b1},
            "sites": [{k: site[k] for k in ("id", "name", "lat", "lon", "bbox_delta")}],
            "environment": [_ref(step_site.CATALOG_ID, step1.get("dataset")),
                            *(_ref(i, v.get("dataset")) for i, v in step1.get("variables", {}).items())],
            "responses": [response]}


def stand_in(granularity: str | None) -> dict:
    """A response that only lets the advanced options be checked before the questions are answered: never written."""
    entry = {"id": "response", "label": "Response", "nature": "index", "adverse_direction": "decrease", "unit": "1",
             "source": {"type": "csv", "file": RESPONSE_FILE, "temporal_resolution": "month",
                        "granularity": "per_trial" if granularity == "per_trial" else "aggregated",
                        "column_map": {"date": "date", "value": "value"}}}
    if granularity == "per_trial":
        entry["aggregation"] = {"period": "month", "method": "mean", "count_field": "n_assays"}
    return entry


ADVANCED_ERROR = "Some advanced options are not accepted: the reason is under each of them, in Advanced options."


def write_study(ctx, step1: dict, response: dict, csv_bytes: bytes, overrides: dict | None = None) -> Path:
    """The study folder of the session, with the advanced options that differ from the defaults (`step_advanced`). The study
    is loaded back through the loader (safe YAML, every validator)."""
    folder = ctx.workdir / STUDY_DIR
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    inputs = ctx.workdir / "inputs"
    shutil.copyfile(inputs / "sst_daily.csv", folder / "sst_daily.csv")
    shutil.copyfile(inputs / "sst_daily.manifest.json", folder / "sst_daily.manifest.json")
    for catalog_id in step1.get("variables", {}):                 # the monthly variables chosen in step 1: the series is required
        shutil.copyfile(inputs / f"{catalog_id}.csv", folder / f"{catalog_id}.csv")
        if (inputs / f"{catalog_id}.manifest.json").is_file():
            shutil.copyfile(inputs / f"{catalog_id}.manifest.json", folder / f"{catalog_id}.manifest.json")
    (folder / RESPONSE_FILE).write_bytes(csv_bytes)
    study = step_advanced.apply(study_dict(step1, response), overrides or {})
    (folder / "study.yaml").write_text(yaml.safe_dump(study, sort_keys=False, allow_unicode=True))
    load_study(folder / "study.yaml")
    return folder


def usability(series: pd.DataFrame, start: str, end: str) -> tuple[int, int]:
    """(months with a value inside the temperature period, pairs of consecutive such months): what the command can use."""
    months = pd.PeriodIndex(series.loc[series["value"].notna(), "Datetime"], freq="M")
    lo, hi = pd.Period(start, "M"), pd.Period(end, "M")
    inside = sorted(p for p in set(months) if lo <= p <= hi)
    return len(inside), sum(1 for a, b in zip(inside, inside[1:]) if (b - a).n == 1)


def _problem(message: str, headline: str = "The file cannot be read as declared:") -> None:
    st.error(headline)
    st.code(message, language=None)         # cells of the file are quoted in it: shown as code, never as Markdown


def gaps_help() -> str:
    """Which parts need a long unbroken run of measured months of the response, with the minimum of each from its module
    (never typed here): the monitoring-like gaps break those runs."""
    lag = AnalysisSpec().max_lag_months
    return ("A real monitoring series has months without a measurement, and a month without one stays without one. Some parts "
            "of the results need a long run of consecutive months with a measurement of the response, which the gaps break: "
            f"cross mapping and wavelet coherence ({mhw_robustness.MIN_RUN_MONTHS} months), the ARDL model "
            f"({mhw_analysis.min_ardl_months(lag)} months, with the default lags 0 to {lag}), early-warning signals "
            f"({regime_shift.EWS_MIN_MONTHS} months), the stationarity of the response ({stationarity.MIN_CONTIGUOUS_MONTHS} "
            f"months), the correlations of the response ({correlations.MIN_MONTHS} months) and its decomposition "
            f"({timeseries.MIN_RUN_MONTHS} months). With the gaps they are off, and the results page says why; with every month "
            "measured they run. The trials of each month are the same in both.")


def gaps_words(truth: dict) -> str:
    """What the declaration of a test series says of its months without a measurement, in words."""
    with_value, defined = truth["months"]["with_value"], truth["months"]["defined"]
    if truth["missing"]["gaps"] == "none":
        return f"every month measured ({with_value} months)"
    return f"{defined - with_value} of {defined} months without a measurement, as in a real monitoring series"


# ── the interface ────────────────────────────────────────────────────────────────────────────────

def _planned_split_date(ctx, step1: dict, lag: int) -> str | None:
    """The split date the test series of a demo will get with this lag (`demo.planned_split_date`), computed once per temperature
    and lag of the session: the options show it before the series is generated. None for a lag that leaves no month (the
    button then says why)."""
    key = (step1["inputs_key"], lag)
    cached = ctx.data.get("planned_split")
    if not cached or cached[0] != key:
        try:
            with RERUN_LOCK:                     # the anomaly is numeric work: as for the series itself
                date = demo.planned_split_date(ctx.workdir / "inputs" / "sst_daily.csv", tuple(step1["baseline"]), lag)
        except known_truth.KnownTruthError:
            date = None
        cached = (key, date)
        ctx.data["planned_split"] = cached
    return cached[1]


SPLIT, SPLIT_BASIS = ("response", "split_date"), ("response", "split_date_basis")


def split_of_the_user(overrides: dict, starting: dict | None) -> dict:
    """The split date and its basis as the options show them, when the user changed either from what the app set (`starting`);
    empty when both are the app's, or when the app set none. The two go together: a date of the user's with the basis left
    as shown is written with that basis, and the app's date with a basis of the user's is no longer the app's."""
    response = overrides.get("response") or {}
    if not starting or not ({"split_date", "split_date_basis"} & response.keys()):
        return {}
    return {"split_date": response.get("split_date", starting.get(SPLIT)),
            "split_date_basis": response.get("split_date_basis", starting.get(SPLIT_BASIS))}


def _render_test(ctx, step1: dict):
    st.write("A response generated from the temperature anomaly of step 1, with a lag you know, so that you can see the "
             "tool find it. It is a check of the tool, not a measurement.")
    seed = st.number_input("Seed", value=1, step=1, min_value=0, key="s2_seed", help="The same seed gives the same series.")
    lag = st.number_input("Lag (months)", value=3, step=1, key="s2_lag",
                          help="How many months the response follows the temperature anomaly: not 0, not a multiple of 12.")
    share = st.slider("Share of the variance that comes from the temperature", 0.0, 1.0, 0.5, 0.05, key="s2_share")
    gaps_label = st.radio(GAPS_LABEL, list(GAPS.values()), index=0, key="s2_gaps", help=gaps_help())
    gaps = next(k for k, v in GAPS.items() if v == gaps_label)
    in_demo = demo.is_demo(ctx) or demo_real.is_real(ctx)
    starting = None
    planned = _planned_split_date(ctx, step1, int(lag)) if in_demo else None
    caption = st.empty()                                 # above the options; filled once they say whether the rule applies
    if planned:                                          # what mark_study will write: the options start from it
        starting = {SPLIT: planned, SPLIT_BASIS: "external"}
    base = study_dict(step1, stand_in("per_trial"))
    base["environment"] = [{"catalog_id": e["catalog_id"]} for e in base["environment"]]     # as known_truth writes them
    adv = step_advanced.render(ctx, base, granularity="per_trial", columns=None, known_lag=int(lag), starting=starting)
    own = split_of_the_user(adv.overrides, starting)
    if planned and not own:
        caption.caption(f"In this demo the study of the test series gets the split date {planned}, for illustration, so that the "
                        f"before/after analyses run: {demo.SPLIT_RULE} (it is not an event). A split date of yours in Advanced "
                        "options replaces it.")
    key = ("test", int(seed), int(lag), float(share), gaps, adv.key)
    tour.slot(2)                                 # the guided example's hint names this button: just above it
    if st.button("Generate the test series", type="primary"):
        ctx.data.pop("step2", None)
        step_run.reset(ctx)
        if adv.errors:
            st.error(ADVANCED_ERROR)
            return key
        if int(seed) < 0:
            st.error("The seed must be 0 or more.")
            return key
        folder = ctx.workdir / STUDY_DIR
        shutil.rmtree(folder, ignore_errors=True)
        try:
            with RERUN_LOCK:                     # the heatwave detection inside is numeric work: as in step 1
                truth = known_truth.make_study(ctx.workdir / "inputs" / "sst_daily.csv", folder, seed=int(seed),
                                               lat=step1["site"]["lat"], lon=step1["site"]["lon"], baseline=tuple(step1["baseline"]),
                                               lag=int(lag), signal_share=float(share), name=step1["site"]["name"],
                                               variables=tuple(step1.get("variables", {})), gaps=gaps)
            # In a demo the study says where its environment comes from, and it gets the split date of the rule unless the user
            # changed the date or its basis in the options: then both are theirs, as the options show them, applied below.
            rule = None if own else truth
            if demo.is_demo(ctx):                # the environment is synthetic too
                demo.mark_study(folder / "study.yaml", demo.seed_of(ctx), rule)
            elif demo_real.is_real(ctx):         # the environment is the copy of real data
                demo_real.mark_study(folder / "study.yaml", rule)
            if adv.overrides:                    # after the demo's marks: the user's options are applied over them
                raw = yaml.safe_load((folder / "study.yaml").read_text())
                ov = adv.overrides
                if own:                          # the date and its basis go together: the one left as shown is written too
                    ov = {**ov, "response": {**own, **ov["response"]}}
                (folder / "study.yaml").write_text(yaml.safe_dump(step_advanced.apply(raw, ov), sort_keys=False,
                                                                  allow_unicode=True))
            load_study(folder / "study.yaml")
        except (known_truth.KnownTruthError, StudySpecError, dataset_builder.DatasetError, ValueError) as e:
            shutil.rmtree(folder, ignore_errors=True)
            st.error(str(e).replace(str(ctx.workdir), "<session folder>"))
            return key
        split = load_study(folder / "study.yaml").responses[0].split_date
        note = " " + demo.split_note(split) if in_demo and not own and split and split == demo.app_split_date(truth) else ""
        ctx.data["step2"] = {"kind": "test", "answers_key": key, "label": "Test series", "truth": truth,
                             "text": f"A test series was generated (seed {truth['seed']}): the response goes down when the temperature "
                                     f"anomaly goes up, with a known lag of {truth['lag_months']} months and "
                                     f"{truth['signal_share_of_variance']:.0%} of its variance from the temperature; "
                                     f"{gaps_words(truth)}. It is a check of the tool, not a measurement.{note}", "series": None}
        ctx.label = ("Demo (synthetic data): test series" if demo.is_demo(ctx)
                     else f"{demo_real.label()}: test series" if demo_real.is_real(ctx) else "Test series")
    return key


def _choose(label, options, key, fp, kind="select", preset=None):
    """A question of the format: unanswered, or with `preset` (an answer the file settles) chosen and said to be detected. The
    preset is part of the widget's key, so a question starts again from what the file settles when that changes."""
    widget = st.selectbox if kind == "select" else st.radio
    index = options.index(preset) if preset in options else None
    value = widget(label, options, index=index, key=f"{key}_{fp}" + ("" if index is None else f"_p{index}"))
    if index is not None and value == preset:
        st.caption(DETECTED)
    return value


def _label_of(mapping: dict, value) -> str | None:
    """The option of `mapping` whose value is `value` (None for None or a value that has no option)."""
    return next((label for label, v in mapping.items() if v == value), None) if value is not None else None


def _preview(text: str, a: dict, delimiter: str) -> None:
    """The first rows of the file as they will be read with the answers given: the date and the value as in the file and as
    read, and the reason for a cell the reader refuses. Shown as a table, never as Markdown."""
    rows = response_csv.preview_rows(text, delimiter=delimiter, decimal=DECIMALS[a["decimal"]],
                                     date_format=next(f for f, label in DATE_FORMATS.items() if label == a["date_format"]),
                                     date_column=a["date_col"], value_column=a["value_col"], n=PREVIEW_ROWS)
    if not rows:
        return
    st.caption(f"The first {len(rows)} rows of the file as they will be read with these answers:")
    frame = pd.DataFrame([[r["line"], r["date_in_file"], r["date"], r["value_in_file"], r["value"], r["problem"] or ""]
                          for r in rows], columns=list(PREVIEW_COLUMNS))     # an empty problem cell, not the word None
    st.dataframe(frame, hide_index=True, placeholder=theme.MISSING)


def suspect_messages(findings: list[dict]) -> list[str]:
    """The warnings for the findings of `response_csv.missing_code_suspects`: numbers and line numbers only, nothing typed in the
    file, so nothing that could be markup."""
    out = []
    for f in findings:
        one = f["count"] == 1
        where = ("line " if len(f["lines"]) == 1 else "lines ") + ", ".join(str(n) for n in f["lines"]) + (", ..." if f["count"] > len(f["lines"]) else "")
        verb = "is" if one else "are"
        value = f"{f['value']:.10g}"
        if f["kind"] == "code":
            what = f"{f['count']} of {f['of']} values {verb} exactly {value}, a number often used as a code for \"missing\""
        elif f["kind"] == "zeros":
            what = f"{f['count']} of {f['of']} values {verb} exactly 0, which is sometimes written for \"missing\""
        else:
            what = f"{f['count']} of {f['of']} values {verb} exactly {value}, a repeat that a measurement rarely makes"
        out.append(f"{what} ({where}). If they stand for no measurement they would be read as real measurements: leave "
                   "those cells empty or remove the rows, and upload the file again. If they are real, ignore this.")
    return out


def _first_line(text: str) -> str:
    return next((line for line in text.splitlines() if line.strip()), "")


def _column_problem(ctx, text: str, fp: str, delimiter: str, decimal: str, column: str) -> str | None:
    """`response_csv.column_problem`, computed once per file, separators and column (not at every run of the page)."""
    memo = ctx.data.setdefault("s2_column_problems", {})
    ck = (fp, delimiter, decimal, column)
    if ck not in memo:
        if memo and next(iter(memo))[:3] != ck[:3]:
            memo.clear()
        memo[ck] = response_csv.column_problem(text, delimiter, decimal, column)
    return memo[ck]


def _render_upload(ctx, step1: dict):
    """The upload branch. Returns the key of the answers on the page (None while there is nothing to build from)."""
    uploaded = st.file_uploader("CSV file with your measurements", type=["csv"], key="s2_file")
    if uploaded is None:
        st.caption(f"One row per measurement or per month, a header line, up to {response_csv.MAX_BYTES // 1_000_000} MB. "
                   "From Excel: Save as \"CSV UTF-8\".")
        return None
    if uploaded.size > response_csv.MAX_BYTES:
        st.error(f"The file is {uploaded.size} bytes, over the limit of {response_csv.MAX_BYTES}.")
        return None
    data = uploaded.getvalue()
    try:
        text = response_csv.decode_text(data)
    except response_csv.ResponseCsvError as e:
        _problem(str(e), "The file cannot be used:")
        return None
    fp = fingerprint(data)
    first = response_csv.suggest_format(_first_line(text), date_column="", value_column="")
    guess, settled = first["delimiter"], first["preselect"]["delimiter"]
    if settled:
        st.write(f"The file looks like it is separated by {settled!r} (from its first line, where no other separator appears): "
                 "it is chosen below.")
    elif guess:
        st.write(f"The file looks like it is separated by {guess!r} (from its first line), but the first line has more than one "
                 "possible separator: choose it yourself.")
    delim_label = _choose("Field separator in the file", list(DELIMITERS), "s2_delim", fp, preset=_label_of(DELIMITERS, settled))
    a = {"delimiter": delim_label}
    if not delim_label:
        return (fp, ())
    try:
        columns = header_columns(text, DELIMITERS[delim_label])
    except csv.Error as e:
        _problem(f"the header cannot be parsed as CSV ({e}); look for a quote that is never closed")
        return (fp, ())
    if len(columns) > MAX_COLUMNS or any(len(c) > 100 for c in columns):
        st.error(f"The header has {len(columns)} columns (the longest name has {max((len(c) for c in columns), default=0)} characters): "
                 f"this is not a table of measurements, or the separator is wrong. Up to {MAX_COLUMNS} columns and 100 characters "
                 "per name are accepted.")
        return (fp, ())
    if len(columns) < 2:
        st.warning("With this separator the header has a single column: the separator is probably another one.")
    c1, c2 = st.columns(2)
    a["date_col"] = c1.selectbox("Column with the date", columns, index=None, key=f"s2_date_{fp}")
    a["value_col"] = c2.selectbox("Column with the measurement value", columns, index=None, key=f"s2_value_{fp}")
    preset = {"decimal": None, "date_format": None}
    if a["date_col"] and a["value_col"] and a["date_col"] != a["value_col"]:
        try:
            suggestion = response_csv.suggest_format(text, date_column=a["date_col"], value_column=a["value_col"],
                                                     delimiter=DELIMITERS[delim_label])
        except response_csv.ResponseCsvError as e:
            _problem(str(e))
            return (fp, ())
        settled = suggestion["preselect"]
        preset = {"decimal": _label_of(DECIMALS, settled["decimal"]), "date_format": DATE_FORMATS.get(settled["date_format"])}
        if settled["decimal"]:
            st.write(f"The numbers of that column use {settled['decimal']!r} as the decimal separator: it is chosen below.")
        elif suggestion["decimal"]:
            st.write(f"The numbers of that column look like they use {suggestion['decimal']!r} as the decimal separator, but the "
                     "values do not say for certain: choose it yourself.")
        else:
            st.write("The values do not say which decimal separator the file uses: choose it yourself.")
        if suggestion["date_ambiguous"]:
            names = ", ".join(DATE_FORMATS[f] for f in suggestion["date_formats"])
            st.warning(f"The dates in this file fit more than one format ({names}): only you know which one it is.")
        elif settled["date_format"]:
            st.write(f"The dates fit {DATE_FORMATS[settled['date_format']]} and no other format: it is chosen below.")
        elif suggestion["two_digit_year"]:
            st.warning("The dates have a two-digit year, which is not accepted: export the file with four digits.")
        else:
            st.warning("The dates do not fit any of the formats this version reads.")
    a["decimal"] = _choose("Decimal separator of the numbers", list(DECIMALS), "s2_decimal", fp, "radio", preset=preset["decimal"])
    a["date_format"] = _choose("Format of the dates", list(DATE_FORMATS.values()), "s2_dfmt", fp, preset=preset["date_format"])
    if a["date_col"] and a["value_col"] and a["date_col"] != a["value_col"] and a["decimal"] and a["date_format"]:
        _preview(text, a, DELIMITERS[delim_label])
    a["rows"] = _choose("What does one row of the file hold?", list(ROWS), "s2_rows", fp, "radio")
    suspects = []
    if a["decimal"] and a["value_col"]:                       # only with the decimal separator the user chose: nothing is assumed
        memo = ctx.data.setdefault("s2_suspects", {})                  # computed once per file and choices, not at every run
        ck = (fp, DELIMITERS[delim_label], DECIMALS[a["decimal"]], a["value_col"])
        if ck not in memo:
            memo.clear()
            memo[ck] = response_csv.missing_code_suspects(text, ck[1], ck[2], ck[3])
        suspects = suspect_messages(memo[ck])
        for message in suspects:
            st.warning(message)
    others = [NO_COLUMN] + list(columns)
    lo = st.selectbox("Column with the lower end of the interval (optional)", others, index=0, key=f"s2_lo_{fp}")
    hi = st.selectbox("Column with the upper end of the interval (optional)", others, index=0, key=f"s2_hi_{fp}")
    a["ci_low"], a["ci_high"] = (None if lo == NO_COLUMN else lo), (None if hi == NO_COLUMN else hi)
    a["label"] = st.text_input("Name of the response (for the results)", key=f"s2_label_{fp}")
    a["unit"] = st.text_input("Unit of the response (for example ug/L)", key=f"s2_unit_{fp}")
    a["nature"] = _choose("What kind of quantity is it?", list(NATURES), "s2_nature", fp)
    a["adverse"] = _choose("Which way does the value move when the organisms do worse?", list(ADVERSE), "s2_adverse", fp, "radio")
    st.caption("No imputation is applied: a month without a measurement stays without one. Dates are read as monthly periods.")
    granularity = ROWS[a["rows"]] if a["rows"] else None
    taken = {a["date_col"], a["value_col"], a["ci_low"], a["ci_high"]}
    adv = step_advanced.render(ctx, study_dict(step1, stand_in(granularity)), granularity=granularity,
                               columns=[c for c in columns if c not in taken],
                               response={"adverse_direction": ADVERSE.get(a["adverse"]), "unit": (a["unit"] or "").strip()},
                               column_check=(lambda c: _column_problem(ctx, text, fp, DELIMITERS[delim_label], DECIMALS[a["decimal"]], c))
                               if a["decimal"] else None)
    key = (fp, tuple(sorted((k, v) for k, v in a.items())), adv.key)
    tour.slot(2)                                  # the hint of the upload names this button: just above it
    if not st.button("Check the file and build the study", type="primary"):
        return key
    ctx.data.pop("step2", None)
    step_run.reset(ctx)
    shutil.rmtree(ctx.workdir / STUDY_DIR, ignore_errors=True)
    errors = validate_answers(a) + ([ADVANCED_ERROR] if adv.errors else [])
    if errors:
        for e in errors:
            st.error(e)
        return key
    try:
        entry = response_entry(a)
        spec = StudySpec.model_validate(step_advanced.apply(study_dict(step1, entry), adv.overrides))
        result = response_csv.read_response_text(data, spec.responses[0])
        write_study(ctx, step1, entry, data, adv.overrides)
    except response_csv.ResponseCsvError as e:
        _problem(str(e))
        return key
    except (StudySpecError, ValueError) as e:
        _problem(str(e), "The answers do not make a valid study:")
        return key
    ctx.data["step2"] = {"kind": "csv", "answers_key": key, "label": a["label"].strip(), "unit": a["unit"].strip(), "truth": None,
                         "series": result.series, "text": None, "notes": result.notes, "suspects": suspects}
    ctx.label = a["label"].strip()
    return key


def _show_study(ctx, step1: dict, current_key) -> None:
    done = ctx.data.get("step2")
    if not done:
        return
    folder = ctx.workdir / STUDY_DIR
    if not (folder / "study.yaml").is_file():
        ctx.data.pop("step2", None)
        st.warning("The study is no longer there (the session folder is deleted after 6 hours without use): build it again.")
        return
    if done["answers_key"] != current_key:
        st.warning("The answers changed since this study was built (or the file was removed): build it again; the study below, "
                   "and what step 3 would run, is the one built before.")
    if done["kind"] == "test":
        st.success(done["text"])
    else:
        s = done["series"]
        warning = usability_warning(s, step1)
        if warning:
            st.warning(warning)
        else:
            _, pairs = usability(s, step1["start"], step1["end"])
            st.success(f"The study is ready: {_head(s)} {pairs} pairs of consecutive months inside the temperature period. "
                       "Next: step 3 (run the study).")
        preview = s.set_index("Datetime")["value"].rename("response")
        theme.show(theme.small_multiples([preview], [theme.with_unit(done["label"], done.get("unit"))]), height=240,
                   key="s2_preview")
    st.download_button("Download study.yaml", (folder / "study.yaml").read_bytes(), file_name="study.yaml", mime="text/yaml")


def source_index(sources: list[str]) -> int | None:
    """The choice of source selected at first: the only one when there is one, none of two (the user picks)."""
    return 0 if len(sources) == 1 else None


def _head(s: pd.DataFrame) -> str:
    valid = s[s["value"].notna()]
    first, last = valid["Datetime"].min(), valid["Datetime"].max()
    span = (last.year - first.year) * 12 + last.month - first.month + 1
    return (f"{len(valid)} months with a value, {first:%Y-%m} to {last:%Y-%m}; {span - len(valid)} months in between have none "
            "and stay without one.")


def usability_warning(s: pd.DataFrame, step1: dict) -> str | None:
    """The warning of a built study whose series the command cannot test: no month inside the temperature period, or too few
    pairs of consecutive months; None when it can."""
    inside, pairs = usability(s, step1["start"], step1["end"])
    if inside == 0:
        return (f"The study was built, but the series has no month inside the temperature period ({step1['start']} to "
                f"{step1['end']}): no lag can be tested. {_head(s)}")
    if pairs < MIN_PAIRS:
        return (f"The study was built, but the series has only {pairs} pairs of consecutive months inside the temperature "
                f"period and the command needs at least {MIN_PAIRS}: no lag can be tested. {_head(s)}")
    return None


def step_warnings(ctx) -> list[str]:
    """What step 2 warns of, from its record: a series the command cannot test, and the values that look like codes for
    "missing" (#66, found when the study was built). The folded step says how many and opens when there is one."""
    done = ctx.data.get("step2") or {}
    if done.get("kind") != "csv":
        return []
    warning = usability_warning(done["series"], ctx.data["step1"])
    return ([warning] if warning else []) + list(done.get("suspects") or [])


def summary_line(ctx) -> str:
    """Step 2 done, in one line from its record: the test series with its known lag, or the uploaded series with its months."""
    done = ctx.data["step2"]
    if done["kind"] == "test":
        t = done["truth"]
        return (f"Test series · known lag {t['lag_months']} months · seed {t['seed']} · "
                f"{t['signal_share_of_variance']:.0%} of its variance from the temperature")
    valid = done["series"][done["series"]["value"].notna()]
    return (f"{done['label']} · {len(valid)} months with a value, {valid['Datetime'].min():%Y-%m} to "
            f"{valid['Datetime'].max():%Y-%m}")


def render(ctx, *, title: bool = True) -> None:
    if title:
        chrome.step_title(2)
    step1 = ctx.data.get("step1")
    if not step1 or not (ctx.workdir / "inputs" / "sst_daily.csv").is_file():
        st.info("Complete step 1 first: the response series is read against the site, the baseline and the temperature of step 1.")
        return
    view = ctx.data.get("step1_view") or {}
    if view.get("error"):
        st.error("Step 2 cannot go on: the temperature downloaded in step 1 cannot be used as it is. " + view["error"])
        return
    sources = [SOURCE_UPLOAD, SOURCE_TEST]
    if demo.is_demo(ctx):                         # measurements against a synthetic environment would mean nothing
        st.caption("In the demo the response is a test series too: your own measurements go with the temperature of your site.")
        sources = [SOURCE_TEST]
    tour.slot(2)                                  # the hint, above the choice when the test series' button is not shown
    source = st.radio("Where does the response series come from?", sources, index=source_index(sources), key=SOURCE_KEY)
    key = None
    if source == SOURCE_UPLOAD:
        if demo_real.is_real(ctx):                # the environment is that site's: measurements of another site would not fit
            st.warning(demo_real.upload_guard())
        key = _render_upload(ctx, step1)
    elif source == SOURCE_TEST:
        key = _render_test(ctx, step1)
    _show_study(ctx, step1, key)
