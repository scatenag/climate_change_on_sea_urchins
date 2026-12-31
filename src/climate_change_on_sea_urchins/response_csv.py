"""The CSV response source (M1.3): a response series in a file the user provides, read strictly.

The format of the file is declared in the study (`delimiter`, `decimal`, `date_format` of
`ResponseCsvSourceSpec`), never guessed: a European CSV (';' and decimal commas, 31/01/2020) read with
the English defaults would be misread without a sign, and dd/mm against mm/dd cannot be told apart by
looking at the data. So a file that does not match its declaration is refused, naming the line, the column
and the value, and saying what the file looks like (`suggest_format`, which the guided input of milestone
M1 uses to ask the user instead of deciding for them).

What is refused: an empty file or one without data rows; a declared column that is missing (with the
columns the file does have); a repeated header name; a delimiter other than the declared one; rows with the
wrong number of fields; dates that do not match the format (a date with a time of day is not truncated);
values that are not finite numbers (nan, inf and 1e999 included); a value outside its own confidence
interval; two rows in the same period when the rows are already aggregated; a file that is not UTF-8 or
is too large. Problems are collected (up to MAX_PROBLEMS, then counted) so a user fixes a file once.

What is not refused and not filled: an empty value is a missing measurement, kept as missing and counted;
a month with no row at all does not appear. Without an interval in the file the series has none: no bound
is made up. The aggregation of per-trial rows is `common.aggregate_period`, the one implementation also
behind the sheet of the Livorno study.

The file arrives as a bare name resolved by whoever loads the study (the package, the upload), never as a
path chosen by the study (study_spec.py).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import common

MAX_BYTES = 10_000_000
MAX_ROWS = 200_000
MAX_PROBLEMS = 20
MIN_YEAR, MAX_YEAR = 1678, 2261      # the range of the nanosecond timestamps pandas holds
_DELIMITERS = [",", ";", "\t", "|"]
# Formats suggest_format may propose: every one is accepted by the validator of the study (a test holds
# the two together). No two-digit year: the century would be decided by the parser.
_DATE_CANDIDATES = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d", "%Y-%m", "%d-%b-%Y"]
_MONTH_NAMES = {name.lower(): i for i, (abbr, full) in enumerate(zip(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]), 1)
    for name in (abbr, full)}
_TWO_DIGIT_YEAR = re.compile(r"^\d{1,2}[-/. ]([A-Za-z]{3,9}|\d{1,2})[-/. ]\d{2}$")
_PLAIN_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


class ResponseCsvError(Exception):
    """The file cannot be read as declared; the message lists the problems."""

    def __init__(self, problems: list[str], total: int | None = None):
        self.problems = problems
        total = total if total is not None else len(problems)
        head = f"{total} problems in the response CSV" if total != 1 else "1 problem in the response CSV"
        more = f" (first {len(problems)} shown)" if total > len(problems) else ""
        super().__init__(head + more + ":\n- " + "\n- ".join(problems))


@dataclass
class ResponseData:
    observations: pd.DataFrame      # one row per line of the file: Datetime, value, ci_low, ci_high, controls, line
    series: pd.DataFrame            # one row per month: Datetime, value, ci_upper, ci_lower, n
    notes: dict = field(default_factory=dict)


# ── what a file looks like ───────────────────────────────────────────────────────────────────────

class DateOutOfRange(ValueError):
    """A date that parses but lies outside the years pandas can hold."""


def _parse_date(token: str, fmt: str) -> dt.datetime:
    """strptime, with %b / %B read as English month names whatever the system locale (strptime's own
    follow LC_TIME)."""
    if "%b" in fmt or "%B" in fmt:
        def month(m):
            n = _MONTH_NAMES.get(m.group(0).lower())
            if n is None:
                raise ValueError(f"{m.group(0)!r} is not an English month name")
            return f"{n:02d}"
        token = re.sub(r"[A-Za-z]{3,9}", month, token)
        fmt = fmt.replace("%b", "%m").replace("%B", "%m")
    date = dt.datetime.strptime(token, fmt)
    if not MIN_YEAR <= date.year <= MAX_YEAR:
        raise DateOutOfRange(f"is a date outside the years {MIN_YEAR}-{MAX_YEAR} that the analysis can hold: a typo in the year?")
    return date


def _rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = []
    try:
        for row in reader:
            if any(c.strip() for c in row):
                rows.append((reader.line_num, [c.strip() for c in row]))
    except csv.Error as e:          # for example a quote that is never closed: the rest of the file is one field
        raise ResponseCsvError([f"line {reader.line_num}: the file cannot be parsed as CSV ({e}); look for a quote that is "
                                "never closed"]) from None
    return rows


_DECIMAL_VALUE = re.compile(r"^[+-]?\d+([.,])(\d+)$")


def _settled_delimiter(counts: dict[str, int]) -> str | None:
    """The separator the header settles: exactly one candidate appears in it (the others not at all)."""
    present = [d for d, n in counts.items() if n]
    return present[0] if len(present) == 1 else None


def _settled_decimal(values: list[str]) -> str | None:
    """The decimal mark the values settle: every value with a '.' or a ',' is a plain decimal with the same mark, and not
    every one has exactly three digits after it (1,234 may be a thousands separator). None when the values do not say."""
    marked = [v for v in values if "." in v or "," in v]
    found = [_DECIMAL_VALUE.match(v) for v in marked]
    if not marked or not all(found) or len({m.group(1) for m in found}) != 1:
        return None
    if all(len(m.group(2)) == 3 for m in found):
        return None
    return found[0].group(1)


def suggest_format(text: str, *, date_column: str, value_column: str, delimiter: str | None = None) -> dict:
    """What a file looks like, for asking the user -- never a decision. delimiter: the separator the
    header suggests; decimal: '.' or ',' from the numbers of the value column (None if undecided);
    date_formats: every candidate format that parses all the dates; date_ambiguous: more than one does.
    `delimiter`, when given (the user's answer), is the one the columns are read with.

    preselect (PROVISIONAL, amendment to ADR-0017): the answers the file settles beyond doubt, which step 2 shows already
    chosen with "detected from the file -- check it"; None for each the file does not settle. The separator only when exactly
    one candidate is in the header; the decimal mark only when every decimal value uses the same one and not every value has
    exactly three digits after it, and never the mark that is the separator of the columns; the date format only when exactly
    one candidate reads every date (a two-digit year fits none: `%Y` reads four digits)."""
    header_line = next((l for l in text.splitlines() if l.strip()), "")
    counts = {d: header_line.count(d) for d in _DELIMITERS}
    guess = max(counts, key=counts.get) if any(counts.values()) else None
    out = {"delimiter": guess, "decimal": None, "date_formats": [], "date_ambiguous": False, "two_digit_year": False,
           "preselect": {"delimiter": _settled_delimiter(counts), "decimal": None, "date_format": None}}
    delimiter = delimiter or guess
    if delimiter is None:
        return out
    rows = _rows(text, delimiter)
    if not rows or date_column not in rows[0][1] or value_column not in rows[0][1]:
        return out
    di, vi = rows[0][1].index(date_column), rows[0][1].index(value_column)
    body = [r for _, r in rows[1:] if len(r) > max(di, vi)]
    values = [r[vi] for r in body if r[vi]]
    if any(re.fullmatch(r"[+-]?\d+,\d+", v) for v in values):
        out["decimal"] = ","
    elif any(re.fullmatch(r"[+-]?\d+\.\d+", v) for v in values):
        out["decimal"] = "."
    dates = [r[di] for r in body if r[di]]
    out["two_digit_year"] = bool(dates) and all(_TWO_DIGIT_YEAR.match(d) for d in dates)
    for fmt in _DATE_CANDIDATES:
        try:
            for d in dates:
                _parse_date(d, fmt)
        except ValueError:
            continue
        if dates:
            out["date_formats"].append(fmt)
    out["date_ambiguous"] = len(out["date_formats"]) > 1
    settled_decimal = _settled_decimal(values)
    out["preselect"]["decimal"] = settled_decimal if settled_decimal != delimiter else None
    if len(out["date_formats"]) == 1:
        out["preselect"]["date_format"] = out["date_formats"][0]
    return out


def preview_rows(text: str, *, delimiter: str, decimal: str, date_format: str, date_column: str, value_column: str,
                 n: int = 5) -> list[dict]:
    """The first `n` data rows as the reader will read them, for step 2 to show before the study is built: the line, the date
    and the value as in the file, as read (the date as YYYY-MM-DD, the value as a number; None when missing or refused), and
    the reader's reason for a cell or a row it refuses. The same parsing as the reader (`_parse_date`, `_number`). Never raises: a file
    it cannot read gives no rows and the reader says what is wrong when the study is built."""
    try:
        rows = _rows(text, delimiter)
    except ResponseCsvError:
        return []
    if not rows or date_column not in rows[0][1] or value_column not in rows[0][1]:
        return []
    header = rows[0][1]
    di, vi = header.index(date_column), header.index(value_column)
    out = []
    for line, row in rows[1:n + 1]:
        d_raw = row[di] if len(row) > di else ""
        v_raw = row[vi] if len(row) > vi else ""
        rec = {"line": line, "date_in_file": d_raw, "date": None, "value_in_file": v_raw, "value": None, "problem": None}
        if len(row) != len(header):                      # the reader refuses the whole row (`read_response_text`)
            rec["problem"] = f"{len(row)} fields, the header has {len(header)}"
            out.append(rec)
            continue
        problems = []
        try:
            rec["date"] = _parse_date(d_raw, date_format).date().isoformat()
        except DateOutOfRange as e:
            problems.append(f"the date {e}")
        except ValueError:
            problems.append(f"the date does not match the date format {date_format!r}")
        if v_raw:
            try:
                rec["value"] = _number(v_raw, decimal)
            except ValueError as e:
                problems.append(f"the value {e}")
        rec["problem"] = "; ".join(problems) or None
        out.append(rec)
    return out


# ── reading ──────────────────────────────────────────────────────────────────────────────────────

def _number(token: str, decimal: str) -> float:
    """float of `token` with the declared decimal separator; ValueError with the reason otherwise."""
    other = "," if decimal == "." else "."
    if other in token:
        raise ValueError(f"has a '{other}' but the declared decimal separator is '{decimal}'")
    t = token.replace(",", ".") if decimal == "," else token
    if re.fullmatch(r"[+-]?(nan|inf|infinity)", t, flags=re.IGNORECASE):
        raise ValueError("is not a finite number")
    if not _PLAIN_NUMBER.match(t):
        raise ValueError("is not a number")
    x = float(t)
    if not math.isfinite(x):
        raise ValueError("is not a finite number")
    return x


def read_response(path: str | Path, response) -> ResponseData:
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise ResponseCsvError([f"the file is {size} bytes, over the limit of {MAX_BYTES}"])
    return read_response_text(path.read_bytes(), response)


def decode_text(text: str | bytes) -> str:
    """The text of a file: bytes are checked against the size limit and read as UTF-8 (a BOM is dropped); a file that is
    not UTF-8 is refused with the way out of Excel; an empty file is refused. The guided input of the app reads the file
    through this before asking the user anything about it."""
    if isinstance(text, bytes):
        if len(text) > MAX_BYTES:
            raise ResponseCsvError([f"the file is {len(text)} bytes, over the limit of {MAX_BYTES}"])
        try:
            text = text.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise ResponseCsvError([
                f"the file is not UTF-8 (byte {e.start}). In Excel, save it with \"Save as\" > \"CSV UTF-8 (Comma delimited)\" "
                "(\"CSV UTF-8 (delimitato da virgole)\" in the Italian version), not plain \"CSV\". Excel writes the "
                "separator of the system settings: with Italian settings that is ';' and the decimal ',', so declare "
                "delimiter ';' and decimal ',' in the study."]) from None
    if not text.strip():
        raise ResponseCsvError(["the file is empty"])
    return text


def read_response_text(text: str | bytes, response) -> ResponseData:
    src = response.source
    if src.type != "csv":
        raise ResponseCsvError([f"the response {response.id!r} has a {src.type!r} source, not a csv one"])
    text = decode_text(text)

    cm = src.column_map
    wanted = {"date": cm.date, "value": cm.value}
    if cm.ci_low:
        wanted.update(ci_low=cm.ci_low, ci_high=cm.ci_high)
    controls = list(src.control_columns or [])

    rows = _rows(text, src.delimiter)
    if not rows:
        raise ResponseCsvError(["the file is empty"])
    if len(rows) - 1 > MAX_ROWS:
        raise ResponseCsvError([f"the file has {len(rows) - 1} rows, over the limit of {MAX_ROWS}"])
    _, header = rows[0]
    problems: list[str] = []

    dup = sorted({h for h in header if header.count(h) > 1})
    if dup:
        problems.append(f"line 1: the column name(s) {', '.join(map(repr, dup))} appear twice in the header")
    missing = [c for c in list(wanted.values()) + controls if c not in header]
    if missing:
        hint = ""
        if len(header) == 1:
            other = [d for d in _DELIMITERS if d != src.delimiter and d in header[0]]
            if other:
                hint = (f" The header has a single column and contains {', '.join(repr(d) for d in other)}: the file looks "
                        f"{other[0]!r}-separated but the study declares delimiter {src.delimiter!r}.")
        problems.append(f"line 1: the declared column(s) {', '.join(map(repr, missing))} are not in the header; the file has "
                        f"{', '.join(map(repr, header))}.{hint}")
        raise ResponseCsvError(problems)
    if problems:
        raise ResponseCsvError(problems)
    if len(rows) == 1:
        raise ResponseCsvError(["the file has a header and no data rows"])

    idx = {name: header.index(col) for name, col in wanted.items()}
    cidx = {c: header.index(c) for c in controls}
    suggestion = None

    def suggest():
        nonlocal suggestion
        if suggestion is None:
            suggestion = suggest_format(text, date_column=cm.date, value_column=cm.value)
        return suggestion

    recs, total = [], 0

    def problem(msg):
        nonlocal total
        total += 1
        if len(problems) < MAX_PROBLEMS:
            problems.append(msg)

    for line, row in rows[1:]:
        if len(row) != len(header):
            problem(f"line {line}: {len(row)} fields, the header has {len(header)}")
            continue
        rec = {"line": line}
        tok = row[idx["date"]]
        try:
            d = _parse_date(tok, src.date_format)
            rec["date"] = d
        except DateOutOfRange as e:
            problem(f"line {line}, column {cm.date!r}: {tok!r} {e}")
            continue
        except ValueError:
            s = suggest()
            look = (f"; the dates of this file look like {', '.join(s['date_formats'])}" +
                    (" (more than one fits: say which)" if s["date_ambiguous"] else "")) if s["date_formats"] else ""
            if s["two_digit_year"]:
                look += "; the years have two digits, which are not accepted: export the dates with a four-digit year"
            if "%b" in src.date_format or "%B" in src.date_format:
                look += "; month names are read in English (Jan, January)"
            problem(f"line {line}, column {cm.date!r}: {tok!r} does not match the date format {src.date_format!r}{look}")
            continue
        for name in ["value"] + (["ci_low", "ci_high"] if cm.ci_low else []) + controls:
            col = cm.value if name == "value" else wanted.get(name, name)
            raw = row[idx[name]] if name in idx else row[cidx[name]]
            if raw == "":
                rec[name] = np.nan
                continue
            try:
                rec[name] = _number(raw, src.decimal)
            except ValueError as e:
                msg = str(e)
                if "declared decimal" in msg:
                    s = suggest()
                    msg += f" (the numbers of this file look like decimal {s['decimal']!r})" if s["decimal"] else ""
                problem(f"line {line}, column {col!r}: {raw!r} {msg}")
        recs.append(rec)

    obs = pd.DataFrame(recs)
    if total == 0 and not obs.empty:
        if cm.ci_low:
            bad = obs[obs["value"].notna() & obs["ci_low"].notna() & obs["ci_high"].notna()
                      & ((obs["ci_low"] > obs["value"]) | (obs["ci_high"] < obs["value"]))]
            for _, r in bad.iterrows():
                problem(f"line {int(r['line'])}: the value {r['value']:g} is outside its interval [{r['ci_low']:g}, {r['ci_high']:g}]")
        if src.granularity == "aggregated":
            period = obs["date"].dt.to_period("M")
            for p, grp in obs.groupby(period):
                if len(grp) > 1:
                    problem(", ".join(f"line {int(l)}" for l in grp["line"][:5]) +
                            f": more than one row in the same period ({p}), but the rows are declared already aggregated")
    if total:
        raise ResponseCsvError(problems, total)

    obs = obs.rename(columns={"date": "Datetime"}).sort_values(["Datetime", "line"]).reset_index(drop=True)
    notes = {"rows": int(len(obs)), "missing_values": int(obs["value"].isna().sum()),
             "first": obs["Datetime"].min().date().isoformat(), "last": obs["Datetime"].max().date().isoformat()}

    if src.granularity == "per_trial":
        series = common.aggregate_period(obs, date="Datetime", value="value",
                                         ci_low="ci_low" if cm.ci_low else None,
                                         ci_high="ci_high" if cm.ci_low else None)
    else:
        series = pd.DataFrame({"Datetime": obs["Datetime"].dt.to_period("M").dt.to_timestamp(), "value": obs["value"],
                               "ci_upper": obs["ci_high"] if cm.ci_low else np.nan,
                               "ci_lower": obs["ci_low"] if cm.ci_low else np.nan,
                               "n": np.where(obs["value"].notna(), 1, 0)})
        series = series.sort_values("Datetime").reset_index(drop=True)
    notes["months"] = int(len(series))
    return ResponseData(observations=obs, series=series, notes=notes)


# ── values that may be codes for "missing" ────────────────────────────────────────────────────────

CODE_VALUES = (-99999.0, -9999.0, -999.0, -99.0, 99.0, 999.0, 9999.0, 99999.0)   # the codes databases and spreadsheets use
ZERO_SHARE = 0.05             # zeros are suspect from this share of the values (and at least 3)
REPEAT_SHARE = 0.20           # one value is suspect from this share of a continuous column (and at least 5 rows)
MAX_LINES_LISTED = 5
MIN_VALUES = 4                # fewer numbers than this and nothing can be said about what stands out


def missing_code_suspects(text: str, delimiter: str, decimal: str, value_column: str) -> list[dict]:
    """Values of `value_column` that may be codes for 'missing' written as numbers: they would be read as real measurements.
    This is a warning for the user to look at, never a refusal (the reader cannot know), so it also never raises: a file it
    cannot read gives no findings and the reader says what is wrong when the study is built.

    Three findings, each with its count, the size of the column and the first lines:
      code      a value from CODE_VALUES (-999, -9999, 99, ...) that lies outside the range of the other values and farther
                from it than 3 times their spread (the interquartile range, at least 5% of the median's size), or a negative
                code in a column whose other values are all zero or above, or a negative code that appears at least twice
                (a positive one twice is, in percentages and counts, ordinary data). A positive code inside a wide spread of large
                values is not found: this is a hint, not a proof;
      zeros     exact zeros in at least ZERO_SHARE of the values (and 3 or more);
      repeated  one value that fills at least REPEAT_SHARE of the column (and 5 or more rows) in a column with more than 5
                distinct values that are not all whole numbers (counts and percentages repeat legitimately): a filler."""
    try:
        rows = _rows(text, delimiter)
    except ResponseCsvError:
        return []
    if not rows or value_column not in rows[0][1]:
        return []
    vi = rows[0][1].index(value_column)
    parsed: list[tuple[int, float]] = []
    for line, row in rows[1:]:
        if len(row) > vi and row[vi]:
            try:
                parsed.append((line, _number(row[vi], decimal)))
            except ValueError:
                continue
    n = len(parsed)
    if n < MIN_VALUES:
        return []
    values = np.array([v for _, v in parsed])
    findings: list[dict] = []
    lines_of = lambda mask: [parsed[i][0] for i in np.flatnonzero(mask)][:MAX_LINES_LISTED]
    with np.errstate(all="ignore"):
        for code in CODE_VALUES:
            is_code = values == code
            count = int(is_code.sum())
            if not count:
                continue
            others = values[~is_code]
            if len(others) < MIN_VALUES - 1:
                continue
            q1, q3 = np.percentile(others, [25, 75])
            reach = 3 * max(q3 - q1, 0.05 * abs(float(np.median(others))))
            lo, hi = float(others.min()), float(others.max())
            standout = (code < lo and lo - code > reach) or (code > hi and code - hi > reach)
            if standout or (code < 0 and (lo >= 0 or count >= 2)):
                findings.append({"kind": "code", "value": code, "count": count, "of": n, "lines": lines_of(is_code)})
        zeros = values == 0
        nz = int(zeros.sum())
        if nz >= 3 and nz / n >= ZERO_SHARE:
            findings.append({"kind": "zeros", "value": 0.0, "count": nz, "of": n, "lines": lines_of(zeros)})
        distinct, counts = np.unique(values, return_counts=True)
        if len(distinct) > 5 and not np.all(values == np.round(values)):
            top = int(np.argmax(counts))
            value, count = float(distinct[top]), int(counts[top])
            already = any(f["kind"] in ("code", "zeros") and f["value"] == value for f in findings)
            if count >= 5 and count / n >= REPEAT_SHARE and not already:
                findings.append({"kind": "repeated", "value": value, "count": count, "of": n, "lines": lines_of(values == value)})
    return findings


def column_problem(text: str, delimiter: str, decimal: str, column: str) -> str | None:
    """The first cell of `column` that the reader would refuse as a number, said as the reader says it ("line 5: 'ok' is not a
    number"), or None. For step 2, which shows it under the option that chose the column; the reader refuses the same cell when
    the study is built. Never raises: a file it cannot read gives None and the reader says what is wrong."""
    try:
        rows = _rows(text, delimiter)
    except ResponseCsvError:
        return None
    if not rows or column not in rows[0][1]:
        return None
    ci = rows[0][1].index(column)
    for line, row in rows[1:]:
        raw = row[ci] if len(row) > ci else ""
        if raw == "":
            continue
        try:
            _number(raw, decimal)
        except ValueError as e:
            return f"line {line}: {raw!r} {e}"
    return None
