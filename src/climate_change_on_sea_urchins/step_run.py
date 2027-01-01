"""Step 3 of the user's own data: run the study and read the result (milestone MA.4, docs/roadmap/MILESTONE-M1.md; ADR-0018).

The analysis runs in a separate process, `ccsu-run-study` (`python -m climate_change_on_sea_urchins.run_study`), started
from the session's study folder and writing into the session's `run` folder. That process receives FILES ONLY: its
environment is built from an allowlist (no Copernicus variable, no credential, no variable of the app's process that is not
named here, a fresh empty HOME) and its arguments are paths. It never sees the credentials of step 1, which the app process
emptied from the page the moment the download button was pressed.

The page follows the run by reading `progress.json` (written atomically by the command at every step), with a fragment that
reruns itself every two seconds while the process runs, outside the global lock; at most MAX_CONCURRENT runs go on at once on a
server process (counted under a lock, and by the pid files of the session folders, each checked against the start time of its
process; the others are told to wait); a run is stopped after MAX_SECONDS, can be interrupted, and is stopped when the user
changes choice, deletes the data, downloads again, builds another study, or the session folder is swept.

What the page says about the result comes from the values (`ccf.csv`, `run.json`): the tests declared, performed and not
performed; the lags that pass the Benjamini-Hochberg correction and the sign of the association relative to the direction
declared as adverse; for a test series with a known lag, the verdict of `known_truth.verify`. The limits of the method are
stated every time. Only functions here; what the step produces lives in `ctx.data` and in the session folder."""
from __future__ import annotations

import fnmatch
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import analyses, catalog, chrome, demo, demo_real, glossary, known_truth, panels, tour
from .panels import data as data_panel, mhw_analysis as lag_panel, theme

MAX_CONCURRENT = 2
MAX_SECONDS = 600                     # an analysis that takes longer is stopped (the real ones take seconds)
_START_LOCK = threading.Lock()       # the count of running analyses and the start of one are one step
RUN_DIR = "run"
PID_FILE = "run.pid"
LOG_FILE = "run.log"
POLL_SECONDS = 2
R_LIBRARY_VARIABLES = ("R_LIBS", "R_LIBS_USER", "R_LIBS_SITE")      # where R looks for packages (the DLNM needs two)
ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "PYTHONPATH", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "SYSTEMROOT",
                 *R_LIBRARY_VARIABLES)
STEP_NAMES = {"load_study": "reading the study", "read_response": "reading the response", "read_sst": "reading the temperature",
              "build_dataset": "building the dataset (monthly table and heatwaves)", "correlate": "correlating",
              "write_results": "writing the results"}
ANALYSIS_STEP = "analysis:"             # run_study.ANALYSIS_STEP (not imported: the page does not import the command)
ECHO_LIMIT = lag_panel.ECHO_LIMIT        # formatted in limits() with the autocorrelation the run measured
# The share of analyses with a lag that passes the correction when the response does not depend on the temperature, measured by
# simulation, with the lag-1 autocorrelation of the month-to-month changes of the anomaly there: the one place of these figures.
# Livorno-like: ADR-0012 and ADR-0000 item 20 (6.2-6.6% with months missing one by one, 7.4-7.9% in runs, 1000 and 2000 runs).
# Demo-like: the methodologist's simulation of 29/12/2026 for B5a (12.0% with the gaps, 14.0% with every month measured).
NULL_RATES = (
    {"on": "a series like the Livorno one (a response independent of the temperature, about half the months missing, 13 lags, "
           "α = 0.05; 1000 and 2000 simulations)", "driver_diff_acf1": -0.17, "band": "6–8%"},
    {"on": "the synthetic temperature of the demo (a test series with no effect, with the monitoring-like gaps or every month "
           "measured, 13 lags, α = 0.05; 300 simulations each)", "driver_diff_acf1": -0.37, "band": "12–14%"},
)
NULL_LIMIT = "null rate"                 # formatted in limits() with the autocorrelation the run measured
# Beyond the two measurements by more than this the rate is not known (ADR-0025, N4 of 31/12): both are given, not the nearer.
NULL_RATE_REACH = 0.05


def null_rate_limit(acf1: float | None, declared: int | None = None) -> str:
    """The limit of the p values, with the number of lags the run declared (`tests.declared` of run.json), the measured null rate
    whose autocorrelation is nearer the run's (on a tie the higher rate), and what it was measured on; both, with their
    conditions, for a run that does not say its autocorrelation (or where it is not a number, as with a constant driver), and
    for one whose autocorrelation is farther than NULL_RATE_REACH from every measurement, saying the rate is not known."""
    declared_words = f"the {declared} declared" if declared is not None else "all the lags declared"
    head = ("The p values are **Spearman's, corrected by Benjamini-Hochberg over the lags that were actually tested** (not "
            f"{declared_words} when some had too few pairs). The first differences are autocorrelated, which makes each p a little "
            "too small: ")
    words = lambda r: (f"in a simulation on {r['on']}, where the lag-1 autocorrelation of the month-to-month changes of the "
                       f"anomaly is {r['driver_diff_acf1']:+.2f}, {r['band']} of analyses showed a lag that passes the correction")
    if acf1 is None or not math.isfinite(acf1):
        return head + "; ".join(words(r) for r in NULL_RATES) + ". With a shorter series or another autocorrelation it can differ."
    measured = [r["driver_diff_acf1"] for r in NULL_RATES]
    acf1 = round(acf1, 2)                          # as the line writes it: the test and the words agree at the bounds
    if not min(measured) - NULL_RATE_REACH - 1e-9 <= acf1 <= max(measured) + NULL_RATE_REACH + 1e-9:
        return (head + "; ".join(words(r) for r in NULL_RATES) + f"; here it is {acf1:+.2f}, outside the range measured, so the "
                "rate for this run is not known.")
    nearest = min(NULL_RATES, key=lambda r: (abs(r["driver_diff_acf1"] - acf1), -NULL_RATES.index(r)))
    return (head + words(nearest) + f"; here it is {acf1:+.2f}, nearer that one. With a shorter series or another "
            "autocorrelation it can differ.")


LIMITS = (
    "It looks for the **non-seasonal association only**: the driver is the monthly temperature anomaly, so a dependence that goes "
    "through the seasonal part of the temperature alone is not seen.",
    "It correlates **first differences of consecutive real months** (a month without a measurement, or one that follows one "
    "without, gives no pair): the number of pairs at every lag is in the table.",
    NULL_LIMIT,
    ECHO_LIMIT,
    "An association is not a cause, and a lag that does not pass the correction is not evidence of no effect.",
)
GRID_LIMIT = ("The temperature is the mean over the grid cells around the site ({grid}): near an island, a lagoon or a strait it "
              "may not represent the water your organisms live in.")


def limits(run: dict) -> list[str]:
    """The limits of the method, the grid's from the run's own download records (`panels.data.grid_words`); none of the grid for
    the synthetic data of the demo, which have no grid cell behind them. The echo's limit and the null rate's say the
    autocorrelation the run measured (`parameters.driver_diff_acf1`), the null rate's the lags it declared (`tests.declared`)."""
    acf1 = run.get("parameters", {}).get("driver_diff_acf1")
    declared = (run.get("tests") or {}).get("declared")
    lines = [lag_panel.echo_limit(acf1) if line is ECHO_LIMIT else null_rate_limit(acf1, declared) if line is NULL_LIMIT else line
             for line in LIMITS]
    if demo.run_seed(run) is not None:
        return lines
    return [*lines[:3], GRID_LIMIT.format(grid=data_panel.grid_words(run)), *lines[3:]]


# ── the process ──────────────────────────────────────────────────────────────────────────────────

def r_library_paths(parent: dict) -> str | None:
    """The R libraries `parent` sees (R's .libPaths(), joined by ':'), or None without Rscript. A user library is found from
    HOME, which the analysis process does not get: without this, R there would not find packages installed for the user."""
    rscript = shutil.which("Rscript", path=parent.get("PATH"))
    if rscript is None:
        return None
    env = {k: v for k, v in parent.items() if k in ENV_ALLOWLIST or k == "HOME"}      # nothing secret reaches R either
    try:
        done = subprocess.run([rscript, "-e", "cat(.libPaths(), sep = ':')"], env=env, capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (done.stdout.strip() or None) if done.returncode == 0 else None


def child_env(parent: dict, home: Path) -> dict:
    """The environment of the analysis process: the allowlisted variables of `parent`, a fresh empty HOME, the R libraries of
    `parent` when it names none (R_LIBS), one thread for the numerical libraries, and nothing else."""
    env = {k: v for k, v in parent.items() if k in ENV_ALLOWLIST}
    if not any(k in env for k in R_LIBRARY_VARIABLES) and (libs := r_library_paths(parent)):
        env["R_LIBS"] = libs
    env["HOME"] = str(home)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[threads] = "1"
    return env


def build_command(study: Path, inputs: Path, out: Path) -> list[str]:
    return [sys.executable, "-m", "climate_change_on_sea_urchins.run_study", str(study), "--inputs", str(inputs), "--out", str(out)]


def _starttime(pid: int) -> str | None:
    """The start time of a process in clock ticks since boot (Linux), or None when it cannot be read or the process is gone or a
    zombie: a pid file is trusted only together with it, because a pid alone can be reused by an unrelated process."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[-1].split()
    except OSError:
        return None
    return None if fields[0] == "Z" else fields[19]


def write_pid_file(path: Path, pid: int) -> None:
    path.write_text(f"{pid} {_starttime(pid) or ''}".strip())


def _recorded(pid_file: Path) -> int | None:
    """The pid of the analysis the file records if that very process is still running, else None."""
    try:
        parts = pid_file.read_text().split()
        pid = int(parts[0])
    except (OSError, ValueError, IndexError):
        return None
    if len(parts) < 2:
        return None                        # without the start time we cannot tell it is ours
    return pid if _starttime(pid) == parts[1] else None


def running_elsewhere(root: Path) -> int:
    """How many analyses are running now under the session folders of `root`."""
    return sum(1 for f in root.glob(f"*/{PID_FILE}") if _recorded(f) is not None)


def kill_recorded(folder: Path) -> None:
    """Stop the analysis a session folder records, if it still runs (used when the folder is swept)."""
    pid = _recorded(folder / PID_FILE)
    if pid is not None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except OSError:
                break
            time.sleep(0.2)
            if _starttime(pid) is None:
                break


def start(ctx, sessions_root: Path) -> str | None:
    """Start the analysis of the session's study. Returns None if it started, else why it did not."""
    study = ctx.workdir / "study"
    if not (study / "study.yaml").is_file():
        return "Build the study in step 2 first."
    if running(ctx):
        return "An analysis is already running in this session."
    reset(ctx)
    out = ctx.workdir / RUN_DIR
    home = ctx.workdir / "home"
    home.mkdir(exist_ok=True)
    with _START_LOCK:                       # the count and the start are one step: two sessions cannot both take the last slot
        if running_elsewhere(sessions_root) >= MAX_CONCURRENT:
            return (f"The server is running {MAX_CONCURRENT} analyses already: wait a moment and press the button again. "
                    "Each takes from a few seconds to a minute.")
        try:
            with open(ctx.workdir / LOG_FILE, "wb") as log:
                proc = subprocess.Popen(build_command(study / "study.yaml", study, out), env=child_env(dict(os.environ), home),
                                        cwd=str(home), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            write_pid_file(ctx.workdir / PID_FILE, proc.pid)
        except OSError as e:
            (ctx.workdir / PID_FILE).unlink(missing_ok=True)
            return f"The analysis could not be started ({type(e).__name__}: {str(e).replace(str(ctx.workdir), '<session folder>')})."
    ctx.data["run"] = {"proc": proc, "started": time.time(), "interrupted": False, "timed_out": False}
    return None


def running(ctx) -> bool:
    run = ctx.data.get("run")
    return bool(run) and run["proc"].poll() is None


def stop(ctx) -> None:
    """Stop the analysis of the session if it is running (its whole process group)."""
    run = ctx.data.get("run")
    if run and run["proc"].poll() is None:
        try:
            os.killpg(run["proc"].pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            run["proc"].wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(run["proc"].pid, signal.SIGKILL)
            except OSError:
                pass
        run["interrupted"] = True
    (ctx.workdir / PID_FILE).unlink(missing_ok=True)


def reset(ctx) -> None:
    """The analysis, its results and its process go: what they were made from has changed."""
    stop(ctx)
    ctx.data.pop("run", None)
    shutil.rmtree(ctx.workdir / RUN_DIR, ignore_errors=True)
    (ctx.workdir / LOG_FILE).unlink(missing_ok=True)


def describe_variables(run: dict) -> str | None:
    """The monthly variables in the dataset, from the run's coverage: what each covers, how many months have a value. None when
    the study has only the temperature."""
    variables = run["coverage"].get("variables")
    if not variables:
        return None
    parts = [f"{catalog.get(i).label}: {v['months_with_value']} months with a value ({v['months_without_value']} without), "
             f"{v['first']} to {v['last']}" for i, v in variables.items()]
    unread = "".join(f" {catalog.get(i).label}: {analyses.IN_DATASET_ONLY_NOTE}." for i in variables if i in analyses.IN_DATASET_ONLY)
    return "Monthly variables in the dataset: " + "; ".join(parts) + "." + unread


STATE_WORDS = {"runs": "ran", "pending": "possible, not run", "not_applicable": "off", "failed": "failed"}


USUAL_TIME = "An analysis usually takes under a minute."
STEP_MARKS = {"done": "✓", "running": "⏳", "pending": "·"}


def step_words(name: str | None) -> str:
    """A step of the command in plain words: an analysis by its name in the registry, the other steps by STEP_NAMES."""
    if name and name.startswith(ANALYSIS_STEP):
        analysis_id = name[len(ANALYSIS_STEP):]
        return next((a.label for a in analyses.ANALYSES if a.id == analysis_id), analysis_id)
    return STEP_NAMES.get(name, name or "start")


def steps_markdown(steps: list[dict]) -> str:
    """The steps of the run, one per line: ✓ done, ⏳ the one running (in bold), · still to do."""
    lines = []
    for s in steps:
        words = step_words(s["name"])
        mark = STEP_MARKS.get(s["status"], "·")
        lines.append(f"{mark} **{words}**" if s["status"] == "running" else f"{mark} {words}")
    return "  \n".join(lines)


def analyses_caption(states: list[dict]) -> str:
    """The caption of the table of the analyses, from the states: the word for an analysis the command does not run is
    defined only when one is in the table."""
    text = "Every analysis of the tool, for this study: which ones ran"
    if any(s["status"] == "pending" for s in states):
        text += (f", which ones its data allow (\"{STATE_WORDS['pending']}\": the data are there, this version does not run it "
                 "yet)")
    return text + " and which are off, with the reason. An analysis that is off wrote no file."


def analyses_table(states: list[dict]) -> pd.DataFrame:
    """The analyses of the tool and what this study allows, as the page shows them: one row each, the state in words, why (said
    as the page says it, `panels.user_reason`), and the note about a choice the code fixes or what the analysis assumes. Built
    from analyses.json only."""
    return pd.DataFrame([{"analysis": s["label"], "state": STATE_WORDS[s["status"]],
                          "why": "; ".join(panels.user_reason(r) for r in s["reasons"]), "note": s["note"] or ""} for s in states])


def hide_session_paths(states: list[dict], workdir: Path) -> list[dict]:
    """The states with the session folder's path replaced in every reason: an error of an analysis may name one."""
    return [{**s, "reasons": [r.replace(str(workdir), "<session folder>") for r in s["reasons"]]} for s in states]


def read_state(ctx) -> dict:
    """What the page needs: status (starting, running, done, failed, interrupted), the step, the error, the elapsed seconds."""
    run = ctx.data.get("run")
    if not run:
        return {"status": "none"}
    progress_file = ctx.workdir / RUN_DIR / "progress.json"
    progress = {}
    if progress_file.is_file():
        try:
            progress = json.loads(progress_file.read_text())
        except (OSError, ValueError):
            progress = {}
    returncode = run["proc"].poll()
    elapsed = round(time.time() - run["started"])
    if returncode is None and elapsed > MAX_SECONDS:
        stop(ctx)
        run["timed_out"] = True
        returncode = run["proc"].poll()
    if returncode is None:
        return {"status": "running" if progress else "starting", "step": progress.get("step"), "steps": progress.get("steps", []),
                "elapsed": elapsed}
    (ctx.workdir / PID_FILE).unlink(missing_ok=True)
    if run.get("timed_out"):
        return {"status": "failed", "step": progress.get("step"), "elapsed": elapsed,
                "error": f"The analysis took longer than {MAX_SECONDS // 60 or 1} minute(s) and was stopped."}
    if run.get("interrupted"):
        return {"status": "interrupted", "elapsed": elapsed}
    if progress.get("status") == "done" and returncode == 0:
        return {"status": "done", "elapsed": elapsed}
    if progress.get("error"):
        error = str(progress["error"])[:1500]                         # the head of the command's own message
    else:
        try:
            error = (ctx.workdir / LOG_FILE).read_text(errors="replace")[-1500:]      # the tail of what it printed
        except OSError:
            error = ""
        error = error or f"the process exited with code {returncode}"
    return {"status": "failed", "step": progress.get("step"), "error": error.replace(str(ctx.workdir), "<session folder>"),
            "elapsed": elapsed}


# ── what the result says ─────────────────────────────────────────────────────────────────────────

def run_alpha(run: dict) -> float:
    """The study's α as the run wrote it (`parameters.alpha`); 0.05 for a run that does not say it."""
    return run.get("parameters", {}).get("alpha", 0.05)


def significant_lags(ccf: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    tested = ccf[ccf["p_value"].notna()]
    return tested[tested["p_bh"] < alpha].sort_values("lag")


def echo_sentence(sig: pd.DataFrame, alpha: float) -> str:
    """The lags that pass the correction and are marked as probable echoes, each with the kept lags its partial correlation was
    computed on, then those whose partial could not be computed; "" without any."""
    parts = []
    for k, cond, lags in lag_panel.echo_groups(sig):
        many = len(lags) > 1
        parts.append(f"{'Lags' if many else 'Lag'} {lag_panel.and_list(lags)} also pass{'' if many else 'es'} the correction but "
                     f"{'are' if many else 'is'} no longer significant once {lag_panel.accounted(cond)} accounted for (partial p ≥ "
                     f"{alpha:g}): probably {'echoes' if many else 'an echo'} of lag {k}, as first differences can produce.")
    unchecked = lag_panel.unchecked_lags(sig)
    if unchecked:
        many = len(unchecked) > 1
        parts.append(f"{'Lags' if many else 'Lag'} {lag_panel.and_list(unchecked)} also pass{'' if many else 'es'} the correction; "
                     f"whether {'they are echoes' if many else 'it is an echo'} was not checked: the partial correlation could not "
                     "be computed.")
    return " ".join(parts)


def describe_result(ccf: pd.DataFrame, run: dict) -> str:
    """A sentence from the values, never a fixed conclusion: the lags that pass the correction at the run's α, the kept ones with
    their numbers, then those marked as probable echoes of a stronger lag."""
    alpha = run_alpha(run)
    tests = run["tests"]
    head = (f"{tests['performed']} of {tests['declared']} lags were tested "
            f"({len(tests['not_performed'])} had too few pairs).")
    if tests["performed"] == 0:
        return head + " No lag could be tested: nothing can be said about the association."
    if tests["performed"] < tests["declared"]:
        head += f" The correction is over the {tests['performed']} tested."
    sig = significant_lags(ccf, alpha)
    if sig.empty:
        return head + f" No lag passes the Benjamini-Hochberg correction (p corrected < {alpha:g})."
    parts = []
    for r in sig[lag_panel.echo_state(sig) == "kept"].itertuples():
        way = "toward the adverse direction" if r.r_toward_adverse > 0 else "away from the adverse direction"
        parts.append(f"lag {int(r.lag)} (r = {r.spearman_r:+.2f}, after a rise of the anomaly the response moves {way}, "
                     f"p corrected {theme.fmt_p(r.p_bh)}, {int(r.n)} pairs)")
    text = head + f" Passing the Benjamini-Hochberg correction (p corrected < {alpha:g}): " + "; ".join(parts) + "."
    echoes = echo_sentence(sig, alpha)
    return text + (" " + echoes if echoes else "")


def describe_verdict(verdict: dict) -> str:
    k = verdict["known_lag"]
    alpha = verdict.get("alpha", 0.05)
    others = [lag for lag in verdict["lags_significant_after_bh"] if lag != k]
    echo_of = {e["lag"]: e["echo_of"] for e in verdict.get("probable_echoes", []) if e["lag"] in others}
    if verdict["recovered"]:
        text = (f"The known lag was FOUND: the largest |r| is at lag {k}, the known lag, with the expected sign "
                f"(r toward adverse = {verdict['r_toward_adverse_at_lag']:+.2f}) and corrected p {theme.fmt_p(verdict['p_bh_at_lag'])}.")
    else:
        top, r_adv, p = verdict["top_lag"], verdict["r_toward_adverse_at_lag"], verdict["p_bh_at_lag"]
        if top is None or p is None:
            why = "the known lag was not tested (too few pairs)"
        elif top != k:
            why = f"the largest |r| is at lag {top}, not at {k}"
        elif r_adv is not None and r_adv <= 0:
            why = "the sign is the opposite of the expected one"
        else:
            why = f"corrected p is {p:.2f}, not below {alpha:g}"
        text = f"The known lag ({k}) was NOT found: {why}."
    if "probable_echoes" in verdict and others:          # the marks were computed: echoes, unmarked and not checked apart
        unchecked = [lag for lag in others if lag in verdict.get("not_checked", [])]
        rest = [lag for lag in others if lag not in echo_of and lag not in unchecked]
        groups: dict = {}
        for lag in others:
            if lag in echo_of:
                groups.setdefault(echo_of[lag], []).append(lag)
        parts = [f"{', '.join(str(x) for x in lags)} (probable echo{'es' if len(lags) > 1 else ''} of lag {s})"
                 for s, lags in groups.items()]
        if rest:
            parts.append(f"{', '.join(str(x) for x in rest)} (not marked as an echo, which does not make "
                         f"{'them' if len(rest) > 1 else 'it'} real)")
        if unchecked:
            parts.append(f"{', '.join(str(x) for x in unchecked)} (whether {'they are echoes' if len(unchecked) > 1 else 'it is an echo'} "
                         "could not be checked)")
        text += " Other lags also pass the correction: " + "; ".join(parts) + "."
    elif others:
        text += " Other lags also pass the correction: " + ", ".join(str(o) for o in others) + "."
    return text


def ccf_figure(ccf: pd.DataFrame, alpha: float = 0.05, *, adverse_direction: str | None = None,
               known_lag: int | None = None) -> go.Figure:
    """Spearman r by lag, with the key of the theme (`theme.key_caption`): the lags that pass the Benjamini-Hochberg correction
    saturated and marked ★ (not by colour alone), those that pass and are marked as a probable echo of a stronger lag lighter and
    marked ≈, with the lag they echo in the hover, those whose partial could not be computed lighter and marked ?; the others
    light grey, outlined; a lag not tested has no bar (the table says why). The y axis says which side of 0 goes toward the
    declared adverse direction; for a test series, a dashed line marks the lag it was generated with."""
    tested = ccf[ccf["p_value"].notna()].copy()
    state = lag_panel.echo_state(tested)
    tested["echo_lag"] = tested["echo_of"] if "echo_of" in tested.columns else pd.NA
    up = tested["lag"].isin(set(significant_lags(ccf, alpha)["lag"]))
    tested["p_shown"] = tested["p_bh"].map(theme.p_text)
    hover = "lag %{x}: r = %{y:+.2f}, p corrected: %{customdata[0]}, %{customdata[1]} pairs"
    fig = go.Figure()
    for name, color, mark, rows, extra in (
            (f"{theme.STAR} passes the Benjamini-Hochberg correction (p corrected < {alpha:g})", theme.PASS, theme.STAR,
             tested[up & (state == "kept")], ""),
            (f"{theme.ECHO} passes, probable echo of a stronger lag", theme.PASS_LIGHT, theme.ECHO, tested[up & (state == "echo")],
             "<br>probable echo of lag %{customdata[2]}"),
            (f"{theme.UNCHECKED} passes, partial correlation could not be computed", theme.PASS_LIGHT, theme.UNCHECKED,
             tested[up & (state == "not checked")], "<br>partial correlation could not be computed"),
            ("does not pass it", theme.NOT_PASS, None, tested[~up], "")):
        if len(rows):
            fig.add_bar(x=rows["lag"], y=rows["spearman_r"], name=name, marker=theme.state_marker([color] * len(rows)),
                        text=[mark] * len(rows) if mark else None, textposition="outside",
                        customdata=rows[["p_shown", "n", "echo_lag"]].astype(object).to_numpy(),
                        hovertemplate=hover + extra + "<extra></extra>")
    fig.add_hline(y=0, line_color="#6c757d", line_width=1)
    if known_lag is not None:
        fig.add_shape(type="line", x0=known_lag, x1=known_lag, xref="x", y0=0, y1=1, yref="paper",
                      line=dict(color=theme.DEEP, width=2, dash="dash"))
        fig.add_annotation(x=known_lag, y=1, xref="x", yref="paper", text=f"known lag ({known_lag})", showarrow=False,
                           yanchor="bottom", font=dict(color=theme.DEEP, size=12))
    fig.update_layout(showlegend=True)              # also with one trace: grey means "does not pass"
    fig.update_xaxes(title_text="lag (months)", dtick=1)
    title = "Spearman r"
    if adverse_direction in ("decrease", "increase"):
        side = "below" if adverse_direction == "decrease" else "above"
        title += f"<br><sup>adverse direction: {adverse_direction}; {side} 0 = toward it</sup>"
    fig.update_yaxes(title_text=title)
    return fig


# ── the interface ────────────────────────────────────────────────────────────────────────────────

RESULT_HELP = {
    "lag": glossary.definition("Lag"), "r": glossary.definition("Correlation (Spearman's r)"),
    "r toward adverse": "r with its sign set so that a positive value means: after a rise of the anomaly the response moves toward "
                        "the adverse direction you declared.",
    "p": glossary.definition("p value"), "p corrected": glossary.definition("Benjamini-Hochberg (BH) correction"),
    "pairs": "Pairs of first differences at this lag: each needs two consecutive months with a measurement.",
    "passes": "Whether the lag passes the Benjamini-Hochberg correction at the study's α (the box above says it): ★ yes; ≈ yes, "
              "but probably an echo of a stronger lag; ? yes, whether it is an echo could not be checked; no; — not tested (and why).",
    "echo of": "For a lag that passes the correction: the stronger lag it is a probable echo of (it is no longer significant once "
               "the stronger lags are accounted for), or that this could not be checked. " + lag_panel.READING_AID.capitalize()
               + "; a lag without the mark can still be an echo or a chance result.",
}


NOT_TESTED = "— (too few pairs)"      # when run.json gives no reason for a lag not tested


def not_tested_text(lag: int, run: dict | None) -> str:
    """What the column "passes" of a lag not tested shows: the reason `run.json` gives for it (`tests.not_performed`), else NOT_TESTED."""
    reasons = {int(x["lag"]): x.get("reason") for x in ((run or {}).get("tests") or {}).get("not_performed") or []}
    return f"— ({reasons[int(lag)]})" if reasons.get(int(lag)) else NOT_TESTED


PASS_NO, PASS_UNTESTED = "no", "—"
PASS_MARKS = {"kept": theme.STAR, "echo": theme.ECHO, "not checked": theme.UNCHECKED}


def pass_marks(ccf: pd.DataFrame, alpha: float) -> list[str]:
    """Whether each lag passes the Benjamini-Hochberg correction at the run's α, with the mark of the key (`theme.key_caption`):
    ★ kept, ≈ probable echo, ? not checked; "no" for a lag tested that does not pass, "—" for one not tested."""
    state = lag_panel.echo_state(ccf)
    return [PASS_UNTESTED if pd.isna(p) else f"{PASS_MARKS.get(e, theme.STAR)} yes" if q < alpha else PASS_NO
            for p, q, e in zip(ccf["p_value"], ccf["p_bh"], state)]


def result_table(ccf: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """The table of step 3: one row per lag, whether it passes the correction at the run's α (`pass_marks`), and the echo mark
    in words; the p values stay numbers (`result_view` shows them)."""
    state = lag_panel.echo_state(ccf)
    echo_of = ccf["echo_of"] if "echo_of" in ccf.columns else pd.Series(pd.NA, index=ccf.index)
    words = [f"probable echo of lag {int(e)}" if st_ == "echo" else
             "not checked: partial correlation could not be computed" if st_ == "not checked" else "" for e, st_ in zip(echo_of, state)]
    table = ccf.rename(columns={"n": "pairs", "spearman_r": "r", "r_toward_adverse": "r toward adverse", "p_value": "p",
                                "p_bh": "p corrected"}).assign(**{"passes": pass_marks(ccf, alpha), "echo of": words})
    return table[["lag", "pairs", "r", "r toward adverse", "p", "p corrected", "passes", "echo of"]]


def result_view(ccf: pd.DataFrame, run: dict | None = None):
    """The table as step 3 shows it: p values through `theme.p_text`, r with its sign, and for a lag not tested the reason
    (`not_tested_text`) in the text column "passes": the browser draws an empty p cell with the table's placeholder, whatever
    the Styler says. The p columns stay numbers, so they sort as numbers."""
    table = result_table(ccf, run_alpha(run or {}))
    untested = table["p"].isna()
    table.loc[untested, "passes"] = [not_tested_text(lag, run) for lag in table.loc[untested, "lag"]]
    return theme.styled(table, {"r": "{:+.2f}", "r toward adverse": "{:+.2f}"})


RESULT_ANCHOR = "ccsu-result"
# The anchor and the script that goes to it, in one fixed piece of HTML of the app (no value of the run in it).
# The script waits a moment, so that the result under the anchor is on the page and the page is long enough to scroll to it.
SCROLL_HTML = (f'<div id="{RESULT_ANCHOR}"></div><script>setTimeout(function () {{'
               f'const e = document.getElementById("{RESULT_ANCHOR}");'
               "if (e) {e.scrollIntoView({behavior: 'smooth', block: 'start'});}}, 600);</script>")


def scroll_to_result() -> bool:
    """Go to the result once: `st.html` with its script. A Streamlit without `unsafe_allow_javascript` (its version is not
    known here) refuses the argument: the page then stays where it is. True when the script was sent."""
    try:
        st.html(SCROLL_HTML, unsafe_allow_javascript=True)
    except TypeError:
        return False
    return True
# Names of files never put in the ZIP of the results: none is written by the app or the command (the credentials of step 1 are
# never written to a file), the rule is a second guard on a folder of the session.
ZIP_EXCLUDED = ("*.netrc", ".*", "*credential*", "*secret*", "*token*", "*.env", "*.log", "*.pid")
ZIP_FOLDERS = (RUN_DIR, "study")      # the results with run.json, and the study with the manifests of its inputs


def zip_excluded(name: str) -> bool:
    return any(fnmatch.fnmatch(name.lower(), pattern) for pattern in ZIP_EXCLUDED)


def results_zip(workdir: Path) -> bytes:
    """The ZIP of the run folder (every file of the results, run.json, the dataset and its manifest) and of the study folder
    (study.yaml, the response, the inputs and their manifests), built in memory with the standard library. Symbolic links and the
    files named like ZIP_EXCLUDED are left out; analyses.json goes in with the session folder's path hidden, as the page shows it."""
    buffer = io.BytesIO()
    analyses_json = workdir / RUN_DIR / "analyses.json"
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ZIP_FOLDERS:
            root = workdir / folder
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if path.is_symlink() or not path.is_file():
                    continue
                if any(zip_excluded(part) for part in path.relative_to(workdir).parts):
                    continue
                name = path.relative_to(workdir).as_posix()
                if path == analyses_json:
                    doc = json.loads(path.read_text())
                    doc["analyses"] = hide_session_paths(doc["analyses"], workdir)
                    z.writestr(name, json.dumps(doc, indent=2) + "\n")
                else:
                    z.write(path, name)
    return buffer.getvalue()


def zip_name(label: str | None, finished_at: str) -> str:
    """The name of the ZIP: the study's label and the day the run finished, in letters, digits, dot, dash and underscore only."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", (label or "").strip()).strip("-.") or "study"
    return f"{stem[:60]}_{finished_at[:10]}_results.zip"


def _show_result(ctx) -> None:
    out = ctx.workdir / RUN_DIR
    ccf = pd.read_csv(out / "ccf.csv")
    run = json.loads((out / "run.json").read_text())
    if (ctx.data.get("run") or {}).pop("scroll", False):
        scroll_to_result()
    if demo.run_seed(run) is not None:                  # from the provenance of the run: its temperature is the demo's
        st.warning(demo.results_banner(run), icon="🧪")
    elif demo_real.run_copy(run) is not None:           # from the provenance of the run: its environment is the copy of real data
        st.info(demo_real.results_banner(demo_real.run_copy(run), run), icon="🌊")
    if run["tests"]["performed"] == 0:
        st.warning("The analysis ran, but it could not test any lag.")
    else:
        st.success("The analysis finished.")
    st.write(describe_result(ccf, run))
    known_lag = None
    if run.get("response_manifest"):
        verdict = known_truth.verify(out)
        known_lag = verdict["known_lag"]
        st.info(describe_verdict(verdict) + " (The response of this study was generated with that lag.)")
    p = run["parameters"]
    st.caption("Spearman r between the first difference of the temperature anomaly k months earlier and of the response, by lag.")
    theme.show(ccf_figure(ccf, run_alpha(run), adverse_direction=p.get("adverse_direction"), known_lag=known_lag), height=340,
               key="s3_ccf")
    st.caption(theme.key_caption())
    st.dataframe(result_view(ccf, run), hide_index=True, placeholder=theme.MISSING,
                 column_config={c: st.column_config.Column(help=h) for c, h in RESULT_HELP.items()})
    st.caption(f"Driver: {p['driver']} against the climatology {p['climatology_baseline'][0]}–{p['climatology_baseline'][1]}; "
               f"response: `{p['response_label']}` (adverse direction: {p['adverse_direction']}); lags 0 to {p['max_lag_months']}; "
               f"transform: {p['transform']}; pairs: {p['pairs']}; correction: {p['correction']}.")
    excluded = run["coverage"]["temperature"]["incomplete_months"]
    if excluded:
        st.caption(f"{len(excluded)} month(s) with a missing temperature day have no monthly temperature.")
    states = json.loads((out / "analyses.json").read_text())["analyses"]
    states = hide_session_paths(states, ctx.workdir)
    variables = describe_variables(run)
    if variables:
        st.caption(variables)
    st.divider()
    st.markdown("### Explore the results")
    st.caption("The data, the heatwaves and every analysis the tool ran on this study, in sections like those of the dashboard of "
               "the case the tool was born from.")
    glossary.render()
    panels.render_sections(out, states)
    st.divider()
    st.markdown("**All the analyses of this tool**")
    st.caption(analyses_caption(states))
    st.table(analyses_table(states).set_index("analysis"))
    workdir = ctx.workdir
    st.download_button("Download all results (ZIP)", lambda: results_zip(workdir),       # built when pressed, never kept
                       file_name=zip_name(ctx.label or run["study"]["id"], run["finished_at"]), mime="application/zip",
                       key="s3_zip", help="Every file of this run (the results, run.json with the provenance, the dataset) and "
                                          "of the study (study.yaml, your response file, the environmental series and their "
                                          "manifests).")
    st.markdown("**What this result is, and is not**")
    for line in limits(run):
        st.markdown(f"- {line}")


@st.fragment(run_every=POLL_SECONDS)
def _follow(ctx) -> None:
    state = read_state(ctx)
    if state["status"] in ("starting", "running"):
        label = step_words(state["step"]) if state["status"] == "running" and state.get("step") else "starting"
        st.info(f"Running: {label} ({state['elapsed']} s). {USUAL_TIME}")
        done = sum(1 for s in state.get("steps", []) if s["status"] == "done")
        if state.get("steps"):
            st.progress(done / len(state["steps"]), text=f"{done} of {len(state['steps'])} steps done")
            st.markdown(steps_markdown(state["steps"]))
        if st.button("Interrupt the analysis", key="s3_interrupt"):
            stop(ctx)
            st.rerun()
    else:
        if ctx.data.get("run"):
            ctx.data["run"]["scroll"] = True          # the run just ended: the page goes to its result once
        st.rerun()


def render(ctx) -> None:
    chrome.step_title(3)
    if not (ctx.workdir / "study" / "study.yaml").is_file():
        st.info("Build the study in step 2 first: then the button that runs every analysis your data allow appears here.")
        return
    state = read_state(ctx)
    tour.slot(3)                                               # the guided example's hint: above the button, or the result
    if state["status"] in ("none", "interrupted", "failed", "done"):
        label = "Run the analysis again" if state["status"] != "none" else "Run the analysis"
        if st.button(label, key="s3_run", type="primary"):
            problem = start(ctx, ctx.workdir.parent)           # the session folders are siblings under the sessions root
            if problem:
                st.warning(problem)
            state = read_state(ctx)
    if state["status"] in ("starting", "running"):
        _follow(ctx)
    elif state["status"] == "interrupted":
        st.warning("The analysis was interrupted: press *Run the analysis again* to start it over.")
    elif state["status"] == "failed":
        st.error(f"The analysis did not complete at the step {step_words(state.get('step'))}:")
        st.code(str(state["error"])[-1500:], language=None)
        st.caption("The message above is the analysis's own. What it names comes from step 1 (the temperature) or step 2 (the "
                   "study and your file): change it there, then press *Run the analysis again*.")
    elif state["status"] == "done":
        _show_result(ctx)
