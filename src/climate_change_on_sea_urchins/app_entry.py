"""Entry of the generic app (MA.1). `app.py` calls `render()` at every run: it shows the choice between the sea-urchin
case and the user's own data, keeps the study context of the session, and returns the choice so that `app.py` can run
today's dashboard for the sea-urchin case (with its lock and forced reimport, which belong to that branch only).

Only functions here, no interface at module level: this module is imported once, like any library, and the interface
runs when `render()` is called. The study context lives in `st.session_state` and is passed to the pieces explicitly
(MILESTONE-M1.md, 5.1); nothing of a study is read from `common` and nothing is cached.

The working folder of a session: one per session under the system temporary folder, never shared. Streamlit has no
reliable end-of-session event, so a folder is removed when its session has not been seen for 6 hours (checked when any
session starts) or when its user presses *Delete my data*."""
from __future__ import annotations

import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st

from . import demo, demo_real, landing, own_data, step_response, step_run

CONTEXT_KEY = "ccsu_ctx"
CHOICE_KEY = "ccsu_choice"
KEEP_KEYS = {CONTEXT_KEY, CHOICE_KEY}
RICCI, OWN = "sea-urchin", "own-data"

SESSIONS_ROOT = Path(tempfile.gettempdir()) / "ccsu-sessions"
ALIVE_FILE = ".alive"
MAX_IDLE_SECONDS = 6 * 3600
_SESSION_FOLDER = re.compile(r"^[0-9a-f]{32}$")


@dataclass
class SessionContext:
    """What a session knows about its study; passed to every piece of the interface."""
    session_id: str
    workdir: Path
    label: str | None = None
    data: dict = field(default_factory=dict)      # what the steps have produced in this session (never credentials)

    @classmethod
    def new(cls, label: str | None = None) -> "SessionContext":
        session_id = uuid.uuid4().hex
        workdir = SESSIONS_ROOT / session_id
        workdir.mkdir(parents=True, exist_ok=True)
        touch_alive(workdir)
        return cls(session_id, workdir, label)


def touch_alive(folder: Path) -> None:
    (folder / ALIVE_FILE).touch()


def sweep_stale_sessions(root: Path | None = None, *, keep: str | None = None, now: float | None = None,
                         max_idle: float = MAX_IDLE_SECONDS) -> list[str]:
    """Remove the session folders under `root` not seen for `max_idle` seconds; return their names. Only direct
    children named like a session id are touched: symbolic links, files and anything else are left alone, and the
    folder named `keep` (the session starting) never goes."""
    root = SESSIONS_ROOT if root is None else Path(root)
    if not root.is_dir():
        return []
    now = time.time() if now is None else now
    removed = []
    for entry in sorted(root.iterdir()):
        if entry.is_symlink() or not entry.is_dir() or not _SESSION_FOLDER.match(entry.name) or entry.name == keep:
            continue
        alive = entry / ALIVE_FILE
        last_seen = alive.stat().st_mtime if alive.is_file() else entry.stat().st_mtime
        if now - last_seen > max_idle:
            step_run.kill_recorded(entry)           # an analysis still running in the folder goes with it
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry.name)
    return removed


def session_context() -> SessionContext:
    """The context of this session: created on the first run (sweeping the old folders first), marked alive at
    every run."""
    ctx = st.session_state.get(CONTEXT_KEY)
    if ctx is None:
        sweep_stale_sessions()
        ctx = SessionContext.new()
        st.session_state[CONTEXT_KEY] = ctx
    ctx.workdir.mkdir(parents=True, exist_ok=True)
    touch_alive(ctx.workdir)
    return ctx


def _choose(choice: str) -> None:
    st.session_state[CHOICE_KEY] = choice


def _start_tour() -> None:
    """The guided example: the three steps, with a hint at every step (it ends with the choice, like any other key)."""
    st.session_state[CHOICE_KEY] = OWN
    st.session_state[own_data.TOUR_KEY] = True


def _start_demo() -> None:
    """The demo: the guided example on the synthetic environment of `demo`, with step 1 already done (no account needed)."""
    _start_tour()
    demo.start(st.session_state[CONTEXT_KEY])


def _start_try() -> None:
    """*Try it now*: the guided example on the copy of the Livorno environment (step 1 already done, no account), with the test
    series chosen in step 2."""
    _start_tour()
    demo_real.start(st.session_state[CONTEXT_KEY])
    st.session_state[step_response.SOURCE_KEY] = step_response.SOURCE_TEST


def _change_choice() -> None:
    """Back to the entry, leaving nothing of the other way: every key but the session's own goes."""
    for key in [k for k in st.session_state if k not in KEEP_KEYS]:
        del st.session_state[key]
    ctx = st.session_state.get(CONTEXT_KEY)
    if ctx is not None:                      # what the steps produced goes too (the catalogue's coverage is public: it stays)
        step_run.stop(ctx)                   # and an analysis that is still running
        ctx.label = None
        for key in [k for k in ctx.data if k != "coverage"]:
            del ctx.data[key]
        for child in ctx.workdir.iterdir():
            if child.name != ALIVE_FILE:
                shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
    st.session_state[CHOICE_KEY] = None


DELETE_BUTTON, CONFIRM_DELETE, CANCEL_DELETE = "Delete my data", "Yes, delete my data", "Cancel"
CONFIRM_KEY = "ccsu_confirm_delete"
CONFIRM_TEXT = ("This deletes every file of this session (the series of step 1, the study of step 2, the results of step 3) and "
                "stops an analysis that is running. It cannot be undone.")


def _ask_delete() -> None:
    st.session_state[CONFIRM_KEY] = True


def _cancel_delete() -> None:
    st.session_state[CONFIRM_KEY] = False


def _delete_my_data() -> None:
    """Delete the session's files. After a demo, back to the landing page: the steps of the own-data way would open on the form of
    the credentials, and a demo needs no account."""
    st.session_state[CONFIRM_KEY] = False
    ctx = st.session_state[CONTEXT_KEY]
    was_demo = demo.is_demo(ctx) or demo_real.is_real(ctx)
    step_run.stop(ctx)
    shutil.rmtree(ctx.workdir, ignore_errors=True)
    st.session_state[CONTEXT_KEY] = SessionContext.new()
    if was_demo:
        st.session_state[CHOICE_KEY] = None
        st.session_state[own_data.TOUR_KEY] = False


def delete_control() -> None:
    """*Delete my data*, with a second step: the first press asks, *Yes, delete my data* deletes, *Cancel* goes back."""
    if not st.session_state.get(CONFIRM_KEY):
        st.button(DELETE_BUTTON, on_click=_ask_delete)
        return
    st.warning(CONFIRM_TEXT, icon="🗑️")
    yes, no = st.columns(2)
    yes.button(CONFIRM_DELETE, on_click=_delete_my_data, type="primary")
    no.button(CANCEL_DELETE, on_click=_cancel_delete)


def render() -> str | None:
    """Show the entry or the way chosen; return the choice (None at the entry). For the sea-urchin case only the
    way back is shown here: the dashboard itself is run by `app.py`."""
    ctx = session_context()
    choice = st.session_state.get(CHOICE_KEY)
    if choice is None:
        landing.render(_choose, OWN, RICCI, _start_try, _start_demo)
        return None
    st.button("← Change choice", on_click=_change_choice)
    if choice == OWN:
        own_data.render(ctx)
        delete_control()
    return choice
