"""Where the guided example draws its hint: inside the step to do, just above the button the hint names (not at the top of the
page, thousands of pixels away from it).

A step marks the place with `slot(n)` right above its main button; `own_data.render`, once every step has been drawn (a button of a
step may have just changed what is done), writes the hint into the place of the step to do. The places live in the session's state
for one run of the page only (`own_data.render` removes them at its end), and only while the guided example is on."""
from __future__ import annotations

import streamlit as st

SLOTS_KEY = "ccsu_tour_slots"


def begin(active: bool) -> None:
    """At the start of a run of the page: no place yet, and none at all when the guided example is off; `begin(False)` at its end
    removes the places of the run."""
    if active:
        st.session_state[SLOTS_KEY] = {}
    else:
        st.session_state.pop(SLOTS_KEY, None)


def slot(step: int) -> None:
    """Mark here the place of the hint of `step` (a later mark of the same step wins: the one nearest its button)."""
    slots = st.session_state.get(SLOTS_KEY)
    if slots is not None:
        slots[step] = st.empty()


def place(step: int):
    """The place marked for `step` in this run, or None."""
    return (st.session_state.get(SLOTS_KEY) or {}).get(step)
