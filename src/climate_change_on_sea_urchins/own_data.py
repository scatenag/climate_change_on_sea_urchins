"""The 'your own data' way into the generic app: three steps. The three steps are filled (MA.2 step_site.py, MA.3 step_response.py, MA.4
step_run.py). Only functions: the interface runs when `render` is called, at every run, and nothing of a study is kept
in the module -- the study's context is passed in (docs/roadmap/MILESTONE-M1.md, 5.1).

Above the steps: the progress across them (from what the session has made). In the guided example started from the landing
page, a hint that says what to do next, drawn inside the step to do just above the button it names (`tour`). A step done when the page starts is folded into one line made from what it produced, with
its whole content under "Show details" (open when the step warns of something, and the line says how many); the step to do is
open, so the results come right after the steps that led to them. A demo
is said once, under the header (and again above its results)."""
from __future__ import annotations

import streamlit as st

from . import chrome, demo, demo_real, step_response, step_run, step_site, tour

STEPS = chrome.STEPS
TOUR_KEY = "ccsu_tour"
REAL_HEADER = "🔬 Your own data — demo with real environmental data"
END_TOUR_BUTTON = "End the guided example"
KNOWN_LAG_HINT = ("The blue box under the first lines says whether the known lag was found; the dashed line on the chart marks it. "
                  "The response was generated with that one lag only: any other lag that passes the correction is not in the series.")


def step_status(ctx) -> tuple[str, str, str]:
    """For each step, 'done', 'current' (the next to do) or 'todo', from the session's files and context."""
    one = bool(ctx.data.get("step1")) and (ctx.workdir / "inputs" / "sst_daily.csv").is_file()
    two = one and bool(ctx.data.get("step2")) and (ctx.workdir / step_response.STUDY_DIR / "study.yaml").is_file()
    three = two and step_run.read_state(ctx)["status"] == "done"
    done = (one, two, three)
    first_open = next((i for i, d in enumerate(done) if not d), None)
    return tuple("done" if d else "current" if i == first_open else "todo" for i, d in enumerate(done))


def tour_hint(status: tuple[str, str, str], download_available: bool = True, is_demo: bool = False, is_real: bool = False,
              known_lag: bool = True, source: str | None = step_response.SOURCE_TEST, run: str = "none") -> str:
    """What to do next in the guided example (`is_demo`: on the synthetic data of the demo; `is_real`: on the copy of the real
    environment of Livorno; `known_lag`: the study's response is a test series, generated with a lag the page can check;
    `source`: the choice of step 2, None when nothing is chosen; `run`: the state of the analysis of step 3). A name in *stars*
    is the label of a button or choice of the steps."""
    if status[0] != "done" and not download_available:
        return ("**Guided example, 1 of 3.** The download of the sea temperature is not available on this server: press "
                f"*{step_site.DEMO_BUTTON}* to go on with synthetic data, or *{demo_real.BUTTON}*. The sea-urchin case, on the first page, shows complete "
                "results.")
    if status[0] != "done":
        return ("**Guided example, 1 of 3.** Click on the sea on the map (or type a latitude and a longitude), give the site a "
                "name and keep the suggested baseline; the optional fields can be left empty. Then type your Copernicus Marine username and password (a free account, "
                "from marine.copernicus.eu) and press *Download the sea-surface temperature*: the download can take a few "
                f"minutes. No account? Press *{step_site.DEMO_BUTTON}* to go through the steps with synthetic data, or *{demo_real.BUTTON}* "
                f"to go through them with a copy of real data, or open the sea-urchin "
                "case, on the first page, for complete results.")
    if status[1] != "done" and source == step_response.SOURCE_UPLOAD:
        return ("**Guided example, 2 of 3.** Choose your CSV file, answer the questions about it and press *Check the file and "
                f"build the study*. No file? Choose *{step_response.SOURCE_TEST}* instead.")
    if status[1] != "done" and source != step_response.SOURCE_TEST:
        return (f"**Guided example, 2 of 3.** Choose *{step_response.SOURCE_TEST}*, just below: the tool makes a response that "
                "follows " + ("the demo's synthetic temperature" if is_demo else "the real temperature of the copy" if is_real
                              else "your site's temperature") + " with a lag you know.")
    if status[1] != "done":
        return (f"**Guided example, 2 of 3.** With *{step_response.SOURCE_TEST}* chosen, keep the suggested values and press "
                "*Generate the test series*, just below: the tool makes a response that follows "
                + ("the demo's synthetic temperature" if is_demo else "the real temperature of the copy" if is_real
                   else "your site's temperature") + " with a lag you know.")
    if status[2] != "done" and run in ("starting", "running"):
        return ("**Guided example, 3 of 3.** The analysis is running: the page follows it step by step, and the result appears "
                "here when it ends.")
    if status[2] != "done":
        button = "Run the analysis" if run == "none" else "Run the analysis again"
        return (f"**Guided example, 3 of 3.** Press *{button}*, just below, and wait: the page follows the analysis as "
                "it runs, step by step.")
    lag = f" {KNOWN_LAG_HINT}" if known_lag else ""
    if is_demo:
        return (f"**Guided example, done.**{lag} Below, each section of results shows one family of analyses, all on "
                f"synthetic data. To use your own site and measurements, press \"← Change choice\" at the top and choose "
                f"\"{chrome.OWN_BUTTON}\".")
    if is_real:
        return (f"**Guided example, done.**{lag} Below, each section of results shows one family of analyses, on a "
                f"copy of real environmental data and {'a test series' if known_lag else 'your series'}. To use your own site and "
                f"measurements, press \"← Change choice\" at the top and choose \"{chrome.OWN_BUTTON}\".")
    return (f"**Guided example, done.**{lag} Below, each "
            "section of results shows one family of analyses; open the glossary for any word you do not know."
            + (f" To use your own measurements, choose *{step_response.SOURCE_UPLOAD}* in step 2." if known_lag else ""))


def _end_tour() -> None:
    st.session_state[TOUR_KEY] = False


DETAILS = "Show details"


def done_line(line: str, warnings: list[str], notices: list[str] = ()) -> str:
    """The line of a step that is done: what it made, how many warnings its details hold and how many known issues of its data."""
    n, k = len(warnings), len(notices)
    return (f"✓ {line}" + (f" · ⚠ {n} warning{'s' if n != 1 else ''}, see details" if n else "")
            + (f" · ⚠ {k} known data issue{'s' if k != 1 else ''}, see details" if k else ""))


def _done_step(n: int, module, ctx) -> None:
    """A step that is done, folded: its title and what it made in one line (with the count of its warnings), its whole content
    under DETAILS (where its choices can still be changed), open when the step warns of something; the known issues of its data
    are marked on the line and do not open it."""
    step, title, _ = chrome.STEPS[n - 1]
    warnings = module.step_warnings(ctx)
    notices = module.step_notices(ctx) if hasattr(module, "step_notices") else []
    with st.container(border=True):
        st.markdown(f"**{chrome.STEP_ICONS[n - 1]} {step} — {title}**")
        st.text(done_line(module.summary_line(ctx), warnings, notices))    # a site name or a label typed by the user: never Markdown
        with st.expander(DETAILS, expanded=bool(warnings)):
            module.render(ctx, title=False)


def badge(ctx) -> None:
    """The one mark of a demo on the page, under its header (the results say it again above them)."""
    if demo.is_demo(ctx):
        st.warning(demo.BANNER.format(seed=demo.seed_of(ctx)), icon="🧪")
    elif demo_real.is_real(ctx):
        st.info(demo_real.reminder(), icon="🌊")


def render(ctx) -> None:
    chrome.inject_css()
    st.header("🔬 Your own data — demo" if demo.is_demo(ctx) else REAL_HEADER if demo_real.is_real(ctx) else "🔬 Your own data")
    badge(ctx)
    st.text(f"Study: {ctx.label or 'none yet'}")
    st.markdown("Your work is not saved: closing the tab loses it. Your files stay in a folder of this session, "
                "deleted after 6 hours without use or when you press *Delete my data*.")
    top = st.container()                       # filled after the steps: a button of a step may have just changed what is done
    touring = bool(st.session_state.get(TOUR_KEY))
    tour.begin(touring)                        # each step marks where its hint goes, above the button the hint names
    before = step_status(ctx)                  # a step done when the page starts is folded; the step to do is open
    for n, module in enumerate((step_site, step_response), start=1):
        if before[n - 1] == "done":
            _done_step(n, module, ctx)
        else:
            module.render(ctx)                 # step 1: site, period, credentials, download; step 2: the response series
    step_run.render(ctx)                       # step 3: run the study and read the result
    status = step_status(ctx)
    with top:
        st.markdown(chrome.progress_html(status), unsafe_allow_html=True)
    if touring:
        hint_step(status, ctx, top)
    tour.begin(False)                          # the places were for this run only


def hint_step(status: tuple[str, str, str], ctx, top) -> None:
    """Draw the hint of the guided example in the step to do (the third once all are done), in the place that step marked above
    its button, or under the progress when it marked none."""
    n = next((i for i, s in enumerate(status, start=1) if s == "current"), 3)
    place = tour.place(n)
    with (place if place is not None else top).container():
        with st.container(border=True):
            st.info(tour_hint(status, step_site.acquisition_available(), demo.is_demo(ctx), demo_real.is_real(ctx),
                              known_lag=(ctx.data.get("step2") or {}).get("kind") == "test",
                              source=st.session_state.get(step_response.SOURCE_KEY), run=step_run.read_state(ctx)["status"]),
                    icon="🧭")
            st.button(END_TOUR_BUTTON, on_click=_end_tour)
