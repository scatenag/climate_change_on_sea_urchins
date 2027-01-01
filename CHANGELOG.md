# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Decided

- 31/12, by delegation of the project owner (method decisions of the generic engine to subagents): the methodologist, challenged by
  an independent one, confirmed or changed each PROVISIONAL choice listed in the owner's summary of pending decisions of 31/12 (the seven of ADR-0025, those of 26–29/12 in ADR-0013, ADR-0025, ADR-0026, the minor ones of F2–F6); the
  record is the section «Decisioni per delega del proprietario (31/12/2026)» of ADR-0025, and the provisional texts stay as history.
  Confirmed: the MMM threshold of the dose, the forecast off unless declared, no ARIMA pre-whitening until V3.1, quiet years at 0,
  the DLNM of the engine, the seasonal SEA null and the other new tests, the two seas out of the Mediterranean box, land points
  refused, the wider box on coarse grids, the heatwave year from July, speciation anywhere, the wide ranges of the world checks, the
  echo mark, the study's alpha in step 3, Bonferroni on the annual break, the two demos, the test series with gaps, the minor choices
  of F2–F6. Corrected wordings: the pH share needs a decline only (no Mann-Whitney gate, as the code does), and the dose's partial test
  is a regression with AR(1) errors (GLSAR), not HAC; the null of that test measured again with 45% of months missing (7.8–8.3%, and
  11–12% for very persistent series: within the error of 400 studies of the levels measured with 20%). New: the dose verdict names the windows where only the partial test holds, those
  where the two tests disagree in sign, and windows in both directions (`mixed_directions`); the Pettitt means are declared in the
  output; the null-rate line of step 3 says the rate is not known far from both measurements; the map opens on the world; the
  Copernicus Marine credit keeps its wording and gives each product's DOI. Decided but held for the owner: the declared imputation
  never fills before the first or after the last measurement, because Livorno's pipeline fills 2003-01 before its first measurement
  and the engine's equivalence with it (L1) would change. Left to the owner: the ADR-0017 amendment and the control columns in step 2.
  Documents only in this entry: no code and no number changes.
- 26–29/12, by delegation of the project owner ("decide through subagents"): the method choices of PRs #103–#113 for the generic
  engine are the methodologist's and PROVISIONAL (ADR-0013, ADR-0017 amendment, ADR-0025, ADR-0026); the ADR-0017 amendment needs the
  owner's confirmation, since the owner had confirmed ADR-0017. No Livorno number changed.
- 25/12, project owner: the generic app should support sites anywhere in the world ocean, not only in the Mediterranean; this
  revises decision D1 of milestone M1. The technical choices of ADR-0026 are PROVISIONAL.
- 24/12, project owner: the generic app becomes complete like the one of the sea-urchin case. All sixteen analyses enter the engine,
  the four that ADR-0023 left out (thermal dose, negative control, forecast, DLNM) included, with the choices the code fixes for Livorno
  declared in the study, derived from the data, or the analysis off with its reason; the exploratory tests of the case's dashboard alone
  stay out; Livorno's move into the engine comes after everything else; `folium` and `streamlit-folium` approved for the map; the app
  must be attractive and easy for a biologist (ADR-0025). The method choices of the families are PROVISIONAL
  (`docs/roadmap/M1-9-METODO.md`).
- 29/11, project owner: "both baselines" are 2003–2012 and 1991–2020; the criterion for Livorno's reference years is to be written with
  arguments that do not depend on the results, saying that the results were already known. ADR-0024 states it (wording provisional):
  at least 30 years (Hobday et al. 2016; the product allows it) and, among such periods, the WMO standard normals, hence 1991–2020. The
  years themselves are still decided in M1.9. Documents only: no code and no number changes.
- 29/11, project owner: copper speciation runs only for a response whose lower values are worse, in a concentration unit, with the tests
  declared as made in natural water of the site (Livorno's declaration waits for the co-authors' answer), and reports no share without
  a decline; the DLNM stays in Livorno's pipeline; the negative-control question leaves the app's plan (ADR-0023). The heatwave baseline
  is fixed; the owner decides Livorno's reference years in M1.9 with a criterion set before looking at the results, never picking the
  configuration with more significant tests, and both baselines are always reported (ADR-0024). Documents only: no code and no number changes.
- 28/11, project owner (ADR-0023): `thermal_legacy`, `negative_control` and `forecast` stay out of the generic engine; the other
  twelve analyses enter it, copper speciation for the studies that declare copper (further conditions still to be decided); "the
  Livorno app" is the paper's (`paper/mpb-2026`). The two data defects (#84, #85) are corrected in M1.9 within the single
  golden-master update (ADR-0019). Documents only: no code and no number changes.

### Fixed

- **Minor defects of the generic app** (the owner's request of 30/12). No number of any analysis changes; golden master identical.
  - **Test series.** Its label is "Test response (synthetic)" (`known_truth.LABEL`) in both demos and on the command line; it was
    "Synthetic response", which the real-environment demo showed over a real environment.
  - **Source table.** The CO₂ of the Data section reads "surface (no depth axis)" from a display-only catalogue field (`depth_axis`),
    as does the global satellite SST (it read "surface"). The download still asks for the depths it asked for.
  - **Tables.**
    - The stationarity notes name the heatwave metrics in words (`study_frames.MHW_METRIC_NAMES`).
    - The heatwave events of step 1 and of the Marine heatwaves section are one table, with plain names, the unit from the
      catalogue, and dates without a time.
    - The tables of copper speciation, DLNM and forecast go through `theme.styled`. The table of the Granger tests has plain
      names, its state in words and "—" for a missing value. The summer table of the robustness battery explains its "r" and "p".
    - A missing cell reads "—" in the browser too: every table of the generic app gives `st.dataframe` a `placeholder`
      (`theme.MISSING`; "not computable" for the p values of the negative control). The browser drew it as "None" whatever the
      Styler said. In step 3 the reason a lag was not tested moves to the "passes" column. Streamlit's lower bound is now 1.52,
      the first with that parameter (the lock already has 1.56).
  - **Split date of the demos.** Both demos give the test series the date of one rule: 1 January of the year nearest the middle
    of its period, basis `external` (`demo.split_date_for`, from #113). The synthetic demo's typed `SPLIT_DATE` is gone; the rule
    gives the same date, 2009-01-01, for lags 1 to 24 (2010-01-01 from lag 25, 2011-01-01 from lag 49: there the before/after
    numbers of the synthetic demo differ from those with the typed date). Both demos say the date is "for illustration" in the
    study, step 2 and the results banner. A date or a basis the user changes in the options makes both theirs: the study gets
    the pair the options show, and no text calls it the app's.
  - **Advanced options.** In both demos, Before / after shows that date before the series is generated
    (`demo.planned_split_date`, from the same months as `make_study`), labelled as set by the app for illustration. A date the
    user changes or empties is not called the app's.
  - **Forecast.** One wording for the way to it, `panels.FORECAST_WAY` ("Step 2 → Advanced options → Forecast"), on the card, in
    the analyses table and on the landing.
  - **Step 3.** The table has a "passes" column at the run's α, with the marks of the key. The limit of the p values says the
    number of lags the run declared (it said 13).
  - **Granger.** The test no longer prints its tables on stdout during a run. The p values are the same.
  - **Study file.** `nan` and `inf` are refused in every number of a study ("Input should be a finite number").
  - **Landing.** The card of the sea-urchin case uses the words of the generic app.
  - **Glossary.** Short labels with more than one possible meaning ("p", "r", "Break", the category names) get no tooltip
    from `glossary.LABEL_TERMS`; the panels that show them give it (`theme.column_help(frame, terms)`).
  - **`ccsu-dashboard`** runs `app.py` of the checkout, from the checkout (the app's theme in `.streamlit/` is read there). It
    ran `dashboard.py`, which fails on its relative import (#61).
- **Charts, tables and texts of the generic app after the UX review of 27/12** (no number of any analysis changes; golden master
  identical). Texts: the guided example's last hint speaks of the known lag only for a test series; the progress reads "Running:
  <analysis>" (it read "Running: running: …"); a found lag is "at lag 3, the known lag" (it read "lag 3 = 3"). One formatter for p
  values (`theme.p_text`: "< 0.001", else 3 significant digits; "—" when there is none, with the reason where known, for a lag of
  step 3 the one `run.json` gives) in the tables of the results and of step 3, where the columns stay numbers and sort as numbers
  (`theme.styled`), in the hovers, and `theme.fmt_p` in the sentences. No "None" in the provenance table or the stationarity tests;
  the stationarity verdict comes first, in words, with why a series was not tested. The step-1 heatwaves show dates and plain
  names with the unit of the catalogue. A single choice of source in step 2 is selected. One key of colours and marks for the
  charts that mark a lag (`theme.key_caption`: ★ dark green passes, ≈ or ? light green passes with a reading mark, light grey
  outlined does not pass; the three differ by 1.5:1 or more and each mark keeps 3:1) in step 3, the heatwave lag chart and map,
  the robustness checks and the superposed epochs; green is in neither end of the one diverging scale (`theme.DIVERGING`, red
  higher, blue lower), which the r maps and the DLNM surface share (the surface's scale is now aligned with the r maps), with a
  line that says which colour goes toward the adverse direction the study declared; the bars of a change before/after use the
  scale's two ends, the descriptive marks neutral or response colours. The thermal-legacy panel keeps its own key, stated in its
  caption. Units and words instead of column names (CO2, O2, the heatwave metrics with the catalogue's unit of the temperature,
  the random forest's features; no "(1)" for a dimensionless unit). The DLNM slices are small multiples. The
  previews of steps 1 and 2 are Plotly small multiples on their own scale (pH and salinity were drawn against 0). Legends sit
  under the plot, long titles wrap. The colours of the series and the captions reach WCAG 3:1 and 4.5:1 against the page. The analyses,
  robustness and step-1 source tables wrap their text.

- **The other two workflows that publish artifacts after using the Copernicus secrets publish nothing they have not checked.** `verify_slice.yml` uploaded its
  artifact also when the credential check failed (and looked only at some file types), `download_sst_product.yml` uploaded without a
  check. One check, `scripts/publish_check.py` (every file's name and content, the credentials as they are and in their quoted and
  URL-encoded forms; both credentials needed; links refused), now serves the three workflows; each folder is uploaded only when the step that wrote it passed it
  (`publish=true`). The slice workflow publishes two artifacts, `home-check` and `slice-check`.
- **The verification workflow publishes nothing it has not checked.** `verify_download.yml` uploaded its artifact also when
  `scripts/verify_download.py` found the Copernicus credentials in an output. It now uploads only when the script says (`publish=true`)
  that it checked every output, as bytes and in the quoted and URL-encoded forms, and found none; a script that stops before the check
  publishes nothing.

### Changed

- **Decisions N2–N6 of 31/12 applied to the generic engine and app** (ADR-0025, «Decisioni per delega del proprietario»). Livorno's
  pipeline, the shared `classify` and the golden master are unchanged; L1 changes only in the wording of the expected difference on
  the Pettitt means.
  - **Dose verdict** (`thermal_legacy.engine_classify`). Every window falls in one bucket: both tests, rank test only, partial test
    only (new; it was counted among "neither"), opposite direction, the two tests disagreeing in sign (new: one holds and the other's
    estimate goes strictly the other way), neither. New verdicts `mixed_directions`, `partial_test_only`, `tests_disagree_in_sign`;
    new summary keys `windows_partial_only` and `windows_sign_disagreement`. The panel colours and names the new cases and says that
    one test alone is not a significant result.
  - **Pettitt.** The summary of `regime_shift` declares how the means before and after are taken (`pettitt_means`), and the panel
    shows it; a constant series is not tested (said as not performed).
  - **Null rate in step 3.** Farther than 0.05 from the autocorrelations measured, the line gives both rates and says the rate of
    the run is not known.
  - **Map.** Without a point it opens on the world, not on the Ionian Sea.
  - **Copernicus Marine credit.** Same wording, with the DOI of each product (analysis-forecast included) instead of the product page.
  - **Demo outputs.** Real demo: the dose verdict goes from `no_window_significant` to `partial_test_only` (24-month window: partial
    test Bonferroni p 0.027, coefficient −0.048; rank test not significant), with a note; `run.json` carries the new credit. Both
    demos: the new keys above. CSV files identical.

- **Onboarding and tour of the generic app after the UX review of 27/12** (no number of any analysis changes; golden master
  identical). The landing has one primary button, *Try it now: about 1 minute, no account*: the guided example on the copy of
  the real environment off Livorno, with the test series already chosen in step 2; then *Use my own data* (the three steps with
  a download, which needs an account) and a smaller button for the synthetic demo. *Take the guided example*, which led
  someone without an account to the form of the credentials, is merged into *Try it now*; no way in without an account opens on
  that form, and *Delete my data* after a demo goes back to the landing page. The hint of the guided example is drawn inside the step to do, just above the button it names (step 2 above the
  choice when the test series is not chosen, and then it says what to do with the choice made; once all is done, above the
  result of step 3), says what the analysis is doing while it runs, and moves with the steps in the same run (`tour.py`). The main button of each step is primary: *Download the sea-surface temperature*, *Generate the test
  series*, *Check the file and build the study*, *Run the analysis*. The "How it works" drawing is narrow and stacked, its text
  11 px or more in the width a 400 px screen leaves; a second drawing, across the page, shows the kind of chart step 3 gives,
  labelled "Illustration — not a result", with no number. The glossary's definitions are tooltips on the headers of the result tables and on the panels'
  metrics whose labels it explains (`glossary.LABEL_TERMS`; fixed text only, never the response's label; the lag of the
  superposed epochs gets that analysis's definition, months from the heatwave's peak). The provenance table
  of the Data section and the Granger table of the heatwave lags are drawn as tables that wrap. The map of step 1 opens on the
  Ionian Sea at a regional zoom (on the pin once there is one), and with a pin it says to check that the pin is on the sea: a
  point on land with no sea cell in its box is refused at the download.

- **The demos, the test series and the CSV wizard (decisions B5a, B5b, B5c, E7 of the methodologist, all PROVISIONAL; generic app
  and engine only, the golden master identical).** The test series of step 2 gets a choice of gaps (`known_truth.make_study(...,
  gaps="like_monitoring" | "none")`, monitoring-like gaps by default, with the same trials either way; the choice is in
  `response.manifest.json` as `missing.gaps`), with a help that lists the minimum unbroken run of each part from the module constants
  (`mhw_analysis.min_ardl_months` is new for this), and it no longer declares Livorno's imputation: it behaves like an upload
  (ADR-0013). In the demo on the real environment, the test series (never an uploaded file) gets a split date, 1 January of the year
  nearest the middle of its period, computed and said "for illustration … not an event" in the study, step 2 and the results banner;
  `run.json` writes `parameters.split_date` and `split_date_basis`. The `external` basis now reads "fixed without looking at them,
  such as an event known beforehand". A forecast that is off only because the study does not ask for it says "Off: declare it in
  Advanced options › Forecast (variables, horizon, scenarios)" on its card and in its section. The landing and step 1 promise
  "every section that your data allow; for each section that is off, the results page says why". The CSV wizard preselects only the
  answers the file settles beyond doubt (a single separator in the header; one decimal mark used by every decimal value, not when all
  have three digits after it nor when it is the separator of the columns; exactly one date format that reads every date, which a
  two-digit year never does), each with "detected from the file — check it", and shows the first 5 rows as they will be read
  (`response_csv.preview_rows`, with the reader's reason for a cell or a row it refuses); the columns and the
  specification's questions stay unanswered. PROVISIONAL amendment to ADR-0017, pending the owner's confirmation. The step-3 limit of
  the p values gives the null rate measured nearer the run's `driver_diff_acf1` (6–8% at −0.17 on a Livorno-like series; 12–14% at
  −0.37 on the demo temperature; both when the run does not say it or it is not a number), from one table (`step_run.NULL_RATES`). Demo outputs that change (seed 1, lag 3,
  share 0.5): the decomposition, trend test and correlations of the response (now off with their reason: its longest run of measured
  months is 13), so `timeseries_*`, `decomposition.csv`, `corr_pairs.csv`, `correlations_summary.json`, the dataset's `monthly.csv`
  and manifest, `analyses.json`, `run.json`; the wording of `period_tests.json`; in the real-environment demo the before/after files
  (new) and the per-period parts of the time series and correlations. `ccf.csv`, the verdict and every other file are byte-identical.
  `docs/schema/study.schema.json` is re-exported for the new wording of the basis.

- **The results come first in the generic app** (the UX review of 27/12 and its independent review; layout and flow only, no
  number of an analysis changes). A step that is done folds into one line made from its values (site, years, series, heatwaves or
  that their detection failed; the test series or the measured months), with its content under *Show details*; the line says how
  many warnings the step holds and the step opens when it has one (baseline, later start, assumptions at the point, a series step 3
  cannot test, values that look like codes for "missing"); the known issues of the real-data copy are marked on the line ("⚠ 3
  known data issues") without opening the step, and the Data section of the results says them. The results open with *Results at a
  glance*: one card per section with the analyses that ran and are off, the tests performed, and for each analysis what its own
  panel counts, read from the panel's `glance()` so that card and panel agree (for the lag analysis, only the lags of the response;
  for the heat dose, the windows where both tests agree; the exploratory annual analysis said so and counted only for the pair its
  sentence speaks of; descriptive analyses and those with one test say why nothing is counted), with the first headline of the
  section whole; an error of a panel stays on its card. In a section of several analyses each one folds under its name and what its
  card says, the first open. Thermal dose and copper speciation have sections of their own ("Heat dose", "Chemistry"), also in the
  advanced options. Each note an analysis writes now has a kind declared where it is written (`analyses.json` `note_kinds`; the
  registry's `note_kind`): what the data did not allow, what the analysis assumes and what is exploratory are shown with the panel,
  the provenance and the choice fixed in this version are under *Technical notes*; the table of all analyses keeps its note
  column. The forecast that is off says how to turn it on. A demo is said once under the header and again above its results; the
  real-data demo shows one line per series, its known issues under one warning-coloured label, the datasets, scripts and study file
  under *Where the copy comes from*; the dataset manifest of the copy carries its credit. The copper speciation's assumption is said
  in its panel, no longer at step 1. The page names no internal document. While the analysis runs the page lists its steps; when it
  ends the page goes to the result (where the installed Streamlit allows the script). *Download all results (ZIP)*, built when
  pressed and named after the study and the day (run and study folders, the session path hidden, nothing named like a
  credential); *Delete my data* asks first.
- M1.9, family F3 (ADR-0025, PROVISIONAL, the methodologist's decision of 27/12): in the generic engine the change point of the
  annual heatwave series is significant when its Bonferroni p over the two metrics is below the study's α (`p_bonferroni < alpha`),
  no longer when the raw bootstrap p is. The file says it (`correction`: "Bonferroni over the 2 metrics"); the raw p stays in the
  file and in the sentence, which now gives both and whether the corrected one is below α. The chart, the table of test values and
  the distance between the breaks of the regime-shift panel follow the flag as before. The engine still declares 2 tests; the two
  metrics stay side by side, neither primary. Livorno's pipeline (`run()`) writes no flag and is unchanged (golden master).
- **Which analyses enter the generic engine** (milestone M1, ADR-0023, decision of the project owner): only those that do not depend on
  the Livorno case; acceptance criterion 1 and the row of M1.9 are rewritten. Documents only: no code and no number changes.
- **The verification of the monthly variables reads in two intervals** (milestone M1.8, ADR-0021). `scripts/verify_download.py` compares
  each monthly variable of Livorno with `data/env_copernicus.csv` up to 2023-05 with a limit of 1e-3 and from 2023-06 with a wide,
  provisional limit per variable (the largest month-to-month change of the file), each with its own minimum of 12 common months and its
  own failure; this replaces the single limit per variable over the whole series. Not yet run on the real service. The report also gives,
  per variable and without limits, the file against today's product from 2023-06 to 2026-01 and, from 2026-02 (the months written by
  `scripts/fetch_copernicus_update.py`), that script's mean against the package's on the same grid, which is downloaded for those months.
  Today's product is the multiyear one, named with its version and last month; the file's months that the update job took from the
  analysis-forecast product (2026-09 of oxygen, pH and CO2, from its logs) are on a row of their own, the file's months today's product
  does not have are listed, and a grid lacking months fails. What the in-process download prints or logs is discarded.

### Added

- **The case's pipeline and the generic engine compared on the frozen fixture** (M1.9, step L1).
  `tests/test_livorno_engine_equivalence.py` runs on `tests/fixtures/paper_mpb_2026/data` and compares two runs:
  - the pipeline, through the golden master's session fixture, so a full suite runs it once;
  - `ccsu-run-study` on Livorno's engine study, through `livorno_engine_run`, a session fixture now shared with
    `tests/test_livorno_engine_study.py`.

  The engine's files are compared with the pipeline's twice: with the pipeline as it runs now, and with its files frozen by the
  golden master. The frozen copy also catches a change to a function both share, which would move both runs together. Equality,
  through a map of keys and columns, is asserted only where the A/B comparison of 30/12 measured it:
  - `changepoint`: the monthly series and the sequence of the trials;
  - `negative_control`: trend, contrast at the split date, QLR at both trims, outlier check;
  - the Pettitt break of the response and its p;
  - `period_split` for the response, monthly and per trial;
  - the trend of the decomposition of the response, O2, pH, salinity and CO2: over the whole period on the months up to seven
    before the CO2 gap, and over the period before the split date;
  - the stationarity of O2, pH and salinity. The pipeline tests one month more, so the files are not compared value by value;
    instead the same function on the same series reproduces both files, the engine's up to its last month.

  Tolerance: rtol 1e-9 against the pipeline run in the same process; against the frozen files, the golden master's tier of each
  file. There is no absolute tolerance, because the p values of the response are below 1e-20. The differences of method or data
  are listed in the test with their causes and are not asserted, so no number of either side is pinned there. Marked `golden`,
  because it reruns the pipeline. No code of the package, no data and no result changes.
- **Livorno as a study of the generic engine, in parallel with its pipeline** (M1.9, step L0 of the plan for moving the case into
  the engine). `examples/livorno_paracentrotus/study_engine.yaml` (format 2, id `livorno-paracentrotus-engine`) declares what the
  case's pipeline does today, as far as format 2 can: baseline 2003–2012, the response, split date and imputation of `study.yaml`,
  the five monthly variables, and the pipeline's parameters. `assay_water` is not declared (it waits for the co-authors), and neither
  is the forecast. A test keeps the parameters the pipeline holds as module constants equal to those declared. The choices of the
  pipeline that the format or the engine cannot express are listed in its header, from the A/B comparison of the pipeline with the
  engine of 30/12 (a measurement kept outside the repository). `study.yaml` (format 1) stays: the pipeline reads it.
  `scripts/prepare_livorno_engine_inputs.py --data <folder> --out <folder>` writes the inputs of `ccsu-run-study` from a data folder
  of the repository: the trials of `ec50_raw.csv` by date and then ID, the daily SST, and one file per monthly variable of
  `env_copernicus.csv`. The values are copied unchanged. The script refuses to write into the data folder or into a folder that
  is not empty, so it never overwrites `data/` or the fixture.
  `tests/test_livorno_engine_study.py` runs the command on the frozen fixture in a temporary folder, with R switched off. It checks
  `analyses.json`: fourteen analyses run, and copper speciation, forecast and DLNM are not applicable, each with its reason. It also
  checks that the parts needing a continuous response (Granger and ARDL on the response, cross mapping, wavelet, early-warning
  signals, stationarity of the response) are off because the longest run of measured months is 10. The pipeline, `data/`,
  `results/` and the golden master are untouched: no Livorno number changes, and no results folder is committed.
- **The heatwave year of the engine** (decided by the methodologist on 26/12, PROVISIONAL; ADR-0026). The annual analyses of the
  generic engine (`mhw_lag_annual`, `mhw_annual_changepoint`, the annual heatwave series and the yearly means of the variables in
  `regime_shift`, the yearly charts of the heatwave panel, the distinct years above the threshold of the thermal dose) count a year
  from January, unless the single warmest month of the baseline's monthly climatology falls in November to April: then from July,
  so that a summer across the turn of the year is not split; a declared warm season does not move it. The seasonal null of the
  superposed epoch analysis moves the events of one heatwave year together (re-checked on simulation by the methodologist, not
  re-calibrated). An event counts in the year of its start
  day; a year is complete when the daily SST covers its twelve months; a year is named by the year it starts in, written
  "2004–05" when it does not start in January. The new optional field `analysis.annual.year_start_month` (1–12; in the app, the
  advanced option "First month of the year of the yearly analyses") overrides the rule; `analysis.annual.years` names heatwave years (schema regenerated). The outputs write `year_start_month` and
  `year_start_basis` (`run.json` under `parameters.heatwave_year`), and a run whose year does not start in January says it in its
  notes. The seasons of the engine's mixed-effects model are named by their months (Dec–Feb, Mar–May, Jun–Aug, Sep–Nov): the
  model is fitted on the same codes as before and only the names written change. The registry notes say the rule; the step-1
  warning for the southern hemisphere names only the annual analyses. `mhw_detection.to_annual`, the dataset's `mhw_annual.csv`,
  Livorno's season names and formula do not change; a northern or Mediterranean study gets the same numbers as before (every CSV
  byte for byte, every JSON but the added fields and the season names, on four synthetic studies). No Livorno number changes.
- M1.9, family F1 (ADR-0025, PROVISIONAL, the methodologist's decision of 26/12): the reading mark "probable echo of lag k" on the
  first-difference lagged correlation of the generic engine. A first difference spreads one real lag onto its neighbours with the
  opposite sign; among the lags that pass the correction at the study's α, ordered by decreasing |r|, a lag whose partial Spearman
  correlation given the lags already kept has p ≥ α is marked as an echo of the nearest kept lag (`mhw_analysis.echo_marks`). It is
  not a test and changes no p, no corrected p, no count and no verdict criterion. New columns `echo_of`, `echo_check` (kept, echo, or not checked when the partial cannot be computed: neither kept nor echo, and it conditions no later lag), `partial_r`, `partial_p`,
  `partial_n` in `ccf.csv` and in the engine's `ccf_results_diff.csv` (per variable, on the correction within the variable); `alpha`,
  `echo_rule` and `driver_diff_acf1` in the parameters of `run.json`, `echo_rule` and `driver_diff_acf1` in
  `mhw_analysis_summary.json`. Step 3 lists the kept lags and names the echoes, draws them apart in the chart ("≈", its own legend
  entry, the echoed lag in the hover), the known-truth verdict lists them apart, the panel of the heatwave lags carries the same
  mark, and both say the limit with the autocorrelation the run measured. In the demo (test series seed 1, lag 3) lags 2, 4 and 5
  are marked as echoes of lag 3. Livorno's pipeline does not compute the mark: its files are unchanged (golden master).
- M1.9, the study's α in step 3 (ADR-0025, PROVISIONAL): the result box, the chart and the known-truth verdict use `analysis.alpha`
  as the run wrote it (`parameters.alpha`; 0.05 for a run without it) in place of a fixed 0.05; `known_truth.verify` writes the α it
  judged with. The stationarity tests keep the conventional 0.05, and their panel says why; the help of the significance level
  in the Advanced options (#105) says so.
- App (M1.9, ADR-0025, PROVISIONAL): **"Try it with real environmental data (Livorno, Copernicus Marine, no account)"**, a second
  demo next to the synthetic one (now "Try it with synthetic data (no account)"), on the landing page and in step 1 before a
  download. Step 1 is filled with no download and no credentials from a copy of the real environment of the Livorno site shipped
  with the package (`example_data/livorno_environment/`: `data/sst_daily.csv` and `data/env_copernicus.csv` byte for byte at commit
  `32ccaa2`, made by `scripts/copy_demo_environment.py`; the app never reads `data/`). `provenance.json` records the site and
  baseline of the case's study file, the repository, and for each file its commit, scripts, sha256, period and the datasets each
  series may come from (multiyear, and the analysis-forecast fallback read from the scripts). The known issues (#85 from 2023-06,
  #84 from 2026-02, #41) and the months known to come from the analysis-forecast product live there too, each tied to the sha256 of
  the file it was checked against: the copy script keeps them only while that file is unchanged. They are shown, linked to the
  issues and in words, in step 1, in the Data section of the results (built from the run's manifests), in every manifest and in
  the study's description, with the CMEMS credit ("Generated using E.U. Copernicus Marine Service Information") and the page of
  each product. The response stays the user's (their file, with a guard that it must be of that site, or the test series on this
  real temperature); the real response of the case is not shipped. No Livorno number, `results/`, `data/` or `examples/` file
  changes.
- App, step 2 (M1.9, ADR-0025, PROVISIONAL): **Advanced options**, folded away under "Advanced options — defaults are fine for most
  studies", in tabs named after the sections of the results page, so every study field the sixteen analyses read can be set in the app:
  significance level, longest lag, seed, decomposition, the F1 lags (ARDL, warm season, cross mapping, wavelet band and surrogates,
  machine-learning repeats), the superposed epochs and the yearly analyses, the DLNM, the split date and how it was chosen, the
  negative-control columns with their name and unit and the trims of their break test, the smoothing of the response before the
  correlations, the change-point bootstrap and the order of ties, the thermal dose (threshold from the MMM with an offset, or declared
  with its source; windows, coverage, sensitivity), the contaminant and the water of the assays, and the forecast (off unless asked
  for: variables, training start, horizon, up to three scenarios). Defaults and ranges are read from the specification's models,
  only the values that differ are written to `study.yaml` (a study built with the defaults is the one step 2 always wrote), the
  specification's errors are shown under their option and stop the build, the options of an analysis that is off for the study are
  greyed out with the reason and not written, and the values come back when the step is drawn again (from the session, or from the
  `study.yaml` of the session). They apply to the test series too. The forecast card of the landing page says where to ask for it.
  After the independent review: the help of the significance level names the parts that stay at 0.05 (step 3's first result, the
  test-series verdict, stationarity); typed numbers must be finite and written plainly, a single number takes a decimal point; an
  error opens the box and is named "Section › option" at its top; the copper group lists every condition of MILESTONE-M1 §6 and the
  ones the answers miss; the control columns stay (greyed out) while their option is off; a longest lag below the known lag of the
  test series is warned. The control-columns question is reopened provisionally, pending the owner (M1.15, ADR-0017, ADR-0025).
  In the demo the options start from the demo's split date, and what the user sets is applied over the demo's marks; the
  copper group says what the speciation assumes with the note of ADR-0026 (`analyses.CU_ALKALINITY_NOTE`).
  The methodologist's decisions of 26/12 (PROVISIONAL, ADR-0025): the help of the control columns says what they are and are not
  and the minimum of the analysis (`negative_control.MIN_TRIALS`), the page says how the control value is made, and a chosen column
  that is not numeric is refused under the option (`response_csv.column_problem`); the help of the significance level says that it
  sets the corrections and why stationarity stays at 0.05 (the KPSS p is tabulated only between 0.01 and 0.10); where `Rscript`
  is not on the server the DLNM options are off with the reason.
  No change to the engine or to any number.
- M1.9, the experience of use (ADR-0025, PROVISIONAL): "Try it — no account needed", a demo of the generic app. A button on the
  landing page (and one in step 1, also on a server that cannot download) fills step 1 with a SYNTHETIC environment generated at run
  time by `demo.py` for a fictitious site at placeholder coordinates (a real point of open sea, whose data these are not; daily sea-surface temperature 1991–2025 and monthly pH, salinity, oxygen and CO₂, from one
  generator seeded with `demo.DEMO_SEED`), with no download, no credentials and no file committed; the guided example starts with it.
  Step 2 offers the test series of known lag only, and its study says that the environment is synthetic and declares a split date
  (so the before/after analyses run). Every step, the results and the provenance table say that the data are synthetic; the manifests
  of the series carry `synthetic` with the generator and its seed and a `product` of kind `synthetic`, and the run copies them into
  `run.json`; the sentences about the grid cells are not said for synthetic data. The demo's step 3 (all
  sixteen analyses but copper, negative control and forecast) takes about 40 seconds on the development machine. No analysis, number, golden-master file or credentials handling changes.
- The world ocean (ADR-0026): every variable of the catalogue keeps its Mediterranean product first, unchanged, and gains a
  global Copernicus Marine product for every other point: OSTIA reprocessed SST (0.05°, from 1981-10, kelvin converted to °C by
  the named `KELVIN_TO_CELSIUS`), the global physics reanalysis (1/12°, from 1993) for the 0-10 m temperature and the salinity,
  the global biogeochemistry hindcast (0.25°, from 1993) for pH, oxygen and CO2 (the same Pa to µatm conversion). One function,
  `catalog.source_for`, chooses the product of a point (the Black Sea, the Sea of Marmara and the Bay of Biscay, inside the
  Mediterranean box, take the global one; provisional). The download uses it and its manifest names the product, its grid and
  its first day; the results page shows them; a format-2 study may record the dataset of each series (`environment[].dataset`,
  checked against the catalogue's choice; schema regenerated). Step 1: a world map with the Mediterranean box and the excluded
  seas, one sentence per variable for the chosen point (product, grid, depth, first day), the baseline checked against the
  first day of that point's temperature product, a monthly product that starts after the baseline said, and what the analyses
  assume that does not hold there (Mediterranean alkalinity, northern-hemisphere seasons). `scripts/verify_download.py`: the
  Black Sea, the Atlantic off Lisbon and the Pacific off Monterey from the global products (and the monthly variables at the
  Atlantic point with the third argument); the refusal of a point inside the box with no sea is now checked at an inland
  point of Anatolia. No Livorno number changes.
  After the review of the pull request: every product says whether it is a model or a satellite analysis and what its value is
  (`kind`, `description`: OSTIA is the foundation temperature, with no daily warming and no depth), in step 1, in the manifest,
  in `run.json` and on the results page; the manifest records the grid cells actually used, their distance from the site and how
  many lie outside the box (`cells.used`, `cells.outside_box`; `cells.in_box` becomes `cells.returned`), and step 1 says them
  after the download (on the 0.25° grid the one cell used can lie outside the 0.1° box); step 1 shows the sources of a point as a
  table in words with the period from first to last day, says that the near-real-time continuation is not used, keeps the ids in
  an expander, centres the map on the point and proposes the baseline from that point's temperature product; the calendar-year
  analyses (`mhw_lag_annual`, `mhw_annual_changepoint`) and the season names of the mixed-effects model are said for a site in the
  southern hemisphere; the Bay of Biscay box reaches 0° (the Gironde); the real client describes each dataset of the catalogue
  once for all its variables; `scripts/verify_download.py` applies the whole conversion (factor and offset) to its two grid means.
  Decided by the methodologist on 26/12 (PROVISIONAL): the box around a site is at least half the product's grid step wide on each
  side (`grid_step_deg` per source; on the 0.25° global biogeochemistry ±0.125001° instead of ±0.1°, so that it holds the nearest
  cell; every Mediterranean request unchanged), recorded in the manifest (`box_half_width_deg`, `box_reason`) and said in step 1;
  the limits of step 3 and the provenance caption take the grid from the manifests instead of "about 4 km"; the copper speciation
  runs anywhere under the conditions of MILESTONE-M1 §6, and its note says the Mediterranean alkalinity ratio, how little the
  correction depends on it (measured by a test) and that copper bound to organic matter is not modelled.
- Engine, family F1 (M1.9, ADR-0025, PROVISIONAL): `mhw_analysis` and `mhw_robustness` run in `ccsu-run-study`. The monthly peak
  heatwave intensity against every variable (the monthly temperature left out: it is the SST the heatwaves come from) and the
  response, lags 0..`analysis.max_lag_months`: correlation on levels (descriptive) and on month-to-month changes (response pairs only
  between consecutive measured months, BH within each variable and over all the tests together), Granger and ARDL on the longest run
  of consecutive months (nothing filled, nothing put side by side), the ARIMA pre-whitening not performed with its reason; both
  summaries count declared, performed and not performed tests with the reasons, at `analysis.alpha`. The robustness battery: severe
  events only (off below 3 Severe/Extreme events in 3 months; a lag tested only with 10 pairs where the severe value changes), the warm-season temperature (the
  three warmest months of the baseline climatology unless declared), machine learning, cross mapping and wavelet coherence, each off
  with its reason when the data cannot carry it. New optional study fields `analysis.mhw_lags` (ARDL response lags, warm season, CCM
  embedding, wavelet band and surrogates, permutation repeats). Two panels under "Heatwaves and response" with every chart of the
  case's lag tab (lag profile, lag map, Granger map, ARDL, the five checks) and sentences from the values. Livorno's numbers unchanged
  (the pipeline calls the same functions with its values).
- M1.9, the experience of use (ADR-0025): a landing page for the generic app (the question, an illustration of environment → delay →
  response drawn as SVG in code, the three steps, what you need, what you get with the sections of the results, the limits), a guided
  example that opens the own-data way with a hint for the next thing to do at every step (a download with Copernicus credentials is
  still needed in step 1), a glossary of the words of the results (on the landing page and on the results page), the progress across
  the three steps, the step titles and the chart of the lagged correlation in the theme's style (the lags that pass the correction in
  colour and with a tick, the adverse direction on the axis, the known lag of a test series as a dashed line). The cards of the
  sections of the results come from the registry: a section appears when an analysis of it runs in the command. The glossary says
  which words belong to an analysis this version does not run yet. No analysis, number or credentials handling changes.
- Family F6 of the engine (M1.9, ADR-0025, PROVISIONAL): `forecast` and `dlnm` run in `ccsu-run-study`, each with its panel
  ("Forecast", "Heatwaves and response"). The forecast is off unless the study declares `analysis.forecast` (exogenous variables,
  horizon, scenarios as change per decade from the recent monthly climatology, with their source); persistence and trend continuation
  are always added, the model is a constant, two annual harmonics and AR(1) errors on the measured months only, with intervals that
  include the uncertainty of its parameters and a rolling-origin skill against the monthly means (an upper bound); it is a
  projection under the scenarios, not a prediction. The DLNM runs `r/dlnm_study.R` (shipped in the package) on the study's own
  files: cross-basis 3×3 by default (`analysis.dlnm`, 9 columns), a missing heatwave month stays missing, measured months only, one
  likelihood-ratio test with its p from circular time shifts of the exposure (`analysis.dlnm.surrogates`, seed `analysis.seed`); off
  with its reason when R or the packages `dlnm`/`mgcv` are missing or the data are short. The app's analysis process gets the R
  libraries of the app and one thread for the numerical libraries. Livorno's forecast and R script are unchanged.
- M1.9, family F5 (dose and chemistry, ADR-0025, PROVISIONAL choices): `thermal_legacy` and `cu_speciation` run in the engine of
  `ccsu-run-study`, each with its panel under "Regime shift" (the charts of the case's dashboard: per-window table and bars with both
  tests, detrended scatter, dose series with the response, threshold sensitivity; the four numbers of the decomposition, measured and
  corrected series, attribution of the decline, free copper from the pH). The thermal dose's threshold is declared in the study
  (`analysis.thermal_dose`), by default the site's maximum of the monthly climatology of the baseline (MMM); windows in whole years; a
  dose is missing when the daily SST does not cover its window; both tests allow for autocorrelation (rank p from the effective number
  of pairs, partial coefficient with AR(1) errors, measured on an autocorrelated null at 5.8% and 7.3% for a nominal 5%); the sign
  follows the adverse direction, and a window significant the other way round is said as such. The speciation runs only with copper,
  a lower value worse, a recognised concentration unit, assays in natural seawater of the site (new field `responses[].assay_water`,
  not declared for Livorno) and temperature and salinity inside the range of the carbonate constants; it always reports the chemistry
  and the corrected series, and the share of the decline only when the response falls after the split date. Livorno's functions are
  shared and its numbers do not change (byte-identical outputs on the frozen fixture, golden master).
- The engine runs the family F4, events and years (M1.9, ADR-0025, choices PROVISIONAL): `mhw_lag_extra` (superposed epoch analysis
  around the heatwave peaks, matched to the calendar month, against a null of the same calendar months in a nearby year, one shift per
  peak year within ±5 years and balanced around it, its size measured on simulations without effect; lags corrected with
  Benjamini-Hochberg; mixed-effects model of the months after each event, intensity centred at the events' median and months at the
  first month after, three tested terms with Bonferroni, predicted curves at the 10th/50th/90th percentile of the events' intensity
  averaged over the seasons, measurements shared by events counted, no coefficient when the fit does not converge or the variance
  between events is zero, with one fixed reason on every machine) and `mhw_lag_annual` (annual metrics of the complete years against the annual response of the years with enough
  measured months, lags 0..k years by the year, the strongest cell searched only in the study's adverse direction, said when there is
  none). New optional fields `analysis.sea` (`lags_before_months` 6, `bootstrap` 999) and `analysis.annual` (`years`,
  `min_response_months` 6, `max_lag_years` 3). Panels in "Heatwaves and response" with the charts of the case's dashboard (composite
  with the chance band, predicted curves by intensity, grid of detrended correlations, the strongest pair year by year and without
  trend). The significance level is `analysis.alpha`. Livorno's numbers do not change (golden master).
- The engine runs the descriptive monthly series (M1.9, family F2, choices PROVISIONAL in ADR-0025): `timeseries` (seasonal
  decomposition with the model the study declares, additive by default, each series on its longest run of consecutive months; trend
  as Sen's slope with the Mann-Kendall test modified for autocorrelation, on measured months, Benjamini-Hochberg over the series; PCA
  anomaly with blocks of 12 complete months, from 120), `correlations` (Spearman between trend components, all / before / after, p from
  the effective number of pairs, descriptive) and `period_split` (Mann-Whitney before/after on each series' own months and on the
  individual determinations, change toward the adverse direction, the basis of the split date said). Panels for the sections «Time
  series», «Before / after» and «Correlations» with every chart of the case's tabs, drawn from the files. New study fields:
  `analysis.alpha`, `analysis.decomposition`, `analysis.correlations.response_presmoothing_months`, `responses[].split_date_basis`.
  Livorno's `run()` calls the same functions with its own values (golden master unchanged).
- The engine of `ccsu-run-study` runs the analyses of the pipeline on a study's own dataset (M1.9, ADR-0025): `study_frames.py` gives
  them the columns of Livorno's loader from the dataset (the response filled only as declared, the heatwave metrics of a month without
  temperature missing), each analysis is a `run_in_study` listed in `run_study.RUNNERS`, with its own progress step, and a failure is
  written as `failed` next to it while the others go on. First analysis in: the stationarity tests (a constant series is said, not
  tested). Shared rules: adverse sign, longest run of consecutive real months, complete years with 0 for a quiet one, minimum detectable
  r, one seed (`analysis.seed`). The results page has sections like the dashboard of the case (data, heatwaves, stationarity, …), one
  panel per analysis (`panels/`), charts in one style. Livorno's pipeline and numbers are unchanged.
- **The change points in the engine** (M1.9, family F3, ADR-0025, choices PROVISIONAL): `changepoint` (QLR with AR(1) on the
  response's real months, and on the individual determinations ordered on date then line of the file), `regime_shift` (Pettitt,
  descriptive, on the response, on three annual heatwave series over the complete years and on the yearly mean of each variable the
  study lists, with Benjamini-Hochberg in the file; PC1 of the variables present, oriented by time and with no "stress" sign;
  early-warning signals on the longest run of consecutive real months, detrended with the kernel of R's `ksmooth` as in Dakos et al.,
  with AR(1) surrogates), `mhw_annual_changepoint` (one range: the complete years, a quiet year 0, within `analysis.annual.years`
  when the study declares it) and `negative_control` (any number
  of control columns, contrast only at a declared split date and with its `split_date_basis`, replicate check only with three columns
  or more, a p that cannot be computed written as null and said). Significance at `analysis.alpha`. New study fields:
  `analysis.breaks.bootstrap` (999), `analysis.breaks.negative_control_qlr_trims` ([0.15]), `responses[].source.tie_order`,
  `control_label`, `control_unit`. Panels in "Regime shift", "Marine heatwaves" and "Before / after", with the charts of the case's
  regime-shift tab; a break is shown as a number or a line only when a test that allows for autocorrelation finds it significant, and
  the years between the breaks come from the two QLR tests. Livorno's numbers are unchanged (golden master).
- **The site of a new study chosen on a map** (milestone M1.14, decision of the project owner on the two new dependencies). Step 1 of
  the user's own data shows a map (`folium` and `streamlit-folium`, in place of the preview with `st.map`): a click writes its latitude
  and longitude, to four decimals, into the two coordinate fields, which stay so the user can correct them. The map shows the domain of
  the product (the catalogue's box), the chosen point and the box of `BBOX_DELTA` degrees whose sea cells are averaged. A point
  outside the product is refused by the same validation as a typed one; the click does not start the download, panning and zooming do
  not rerun the page, and the map's state holds only the last click, never the credentials. No number changes. The two libraries need Python
  3.11 or later, so `requires-python` goes from 3.10 to 3.11 (CI, jobs and both apps already run 3.11 or 3.12); `requirements-lock.txt`,
  the frozen environment of v1.5.0, is not changed and gets them at the next release.
- **The temperature of 0-10 m as a catalogue variable of its own, and Livorno's temperature covariate declared** (milestone M1.8,
  ADR-0022). `temperature_monthly` is what `scripts/fetch_copernicus.py` downloads for Livorno, in its own column
  (`Temperature_0_10m`) next to the daily SST, which stays as it is for the heatwaves; it can be downloaded from step 1 and is kept in
  the dataset, no analysis of the generic engine reads it yet and the app says so. `examples/livorno_paracentrotus/study.yaml` declares
  `temperature_covariate` (the monthly 0-10 m series, a missing month taking the daily SST's monthly mean): a declaration of what the
  code already does, accepted only with that choice. No number changes. `scripts/verify_download.py` has a case for it.
- **The CO2 partial pressure, the last monthly variable of Livorno's environment** (milestone M1.8, ADR-0021). `co2_monthly` carries the named
  conversion from pascal to µatm (the same constant as `config.CO2_PA_TO_UATM`, checked by a test), applied once and recorded in the
  manifest; step 1 offers it and `scripts/verify_download.py` has a case for it. The product has no depth coordinate.
- **The dissolved oxygen, third monthly variable** (milestone M1.8, ADR-0021). `o2_monthly` is what `scripts/fetch_copernicus.py` downloads for
  Livorno, with the biogeochemical product's box like the pH; step 1 offers it and `scripts/verify_download.py` has a case for it.
- **The salinity, second monthly variable** (milestone M1.8, ADR-0021). `salinity_monthly` is what `scripts/fetch_copernicus.py` downloads for
  Livorno (the physics product's box, so a site west of -5.54 has it and not the pH); step 1 offers it next to the pH and the analyses
  that needed it no longer say it is missing; `scripts/verify_download.py` compares each monthly variable of Livorno with
  `data/env_copernicus.csv`.
- **Monthly variables of the catalogue, the pH first** (milestone M1.8, ADR-0021). `ph_monthly` is what `scripts/fetch_copernicus.py` downloads
  for Livorno (checked against its source), with the biogeochemical product's own domain; the download of a monthly variable
  (`download.fetch_monthly`, `ccsu-download-sst --variable`) gives one value per month, a missing month stays missing, and the
  coverage is read from the list of months the Copernicus catalogue gives. The dataset carries the variable next to the temperature,
  `ccsu-run-study` reads the file of every variable a study lists, and step 1 of the app offers the variables to download with the
  temperature in the same submit; the result says what is in the dataset and the analyses that needed the pH no longer say so.
  `scripts/verify_download.py` compares the pH of Livorno with `data/env_copernicus.csv`.
- **What each analysis needs and which ones a study allows** (milestone M1.7, new `analyses.py`, ADR-0020). A declarative registry of the
  fifteen analyses of the pipeline, the generic correlation and the R model: variables, daily SST, heatwave catalogue, individual
  determinations, negative controls, split date, contaminant, R, the files each writes and a note where the code fixes a choice a study
  should declare. `ccsu-run-study` writes `analyses.json` (each analysis `runs`, `pending` — the study has what it needs but the command
  does not run it yet — or `not_applicable` with the reasons) and the result page shows the table: an analysis that is off wrote no file.
  Checked against the sources and against the 65 files of the frozen results.
- **Manual workflow `download_sst_product.yml`** that downloads the case study's daily SST from the first day of the Copernicus product (read from the catalogue at every run) to the last, with the repository's Copernicus secrets given to one step only, and publishes the series and its manifest as an artifact: it commits and pushes nothing, so the series does not enter the repository. Guarded by `tests/test_workflow_download_sst_product.py`.
- **Hobday climatology and events in the generic engine** (ADR-0019, new `mhw_hobday.py`). The dataset builder, and so the app and
  `ccsu-run-study`, now take the 90th-percentile threshold and the seasonal climatology over the values within 5 days of each day
  in every baseline year, smooth them over 31 days, count an event from 5 days above the threshold and join events separated by
  up to 2 days — checked against `legacy/marineHeatWaves.py` on 366 thresholds and event by event. On Livorno's data the
  repository's own detection finds 109 events against Hobday's 78 (measurement in `drafts/`, not published). The Livorno pipeline
  (`mhw_detection.py`) and its golden master are unchanged. The baseline messages no longer say "the few values themselves".
- **Missing-value codes in the response** (step 2, ADR-0017). Once the user has chosen the decimal separator and the value column,
  the app warns, never refuses, when the column holds a typical code for "missing" (-999, -9999, 99, ...), a share of exact zeros or
  a value repeated in a large share of a continuous column, with the counts and the first lines: they would be read as real
  measurements. `response_csv.missing_code_suspects`. ADR-0016 and ADR-0017 are confirmed (no longer provisional).
- **Step 3 of the user's own data** (milestone MA.4, new `step_run.py`, ADR-0018). The study built in step 2 is run by
  `ccsu-run-study` in a separate process that receives files only: an environment built from an allowlist with a fresh empty
  HOME, paths as arguments, never a credential. The page follows `progress.json` with a fragment that reruns itself every two
  seconds, outside the global lock; at most two analyses run at once on a server; a run can be interrupted and is stopped when the
  user changes choice, deletes the data, downloads again or builds another study. The result is shown from the values: the lags
  tested and not tested, the ones that pass the Benjamini-Hochberg correction with their sign against the declared adverse
  direction, the table and chart of Spearman r by lag, the parameters, the limits of the method stated every time, and for a test
  series the verdict on the known lag. Streamlit's lower bound is now 1.37 (fragments that rerun on a timer).
- **Step 2 of the user's own data** (milestone MA.3, new `step_response.py`, ADR-0017). The response series: a CSV the user
  uploads, or a test series with a known lag (`known_truth`) made from the temperature just downloaded. For the CSV the app
  says what the file looks like (`suggest_format`) and then asks for the separator, the date and value columns, the decimal
  separator and the date format, and for what the specification asks (what a row holds, name, unit, kind of quantity, which way
  the value moves when the organisms do worse, optional interval): every question starts with no answer, and a date a file
  cannot settle is said to be the user's to settle. The problems of the reader are shown with their lines, as code, never as
  Markdown. The outcome is a study folder (`study.yaml` format 2 written with a safe dump and loaded back, `response.csv`
  under a fixed name, the SST and its manifest) that `ccsu-run-study` runs, and `study.yaml` can be downloaded.
  `response_csv.decode_text` is the reader's decoding, now public (same behaviour).
- **Step 1 of the user's own data** (milestone MA.2, new `step_site.py` and `baseline.py`, ADR-0016). Site (latitude,
  longitude, name, nothing pre-filled), baseline years (proposed 1991–2020 when the product covers them, else the first
  thirty covered years, from the coverage read in the Copernicus catalogue; ADR-0014), the optional first year of the
  measurements, and the credentials in a self-clearing form; the daily SST is downloaded in the app's own process without
  holding the global lock, written with its manifest (and the download duration) in the session folder, and shown with the
  marine heatwaves detected on it. Refusals come with their reason before any download call (outside the domain, baseline
  not covered, land cell, sea the product does not cover). The credentials are in no file, state, cache, log, environment
  variable or message (tests, seen failing on sabotage). A baseline under 10 years is refused (provisional, ADR-0016). The
  masking of messages (`download._mask`) now covers one secret inside the other, quoted and URL-encoded forms, and withholds a
  message when a credential is too short to be masked. `requirements.txt` now installs the `acquisition` extra, pinned to
  ranges in `pyproject.toml`.
  `scripts/verify_home_clean.py` (a step of `verify_slice.yml`) checks with the real toolbox that `describe` and `subset`
  write nothing in the home directory.
- **App entry** (milestone MA.1, new `app_entry.py` and `own_data.py`, ADR-0015). `app.py` now draws an entry
  with the choice between the sea-urchin case (today's dashboard, unchanged, run with its lock and forced
  reimport in that branch only) and the user's own data (three steps, present and empty until MA.2–MA.4). The
  study context of a session lives in `st.session_state` and is passed to the pieces explicitly; each session has
  a working folder under the system temporary folder, removed when the session has not been seen for 6 hours
  (checked when any session starts) or with *Delete my data*. The page configuration moved from `dashboard.py` to
  `app.py` (the entry is drawn first). The new modules have only functions, read nothing of the loaded study and
  use no `st.cache_*`; tests forbid it.
- **Known-truth series** (milestone M1.6, new `known_truth.py`, ADR-0013). `python -m
  climate_change_on_sea_urchins.known_truth make` writes a study folder whose response depends on the monthly SST
  anomaly at a chosen lag (3 months, 50% of the variance, negative sign) and has the characters of the sea-urchin
  sheet, measured on 2026-10-16: 42% of the months without a measurement, in runs of 2.5 months on average, one to six
  trials per month. Every choice is declared in `response.manifest.json`, which `ccsu-run-study` copies into
  `run.json` (`response_manifest`, null if the response has none). `verify RUN_DIR` says whether the largest |r| fell on
  the known lag with the expected sign and BH p<0.05, and lists the other lags that pass BH. End to end on the frozen
  fixture, 100 seeds: lag found in 100 of 100 at 50% of the variance (68 at 20%), in 0 of 100 for an independent
  response. `scripts/verify_slice.py` and the workflow `verify_slice.yml` (label `verifica-fetta`) do the same on
  real downloaded SST at two points never used by the project.

- **`ccsu-run-study`** (milestone M1.5, new `run_study.py`, ADR-0012). One study, one process: from a
  format-2 study file and a folder with the response CSV and the downloaded daily SST to `ccf.csv`
  (Spearman between the driver's and the response's first differences, lags 0..`analysis.max_lag_months`,
  Benjamini-Hochberg over the lags performed, `r_toward_adverse` signed by the declared adverse direction),
  the dataset of M1.4, `progress.json` (written atomically at every step, readable from another process)
  and `run.json` (hashes of the study and the inputs, the download manifest, parameters, **tests declared,
  performed and not performed with the reason**, coverage, versions, commit). The differences use **only
  pairs of consecutive months that are both real**, whatever imputation the study declares: a difference with
  an imputed end is not an observation (in Livorno's pipeline 29% of the first-difference pairs kept have the
  previous month imputed; that pipeline is unchanged). One driver in this version: the monthly SST.
  Refuses, with the reason, a format-1 study, a non-CSV response source, more than one site or response,
  and a study without `sst_daily`.
- **The driver of `ccsu-run-study` is the monthly SST anomaly** (`anomaly_mean`, against the climatology the study
  declares), not the temperature (owner's decision of 2026-10-16, ADR-0012). With the temperature, a response with
  only a seasonal cycle and no link to the SST had at least one lag significant after BH in 83–97% of simulations
  (on the anomaly: 5–6%). The correlation therefore looks for the non-seasonal association only: a dependence that
  goes through the seasonal part of the temperature alone is not seen by it. `ccf.csv` and `run.json` say
  «SST anomaly» and carry the baseline. Known limit (ADR-0000 item 20): with an independent response the share of
  analyses with a lag significant after BH is 6–8% rather than 5%, caused by the autocorrelation of the first
  differences (per-lag uncorrected p<0.05 in 5.6–6.3% of cases, 5% once either side is permuted).
- **`analysis.max_lag_months`** in the study file (default 12, 1–60); Livorno declares 12, equal to
  `common.TAU_MAX` (a test keeps them equal). `mhw_analysis.ccf_at_lags` is the lag-parametrised core of
  `compute_ccf` (same result).
- Known limit of M1, recorded in ADR-0000 item 19: the command runs where `common` has loaded Livorno's study
  (editable install from a repository checkout). Two tests guard it: a static check that nothing on the
  command's path reads that state, and a run of the same study in processes with different studies loaded.

- **The dataset builder** (milestone M1.4, new `dataset_builder.py`). From the daily SST and a monthly
  response series to the monthly table (`monthly.csv`: temperature, response, `response_imputed`,
  interval, count), the heatwave catalogue (events, monthly, annual) and a manifest with the coverage,
  the declared choices and the files' hashes. The monthly temperature is the mean of the daily SST; **a
  month with any missing day is missing** (decision of 2026-10-03), on an incomplete last month and on an
  incomplete first month alike, and the months left out are listed in the coverage and left out of the
  monthly heatwave metrics too (an event spanning them stays in the catalogue). The response is imputed
  only as the study declares (none unless declared), `passes` times; heatwaves are detected with the
  climatology baseline the study declares, which the SST must cover in full; a gap inside the daily SST
  is refused with the days named (what to do about gaps is not decided, issue #41). Everything comes
  from the functions Livorno's pipeline uses: `common.impute_series` (parametrised; `impute_response` is
  its wrapper with Livorno's constants, same result) and the functions of `mhw_detection`. Tested
  against the fixture: the heatwave catalogue from its SST equals its `mhw_events/monthly/annual.csv`; the
  sheet's monthly series with the declared imputation equals `data_ec50_ci.csv` (one pass) and
  `load_data()`'s response (two passes, as Livorno's study declares) on every month of the builder (the
  fixture's grid has one month more, from the environment table). Unlike `load_data`, which fills
  Temperature gaps from partial months of the SST, the builder leaves them missing.
  The annual heatwave table gains `sst_days` and `days_in_year` (mhw_detection's own table, and Livorno's
  files, are unchanged), so a partial year is recognisable.

- **The CSV response source** (milestone M1.3, ADR-0011, new `response_csv.py`). A response series in a
  file the user provides, read strictly, with the format declared in the study, never guessed:
  `delimiter`, `decimal` and `date_format` of the csv source (ISO, comma and point by default). A file
  that does not match is refused with line, column, value and what the file looks like (a European CSV
  with `;`, decimal commas and `31/01/2020` is told apart, ambiguous dates are said to be ambiguous);
  also refused: no data rows, missing or repeated columns, wrong field counts, dates with a time of day,
  non-finite numbers, a value outside its own interval, two rows in one period when rows are declared
  aggregated, non-UTF-8 files, files over 10 MB or 200 000 rows. Problems are collected (20 shown).
  An empty value stays a missing measurement and is counted; no month and no interval is made up.
  `suggest_format()` reports what a file looks like (for the guided input, M1.15). The per-trial
  aggregation is the one implementation: `common.aggregate_period` (neutral names), of which
  `aggregate_monthly` is now a wrapper with the names `data/` has always used, bit-for-bit the same
  output (tested against a frozen copy of the old function; golden master unchanged). Livorno's trials
  exported to CSV, in ISO and in a European format, and read back give the monthly series of the fixture.
  `%b` / `%B` read month names in English whatever the system locale (the reader has its own, because
  `strptime`'s follows LC_TIME) and stand for the month; `%y` (two-digit year) is refused, with a
  message asking for four digits; a file that is not UTF-8 is told how to save it from Excel
  ("CSV UTF-8"). The formats `suggest_format` proposes are all accepted by the validator.

- **Download of the daily SST for a site, from the variable catalogue** (milestone M1.2, new
  `download.py`, console script `ccsu-download-sst`). The dataset, variable and depth come from the
  catalogue, the series ends where the Copernicus catalogue says the product ends (an earlier end is
  honoured, a later one cut and both recorded; a start before the product is refused). A site is
  refused with the reason before any multi-day download: outside the catalogue's domain; a land cell
  (the nearest sea cell is named, with the distance); a point inside the domain's bounding box but in
  no sea the product covers (the two cases have different messages). The credentials are arguments of
  the calls: both required, never read from the environment or a file, never in an error message or
  its chain, never in the manifest; `copernicusmarine login` is never used. A day without data stays
  missing (no interpolation) and is listed in the manifest, which also records product, dataset
  version, site, period requested/obtained/covered, sea cells and the series' hash. The logic runs on
  an injectable client, so it is tested in CI (which has neither copernicusmarine nor xarray); the
  adapter to the real toolbox is tested against a stand-in toolbox that writes a real NetCDF
  (skipped without xarray), checking that no file appears in the home directory and the environment
  is untouched. The update job keeps its own script until it moves to `ccsu-run-study` (M1.9); a test
  keeps the two readings of the product's coverage equal. Coverage is read for the dataset version
  that `subset()` downloads (the first listed, requested explicitly), recorded with the other
  versions' coverage in the manifest, never merged across versions. Without sea cells in the 1-degree
  probe the message does not choose between an inland point and a sea the product does not cover (the
  product's static land/sea mask, `cmems_mod_med_phy_my_4.2km_static`, has the same grid and marks both
  alike). Checked against the real service on 2026-10-09 by the new manual workflow
  `verify_download.yml` (workflow_dispatch, or the label `verifica-download` on a pull request from this
  repository; it uses the repository's Copernicus secrets, writes nothing in the repository and
  publishes the series and manifests as an artifact; its script is `scripts/verify_download.py`):
  Livorno from 2003-01-01 downloaded in 18 s, 8644 days equal to `data/sst_daily.csv` on all of them
  (max |diff| 3.2e-6 degC), ending 2026-08-31; Pisa refused as a land cell with the nearest sea cell
  about 15 km away; a Black Sea point inside the domain's box refused with the message that does not
  choose between inland and an uncovered sea.
  The `acquisition` extra now lists `h5py`: `h5netcdf` >= 1.8 made it optional, and without it the
  NetCDF cannot be read (found by the first run of that workflow).

- **Study specification, format 2, and the variable catalogue** (milestone M1.1, ADR-0010).
  `study.yaml` carries a `format_version` (absent means 1, Livorno's, unchanged; an unknown one is
  refused naming it). Format 2: environment by catalogue id (new `catalog.py`, starting with the
  daily SST, its dataset, variable, depth and domain checked against `scripts/fetch_copernicus_daily.py`;
  an unknown id or a site outside the product's domain is refused with the reason), a `csv` response
  source (bare file name, per-trial or aggregated, confidence interval optional but in pairs),
  `split_date` optional, `imputation` declared and absent unless declared, `contaminant` declared.
  Unknown fields are refused at every level of the specification, in both formats (a typo such as
  `imputaton` or `split_dat` inside the response, or `metod` inside the aggregation, was accepted and
  switched the optional choice off silently).
  Livorno's `study.yaml` declares its imputation (centered rolling mean, 12 months, `min_periods` 3,
  applied twice, as the code does) and its contaminant (copper); a test keeps the declaration equal
  to the code until the dataset builder reads it (M1.4). A format-2 study loads and validates, but
  the pipeline refuses it with an explicit message (`common.py`) until `ccsu-run-study` (M1.5). No
  result changes: golden master and manuscript values untouched.

- **Project memory for the next phase** (documentation only). `docs/roadmap/STATO.md` rewritten
  as a one-page status (current state, parked work and how to resume it, pending decisions);
  `docs/roadmap/PERCORSO.md`, the path from the v1.5.0 consolidation to today, with the main
  decisions and their ADRs and sixteen silent errors, each with its cause and the working rule it
  produced; `docs/roadmap/MILESTONE-M1.md`, the next milestone (a generic tool working end to
  end, shown by a recorded guided demo) with its definition, constraints, acceptance criteria,
  approved decisions, the plan as a narrow vertical slice through the command line first, and the
  case for rewriting the dashboard from results and spec; `docs/COME_SI_LAVORA.md`, the working
  rules, versioned (the local `CLAUDE.md` is not in git); eight new deferred decisions in
  `docs/adr/0000-decisioni-rimandate.md`. Three roadmap documents that existed only locally are
  now versioned after review for a public repository: `METODO_E_FASI.md` (the V1–V5 road, with
  M1 placed in it; no personal or event references), `note-dati-sorgente.md` (the response
  source's anatomy, cited by `study_spec.py`; without people's names, trial 224 described as
  corrected at the source, the second sheet tab left out) and the folder's `README.md`.

- **Forced rebuild of the paper branch.** `update_paper_branch.yml` has a manual
  `force_rebuild` input: it recomputes the branch's `results/` and figures with the branch's
  code even without new data, and the commit says so. Needed after every code fix on the
  branch, so the precomputed results do not lag behind the code. Added on explicit request,
  recorded in ADR-0009.

- **Branch `paper/mpb-2026` and its data update** (`.github/workflows/update_paper_branch.yml`).
  The dashboard cited in the manuscript is served from `paper/mpb-2026`: the v1.5.0 code plus
  fixes of errors visible in the dashboard (mg/L labels and the CO2 unit note from `44f37df`;
  the "autocorrelation not rising" and "accumulation lag" claims; hand-written numbers and
  conclusions replaced by text generated from the precomputed values), and `renv.lock` freezing
  R 4.6.1 and the DLNM packages. Its code is frozen, its data keep arriving: the new workflow,
  on main because scheduled runs start only from the default branch, checks out the paper
  branch, installs its `requirements-lock.txt`, fetches EC50 daily and Copernicus/SST on the 5th
  (same cron as `update_ec50.yml`), rebuilds with the branch's own code, restores R from
  `renv.lock` (built from source against the frozen R version; the lock pins magrittr 2.0.5,
  because 2.0.4 compiled against R 4.6.1 segfaults on the DLNM script's first `%>%`, the cause
  of the first two failed runs, not the prebuilt binaries as first assumed), regenerates the dashboard figures with the branch's scripts (their titles now
  describe what is plotted, never a conclusion; one used to state the thesis the manuscript
  refutes, "Environmental exposure shifts ~3 years before the biological collapse"), runs the
  branch's `tests/test_data_quality.py` before committing, and commits to the branch. It also
  commits `data/ec50_raw.csv` (fix from `f85faf1`). On failure it opens (or comments on) an issue
  mentioning the repository owner; a `simulate_failure` input exercises that path by hand. The
  branch is protected against deletion and force pushes; neither the branch nor this workflow is
  modified without an explicit request: ADR-0009, which also records how this relates to
  ADR-0006 (numbers are still frozen by tag; the branch freezes the dashboard's code).
  First run by hand with Copernicus on 30/9/2026: green, data, results and figures committed to
  the branch; the `simulate_failure` drill opened its issue with the mention. The branch's
  `requirements.txt` pins every direct dependency to its version in `requirements-lock.txt`, so
  the app installs the job's environment. Two more hand-written conclusions on the branch are
  now generated from values: the reading of the thermal-dose table (it attributed the null
  long windows to dose-time collinearity, which the moderate VIFs do not support) and the
  forecast's "optimal" MHW lag, now "MHW lag used as regressor", chosen on raw levels and not a
  result.

- **Two dashboards.** The one cited in the manuscript, from `paper/mpb-2026`, keeps
  https://climate-change-on-sea-urchins.streamlit.app; the one from `main`, whose code changes
  as the tool is generalised, moved to https://climate-response-explorer.streamlit.app. Its
  header no longer says it corresponds to v1.5.0 and points to the cited one instead. It is
  titled "Climate Response Explorer", with a new SVG logo (`assets/climate_response_logo.svg`)
  in place of the sea-urchin image; the README's Streamlit badge points to it, with a second
  badge for the dashboard cited in the manuscript.

- **Module outputs hold only method descriptions, values computed in the run, and identities
  taken from the study spec.** Everything specific to the Livorno case moved out of module code
  into `examples/livorno_paracentrotus/NOTES.md`, copied as it was but without people's names
  or superseded decisions: manuscript references, results of past investigations, the trial-224
  history (now recorded as a closed question, with the source sheet's corrected replicates,
  14, 11, 14). The guard is `tests/test_response_label_leaks.py`: it runs the whole pipeline (R and
  one temporal window included) with the response label set to RSPTEST and fails if any file or
  file name in `results/` mentions EC50 in any form. It found 21 leaks.
  - Output keys made generic, with the label recorded as a value (`response_label`):
    `robustness_ccm.csv` (`skill_mhw_to_response`, `skill_response_to_mhw`), `sea_results.csv`
    (`mean_response`, `sd_response`, `se_response`), `cu_speciation_summary.json`
    (`response_decline_*`), `regime_shift_summary.json` (`response_regime_shift`); file
    `changepoint_ec50.json` renamed to `changepoint_response.json`. Dashboard and tests updated.
    The figure scripts in `scripts/` go through `common.results_dir()` (they were broken since the
    move to `results/<study_id>/`) and read the new keys.
  - Texts generated from computed values instead of fixed conclusions: `mhw_lag_annual`'s
    interpretation, the ARIMA arm's reason in `robustness_severe_ccf_note.json` (counts computed;
    the "10/13 to 1/13" reconstruction stays in issue #9), `thermal_legacy`'s hypothesis (now a
    method description, threshold and label computed); the regime-shift verdict (see Fixed).
  - Removed from outputs: the `manuscript_*`/`status` fields and trial-224 note of
    `negative_control.json`, the manuscript reference, citation note and structural-cause text of
    `mhw_annual_changepoint.json`, the manuscript mention in `period_contrast_raw.json`, the
    ordering-stability claim in the changepoint note. The negative control's comparison at the
    published split stays in its output until the final manuscript's section 3.6 values are
    checked.
  - No numeric value changes: 23107 values compared on the frozen fixture, maximum relative
    difference 5.5e-11 (0 in the eleven changed files). **Golden-master reference updated, with
    approval**, for those eleven files: keys and text only. The real `results/` updated for the
    same eleven files, regenerated locally (values equal to the runner's up to 6e-9, in the ARIMA
    diagnostics only).

- **Temporal windows, infrastructure and contract** (V2.2 PR 5b-1 of 4). `StudySpec.windows` is
  now consumed: one pipeline run computes each declared window into
  `results/<study_id>/<window_id>/`, alongside the whole-record results. Livorno declares none,
  so nothing changes for it.
  - `WindowSpec`: `id` validated as a slug (it becomes a directory name), unique, `start <
    end`, real dates. `common.py` rejects only a window with no overlap at all with the
    response series. A partial overlap is accepted and its effective coverage recorded.
  - The rule (tests/test_windows.py): (a) no value after the window's end enters a window
    statistic; (b) everything estimated from the data (fits, detrending, smoothing,
    imputation, climatologies, references) is estimated inside the window; (c) lagged values
    may come from before its start. The MHW climatology, a declared parameter, stays computed
    once on the whole record; `mhw_detection` is not re-run per window.
  - Explicit support: a module declares `SUPPORTS_WINDOW = True`; anything else counts as
    unsupported, and such modules do not run for a window at all, neither with the window nor
    on the whole record. Supported now: `thermal_legacy`, `changepoint`, `stationarity`,
    `period_split`, each documenting in code which steps are construction and which are
    statistic. Declared unsupported, with the reason: `forecast`, `mhw_annual_changepoint`.
    The other nine modules are not migrated yet (5b-2..5b-4).
  - `window.json` in each window directory: the window, provenance (code commit, study-spec
    SHA-256), effective coverage (first and last real response month, count), whether
    `split_date` leaves both a pre and a post side, and each module's status: run with its
    outputs, skipped with the reason (e.g. pre/post without the split), or not run.
  - `load_data(window=...)` re-imputes the response from the window's real values alone, never
    reading the imputations stored in `data/`. The imputation moved from
    `scripts/build_dataset.py` to `common.impute_response`, which the script now imports;
    regenerating `data/` stays byte-identical. The whole-record path in effect imputes twice
    (build_dataset, then `load_data`); the window reproduces both passes, both inside the
    window (docs/adr/0000 item 8).
  - Tests: a rule-(a) test on the frozen fixture with two windows (one containing
    `split_date`, one excluding it) multiplies by 1000 every response value after the window's
    end, at the source, regenerates the derived datasets with `build_dataset.py`, and requires
    every window output to stay byte-identical; it also checks that the same perturbation does
    change the whole-record result, and that counts written in output text match the window's
    real months (sabotage-verified: a literal `163` in the changepoint note fails it). An
    equivalence test requires a whole-record window to reproduce the run without a window,
    within the golden master's tolerances.
  - `thermal_legacy.py`: the dose window renamed in code (`WINDOWS` -> `DOSE_WINDOWS_MONTHS`,
    parameter `window` -> `dose_window_months`), so `window` means the study's temporal
    window everywhere; output keys unchanged. The threshold in its output text now comes from
    `THRESHOLD_C`.
  - Counts, years and dates in output text now come from the data: the note in
    `changepoint_ec50.json` (months, trials sharing a date, trials, break year) and the trial
    count in `period_contrast_raw.json`, identical on the whole record. **Golden-master
    reference updated, with approval, for the six `dist_*.csv` files, `period` column only**:
    labels are the first and last month present in each file on each side of the split, year
    and month at both ends. Before: `2003–2016-05` / `2016-06–2025`. After: `2003-02–2016-05` /
    `2016-06–2026-05` for EC50, and `2003-01–2016-05` / `2016-06–2026-07` for the environmental
    variables. The fixed `2025` was already wrong for the record, which runs into 2026.

- **Tests also run after every auto-update** (`.github/workflows/tests.yml`, `workflow_run` on
  completion of "Auto-update data"; the update workflow itself is unchanged). Auto-update commits
  carry `[skip ci]`, which suppresses `push`/`pull_request` triggers only, so these commits
  (the ones bringing new data) were never tested: on 2026-09-25 main stayed red, unseen, from
  the morning's update until a PR's CI hit the same test. The new trigger tests main's latest
  commit, and runs daily (the update workflow is scheduled daily and completes even when no data
  changed). A failure opens an issue that @-mentions the repository owner, or comments on the
  open one: GitHub documents notifications for runs you trigger and for scheduled runs, not for
  runs triggered by another workflow's completion. Permissions are explicit, never the
  repository default (which can be broader than needed, or too narrow to open the issue, and
  then the alarm would fail silently): `contents: read` for the workflow, plus `issues: write`
  for the notification job only. A `workflow_dispatch` trigger with a `simulate_failure` input
  fails the test job on purpose, to exercise the whole alarm path once by hand; the drill opens
  an issue with its own title (`[simulated] ...`), so it never absorbs a real alarm.

- **Where to write is a `run()` parameter, not a module constant** (V2.2 PR 5a): the 15 analysis
  modules no longer import `common.RESULTS`; each `run()` takes `results=` and `pipeline.main()`
  resolves the directory once and passes it to every module (except `mhw_detection`, which
  writes `data_dir`, never results) — same pattern as `response=` in V2.1. Needed because one
  pipeline execution will write several windows' results into sibling directories, which a
  single process-wide constant cannot express. No behaviour change: golden master 66/66, no
  drift, no new tolerance. `common.default_results_dir()` is the fallback for callers that pass
  nothing (`python -m module`), mirroring `default_response_spec()`. Two local variables named
  `results` renamed (`period_split.py` → `kruskal`, `stationarity.py` → `tested`) to free the
  name; internal only. `tests/test_results_dir.py` fails if an analysis module reads the
  constant again or a pipeline module's `run()` lacks the parameter.
  `tests/conftest.py::golden_pipeline_results` now also records, **per module**, which ones
  change `data_dir` while they run and fails if any module other than `mhw_detection` does
  (the whole-run snapshot of the real directories could say that something wrote, not who).
  Verified by sabotage: a write into `data_dir` added to `correlations.run()` fails the fixture
  naming `correlations`, and lands in the temporary copy, not in the real `data/`.

- **`results/` is per-study now** (ADR-0008, V2.2 prerequisite): `common.results_dir(study_id)`
  (introduced already-generic in "one resolver" above) returns `results/<study_id>/` instead of
  always `results/` — a second study's pipeline run can no longer overwrite Livorno's. The 64
  existing files moved with `git mv` to `results/livorno-paracentrotus/`, content unchanged; the
  golden master is unaffected (its fixtures assign `RESULTS` directly per module, independent of
  what `results_dir()` would compute for a real run — the same property already relied on for the
  `results_dir()` PR). `README.md`'s four links to specific manuscript-reproduction output files
  updated to the new path; `tests/test_thermal_legacy_vif.py` built its path as `ROOT / "results"`
  instead of reading `common.RESULTS` — silently switched to `pytest.skip()` under the old path,
  now fixed to use the resolver. `scripts/make_*_figure.py` and `build_narrative_notebook.py`
  still build `ROOT / "results"` themselves and will not find Livorno's files after this move —
  left as-is (out of the installable package, no test exercises them, same treatment as the
  twin `data/` pattern found in `scripts/*.py` during the previous PR); noted in
  `docs/roadmap/STATO.md`.

- `tests/test_golden_master.py`: regression test for the entire `results/` directory (64
  files), not just the ~15 manuscript-cited numbers `test_paper_values.py` covers. Reruns the
  full pipeline (all 16 Python modules, plus the R DLNM script when available) against the
  same frozen fixture `test_paper_values.py` uses, and compares every output file against a
  frozen reference (`tests/fixtures/results_v1_5_0/`) with per-file tolerances declared and
  justified by category (closed-form, seeded bootstrap/RNG, iterative MLE optimizer, and the
  known ARIMA-prewhitening scale-sensitivity case) rather than one uniform tolerance. Marked
  `@pytest.mark.golden` (reruns the whole pipeline, ~2-3 min) so it can be run standalone with
  `pytest -m golden`, separate from the fast default suite. Verified with a sabotage test:
  corrupting one reference value makes the test fail naming that exact file/field; restoring
  it returns to green.
- `tests/conftest.py::golden_pipeline_results`: generalizes the existing `paper_results`
  fixture from 4 modules to the full pipeline (`pipeline._MODULES`).
- **V2.1, "specifica e astrazione della risposta" (branch `v2.1/study-spec`)**: declarative
  `examples/livorno_paracentrotus/study.yaml`, validated by new pydantic models in
  `src/climate_change_on_sea_urchins/study_spec.py` (`SiteSpec`, `ResponseSpec` — split into
  a per-trial `ResponseSourceSpec` and a separate `ResponseAggregationSpec`, since the raw
  source and the monthly-aggregated series are two different representations, not one —
  `VariableSpec`, `WindowSpec`, `StudySpec`). `config.py` inverted to read this file instead
  of hardcoding site/source values as module constants, re-exporting the exact same names
  (`SITE_LAT`, `SITE_LON`, `SITE_NAME`, `BBOX_DELTA`, `EC50_SHEET_ID`, `EC50_EXPORT_URL`) so
  none of the six files that import them changed. `CO2_PA_TO_UATM` deliberately stays a
  hardcoded physical constant, not part of the spec. New `ccsu-validate-study` console script
  and `docs/schema/study.schema.json` (JSON Schema export). New direct dependencies:
  `pydantic>=2,<3`, `PyYAML>=6,<7` (both were already present transitively via Streamlit, now
  declared). Verified with the golden master: zero drift, no new tolerances needed.
- **V2.1, response-series abstraction -- complete** (four PRs: #8, #10, #11, #12). `EC50` is no
  longer a hardcoded identity anywhere in `src/` outside `common.py` (the one place allowed to
  know the on-disk literal) and `dashboard.py` (separate branch, not started).
  - `ResponseSpec` gains a `label` field (display identity for outputs -- for Livorno,
    `"EC50"`).
  - `common.py` gains `RESPONSE_COL`/`IMPUTED_COL` (indirection constants -- not an alias:
    `load_data()` renames the CSVs' fixed on-disk columns into these at the load boundary, so
    every downstream module reads the response column through the constant, never the
    literal) and `load_ec50_raw()`/`load_ec50_monthly()`, extending the single data-reading
    boundary to `data/ec50_raw.csv`/`ec50_sheets.csv` -- previously read directly by
    `changepoint.py`, `period_split.py`, and (#12, closing this out) `negative_control.py`
    (which doesn't touch the response column, only the negative-control replicate columns,
    but was the same invariant-#5 boundary violation).
  - `config.py` exports `RESPONSE_SPEC`; `pipeline.py` loads it once and passes it as
    `response=` to the 9 modules whose output carries the response's identity
    (`timeseries`, `correlations`, `stationarity`, `regime_shift`, `period_split`,
    `cu_speciation`, `thermal_legacy`, `forecast`, `mhw_analysis`, `mhw_lag_extra` -- 10 names,
    `mhw_analysis` and `mhw_lag_extra` added when the MHW family was migrated in #10) -- every
    row/column label, `"variable"`/`"series"` field, per-variable dict key, output filename
    and derived column name in those modules' output comes from `response.label`, never from
    the internal `RESPONSE_COL`.
  - `mhw_analysis.py`'s imputed-months masking (`target == "EC50" and "EC50_imputed" in
    df.columns`, duplicated at three call sites) became `_mask_imputed(df, target, values)`:
    masks wherever `f"{target}_imputed"` exists as a column, independent of `target`'s literal
    name. `tests/test_mhw_analysis.py` covers it directly.
  - `docs/adr/0000-decisioni-rimandate.md` #6: `label` isn't sanitized for filename use yet,
    deferred to V2.2's second case.
  - `RESPONSE_COL`/`IMPUTED_COL` flipped from `"EC50"`/`"EC50_imputed"` to `"response"`/
    `"response_imputed"` (#11) once every module had migrated off the literal. This is the
    verification step the whole indirection was for: it surfaced two real leaks the earlier
    module-by-module review missed -- `timeseries.py` was never migrated at all (its
    `trend_EC50.csv`/`trends_*.csv` output silently switched to `trend_response.csv` and a
    `"variable": "response"` field), and `period_split.py`'s `dist_EC50.csv` had already been
    given the right *filename* but not the right *column header* inside the file. Both fixed;
    golden master returned to 66/66 with zero new tolerances.
  - Golden master held at zero drift through every step (Livorno's `label == "EC50"` even
    after the flip, since `RESPONSE_COL` and `label` are independent by design).
- **Study selection (V2.2 prerequisite)**: `config.py` loads the study named by the
  `CCSU_STUDY` environment variable (path to a `study.yaml`), defaulting to
  `examples/livorno_paracentrotus/study.yaml` -- existing runs, CI and the auto-update workflow
  are unchanged. A bad path fails naming `CCSU_STUDY`. `config.STUDY_ID` exported. Not yet
  safe to run the pipeline with another study: data and results are still read from and
  written to the shared `data/`/`results/` until per-study namespacing lands.
- **One resolver for where results live** (V2.2 prerequisite): `common.results_dir(study_id)`,
  still returning `results/` for every study, so moving to a per-study directory becomes a
  change to that function alone. `common.RESULTS`, the dashboard, `tests/test_pipeline.py`,
  `tests/test_data_quality.py` and the R DLNM script (new optional output-directory argument,
  passed by the auto-update workflow from Python's resolver) all go through it;
  `tests/test_results_dir.py` fails if any module builds the path itself. Study selection moved
  from `config.py` to `study_spec.load_selected_study()` so `common.py` can use it too
  (importing `config` from `common` would be circular). No output changes.
- **`data_dir`, `split_date`, `mhw_climatology` join the study spec** (V2.2 prerequisite, ADR-0007
  for `split_date`): the same "one resolver, value unchanged" treatment as `RESULTS` above,
  applied to `data/`.
  - `StudySpec.data_dir` (relative to the study.yaml itself, resolved to an absolute, validated-
    to-exist path by `load_study()`) and the new `common.DATA` constant. Every `data/` read in
    `src/` now goes through `common.DATA` or one of `common.py`'s `load_*()` functions
    (`load_data`, `load_ec50_raw`, `load_ec50_monthly`, `load_mhw_annual`, new `load_sst_daily`)
    instead of `ROOT / "data"` — `regime_shift.py`, `mhw_lag_annual.py`,
    `mhw_annual_changepoint.py`, `thermal_legacy.py`, `dashboard.py` migrated.
    `tests/test_data_boundary.py::test_no_module_builds_the_data_path_itself` fails if any
    module in `src/` builds the path itself again.
  - **This search found (and this PR fixes) a real, live bug**: `mhw_detection.py` computed
    `SST_PATH`/`OUT_EVENTS`/`OUT_MONTHLY`/`OUT_ANNUAL` once, at import time, from `common.ROOT`.
    `tests/conftest.py`'s fixtures redirect `ROOT`/`DATA` for the frozen golden-master fixture
    *after* import, which had no effect on those already-bound paths: every golden-master run
    silently read the **real** `data/sst_daily.csv` and overwrote the **real**
    `data/mhw_events.csv`/`mhw_monthly.csv`/`mhw_annual.csv`, while the rest of the pipeline
    (correctly redirected) used the frozen fixture's own static copies instead. The golden
    master stayed green throughout — not because the redirection worked, but because MHW
    detection is deterministic and the real `data/sst_daily.csv` had not changed since the
    fixture was frozen (verified byte-identical, 2026-09-25); a single auto-update in that
    window would have gone undetected. Fixed by computing these paths from `common.DATA`
    *inside* `run()`, at call time, never bound to a separate module-level name — the same
    bug class as three earlier incidents this project has had (`.gitignore`, golden-master
    tolerances, `#4`→`#9`), now with two dedicated regression tests
    (`tests/test_data_boundary.py`) instead of only a fixed instance: one exercises
    `mhw_detection.run()` against a deliberately-wrong directory with synthetic content and
    checks both that the output came from it and that the real `data/` was untouched; the
    other is a minimal, self-contained demonstration of why the bug shape is dangerous, for
    whoever adds the next `data/`-touching module. `tests/conftest.py::golden_pipeline_results`
    also gained its own general-purpose guard: it snapshots the real `data/` and `results/`
    directories before running and asserts they're byte-for-byte, mtime-for-mtime unchanged
    after — independent of which module or mechanism would cause a write.
  - `StudySpec.mhw_climatology` (`baseline_start_year`/`baseline_end_year`): the MHW-detection
    climatology baseline period (Hobday et al. 2016), previously `mhw_detection.py`'s own
    `CLIM_START`/`CLIM_END` — a scientific choice, not a code default (CLAUDE.md invariant #6).
  - `ResponseSpec.split_date` (ADR-0007): `common.SPLIT_DATE` is no longer a bare module
    constant — it's per-response (a second response series has its own regime shift) and
    **validated at `common.py`'s load time against the actual response series' date range**,
    rejecting the spec with an explicit message if `split_date` would leave `period_split.py`
    (or anything else slicing on it) with an empty or single-point pre/post side, instead of
    surfacing that downstream in the pipeline. `docs/adr/0000` entry 5 (this exact deferred
    decision) is closed and folded into ADR-0007.
  - `tests/test_pipeline.py`'s synthetic-different-site test and `tests/test_study_selection.py`
    updated for `data_dir` (both were written before this field existed).

### Changed

- **The auto-update pushes to `main` with a deploy key** (`update_ec50.yml`), not with
  `GITHUB_TOKEN`, whose permission drops to `contents: read`. The key's secret is stored only in
  the environment `auto-update-main`, restricted to the `main` branch and declared only by this
  job, so a workflow running on any other branch cannot read it. Preparation for main's ruleset
  (pull request and green `test` check required, no approvals): the write deploy key is its only
  exception, so the job's commit of new data and results stays the one push to `main` that does
  not go through a pull request.

- `.gitignore` no longer excludes `docs/roadmap/` and `docs/adr/0000-decisioni-rimandate.md`.
  Both rules silently excluded new documents created there (it happened to `STATO.md` and to
  ADR-0000, each then force-added one at a time). Nothing under `docs/` is ignored now; the
  other files in `docs/roadmap/` stay untracked until someone decides to add them.

- **ARIMA order selection discards candidates that don't converge, and the golden master
  stops pinning numeric values it can't reproduce (issue #9, branch `fix/arima-convergence`)**.
  - `_best_arima_order()` (`mhw_analysis.py`) used to pick the lowest-AIC candidate
    regardless of whether the optimizer actually converged. `warnings.simplefilter("ignore")`
    was silencing statsmodels' own `ConvergenceWarning` along with everything else. It now
    captures warnings instead of blanket-ignoring them, and discards any candidate that
    raises `ConvergenceWarning` or whose own `mle_retvals` says it didn't converge, before
    comparing AIC (`_fit_arima_if_converged()`, shared with a new `order` parameter on
    `compute_ccf_prewhitened()` that skips the search entirely when a fixed order is passed).
  - This fixes a real bug — a discarded fit's residuals are unreliable in a way AIC alone
    doesn't reveal — but does **not** make order selection itself reproducible across
    machines. Confirmed directly: two consecutive CI runs of the identical branch (no code
    change between them) picked different orders for `mhw_days` on GitHub's own hosted
    runners. For a near-degenerate driver (`mhw_days`: 45% zero months; `mhw_severe_intensity`:
    94%), *which* candidates converge at all depends on the runner's hardware/BLAS path, which
    can change which order wins by AIC even after discarding non-convergent ones. No
    Bonferroni-survival check or manuscript comparison was performed on the resulting numbers
    for this reason: they are not a property of the code and data alone, so they are not
    reported here or anywhere else. A deterministic order-selection procedure is left to
    V3.1 (see issue #9).
  - Consequently, `tests/test_golden_master.py` no longer compares the fitted values in
    `results/ccf_results_prewhitened.csv`, `results/prewhitening_diagnostics.json`, or
    `results/robustness_severe_ccf_note.json`'s `diagnostics` block against the frozen
    reference — the previous `ARIMA_FIT` tolerance tier (rtol=0.5, atol=0.02, introduced
    2026-09-21) is retired, and no numeric tolerance replaces it for these three: a new
    `STRUCTURAL_ONLY_FILES` set checks columns, row count, which driver/lag combinations
    exist, and where NaN falls, never the fitted numbers themselves (see the module
    docstring). `tests/test_mhw_analysis.py` (new) separately covers the fit/filter/
    correlate computation on its own, with a forced fixed order, under `LOOSE` tolerance.
  - `mhw_robustness.py::run_severe_ccf`'s ARIMA-prewhitened arm for `mhw_severe_intensity` is
    marked `not_applicable`: `results/robustness_severe_ccf.csv`'s `r_arima`/`p_arima` columns
    are always `NaN` (unconditionally, so still `TIGHT`-tolerance-safe), with the reason (and
    diagnostics) written to the new `results/robustness_severe_ccf_note.json`. Reason: 13 of
    the driver's 17 nonzero months fall after the 2016-06 EC50 regime shift (`SPLIT_DATE`);
    the filter is estimated on the driver alone and doesn't remove that shift from the target,
    so the residual correlation is confounded by it rather than reflecting a lagged response —
    confirmed by re-running with the shift removed from EC50 (pre/post demeaned): significant
    lags collapse from 10/13 to 1/13 at the order convergent on this machine. The
    first-differenced arm (`r_diff`/`p_diff`) is unaffected and is the retained result for
    this driver.

### Fixed

- **The paper-branch data update failed on 2026-11-05 (issue #72).** `ubuntu-latest` had become Ubuntu 26.04 (gcc 15) and the
  frozen R packages of `renv.lock` (`cli` 3.6.5) no longer compile there; the R step runs only when a rebuild is needed, so the
  runs of the previous days were green. The `update` job of `update_paper_branch.yml` is now pinned to `ubuntu-24.04` (PR #73,
  explicit request of the owner, ADR-0009). A manual run with `force_rebuild` (run 42112070763) went green and rebuilt
  `paper/mpb-2026` (`f8dc91e`); no science number, code or data of the branch was changed by hand. `update_ec50.yml` still uses
  `ubuntu-latest`: issue #74.
- **The test job was red on `main` from 2026-10-09 (pyarrow 26 against NumPy 1.26).** `pyarrow` is not a
  direct dependency: Streamlit asks `pyarrow>=7.0`, and pyarrow 26.0.0 (published that day) requires NumPy
  2, which the requirements exclude; scikit-learn imports pyarrow when it is installed, so two test
  modules failed at collection. `requirements.txt` now bounds `pyarrow<26`. The environments pinned
  by `requirements-lock.txt` (23.0.1) were not affected.

- **The daily SST stopped at a date written in the code.** `scripts/fetch_copernicus_daily.py`
  downloaded up to `END = "2026-06-30"`, so `data/sst_daily.csv`, the MHW catalogue and every MHW
  analysis stayed at June 2026 although the multiyear product covers up to 2026-08-31 (catalogue
  read on 2026-10-02). Second time: in 2026-07 the same constant was two years behind (`09b928a`).
  The end is now read at every run from the Copernicus catalogue's coverage of the multiyear
  dataset, and the analysis-forecast fallback stops at the same day, so forecast days never enter
  as observations. `tests/test_sst_end_from_catalog.py` fails if a date literal other than the
  series start comes back (sabotage-verified). The months without SST attributed in #33 to the
  product's delay were partly this. Data and results on `main` change at the next monthly update
  (the 5th), when July and August 2026 arrive.
  Verified on 2026-10-05: the monthly job brought `data/sst_daily.csv` to 2026-08-31. The same
  fix and test were ported to `paper/mpb-2026` on 2026-10-08 (`d090d1d`, on the owner's explicit
  request, ADR-0009); a forced rebuild of that branch with Copernicus active (`88af03a`) fetched
  July and August 2026 and recomputed its results, which match an independent local recomputation
  within the known ARIMA noise.

- **The development dashboard's live values differed from the update job's.** The dashboard
  prepared its data a second time: its own copy of the sheet's monthly aggregation, one
  imputation pass instead of two, its own MHW merge, and its own implementation of the trend
  correlations with a different smoothing of the response. Now there is one implementation of
  each step: the monthly aggregation and the first imputation pass move from `scripts/` into
  `common.py` (the scripts import them), `common.load_data(ec50_monthly=...)` rebuilds the
  response from a monthly aggregate exactly as the job does, and the dashboard calls it on the
  live sheet and calls `correlations.compute_matrices` for the correlations. Measured locally
  on the current data, same code: correlations and CCF identical to the job's (they differed
  by up to 0.03 and 0.017), live forecast within 3e-6 ug/L (it was 1.1). When the live read of
  the sheet fails, the same preparation runs on the sheet as the job last saved it, and the
  page now says so, with the error and the dates of the data shown, instead of a warning in
  the collapsed sidebar only.

- **Series extended beyond their last observed month.** Environmental variables and the
  response end at different months, and several fills repeated the last observed value into the
  missing edge (pandas' linear `interpolate` does that at the end of a series, `bfill`/`ffill`
  at both). Now no fill extends a series beyond its first or last observed month: the seasonal
  decomposition of the correlations runs on each series' observed span (in `correlations.py`
  and in the development dashboard), the forecast's response and covariates are filled only
  inside their gaps (`forecast.py` and the dashboard's live forecast), the prewhitening target
  is filtered on its observed span and the Granger target ends where it ends. Tests with three
  missing months at the end (`tests/test_missing_edges.py`). On the frozen fixture the
  environmental variables are complete to the last month, so only the forecast moves (7
  golden-master files updated with approval): its training used to include June and July 2026
  with May's response value repeated, as if measured; forecast EC50 changes by at most 1.25
  ug/L, the scenarios' final values by 0.1 to 0.3. Centered rolling means with a low
  `min_periods` behave similarly at the edges and are recorded as an open method choice in
  `docs/adr/0000`.

- **Months without SST entered the analyses as months without heatwaves.** The daily SST
  arrives months after the response series, so at every update the last months of the record
  have no MHW catalogue (three on 2026-09-30: July to September 2026, in full summer).
  `common.load_data()` set their MHW metrics to 0, "no heatwave"; they now stay missing. Three
  analyses then filled them back in with June's value and no longer do: the ARIMA
  prewhitening estimates its filter on the driver's observed span only (a response month
  beyond it still pairs, at lag k, with the driver month k earlier), the Granger test ends
  where the driver ends, and the forecast's lagged MHW regressor, in `forecast.py` and in the
  development dashboard's live forecast, is filled only inside its gaps. In the robustness
  battery the CCM and the wavelet coherence use the months with an MHW catalogue, and the
  severe-event series is missing, not 0, beyond it. Each fix has a test with three missing
  months at the end (`tests/test_mhw_missing_sst.py`); `test_pipeline.py`'s check that the MHW
  columns had no missing values ("filled with 0") now checks the opposite contract.
  On the frozen fixture (one month beyond the SST coverage) no value of the manuscript moves
  (`test_paper_values.py`); 19 files of the golden-master reference were updated with approval.
  The largest change: in the Granger test MHW -> O2 the raw p-values below 0.05 drop from 6 to 3
  (lags 3, 5 and 6), because the invented 0 of July 2026, right after June's value, made an
  artificial jump in the differenced driver; none survived the FDR correction before or after.
  Elsewhere: CCF r within 0.012 (EC50 rows unchanged), correlations within 0.02, forecast
  within 0.003 ug/L, wavelet coherence p 0.86 -> 0.88, no change of significance.
  The ARIMA-prewhitening test compared r and p with hand-written values at a fixed order; on the
  corrected series it failed on CI, and the cause turned out to be the method, not the fix: the
  MA part of the filter turns runs of zero months into near-tied residuals (down to 1e-17 apart)
  that Spearman ranks according to each machine's arithmetic (issue #9). `compute_ccf_prewhitened`
  takes fixed `params` too, and the test checks the whole computation with fixed parameters on a
  synthetic continuous driver at tight tolerances (r, n, p consistent with r and n); on the
  fixture only the structure.

- **Erroneous claim in the public dashboard and results: "autocorrelation not rising".** The
  regime-shift verdict (`regime_shift_summary.json`, public in the repository) always stated that
  critical-slowing-down early-warning signals were absent, "absolute variance falls, AR(1) not
  rising", and the dashboard's "Regime shift" section said the same in its own hand-written text
  ("rising variance and autocorrelation are not present"). The value computed next to it says
  otherwise: lag-1 autocorrelation **is** rising, Kendall tau +0.14, p=0.017; only the rolling
  variance falls (tau −0.52). The overall conclusion, no critical slowing down, still holds,
  because it requires both to rise, but the stated reason was false. The same text presented the
  3-year distance between the MHW-exposure break and the response break as an "accumulation lag"
  without reporting whether the MHW break was significant. The verdict is now generated entirely
  from computed values: both breaks with their p, a distance in years only when both are
  significant at the module's `ALPHA` (0.05), otherwise the MHW break is declared not
  significant; and the date convention. `pettitt()` returns the last period before the change:
  2016-05 for the response, while `split_date` and the manuscript name the first period after,
  2016-06. The dashboard now shows this verdict instead of its hand-written paragraph and caveat.
  With the first-period-after convention the distance would be 2 years instead of 3 (MHW 2014 vs
  response 2016-06); aligning the convention across modules changes saved values and is deferred
  (docs/adr/0000, item 9, together with an off-by-one in `regime_shift`'s pre/post means).
  `tests/test_regime_shift_verdict.py`.

- **`data/ec50_raw.csv` was never committed by the auto-update.** `fetch_ec50.py` regenerates
  it on every run, and the pipeline in the runner computed `results/` from that fresh copy, so
  the committed results were correct. But the auto-update's commit step listed
  `data/ec50_sheets.csv` and not `data/ec50_raw.csv`, so the repository's per-trial file stayed
  at its 2026-09-07 state: 295 trials, trial 224 with negative-control replicates `14, 1, 14`.
  The source sheet has 296 trials and `14, 11, 14` (the typo corrected at the source). The
  committed `results/` could not be reproduced from the committed `data/`, and anything reading
  the file locally used the stale copy. Fixed in `update_ec50.yml`: the file is committed, and
  its changes also trigger the rebuild (a corrected replicate leaves the monthly means
  unchanged, so checking `ec50_sheets.csv` alone would miss it). `data/ec50_raw.csv` refreshed
  from the sheet. Regenerating the pipeline locally on it reproduces the committed `results/` up
  to float noise (1e-8 or smaller), so `results/` is not touched. New check in
  `tests/test_data_quality.py`: the monthly series must equal the per-trial series aggregated by
  month (same months, mean, count); it fails if one file is updated and the other is not, and it
  now runs after every auto-update. It failed on the stale file (month 2026-09 missing) and
  passes on the frozen fixture.

- **`tests/test_mhw_analysis.py` read the real `data/`, not the frozen fixture, since #17.** Its
  fixture redirected `common.ROOT` only; since #17, `load_data()` reads `common.DATA`, no longer
  derived from `ROOT`. Green while the real `data/` equalled the fixture; broke when the
  2026-09-25 auto-update added one EC50 month (n 163 -> 164 at lag 0; fixture: 163 real months,
  real data: 164). Main was red on this test from that commit on, unseen: auto-update commits skip
  CI. Fixed by redirecting `common.DATA` too. `tests/test_data_boundary.py` gains a static guard
  over `tests/`: any test redirecting `common.ROOT` must also redirect `common.DATA` (the existing
  search only covered `src/`). #17 had fixed the same omission in `test_pipeline.py` but missed
  this file.

- `forecast.py` read `data/mhw_annual.csv` as `RESULTS.parent / "data"`: a direct data read
  the single-boundary search had missed (it doesn't spell `ROOT / "data"`), and one that would
  have broken as soon as results moved under a subdirectory. Now `common.load_mhw_annual()`.
- EC50 unit labeled `mg/L` instead of `µg/L` throughout the dashboard (23 occurrences: axis
  titles, hover templates, metrics, captions) — a factor-1000 error visible on the public app
  (issue #3). The values were always µg/L (the manuscript reports 46.54 µg/L); only the label
  was wrong. The same wrong unit also fixed in a `forecast.py` comment, in
  `scripts/explore_mhw_ec50.py`'s axis labels, and in a `tests/test_data_quality.py` comment.
- The CO₂ unit note in `README.md` and in the dashboard said Copernicus's CF metadata implied
  µatm. It doesn't: the `standard_name` of `spco2` is associated with Pascal, so Copernicus
  declares the right unit and the misreading was this pipeline's. Same correction as the one
  already applied to `config.py`/`study.yaml`.

- `.gitignore`'s `trend_*.csv` rule (unanchored, matches any directory depth) was silently
  dropping 6 files from `git add tests/fixtures/results_v1_5_0/` — the committed golden-master
  reference shipped incomplete; caught by the coverage-guard test in `test_golden_master.py` on
  the first real CI run. Fixed with a scoped negation, not by removing the original rule.
- Two `test_golden_master.py` tolerances were set from single-machine measurements (both showed
  exactly 0 relative difference locally) and turned out far too tight on a different machine:
  `ccf_results_prewhitened.csv` and `robustness_severe_ccf.csv`'s `r_arima`/`p_arima` columns
  (the latter mis-categorized as fully deterministic — missed that it shares the same ARIMA
  prewhitening call). New `ARIMA_FIT` tolerance tier (rtol=0.5, atol=0.02, explicitly a
  gross-error check only) plus per-column tolerance overrides for files that mix a stable and
  an ARIMA-derived column.

## [1.5.0] - 2026-09-14

The version cited in Sartori, Scatena, Gaion et al. (submitted, *Marine Pollution Bulletin*) as
an independent means of verifying its published numbers.

### Fixed

- CO2 units corrected: Copernicus's `spco2` is Pascal, not microatmospheres (commit `7d4b75d`,
  2026-09-10) — conversion applied at ingestion via `config.CO2_PA_TO_UATM`. `results/` had not
  been regenerated since that fix landed (it was regenerated in three separate, inconsistent
  runs predating the seed work below); this release's single official run (see "vendemmia" below)
  is the first to reflect it consistently. Verified via a controlled before/after comparison
  (current data vs. data restored to just before `7d4b75d`, both with current code/seeds):
  differs only where expected (CO2 means/SD/trend/distributions), identical elsewhere
  (correlations, both changepoint analyses, the regime-shift stress index, copper speciation,
  forecast) to floating-point noise.
- Deterministic ordering of the raw EC50 sequence by (Datetime, ID) before the QLR/AR(1)
  changepoint — commit `cb333cd`.

### Added

- `negative_control.py`: new module reproducing manuscript section 3.6 (assay negative-control
  series) — trend, pre/post level and dispersion, and a QLR/AR(1) changepoint search (reuses
  `changepoint.qlr_ar1_changepoint`, not reimplemented). `data/ec50_raw.csv` gained three new
  columns (`ctrl_neg_rep1/2/3`, via `scripts/fetch_ec50.py`) to carry the source data. Also adds
  a data-quality check flagging single-replicate outliers (>3 pooled-SD from the other two
  replicates of the same trial) — flags trial 224 (2020-01-01); confirmed by D. Sartori (2026-09-14)
  to be two distinct trials, not a data-entry error, so the value stands uncorrected.
- `period_split.py`: adds `results/period_contrast_raw.json`, the manuscript's section 3.1
  pre/post contrast computed on the 295 individual EC50 trials (`data/ec50_raw.csv`), alongside
  the existing monthly-series contrast.
- `thermal_legacy.py`: adds `run_threshold_sensitivity()` / `results/thermal_threshold_sensitivity.csv`
  (manuscript Table S2) — the same detrended/partial tests swept over 22–26°C at the fixed
  24-month window, with 24°C (the a-priori primary threshold) marked as such, not presented on
  equal footing with the robustness-check values. `run()`'s existing computation/output is
  unchanged.
- `mhw_annual_changepoint.py`: new module applying `qlr_ar1_changepoint` to the annual MHW
  exposure metric. Investigated for the manuscript's section 3.5 2nd paragraph, but no (metric,
  year-range) variant tried reproduced the reference values (phi, break year, bootstrap p, CI90)
  together; that paragraph was removed from the manuscript as a result (D. Sartori, 2026-09-14).
  `results/mhw_annual_changepoint.json` keeps every variant tried, flagged
  `cited_in_manuscript: false`, as a record of what was investigated.
- The single official pipeline run ("vendemmia") this release's `results/` reflects — regenerated
  once from current code, current seeds, and the data vintage cut on the dates below, superseding
  three earlier, inconsistent runs.
- `tests/fixtures/paper_mpb_2026/`: frozen snapshot of `data/*.csv` this vintage was computed
  from. `tests/test_paper_values.py` (via the new `tests/conftest.py`) now re-runs the four
  manuscript-value modules above against this fixture instead of reading precomputed `results/`,
  so it no longer depends on the live, auto-updating `data/` and stays green as the real series
  grows past this vintage.
- `requirements-lock.txt`: `pip freeze` of the exact environment this vintage was verified
  reproducible in (re-running the pipeline against it changes nothing in `results/`).

### Changed

- README badge and `CITATION.cff` now point to the Zenodo **concept DOI** (10.5281/zenodo.19352308)
  instead of a version-specific one (10.5281/zenodo.22304864, the v1.4.0 record) — the concept
  DOI always resolves to the latest release, so it will not need updating again.
- Repo root decluttered ahead of the release: `analysis.ipynb` and `narrative_sentinel_regime_shift.ipynb`
  moved to `notebooks/`; `marineHeatWaves.py` (vendored, unused reference implementation) moved
  to `legacy/`. `paper.md`/`paper.bib` (the abandoned JOSS submission's source) removed from the
  repository entirely — kept locally under `drafts/` (already git-ignored), not tracked going
  forward. Three paper-only illustrations (`figures/fig0_pipeline.png`, `fig1_timeseries.png`,
  `fig2_app_screenshot.png`) removed with them; the four analysis figures `dashboard.py` loads at
  runtime (`fig_cu_speciation_decomposition.png`, `fig_thermal_legacy.png`, `fig_regime_shift.png`,
  `fig_mhw_lag_annual.png`) stay tracked in `figures/` — an initial pass removed those too, caught
  and reverted before merge.
- Removed obsolete/superseded tracked files (recoverable from git history/old releases, not kept
  locally): `docs/MHW_ANALYSIS_RESEARCH.md` (unreferenced research notes predating the current
  detrended/robustness analyses, moved to `drafts/`); `results/forecast_bio_{bad,good,mean}.csv`
  and `results/mhw_lag_correlations.csv` (outputs of the frozen `legacy/analysis_2023_exploratory.ipynb`,
  not produced by any current module); `assets/sea_urchin.png` (superseded by
  `sea_urchin_transparent.png`, the only one `dashboard.py` uses).

## [1.4.0] - 2026-09-04

### Added

- Explicit `SPLIT_DATE` set to 2016-06-01, propagated to all modules.
- New `changepoint.py` module with a QLR (Quandt-Andrews) breakpoint estimation procedure on
  AR(1) residuals.
- VIF (Variance Inflation Factor) per window in the thermal-legacy analysis.

### Changed

- Updated the Zenodo DOI to the v1.4.0 record (10.5281/zenodo.22304864).
