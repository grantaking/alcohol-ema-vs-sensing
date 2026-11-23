# Code tour: the pipeline for Python readers

This is for a reader who wants to understand or audit the analysis by reading
the Python, without running anything and without reading bash. README.md is the
operational companion (how to actually run things, mostly on a SLURM cluster);
this file is the conceptual one. Each script also carries a module docstring
saying what it consumes and produces, so files make sense opened in isolation.

## You can ignore the bash

None of the shell scripts compute anything. Everything under `scripts/remote/`
does the same job: SSH to the cluster, write a SLURM job script, and submit it;
the job activates the conda environment and runs exactly one of the Python
modules below with the flags shown in its docstring.
`scripts/preprocessing/run_preprocessing.sh` just runs the six preprocessing
steps in order. If you read the R and Python files, you have read the analysis.

## Data flow

```
raw CSVs: EMA AM + PM surveys, RAPIDS sensor features, baseline demographics
   |
   |  steps 1-5: R                          scripts/preprocessing/*.R
   v
data/combined/all_ppts/combined_EMA_sensor_blocked.csv
   one row per participant-night, features plus EVERY derived outcome column
   |
   |  step 6: save_individual_tasks.py      (outcome chosen here, --target)
   v
data/combined/individual_ppts*/<feature_set>/ppt_<pid>_{x,y}_{support,query}.csv
   plus meta.json per feature set and outer_fold_groupings_rep<r>.json
   |
   |  one SLURM job per (feature set x rep [x fold])
   |  autogluon_holdout_group.py  /  autogluon_holdout_time.py
   v
outputs/<subdir>/: result JSONs, leaderboards/*.csv, *_predictions.csv
   |
   |  aggregate_autogluon_group.py / aggregate_autogluon_time.py
   v
per_participant.csv, per_fold.csv, per_rep.csv, summary.csv
   |
   |  corrected_resampled_ttest.py          plot_results.py
   v                                        v
tests_<metric>.csv                          docs/imgs/<prefix>_*.{png,pdf}
```

## Conventions that hold everywhere

- **Within-person first.** Every reported metric is computed on one
  participant's own held-out nights, then averaged across participants. Nothing
  is pooled across people before a metric is taken. A participant whose scored
  nights contain only one class gets NaN (AUC is undefined for them) and drops
  out of that cell's average.
- **`-100` is the missing-label sentinel** in the task y files. Consumers mask
  it out before computing anything.
- **`ppts_tag`**, the name of the task directory a job read from (e.g.
  `individual_ppts_binge`), is stamped into every result filename. That is the
  only thing keeping outcomes apart in `outputs/`, which is why each outcome
  must get its own `--ppts-dir`.
- **Support/query is vestigial for the current analysis.** Step 6 writes each
  participant's nights as a chronological 30% "support" / 70% "query" split, a
  leftover of the MAML design. Both AutoGluon scripts concatenate the halves
  straight back together and impose their own split, so the 30/70 boundary is
  invisible to the current results.
- **No participant data in git.** `data/**` and `outputs/` are gitignored.

## Preprocessing

**Steps 1-5 (R, `scripts/preprocessing/`).** In order:
`apply_data_corrections.R` applies hand-recorded fixes to the raw CSVs;
`combine_EMA.R` merges the AM and PM surveys into one row per
participant-night and derives the next-morning outcomes from the following
day's AM report (`next_AM_drink_TF`, `next_AM_num_drinks`);
`recode_demographics.R` recodes the demographics categoricals;
`validate_sensor_data_config.R` checks the sensor block definitions in
`config/data_config.yml` against the sensor CSV's columns;
`combine_EMA_sensor.R` joins the sensor features (aggregated into hourly
blocks) and demographics, derives `next_AM_binge_TF` from the sex-specific
thresholds in `binge_definition` (5+ male, 4+ female; unknown codes treated as
female), and writes the combined CSV. The combined CSV carries all three
outcome columns regardless of which one an analysis later uses.

**Step 6 (`scripts/preprocessing/save_individual_tasks.py`).** The only
outcome-dependent step. For every feature set (generated combinatorially:
EMA level x subset of sensor blocks, on a base of
baseline + day-of-week + study-day + demographics), it resolves the feature
columns via `ema_loader.resolve_features`, builds per-participant task dicts,
drops participants whose chosen outcome cannot be scored (see
`filtering.target_validity_scope` in the config), and writes the per-participant
CSVs plus a `meta.json` recording `feature_cols`, `target_col`, `target_kind`
(binary vs count) and the filtering rule used, so provenance never depends on
remembering a flag. It also writes `outer_fold_groupings_rep<r>.json`: the
participant-to-fold assignment for each CV repetition, seeded
`outer_fold_seed + r`, which is what makes every downstream job agree on the
folds.

**Library behind it**: `src/alcoholmaml/utils/ema_loader.py` (combined CSV to
task dicts, feature-set token resolution) and `src/alcoholmaml/utils/config.py`
(strict YAML loaders; unknown keys raise).

**Sanity checks before spending compute**:
`scripts/preprocessing/describe_outcomes.py` (stdlib-only) reports each
outcome's base rate and how many participants each design can score;
`trace_participant_dropout.py` and `describe_analytic_sample.py` document the
analytic sample.

## The two experiments

Both fit AutoGluon `TabularPredictor` ensembles, one independent job per unit,
and never share state between jobs. `problem_type` and the fitting metric
follow `target_kind` from `meta.json` (binary: roc_auc; count: regression on
RMSE). PID is never a feature.

**`scripts/experiments/autogluon_holdout_group.py`, "held-out people".**
Repeated participant-level 5-fold CV. For fold f of repetition r, every night
of the participants in group f is the test set; every night of the other four
groups is training. The evaluation is therefore about generalizing to new
people. With 10 repetitions the same 218 participants are reshuffled into new
groupings each time, so the full evaluation set is identical across
repetitions and only the training sets rotate; this is why between-repetition
variability is small, and why inference uses the corrected test below.

**`scripts/experiments/autogluon_holdout_time.py`, "held-out later days".**
One deterministic split: each participant's first 70% of nights (pooled across
everyone) train, each participant's last 30% test. Generalizing to the future
of known people. No resampling dimension, so no repetitions and no split-level
test.

Each job writes one result JSON: run metadata (`features`, `rep`, `presets`,
`time_limit`, `n_ppts`, `n_rows`, `n_features`, `target_col`) and a `folds`
list whose entries hold the held-out `test_pids`, fit timing, `n_models`, a
`per_participant` dict of within-person metrics, and that fold's
`mean_metrics`. Binary metrics beyond AUC (accuracy, F1, precision, recall,
MCC) come from AutoGluon's default bundle at an untuned 0.5 threshold; treat
them as descriptive. Count outcomes instead get the within-person regression
metrics from `src/alcoholmaml/utils/metrics.py`, whose docstring explains the
difference between `r2_oos` (can be negative) and `r2_corr` (bounded 0-1).
Each job also writes a per-fold model leaderboard (which candidate models
trained, in how long) and a `*_predictions.csv` with per-night predicted
probabilities, which stays on the cluster unless fetched explicitly.

## Aggregation, inference, figures

**`aggregate_autogluon_group.py`** merges the result JSONs into tidy CSVs:
`per_participant.csv` (one row per features x rep x fold x pid),
`per_fold.csv` (one row per features x rep x fold; the mean over that fold's
participants), `per_rep.csv`, and `summary.csv` (mean, SD, SE across
repetitions). Incomplete repetitions are excluded loudly rather than silently
averaged. **`aggregate_autogluon_time.py`** is the temporal twin; with no
resampling dimension it writes no `per_fold.csv`, and its summary SD/SE are
between participants, a different quantity.

**`corrected_resampled_ttest.py`** tests every pairwise feature-set contrast
two ways. Split-level: the corrected resampled t-test (Nadeau & Bengio 2003;
Bouckaert & Frank 2004) over the n_reps x n_folds paired differences, with
variance inflated by `1/n + 1/(k-1)` because repeated-CV splits share training
data; this is the primary test for the group arm and needs multiple
repetitions to have power. Participant-level: paired t and Wilcoxon on
per-participant means; participants are independent, so no correction, and
this is the only valid test for the temporal arm. Agreement between the two is
the evidence a difference is real. Holm adjustment within each family.

**`plot_results.py`** draws the four manuscript figures from the tidy CSVs of
both arms, with a shared feature-set naming key, corrected intervals, and
Holm-adjusted significance markers (suppressed automatically when there is
only one repetition).

**`plot_feature_importance.py`** reads the per-fold permutation importance
CSVs that `autogluon_holdout_group.py --feature-importance` writes under
`<results-dir>/feature_importance/`, averages them across folds, and draws two
panels: the top-N individual columns, and the columns summed within sensor
domain and time-of-day window. The summing happens *within each fold* before
the spread across folds is taken, because columns in a domain do not vary
independently and combining their per-column SEs would assume they do. It
writes three CSVs beside the inputs: a per-column summary carrying both
uncertainties (the across-fold SD and SE, and AutoGluon's own within-fold
shuffle SD, which is a different and narrower quantity), a long per-fold file
with every AutoGluon column kept verbatim, and a domain-by-window summary.
Importance is per column, so a sensor measured in three windows contributes
three columns that split the credit between them; the domain panel is a
ranking, not an estimate of what a domain is worth.

**`build_night_index.py`** exists because of a trap. The experiment writes
`study_day` into the prediction CSVs only when `study_day` is itself a
feature, which in practice meant "when the set includes `numdays`". No reported
feature set does, so the predictions carry no date and anything joining them to a
night-level table, the onset analysis above all, silently has nothing to join
on. The nights are recoverable without refitting: in the grouped holdout a
held-out participant contributes *all* of their nights to the test set in
frame order, so position maps onto that participant's ordered night list
exactly. This script emits that list from the `study_day_date_map` in each
feature set's `meta.json`, reproducing `load_flat_df`'s row selection exactly
(only pids in `outer_fold_groupings.json`, support then query, rows with the
`-100` label sentinel dropped). Run it where the preprocessed data lives.
`onset_sensitivity.py --night-index` consumes it and checks each
participant's row count against it, failing rather than misdating nights.

## The onset sensitivity analysis

A post-hoc pair of scripts that re-scores saved predictions rather than
fitting anything, so it costs no compute. The question: do the EMA items
predict well mainly on nights where the participant was already drinking when
they filled in the evening survey? If so, part of the EMA advantage is report
rather than prediction.

`onset_sensitivity.py` has two scoring modes and they answer different
questions. **`--within-person` is the reported one**: each stratum is scored
the way the main analysis is, a participant's drinking nights of that kind
against their own non-drinking nights, so the levels are comparable to
everything else in the project. It requires a drinking night of the kind being
scored, so it keeps only participants with nights in *both* onset strata, a
paired subset rather than a per-stratum one, since scoring the strata on
different people would reintroduce between-person variation into the
comparison. Without the flag it pools nights across participants instead,
which keeps everyone but measures something else: pooled AUC also credits a
model for ranking people against each other, and its sensing increments run
about twice the within-person ones. The pooled mode is kept for reference.

**`scripts/experiments/classify_drink_onset.py`** runs on the cluster,
because it reads two things the modelling pipeline drops. The reported
drinking start time survives in the raw AM file as `drink_time_started`
(preprocessing never carries it forward), and the PM survey's submission
timestamp is in the raw PM file's `Date/Time`, which `combine_EMA.R`
truncates to a bare date. Both are anchored to a noon-to-noon day so that a
1:00am onset counts as later than a 9:00pm submission rather than earlier.
The output is one row per night keyed by `(PID, study_day)`, using the
`study_day_date_map` from a feature set's `meta.json`, so it joins directly
to the prediction files. It is stdlib-only and Python-3.6-safe so it runs on
a login node, and the participant timestamps never leave the cluster.

**`scripts/experiments/onset_sensitivity.py`** runs locally against the
fetched `*_predictions.csv` files. Drinking nights are split into three
buckets (onset after the PM submission, onset before it, and unclassifiable
for nights with no parseable onset time or no PM submission at all), each
scored against the same shared pool of non-drinking nights, per repetition,
with a rank-based pooled AUC. Nights are pooled across participants rather
than scored within person, so no participant is lost for lacking nights of a
given kind; the trade is that pooled AUC is not comparable to the
within-person AUCs the rest of the project reports.

Three guards worth knowing about, because each one silently ruins the
analysis otherwise:

- **Stale files.** The remote output directory is flat and accumulates every
  run, so a fetch can contain untagged prediction files from a
  pre-repeated-CV run beside the current rep-tagged ones. Those are dropped.
- **Undatable feature sets.** `_collect_predictions` records `study_day` only
  when it is among the features, so a feature set without the `numdays` block
  carries NaN for every row and all of a participant's nights collapse onto
  one key. Those feature sets are dropped. Recording the study day as a
  non-feature column alongside PID would fix this upstream, but it would need
  a re-run of the sweep to take effect.
- **The alignment check.** `study_day` is an index into each participant's own
  gap-filled date range, so a classification table built from a different
  preprocessing run than the sweep still joins on `(pid, study_day)` but
  attaches the wrong night, with nothing visible to show for it. A drink onset
  is only reported for a night the participant drank, so the script reports
  the share of onset-reporting nights that carry a drinking label: close to
  100% means aligned, near the base rate means the two inputs do not
  correspond.

## The legacy corner (safe to skip)

The repo began as a MAML/GRU meta-learning project, and that code remains:
`src/alcoholmaml/maml_ts/` (the GRU model with inner/outer loops),
`src/alcoholmaml/experiments/methods.py`, `scripts/maml/`,
`scripts/experiments/group_cv_experiment.py`, `custom_holdout_time.py`,
`hpo.py`, and `aggregate_group_cv.py`. An earlier Quarto comparison report
was retired: it predated repeated CV and aborted when a participant appeared
in more than one repetition's results. `plot_results.py` replaces it, and
carries over its display labels and pair-heatmap. None of the legacy code
feeds the current results, but the task-file format of step 6 (torch-oriented
support/query halves, the `-100` sentinel) is inherited from it, and so is
one participant exclusion rule (see
[participant_dropout_flowchart.md](participant_dropout_flowchart.md)).

## Configuration

`config/data_config.yml`: input file paths, column roles, feature groups and
sensor time blocks, `outcomes_available`, `binge_definition`, and the
participant filtering rules. `config/expt_config.yml`: number of CV groups,
the fold seed, and the number of repetitions. `config/remote.*.conf`:
cluster/SSH details used only by the bash layer, gitignored.
