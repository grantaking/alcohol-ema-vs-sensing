# alcohol-ema-vs-sensing

Analysis code for the manuscript:

> King GA\*, Kok BC\*, Ringwald WR, et al. Which juice is worth the squeeze in
> health behavior prediction? A comparison of active and passive data for
> predicting evening alcohol use among young-adult drinkers. Manuscript
> submitted for publication. (\*Contributed equally.)

This entry will be updated with the full citation once the paper is published.

The Python package in this repository is named `alcoholmaml` for historical
reasons; the name appears in imports, in `pyproject.toml`, and in the conda
environment.

**The question:** given what is known earlier the same day, can we predict
whether a young adult will drink that evening, and how much does each kind of
data contribute? We compare nine feature sets built from day of week, daily
ecological momentary assessment (EMA) surveys, and passive smartphone sensing,
in the CHEEARS cohort. Models are AutoGluon ensembles, evaluated by within-person
AUC under two designs: holding out whole participants (repeated grouped
cross-validation) and holding out each participant's later nights.

The primary outcome is any drinking that evening, reported the next morning
(`next_AM_drink_TF`). Two secondary outcomes are supported and selected at
preprocessing time (§2): binge drinking as defined by the NIAAA
(`next_AM_binge_TF`; 5+ drinks for men, 4+ for women) and the number of drinks
(`next_AM_num_drinks`, a count handled by the regression arm). Outcome
definitions live in `config/data_config.yml` (`outcomes_available`,
`binge_definition`).

## Data availability

**No participant data are included in this repository**, and `data/` and
`outputs/` are gitignored. De-identified data and a data dictionary are
available on request from the corresponding author (grking@umich.edu). Raw
passive sensing files, which contain potentially identifiable information such
as GPS coordinates, cannot be shared. The input files the pipeline expects are
listed in §2. The unit tests in `tests/` run on synthetic data and need none of
them.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The
license covers the code only, not the study data.

## Where each result in the paper comes from

| In the paper | Produced by | Section |
| --- | --- | --- |
| Participant exclusions and analytic sample | filtering rules in `config/data_config.yml`, applied by `scripts/preprocessing/save_individual_tasks.py`; see [docs/participant_dropout_flowchart.md](docs/participant_dropout_flowchart.md) | §2 |
| Table 1 and appendix Table S1 (feature sets) | the feature-set list in `scripts/preprocessing/run_preprocessing.sh` | §2 |
| AUCs in Results; appendix Table S5 | `scripts/experiments/autogluon_holdout_group.py` and `autogluon_holdout_time.py`, then `aggregate_autogluon_group.py` and `aggregate_autogluon_time.py` | §4, §6 |
| Significance tests; appendix Tables S6 and S7 | `scripts/experiments/corrected_resampled_ttest.py` | §6 |
| Figure 1 and the other results figures in the appendix | `scripts/experiments/plot_results.py` | §6 |
| Passive sensing variable importance (appendix figure and tables) | `autogluon_holdout_group.py --feature-importance`, then `scripts/experiments/plot_feature_importance.py` | §6 |
| Secondary outcomes (appendix Tables S10 to S12) | the same pipeline, with `--target` at preprocessing | §2, §4 |
| Drinking-onset sensitivity analysis (appendix Tables S13 and S14) | `scripts/experiments/classify_drink_onset.py`, `build_night_index.py`, `onset_sensitivity.py` | §6 |

The output directories holding the reported runs are listed in §6a.

This README is the operational guide: how to run the pipeline, mostly on a
SLURM cluster, driven by the shell scripts in `scripts/remote/`. If you would
rather understand the analysis by reading the Python than by running commands,
start with **[docs/CODE_TOUR.md](docs/CODE_TOUR.md)**, which walks the scripts
in data-flow order and explains the file formats between them; the shell
scripts only transport those Python modules to the cluster.

---

## 1a. Local setup

Only conda is required — the environment bundles Python, R, and Quarto.

```bash
# From the repo root
conda env create -f environment-cross-platform.yml
conda activate alcoholmaml
pip install -e .

# Optional — check the install worked
pytest tests/

conda deactivate
```

Everything in this README runs inside the `alcoholmaml` conda environment, from
the repo root. Activate it once per session and `conda deactivate` when you're
done:

```bash
conda activate alcoholmaml
...
conda deactivate
```

---

## 1b. HPC setup

The remote scripts were written against **UNC Longleaf** and assume:

- A **SLURM** scheduler (`sbatch` / `squeue`). Longleaf needs no account but
  requires the `gpu_access` QoS for GPU jobs; other clusters (e.g. UM Great
  Lakes) require `SLURM_ACCOUNT` and no QoS. Both are set in `remote.hpc.conf`
- **Passwordless SSH** (key-based) from your laptop to the login node. On a
  cluster with mandatory MFA (UM Great Lakes uses Okta/Duo) you will be
  prompted on every connection, and each script here opens one or more.

  SSH connection multiplexing helps, with one caveat. Commands sent over a
  **heredoc** fail through a reused multiplexed session on Great Lakes (exit
  254, no error output) because the MFA session wrapper does not survive
  connection reuse, while argument-form commands work fine. The scripts that
  use heredocs therefore force a fresh connection (`SSH_NOMUX`), and
  `remote_monitor.sh` and `remote_push_data.sh` — which poll repeatedly — reuse
  the master. Add to `~/.ssh/config`:

  ```
  Host greatlakes.arc-ts.umich.edu
      ControlMaster auto
      ControlPath ~/.ssh/cm-%C
      ControlPersist 8h
  ```

  then authenticate once interactively (`ssh greatlakes.arc-ts.umich.edu`) and
  leave that session open. Monitoring then costs no prompts at all; the
  submit/setup scripts still prompt once per invocation.

  `remote_monitor.sh --interval 600` also cuts the polling rate if you would
  rather not use multiplexing at all.
- The **GitHub CLI** (`gh`) installed on the cluster and logged in, which is how
  the scripts authenticate to GitHub (see 1b.1)
- **Anaconda already installed** in your cluster home directory (the scripts create
  the environment, but will not install conda itself)
- A shared filesystem where you have space for the repo, data, and outputs

The `scripts/remote/` scripts below only need `ssh` and `rsync`, so run them from
your normal shell — no conda environment required.

You submit jobs from your laptop — the scripts SSH in, write a job script, and
call `sbatch`. You never need to log in manually.

**1b.1. Authenticate to GitHub on the cluster.** The repo is private, so git on
the cluster needs credentials. Rather than storing a personal access token in a
config file, log in once with the GitHub CLI on the cluster and let git borrow
those credentials. SSH in and run:

```bash
gh auth login
```

Choose **GitHub.com → HTTPS → Login with a web browser**. `gh` prints a one-time
code; open <https://github.com/login/device> on your laptop, enter the code, and
approve. The token is stored in `~/.config/gh/hosts.yml` on the cluster with
owner-only permissions, and never appears in this repo or in a git remote URL.

Then, from your laptop:

```bash
bash scripts/remote/remote_check_auth.sh
```

That confirms `gh` is installed and logged in, runs `gh auth setup-git` so plain
`git clone` / `fetch` / `pull` on the cluster authenticate through `gh`, and
scrubs any token left in the clone URL by an earlier version of these scripts.

If `gh` is installed somewhere that is not on `PATH` for non-interactive SSH
sessions, set `GH_BIN` to its absolute path in `config/remote.general.conf`.

**1b.2. Fill in the two config files.** Both are gitignored —
`remote.general.conf` holds your server details and repo URL,
`remote.hpc.conf` holds the SLURM resource settings:

```bash
cp config/remote.general.conf.template config/remote.general.conf
cp config/remote.hpc.conf.template     config/remote.hpc.conf
```

**1b.3. Clone the repo on the cluster:**

```bash
bash scripts/remote/remote_setup.sh
```

**1b.4. Create the environment on the cluster:**

```bash
bash scripts/remote/remote_check_conda.sh
```

If the environment is missing it offers to create it from `environment-hpc.yml`,
`pip install -e .`, and run the tests. If it already exists, it just reports that.

The build runs on a **compute node** (via `srun`), not the login node — conda's
solver routinely exceeds login-node memory limits and gets killed part way
through (`Solving environment: | Killed`). Resources for the build come from the
`SLURM_SETUP_*` settings in `remote.hpc.conf`.

On clusters that require a SLURM account (UM Great Lakes does; Longleaf does
not), set `SLURM_ACCOUNT` in `remote.hpc.conf` before running this — `sbatch`
and `srun` are rejected without it. `my_accounts` on the cluster lists yours.

---

## 2. Preprocessing

Runs **on the cluster**, driven from your laptop. Turns the raw CSVs into
per-participant task files that every experiment reads.

The pipeline itself is repo-relative and needs only R (`dplyr`, `readr`,
`stringr`, `tidyr`, `yaml`) plus pandas/numpy, all of which are in
`environment-hpc.yml` — so it runs on the cluster unmodified, and the
participant-level data never has to leave it.

**Input** — four source CSVs, declared in `config/data_config.yml` under `files:`.
None of them ships with the repository (see Data availability above).

```yaml
files:
  am_data:               data/ema/source/am_bing.csv                # AM surveys
  pm_data:               data/ema/source/pm_bing.csv                # PM surveys
  sensor_data:           data/sensor/source/all_sensor_features_deidentified_cleaned_rapids.csv
  demographics_raw_data: data/demographics/source/CHEEARSBaseline_59var.csv
```

| File | One row per | What the pipeline needs from it |
| --- | --- | --- |
| `am_bing.csv` | participant and morning survey | `pid`, `Date/Time`, and the morning items: the previous night's drinking (any drinking, number of drinks, drinking start time), sleep, and affect. All three outcomes are derived from these reports. |
| `pm_bing.csv` | participant and evening survey | `pid`, `Date/Time`, and the evening items, including the drinking-intention and drinking-likelihood items. |
| `all_sensor_features_deidentified_cleaned_rapids.csv` | participant and hour | `pid`, `local_segment` (the RAPIDS hourly segment label, e.g. `hourly#2021-10-26 09:00:00,2021-10-26 09:59:59`), and the RAPIDS feature columns named under `feature_groups` in the config. |
| `CHEEARSBaseline_59var.csv` | participant | `pid` and the baseline columns named under `feature_groups: demographics` in the config. Of these, the reported analyses use only `sex` (it sets the binge threshold); the feature sets include no demographic predictors. |

The exact column names the pipeline reads are the ones listed under
`feature_groups` and `columns` in `config/data_config.yml`; the loaders stop
with an error naming any column that is missing. Known corrections to
participant IDs in the survey files are recorded in
`config/data_corrections.yml` and applied to copies, never to the source files.

The source CSVs must already be on the cluster at those paths, relative to the
repo root there. Symlinks into a shared data directory are fine.

**To run:**

```bash
bash scripts/remote/remote_preprocess.sh
```

It checks that the repo, the conda environment, and all four source files are
present, then runs the pipeline on a **compute node** via `srun` — the sensor
join and the per-participant export exceed login-node memory limits. If
processed outputs already exist it asks whether to reset first; `--reset` skips
the prompt. Add `--eda` to render the EDA reports in the same job. Resources
come from the `SLURM_PREPROC_*` settings in `remote.hpc.conf`, overridable with
`--time`, `--mem` and `--cpus`.

### Choosing the outcome

Steps 1-5 of the pipeline are outcome-independent: they build one combined CSV
that already carries every derived outcome column. The outcome enters only at
step 6, which writes the per-participant task files, so switching outcomes
re-runs that step alone:

```bash
# primary outcome (the default): next_AM_drink_TF
bash scripts/remote/remote_preprocess.sh

# binge drinking (NIAAA definition), into its own task directory
bash scripts/remote/remote_preprocess.sh --target next_AM_binge_TF \
    --only-tasks --ppts-dir data/combined/individual_ppts_binge

# number of drinks (count outcome, regression arm)
bash scripts/remote/remote_preprocess.sh --target next_AM_num_drinks \
    --only-tasks --ppts-dir data/combined/individual_ppts_drinks
```

Give every outcome its own `--ppts-dir`. The directory's name is stamped into
each result filename downstream, which is what keeps outcomes from overwriting
each other in `outputs/`. The chosen outcome and its kind (binary / count) are
recorded in each feature set's `meta.json`, so a run's provenance never depends
on remembering the flag.

Before spending compute on a new outcome, check its base rate and how many
participants each design can actually score:

```bash
python3 scripts/preprocessing/describe_outcomes.py   # stdlib-only; fine on a login node
```

To run the pipeline by hand on the cluster instead:

```bash
conda activate alcoholmaml
bash scripts/preprocessing/run_preprocessing.sh
conda deactivate
```




**Output:**

```
data/combined/individual_ppts/
├── outer_fold_groupings_rep<r>.json   # one per repetition    
├── N_OUTER_FOLD_GROUPS.txt      
├── .data_stamp                  # staleness marker
├── all/
│   ├── meta.json                # meta-information
│   ├── ppt_<pid>_x_support.csv  # features, earliest 30% of days
│   ├── ppt_<pid>_y_support.csv  # target: 0/1, or -100 for missing
│   ├── ppt_<pid>_x_query.csv    # features, remaining 70%
│   └── ppt_<pid>_y_query.csv
├── baseline_dow/
├── baseline_dow+numdays/
└── ... one folder per feature set
```

---

## 3. Push data to the cluster

**Not needed when preprocessing runs on the cluster** (§2) — the processed data
is already where the experiments read it. This step is only for the alternative
workflow where you preprocess on your laptop.

Rsyncs `data/combined/individual_ppts/` up. Run from your normal shell:

```bash
bash scripts/remote/remote_push_data.sh
```

⚠️ The rsync uses `--delete`: anything in the remote target that isn't in your local directory is removed.

---

## 4. Experiment: AutoGluon 

The experiments are run with the following script:

```bash
bash scripts/remote/remote_run_autogluon_group.sh 
```

This script takes several arguments. The reported runs used `--presets best_quality` and `--time-limit 36000` (10 hours per fit). That figure is not arbitrary: at 36000 every feature set finished inside its budget, which is what makes the comparison between them a comparison of features rather than of search budget. Do not lower it without re-reading the budget warning below.

⚠️ `--time-limit` means **per fold** for the held-out group arm, so this requires around 5x amount of time. 


### 4.1 Held-out group (repeated CV)

For each fold, every row from the held-out group's participants is the test set.

This arm supports **repeated** k-fold CV. Repetition *r* reassigns participants
to groups with seed `outer_fold_seed + r`, so rep 0 reproduces the original
single-split result exactly. Set the number of repetitions in
`config/expt_config.yml`:

```yaml
n_outer_fold_groups: 5
outer_fold_seed: 42
n_outer_fold_reps: 10
```

and **re-run preprocessing** — the groupings are written at preprocessing time,
one `outer_fold_groupings_rep<r>.json` per repetition:

```bash
bash scripts/remote/remote_preprocess.sh --reset
```

Then submit. `--split-folds` sends one job per (feature set × rep × fold)
rather than per (feature set × rep); short jobs backfill far better on a busy
cluster, at the cost of more of them:

```bash
bash scripts/remote/remote_run_autogluon_group.sh \
    --reps 10 --split-folds \
    --time-limit 36000 \
    --presets best_quality
```

To sweep a different outcome, point the submit script at that outcome's task
directory and give the results their own output subdirectory. The
single-repetition binge run, for example:

```bash
bash scripts/remote/remote_run_autogluon_group.sh \
    --ppts-dirs data/combined/individual_ppts_binge \
    --output-subdir autogluon_holdout_group_binge \
    --reps 1 --split-folds \
    --time-limit 36000 --presets best_quality
```

The same two flags exist on `remote_run_autogluon_time.sh`. Nothing else
changes: the scripts discover the feature sets inside the given `--ppts-dirs`,
and the regression arm engages automatically: `problem_type` and AutoGluon's
eval metric follow the outcome kind recorded in `meta.json`, and the
per-participant metrics switch to the signed correlation, within-person R²,
Spearman and RMSE (see `src/alcoholmaml/utils/metrics.py` for definitions and the
`r2_oos` vs `r2_corr` distinction).

The headline count metric is `pearson`, the signed correlation between
predictions and held-out observations, NOT `r2_corr`. Squaring bounds the
metric at [0, 1], so a participant whose predictions run backwards scores the
same as one the model tracked equally well forwards, and averaging over
participants then reports failures as performance. Both are written to every
output; `r2_corr` is kept for continuity with earlier runs.

**Before a full sweep, check whether the time budget is binding.** Under a
fixed `--time-limit`, a wide feature set fits fewer models than a narrow one, so
an accuracy difference between them is partly a difference in how much search
each could afford. Probe one fold of the narrowest and widest feature sets at
the settings you intend to use:

```bash
bash scripts/remote/remote_check_time_budget.sh        # 18000s, best_quality
```

Then, once fetched:

```bash
python -m scripts.experiments.summarize_time_budget \
    --output-dir outputs/autogluon_holdout_group/<timestamp>
```

It reports models trained and budget consumed per feature set, and says whether
the limit bound and whether it bound unequally.

`aggregate_autogluon_group.py` now runs the same check automatically and warns
when the limit bound, listing the median models trained per feature set. That
is the number to look at: a truncated fit trains fewer models rather than
smaller ones, so a feature set that hit the limit explored less of the search
space than one that did not, and a comparison between them is partly a
comparison of search budget. Wide feature sets hit the limit first, which is
exactly backwards from what you want when the question is whether the wide
sets help. Every fit records this from now
on (`n_models`, `fit_wall_sec` per fold, plus a per-fold leaderboard CSV under
`leaderboards/`), so the same command works on real results too.

**Person-mean centering variants are excluded by default.** Seven of the 17
saved feature sets end in `+centering`; that comparison has been run and showed
no effect, so the submit scripts skip them and run the remaining 10. Pass
`--include-centering` to run all 17, or name one explicitly with
`--features <name>+centering` — an explicit request always wins.

⚠️ **Disk.** Each fit leaves its trained AutoGluon predictor under
`outputs/<subdir>/.../models/`, and they are large. Nothing deletes them, so a
full sweep can fill a quota; clear the model directories once the result
JSONs and prediction CSVs are safely fetched, keeping those two.

⚠️ Job count is `feature_sets × reps × folds` — 10 feature sets × 10 reps × 5
folds is 500 jobs, and the CPU-hour cost is `jobs × time-limit × cores`. Check
the budget before submitting, and use `--rep-start` to submit in batches (e.g.
`--reps 5` then `--reps 5 --rep-start 5`).

The time hold-out arm (§4.2) takes no repetitions: its split is deterministic
(first 70% / last 30% of each participant's days), so repeating it would
reproduce the same result.


### 4.2 Held-out time

Within-person split: the first 70% of each participant's days are pooled into the training set, the last 30% into the test set. No participant is held out.

```bash
bash scripts/remote/remote_run_autogluon_time.sh \
    --time-limit 36000 \
    --presets best_quality
```

---

## 5. Fetch results

Once the jobs are done, pull the results down — one call per output directory:

```bash
bash scripts/remote/remote_fetch.sh -o autogluon_holdout_group
bash scripts/remote/remote_fetch.sh -o autogluon_holdout_time
```

Each lands in a **fresh** `outputs/<subdir>/<timestamp>/`, so nothing is ever
overwritten. Note the timestamp — the report commands need it.

For the repeated group arm, merge the per-rep (and per-fold) JSONs into tidy
CSVs before reporting:

```bash
python -m scripts.experiments.aggregate_autogluon_group \
    --output-dir outputs/autogluon_holdout_group/<timestamp> \
    --expected-reps 10
```

This writes `per_participant.csv`, `per_fold.csv`, `per_rep.csv` and
`summary.csv` into that directory. `per_fold.csv` is the (rep × fold) input for
a corrected resampled t-test or a multilevel model; `per_participant.csv` is the
same one level down, for participants nested in folds nested in reps.
A repetition's score is the mean over participants pooled across its folds; the
summary gives mean, SD and SE **across repetitions**, which is the quantity the
repeated design exists to estimate. Incomplete repetitions are reported and
excluded from the summary, so a failed fold cannot silently bias a mean.

The temporal arm has its own aggregator. Its split is deterministic, so there
is no resampling dimension and no `per_fold.csv`; the SD and SE in its summary
are **between participants** and mean something different:

```bash
python -m scripts.experiments.aggregate_autogluon_time \
    --output-dir outputs/autogluon_holdout_time/<timestamp>
```

**Per-night predictions.** Every fit also writes a `*_predictions.csv` per job
(pid, study day, true label, predicted label, predicted probabilities). These
stay on the cluster by default because of their size; the standard fetch
excludes them. Pull them when an analysis needs them (ROC curves, operating
points, calibration):

```bash
bash scripts/remote/remote_fetch.sh -o autogluon_holdout_group --with-predictions
# or only the prediction CSVs:
bash scripts/remote/remote_fetch_predictions.sh -o autogluon_holdout_group
```

---

## 6. Statistical tests and figures

**Pairwise tests.** Every pairwise feature-set contrast, tested two ways:

```bash
python scripts/experiments/corrected_resampled_ttest.py \
    outputs/autogluon_holdout_group/<timestamp> --metric roc_auc
```

Writes `tests_<metric>.csv` next to the inputs. Test 1 is the corrected
resampled t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004) over the
`n_reps x n_folds` CV splits: repeated-CV splits share training data, so the
naive paired t-test is badly anti-conservative, and the correction inflates the
variance by `1/n + 1/(k-1)`. This is the split-level test the repeated design
exists for, and it needs multiple repetitions to have power: at 1 repetition
it has 5 splits and df 4, which detects almost nothing. Test 2 is a
participant-level paired t-test plus Wilcoxon, averaged over repetitions;
participants are independent, so it needs no correction, and it is the only
test the temporal arm supports (no `per_fold.csv` there, so the corrected
columns are left blank). The script Holm-adjusts within each test family.

**Figures.** The four manuscript figures come from one script that takes both
results directories:

```bash
python scripts/experiments/plot_results.py \
    --group-results-dir outputs/autogluon_holdout_group/<timestamp> \
    --time-results-dir  outputs/autogluon_holdout_time/<timestamp> \
    --metric roc_auc --outcome-label "any drinking"
```

Output lands in `docs/imgs/` (`--out-dir` to change) as PNG and PDF:
`<prefix>_by_feature_set` (distributions by feature set, faceted by holdout
type), `<prefix>_contrast_forest` (paired contrasts with corrected 95%
intervals and % of participants favoring each side),
`<prefix>_sensor_increment` (what adding sensing buys each base set), and
`<prefix>_pair_win_matrix` (share of participants favoring row over column,
one facet per holdout type). Feature-set names are consistent across all four
and each figure carries a key. Significance markers in the held-out-participants
panels use the corrected resampled t-test with Holm adjustment and are
suppressed automatically for single-repetition runs; `--no-corrected-interval`
drops the corrected interval from the forest plot. Run once per outcome with a
distinct `--prefix` (e.g. `--prefix results_binge`) so figures do not collide.

The script checks the feature-set names in the results against the nine it
knows and prints how many it found. `--time-results-dir` is optional:
without it the figures are drawn with the held-out-participants panel only,
which is what to do while the temporal arm of a sweep is still running.

**Feature importance.** For a run made with `--feature-importance` (the
sensing-only set is the one worth running it on, since importance is only
interpretable when the columns are not standing in for each other):

```bash
python scripts/experiments/plot_feature_importance.py \
    --results-dir outputs/autogluon_holdout_group_<tag>_fi/<timestamp> \
    --outcome-label "any drinking" --prefix results
```

Reads the per-fold CSVs from `<results-dir>/feature_importance/`, averages
across folds, and writes `<prefix>_feature_importance.png` / `.pdf` plus a
`feature_importance_summary.csv` next to the inputs. The left panel ranks
individual columns (`--top`, default 25) with the spread across folds; the
right panel sums each sensor domain's columns and splits them by time-of-day
window, which is the level to reason about, since one sensor measured in three
windows is three columns and permutation importance divides credit between
correlated columns. Values are the drop in AUC when that column is shuffled and
can be negative; the zero line is the reference, not the floor.

**Onset sensitivity analysis.** A post-hoc check of whether performance
differs between drinking nights that began after that evening's survey was
submitted and nights that began before it. Nothing is refitted. The rationale
and interpretation are in the supplementary appendix (section S9).

1. On the cluster, classify each night by onset timing and build the night
   index that lets predictions be matched to nights:

   ```bash
   python3 scripts/experiments/classify_drink_onset.py
   python -m scripts.experiments.build_night_index \
       --ppts-dir data/combined/individual_ppts_v2 \
       --out outputs/night_index_v2.csv
   ```

   The second command prints participant and night counts, which must equal
   the sweep's `n_ppts` and `n_rows`.

2. Fetch both files, and the prediction CSVs if you have not already
   (`remote_fetch.sh --with-predictions`, §5):

   ```bash
   bash scripts/remote/remote_fetch_file.sh outputs/drink_onset_classification.csv
   bash scripts/remote/remote_fetch_file.sh outputs/night_index_v2.csv
   ```

   Files written by hand from the repo root land in the repo's own `outputs/`
   on the cluster, which is what `remote_fetch_file.sh` reads by default;
   sweep results live in `${REMOTE_DIR}/outputs/` (`--from-remote-dir`).

3. Score the strata:

   ```bash
   python -m scripts.experiments.onset_sensitivity \
       --predictions-dir outputs/autogluon_holdout_group_v2b/<timestamp> \
       --classification outputs/drink_onset_classification.csv \
       --night-index outputs/night_index_v2.csv \
       --ppts-tag individual_ppts_v2 \
       --within-person \
       --out outputs/autogluon_holdout_group_v2b/<timestamp>/onset_within_person.csv
   ```

   `--within-person` is the mode the paper reports: it scores each stratum
   with the same within-person AUC as the main analysis, on the participants
   who have drinking nights in both strata. Without it, nights are pooled
   across participants.

**What to look at.** `onset_within_person.csv` has one row per feature set and
stratum (`onset_after_pm`, `onset_before_pm`, `unclassifiable`, and an
`all_drinking` reference row); the `_per_participant.csv` beside it holds the
per-person scores. These feed appendix Tables S13 and S14. The script also
prints how many participants it kept and an alignment check (the share of
nights with a reported onset that are labelled drinking nights), which should
be essentially 100%. `auc_sd` is variation between repetitions, not a standard
error for comparing strata.

---

## 6a. Output directory names

The remote `--output-subdir` is the only thing separating one sweep from
another, and result filenames carry the feature set, rep and fold but **not**
the outcome. Two runs written to the same subdir overwrite each other file by
file, so give every sweep its own subdir. The reported results are in:

| subdir | what it holds |
| --- | --- |
| `autogluon_holdout_group_v2b` | primary outcome, participant holdout |
| `autogluon_holdout_group_v2b_fi` | the sensing-only set with `--feature-importance`, rep 0, folds 0-4 |
| `autogluon_holdout_time_v2` | primary outcome, temporal holdout |
| `autogluon_holdout_{group,time}_v2_{binge,drinks}` | secondary outcomes, both designs |

The `_v2` and `_v2b` suffixes, like `individual_ppts_v2` and
`night_index_v2.csv` elsewhere in this guide, are only labels left over from
development. They are kept so that paths match the directories on the cluster;
there is one pipeline and one set of results. Every reported fit used a
36,000-second budget, which can be confirmed from the `time_limit` field of
any result JSON.
