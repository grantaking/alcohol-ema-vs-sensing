# Participant flow: from enrolled sample to analytic samples

Where participants are excluded between the combined data file and each
analysis, with the code location of every rule. These are the numbers reported
in the manuscript's Methods.

```text
        300 participants  (combined_EMA_sensor_blocked.csv)
                 |
                 v
   +---------------------------------+   no
   | D1: at least 60 observed days?  |-------->  excluded  (51)
   +---------------------------------+
                 | yes
                 v
   +---------------------------------+   no
   | D2: EMA missing on at most      |-------->  excluded  (10)
   |     half of monitoring days?    |
   +---------------------------------+
                 | yes
                 v
   +---------------------------------+   no
   | D3: sensing missing on at most  |-------->  excluded  (15)
   |     half of monitoring days?    |
   +---------------------------------+
                 | yes
                 v
        224 participants pass the missing-data rules
                 |
                 v
   +---------------------------------+   no
   | D4: both outcome classes in the |-------->  excluded  (6)
   |     first 30% AND the remaining |
   |     70% of the record?          |
   +---------------------------------+
                 | yes
                 v
        ===>  218 participants, 18,420 person-nights
              participant holdout (repeated grouped cross-validation)
                 |
                 v
   +---------------------------------+   no
   | Temporal holdout only: do the   |-------->  not scored  (8)
   | held-out later nights contain   |
   | both outcome classes?           |
   +---------------------------------+
                 | yes
                 v
        ===>  210 participants scored under temporal holdout
```

## The rules and where they live

| Rule | Definition | Code |
| --- | --- | --- |
| D1 | Fewer than `min_obs` (60) days with any EMA or sensing value | `load_participant_tasks` in `src/alcoholmaml/utils/ema_loader.py` |
| D2 | More than `max_ema_missing` (0.5) of the days from a participant's first to last day have no EMA value at all | same function |
| D3 | More than `max_sensor_missing` (0.5) of those days have no sensing value at all | same function |
| D4 | The outcome is all one class, or unobserved, within either the first 30% (`support_fraction`) or the remaining 70% of the record | `_both_sets_valid` in `scripts/preprocessing/save_individual_tasks.py` |
| Temporal holdout | The held-out nights are all one class, so a within-person AUC is undefined. The participant is still used for training; only their score is missing | `scripts/experiments/autogluon_holdout_time.py` and its aggregation script |

The thresholds for D1 to D3 are set under `filtering:` in
`config/data_config.yml`, and `support_fraction` in `config/train_config.yml`.
The rules are applied in the order shown, and each count is of participants
not already excluded by an earlier rule.

## Notes

- **D1 to D3 do not depend on the feature set.** Missingness is computed over
  the full set of EMA and sensing columns, so the same 218 participants are
  used for all nine feature sets.
- **Why D4 uses a 30%/70% split.** The rule is inherited from an earlier
  analysis plan that used model-agnostic meta-learning, in which each
  participant's first 30% of days was used for person-specific adaptation and
  the remaining 70% for evaluation, so both parts needed both outcome classes.
  The AutoGluon analyses reported in the paper do not use that split, but the
  rule was left in place. Five of the six participants it excludes had outcome
  variation over their record as a whole.
- **Counts are for the primary outcome.** The secondary outcomes apply D4 to
  their own outcome column and so retain slightly different samples; those
  counts are given in the supplementary appendix.
- **`scripts/preprocessing/trace_participant_dropout.py` predates the current
  feature sets.** It is hard-coded to the earlier preprocessing output and
  result directories and will not reproduce the counts above without
  modification.
