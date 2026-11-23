library(dplyr)
library(tidyr)
library(readr)
library(yaml)

processed_dir <- "data/ema/processed"

cfg <- read_yaml("config/data_config.yml")

# ── Load ───────────────────────────────────────────────────
# Date/Time is auto-parsed as dttm by readr; as.Date() strips the time part.
# pid renamed to PID to match the rest of the pipeline. User dropped (not a feature).
am_df <- read_csv(cfg$files$am_data_corrected, guess_max = Inf) %>%
  rename(PID = pid, Date = `Date/Time`) %>%
  mutate(Date = as.Date(Date)) %>%
  select(-User)
pm_df <- read_csv(cfg$files$pm_data_corrected, guess_max = Inf) %>%
  rename(PID = pid, Date = `Date/Time`) %>%
  mutate(Date = as.Date(Date)) %>%
  select(-User)

# ── One-hot encode PM categorical columns ──────────────────
# substance is a string categorical; encode before adding _pm suffix so that
# the resulting columns follow the same <name>_<level>_pm naming convention.
# substance is expected to be binary (Yes/No); encode as a single dummy (1 = Yes, 0 = No).
substance_levels <- sort(unique(na.omit(pm_df$substance)))
cat(sprintf("substance levels: %s\n", paste(substance_levels, collapse = ", ")))
if (!setequal(substance_levels, c("No", "Yes"))) {
  stop(sprintf("substance column is not binary Yes/No; got: %s", paste(substance_levels, collapse = ", ")))
}
pm_df <- pm_df %>%
  mutate(substance_Yes = ifelse(is.na(substance), NA_integer_, as.integer(substance == "Yes"))) %>%
  select(-substance)

# ── Add survey suffixes to all non-key columns ─────────────
# Rename before joining so every column is explicitly labelled
# _am or _pm, regardless of whether it appears in both surveys.
am_df <- am_df %>% rename_with(~ paste0(., "_am"), .cols = -c(PID, Date))
pm_df <- pm_df %>% rename_with(~ paste0(., "_pm"), .cols = -c(PID, Date))

# ── Combine AM and PM ──────────────────────────────────────
# Full join to keep all days, regardless of whether both surveys were completed
combined_df <- full_join(am_df, pm_df, by = c("PID", "Date"))

# ── Fill in missing dates per PID ──────────────────────────
# Build a full date spine for each PID using their own min/max,
# then left-join the survey data onto it. Guarantees per-PID ranges
# and avoids any ambiguity with complete() and grouped tibbles.
date_spine <- combined_df %>%
  group_by(PID) %>%
  reframe(Date = seq.Date(min(Date), max(Date), by = "day"))

combined_df <- date_spine %>%
  left_join(combined_df, by = c("PID", "Date"))

# NOTE: hms conversion + time sanity check removed — new data has no hms-typed columns.
# Sleep-related time variables (time_inbed, time_fallasleep, etc.) from the old CHEEARS
# data may have been dropped in the new UMich preprocessing.

# ── Backshift drinking outcomes by one day ─────────────────
# The AM survey on day X reports drinking from night X-1, so lead() by one day
# turns each morning report into an outcome for the night it describes, aligned
# with the predictors available before that night.
#
#   next_AM_drink_TF    binary  any drinking on night t
#   next_AM_num_drinks  count   drinks on night t; 0 on nights with no drinking,
#                               so the distribution is zero-inflated
#
# next_AM_binge_TF is NOT derived here. The NIAAA thresholds depend on sex, which
# is only joined into the frame in combine_EMA_sensor.R, so the binge outcome is
# built there instead.
#
# The source columns stay in the frame and remain predictors: num_drinks_am on
# day t refers to night t-1, so it is a legitimate autoregressive feature for
# night t, exactly as prevnight_drink_TF_am already is.
outcome_sources <- c("prevnight_drink_TF_am", "num_drinks_am")
missing_sources <- setdiff(outcome_sources, names(combined_df))
if (length(missing_sources) > 0) {
  stop(sprintf(
    "combine_EMA.R: outcome source column(s) absent from the AM survey: %s\nPresent AM columns matching 'drink': %s",
    paste(missing_sources, collapse = ", "),
    paste(grep("drink", names(combined_df), value = TRUE, ignore.case = TRUE), collapse = ", ")))
}

combined_df <- combined_df %>%
  arrange(PID, Date) %>%
  group_by(PID) %>%
  mutate(
    next_AM_drink_TF   = lead(prevnight_drink_TF_am, 1),
    next_AM_num_drinks = lead(num_drinks_am, 1)
  ) %>%
  ungroup()

# Sanity check: a night recorded as "no drinking" must carry a count of zero,
# and a night with a positive count must not be recorded as "no drinking".
contradictions <- combined_df %>%
  filter(!is.na(next_AM_drink_TF), !is.na(next_AM_num_drinks)) %>%
  filter((next_AM_drink_TF %in% c(0, FALSE) & next_AM_num_drinks > 0) |
         (next_AM_drink_TF %in% c(1, TRUE)  & next_AM_num_drinks == 0)) %>%
  nrow()
if (contradictions > 0) {
  warning(sprintf(
    "combine_EMA.R: %d row(s) where next_AM_drink_TF and next_AM_num_drinks disagree. Inspect before modelling.",
    contradictions))
}
cat(sprintf("Outcomes: next_AM_drink_TF (%d non-missing), next_AM_num_drinks (%d non-missing, %.1f%% zero)\n",
            sum(!is.na(combined_df$next_AM_drink_TF)),
            sum(!is.na(combined_df$next_AM_num_drinks)),
            100 * mean(combined_df$next_AM_num_drinks == 0, na.rm = TRUE)))

# ── Output ─────────────────────────────────────────────────
write_csv(combined_df, file.path(processed_dir, "combined_EMA.csv"))

cat(sprintf("Combined data written to %s\n", file.path(processed_dir, "combined_EMA.csv")))
cat(sprintf("Shape: %d rows x %d cols\n", nrow(combined_df), ncol(combined_df)))
