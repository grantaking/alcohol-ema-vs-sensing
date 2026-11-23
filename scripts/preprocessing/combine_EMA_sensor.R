# ──────────────────────────────────────────────────────────────────────────
# TO MANUALLY CHECK:
#   - Hourly local_segment parsing (date + start hour) matches the actual
#     RAPIDS export format.
#   - Time-block assignment and the intentional dropping of hours 22–23.
#   - One-hot encoding of mostcommonactivity happens BEFORE within-block
#     averaging, so a dummy's block mean = fraction of hours with that activity.
#   - Within-block averaging is a uniform mean over present hours (NA only when
#     no hour in the block has data); confirm this scaling is acceptable for
#     count/duration features (block mean-per-hour, not block sum).
#   - Pivoted column names exactly match feature_groups$sensor_* in
#     data_config.yml (the script asserts this).
# ──────────────────────────────────────────────────────────────────────────

library(dplyr)
library(tidyr)
library(readr)
library(stringr)
library(yaml)

cfg          <- yaml::read_yaml("config/data_config.yml")
ema_dir      <- "data/ema/processed"
combined_dir <- "data/combined/all_ppts"
dir.create(combined_dir, recursive = TRUE, showWarnings = FALSE)

# ── Load ────────────────────────────────────────────────────
sensor_df <- read_csv(
  cfg$files$sensor_data,
  guess_max = Inf, show_col_types = FALSE
)
ema_df <- read_csv(
  file.path(ema_dir, "combined_EMA.csv"),
  guess_max = Inf, show_col_types = FALSE
) %>%
  mutate(Date = as.Date(Date))

demo_df <- read_csv(
  cfg$files$demographics_data,
  guess_max = Inf, show_col_types = FALSE
)

# ── (a) Extract Date and start hour from local_segment ──────
# Hourly local_segment format: "hourly#2021-10-26 09:00:00,2021-10-26 09:59:59"
# Extract all YYYY-MM-DD occurrences and verify they are equal per row, then
# take the start hour (first HH:MM:SS) to assign the row to a time block.
all_dates <- str_extract_all(sensor_df$local_segment, "\\d{4}-\\d{2}-\\d{2}")
n_inconsistent <- sum(sapply(all_dates, function(x) length(unique(x)) > 1))
if (n_inconsistent > 0) {
  stop(sprintf("%d rows have inconsistent dates in local_segment", n_inconsistent))
} else {
  cat(sprintf("Date check passed: all %d rows have consistent dates in local_segment\n", nrow(sensor_df)))
}

# Each hourly window must be exactly HH:00:00 -> HH:59:59 on the same hour.
# Extract BOTH times from every row and validate them, rather than trusting that
# the first time is a clean top-of-the-hour value.
all_times <- str_extract_all(sensor_df$local_segment, "\\d{2}:\\d{2}:\\d{2}")

# Each row should contain exactly two times (the window start and the window end).
n_times <- sapply(all_times, function(x) length(x))
if (any(n_times != 2)) {
  stop(sprintf("%d rows do not have exactly 2 times in local_segment", sum(n_times != 2)))
}

# Pull the first time (window start) and the second time (window end) from each row.
start_time <- sapply(all_times, function(x) x[1])
end_time   <- sapply(all_times, function(x) x[2])

# The start time must look like HH:00:00 and the end time like HH:59:59.
bad_start <- !grepl("^\\d{2}:00:00$", start_time)
if (any(bad_start)) {
  stop(sprintf("%d rows have a start time that is not HH:00:00 (e.g. '%s')",
               sum(bad_start), start_time[which(bad_start)[1]]))
}
bad_end <- !grepl("^\\d{2}:59:59$", end_time)
if (any(bad_end)) {
  stop(sprintf("%d rows have an end time that is not HH:59:59 (e.g. '%s')",
               sum(bad_end), end_time[which(bad_end)[1]]))
}

# The start hour and end hour must match (the window stays within a single hour).
start_hour <- as.integer(substr(start_time, 1, 2))
end_hour   <- as.integer(substr(end_time,   1, 2))
if (any(start_hour != end_hour)) {
  stop(sprintf("%d rows have mismatched start/end hours in local_segment",
               sum(start_hour != end_hour)))
}

cat(sprintf("Time check passed: all %d rows are HH:00:00-HH:59:59 within a single hour\n",
            nrow(sensor_df)))

sensor_df <- sensor_df %>%
  mutate(Date = as.Date(sapply(all_dates, function(x) x[[1]])),
         hour = start_hour)

# ── (a2) Assign each hourly row to a time block ─────────────
# sensor_time_blocks are half-open [start, end) ranges: an hour h belongs to a
# block iff start <= h < end. Hours not covered by any block (e.g. 22–23) stay
# NA and are dropped below.
blocks          <- cfg$sensor_time_blocks
sensor_df$block <- NA_character_
for (bname in names(blocks)) {
  rng <- blocks[[bname]]
  sensor_df$block[sensor_df$hour >= rng[1] & sensor_df$hour < rng[2]] <- bname
}

n_total   <- nrow(sensor_df)
sensor_df <- sensor_df %>% filter(!is.na(block))
cat(sprintf("Time-block assignment: kept %d / %d hourly rows (%d dropped, hours outside any block)\n",
            nrow(sensor_df), n_total, n_total - nrow(sensor_df)))

# Keep only the raw columns we aggregate (plus keys); drop everything else.
cols_to_use  <- unlist(cfg$sensor_columns_to_use)
missing_cols <- setdiff(cols_to_use, names(sensor_df))
if (length(missing_cols) > 0)
  stop(sprintf("sensor_columns_to_use not found in sensor CSV:\n  %s",
               paste(missing_cols, collapse = "\n  ")))
sensor_df <- sensor_df %>% select(pid, Date, block, all_of(cols_to_use))

# ── (b) Categorical columns: one-hot encode BEFORE averaging ─
# Per RAPIDS docs, the only categorical in this sensor set is:
#   phone_activity_recognition_rapids_mostcommonactivity
# Counts like countuniqueactivities and numberofsignificantplaces are
# genuinely numeric and are NOT one-hot encoded.
# Map Android integer activity codes to iOS/unified label names per RAPIDS docs.
# Codes: 0=automotive, 1=cycling, 2=on_foot, 3=stationary, 4=unknown,
#        5=tilting (Android-only), 7=walking, 8=running
# Encoding happens here, on the per-hour rows, so the block mean of each dummy
# is the fraction of hours in the block whose most-common-activity was that level.
ACTIVITY_CODES <- c("0" = "automotive", "1" = "cycling",  "2" = "on_foot",
                    "3" = "stationary", "4" = "unknown",  "5" = "tilting",
                    "7" = "walking",    "8" = "running")

# CAT_COLS maps each categorical column to its fixed vocabulary for one-hot encoding.
# Vocabularies are defined explicitly so output columns are stable across datasets.
CAT_COLS <- list(
  phone_activity_recognition_rapids_mostcommonactivity = sort(unique(unname(ACTIVITY_CODES)))
)

sensor_df <- sensor_df %>%
  mutate(phone_activity_recognition_rapids_mostcommonactivity =
           ACTIVITY_CODES[as.character(phone_activity_recognition_rapids_mostcommonactivity)])

cat("=== Categorical columns ===\n")
for (col in names(CAT_COLS)) {
  vals <- sort(unique(na.omit(sensor_df[[col]])))
  unknown_vals <- setdiff(vals, CAT_COLS[[col]])
  if (length(unknown_vals) > 0)
    warning(sprintf("%s: observed values not in fixed vocabulary: %s",
                    col, paste(unknown_vals, collapse = ", ")))
  cat(sprintf("  %s\n    %d unique: %s\n", col, length(vals), paste(vals, collapse = ", ")))
}

# One-hot encode using fixed vocabularies from CAT_COLS. NA rows remain NA across all dummies.
for (col in names(CAT_COLS)) {
  for (lvl in CAT_COLS[[col]]) {
    sensor_df[[paste0(col, "_", lvl)]] <- ifelse(
      is.na(sensor_df[[col]]), NA_integer_, as.integer(sensor_df[[col]] == lvl)
    )
  }
  sensor_df[[col]] <- NULL
}

# ── (c) Average within (pid, Date, block) ───────────────────
# Uniform mean over the hours present in the block. A column is NA only when no
# hour in the block has data; partial coverage averages over the present hours.
mean_or_na   <- function(x) if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)
feature_cols <- setdiff(names(sensor_df), c("pid", "Date", "block"))
sensor_agg <- sensor_df %>%
  group_by(pid, Date, block) %>%
  summarise(across(all_of(feature_cols), mean_or_na), .groups = "drop")

# ── (d) Pivot wide: one column per (feature, block) ─────────
sensor_wide <- sensor_agg %>%
  pivot_wider(
    id_cols     = c(pid, Date),
    names_from  = block,
    values_from = all_of(feature_cols),
    names_glue  = "{.value}_{block}"
  )

# Assert produced columns exactly match the union of sensor_* feature groups.
sensor_groups <- grep("^sensor_", names(cfg$feature_groups), value = TRUE)
expected_cols <- unlist(lapply(sensor_groups, function(g) unlist(cfg$feature_groups[[g]])),
                        use.names = FALSE)
produced_cols       <- setdiff(names(sensor_wide), c("pid", "Date"))
missing_from_output <- setdiff(expected_cols, produced_cols)
extra_in_output     <- setdiff(produced_cols, expected_cols)
if (length(missing_from_output) > 0 || length(extra_in_output) > 0)
  stop(sprintf(paste0(
    "Aggregated sensor columns do not match feature_groups$sensor_* in data_config.yml.\n",
    "  Missing from output (%d): %s\n",
    "  Unexpected in output (%d): %s"),
    length(missing_from_output), paste(missing_from_output, collapse = ", "),
    length(extra_in_output),     paste(extra_in_output,     collapse = ", ")))
cat(sprintf("Sensor aggregation: %d (pid,Date) rows x %d feature columns across %d blocks\n",
            nrow(sensor_wide), length(produced_cols), length(blocks)))

# ── (d2) Loud warning on ANY NAs in the aggregated sensor table ─
# These are genuine sensor-internal gaps (a block with no hourly data), distinct
# from the NAs that the later left-join introduces for EMA days with no sensor data.
na_counts <- sapply(sensor_wide[produced_cols], function(x) sum(is.na(x)))
total_na  <- sum(na_counts)
if (total_na > 0) {
  n_cells      <- nrow(sensor_wide) * length(produced_cols)
  rows_with_na <- sum(apply(sensor_wide[produced_cols], 1, anyNA))
  top          <- sort(na_counts[na_counts > 0], decreasing = TRUE)
  bar          <- strrep("!", 70)
  warning(sprintf(
    "\n%s\n!!! NA VALUES IN AGGREGATED SENSOR TABLE !!!\n%s\n%d NA cells of %d (%.2f%%); %d of %d (pid,Date) rows affected.\nTop columns by NA count:\n%s\n%s",
    bar, bar, total_na, n_cells, 100 * total_na / n_cells,
    rows_with_na, nrow(sensor_wide),
    paste(sprintf("  %-65s %d", names(top), top), collapse = "\n"), bar),
    call. = FALSE)
}

# ── (e) Harmonise PID format ────────────────────────────────
# Sensor uses "p3", EMA uses "p003". Strip leading zeros from EMA PIDs.
ema_df <- ema_df %>%
  mutate(PID = paste0("p", as.integer(str_extract(PID, "\\d+"))))

# Sanity check: PIDs present in sensor but not EMA, and vice versa
pids_sensor <- unique(sensor_wide$pid)
pids_ema    <- unique(ema_df$PID)
only_sensor <- setdiff(pids_sensor, pids_ema)
only_ema    <- setdiff(pids_ema, pids_sensor)
if (length(only_sensor) > 0)
  warning(sprintf("PIDs in sensor but not EMA: %s", paste(only_sensor, collapse = ", ")))
if (length(only_ema) > 0)
  warning(sprintf("PIDs in EMA but not sensor: %s", paste(only_ema, collapse = ", ")))

# ── (f) Join EMA and sensor ─────────────────────────────────
# Left join on EMA: keeps all EMA rows (which carry the prediction target),
# adds wide sensor features where available.
combined_df <- ema_df %>%
  left_join(sensor_wide, by = c("PID" = "pid", "Date" = "Date"))

# ── (g) Join demographics ────────────────────────────────────
# Demographics are time-invariant (one row per participant). Broadcast to
# every daily row by joining on PID. Drop non-feature columns (row index,
# participant_id, demographics_timestamp) and harmonise PID format to "pN".
demo_feature_cols <- cfg$feature_groups$demographics
demo_df <- demo_df %>%
  mutate(PID = paste0("p", pid)) %>%
  select(PID, all_of(demo_feature_cols))

pids_demo     <- unique(demo_df$PID)
pids_combined <- unique(combined_df$PID)
only_demo     <- setdiff(pids_demo, pids_combined)
only_combined <- setdiff(pids_combined, pids_demo)
if (length(only_demo) > 0)
  warning(sprintf("PIDs in demographics but not combined: %s", paste(only_demo, collapse = ", ")))
if (length(only_combined) > 0)
  warning(sprintf("PIDs in combined but not demographics: %s", paste(only_combined, collapse = ", ")))

combined_df <- combined_df %>%
  left_join(demo_df, by = "PID")

# ── (h) Derive the NIAAA binge outcome ─────────────────────────
# Centers for Disease Control definition: a binge episode is >= 4 drinks for
# women and >= 5 for men on a single occasion. This replaces the sex-agnostic
# ">= 4.5" shortcut sketched in the defunct CHEEARS_data_cleaning.py, which was
# left undefined there pending the gender data that is now joined above.
#
# Built from next_AM_num_drinks, which combine_EMA.R has already lead()-shifted,
# so no further shifting is applied here. A night with no drinking has a count of
# zero and is therefore not a binge; a missing count stays missing.
#
# The thresholds and the integer codes of `sex` come from data_config.yml, and
# this block STOPS if the codes observed in the data are not exactly the ones
# declared there. Silently mapping an unexpected code to NA would quietly delete
# participants from the outcome.
binge_cfg <- cfg$binge_definition
if (is.null(binge_cfg)) {
  stop("combine_EMA_sensor.R: config/data_config.yml has no binge_definition block.")
}
sex_col <- binge_cfg$sex_column
if (!sex_col %in% names(combined_df)) {
  stop(sprintf("combine_EMA_sensor.R: sex column '%s' not in the joined frame.", sex_col))
}

threshold_codes <- vapply(binge_cfg$thresholds, function(t) as.numeric(t$code),   numeric(1))
threshold_mins  <- vapply(binge_cfg$thresholds, function(t) as.numeric(t$min_drinks), numeric(1))
threshold_labs  <- vapply(binge_cfg$thresholds, function(t) as.character(t$label), character(1))

if (is.null(binge_cfg$fallback)) {
  stop("combine_EMA_sensor.R: binge_definition has no `fallback` block; it is required so that unlisted or missing sex codes get an explicit threshold rather than silently becoming NA.")
}
fallback_min <- as.numeric(binge_cfg$fallback$min_drinks)

# A declared code that never appears means the config describes a different
# coding than the data uses, which would assign the wrong threshold to a whole
# sex without any visible symptom. Stop on that. Codes that appear but are NOT
# declared, and rows with no sex at all, take the fallback with a warning.
observed_codes <- sort(unique(na.omit(combined_df[[sex_col]])))
undeclared_in_data <- setdiff(threshold_codes, observed_codes)
if (length(undeclared_in_data) > 0) {
  stop(sprintf(
    paste0("combine_EMA_sensor.R: binge_definition declares `%s` code(s) %s, which do not occur in the data ",
           "(observed: %s). The config likely describes a different coding; correct it before running."),
    sex_col, paste(undeclared_in_data, collapse = ", "), paste(observed_codes, collapse = ", ")))
}

min_drinks_for_row <- threshold_mins[match(combined_df[[sex_col]], threshold_codes)]
n_fallback <- sum(is.na(min_drinks_for_row))
if (n_fallback > 0) {
  extra_codes <- setdiff(observed_codes, threshold_codes)
  warning(sprintf(
    "combine_EMA_sensor.R: %d row(s) took the binge fallback threshold of %g drinks (%s). Unlisted `%s` code(s): %s; rows with missing `%s`: %d.",
    n_fallback, fallback_min, binge_cfg$fallback$label, sex_col,
    if (length(extra_codes) > 0) paste(extra_codes, collapse = ", ") else "none",
    sex_col, sum(is.na(combined_df[[sex_col]]))))
  min_drinks_for_row[is.na(min_drinks_for_row)] <- fallback_min
}
# min_drinks_for_row now has no NAs (the fallback filled them), so the outcome
# is missing only where the drink count itself is missing.
combined_df <- combined_df %>%
  mutate(next_AM_binge_TF = ifelse(is.na(next_AM_num_drinks),
                                   NA,
                                   as.integer(next_AM_num_drinks >= min_drinks_for_row)))

for (i in seq_along(threshold_codes)) {
  rows <- which(combined_df[[sex_col]] == threshold_codes[i])
  cat(sprintf("  binge threshold: %s (code %g) >= %g drinks — %d participant-days, %.1f%% binge\n",
              threshold_labs[i], threshold_codes[i], threshold_mins[i], length(rows),
              100 * mean(combined_df$next_AM_binge_TF[rows], na.rm = TRUE)))
}
cat(sprintf("  next_AM_binge_TF: %d non-missing, %.1f%% binge overall\n",
            sum(!is.na(combined_df$next_AM_binge_TF)),
            100 * mean(combined_df$next_AM_binge_TF, na.rm = TRUE)))
cat(sprintf("  participants with no `%s`: %d\n",
            sex_col, length(unique(combined_df$PID[is.na(combined_df[[sex_col]])]))))

# ── Convert logical columns to integer (0/1) ────────────────
# R writes logical as TRUE/FALSE in CSV; convert to 0/1 so downstream
# tools (Python/pandas) always see clean numeric values.
combined_df <- combined_df %>%
  mutate(across(where(is.logical), as.integer))

# ── Output ──────────────────────────────────────────────────
write_csv(combined_df, file.path(combined_dir, "combined_EMA_sensor_blocked.csv"))

cat(sprintf("\nCombined data written to %s\n", file.path(combined_dir, "combined_EMA_sensor_blocked.csv")))
cat(sprintf("Shape: %d rows x %d cols\n", nrow(combined_df), ncol(combined_df)))
