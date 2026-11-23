# TO MANUALLY CHECK
#   - One-hot column names match what data_config.yml demographics feature group expects
#   - Integer levels in demographics_recoding.one_hot cover all observed values in the data
#   - Output row count matches input row count
#
# One-hot encode unordered categorical demographics columns per data_config.yml,
# writing the processed file to cfg$files$demographics_data.
# All other columns are passed through unchanged.
# Run before combine_EMA_sensor.R.

library(dplyr)
library(readr)
library(yaml)

cfg <- yaml::read_yaml("config/data_config.yml")

raw_path  <- cfg$files$demographics_raw_data
out_path  <- cfg$files$demographics_data
one_hot   <- cfg$demographics_recoding$one_hot

df <- read_csv(raw_path, show_col_types = FALSE, guess_max = Inf)
cat(sprintf("==> Read %d rows x %d cols from %s\n", nrow(df), ncol(df), raw_path))

for (col in names(one_hot)) {
  if (!col %in% names(df)) {
    warning(sprintf("Column '%s' not found in demographics data — skipping.", col))
    next
  }
  # one_hot[[col]] is a named list: integer code -> label string
  mapping  <- one_hot[[col]]
  codes    <- as.integer(names(mapping))
  labels   <- unlist(unname(mapping))
  observed <- sort(unique(na.omit(df[[col]])))
  unknown  <- setdiff(observed, codes)
  if (length(unknown) > 0)
    warning(sprintf("%s: observed values not in config vocabulary: %s",
                    col, paste(unknown, collapse = ", ")))
  for (i in seq_along(codes)) {
    df[[paste0(col, "_", labels[i])]] <- ifelse(
      is.na(df[[col]]), NA_integer_, as.integer(df[[col]] == codes[i])
    )
  }
  df[[col]] <- NULL
  cat(sprintf("  one-hot encoded '%s' -> %d dummy columns\n", col, length(codes)))
}

dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
write_csv(df, out_path)
cat(sprintf("==> Written %d rows x %d cols to %s\n", nrow(df), ncol(df), out_path))
