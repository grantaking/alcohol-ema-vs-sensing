library(yaml)

# Validates the sensor-related sections of data_config.yml.
# Time blocks are half-open [start, end) ranges: start in [0,23], end in [1,24],
# start < end. An hour h belongs to a block iff start <= h < end.
# Checks:
#   1. sensor_time_blocks: valid half-open hour ranges, start < end, no overlaps
#   2. sensor_columns_to_use: non-empty, no duplicates
#   3. Feature group coverage: every time block key has a matching sensor_{key} group, and vice versa
#   4. Column suffixes: every column in sensor_{block} ends with _{block}
#   5. No cross-block duplicates: no column appears in more than one sensor feature group
#
# Returns invisible(TRUE) on success; stops with an error message on failure.
validate_sensor_data_config <- function(cfg) {
  errors <- character(0)

  # ── 1. sensor_time_blocks ──────────────────────────────────
  blocks <- cfg$sensor_time_blocks
  if (is.null(blocks) || length(blocks) == 0) {
    errors <- c(errors, "sensor_time_blocks is missing or empty")
  } else {
    for (name in names(blocks)) {
      rng <- blocks[[name]]
      if (length(rng) != 2) {
        errors <- c(errors, sprintf("sensor_time_blocks$%s must have exactly 2 values", name))
      } else if (!is.numeric(rng) || any(rng != as.integer(rng))) {
        errors <- c(errors, sprintf("sensor_time_blocks$%s values must be integers", name))
      } else if (rng[1] < 0 || rng[1] > 23 || rng[2] < 1 || rng[2] > 24) {
        errors <- c(errors, sprintf("sensor_time_blocks$%s half-open range requires start in [0,23], end in [1,24]", name))
      } else if (rng[1] >= rng[2]) {
        errors <- c(errors, sprintf("sensor_time_blocks$%s start (%d) must be < end (%d)", name, rng[1], rng[2]))
      }
    }
    block_names <- names(blocks)
    for (i in seq_along(block_names)) {
      for (j in seq_along(block_names)) {
        if (j <= i) next
        a <- blocks[[block_names[i]]]
        b <- blocks[[block_names[j]]]
        # Half-open [a1,a2) and [b1,b2) overlap iff a1 < b2 AND b1 < a2
        # (strict <, so adjacent blocks like [0,7) and [7,13) do not overlap).
        if (length(a) == 2 && length(b) == 2 && a[1] < b[2] && b[1] < a[2])
          errors <- c(errors, sprintf(
            "sensor_time_blocks$%s [%d-%d] overlaps with $%s [%d-%d]",
            block_names[i], a[1], a[2], block_names[j], b[1], b[2]
          ))
      }
    }
  }

  # ── 2. sensor_columns_to_use ───────────────────────────────
  cols_to_use <- unlist(cfg$sensor_columns_to_use)
  if (is.null(cols_to_use) || length(cols_to_use) == 0) {
    errors <- c(errors, "sensor_columns_to_use is missing or empty")
  } else {
    dupes <- cols_to_use[duplicated(cols_to_use)]
    if (length(dupes) > 0)
      errors <- c(errors, sprintf("sensor_columns_to_use has duplicates: %s",
                                  paste(unique(dupes), collapse = ", ")))
  }

  # ── 3. Feature group coverage ──────────────────────────────
  if (!is.null(blocks)) {
    for (name in names(blocks)) {
      group_key <- paste0("sensor_", name)
      if (is.null(cfg$feature_groups[[group_key]]))
        errors <- c(errors, sprintf(
          "sensor_time_blocks key '%s' has no matching feature_groups$%s", name, group_key
        ))
    }
    sensor_groups <- grep("^sensor_", names(cfg$feature_groups), value = TRUE)
    for (g in sensor_groups) {
      block_name <- sub("^sensor_", "", g)
      if (is.null(blocks[[block_name]]))
        errors <- c(errors, sprintf(
          "feature_groups$%s has no matching key '%s' in sensor_time_blocks", g, block_name
        ))
    }
  }

  # ── 4. Column suffixes ─────────────────────────────────────
  sensor_groups <- grep("^sensor_", names(cfg$feature_groups), value = TRUE)
  for (g in sensor_groups) {
    block_name <- sub("^sensor_", "", g)
    cols       <- unlist(cfg$feature_groups[[g]])
    bad        <- cols[!endsWith(cols, paste0("_", block_name))]
    if (length(bad) > 0)
      errors <- c(errors, sprintf(
        "feature_groups$%s: %d column(s) do not end with '_%s':\n  %s",
        g, length(bad), block_name, paste(bad, collapse = "\n  ")
      ))
  }

  # ── 5. No cross-block duplicates ───────────────────────────
  all_sensor_cols <- unlist(lapply(sensor_groups, function(g) unlist(cfg$feature_groups[[g]])))
  cross_dupes     <- all_sensor_cols[duplicated(all_sensor_cols)]
  if (length(cross_dupes) > 0)
    errors <- c(errors, sprintf(
      "Column(s) appear in more than one sensor feature group: %s",
      paste(unique(cross_dupes), collapse = ", ")
    ))

  # ── Report ─────────────────────────────────────────────────
  if (length(errors) > 0) {
    stop(paste(c("data_config.yml sensor validation failed:", errors), collapse = "\n  "),
         call. = FALSE)
  }
  cat(sprintf(
    "Sensor config validation passed (%d time blocks, %d raw columns, %d sensor feature groups)\n",
    length(blocks), length(cols_to_use), length(sensor_groups)
  ))
  invisible(TRUE)
}

# Run when executed directly (not sourced for testing)
if (!exists(".sourced_for_testing")) {
  cfg <- yaml::read_yaml("config/data_config.yml")
  validate_sensor_data_config(cfg)
}
