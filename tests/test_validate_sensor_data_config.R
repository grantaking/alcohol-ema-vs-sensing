# Run with: Rscript -e "testthat::test_file('tests/test_validate_sensor_data_config.R')"
library(testthat)

.sourced_for_testing <- TRUE
# test_file() sets the working directory to this file's folder (tests/), but the
# script may also be sourced from the repo root; resolve either way.
.script <- "scripts/preprocessing/validate_sensor_data_config.R"
if (!file.exists(.script)) .script <- file.path("..", .script)
# local = TRUE so the .sourced_for_testing flag (set above, in this env) is
# visible to the script's auto-run guard; otherwise source() runs it in globalenv.
source(.script, local = TRUE)

# ── Helpers ──────────────────────────────────────────────────

make_cfg <- function(blocks       = list(midnight_to_7am      = c(0,  7),
                                         morning_7am_to_1pm   = c(7,  13),
                                         afternoon_1pm_to_10pm = c(13, 22)),
                     cols_to_use  = list("col_a", "col_b"),
                     feature_groups = NULL) {
  if (is.null(feature_groups)) {
    feature_groups <- list(
      sensor_midnight_to_7am       = list("col_a_midnight_to_7am",
                                          "col_b_midnight_to_7am"),
      sensor_morning_7am_to_1pm    = list("col_a_morning_7am_to_1pm",
                                          "col_b_morning_7am_to_1pm"),
      sensor_afternoon_1pm_to_10pm = list("col_a_afternoon_1pm_to_10pm",
                                          "col_b_afternoon_1pm_to_10pm")
    )
  }
  list(
    sensor_time_blocks    = blocks,
    sensor_columns_to_use = cols_to_use,
    feature_groups        = feature_groups
  )
}

# ── 1. Valid config ───────────────────────────────────────────

test_that("valid config passes without error", {
  expect_no_error(validate_sensor_data_config(make_cfg()))
  expect_true(validate_sensor_data_config(make_cfg()))
})

# ── 2. sensor_time_blocks ─────────────────────────────────────

test_that("missing sensor_time_blocks fails", {
  cfg <- make_cfg()
  cfg$sensor_time_blocks <- NULL
  expect_error(validate_sensor_data_config(cfg), "sensor_time_blocks is missing or empty")
})

test_that("empty sensor_time_blocks fails", {
  cfg <- make_cfg(blocks = list())
  expect_error(validate_sensor_data_config(cfg), "sensor_time_blocks is missing or empty")
})

test_that("block with wrong number of values fails", {
  cfg <- make_cfg(blocks = list(midnight_to_7am = c(0, 6, 12)))
  expect_error(validate_sensor_data_config(cfg), "exactly 2 values")
})

test_that("block with non-integer hours fails", {
  cfg <- make_cfg(blocks = list(midnight_to_7am = c(0.5, 6)))
  expect_error(validate_sensor_data_config(cfg), "must be integers")
})

test_that("block with out-of-range hours fails", {
  cfg <- make_cfg(blocks = list(midnight_to_7am = c(0, 25)))
  expect_error(validate_sensor_data_config(cfg), "half-open range requires")
})

test_that("block with start >= end fails", {
  # both bounds individually valid, but start > end (so the range check passes
  # and the start < end check is what fires)
  cfg <- make_cfg(blocks = list(midnight_to_7am = c(8, 5)))
  expect_error(validate_sensor_data_config(cfg), "must be < end")
})

test_that("degenerate block (start == end) fails", {
  cfg <- make_cfg(blocks = list(midnight_to_7am = c(5, 5)))
  expect_error(validate_sensor_data_config(cfg), "must be < end")
})

test_that("overlapping blocks fail", {
  cfg <- make_cfg(blocks = list(
    block_a = c(0,  10),
    block_b = c(8,  20)
  ))
  expect_error(validate_sensor_data_config(cfg), "overlaps")
})

test_that("adjacent (boundary-touching, non-overlapping) blocks pass", {
  # Half-open [0,7) and [7,13) share the boundary 7 but do not overlap.
  cfg <- make_cfg(
    blocks = list(block_a = c(0, 7), block_b = c(7, 13)),
    feature_groups = list(
      sensor_block_a = list("col_a_block_a", "col_b_block_a"),
      sensor_block_b = list("col_a_block_b", "col_b_block_b")
    )
  )
  expect_no_error(validate_sensor_data_config(cfg))
})

# ── 3. sensor_columns_to_use ──────────────────────────────────

test_that("missing sensor_columns_to_use fails", {
  cfg <- make_cfg()
  cfg$sensor_columns_to_use <- NULL
  expect_error(validate_sensor_data_config(cfg), "sensor_columns_to_use is missing or empty")
})

test_that("duplicate sensor_columns_to_use fails", {
  cfg <- make_cfg(cols_to_use = list("col_a", "col_a", "col_b"))
  expect_error(validate_sensor_data_config(cfg), "duplicates")
})

# ── 4. Feature group coverage ─────────────────────────────────

test_that("missing feature group for a time block fails", {
  cfg <- make_cfg()
  cfg$feature_groups$sensor_morning_7am_to_1pm <- NULL
  expect_error(validate_sensor_data_config(cfg), "no matching feature_groups")
})

test_that("feature group with no matching time block fails", {
  cfg <- make_cfg()
  cfg$feature_groups$sensor_orphan_block <- list("col_a_orphan_block")
  expect_error(validate_sensor_data_config(cfg), "no matching key")
})

# ── 5. Column suffixes ────────────────────────────────────────

test_that("column with wrong suffix fails", {
  cfg <- make_cfg()
  cfg$feature_groups$sensor_midnight_to_7am <- list(
    "col_a_midnight_to_7am",
    "col_b_morning_7am_to_1pm"   # wrong suffix
  )
  expect_error(validate_sensor_data_config(cfg), "do not end with")
})

# ── 6. Cross-block duplicates ─────────────────────────────────

test_that("column appearing in two sensor groups fails", {
  cfg <- make_cfg()
  cfg$feature_groups$sensor_morning_7am_to_1pm <- list(
    "col_a_morning_7am_to_1pm",
    "col_a_midnight_to_7am"   # duplicate from another block (also wrong suffix — two errors)
  )
  expect_error(validate_sensor_data_config(cfg))
})

test_that("same column name in two blocks via correct suffixes does not duplicate", {
  # col_a_midnight_to_7am and col_a_morning_7am_to_1pm are different strings — should pass
  expect_no_error(validate_sensor_data_config(make_cfg()))
})
