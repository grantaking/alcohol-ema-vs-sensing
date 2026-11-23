library(readr)
library(yaml)

cfg  <- yaml::read_yaml("config/data_config.yml")
corr <- yaml::read_yaml("config/data_corrections.yml")

pid_map <- corr$pid_remappings  # named list: wrong_pid -> correct_pid

apply_pid_corrections <- function(path_in, path_out) {
  df <- read_csv(path_in, guess_max = Inf, show_col_types = FALSE)

  n_fixed <- 0
  for (wrong_pid in names(pid_map)) {
    correct_pid <- pid_map[[wrong_pid]]
    mask <- !is.na(df$pid) & df$pid == wrong_pid
    df$pid[mask] <- correct_pid
    n_fixed <- n_fixed + sum(mask)
  }

  write_csv(df, path_out)
  cat(sprintf("  %s -> %s  (%d rows remapped)\n",
              basename(path_in), basename(path_out), n_fixed))
}

cat("==> Applying PID corrections...\n")
apply_pid_corrections(cfg$files$am_data, cfg$files$am_data_corrected)
apply_pid_corrections(cfg$files$pm_data, cfg$files$pm_data_corrected)
cat("==> Done.\n")
