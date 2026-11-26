# ==============================================================================
# run_all.R  -  entry point: runs every stage, each in a fresh R process
#
# Explainable xG: Cavus & Biecek (2022) rerun, benchmarked and extended.
#
#   01_build_data.R           downloads, cleans, tags eras, splits once, drift
#                             diagnostics                          (< 1 min)
#   03_calibration.R          our three model families on test.csv: DeLong,
#                             deciles, repeated CV, DALEX            (~20 min)
#   04_oot_drift.R            train 2014-2020, score 2021+: drift, per season,
#                             SHAP drift                             (~10 min)
#   05_paper_as_published.R   the paper's 12 models, the paper's way (~20 min)
#   06_paper_benchmark.R      fair benchmark: the paper's models vs ours on the
#                             same train/test, bootstrap, 2021+      (~90 min)
#   07_aggregated_profiles.R  the novel contribution: cross-fitting,
#                             geometry-consistent profiles, player
#                             assessment                             (~90 min)
#   08_calibration_detail.R   decile gaps with intervals, calibration slope,
#                             gaps by kind of shot                   (~15 min)
#
# 02_model_utils.R, paper_setup.R and 00_console_helpers.R are SOURCED by the
# stages, never run on their own.
#
# Total: about 4 hours on the team laptop. 05, 06 and 07 each peak at 7-8 GB
# of RAM, which is why every stage gets its own R process.
#
# HOW TO RUN
#   From RStudio (open DS340W.Rproj first):   source("run_all.R")
#   From a terminal, in the project folder:   Rscript run_all.R
#   Only some stages:                         Rscript run_all.R 07 08
#   Reuse saved copies of slow blocks:        Rscript run_all.R --use-cache
#
# Every stage computes everything (unless --use-cache) and saves its slow
# blocks to cache/, so afterwards each slow block reloads in seconds when run
# in RStudio. Each stage's console output goes to logs/<stage>_<time>.log; the
# tail of it is printed here when the stage ends.
#
# FIRST RUN ONLY: uncomment the install block below, run it once, then comment
# it back out.
# ==============================================================================


# ---- First run only -----------------------------------------------------------

# install.packages(c("remotes", "dplyr", "readr", "tidyr", "ggplot2", "ranger",
#                    "xgboost", "pROC", "DALEX", "ingredients", "ROSE",
#                    "recipes", "knitr", "lightgbm", "catboost"))
# remotes::install_github("JaseZiv/worldfootballR", upgrade = "never")


# ---- Arguments ----------------------------------------------------------------

ALL_STAGES <- c("01" = "01_build_data.R",
                "03" = "03_calibration.R",
                "04" = "04_oot_drift.R",
                "05" = "05_paper_as_published.R",
                "06" = "06_paper_benchmark.R",
                "07" = "07_aggregated_profiles.R",
                "08" = "08_calibration_detail.R")

# commandArgs() is empty under source() in RStudio, so that runs every stage.
args      <- commandArgs(trailingOnly = TRUE)
use_cache <- "--use-cache" %in% args
picked    <- setdiff(args, "--use-cache")
if (length(picked) == 0) picked <- names(ALL_STAGES)
bad <- setdiff(picked, names(ALL_STAGES))
if (length(bad)) {
  stop("Unknown stage(s): ", paste(bad, collapse = ", "),
       ". Use any of: ", paste(names(ALL_STAGES), collapse = " "))
}
stages <- ALL_STAGES[sort(picked)]


# ---- Dependency check ---------------------------------------------------------

required <- c("dplyr", "readr", "tidyr", "ggplot2", "ranger", "xgboost", "pROC",
              "DALEX", "ingredients", "ROSE", "recipes", "knitr")
optional <- c("lightgbm", "catboost")   # the paper's other two families (05, 06)

league_files <- file.path("data/raw_by_league",
                          c("EPL.csv", "La_liga.csv", "Serie_A.csv",
                            "Bundesliga.csv", "Ligue_1.csv"))
if ("01" %in% names(stages) && !all(file.exists(league_files))) {
  required <- c(required, "worldfootballR")   # only needed to download
}

have <- function(p) requireNamespace(p, quietly = TRUE)
absent <- required[!vapply(required, have, logical(1))]
if (length(absent) > 0) {
  stop("Missing packages: ", paste(absent, collapse = ", "),
       "\nUncomment the install block at the top of run_all.R and run it once.")
}
no_opt <- optional[!vapply(optional, have, logical(1))]
if (length(no_opt) > 0) {
  cat("Note: optional package(s) not installed:", paste(no_opt, collapse = ", "),
      "- 05 and 06 will skip those model families.\n")
}

for (f in c(stages, "00_console_helpers.R", "02_model_utils.R", "paper_setup.R")) {
  if (!file.exists(f)) {
    stop("Cannot find ", f, "\nsetwd() to the folder holding the scripts.")
  }
}


# ---- Run, one fresh R process per stage ---------------------------------------

rscript <- file.path(R.home("bin"),
                     if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
quote_arg <- function(x) {
  shQuote(x, type = if (.Platform$OS.type == "windows") "cmd" else "sh")
}
dir.create("logs", showWarnings = FALSE)

show_tail <- function(log, n) {
  lines <- if (file.exists(log)) readLines(log, warn = FALSE) else character()
  cat(paste0("  | ", utils::tail(lines, n)), sep = "\n")
}

started <- Sys.time()
timings <- data.frame(stage = character(), minutes = numeric(),
                      stringsAsFactors = FALSE)

cat("\nStages:", paste(stages, collapse = ", "),
    if (use_cache) "(reusing saved copies of slow blocks)" else "(computing everything)",
    "\n")

for (s in stages) {
  log <- file.path("logs", sprintf("%s_%s.log", sub("\\.R$", "", s),
                                   format(Sys.time(), "%Y%m%d_%H%M%S")))
  cat("\n##############################################################\n")
  cat("# ", s, "   started ", format(Sys.time(), "%H:%M"), "\n", sep = "")
  cat("#   log: ", log, "\n", sep = "")
  cat("##############################################################\n")
  utils::flush.console()

  target <- if (use_cache) {
    c("-e", quote_arg(sprintf("options(ds340.use_cache = TRUE); source('%s')", s)))
  } else {
    s
  }
  t0 <- Sys.time()
  status <- system2(rscript, c("--no-save", "--no-restore", target),
                    stdout = log, stderr = log)
  mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))

  if (!identical(as.integer(status), 0L)) {
    cat(sprintf("\n%s FAILED after %.1f min (exit status %s). Last 40 lines of %s:\n",
                s, mins, status, log))
    show_tail(log, 40)
    stop(s, " failed. Fix it, then rerun from this stage: Rscript run_all.R ",
         paste(names(stages)[match(s, stages):length(stages)], collapse = " "))
  }

  cat(sprintf("\n%s finished in %.1f min. Last lines of its log:\n", s, mins))
  show_tail(log, 15)
  timings <- rbind(timings, data.frame(stage = s, minutes = round(mins, 1)))
}


# ---- Summary ------------------------------------------------------------------

cat("\n\n==============================================================\n")
cat("All stages finished\n")
cat("==============================================================\n")
print(timings, row.names = FALSE)
cat(sprintf("\nTotal: %.1f minutes\n",
            as.numeric(difftime(Sys.time(), started, units = "mins"))))

cat("\nKey tables for the report:\n")
cat("  results/01_drift_psi.csv                   covariate shift, paper era -> 2021+\n")
cat("  results/03_test_metrics.csv                our three families on test.csv\n")
cat("  results/04_drift_table.csv                 in-time vs out-of-time drift\n")
cat("  results/05_table3_side_by_side.csv         Table III as published vs held out\n")
cat("  results/06_benchmark_test_metrics.csv      the paper's 20 variants + ours, same test\n")
cat("  results/07_player_season_calibration.csv   player assessment, every model\n")
cat("  results/08_subgroup_gaps.csv               calibration by kind of shot\n")
cat("  results/block_timings.csv                  how long every block took\n")

cached <- list.files("cache", pattern = "\\.rds$")
full   <- cached[!grepl("\\.fast\\.rds$", cached)]
if (length(cached)) {
  cat("\nSaved slow blocks in cache/:\n")
  info <- file.info(file.path("cache", cached))
  cat(sprintf("  %-16s %8.1f MB  %s\n", cached, info$size / 2^20,
              format(info$mtime, "%Y-%m-%d %H:%M")), sep = "")
}
cat(sprintf("\nReady to record: %d saved blocks in cache/ (expected 9: 03.3, 03.6, 04.2,\n",
            length(full)))
cat("05.3, 06.2-3, 06.5, 07.4-6, 08.1, 08.4)\n")

cat("\nStill closed: data/splits/validation_UNSEEN.csv (USE_VALIDATION = FALSE)\n\n")
