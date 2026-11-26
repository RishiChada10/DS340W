# ==============================================================================
# tools/compare_results.R  -  did the restructure change any number?
#
# Usage:  Rscript tools/compare_results.R results_before_restructure results [tol]
#
# Compares every CSV that appears in either folder (block_timings.csv is
# skipped: it only records run times). Numeric columns are compared with a
# relative tolerance (default 1e-9), everything else exactly. Prints one line
# per file and exits with status 1 if any file differs or is missing.
# ==============================================================================

options(width = 200)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript tools/compare_results.R <dir_a> <dir_b> [tol]")
dir_a <- args[1]
dir_b <- args[2]
tol   <- if (length(args) >= 3) as.numeric(args[3]) else 1e-9

list_csv <- function(d) {
  sort(setdiff(list.files(d, pattern = "\\.csv$"), "block_timings.csv"))
}
fa <- list_csv(dir_a)
fb <- list_csv(dir_b)

compare_one <- function(f) {
  if (!f %in% fa) return(c("ONLY IN B", NA, ""))
  if (!f %in% fb) return(c("ONLY IN A", NA, ""))
  a <- utils::read.csv(file.path(dir_a, f), stringsAsFactors = FALSE, check.names = FALSE)
  b <- utils::read.csv(file.path(dir_b, f), stringsAsFactors = FALSE, check.names = FALSE)
  if (!identical(dim(a), dim(b))) {
    return(c("DIFFERENT", NA, sprintf("shape %dx%d vs %dx%d", nrow(a), ncol(a), nrow(b), ncol(b))))
  }
  if (!identical(names(a), names(b))) return(c("DIFFERENT", NA, "column names differ"))
  worst <- 0
  notes <- character()
  for (v in names(a)) {
    x <- a[[v]]
    y <- b[[v]]
    if (!identical(is.na(x), is.na(y))) { notes <- c(notes, paste0(v, ": NA pattern")); next }
    k <- !is.na(x)
    if (is.numeric(x) && is.numeric(y)) {
      d <- abs(x[k] - y[k]) / pmax(1, abs(x[k]), abs(y[k]))
      m <- if (length(d)) max(d) else 0
      worst <- max(worst, m)
      if (m > tol) notes <- c(notes, sprintf("%s: rel. diff %.2g", v, m))
    } else if (!identical(as.character(x[k]), as.character(y[k]))) {
      notes <- c(notes, paste0(v, ": text differs"))
    }
  }
  status <- if (length(notes)) "DIFFERENT" else if (worst > 0) "within tol" else "identical"
  c(status, signif(worst, 3), paste(utils::head(notes, 3), collapse = "; "))
}

files <- sort(union(fa, fb))
res <- t(vapply(files, compare_one, character(3)))
out <- data.frame(file = files, status = res[, 1], max_rel_diff = res[, 2],
                  note = res[, 3], row.names = NULL)
print(out, right = FALSE, row.names = FALSE)

bad <- out$status %in% c("DIFFERENT", "ONLY IN A", "ONLY IN B")
cat(sprintf("\n%d files: %d identical, %d within tolerance %.0e, %d different or missing\n",
            nrow(out), sum(out$status == "identical"), sum(out$status == "within tol"),
            tol, sum(bad)))
if (any(bad)) quit(status = 1)
