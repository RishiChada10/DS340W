# ==============================================================================
# 00_console_helpers.R  -  what every block prints, plus a cache for slow blocks
#
# SOURCED, NOT RUN. 01_build_data.R sources it directly; 03-08 get it through
# 02_model_utils.R. Defines functions only and prints nothing on load.
#
# Nothing here changes a result. These functions print block banners, compact
# tables, progress lines and timings, and save the figures the scripts already
# save. The only place any of this touches the random number generator is
# cache_try_load(): it restores the RNG state saved at the end of the cached
# block, so everything after it draws exactly the same random numbers as a full
# run.
#
# Cache: every slow block saves what it computed to cache/ whenever it runs in
# full. In RStudio (an interactive session) a slow block then reloads that saved
# copy instead of recomputing it, as long as its input data, the code above it,
# the shared code and the package versions are all unchanged. Batch runs
# (Rscript, run_all.R) always compute everything. To override either default:
#     options(ds340.use_cache = FALSE)   # RStudio: recompute everything
#     options(ds340.use_cache = TRUE)    # Rscript: reuse saved copies
# cache_clear() deletes every saved copy.
# ==============================================================================

CACHE_DIR    <- "cache"
TIMINGS_FILE <- file.path("results", "block_timings.csv")

# Kept across re-sourcing (06 re-sources 02, which sources this file).
if (!exists(".ds340", inherits = FALSE)) {
  .ds340 <- new.env()
  .ds340$t0 <- new.env()
  .ds340$noted <- character()
}

use_cache <- function() isTRUE(getOption("ds340.use_cache", interactive()))

fmt_minutes <- function(m) {
  if (length(m) != 1 || is.na(m)) return("time unknown")
  s <- m * 60
  if (s < 1)       "under 1 s"
  else if (s < 90) sprintf("%.0f s", s)
  else if (m < 90) sprintf("%.1f min", m)
  else             sprintf("%d h %02d min", floor(m / 60), round(m %% 60))
}

run_mode <- function(cached = FALSE) {
  if (cached) return("cached")
  fast <- exists("FAST_MODE", envir = globalenv()) &&
    isTRUE(get("FAST_MODE", envir = globalenv()))
  if (fast) "fast" else "full"
}

last_full_minutes <- function(id) {
  if (!file.exists(TIMINGS_FILE)) return(NA_real_)
  tb <- tryCatch(utils::read.csv(TIMINGS_FILE, stringsAsFactors = FALSE),
                 error = function(e) NULL)
  if (is.null(tb) || nrow(tb) == 0) return(NA_real_)
  tb <- tb[tb$block == id & tb$mode == "full", , drop = FALSE]
  if (nrow(tb) == 0) NA_real_ else tb$minutes[nrow(tb)]
}


# ---- Block banners ------------------------------------------------------------

# slow = a rough duration such as "about 60 min". Leave NULL for quick blocks.
block_start <- function(id, title, slow = NULL) {
  assign(id, Sys.time(), envir = .ds340$t0)
  bar <- strrep("=", 72)
  cat("\n", bar, "\n", "BLOCK ", id, " | ", title, "\n", sep = "")
  if (!is.null(slow)) {
    last <- last_full_minutes(id)
    cat("SLOW: ", slow, " on a full run",
        if (!is.na(last)) paste0(" (last full run here: ", fmt_minutes(last), ")"),
        ".\nIt is finished when the console prints:  DONE ", id, "\n", sep = "")
  }
  cat(bar, "\n", sep = "")
  utils::flush.console()
  invisible(NULL)
}

block_end <- function(id, cached = FALSE) {
  t0 <- if (exists(id, envir = .ds340$t0, inherits = FALSE)) get(id, envir = .ds340$t0)
  mins <- if (is.null(t0)) NA_real_ else
    as.numeric(difftime(Sys.time(), t0, units = "mins"))
  mode <- run_mode(cached)
  cat("DONE ", id, "  (", fmt_minutes(mins),
      if (mode != "full") paste0(", ", mode), ")\n", sep = "")
  if (!is.na(mins) && dir.exists(dirname(TIMINGS_FILE))) {
    row <- data.frame(finished = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
                      block = id, minutes = round(mins, 3), mode = mode,
                      machine = Sys.info()[["nodename"]])
    new_file <- !file.exists(TIMINGS_FILE)
    utils::write.table(row, TIMINGS_FILE, sep = ",", row.names = FALSE,
                       col.names = new_file, append = !new_file)
  }
  utils::flush.console()
  invisible(mins)
}


# ---- Tables, files, figures ---------------------------------------------------

# Prints a readable slice of a table: chosen columns, `digits` significant
# digits, at most `max_rows` rows. The full table still goes to the CSV.
show_table <- function(x, title = NULL, cols = NULL, digits = 4,
                       max_rows = 25, note = NULL) {
  x <- as.data.frame(x)
  if (!is.null(cols)) x <- x[, intersect(cols, names(x)), drop = FALSE]
  if (!is.null(title)) cat("\n--- ", title, " ---\n", sep = "")
  print(utils::head(x, max_rows), digits = digits, row.names = FALSE)
  if (nrow(x) > max_rows) {
    cat(sprintf("  ... %d more rows in the CSV\n", nrow(x) - max_rows))
  }
  if (!is.null(note)) cat(note, "\n", sep = "")
  invisible(x)
}

# Same file readr::write_csv() writes, plus a line saying so. show = TRUE also
# prints it with show_table(); extra arguments go to show_table().
save_table <- function(x, path, show = FALSE, ...) {
  readr::write_csv(x, path)
  if (show) show_table(x, ...)
  cat(sprintf("  -> wrote %s (%s rows x %d cols)\n", path,
              format(nrow(x), big.mark = ","), ncol(x)))
  invisible(path)
}

# Draws the figure in the Plots pane and, if `file` is given, saves it with the
# same ggsave() settings the scripts used before.
show_plot <- function(p, file = NULL, width = 9, height = 6, dpi = 150) {
  print(p)
  if (!is.null(file)) {
    ggplot2::ggsave(file, p, width = width, height = height, dpi = dpi,
                    bg = "white")
    cat("  -> figure in the Plots pane (Zoom to enlarge), saved to", file, "\n")
  }
  invisible(p)
}


# ---- Progress inside long loops -----------------------------------------------

# tick <- progress(id, total); then call tick() once per iteration. Prints
# every `every` iterations with elapsed time and a rough time left.
progress <- function(id, total, every = 1) {
  t0 <- Sys.time()
  i  <- 0
  function(label = NULL) {
    i <<- i + 1
    if (i %% every == 0 || i == total) {
      el   <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
      left <- el / i * (total - i)
      cat(sprintf("  [%s] %d/%d%s | %s elapsed, %s\n", id, i, total,
                  if (is.null(label)) "" else paste0(" ", label), fmt_minutes(el),
                  if (i == total) "done" else if (left * 60 < 1) "almost done"
                  else paste("about", fmt_minutes(left), "to go")))
      utils::flush.console()
    }
    invisible(i)
  }
}


# ---- Known, harmless warnings -------------------------------------------------

# glm's "prediction from rank-deficient fit" comes from rare factor-level
# combinations (e.g. lastAction "Standard" only ever occurs with set pieces).
# It produces no NA predictions (metrics() reports n_dropped = 0). Muffled with
# a one-time note so the console is not full of red text; any other warning
# passes through untouched.
quiet_known_warnings <- function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    if (grepl("rank-deficient", conditionMessage(w), fixed = TRUE)) {
      if (!"rank" %in% .ds340$noted) {
        cat("  note: glm 'rank-deficient fit' warning muffled (rare level",
            "combinations; no NA predictions)\n")
        .ds340$noted <- c(.ds340$noted, "rank")
      }
      invokeRestart("muffleWarning")
    }
  })
}


# ---- Cache for slow blocks ---------------------------------------------------

# FAST_MODE runs keep their own copies, so a quick test never replaces the
# copy saved by a full run.
cache_path <- function(id) {
  file.path(CACHE_DIR, paste0(gsub("[^0-9A-Za-z._-]", "_", id),
                              if (run_mode() == "fast") ".fast", ".rds"))
}

# Code lines only: comments, blank lines and indentation do not count.
code_lines <- function(lines) {
  lines <- trimws(lines)
  lines[nzchar(lines) & !startsWith(lines, "#")]
}

# What a cached result depends on: the input data files, the shared code files,
# the calling script from its first line down to this block's cache_save()
# call, and the versions of R and of the modelling packages. Editing a figure
# further down does not make the cache stale; editing anything above it, any
# shared file, or updating a package does.
cache_fingerprint <- function(id, script, inputs = character(),
                              shared = character()) {
  s   <- readLines(script, warn = FALSE)
  pat <- paste0("cache_save\\(\\s*[\"']", gsub(".", "\\.", id, fixed = TRUE),
                "[\"']")
  cut <- grep(pat, s)
  if (length(cut) == 0) stop("No cache_save(\"", id, "\") call in ", script)
  code <- c(code_lines(s[seq_len(cut[1])]),
            unlist(lapply(shared, function(f) code_lines(readLines(f, warn = FALSE)))))
  list(code     = digest_lines(code),
       inputs   = unname(tools::md5sum(inputs)),
       packages = package_versions(),
       input_files = inputs)
}

# Read from the installed DESCRIPTION files, so nothing gets loaded.
CACHE_PACKAGES <- c("xgboost", "ranger", "ROSE", "lightgbm", "catboost", "DALEX",
                    "ingredients", "pROC", "recipes", "dplyr", "tidyr", "readr")
package_versions <- function() {
  v <- vapply(CACHE_PACKAGES, function(p) {
    d <- suppressWarnings(utils::packageDescription(p, fields = "Version"))
    if (is.na(d)) NA_character_ else as.character(d)
  }, character(1))
  c(R = R.version.string, v)
}

digest_lines <- function(x) {
  f <- tempfile()
  on.exit(unlink(f))
  writeLines(x, f)
  unname(tools::md5sum(f))
}

# Returns TRUE and puts the saved objects into `envir` if a valid saved copy
# exists and the cache is on; otherwise FALSE (run the block as normal).
cache_try_load <- function(id, script, inputs = character(), shared = character(),
                           envir = parent.frame()) {
  if (!use_cache()) return(FALSE)
  f <- cache_path(id)
  if (!file.exists(f)) {
    cat("[CACHE] ", id, ": no saved copy yet, so this block runs in full ",
        "(and is saved for next time).\n", sep = "")
    return(FALSE)
  }
  x  <- readRDS(f)
  fp <- cache_fingerprint(id, script, inputs, shared)
  if (!identical(x$fingerprint$code, fp$code) ||
      !identical(x$fingerprint$inputs, fp$inputs) ||
      !identical(x$fingerprint$packages, fp$packages)) {
    why <- c(if (!identical(x$fingerprint$code, fp$code)) "the code above it",
             if (!identical(x$fingerprint$inputs, fp$inputs)) "its input data",
             if (!identical(x$fingerprint$packages, fp$packages)) "a package version")
    cat("[CACHE] ", id, ": saved copy is out of date (", paste(why, collapse = " and "),
        " changed), so this block runs in full.\n", sep = "")
    return(FALSE)
  }
  list2env(x$objects, envir = envir)
  if (!is.null(x$seed)) assign(".Random.seed", x$seed, envir = globalenv())
  cat("[CACHE] ", id, ": loaded ", paste(names(x$objects), collapse = ", "),
      "\n        computed ", format(x$saved, "%Y-%m-%d %H:%M"),
      ", which took ", fmt_minutes(x$minutes),
      ". Inputs, code and packages unchanged since then.\n", sep = "")
  utils::flush.console()
  TRUE
}

# Call at the very end of the slow part of a block, inside the same if () as
# the computation, so it only runs when the block was really computed.
# `since` = the block whose start time counts as the start of the computation
# (for a cache that spans 07.4-07.6, since = "07.4").
cache_save <- function(id, objects, script, inputs = character(),
                       shared = character(), since = id,
                       envir = parent.frame()) {
  dir.create(CACHE_DIR, showWarnings = FALSE)
  seed <- if (exists(".Random.seed", envir = globalenv(), inherits = FALSE))
    get(".Random.seed", envir = globalenv()) else NULL
  t0 <- if (exists(since, envir = .ds340$t0, inherits = FALSE))
    get(since, envir = .ds340$t0)
  saveRDS(list(objects     = mget(objects, envir = envir),
               seed        = seed,
               saved       = Sys.time(),
               minutes     = if (is.null(t0)) NA_real_ else
                 as.numeric(difftime(Sys.time(), t0, units = "mins")),
               fingerprint = cache_fingerprint(id, script, inputs, shared),
               r_version   = R.version.string),
          cache_path(id))
  cat("  -> saved ", paste(objects, collapse = ", "), " to ", cache_path(id),
      " (reloaded next time this block runs in RStudio)\n", sep = "")
  invisible(TRUE)
}

cache_clear <- function() {
  f <- list.files(CACHE_DIR, pattern = "\\.rds$", full.names = TRUE)
  unlink(f)
  cat("Deleted", length(f), "cached block(s) from", CACHE_DIR, "\n")
  invisible(length(f))
}
