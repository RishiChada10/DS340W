# ==============================================================================
# tools/check_sections.R  -  can every block be run on its own in RStudio?
#
# Usage:  Rscript tools/check_sections.R            (checks 01-08)
#         Rscript tools/check_sections.R 07_aggregated_profiles.R
#
# RStudio's "Run Current Section" (Ctrl+Alt+T) sends the lines between two
# section lines: comment lines ending in 4+ dashes, = signs or # signs. This
# splits each script the same way and checks that
#   1. every section parses on its own (an if () { ... } that spans two
#      headers fails here, and would leave the console waiting at "+");
#   2. every "# ---- " header carries a block ID, "# ---- 07.6 Title ... ----";
#   3. every block (except in 02, and 01.1) contains block_start("07.6", ...)
#      and block_end("07.6" ...);
#   4. block IDs are unique within a file.
# Exits with status 1 if anything fails.
# ==============================================================================

args  <- commandArgs(trailingOnly = TRUE)
files <- if (length(args)) args else
  sort(list.files(".", pattern = "^0[1-8]_.*\\.R$"))

section_re <- "^\\s*#.*(-{4,}|={4,}|#{4,})\\s*$"   # what RStudio treats as a section
dash_re    <- "^# ---- "                             # our block headers
id_re      <- "^# ---- ([0-9]{2}\\.[0-9]+[a-z]?) "
problems   <- character()

for (f in files) {
  s <- readLines(f, warn = FALSE)
  h <- grep(section_re, s)
  if (length(h) == 0) {
    problems <- c(problems, paste0(f, ": no section headers"))
    next
  }
  ends <- c(h[-1] - 1, length(s))
  ids  <- character()
  for (i in seq_along(h)) {
    piece <- s[h[i]:ends[i]]
    ok <- tryCatch({ parse(text = piece); TRUE },
                   error = function(e) conditionMessage(e))
    if (!isTRUE(ok)) {
      problems <- c(problems, sprintf("%s:%d section '%s' does not parse on its own: %s",
                                      f, h[i], trimws(s[h[i]]), gsub("\n", " ", ok)))
    }
    if (!grepl(dash_re, s[h[i]])) next
    m <- regmatches(s[h[i]], regexec(id_re, s[h[i]]))[[1]]
    if (length(m) != 2) {
      problems <- c(problems, sprintf("%s:%d header has no block ID: %s", f, h[i], trimws(s[h[i]])))
      next
    }
    id  <- m[2]
    ids <- c(ids, id)
    if (startsWith(basename(f), "02_") || id == "01.1") next
    body <- paste(piece, collapse = "\n")
    has  <- function(fn) grepl(paste0(fn, "\\(\\s*[\"']",
                                      gsub(".", "\\.", id, fixed = TRUE), "[\"']"), body)
    if (!has("block_start")) problems <- c(problems, sprintf("%s:%d block %s has no block_start(\"%s\", ...)", f, h[i], id, id))
    if (!has("block_end"))   problems <- c(problems, sprintf("%s:%d block %s has no block_end(\"%s\")", f, h[i], id, id))
  }
  dup <- unique(ids[duplicated(ids)])
  if (length(dup)) problems <- c(problems, sprintf("%s: duplicate block IDs %s", f, paste(dup, collapse = ", ")))
  cat(sprintf("%-28s %3d sections, %3d block IDs\n", basename(f), length(h), length(ids)))
}

if (length(problems)) {
  cat("\nPROBLEMS (", length(problems), "):\n", paste0("  ", problems, "\n"), sep = "")
  quit(status = 1)
}
cat("\nEvery section parses on its own and every block has its banners.\n")
