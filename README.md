# Explainable xG: the parent paper, rerun, benchmarked and extended

DS 340W, Fall 2026 - Will Bannon and Rishi Chada.

**Parent paper:** Cavus, M. & Biecek, P. (2022). *Explainable expected goal
models for performance analysis in football analytics.* IEEE DSAA.
Code: [github.com/mcavs/Explainable_xG_model_paper](https://github.com/mcavs/Explainable_xG_model_paper)

## The three modified blocks

| Block | Where | What changed |
|---|---|---|
| **Model** | `02_model_utils.R` block 02.6, plus the cross-fitting in 07.4 / 07.6 | Logistic regression with natural splines in distance and angle, interacted with `shotType` (fixes the top-decile calibration). Every shot is explained by a model fitted without its match. |
| **Explanation** | 07.5 / 07.10 | Geometry-consistent aggregated profiles: the shot itself moves and both distance and angle are recomputed, so no profile point is a shot nobody can take. Match-bootstrap bands. |
| **Inference** | 07.8 / 07.11 and `08_calibration_detail.R` | Poisson-binomial 95% ranges for a player's goals, permutation tests for "do two profiles differ?", decile and subgroup calibration gaps with match-bootstrap intervals. |

## Pipeline

| File | What it does | Reads | Writes | Full run |
|---|---|---|---|---|
| `01_build_data.R` | Loads Understat shots, builds distance/angle, tags eras, makes the one 70/20/10 split, model-free drift diagnostics | worldfootballR archive (`data/raw_by_league/`) | `data/shot_stats.csv`, `data/splits/*`, `results/01_*` | < 1 min |
| `02_model_utils.R` | **Sourced, never run.** Features, encoding contract, our three model families, metrics | `data/splits/factor_levels.csv` | - | - |
| `03_calibration.R` | Logistic regression vs random forest vs XGBoost on test.csv; DeLong; deciles; repeated CV; DALEX | train, test | `results/03_*` | ~20 min |
| `04_oot_drift.R` | Train 2014-20, score in-time test and 2021+; drift table; per season; SHAP drift | train, test, 2021+ | `results/04_*` | ~10 min |
| `05_paper_as_published.R` | The paper's 12 models run the paper's way; Table III as published vs held out | `data/shot_stats.csv` | `results/05_*` | ~20 min |
| `06_paper_benchmark.R` | Fair benchmark: the paper's 20 variants + our 3 + Understat on the same train/test; bootstrap; 2021+ | train, test, 2021+ | `results/06_*` | ~90 min |
| `07_aggregated_profiles.R` | Cross-fitting, geometry-consistent profiles, bands, permutation tests, player assessment | train, test | `results/07_*` | ~90 min |
| `08_calibration_detail.R` | Decile gaps with intervals, calibration slope/intercept, gaps by kind of shot | train, test | `results/08_*` | ~15 min |
| `run_all.R` | Runs 01, 03-08 in order, each in a fresh R process | - | `logs/`, `cache/` | ~4 h |

Runtimes are from the team laptop; `results/block_timings.csv` holds the
measured time of every block from the last run.

`paper_setup.R` loads `paper_forester/`: the authors' modelling code (their
`Changes/` files plus forester's helpers, pinned to commit 4813a95) with
**9 marked patches** (`DS340W PATCH n`, full list in `PAPER_PATCHES.diff`)
so it runs on R 4.3. The originals are in `paper_forester/original/`.

## How to run

1. Open `DS340W.Rproj` in RStudio (this sets the working directory).
2. Either run everything: `source("run_all.R")` in the console (about 4 hours;
   keep the laptop plugged in with sleep off), or from a terminal
   `Rscript run_all.R`, or only some stages: `Rscript run_all.R 07 08`.
3. Or walk through a script block by block: put the cursor in a block and press
   **Ctrl+Alt+T** (Run Current Section). **Ctrl+Shift+O** shows the block
   outline. Each block prints a banner, its result, and `DONE <id>`.

Run 05, 06 and 07 one at a time: each peaks at 7-8 GB of RAM.

### The paper (`paper_kit/`)

After 01 and 03-08 have filled `results/` and `data/splits/`, build the
paper's figures and tables from inside the kit folder:

```
cd paper_kit
Rscript scripts/09_paper_figures.R    # Figs. 2-7  -> paper/figures/
Rscript scripts/10_paper_tables.R     # Tables II-VII, floats.tex, main_skeleton.tex
cd paper && latexmk -pdf main_skeleton.tex
```

Both scripts should print `Mode: in the repo` and check every number they
use (`paper/NUMBERS.md` lists each one with its source). Fig. 1
(`paper/figures/fig01_study_design.tex`), Table I
(`paper/tables/tab01_studies.tex`) and `paper/main.tex` are written by hand;
everything else in `paper/` is generated and not committed.

### Flags

- `FAST_MODE` (05, 06, 07): `TRUE` fits on a subsample so a script finishes in
  minutes. It writes subsample numbers into `results/`, so only use it in a
  scratch copy of the project.
- `USE_VALIDATION` (04, 07): stays `FALSE`. `validation_UNSEEN.csv` is sealed
  until the models are final.

### The cache

Every slow block saves what it computed to `cache/` whenever it runs in full.
In RStudio, a slow block then reloads its saved copy in seconds, provided its
input data, the code above it, the shared code, R and the modelling packages
are all unchanged; otherwise it says why and runs in full. Batch runs
(`Rscript`, `run_all.R`) always compute everything.

```r
options(ds340.use_cache = FALSE)   # RStudio: recompute everything
options(ds340.use_cache = TRUE)    # Rscript: reuse saved copies
cache_clear()                      # delete every saved copy
```

After a full `run_all.R` there are nine saved units: 03.3, 03.6, 04.2, 05.3,
06.2-3, 06.5, 07.4-6, 08.1, 08.4.

## Key results

| Question | File |
|---|---|
| Covariate shift, paper era -> 2021+ | `results/01_drift_psi.csv` |
| Our three families on test.csv | `results/03_test_metrics.csv`, `results/03_cv_summary.csv` |
| How much do models decay out of time? | `results/04_drift_table.csv` |
| Table III as published vs the same models held out | `results/05_table3_side_by_side.csv` |
| Paper's models vs ours on the same test shots | `results/06_benchmark_test_metrics.csv`, `results/06_benchmark_bootstrap.csv` |
| Which model assesses players best? | `results/07_player_season_calibration.csv`, `results/07_player_assessment.csv` |
| Is the calibration gap real, and where? | `results/08_decile_gaps_ci.csv`, `results/08_subgroup_gaps.csv` |

Figures are in `results/figures/`.

## Data

Understat shot data for the five big leagues, 2014-15 onwards, from
worldfootballR's static data archive (`load_understat_league_shots()`). The
live scraper the paper used no longer works. `data/`, `results/`, `cache/` and
`logs/` are not in git; `run_all.R` rebuilds them.

The September single-file versions (`DS340Code.R`, `xg_pipeline_v2.R`,
`xg_pipeline_v3.R`) are superseded by 01-04 and kept for reference only.
