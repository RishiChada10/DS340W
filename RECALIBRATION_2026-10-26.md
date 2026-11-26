# Recalibrating the logistic regression: 26 October 2026

This note covers only the calibration work: why the logistic regression needed fixing, what was tried, what was adopted, and how the fix held up downstream. Everything else done that day (07's first run, the 05 and 06 re-runs, the 01 re-run) is in `CHANGES_2026-10-26.md`.

Nothing below is committed yet.

---

## 1. The problem

`03_calibration_gap_vs_understat.png` showed the original logistic regression was badly off in the top two deciles of predicted xG on the test set:

| Decile | Gap (mean predicted − observed goal rate) |
|---|---|
| 9 | −2.51 pp (under-predicts) |
| 10 | +1.51 pp (over-predicts) |

Its mean absolute decile gap was 0.0076, the worst of our three model families (xgboost 0.0038, random forest 0.0043). 08 later confirmed that the decile 9 gap wasn't noise: it's about 5 standard errors at this sample size.

**Cause.** The original model fitted `status ~ .`, so distance and angle entered as straight lines on the log-odds scale, and headers and footed shots shared one distance curve and one angle curve. Headers and footed shots lose scoring chance with distance at different rates, and the relationship isn't a straight line on the log-odds scale. With one straight line shared by both, the errors piled up in the high-xG deciles, where most close-range headers and footed chances sit. Most of the gap came from this sharing. The evidence is in section 2: letting the curves bend helped only partly, while giving each shot type its own curves removed most of the gap.

---

## 2. What was tried

Each option was fitted on `train.csv` and scored on `test.csv`, using the decile-gap table on rows that have an Understat value (the same comparison as 03's figure).

| Option | Kind | Decile 9 gap | Decile 10 gap | Mean \|gap\| |
|---|---|---|---|---|
| Original (linear) | baseline | −2.51 pp | +1.51 pp | 0.0076 |
| Platt scaling | recalibrate the output | −2.52 | +1.40 | 0.0076 |
| Spline on logit p (out-of-fold) | recalibrate the output | −1.53 to −1.10 | +1.40 to +1.80 | 0.0041–0.0049 |
| Isotonic (out-of-fold) | recalibrate the output | −0.40 | +1.30 | 0.0034 |
| Splines on distance and angle | change the model | −1.39 | +1.37 | 0.0043 |
| **Splines × shotType** | **change the model (adopted)** | **−0.30** | **+0.89** | **0.0027** |
| Adopted + spline recalibration | both | −0.18 | +0.95 | 0.0029 |

What the table shows:
- **Platt scaling did nothing.** It can only shift and stretch the logit, and the original model's problem wasn't a uniform shift or stretch.
- **Flexible output recalibration helped but couldn't finish the job.** Isotonic came closest, but it still left +1.30 pp in decile 10. A recalibration map sees only the predicted probability, so it can't treat a header at 0.35 differently from a footed shot at 0.35. That difference was the whole problem.
- **Bending the curves without separating shot types got about halfway.**
- **Separate curves per shot type fixed it.** Recalibrating its output afterwards added nothing (mean |gap| 0.0029 vs 0.0027), so there's no second stage.

---

## 3. The change adopted

In `02_model_utils.R`, `fit_logreg()` now fits `LOGREG_FORMULA`:

```r
status ~ minute + h_a + situation + lastAction +
  shotType * (splines::ns(distanceToGoal, df = 4) +
              splines::ns(angleToGoal, df = 4))
```

- **Same seven features.** No new predictors were added. Only the form changed: distance and angle are natural splines (4 df each), and each shot type gets its own curves.
- **Still a plain `glm`.** It stays interpretable and fast, and it's still the "simple" family in the comparison.
- **It propagates.** 03, 04, 06 and 07 all get the model through `fit_all()` / `FITTERS`.
- **Unseen factor levels.** `glm` won't predict on a factor level it never saw in training. 07 wraps the model in `fit_logreg_aligned()`, which collapses such levels the same way 03 and 04 already do.

---

## 4. Did it hold up?

### Test set (03)

| | Old LR | New LR | xgboost | Random forest |
|---|---|---|---|---|
| Decile 9 gap | −2.51 pp | −0.30 pp | | |
| Decile 10 gap | +1.51 pp | +0.89 pp | | |
| Mean \|decile gap\| | 0.0076 | **0.0027** | 0.0038 | 0.0043 |
| AUC | 0.8086 | 0.8099 | 0.8126 | 0.8070 |
| Brier | 0.0779 | 0.0775 | 0.0769 | 0.0774 |

- **Calibration improved without costing discrimination.** AUC, Brier and log loss all improved slightly.
- **Repeated CV** (5 folds × 3 repeats on a 50k subsample) puts the new LR first on ECE (0.0057 vs xgboost's 0.0061).

### Against the paper's 24 models (06)

- **ECE:** 0.0027 ties the best of all 24 models.
- **Log loss:** 0.2702, 9th of the 24.

### Uncertainty and subgroups (08)

The 08 script was written to test whether the fix was real or a lucky split.

| Model | Deciles beyond noise | Decile 10 gap [95% CI] | Intercept | Slope |
|---|---|---|---|---|
| **New LR** | **none** | +0.89 [−0.30, +2.08] | −0.004 [−0.031, +0.026] | 0.97 [0.95, 1.00] |
| xgboost | 10 | +1.60 [+0.48, +2.81] | −0.004 [−0.031, +0.027] | 0.98 [0.95, 1.00] |
| Random forest | 1, 10 | +1.96 [+0.85, +3.09] | −0.018 [−0.044, +0.013] | 0.95 [0.93, 0.98] |
| Understat | 4, 9, 10 | +2.56 [+1.39, +3.68] | −0.041 [−0.068, −0.010] | 0.95 [0.93, 0.98] |

- **The new LR is the only model with no decile gap beyond sampling noise.**
- **The header fix held.** Headers were the original cause, and no header group (all headers, 0–6 m, 6–12 m, 12–18 m) has a gap beyond noise under the new LR.
- **Overall level and spread are fine.** The intercept is essentially 0. The slope is slightly below 1, but its interval reaches 1.

### Cross-fitted on the full pool (07)

On 284,400 shots cross-fitted by match, the new LR's ECE is 0.0019 against xgboost's 0.0008. That's the opposite order from the test set, and the gap is tiny. The fair reading is that **the two are tied on calibration**. The LR's distinct advantages are near-zero memorisation (index 0.0004 vs 0.007) and smooth profiles.

---

## 5. What recalibration didn't fix

The biases that remain don't come from the model's form, so changing the form or recalibrating the output won't remove them.

| Issue | Size | Models affected | Likely cause |
|---|---|---|---|
| Penalties over-predicted | about +3.8 pp (0.78 predicted vs 74.0% scored) | all three of ours | The training set converted more penalties than the test set did (SE about 1.5 pp) |
| Footed shots 0–6 m over-predicted | +3.0 pp (beyond noise for xgboost only) | xgboost; LR +2.0 and RF +1.7 within noise | Few shots per tree split at close range (untested) |
| Footed shots 12–18 m under-predicted | about −0.7 pp | LR, xgboost | Small residual in the distance curve |
| Footed shots 24+ m over-predicted | about +0.2 to +0.4 pp | all three | Small residual in the distance curve |
| Top two deciles over-predicted after 2021 | +1.4 to +2.8 pp | all, Understat included | Goal rates drifted over time (04) |

- **Penalties explain only part of the top-decile gap.** All 823 test penalties sit in decile 10. Re-scoring the decile table without them (a diagnostic only, with every shot kept in the models) gives:

| Model | Decile 10, all shots | Without penalties, same deciles | Without penalties, re-cut deciles |
|---|---|---|---|
| New LR | +0.89 [−0.30, +2.08] | **+0.45 [−0.80, +1.74]** | +0.59 [−0.58, +1.72] |
| xgboost | +1.60 [+0.48, +2.81]\* | **+1.29 [+0.04, +2.52]\*** | +1.21 [+0.05, +2.38]\* |
| Random forest | +1.96 [+0.85, +3.09]\* | **+1.68 [+0.45, +2.94]\*** | +1.43 [+0.27, +2.59]\* |
| Understat | +2.56 [+1.39, +3.68]\* | +2.70 [+1.51, +3.94]\* | +2.46 [+1.32, +3.64]\* |

  \* = the 95% interval excludes 0.

  - **New LR:** penalties were about half of its top-decile gap, and what remains is well within noise.
  - **xgboost:** penalties were only about a fifth. It still over-predicts beyond noise, though the lower bound only just clears 0.
  - **Tap-ins** could account for up to about 0.7 pp of xgboost's remaining +1.29 pp, an upper bound not yet measured. The rest most likely reflects information the features don't carry, such as goalkeeper and defender positions.
  - **Recalibration isn't the fix here.** These gaps are tied to specific kinds of shot or to missing information, which a map from predicted probability to probability can't separate out.
- **Drift is not a calibration-method problem.** Every model drifts by a similar amount, so the remedy is to re-estimate on recent data, not to change the model form.
- **None of these changes a player verdict in 07.** Each shifts a player's season total by under one goal, against 95% ranges about 15 goals wide.

---

## 6. Next steps for calibration

1. **Drift.** Re-fit only the intercept and slope on 2021 data and score 2022 onward. Compare that with weighting recent seasons more heavily in training.
2. **Penalties.** Compare penalty conversion in train, test and 2021+. If train is the outlier, consider a fixed, pooled penalty xG.
3. **Decile 10 after the known causes (diagnostic only).** Penalties: done (section 5). Next, also leave out footed shots inside 6 m, and count how many of them actually fall in decile 10. This only measures how much of the gap each group causes. Every shot stays in the models and in 07's player totals.
4. **The LR's tail beyond 35 m.** The spline turns upward past about 35 m, where few shots are taken. Clamp distance at about 39 m (the 99.5th percentile) or force the distance effect to only decrease.
5. **Final check.** Once the model is frozen, score `validation_UNSEEN.csv`. The form was chosen by comparing candidates on `test.csv`, so the test-set numbers above are slightly optimistic.
