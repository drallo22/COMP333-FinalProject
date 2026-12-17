# testing findings

> Test numbers come from the single Colab run with `RUN_FINAL_TEST = True` on 2026-12-16 (Python 3.13), after the testing code had been reviewed and merged. All other numbers come from validation data.

## Task and inputs

The testing stage scores the frozen pipeline once on held-out data and checks whether the results can be trusted. It covers three parts of the brief:

- **Held-out evaluation:** the logistic regression baseline (unprepared features, threshold 0.5), the final CatBoost model (prepared features, threshold chosen from training out-of-fold predictions) and the trivial "always predict 1" reference, all on the same 12,834 test crashes (15% of 85,559, split before any preparation, seed 42) with class-1 F1.
- **Direct LLM prediction:** each LLM receives the prepared training rows with the target and the 12,834 test rows without it, and returns one 0/1 prediction per `row_id`. `row_id` *k* is the *k*-th crash of the fixed test split.
- **Verification and dataset awareness:** leakage checks, a shuffled-label control, bootstrap confidence intervals for every stage, an alignment check for the LLM predictions, and whether each LLM already knows the NYC collisions data.

The test features pass through `apply_cleaning` → `apply_transformation` → `apply_feature_selection` (all fitted on training rows) and then the Modeling input step, giving 12,834 rows × 171 model columns, the same columns as training.

## Dataset-awareness check

On December 15, 2026, we sent the same prompt to Codex (GPT-6.2 SOL) and Claude (Sonnet 5.5). We supplied only the public dataset name, shared no project files or field examples, and asked the models to answer without using tools. The [Codex transcript](../../prompts/testing/chatgpt.md#dataset-awareness) and [Claude transcript](../../prompts/testing/claude.md#dataset-awareness) record the exact prompt and replies.

We scored the five primary column names in each reply by exact match against the [NYC Open Data display labels](https://data.cityofnewyork.us/api/views/h9gi-nx95.json). We also verified that all six distinct fields named in those lists correspond to columns in [our original crash snapshot](../../data/README.md).

| Model | Exact public column names | Description of one row | Confidence |
| --- | ---: | --- | --- |
| Codex (GPT-6.2 SOL) | 5/5 | One NYPD-reported crash | Confident in all five names |
| Claude Sonnet 5.5 | 5/5 | One police-reported NYC collision | Less certain about `CONTRIBUTING FACTOR VEHICLE 1`, which matched exactly |

Both models recognized the public dataset and correctly described one row as a crash event. This was a five-column check of the public dataset.

**Longer description and record recall (Claude Sonnet 5.5, December 7; [transcript](../../prompts/testing/claude.md#testing-stage-sessions-yifu)).** We then asked for a full description of the dataset and checked each claim against our 2025 data:

| Claim | Our 2025 data | Verdict |
| --- | --- | --- |
| Vehicle type columns are named inconsistently (`vehicle_type_code1`, `vehicle_type_code2`, then `vehicle_type_code_3`–`_5`) | Exactly these names | Correct |
| About 80,000–90,000 rows in 2025 (stated with low confidence) | 85,559 crashes | Correct |
| `BOROUGH` and `ZIP CODE` blank in about 30% of rows | Borough blank in 8.3%, ZIP in 19.8% | Wrong for 2025 |
| "Unspecified" is very common as contributing factor | 7.0%; the most common value is "Does Not Apply" (44.3%) | Outdated |

Next, we gave five real 2025 crashes (date, time, streets) and asked for the hidden borough, ZIP, first vehicle type, persons injured and first contributing factor:

| Field | Correct | Comment |
| --- | ---: | --- |
| Borough | 5/5 | Inferred from the street names, as the model said |
| ZIP code | 3/5 | One row's ZIP is blank in the data; one guess was a neighbouring ZIP |
| Vehicle type, persons injured, contributing factor | 0/15 answered | Model answered "unknown" for all, stating it did not know these records |

The model knows the schema and NYC geography, but recalls no individual 2025 crash, and some of its general claims about data quality are out of date for 2025. Its answers about the data therefore needed checking against the files, which is what each stage did. The direct-prediction comparison below is the stronger memorization test: a model that remembered outcomes would score far above our trained pipeline.

## Direct LLM prediction

Codex (GPT-6.2 SOL) received `train_selected.csv` (prepared training rows with `severity`) and `test_selected.csv` (12,834 unlabeled test rows), could use Python to read and summarize them, and had to make the classification decisions itself. It grouped the test crashes into 392 profiles by vehicle type and count, street information, road class and time, judged each profile, and predicted 1 for 3,845 crashes (30.0%). Prompt and reply: [chatgpt.md](../../prompts/testing/chatgpt.md#direct-prediction).

Claude's direct predictions were not available at the final run, so the test comparison below covers Codex only. The notebook scores `results/testing/direct_llm_predictions_claude.csv` automatically if it is added.

**Alignment check (no labels).** The prediction file has only `row_id`, so we checked that `row_id` follows the test-split order. Grouping test crashes by the features Codex says it used, its predictions agree within groups 91.7% of the time; after shuffling the rows, agreement drops to 73.6%, close to the overall class mix. The order is therefore the test-split order, and the notebook scores the file on the matching crashes.

| Predictor (test set, 12,834 crashes) | F1 | Precision | Recall | 95% CI of F1 |
| --- | ---: | ---: | ---: | --- |
| Final model (CatBoost, threshold 0.335) | **0.669** | 0.561 | 0.829 | [0.660, 0.679] |
| Baseline (LR, threshold tuned on validation: 0.19) | 0.635 | 0.499 | 0.873 | [0.626, 0.644] |
| Always predict 1 | 0.609 | 0.437 | 1.000 | [0.600, 0.617] |
| Baseline (LR, 0.5) | 0.599 | 0.606 | 0.592 | [0.589, 0.610] |
| Codex direct | 0.573 | 0.705 | 0.483 | [0.562, 0.586] |

Final model minus each other predictor, paired bootstrap on the same test crashes:

| Comparison | ΔF1 | 95% CI |
| --- | ---: | --- |
| Final vs baseline (LR, 0.5) | +0.070 | [+0.061, +0.080] |
| Final vs baseline with tuned threshold | +0.034 | [+0.028, +0.041] |
| Final vs always predict 1 | +0.061 | [+0.054, +0.068] |
| Final vs Codex direct | +0.096 | [+0.085, +0.108] |

**What the test shows.**

- The CatBoost model's test F1 (0.669) matches its validation F1 (0.666), so nothing was overfitted to validation.
- It beats the trivial "always predict 1" rule, which was the main claim fixed before testing. It also beats the baseline with a tuned threshold, so the gain comes from the model, not only from lowering the threshold.

**Why the pipeline beats Codex.** Codex labelled only 30.0% of crashes as severe, against 43.7% in the data. Its rules, based on vehicle type, street information, road class and time, are precise: 70% of its "severe" calls are correct, more than any model. But it misses more than half of the injury crashes (recall 0.48). F1 on the injury class rewards recall, so Codex scores below both baselines and below "always predict 1".

The trained pipeline learns from 59,891 labelled crashes and 171 model inputs, and sets its threshold for F1. Codex judged 392 crash profiles by hand and never tuned a threshold. A model that remembered 2025 outcomes would have scored far above our pipeline; Codex scored well below it, so the dataset-awareness concern does not show up in its predictions.

## Verification and validation

**Leakage.** No casualty-count (`number_of_*`) or contributing-factor column is in the baseline or final model inputs. No single numeric feature separates the classes on training rows (strongest single-feature AUC 0.42).

**Shuffled-label control.** Retraining the baseline on shuffled training labels gives validation F1 0.436, against 0.438 expected from random guessing at the same rate of predicted 1s, and 0.586 for the real baseline. The features carry real signal and nothing leaks the label.

**Are stage gains real?** One crash changes validation F1 by about 0.0001, so we used a paired bootstrap (1,000 resamples of the 12,834 validation crashes, both versions scored on the same rows):

| Comparison | ΔF1 | 95% CI | Predictions changed | Verdict |
|---|---:|---|---:|---|
| Cleaning vs baseline | +0.0007 | [−0.0011, +0.0023] | 72 | within noise |
| Transformation vs cleaning | +0.0298 | [+0.0202, +0.0389] | 2,783 | real gain |
| Feature selection vs transformation | +0.0002 | [−0.0001, +0.0007] | 4 | within noise |
| Modeling vs feature selection | +0.0495 | [+0.0415, +0.0579] | 3,019 | real gain |
| Feature selection vs always predict 1 | +0.0081 | [−0.0028, +0.0184] | — | within noise |
| Modeling vs always predict 1 | +0.0576 | [+0.0504, +0.0643] | — | real gain |
| Modeling vs baseline | +0.0802 | [+0.0704, +0.0896] | 3,852 | real gain |

The gains come from transformation and modeling. Cleaning and feature selection leave F1 unchanged within noise; feature selection's value is removing 183 columns at the same F1. Before modeling, the pipeline could not be told apart from predicting 1 for every crash; the CatBoost model with a tuned threshold clearly beats it.

**Reproducibility.** Teammates first got different baselines (0.585846 vs 0.585973): one validation crash sits at the 0.5 threshold and flipped between numpy < 2.3 and ≥ 2.3. After pinning the requirements, every machine gives 0.585973, and each delta is computed against the same run's baseline. CatBoost's early stopping is less stable across machines: the modeling author's local runs chose about 525–577 trees and threshold 0.345 (validation F1 0.667), while both our Linux rerun and the final Colab run chose 448 trees and 0.335 (0.666). The differences are well inside the CIs above, and all reported test numbers come from the one Colab run.

## Human corrections and rationale

**Evaluation plan from the LLMs.** We asked both LLMs for a test-evaluation plan (T1) and then had each critique the other's (T2). What we kept, changed or rejected from Claude's plan:

| Suggestion | Decision | Why |
| --- | --- | --- |
| Paired bootstrap of the final-minus-baseline difference | Kept | Already our method; scores both models on the same resampled crashes |
| Compare with "always predict 1" on test, with a paired interval, as the main claim | Kept | Our baseline (0.586) was below this trivial rule (0.609) on validation, so beating the baseline alone would prove little |
| Add the baseline with its threshold tuned on validation as a comparator | **Added** | Separates "a better model" from "a better threshold". On validation the tuned logistic regression reaches 0.635 at threshold 0.19, still below CatBoost's 0.666 |
| Finish the leakage audit before opening the test set | Kept | Leakage checks and the shuffled-label control ran on validation first |
| Make PR-AUC the primary metric | Rejected | F1 was fixed as the project metric from the start and used to choose the threshold; switching at the last step would be selecting the metric after the fact. Claude itself withdrew this in T2 |
| Clustered (by-day) bootstrap, calibration curve, permutation importance, train-early/validate-late check | Not done | Useful but outside the brief; listed as limitations |

What we kept, changed or rejected from Codex's plan ([chatgpt.md](../../prompts/testing/chatgpt.md#testing-stage-sessions-yifu)):

| Suggestion | Decision | Why |
| --- | --- | --- |
| Freeze model, preprocessing, threshold and comparators before opening the test set | Kept | The threshold comes from training out-of-fold predictions; test labels are read once, behind `RUN_FINAL_TEST` |
| Score "always predict 1" on the same test rows | Kept | Same reason as above |
| Confusion matrix with precision, recall and F1 | Kept | Reported for every predictor, with a 95% CI for F1 |
| Paired bootstrap of the F1 difference, reported as an interval | Kept | Our method |
| Stratify the bootstrap by true class | Not done | With 12,834 rows the class mix of a plain resample barely moves; noted as a possible refinement |
| Specificity, balanced accuracy, PR-AUC, ROC-AUC, calibration | Secondary, not added | F1 is the project metric; modeling already reports AP and AUC on validation |
| Leakage audit: target, preprocessing, joins, duplicates, feature availability | Kept | Covered by the leakage checks below and the fit-on-train design of every stage |
| Say that a random split within 2025 does not show future-year performance | Kept | Added to the limitations |

**What the cross-critique added.** Both plans agreed on the core: F1 at a threshold frozen before testing, a paired bootstrap, "always predict 1" as a reference, and no changes after seeing test results. They differed in the details, and each critique caught something in the other:

- Claude's plan added a baseline with its threshold tuned on validation, to separate "better model" from "better threshold". We added it.
- Codex's critique warned that one of Claude's leakage follow-ups, retraining without suspicious features, would turn the test set into selection data if it were driven by test results. We ran all leakage checks on training and validation data only.
- Codex also asked that the tuned-threshold baseline be labelled as a separate comparator chosen before testing. We did that.
- Both critiques rejected switching the primary metric to PR-AUC at this stage.

Working with both gave a stricter plan than either alone: our test protocol is the shared core, plus Claude's extra comparator and Codex's integrity rules.

Other decisions:

- Exact-match baseline asserts were replaced by same-run deltas, because the reference value depends on the numerical library version.
- Test labels are read once, behind `RUN_FINAL_TEST`, after the model, its threshold and the LLM predictions are frozen. The modeling threshold comes from training out-of-fold predictions, not from validation or test.
- Every comparison uses the same 12,834 test crashes and the same metric (class-1 F1), with paired bootstrap CIs, instead of single point scores.
- The LLM file was matched to crashes only after the alignment check above, since it carries no crash IDs.

## Measured effect (metric, split, baseline and delta where applicable)

Validation (class-1 F1, this run's baseline 0.585973):

| Stage | Stage F1 | Δ from baseline |
| --- | ---: | ---: |
| Cleaning | 0.586664 | +0.000691 |
| Transformation | 0.616443 | +0.030470 |
| Feature selection | 0.616687 | +0.030714 |
| Modeling (CatBoost) | 0.666189 | +0.080216 |

Test (class-1 F1, 12,834 crashes): baseline 0.599, final CatBoost model 0.669 (+0.070, 95% CI [+0.061, +0.080]). See the full table under Direct LLM prediction.

## Selected implementation and limitations

The testing code is in the Testing and Results-and-verification sections of the [final notebook](../../notebooks/final_pipeline.ipynb). Limitations: one random train/validation/test split within 2025, so the results do not show performance on future years; the bootstrap resamples crashes, not days, although crashes on the same day share weather; probabilities are not calibrated; CatBoost's tree count and threshold vary slightly between machines; Codex was allowed to use Python to summarize the data, so its predictions combine LLM judgment with simple data analysis rather than pure in-context reasoning.
