# testing findings

> Numbers marked **(final run)** are filled from the single run with `RUN_FINAL_TEST = True` in Colab. All other numbers come from validation data; no test labels were read to produce them.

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

Both models recognized the public dataset and correctly described one row as a crash event. This was a five-column check of the public dataset. Knowing the schema does not mean a model has memorized individual 2025 crashes; the direct-prediction comparison below is the stronger test, since a model that remembered outcomes would score far above our trained pipeline.

## Direct LLM prediction

Codex (GPT-6.2 SOL) received `train_selected.csv` (prepared training rows with `severity`) and `test_selected.csv` (12,834 unlabeled test rows), could use Python to read and summarize them, and had to make the classification decisions itself. It grouped the test crashes into 392 profiles by vehicle type and count, street information, road class and time, judged each profile, and predicted 1 for 3,845 crashes (30.0%). Prompt and reply: [chatgpt.md](../../prompts/testing/chatgpt.md#direct-prediction).

Claude: **TODO** — same files and prompt, saved as `results/testing/direct_llm_predictions_claude.csv`.

**Alignment check (no labels).** The prediction file has only `row_id`, so we checked that `row_id` follows the test-split order. Grouping test crashes by the features Codex says it used, its predictions agree within groups 91.7% of the time; after shuffling the rows, agreement drops to 73.6%, close to the overall class mix. The order is therefore the test-split order, and the notebook scores the file on the matching crashes.

| Predictor (test set, 12,834 crashes) | F1 | Precision | Recall | 95% CI of F1 |
| --- | ---: | ---: | ---: | --- |
| Baseline (LR, 0.5) | (final run) | | | |
| Final model (CatBoost) | (final run) | | | |
| Codex direct | (final run) | | | |
| Claude direct | (final run) | | | |
| Always predict 1 | (final run) | | | |

**TODO (final run):** final model minus each other predictor, with paired 95% CIs, and two or three example crashes where Codex and the model disagree.

## Verification and validation

**Leakage.** No casualty-count (`number_of_*`) or contributing-factor column is in the baseline or final model inputs. No single numeric feature separates the classes on training rows (strongest single-feature AUC 0.42).

**Shuffled-label control.** Retraining the baseline on shuffled training labels gives validation F1 0.532, against 0.538 expected from random guessing at the same rate of predicted 1s, and 0.586 for the real baseline. The features carry real signal and nothing leaks the label.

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

**Reproducibility.** Teammates first got different baselines (0.585846 vs 0.585973): one validation crash sits at the 0.5 threshold and flipped between numpy < 2.3 and ≥ 2.3. After pinning the requirements, every machine gives 0.585973, and each delta is computed against the same run's baseline. CatBoost's early stopping is less stable across machines: the modeling author's run chose 577 trees and threshold 0.345 (validation F1 0.6670), our rerun chose 448 trees and 0.335 (0.6662). The differences are well inside the CIs above, and the reported test numbers all come from one Colab run.

## Human corrections and rationale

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

Test: see the table under Direct LLM prediction **(final run)**.

## Selected implementation and limitations

The testing code is in the Testing and Results-and-verification sections of the [final notebook](../../notebooks/final_pipeline.ipynb). Limitations: one train/validation/test split; CatBoost's tree count and threshold vary slightly between machines; Codex was allowed to use Python to summarize the data, so its predictions combine LLM judgment with simple data analysis rather than pure in-context reasoning.
