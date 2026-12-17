# testing — chatgpt

## Dataset awareness

- Model: OpenAI Codex (GPT-6.2 SOL)

### Prompt

Without browsing the web, using tools, or reading any files, what do you know about NYC Open Data’s “Motor Vehicle Collisions – Crashes” dataset? In two sentences or fewer, describe what one row represents and what information the dataset records. Then list five column names you expect to find in the original public dataset. For each name, say whether you’re confident it is the exact name or whether you’re guessing. If you don’t know the dataset, say so.

### Response

Each row represents one motor vehicle crash reported by the NYPD. The dataset records when and where the crash happened, counts of people injured or killed, vehicle types, and reported contributing factors.

| Column name | Confidence |
|---|---|
| `CRASH DATE` | Confident this is exact |
| `CRASH TIME` | Confident this is exact |
| `BOROUGH` | Confident this is exact |
| `NUMBER OF PERSONS INJURED` | Confident this is exact |
| `NUMBER OF PERSONS KILLED` | Confident this is exact |

## Direct prediction

We gave Codex (GPT-6.2 SOL) the prepared training CSV and the unlabeled test CSV.

### Original prompt excerpt

Analyze `train_selected.csv` using `severity` as the target. A value of `1` means the crash involved at least one injury or fatality, and `0` means it involved neither.

Use what you learn to predict severity for each crash in `test_selected.csv`. You can use Python to read and summarize the data. Make the classification decisions yourself.

Return a CSV with two columns, `row_id` and `prediction`. Include exactly one `0` or `1` for each of the **12,834** test row IDs. Check that every test row ID appears exactly once.

The two files are in the current directory. Save the CSV as `predictions.csv` in that directory.

### Response

I’ll summarize the labeled crashes and check how many distinct test profiles there are before making severity decisions.

The training data shows the clearest differences by vehicle type and whether a cross street was recorded. I’ll use those patterns to judge groups of similar crashes, with road class and time helping on closer calls.

Saved [predictions.csv](../../results/testing/direct_llm_predictions.csv) and verified that it contains exactly `row_id,prediction` with one binary prediction for each of the 12,834 unique test IDs. There are 3,845 predictions of `1` and 8,989 of `0`.

I made one judgment for each of 392 crash profiles, grouping rows by vehicle type and count, street information, road class, and time. The decision table records those judgments. The expansion script copies each judgment to the matching test IDs and can reproduce the training counts with `--summary`.

## Testing-stage sessions (Yifu)

- Model: OpenAI Codex (GPT-6.2 SOL)
- Interface: Codex, new session, no files, web search off
- Date: 2026-12-16

### T1. Evaluation plan for the held-out test set

#### Prompt

We are finishing a binary classification project on NYC motor vehicle collisions from 2025 (85,559 crashes, 417 features after integration with roadway and weather data). Target: 1 if at least one person was injured or killed (43.7% of crashes), else 0. The casualty-count columns used to build the target are removed from the features.

We split the data once, stratified, into 70% train / 15% validation / 15% test (seed 42). All data preparation and model selection used train and validation only. The baseline is a class-balanced logistic regression at a 0.5 threshold; its validation F1 (positive class) is 0.586. Predicting 1 for every crash gives F1 0.609 on validation.

Propose a plan to evaluate the frozen final model on the held-out test set and to compare it with the baseline. Cover: which metrics to report, how to show whether the difference from the baseline is real or noise, what checks would reveal data leakage, and what mistakes to avoid at this stage.

#### Response

1. Freeze the evaluation setup
Before opening the test results, record the final model, preprocessing pipeline, decision threshold, positive-class definition, and comparison baselines. The threshold must be the one selected using training/validation data; do not choose a new threshold from test performance.

Score the same held-out test rows with the final model and the class-balanced logistic regression baseline at 0.5. It is also useful to include the “predict 1 for every crash” rule as a simple reference: it already beat the logistic baseline’s validation F1, so that baseline alone may not be hard to beat.
2. Report performance at the frozen threshold
For each model, report:
- The confusion matrix and positive-class precision, recall, and F1. Include the test-set support and positive-class prevalence.
- Specificity, balanced accuracy, and ordinary accuracy, so the results show both classes’ performance.
- PR-AUC (average precision) and ROC-AUC as threshold-independent measures. PR-AUC is especially useful here because it reflects performance on the positive class and depends on prevalence.
- If predicted probabilities matter, report log loss or Brier score and a calibration plot.
Show the final model’s metrics alongside the logistic baseline’s, with absolute differences. Keep threshold-based metrics tied to the frozen threshold; a separate test-set threshold sweep would turn the test set into model-selection data.
3. Estimate whether the difference could be test-sample noise
Because both models predict the same crashes, compare them paired, not as if they were evaluated on independent samples. A practical approach is a paired bootstrap: repeatedly resample test rows, calculate each metric for both models on each resample, and form a confidence interval for the difference, especially the F1 difference. Stratifying resamples by true class can help preserve the test set’s class mix. Report the interval and the estimated difference, not just a p-value.

McNemar’s test can compare the models’ paired error rates, but it does not test whether their F1 scores differ. Treat any interval or significance result as evidence about sampling uncertainty on this test set, not proof that one model will be better in every future setting. Also judge whether the size of the difference matters for the project’s intended use.
4. Audit for leakage and split problems
Check the pipeline and data construction for:
- Target leakage: casualty counts and direct derivatives are excluded from features; inspect for other fields that encode injury outcomes or are recorded after a crash.
- Preprocessing leakage: imputers, encoders, scalers, feature selection, and resampling were fit using training data only. Validation and test data were not used to fit or select anything.
- Join leakage: roadway and weather joins use the correct crash location and time; joins do not duplicate crashes, attach future observations, or use fields created after the event.
- Split contamination: duplicate or near-duplicate crashes, repeated records for the same event, or other linked observations do not appear across splits in a way that makes the test unrealistically easy.
- Feature availability: every input would actually be available at the time the model is meant to make its prediction.
If the intended use is prediction on future crashes, a random split may not estimate that scenario well. Say so clearly; a time-based evaluation would be a separate design, not something to create by tuning against this test set.
5. Avoid these mistakes
Do not change the model, threshold, features, or preprocessing after seeing test results and then continue to call the same set “held out.” Do not report only accuracy or only the best-looking metric, omit class support, or claim that a small metric difference proves a meaningful improvement. If test results motivate changes, make them using training/validation data and reserve a genuinely untouched set—or a new future data period—for the next final evaluation.

### T2. Critique of the Claude plan

Same session as T1. Claude's T1 answer, recorded in [claude.md](claude.md#t1-evaluation-plan-for-the-held-out-test-set), was pasted after the prompt.

#### Prompt

Here is another assistant's evaluation plan for the same project. Identify anything that is wrong, risky for test-set integrity, or missing, and say which plan you would follow and why.

[Claude T1 answer pasted here]

#### Response

The other plan is mostly sound, but I would not follow it as written. I’d keep the paired comparison and leakage checklist, while tightening the rules around test-driven decisions.

The main test-integrity risk is in the leakage section: it proposes scoring suspicious features on their own and retraining without them. If those decisions use test results, the test set has become part of model selection. Do that investigation using training/validation data. If the test results reveal a real leakage problem, disclose it; after fixing the pipeline, use a new untouched test set or future data for a fresh final evaluation.

A few other points:
- Choose the primary metric before looking at test results. The plan suggests PR-AUC unless F1 was already the selection metric. Since the project’s stated comparison is based on positive-class F1, I’d make F1 primary unless the project had already chosen another metric. PR-AUC is a useful secondary metric; adopting it now because it seems preferable could become post-hoc metric selection.
- The bootstrap is reasonable, but stratify by outcome to preserve the test set’s class mix. The suggested whole-day resampling is a possible sensitivity analysis, but it needs a clear sampling design; it is not automatically a better estimate.
- Keep comparisons and uncertainty intervals in view together. The final model, logistic regression at 0.5, and all-positive rule are sensible references. A validation-tuned logistic threshold can also be informative if chosen before test evaluation, but label it as a separate comparator. Avoid highlighting whichever comparison looks best after seeing the test results.
- Clarify the final fit before scoring. Refitting on train plus validation can be appropriate if the model and fitting procedure are already fixed; the test set must not guide that choice. State exactly which fitted model is being evaluated.
- A shuffled-label check is limited. A near-chance result can catch some pipeline problems, but it does not rule out leakage. Run diagnostic checks without using the test results to revise the model and then claim the same test score as an untouched final evaluation.
- The probability metrics need careful interpretation. The stated constant-prediction Brier reference is about 0.246 at 43.7% prevalence, and the all-positive F1 is about 0.609. Those are useful checks. Class weighting can affect calibration, but assess calibration on validation data or with a prespecified method, not by fitting calibration on the test set.
I would report the frozen-threshold confusion matrix, positive-class precision/recall/F1, specificity, balanced accuracy, and the comparison with both reference rules. Add PR-AUC and ROC-AUC; include probability calibration metrics if calibrated probabilities matter. Use a paired bootstrap on the same test crashes to estimate the metric differences and confidence intervals. McNemar’s test can supplement this for paired error rates, but it does not test an F1 difference.

The other plan’s warning about interpreting a random split within 2025 as evidence of future-year performance is right. Overall, follow its evaluation structure, but keep test-driven feature checks, retraining, and metric selection out of the workflow.

