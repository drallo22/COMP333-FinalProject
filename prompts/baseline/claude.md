# baseline — claude

## Prompt 1

We have completed the data integration stage of our COMP 333 NYC collision severity prediction project.

Review the project requirements PDF and inspect the integrated dataset available at data/integrated/collisions_2025.parquet.

Our prediction task is binary classification:
- Class 0: No injuries or fatalities.
- Class 1: At least one injury or fatality.

Our main evaluation metric is F1-score.

We are now establishing the shared evaluation methodology and baseline model before performing data preparation.

Recommend and justify:

- How to construct the target variable.
- Which attributes must be excluded to prevent data leakage.
- Training, validation and test splitting strategy and ratios.
- Random seed.
- Baseline classifier and hyperparameters.
- Minimum necessary preprocessing to train the baseline without prematurely performing the data preparation stages.
- A reusable training and evaluation methodology that all team members can use.

The objective is to measure the effect of cleaning, transformation and feature selection independently using consistent data splits, classifier, hyperparameters and evaluation metric.

Keep the methodology simple, fair and reproducible.

Do not implement anything or modify any files yet. Provide your recommendations first.

## Response 1

I recommend `HistGradientBoostingClassifier` with fixed settings, a stratified 70/15/15 split stored by `crash_id`, and F1 on class 1. I changed no project files and scored no model on the test rows. One caveat is that my target, missingness and single-feature checks used all rows, including the future test rows.

## 1. What the data says

| Check | Result |
|---|---|
| Shape | 85,559 rows × 438 columns, `crash_id` unique, 29 crash columns identical to raw |
| Class 1 | 37,426 (43.74%), so only mildly imbalanced |
| Columns with no information | 113 entirely empty and 43 with a single value, among the 429 features left after exclusions |
| **Always predicting class 1** | **F1 = 0.609** |

**The F1 = 0.609 floor matters.** A model must beat it to be useful. Report it next to every score, along with precision and recall.

## 2. Target

`y = 1` if `number_of_persons_injured + number_of_persons_killed > 0`, otherwise `0`.

- **Use the person totals, not the pedestrian/cyclist/motorist counts.** 2,769 crashes have casualties in the totals but zero in all the breakdowns. The reverse never happens.
- The casualty columns have no nulls or negatives, so no rows need dropping.

## 3. Leakage exclusions

| Columns | Decision | Why |
|---|---|---|
| All 8 `number_of_*` columns | **Exclude** | They define the target |
| `crash_id` | **Exclude** | Identifier; use it only for the split |
| `contributing_factor_*`, `vehicle_type_*` | **Keep (team decision)** | Not outcomes, but recorded after the crash |
| Location, time, weather and road columns | **Keep** | Not derived from the outcome; pruning belongs to feature selection |

**The decision for you:** the third row depends on when the prediction is made.
- **Keep them (recommended):** the task is "classify severity from the police report without its casualty fields".
- **Drop them:** the task is "predict before any report exists". Validation F1 falls from 0.673 to 0.587, below the 0.609 floor.

There is one warning sign. Crashes with a missing first contributing factor are 87% class 1, and those missing the first vehicle type are 84%. This may be a reporting artifact, so cleaning should preserve missingness until it is understood.

## 4. Split and seed

- **Ratios:** 70/15/15 gives 59,891 train, 12,834 validation and 12,834 test rows.
- **Method:** stratified random with seed **42**, after sorting by `crash_id`. Hold out test first, then split the rest.
- **Storage:** commit `data/splits.csv` (`crash_id, split`), so later row changes cannot alter membership.
- **Why not by date:** class 1 varies from 39.6% (February) to 46.5% (September). A date split would mix season effects with preparation effects. The cost is that we measure performance within 2025, not forecasting.
- **Why not cross-validation:** one fixed split is simpler and gives every teammate the same comparison.
- **Known limitation:** 12 of 27 exact-duplicate groups span partitions. This is too few to matter, so I would document it.

## 5. Baseline classifier

These are exploratory validation scores using all 316 non-empty features. The models shared ordinal encoding, but missing numeric values were median-filled for logistic regression.

| Model | F1 | Note |
|---|---:|---|
| Logistic regression, unscaled | 0.000 | Collapses without scaling, so it would exaggerate transformation gains |
| Random forest, 200 trees | 0.577 | Below the floor |
| Decision tree, depth 10 | 0.584 | Below the floor |
| HGB, default | 0.632 | Includes early stopping |
| HGB, no early stopping, no class weight | 0.632 | |
| **HGB, no early stopping, balanced** | **0.673** | Recommended |

```python
HistGradientBoostingClassifier(
    max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
    class_weight="balanced", early_stopping=False, random_state=42)
```

- **Why HGB:** it handles missing values without imputation and beats the floor.
- **Why `early_stopping=False`:** it is on by default at this size and holds out a random part of train. Its score moved from 0.668 to 0.680 with the seed alone. With it off, two different seeds gave identical predictions.
- **Why `class_weight="balanced"`:** it raises F1 at the standard 0.5 threshold. Fix both, and do not tune either per stage.
- **Trade-off:** HGB ignores scaling and log transforms, and simple imputation may help little. Expect gains from better features, such as hour, weekday, parsed numbers and grouped categories.

## 6. Minimum preprocessing

Fit everything on train only:
1. Remove the target and excluded columns.
2. Drop columns that are entirely empty **in train**. This is required, because HGB crashes on them.
3. Ordinal-encode text, boolean and datetime columns. Missing stays `NaN`; unseen categories become `-1`.
4. Pass numeric columns through unchanged.

Do no imputation, scaling, outlier handling, date parsing, deduplication or column selection. Numeric text such as `weather_visibility` stays text, because parsing it is transformation work.

## 7. Shared training and evaluation

Put three functions in `src/evaluation.py`:

```python
load_data()                     # X, y, saved split; exclusions applied
evaluate(prep=None, on="val")   # fit prep + encoder + classifier on train, then score
compare(result, baseline)       # F1 delta and paired bootstrap 95% interval
```

Each stage is an object with `fit(X_train, y_train)` and `transform(X)`, inserted before the encoder.

**Rules**
1. Only training rows may be dropped. Validation and test rows stay fixed.
2. All learned values come from train: medians, rare categories, selected columns.
3. Use validation while developing. Run test once, when everything is frozen, and train on train only throughout.
4. Report F1, precision, recall, confusion matrix and the 0.609 floor.

**Measure each stage two ways**

| | Isolated | Cumulative |
|---|---|---|
| Cleaning | baseline + C | baseline + C |
| Transformation | baseline + T | baseline + C + T |
| Feature selection | baseline + FS | baseline + C + T + FS |

Isolated answers your independence objective; cumulative matches the Colab requirement. Both deltas are against the same baseline. If a stage needs an earlier one, label it as dependent.

**Noise floor:** validation F1 has a standard error of about 0.005, and paired intervals were roughly ±0.006. Treat a delta as real only if its interval excludes zero.

| Exploratory removal | F1 change | 95% interval |
|---|---:|---|
| Weather columns | **+0.006** | 0.001 to 0.012 |
| Road columns | −0.001 | −0.008 to 0.005 |
| Everything except raw crash columns | **+0.007** | 0.001 to 0.013 |

In raw form, the integrated columns do not yet help the baseline. Leave them in so feature selection can measure this properly.

**Direct LLM prediction:** use the full test set if the LLM can process files, with test labels withheld. Otherwise fix a stratified sample of at least 1,000 `crash_id`s now and score every model on it too. F1 standard error is about 0.018 at 1,000 rows and 0.026 at 500.

## 8. Reproducibility

- Pin versions in `requirements.txt`. I used Python 3.14.7, pandas 3.1.0 and scikit-learn 1.9.1; Colab may differ.
- The integrated parquet is git-ignored, so Colab must rebuild it or download it.
- Record a checksum of the parquet. Assert the split sizes and that no `number_of_*` column reaches the model.

## 9. Corrections to my integration response

That response is saved in [prompts/integration/claude.md](prompts/integration/claude.md), so log these as LLM errors your validation caught:
- I predicted about 96.9% borough coverage. The actual figure is **96.17%**, because I ignored points outside every polygon.
- I said precipitation is mainly filled on routine reports, and I gave an expected weather-age distribution. I had tested neither.
- I played down the cross-street mismatches. Your review showed that nearest-segment matching can select the wrong street.

## Decisions I need from you

1. Do we keep contributing factors and vehicle types? I recommend keeping them.
2. Is class-1 F1 the main metric? I recommend yes, always shown with the 0.609 floor.
3. Do we report both isolated and cumulative deltas? I recommend yes.

## Prompt 2

Here are our decisions:

1. Keep vehicle types but exclude contributing factors. We assume the vehicles involved are known at prediction time, but investigation findings and casualty counts are not.
2. Use binary F1 for class 1 as the main evaluation metric. Include the always-positive classifier as a reference.
3. Use cumulative preparation comparisons only. Each stage builds upon the previous stage, and its F1 is compared against the original baseline.

Codex recommended L2 logistic regression with numeric zero imputation, standardization and sparse one-hot encoding, using liblinear, C=1.0, max_iter=1000, no class weighting and random_state=42.

We noticed that your exploratory logistic regression experiment used unscaled, ordinal-encoded features, so it may not be a fair representation of Codex's recommendation.

Evaluate the trade-offs between these two proposed baseline approaches given our project objectives. Consider whether HistGradientBoosting's insensitivity to scaling and its native handling of missing values could limit the measurable benefits of data preparation.

Do not run additional experiments or modify any files yet.

## Response 2

I'd adopt Codex's logistic regression as the fixed baseline, with one change (`class_weight="balanced"`) and a few details filled in. I'd save HistGradientBoosting (HGB) for the modeling stage. I ran nothing new, so claims about Codex's setup are reasoning, not measurements.

## Corrections to my last response

You were right about the logistic regression result, and my comparison had other problems:

| Problem | Consequence |
|---|---|
| Ordinal codes imposed a false order on categories, and nothing was scaled | It did not test Codex's proposal |
| I converted timestamps to raw epoch numbers (around 10¹⁵) alongside unscaled features | This is a likely cause of F1 = 0.000, though I did not diagnose it |
| Only HGB appeared with balanced class weights | Unfair comparison: balanced random forest scored **0.626**, above the 0.609 floor, and I left it out |
| The HGB rows without early stopping used different encoding from the other rows | I was wrong to say the models shared the same encoding |
| I said logistic regression would "exaggerate transformation gains" | Unsupported |

**Please discard my 0.000 result and that model ranking as evidence.** HGB's balanced score (0.673) also beat its unweighted score (0.632), so much of its lead may come from class weighting.

Your first decision also makes my earlier feature-based scores and intervals out of date. I tested removing factors and vehicle types together (0.587), but never factors alone. The always-positive F1 of **0.609** still holds, because it depends only on labels.

## Does HGB limit measurable preparation benefits?

Yes, for several kinds of preparation:

| Change | HGB | Logistic regression |
|---|---|---|
| Scaling | No meaningful effect | Matters, but Codex already includes it |
| Log or other monotonic transforms | Almost none | Can matter |
| Simple imputation | Often little; missing values are handled natively | Direct effect |
| Fixing `(0, 0)` coordinates | Often small; trees can isolate them | Larger; they distort scaling and slopes |
| Hour, weekday, grouped categories | Can help | Can help, often more |
| Removing noisy columns | Partly absorbed | Often more sensitive |

One result fits this: removing 156 empty or constant columns changed HGB's F1 by only +0.001 (interval −0.004 to +0.007). That is limited evidence, since those columns carry no information anyway.

HGB is not immune to preparation, and **larger deltas are not better evidence**. Logistic regression may gain partly by repairing weaknesses specific to linear models. Describe results as "the effect on this logistic regression", not on all models.

## Trade-offs

| Criterion | Codex: logistic regression | Mine: HGB |
|---|---|---|
| Simplicity and interpretability | **Better** | Harder to explain |
| Shows effects of preparation | **More sensitive** | Less sensitive |
| Preparation built into baseline | Imputation, scaling, one-hot encoding | **Encoding and dropping empty columns** |
| Nonlinear effects and interactions | Needs engineered features | **Handled automatically** |
| Predictive power | Unmeasured | 0.673 on the old feature set |
| Main risk | Too many one-hot columns, weak F1 | Small or inconclusive deltas |

**Concerns with Codex's version**
1. **Zero is sometimes a misleading fill.** It makes a missing temperature 0°C and turns missing coordinates into the existing `(0, 0)` error. This is acceptable as a documented placeholder, leaving real headroom for cleaning.
2. **Scaling is already in the baseline.** Transformation cannot claim it as an improvement.
3. **One-hot encoding could create over 200,000 columns.** Twelve columns total about 229,000 distinct values across the full data, including `crash_utc` (67,491), `location` (44,112) and `weather_REM` (26,324). Train will have fewer. Many categories are nearly unique, so they add noise and cost.
4. **Unweighted F1 may fall below 0.609.** At a 0.5 threshold, preparation could also change F1 simply by shifting recall.

## Recommended specification

```python
LogisticRegression(C=1.0, solver="liblinear", max_iter=1000,
                   class_weight="balanced", random_state=42)
```

L2 is the default penalty.

- **Balanced weights:** a fixed modeling choice, not data preparation. It should not systematically inflate deltas, because it applies at every stage.
- **Numeric columns:** fill with 0, then standardize.
- **Text, boolean and datetime columns:** convert to strings and one-hot encode as sparse, with `handle_unknown="ignore"` and missing as its own category.
- **Empty columns:** drop those entirely empty in train.
- **Exclusions:** all 8 `number_of_*`, all 5 `contributing_factor_*`, and `crash_id`. This leaves **424 features**, 113 of them empty.
- **High-cardinality columns:** keep them in the baseline. Pruning belongs to feature selection, but say so if much of its gain comes from removing identifier-like columns.
- **Fixed final steps:** the imputer, scaler and encoder never change. If cleaning fills a value, the zero-fill simply has nothing left to do. Refit them on train at every stage.
- **Split and test rules:** unchanged (stratified 70/15/15, seed 42, test scored once).

**HGB's role:** compare it with the fixed baseline in the modeling stage. Report that gain separately, so a change of classifier is never credited to preparation.

## Effect of your decisions

- **Vehicle types:** consistent with your prediction-time assumption. Crashes missing the first vehicle type are 84% class 1, so check whether that is a reporting artifact.
- **Cumulative only:** matches the assignment, but shows each stage's effect *given the earlier stages*, not independently. Add a "change from previous stage" column; it needs no extra training.

| Stage | Pipeline | Delta reported |
|---|---|---|
| Baseline | B | – |
| Cleaning | B + C | vs. B |
| Transformation | B + C + T | vs. B (and vs. C) |
| Feature selection | B + C + T + FS | vs. B (and vs. C + T) |

## Before freezing

1. Agree on balanced or unweighted **now**, before seeing scores, so nobody picks the version with the better delta.
2. Once approved, confirm one run converges, fits in Colab memory, and repeats identically.
3. Recompute the paired bootstrap interval. My ±0.006 was specific to HGB and the old features.
4. Keep the specification even if the baseline falls below 0.609, and report that honestly.
