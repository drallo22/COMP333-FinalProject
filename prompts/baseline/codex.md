# baseline — codex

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

I recommend a **70% train / 15% validation / 15% test split stratified by the binary target**, with **L2 logistic regression** as the baseline and **F1 for class 1** as the shared metric. Freeze the split IDs, model settings, and prediction threshold before anyone starts a preparation experiment.

The course requires a baseline before data preparation, a score difference from that baseline after each preparation step, and a final comparison with direct LLM predictions on the same held-out records. :codex-file-citation{path="/Users/davidrallo/Documents/COMP333-FinalProject/comp333-course-project (1).pdf" purpose="source"}

**Target and leakage.** Set `y = 1` if `number_of_persons_injured > 0` **or** `number_of_persons_killed > 0`. Otherwise set `y = 0`. Use the overall counts to define the label consistently. Both are complete and nonnegative in the current export.

| Class | Definition | Collisions |
|---|---|---:|
| 0 | No recorded injuries or fatalities | 48,133 (56.26%) |
| 1 | At least one recorded injury or fatality | 37,426 (43.74%) |

Assume the prediction is made once a collision’s time and location are known, before casualty or investigation details are available. Under that assumption:

- **Exclude all eight casualty-count fields**, covering overall, pedestrian, cyclist, and motorist injuries and deaths. Exclude the derived target and any future features derived from those counts. This applies to direct LLM prediction inputs too.
- **Exclude all five `contributing_factor_vehicle_*` fields and all five vehicle type fields.** These are crash report details whose availability at the chosen prediction point hasn’t been established.
- **Use `crash_id` only for splits and joining predictions back to records.** Drop opaque roadway record IDs such as `road_OBJECTID`, `road_Id`, `road_ROUTE_ID`, and `road_DOT_ID` from the shared feature set. They can help the model memorize records or segments. They do not directly reveal the outcome.
- **Use only context available as of the crash.** Keep the preceding weather join. Before using the roadway inventory’s `road_AADT_Current_Estimate`, verify that its vintage is appropriate for 2025. The export does not establish that date.

**Splits and reproducibility.** Sort by `crash_id`, then use seed **42** for a stratified 70/30 split. Split the remaining 30% in half, again stratified and using seed 42. That gives approximately 59,891 training, 12,834 validation, and 12,834 test records. Save a `crash_id → split` manifest once and verify that each ID appears exactly once. Everyone should reuse that manifest rather than regenerate it. A random split estimates performance on held-out crashes from the same 2025 population. It can put crashes from the same road or weather episode in multiple splits, so it does not measure how well the model generalizes to a future year.

**Baseline and minimum preprocessing.** Use scikit-learn logistic regression with **L2 regularization, `solver="liblinear"`, `C=1.0`, `max_iter=1000`, `class_weight=None`, `random_state=42`**, and a fixed **0.50 probability threshold**. Logistic regression gives the team a simple, repeatable baseline that accepts sparse encoded features. With 43.74% positive examples, start without class weighting or resampling. Pin the package versions once the team verifies the baseline runs. [Scikit-learn LogisticRegression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

The export has mixed types and **113 entirely missing columns**, so the model needs a small input conversion step. Fill numeric missing values with a fixed `0` placeholder and scale numeric values using training statistics. Treat strings, codes, booleans, and raw date/time values as categories, using a dedicated missing category and sparse one-hot encoding that ignores unseen categories. Keep even all-null columns in this baseline conversion. Leave outlier treatment, category grouping, engineered time features, and feature selection for their own experiments. Fit all learned parts of the conversion on training data only. [Scikit-learn OneHotEncoder documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)

**Shared evaluation workflow.** Give everyone the same dataset snapshot, target rule, predictor exclusions, split manifest, input conversion, and model settings. Fit the baseline on train and score it on validation using binary F1 with `pos_label=1`. Then run three independent comparisons against that same baseline:

| Run | Change compared with the baseline |
|---|---|
| Cleaning only | Apply the proposed cleaning rules |
| Transformation only | Apply the proposed transformations |
| Feature selection only | Apply the proposed selection method, fitted on training data |

Keep the validation rows and labels fixed across runs. Refit the same classifier from scratch each time and report **validation F1 and ΔF1 = experiment F1 − baseline F1**. Precision, recall, and the confusion matrix can explain why F1 moved. After the team freezes its decisions, evaluate the baseline, final pipeline, and direct LLM predictions on the same test IDs using the same positive-class F1. Keep test labels out of model fitting, prompt examples, and decisions about which experiments to keep.

## Prompt 2

We reviewed both Codex's and Claude's baseline recommendations. After Claude critiqued Codex's approach, both LLMs agreed that logistic regression is an appropriate fixed baseline. We decided to adopt Codex's approach with Claude's recommendation of balanced class weights.

Our final shared methodology is:

- Binary target: at least one injury or fatality.
- Stratified 70/15/15 train/validation/test split.
- Random seed 42, sorting by crash_id before splitting.
- Save the split assignments in data/splits.csv.
- Binary F1 for class 1.
- Fixed probability threshold of 0.5.
- Exclude all casualty counts, contributing factors, crash identifiers and opaque roadway record identifiers.
- Retain vehicle types and remaining eligible predictors. Flag any temporal availability or potential leakage concerns before including questionable fields.
- Use cumulative preparation comparisons against the original baseline.

Use LogisticRegression with L2 regularization, solver="liblinear", C=1.0, max_iter=1000, class_weight="balanced" and random_state=42.

For minimum technical preprocessing:
- Drop entirely empty columns based on training data.
- Fill missing numeric values with zero and standardize numeric features.
- Convert categorical and datetime values to strings and use sparse one-hot encoding with a dedicated missing category and handle_unknown="ignore".
- Fit all learned preprocessing on training data only.

Implement and execute the baseline in results/baseline/comparison.ipynb.

Report:
- Target distribution and split sizes.
- Excluded predictors and justification.
- Duplicate records across splits and any leakage concerns.
- Number of features before and after encoding.
- Baseline validation F1, precision, recall and confusion matrix.
- Always-positive classifier validation results.
- Training time, memory requirements and convergence warnings.

Verify reproducibility and ensure the implementation is practical for Google Colab.

Do not evaluate on the test set, tune hyperparameters, perform additional data preparation or modify the final pipeline notebook yet.

Keep the implementation simple.

## Response 2

Implemented and ran the agreed baseline in [comparison.ipynb](/Users/davidrallo/Documents/COMP333-FinalProject/results/baseline/comparison.ipynb) and saved the shared assignments in [data/splits.csv](/Users/davidrallo/Documents/COMP333-FinalProject/data/splits.csv). **Balanced logistic regression scored 0.585846 validation F1, below the always-positive reference at 0.608630.** The logistic regression score remains the baseline for cumulative preparation comparisons.

| Split | Class 0 | Class 1 | Total |
|---|---:|---:|---:|
| Train | 33,693 | 26,198 | 59,891 |
| Validation | 7,220 | 5,614 | 12,834 |
| Test | 7,220 | 5,614 | 12,834 |
| **Total** | **48,133** | **37,426** | **85,559** |

Class 1 represents **43.74%** of records. No crash ID appeared in multiple splits. There were 27 repeated source rows beyond the first occurrence when ignoring crash ID, and 15 distinct groups of identical recorded crash fields spanned splits. These may be separate collisions, so the agreed split assignments were retained.

| Validation model | F1 | Precision | Recall | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced logistic regression | 0.585846 | 0.593887 | 0.578019 | 5,001 | 2,219 | 2,369 | 3,245 |
| Always positive | 0.608630 | 0.437432 | 1.000000 | 0 | 7,220 | 0 | 5,614 |

The notebook excludes casualty counts, contributing factors, and crash and opaque roadway IDs. It also excludes three traffic estimates with undocumented reference years. Vehicle types are retained as agreed, with the assumption that they’re available at prediction time. The roadway inventory’s effective date is undocumented, and the weather timestamps establish observation time but not publication time.

After exclusions, **417 predictors** remained. Dropping 113 columns that were entirely empty on training reduced that to **304**, which encoded to **168,196 sparse features**. Training encoding took **2.31 s** and model fitting took **21.67 s**, with **6 solver iterations and no convergence warnings**. The sparse training and validation matrices used **208.6 MiB** and **44.5 MiB**. Peak process memory was **2.3–2.6 GiB** across the two local runs.

An independent run reproduced the split assignments, every validation prediction, and all reported scores. The test set was left unscored, and the final pipeline notebook was unchanged.

## Prompt 3

We accept the verified logistic regression baseline with validation F1 = 0.585846. Do not change the classifier, hyperparameters, predictor exclusions, preprocessing methodology or split assignments.

Extract the shared data preparation, splitting, training and evaluation logic from results/baseline/comparison.ipynb into src/evaluation.py.

Provide simple reusable functions that teammates can use to:

- Load the integrated dataset, construct the target and apply the agreed predictor exclusions.
- Retrieve the fixed train, validation and test partitions using data/splits.csv.
- Train the fixed baseline classifier on their prepared training features and labels.
- Evaluate predictions on the validation set.
- Report F1, precision, recall, confusion matrix and the difference from the original baseline F1.

The framework must support cumulative cleaning, transformation and feature selection without introducing data leakage. All learned preprocessing must be fitted on training data only.

Add concise usage instructions and a practical example for teammates to src/README.md.

Verify that the reusable implementation reproduces the existing baseline validation predictions and scores exactly.

Do not tune the model, change the split assignments, score the test set or conduct additional experiments.

## Response 3

Added [src/evaluation.py](/Users/davidrallo/Documents/COMP333-FinalProject/src/evaluation.py) and a runnable example in [src/README.md](/Users/davidrallo/Documents/COMP333-FinalProject/src/README.md). Teammates can load the eligible predictors and target, retrieve the fixed splits, fit the baseline with training-only preprocessing, and report validation F1, precision, recall, the confusion matrix, and ΔF1.

I reran the original notebook and the extracted implementation independently. They produced **identical probabilities and class predictions for all 12,834 validation crashes**. Validation F1 was **0.585846**, precision was **0.593887**, recall was **0.578019**, and **ΔF1 was exactly 0**. The confusion matrices matched too.

The baseline notebook and split manifest are unchanged. The test set was left unscored.

## Prompt 4

Simplify our shared splitting methodology by removing the dependency on data/splits.csv.



The existing get_split_ids() function in src/evaluation.py already regenerates the deterministic splits. Retain that exact splitting algorithm, sorting by crash_id and using stratified 70/15/15 splitting with seed 42.



Before deleting splits.csv, verify that the generated split assignments and ordering exactly match the existing verified splits.



Update:

- src/evaluation.py
- notebooks/final_pipeline.ipynb
- results/baseline/comparison.ipynb
- All relevant README and findings documentation.

Remove data/splits.csv once verification is successful.



Verify that the baseline reproduces the exact same validation predictions and F1 of 0.5858458205452247.



Ensure teammates generate their splits from the original integrated dataset before applying any data preparation.



Do not change any other aspects of the methodology, classifier, preprocessing or integration. Do not score the test set or modify historical LLM prompt logs.

## Response 4

Removed `data/splits.csv` after verifying that the regenerated splits matched **all 85,559 assignments and the exact row order within each split**.

Both notebooks ran without the CSV and reproduced all **12,834 validation predictions** and the exact F1 of **0.5858458205452247**. The shared code and docs now direct teammates to generate the stratified 70/15/15 splits from the full original integrated dataset, sorted by `crash_id` with seed 42, before applying any data preparation.

The classifier, preprocessing, integration, and historical prompt logs are unchanged. The test set was left unscored.