# Baseline — Findings

## LLM Comparison

| Aspect | Codex | Claude |
|---|---|---|
| Target | Binary injury or fatality | Binary injury or fatality |
| Data split | Stratified 70/15/15 | Stratified 70/15/15 |
| Random seed | 42 | 42 |
| Evaluation metric | Binary F1 | Binary F1 |
| Initial classifier | Logistic regression | HistGradientBoosting |
| Class weights | None | Balanced |
| Categorical encoding | One-hot | Ordinal |
| Missing numeric values | Zero imputation | Native missing-value handling |
| Preparation comparisons | Independent | Independent and cumulative |

We asked Claude to review Codex's proposal because its first comparison used unscaled numbers and ordinal encoding for logistic regression. Codex had recommended scaling and one-hot encoding. Claude agreed that its first run hadn't tested that setup and suggested using Codex's baseline with balanced class weights.

## What we decided

We chose logistic regression because we wanted one simple model to use across cleaning, transformation, and feature selection. We took Claude's suggestion to use balanced class weights and fixed them before running the baseline. We left HistGradientBoosting as an option for the modeling stage.

We kept vehicle types because we assume we'll know which vehicles were involved when we make a prediction. We dropped contributing factors because finding the cause of a crash can take more time. We used casualty counts to build the label and excluded them from the predictors. We also dropped record IDs and traffic estimates with no documented reference year.

We use the same splits across the team. Each preparation stage builds on the previous one, and we compare each validation F1 with the original baseline.

We first saved the split assignments in a CSV so everyone would use the same rows. We removed it after checking that the shared function reproduced every assignment and the original order within each split.

## Final Methodology

- Class 0: No injuries or fatalities.
- Class 1: At least one injury or fatality.
- Stratified 70/15/15 train, validation and test split.
- Sort by `crash_id` and use seed 42 for both stratified split steps.
- Evaluation metric: Binary F1 for class 1.
- Prediction threshold: 0.5.
- Classifier: L2 logistic regression with liblinear, C=1.0, max_iter=1000 and balanced class weights.

To get the data into a form logistic regression can use, we drop columns that are empty in training, fill missing numeric values with zero, scale the numbers, and one-hot encode categories into a sparse matrix. We fit the preprocessing on training rows only.

## Validation

The integrated dataset contains 85,559 collisions, divided as follows:

| Split | Class 0 | Class 1 | Total |
|---|---:|---:|---:|
| Training | 33,693 | 26,198 | 59,891 |
| Validation | 7,220 | 5,614 | 12,834 |
| Test | 7,220 | 5,614 | 12,834 |

Generate the split IDs from the original integrated dataset before any data preparation. We checked all 85,559 generated assignments against the former CSV and each split's row order against the verified run before removing the file. Rerunning the notebooks without the CSV reproduced every validation prediction and the exact F1 of 0.5858458205452247.

The classifier converged in six solver iterations without convergence warnings. The test set was not scored.

## Results

| Validation model | F1 | Precision | Recall |
|---|---:|---:|---:|
| Logistic regression | 0.585846 | 0.593887 | 0.578019 |
| Always-positive classifier | 0.608630 | 0.437432 | 1.000000 |

After predictor exclusions, 417 attributes remained. Removing 113 entirely empty training columns reduced this to 304 attributes, which produced 168,196 sparse encoded features.

Model fitting took approximately 22 seconds locally.

Logistic regression had higher precision but missed 2,369 positive validation cases, so its F1 was lower than the always-positive reference. We kept the settings we agreed on before the run so every preparation stage would have the same starting point.

## Comparing teammates' runs

A teammate's cleaning notebook recorded an uncleaned baseline F1 of 0.5859734633089629. Its confusion matrix had one more true positive than the reference run. The cause is still unconfirmed. The reference used Python 3.14.7, while that notebook records Python 3.12.1.

We pinned the libraries used for the verified run and removed the exact-F1 assertion. Each run calculates its uncleaned baseline once and uses that score for later preparation deltas. Diagnostic checksums and validation probabilities let us investigate differences between teammates. The scores above record the original experiment.

## Limitations

- High-cardinality categorical attributes resulted in a large encoded feature space.
- Fifteen groups of identical recorded crash fields appeared across different splits. These may represent separate collisions, so the split assignments were retained.
- Random splitting measures generalization within the 2025 collision population rather than future years.
- The roadway inventory's effective date remains undocumented.
- Weather observation timestamps do not establish when those observations became available.
- The baseline already fills missing numeric values with zero, scales numeric features, and encodes categories so the classifier can train. Later F1 changes measure what the preparation stages add to this starting point.
