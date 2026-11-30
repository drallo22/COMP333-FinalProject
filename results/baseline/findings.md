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

After reviewing both recommendations, we asked Claude to critique Codex's approach. Claude acknowledged that its initial logistic regression experiment was not a fair comparison because it used unscaled numerical features and ordinal encoding.

Claude subsequently recommended adopting Codex's logistic regression approach with balanced class weights and leaving HistGradientBoosting for the modeling stage.

## Human Decisions

We selected logistic regression as our fixed baseline because it is simple, interpretable and suitable for measuring the effects of data preparation.

We adopted balanced class weights on Claude's recommendation and fixed them before running the baseline. We use positive-class F1 to measure performance.

We retained vehicle types because we assume the vehicles involved are known at prediction time. We excluded contributing factors because they may require further investigation.

We also excluded casualty counts, record identifiers and traffic estimates with undocumented reference years.

We decided to perform cumulative preparation comparisons rather than independent experiments. Each preparation stage builds on the previous stage, while its improvement is measured against the original baseline.

Initially, we stored split assignments in a CSV file to ensure consistency across preparation stages. Upon reviewing the implementation, we determined that this file was redundant because the shared splitting function already generated reproducible assignments using sorted collision IDs, stratification and a fixed random seed of 42.

We removed the CSV dependency to simplify the implementation. All split assignments, validation predictions and baseline evaluation scores were verified to remain unchanged.

## Final Methodology

- Class 0: No injuries or fatalities.
- Class 1: At least one injury or fatality.
- Stratified 70/15/15 train, validation and test split.
- Sort by `crash_id` and use seed 42 for both stratified split steps.
- Evaluation metric: Binary F1 for class 1.
- Prediction threshold: 0.5.
- Classifier: L2 logistic regression with liblinear, C=1.0, max_iter=1000 and balanced class weights.

Minimum technical preprocessing consists of dropping entirely empty training columns, filling missing numeric values with zero, standardizing numerical features and applying sparse one-hot encoding to categorical features.

All learned preprocessing is fitted exclusively on the training set.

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

Although logistic regression achieved a lower F1 than the always-positive classifier, it demonstrated an ability to distinguish between the two classes. We retained the agreed baseline rather than changing its settings after observing the results.

## Limitations

- High-cardinality categorical attributes resulted in a large encoded feature space.
- Fifteen groups of identical recorded crash fields appeared across different splits. These may represent separate collisions, so the split assignments were retained.
- Random splitting measures generalization within the 2025 collision population rather than future years.
- The roadway inventory's effective date remains undocumented.
- Weather observation timestamps do not establish when those observations became available.
- The baseline already fills missing numeric values with zero, scales numeric features, and encodes categories so the classifier can train. Later F1 changes measure what the preparation stages add to this starting point.
