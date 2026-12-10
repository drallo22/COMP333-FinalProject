# Shared pipeline code

- [integration.py](integration.py) exposes `integrate_collisions()` to build the collision table from the raw snapshots.
- [evaluation.py](evaluation.py) provides the fixed baseline and validation scoring for preparation experiments.
- [cleaning.py](cleaning.py) provides `fit_cleaning()`, `apply_cleaning()` and `verify_cleaning()` from the selected cleaning stage. Fit the rules on training predictors, then apply them to each split.
- [transformation.py](transformation.py) provides `fit_transformation()` and `apply_transformation()` from the selected transformation stage. Fit on cleaned training predictors with `config=SELECTED_CONFIG`, then apply the returned state to each split.
- [feature_selection.py](feature_selection.py) provides `fit_feature_selection()` and `apply_feature_selection()`. Fit on transformed training predictors, then apply the selected column list to each split. The final notebook exposes `X_train_selected` and `X_validation_selected` for modeling.

For a separate experiment notebook, run from the project root. Call `load_data()` on the original integrated Parquet, then call `get_split_ids(y)` on the full target before cleaning, transforming, or selecting features. This regenerates the stratified 70/15/15 split with seed 42 after sorting by `crash_id`. Select train and validation rows by ID and keep the `crash_id` index through preparation.

Fit any learned preparation on training rows only and apply it to validation. Calculate the uncleaned baseline once and save its F1 as `run_baseline_f1`. Use `train_baseline()` and `predict_labels()` at each stage, then call `evaluate_validation(y_val, predictions, baseline_f1=run_baseline_f1)` for the stage's delta. Omitting `baseline_f1` returns metrics with no delta, which is useful when calculating the baseline itself. Keep test rows reserved for final evaluation.

Install `requirements.txt` in a fresh Python 3.12+ environment. In Colab, restart the session after changing loaded packages. If baseline scores differ, compare the generated `results/baseline/runtime/baseline_report.json` files. Check raw file hashes, split IDs, input values, encoded matrices, and then probabilities. The report includes versions and per-crash validation predictions. It is generated locally and ignored by Git.

The [final notebook](../notebooks/final_pipeline.ipynb) already includes the integration and baseline code. See the [baseline findings](../results/baseline/findings.md) for the agreed settings and results.
