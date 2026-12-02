# Shared pipeline code

- [integration.py](integration.py) exposes `integrate_collisions()` to build the collision table from the raw snapshots.
- [evaluation.py](evaluation.py) provides the fixed baseline and validation scoring for preparation experiments.

For a separate experiment notebook, run from the project root. Call `load_data()` on the original integrated Parquet, then call `get_split_ids(y)` on the full target before cleaning, transforming, or selecting features. This regenerates the stratified 70/15/15 split with seed 42 after sorting by `crash_id`. Select train and validation rows by ID and keep the `crash_id` index through preparation.

Fit any learned preparation on training rows only and apply it to validation. Then use `train_baseline()`, `predict_labels()`, and `evaluate_validation()` to report validation F1 and its change from the original baseline. Keep test rows reserved for final evaluation.

The [final notebook](../notebooks/final_pipeline.ipynb) already includes the integration and baseline code. See the [baseline findings](../results/baseline/findings.md) for the agreed settings and results.
