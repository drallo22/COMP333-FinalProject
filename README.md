# NYC Collision Severity Prediction

COMP 333 · Fall 2026 · Concordia University

We use Claude and Codex to compare methods for predicting whether a police-reported NYC collision in 2025 involved an injury or fatality.

**Status:** Integration and the shared baseline are complete. Data preparation, modeling, and testing are pending. Kevin Kerr leads feature selection and Malak leads modeling.

## Run the pipeline

1. Make the raw snapshots available under `data/raw/`. See the [data guide](data/README.md).
2. From the project root, install dependencies with `python -m pip install -r requirements.txt`.
3. Run the [final notebook](notebooks/final_pipeline.ipynb). In Colab, make the project folder available to the runtime and set it as the working directory.

The notebook builds and exports the integrated data, generates the fixed splits from the original integrated dataset, and evaluates the baseline. The reference is **0.585846 validation F1**. Each preparation stage builds on the previous one, reuses those splits, and compares its score with the baseline. The test set is reserved for final evaluation.

## Project records

- [Integration findings](results/integration/findings.md) and [baseline findings](results/baseline/findings.md)
- [Shared code](src/README.md), [experiment results](results/README.md), and [LLM logs](prompts/README.md)

The shared Colab link and presentation slides are pending.
