# NYC Collision Severity Prediction

COMP 333 · Fall 2026 · Concordia University

We use Claude and Codex to compare methods for predicting whether a police-reported NYC collision in 2025 involved an injury or fatality.

**Status:** Integration, the shared baseline, and data preparation through feature selection are complete. Modeling and final testing are pending. Kevin Kerr leads feature selection and Malak leads modeling.

## Run the pipeline

- **Colab:** Once the project is on `main`, open the [final notebook](notebooks/final_pipeline.ipynb) and run all cells. Setup clones the public repo's default branch and installs the dependencies.
- **Local:** From your checkout, install dependencies with `python -m pip install -r requirements.txt`, then run the final notebook. See the [data guide](data/README.md) for the raw inputs.

The notebook builds and exports the integrated data, generates the fixed splits from the original integrated dataset, and calculates the baseline once per run. Each preparation stage builds on the previous one, reuses those splits, and compares with that run's uncleaned baseline. The test set is reserved for final evaluation.

Use the pinned requirements in a fresh Python 3.12+ runtime. See the [shared code guide](src/README.md) for comparing runs.

## Project records

- [Integration findings](results/integration/findings.md), [baseline findings](results/baseline/findings.md), and [feature selection findings](results/feature_selection/findings.md)
- [Shared code](src/README.md), [experiment results](results/README.md), and [LLM logs](prompts/README.md)

The shared Colab link and presentation slides are pending.
