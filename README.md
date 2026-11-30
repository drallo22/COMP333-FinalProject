# NYC Collision Severity Prediction

COMP 333 · Fall 2026 · Concordia University

We are building a pipeline to predict the severity of police-reported NYC collisions from 2025. We compare recommendations from Claude and Codex and document the decisions we make after checking their results.

**Status:** Data integration is complete. The severity label, shared splits, baseline, data preparation, modeling, and testing are pending. Kevin Kerr leads feature selection and Malak leads modeling.

## Run the notebook

1. Put the four raw datasets under `data/raw/` as described in the [data guide](data/README.md).
2. Install dependencies with `python -m pip install -r requirements.txt` from the project root.
3. Run [final_pipeline.ipynb](notebooks/final_pipeline.ipynb). In Colab, make the project folder available to the runtime and use it as the working directory.

The notebook joins borough, roadway, and weather data to **85,559 collisions**, producing one row per `crash_id` and **438 columns**. It keeps the DataFrame as `collisions` and exports a local copy to `data/integrated/collisions_2025.parquet` for team experiments. Git ignores the generated file. Scripts can use `integrate_collisions()` from [src/integration.py](src/integration.py).

## Project records

- [Integration comparison](results/integration/comparison.ipynb) and [findings](results/integration/findings.md)
- [LLM prompt logs](prompts/README.md) and [results directory](results/README.md)

Later experiments will use the same splits, baseline classifier, and F1 definition. The shared Colab link and presentation slides are pending.
