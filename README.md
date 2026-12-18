# NYC Collision Severity Prediction

COMP 333 · Fall 2026 · Concordia University

We predict whether a police-reported NYC collision in 2025 involved an injury or fatality. We used Claude Opus 5.5 and Codex (GPT-6.2 SOL) to propose approaches, compare them, and review the results.

**Team** — Kevin Kerr, Karina Evangelista, David Rallo, Yifu Li, Durid Danhash, and Malak Sefrioui.

## How the pipeline works

We join crash records with borough, roadway, and weather data. We create fixed training, validation, and test splits, then compare cleaning, transformation, and feature selection against an unprepared logistic regression baseline. For final evaluation, we compare the baseline, trained model, and direct LLM predictions on the same held-out crashes using class-1 F1.

## Run the pipeline

- **Colab** — Open the [final notebook](https://colab.research.google.com/drive/1Rn0Srq1EIgD1KbnGD8F3zNagXCnMy5d0?usp=sharing) to view the saved results or run all cells. The setup cell clones `main` and installs the dependencies.
- **Local** — From the repository root, use Python 3.12 or newer and run `python -m pip install -r requirements.txt`. Then open and run the [pipeline notebook](notebooks/final_pipeline.ipynb).

## Where to find things

- [Data](data/README.md) — Sources and generated datasets
- [Source code](src/README.md) — Shared pipeline and evaluation functions
- [Prompt logs](prompts/README.md) — Claude and Codex prompts and responses
- [Results](results/README.md) — Experiment notebooks, findings, and the improvement table
- [Project presentation](<Project Presentation Slides.pdf>)
