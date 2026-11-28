# COMP333-FinalProject
LLM-Assisted Data Science Pipeline for NYC Collision Severity Prediction

COMP 333 — Fall 2026 — Concordia University

## Team and responsibilities
| Stage | Owner |
|---|---|
| integration | TBD |
| cleaning | TBD |
| transformation | TBD |
| feature_selection | Kevin Kerr |
| modeling | Malak |
| testing | TBD |

## LLMs
- ChatGPT (exact model/version: TBD)
- Claude (exact model/version: TBD)

## Workflow
1. Consult both LLMs and preserve all prompts and responses in `prompts/<stage>/`.
2. Experiment, compare, validate and document human corrections and measured effects in `results/<stage>/`.
3. Add agreed reusable code to `src/` or the final notebook.
4. Use the same classifier, hyperparameters, split and F1 definition for preparation comparisons; fit learned preprocessing only on training data. Use validation for selection and keep test labels held out.
5. Report each preparation stage's F1 delta against the original baseline. Compare direct LLM predictions and trained models on identical held-out records.

## Deliverables
- Dataset files or accessible links: [data](data/README.md)
- Final notebook: [notebooks/final_pipeline.ipynb](notebooks/final_pipeline.ipynb)
- Shared Colab URL: TBD (grant instructor and TAs view access)
- Results: [results](results/README.md)
- Presentation: slides.pdf (to be added)

Do not commit credentials, private information or large datasets. Review content before making this repository public for submission.
