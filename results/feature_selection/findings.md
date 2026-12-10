# Feature selection findings

## Task and inputs

Select input columns after the team's chosen cleaning and transformation steps. Fit both selectors on the same 59,891 transformed training rows and compare positive-class F1 on the same 12,834 validation rows. The classifier, one-hot encoding, and 0.5 threshold are shared across runs. The transformed frames contain 467 input columns. [Comparison notebook](comparison.ipynb)

## Codex recommendation and results

Codex proposed removing all-missing columns, constants, and exact duplicates after the classifier's input conversion. It compares values within the same model input type and otherwise keeps the first column, with explicit preference for the integration's canonical station ID, station name, and report time. [Codex log](../../prompts/feature_selection/chatgpt.md)

## Claude recommendation and results

Claude Opus 5.5 proposed a wider redundancy filter. It treats categorical columns that partition the rows in the same way as equivalent even if the category labels differ. It also handles equivalent standardized numeric inputs. Its tie-break favors canonical fields, then measurements over provenance metadata or missing-value flags. Claude's optional repeated group-removal experiment was stopped for runtime, so the scored proposal uses the filter only. [Claude log](../../prompts/feature_selection/claude.md)

## Comparison and whether using both helped

The two approaches distinguished exact value matches from columns that carry the same information under different labels. Claude removed 36 more input columns and 109 more encoded features than Codex. The F1 difference was small, so the comparison supported using the smaller feature set without claiming a meaningful accuracy gain. Codex had access to the pasted Claude exchange, so this was a side-by-side comparison of methods with shared context.

## Verification and validation

Both selectors learned the column list from training data. We verified that every run kept the original ordered crash IDs, that training and validation received the same selected columns, and that all 32 Codex and all 68 Claude duplicate pairs still passed the corresponding equivalence check on validation. The duplicate check assesses the observed partitions or values on each split. Future rows can still break these relationships. The held-out test set was reserved for final evaluation.

## Human corrections and rationale

Kevin asked for the faster option after the initial group-removal run took longer than expected. We used Claude's resulting filter-only configuration and verified the selected features and validation scores in the comparison notebook. The pipeline implementation retains the same filter and tie-breaks.

## Measured effect (metric, split, baseline and delta where applicable)

| Run | Input columns | Encoded features | Validation F1 | Δ vs. uncleaned baseline | Δ vs. transformation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncleaned baseline | 417 | 168,196 | 0.585846 | | |
| Transformation only | 467 | 3,197 | 0.616443 | +0.030597 | |
| Codex | 320 | 3,080 | 0.616443 | +0.030597 | +0.000000 |
| Claude Opus 5.5 | 284 | 2,971 | 0.616687 | +0.030841 | +0.000244 |

The local run used Python 3.12.7, pandas 3.0.6, NumPy 2.3.5, and scikit-learn 1.7.2. The uncleaned baseline and transformation-only scores match the repository's saved results to the precision reported here.

Running all existing cells in the final notebook reproduced the selected F1 of 0.616687. Its in-notebook baseline was 0.585973, giving a same-run delta of +0.030714. The comparison table above uses the baseline from the comparison notebook.

## Selected implementation and limitations

We reduced the number of inputs while keeping prediction quality about the same. We chose Claude's filter-only approach, which discarded 113 all-missing columns, two constant columns, and 68 redundant columns. After one-hot encoding, the model used 226 fewer features than it did after transformation alone. The comparison used one validation split and did not establish whether dropping entire feature groups would help. [Pipeline selector](../../src/feature_selection.py)
