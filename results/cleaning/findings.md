# Cleaning findings

## Task and inputs

We compared two cleaning proposals using the training-data audit. The code and full checks are in our [experiment notebook](comparison.ipynb). We used **OpenAI Codex (GPT-6.2 SOL), Response 2**, from the [Codex conversation](../../prompts/cleaning/chatgpt.md), and **Claude Opus 5.5, Response 2**, with the fixes from Responses 3 and 4 in the [Claude conversation](../../prompts/cleaning/claude.md).

We fitted each proposal on the original training predictors and applied it independently to validation. We kept missing roadway and weather values as missing, including precipitation. We did not add optional missingness flags or fill boroughs from ZIP codes.

## Codex recommendation and results

Codex suggested targeted fixes: trim spaces in selected fields, combine the confirmed Broadway and Van spellings, turn empty road suffixes into missing values, and mark zero-coordinate pairs as missing.

These targeted fixes slightly reduced validation F1 compared with the uncleaned baseline.

## Claude recommendation and results

Claude suggested broader text cleanup. It removed extra spaces and learned which case variations to combine from the training data. Its 60% rule chooses the most common spelling only when it accounts for at least 60% of a case-only group. For example, we found three `Amb` values and two `AMB` values in `vehicle_type_code1`. Since `Amb` makes up 60%, Claude maps `AMB` to `Amb`. This does not combine either spelling with the different label `Ambulance`.

Claude gave the highest validation F1, although the gain was small. Our review supported keeping its case and spacing changes.

## Comparison and whether using both helped

Comparing both proposals helped us weigh targeted fixes against broader text cleanup. Codex focused on problems already identified in the audit, while Claude used training frequencies to find more case variants. The comparison showed that fixing confirmed formatting issues did not automatically improve F1: Codex's score fell slightly, while Claude's rose slightly. Using both gave us an alternative to check against, but it does not tell us which individual rule helped.

## Verification and validation

We checked actual values before and after cleaning. For example, road direction codes `'0 '`, `'1 '`, and `'2 '` lost their trailing spaces but remained three distinct codes. This changed 50,219 training values without changing the code characters.

We marked the 1,332 crashes at `(0, 0)` as having missing coordinates. Together with the 546 crashes that already had both coordinates missing, this gave 1,878 missing coordinate pairs. We kept every crash row.

We also checked that `PK` stayed separate from `Pick-up Truck`. In `vehicle_type_code1`, `PK` stayed at 162. Combining one `PICK-UP TRUCK` case variant increased `Pick-up Truck` from 1,542 to 1,543. The raw weather remarks in `weather_REM` stayed unchanged on both training and validation.

Both approaches preserved the original splits, labels, crash IDs, row order, and all 417 predictor columns. We used the same logistic regression settings and 0.5 threshold for every score.

## Human corrections and rationale

Some proposed code needed corrections. We used the notebook's actual vehicle column names, handled columns with no usable strings, and passed the recorded road and weather match flags separately. We explicitly protected `weather_REM` and corrected the truck check so it allowed approved case variants to increase the combined count.

These changes made the code work with our data and checked what the rules were meant to preserve. They also avoided treating a valid case merge as a failed truck check.

## Measured effect (metric, split, baseline and delta where applicable)

We measured positive-class F1 on the original validation split. Each approach was compared with the uncleaned baseline from the same run.

| Approach | Validation F1 |
| --- | ---: |
| Uncleaned baseline | 0.585973463308963 |
| OpenAI Codex (GPT-6.2 SOL) cleaning | 0.585740072202166 |
| Claude Opus 5.5 cleaning | 0.586664260579266 |

The two reported deltas use different baselines: **+0.000691** is the measured improvement over the uncleaned baseline from the same run, while **+0.000818** is the difference from the team's saved reference of **0.5858458205452247**. The cause of the difference between the local and saved baselines remains unconfirmed.

## Selected implementation and limitations

We selected the tested Claude implementation without changing its rules because it had the highest validation F1 and passed our review of the case and spacing changes.

Claude's gain was small. We tested its cleaning rules together, so we cannot say which rule caused the improvement or that every merge helped. The result supports our choice on this validation split; it does not show that the gain will hold on new data. The test set remained reserved for final evaluation.

The [final notebook](../../notebooks/final_pipeline.ipynb) provides `X_train_clean` and `X_validation_clean`, with missing values preserved.

