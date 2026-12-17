# Transformation findings

## Task and inputs

Transformation changes how the cleaned predictors are represented so the fixed classifier can use them. It does not drop columns, except source columns that are replaced by features derived from them; choosing columns is left to feature selection. The code and full checks are in our [experiment notebook](comparison.ipynb).

We sent the same prompt to **ChatGPT (GPT-6.2 SOL)** and **Claude Opus 5.5** ([ChatGPT log](../../prompts/transformation/chatgpt.md), [Claude log](../../prompts/transformation/claude.md)). The prompt described the cleaned training data, the fixed classifier and our rules: learn everything from training rows only, keep the crash IDs, row order and row count, and keep the model, threshold and metric fixed. It also listed problems we found in the cleaned data: 102 text columns that contain only numbers (including humidity, visibility and wind direction), dates and times stored as categories (`crash_utc` alone has 50,132 distinct values), very high-cardinality text such as `location` and the weather remarks, and numeric columns with many missing values. Because the shared classifier one-hot encodes every non-numeric column and fills missing numbers with zero, the baseline produced about 168,000 sparse features.

Both proposals start from the selected cleaning output. We kept each LLM's code unchanged in [proposals/](proposals/) and loaded it from there.

## ChatGPT recommendation and results

ChatGPT converted numeric text in weather columns, extracted date and time parts with sine and cosine versions, grouped categories seen fewer than 25 times (keeping at most 200 per column), added missing-value indicators and log-transformed skewed traffic counts. It left missing numbers to the classifier's zero fill.

Its first version raised validation F1 by about 0.031, but our checks found eight problems: `crash_hour` was in local time while its sine and cosine came from UTC (13:00 encoded as hour 17), `crash_date_hour` was always 0, 23,775 training rows kept the 22000 "unlimited ceiling" code as a real height, a measurement code was converted to a number, a new weather-age column duplicated `weather_age_min` exactly, 1,057,513 numeric training cells were still left for the zero fill, four date columns had different dtypes in training and validation, and the code raised over 300 warnings.

After we reported these (Prompt 2), ChatGPT fixed all eight. The fix for the ceiling introduced a new problem: it now treats "unlimited" as missing and fills it with the median ceiling, so about 40% of training crashes get an ordinary cloud height and its missing indicator mixes "unlimited" with "not reported".

## Claude recommendation and results

Claude decided each column's role on training data, converted numeric text outside code-like names, replaced the crash timestamps with local NYC time parts, grouped categories seen fewer than 30 times, grouped vehicle types (car, truck, bicycle, motorcycle, e-bike and others), turned `location` into a ~1 km grid and the weather remarks into rain, snow, fog and thunder flags, handled NOAA codes such as the 22000 ceiling, and filled missing numbers with training medians plus indicators.

Its first version gave the highest validation F1, but our checks found that rainfall amounts over 3, 6 and 24 hours became categories (their names end in `_hour`, which its code rule treated as a date part), the `road_Route_Number` identifier became a number, and a new weather-lag column almost duplicated `weather_age_min` (correlation 0.9994).

After Prompt 2, Claude fixed all of these and removed a deprecation warning. It also added a duplicate check of its own, which went further than we asked: it skipped `crash_month` as a duplicate of `weather_Month`, and it kept `weather_observation_utc` and `weather_DATE` as categories that become constant after rare grouping.

## Comparison and whether using both helped

Both LLMs found the same main problems: numbers stored as text, timestamps treated as categories and too many rare categories. Both versions cut the encoded features from about 168,000 to 2,000–3,000 and raised F1 by about 0.03. Their F1 scores were within 0.0015 of each other in both rounds, about a dozen validation crashes, so the metric could not separate them.

Using both helped mainly as a cross-check. Each made mistakes the other avoided: ChatGPT mixed time zones and never handled the ceiling code correctly, while Claude handled both but misread rainfall amounts as codes. Comparing their decisions column by column showed us what to check, and it gave us an alternative to test whenever one version's choice looked questionable.

## Verification and validation

We did not rely on either LLM's own description or checks. For every version we checked, on our real data, that:

- the crash IDs, row order and row count were unchanged, and the cleaned inputs were not modified;
- train and validation had the same columns, and each column was numeric in both or in neither;
- 300 validation rows transformed on their own gave exactly the same output as inside the full validation set, so no statistics came from validation (neither LLM's functions receive the target);
- each reported problem was actually fixed, by inspecting the affected columns (for example, the hour encoded by the sine and cosine of the first training crash, and the values left in `weather_ceiling_height`).

We also scored every version with the shared classifier against the same run's uncleaned baseline.

## Human corrections and rationale

We corrected each LLM through a follow-up instead of editing its code, so that each fix is recorded in the logs as the LLM's own response.

For the final version, we made one correction ourselves. Claude's round 2 duplicate check removed `crash_month` because it groups rows like `weather_Month`. The two agree only when weather is matched; crashes without weather would lose their month, and removing a crash attribute is a feature-selection decision. We switched off only the category duplicate check through Claude's own configuration (`SELECTED_CONFIG = {"duplicate_partition_lambda": 1.01}`, a threshold that can never be reached). The numeric check still skips the weather-lag duplicate. We confirmed that the corrected output equals Claude's round 2 output plus the `crash_month` column.

We did not choose by F1. The highest score came from Claude's round 1 code, which we know converts rainfall amounts into categories.

## Measured effect (metric, split, baseline and delta where applicable)

We measured positive-class F1 on the original validation split, retraining the fixed classifier each time. Deltas are measured against the uncleaned baseline from the same run; transformation results include the selected cleaning.

| Approach | Validation F1 | Delta vs baseline | Encoded features |
| --- | ---: | ---: | ---: |
| Uncleaned baseline | 0.585973 | | 168,196 |
| Selected cleaning | 0.586717 | +0.000744 | 167,519 |
| ChatGPT round 1 | 0.617225 | +0.031251 | 2,158 |
| Claude round 1 | 0.617951 | +0.031977 | 3,140 |
| ChatGPT round 2 | 0.617174 | +0.031201 | 2,190 |
| Claude round 2 | 0.616809 | +0.030836 | 3,185 |
| **Claude round 2 + our correction (selected)** | **0.616443** | **+0.030470** | 3,197 |

Always predicting class 1 gives F1 0.608630. The baseline was below that reference; every transformed version is above it.

These scores come from a run with the pinned requirements on Linux. As in the cleaning stage, the uncleaned baseline there is 0.585973 rather than the team's saved reference of 0.5858458205452247, because of one validation crash near the 0.5 threshold. The improvement table reports the selected F1 against the saved reference (+0.030597).

## Selected implementation and limitations

We selected Claude Opus 5.5's round 2 code with our configuration correction. Its decisions held up on our columns: local time is correct, measurements such as rainfall stay numeric, codes and identifiers stay categories, the unlimited ceiling is flagged instead of replaced, and missing numbers get training medians with indicators. The code is in [src/transformation.py](../../src/transformation.py), unchanged apart from `SELECTED_CONFIG`, and the [final notebook](../../notebooks/final_pipeline.ipynb) provides `X_train_transformed` and `X_validation_transformed`.

The gain of about 0.03 F1 was measured on one validation split. We tested each version's rules together, so we cannot say which transformation drives the gain. Several rules (vehicle groups, street types, weather-remark tokens) are pattern lists written without a data dictionary, and the rare-category threshold of 30 was not tuned. `weather_observation_utc` and `weather_DATE` remain as constant columns for feature selection to review. The test set remained reserved for final evaluation.
