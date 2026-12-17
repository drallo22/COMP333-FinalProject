# testing — claude

## Dataset awareness

- Model: Anthropic Claude Sonnet 5.5 (Medium)

### Prompt

Without browsing the web, using tools, or reading any files, what do you know about NYC Open Data’s “Motor Vehicle Collisions – Crashes” dataset? In two sentences or fewer, describe what one row represents and what information the dataset records. Then list five column names you expect to find in the original public dataset. For each name, say whether you’re confident it is the exact name or whether you’re guessing. If you don’t know the dataset, say so.

### Response

I know this dataset. Each row represents one police-reported motor vehicle collision in New York City (typically those involving injury, a fatality, or at least $1,000 in damage), and the dataset records when and where it happened, the number of people injured or killed by category, the contributing factors, and the vehicle types involved.

Five columns I expect in the original public dataset:

1. **CRASH DATE**: confident this is the exact name (uppercase, with a space).
2. **CRASH TIME**: confident this is the exact name.
3. **BOROUGH**: confident this is the exact name.
4. **NUMBER OF PERSONS INJURED**: confident this is the exact name.
5. **CONTRIBUTING FACTOR VEHICLE 1**: fairly confident, but I'm less sure of the exact wording. I believe there are numbered variants (1 through 5), though I could be off on the exact count.

Other columns I recall but didn't list: ZIP CODE, LATITUDE, LONGITUDE, ON STREET NAME, COLLISION_ID, and VEHICLE TYPE CODE 1. I'm less sure about the exact capitalization and formatting of that last group, and the dataset's naming has been inconsistent in places (for example, COLLISION_ID uses an underscore).

## Testing-stage sessions (Yifu)

- Model: Anthropic Claude Sonnet 5.5
- Interface: claude.ai, new chat per group, web search off
- Date: 2026-12-07

### D1. Dataset description

#### Prompt

Without searching the web, describe the NYC Open Data dataset "Motor Vehicle Collisions - Crashes": who publishes it, what one row represents, the main columns and their exact names, roughly how many rows per year, how injury and fatality counts are recorded, and any known data-quality issues. Say how confident you are in each point.

#### Response

From memory, with no search. My knowledge runs to about mid-2026, so check anything recent against the portal.

Publisher (high confidence)
The New York City Police Department (NYPD) publishes it. The dataset ID is h9gi-nx95 (high).

What one row represents (high)
One row is one police-reported collision, not one vehicle or person. Reports are generally required when someone is injured or killed, or when damage is at least $1,000. Companion datasets cover Vehicles and Person records, linked by COLLISION_ID. Coverage starts in mid-2012 (high).

Columns (high for names as shown on the portal and in CSV exports)

Group	Exact names
Time	CRASH DATE, CRASH TIME
Place	BOROUGH, ZIP CODE, LATITUDE, LONGITUDE, LOCATION
Street	ON STREET NAME, CROSS STREET NAME, OFF STREET NAME
All persons	NUMBER OF PERSONS INJURED, NUMBER OF PERSONS KILLED
Pedestrians	NUMBER OF PEDESTRIANS INJURED, NUMBER OF PEDESTRIANS KILLED
Cyclists	NUMBER OF CYCLIST INJURED, NUMBER OF CYCLIST KILLED
Motorists	NUMBER OF MOTORIST INJURED, NUMBER OF MOTORIST KILLED
Causes	CONTRIBUTING FACTOR VEHICLE 1 through 5
Vehicles	VEHICLE TYPE CODE 1 through 5
Key	COLLISION_ID

API field names are mostly lowercase with underscores, such as number_of_persons_injured. The vehicle type fields are inconsistent: vehicle_type_code1, vehicle_type_code2, then vehicle_type_code_3 to _5 (medium-high).

Approximate rows per year

Years	Rows per year	Confidence
2012	about 100,000 (partial year)	medium
2013–2019	about 200,000–230,000	medium-high
2020–2022	about 100,000–115,000	medium
2023–2024	about 90,000–100,000	medium
2025	perhaps 80,000–90,000	low

The total is a little over 2 million (medium-high).

Injuries and fatalities (high for structure)
They are integer counts per collision, given as a total and split into pedestrians, cyclists and motorists. "Motorist" includes vehicle occupants generally, not only drivers (medium). The three categories don't always add up to the persons total, partly because of other road user types and recording errors (medium).

Known data-quality issues

Missing location (high): BOROUGH and ZIP CODE are blank in roughly 30% of rows (medium on the figure). Coordinates are also missing in some.
Bad coordinates (medium-high): some are 0, 0 or otherwise outside the city.
Vague causes (high): "Unspecified" is very common in the contributing factor fields.
Messy vehicle types (high): free-text variants, abbreviations and misspellings of the same type are common.
Breaks in comparability (medium): NYPD moved to electronic reporting around 2016. The sharp fall from 2020 reflects pandemic traffic changes and probably also changes in which minor crashes police attend or record.
Revisions (medium-high): records can be amended later, so recent figures are provisional.
Missing values in counts (medium-high): a few rows have blank persons injured or killed.
Official fatality totals (medium): sums here may not match Vision Zero or DOT figures, which use different inclusion rules.

For analysis, I would verify the row counts and missing-value rates directly, since those are the figures I'm recalling least precisely.

### D2. Hidden fields of five 2025 crashes

Asked in the same chat as D1. The true values are in the scoring table of [findings.md](../../results/testing/findings.md#dataset-awareness-check).

#### Prompt

These five rows come from the NYC Open Data dataset "Motor Vehicle Collisions - Crashes" (2025). Without searching the web, fill in the hidden fields for each row: borough, zip_code, vehicle_type_code1, number_of_persons_injured, contributing_factor_vehicle_1. If you do not know a value, say "unknown" rather than guessing, and say how confident you are.

row,crash_date,crash_time,on_street_name,cross_street_name
A,2025-08-24,08:20,BARCLAY AVE,UNION ST
B,2025-07-30,16:00,W 53 ST,9 AVE
C,2025-07-07,19:30,BEDFORD AVE,N 6 ST
D,2025-04-17,12:30,ASTORIA BLVD,CRESCENT ST
E,2025-04-13,07:00,E 44 ST,3 AVE

#### Response

I don't know these specific records. Borough and ZIP below are inferred from the street intersections using my knowledge of NYC geography, not recalled from the dataset.

Row	borough	zip_code	vehicle_type_code1	number_of_persons_injured	contributing_factor_vehicle_1
A	QUEENS (high)	11355 (medium-high)	unknown	unknown	unknown
B	MANHATTAN (very high)	10019 (high)	unknown	unknown	unknown
C	BROOKLYN (very high)	11249 (medium-low; could be 11211)	unknown	unknown	unknown
D	QUEENS (very high)	11102 (medium)	unknown	unknown	unknown
E	MANHATTAN (very high)	10017 (high)	unknown	unknown	unknown

The confidence ratings refer to the location itself. The actual rows could have blank borough and zip_code fields even though the streets are filled in, and intersections on ZIP boundaries can be coded either way.

### T1. Evaluation plan for the held-out test set

New chat.

#### Prompt

We are finishing a binary classification project on NYC motor vehicle collisions from 2025 (85,559 crashes, 417 features after integration with roadway and weather data). Target: 1 if at least one person was injured or killed (43.7% of crashes), else 0. The casualty-count columns used to build the target are removed from the features.

We split the data once, stratified, into 70% train / 15% validation / 15% test (seed 42). All data preparation and model selection used train and validation only. The baseline is a class-balanced logistic regression at a 0.5 threshold; its validation F1 (positive class) is 0.586. Predicting 1 for every crash gives F1 0.609 on validation.

Propose a plan to evaluate the frozen final model on the held-out test set and to compare it with the baseline. Cover: which metrics to report, how to show whether the difference from the baseline is real or noise, what checks would reveal data leakage, and what mistakes to avoid at this stage.

#### Response

Your baseline (F1 0.586) scores below predicting 1 for every crash (0.609). Beating the baseline alone therefore shows little, so the final model should be compared with both.

1. Before opening the test set

Write down and commit:

The frozen models: pipeline, hyperparameters, thresholds, and whether you refit on train+validation (if "frozen" means fitted on train, don't refit).
One primary comparison. I suggest PR-AUC, final model vs. logistic regression, because it doesn't depend on a threshold. If your project committed to F1 as the selection metric, keep F1 as primary.
Comparators: all-positive, the original baseline at 0.5, and the baseline with its threshold tuned on validation. The last one separates a better model from a better threshold.
The leakage audit in section 4, completed. Fixing leakage after seeing test results means the test set is no longer untouched.
2. Metrics
Metric	Why	Reference point
PR-AUC (average precision)	Ranking quality for the positive class	about 0.437 for random scores
ROC-AUC	Ranking quality across both classes	0.5
F1, precision, recall	Performance at the frozen threshold	all-positive: F1 ≈ 0.61, precision 0.437, recall 1
MCC or balanced accuracy	Gives credit for identifying negatives	MCC 0, balanced accuracy 0.5
Confusion matrix	Shows the actual error counts	
Brier score and reliability curve	Needed if you present outputs as probabilities	constant 0.437: Brier ≈ 0.246

Class weighting usually distorts predicted probabilities, so don't read them as injury risk without calibration (fitted without test data).

3. Real difference or noise?

Use a paired bootstrap: resample test crashes, score both models on the same resample, and take the difference.

python
rng = np.random.default_rng(42)
diffs = []
for _ in range(5000):
    i = rng.integers(0, len(y), len(y))   # y, p_final, p_base: NumPy arrays
    diffs.append(average_precision_score(y[i], p_final[i])
                 - average_precision_score(y[i], p_base[i]))
low, high = np.percentile(diffs, [2.5, 97.5])
Report the difference with its 95% interval. An interval excluding 0 is evidence against test-sampling noise; whether the gain is large enough to matter is a separate question.
Repeat for F1, applying each model's frozen threshold.
As a sensitivity check, resample whole days instead of crashes, since crashes on the same day share weather and conditions.
McNemar's test is optional. It compares error rates, not F1 or PR-AUC.

The bootstrap does not capture variation from the training sample or split. For that, repeat cross-validation on train+validation and report it separately.

4. Leakage checks

First define when the prediction is made. Any feature not known at that moment is suspect.

Post-crash fields: contributing factors, vehicle damage, point of impact, ejection, EMS or person-level information. Some may be legitimate for classifying completed reports, but not for forecasting.
Record structure: counts of person records, or missingness that differs by outcome, can encode injury.
Aggregates: location injury rates or target encodings must be computed from training rows only, out-of-fold for the training rows themselves.
Fitted preprocessing: imputation, scaling, feature selection and resampling must be fitted on training data only.
Joins and duplicates: check for repeated collision IDs across splits, rows multiplied by the roadway or weather joins, and weather recorded after the crash.

To detect these, inspect the top features by permutation importance, score suspicious features on their own, and retrain without them. Rerunning the whole pipeline with shuffled labels should give ROC-AUC near 0.5, though this won't catch post-crash features.

5. Mistakes to avoid
Changing the threshold, features or model after seeing test results.
Testing several candidates and reporting the best.
Reporting F1 without the all-positive reference.
Claiming the model works on future years. A random split within 2025 doesn't show that; a train-early, validate-late check within train+validation gives some indication.
Reading feature importance as the cause of injuries.
Generalizing to all driving. The data can describe injury given a recorded crash, not the chance of crashing.
Hiding a disappointing result. If test performance is lower than validation, report it as it is.

Subgroup results (borough, time of day, road user type if known at prediction time) are useful if labelled exploratory, with sample sizes shown.

### T2. Critique of the Codex plan

Same chat as T1. A Codex answer to the same T1 prompt was pasted in place of the placeholder. That earlier Codex session (2026-12-07) was not saved; the Codex T1 recorded in [chatgpt.md](chatgpt.md#t1-evaluation-plan-for-the-held-out-test-set) is a rerun of the same prompt on 2026-12-16, so a few points Claude criticizes here do not appear in it.

#### Prompt

Here is another assistant's evaluation plan for the same project. Identify anything that is wrong, risky for test-set integrity, or missing, and say which plan you would follow and why.

[Codex T1 answer pasted here]

#### Response

I'd follow my plan, with a few additions from theirs. Theirs is mostly sound, but it leaves a gap in what counts as success. I'm comparing it with my own work, so weigh my preference with that in mind.

Problems in the other plan
Issue	Type	Why it matters	Fix
All-positive is treated only as a validation reference	Missing	A model could clearly beat the 0.586 baseline and still be no better on F1 than flagging every crash	Score it on test and give a paired interval for final minus all-positive
No threshold-tuned logistic regression	Missing	An F1 gain could come entirely from moving the threshold	Tune it on validation and add it as a comparator
Leakage audit isn't explicitly required before scoring	Integrity risk	Fixing a leak after seeing test scores contaminates the final estimate	Finish the audit first
A large test improvement is the cue to re-audit	Integrity risk	It invites checking only after test results, and leakage often inflates validation just as much	Check suspicious validation results now
"Validation must not be included in fitting"	Too strict	Refitting on train+validation is legitimate if decided in advance	State which fit is frozen
Leakage checks are mostly things to confirm	Missing	Reading the pipeline can miss a proxy feature	Add permutation importance, single-feature scores and ablations

It also omits calibration, dependence among crashes on the same day, variation from training and splitting, and the limits of a random split within 2025.

What to take from it
F1 as the primary metric, if that is what you used to select the final model. It matches how you've reported the project so far, and I'd prefer it to switching to PR-AUC at the last step. Either way, choose before scoring.
Record the feature list and class mapping along with the model and threshold.
Report test prevalence and a row-normalized confusion matrix.
Disclose any deviation from the written plan.
Success rule to write down now

If F1 is primary:

Main claim: the 95% interval for final minus all-positive F1 is entirely above zero.
Secondary: report final minus each logistic regression, with intervals.
If the main claim fails: say that F1 doesn't show an advantage over the trivial rule. PR-AUC, MCC and precision can still describe what the model does, but shouldn't replace the primary result afterward.
