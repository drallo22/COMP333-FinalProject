# Transformation - ChatGPT

Source/application (actual): ChatGPT (free plan)  
Model/version (actual): GPT-6  
Date: 2026-12-09

## Prompt 1

I'm working on a university data science project (COMP 333) predicting whether a police-reported NYC motor vehicle collision in 2025 involved at least one injury or fatality (binary classification, class 1 = injury/fatality). My stage of the pipeline is DATA TRANSFORMATION. I need a transformation plan and Python code that I can test.

## Data (after integration and cleaning, done by teammates)
- One row per collision, indexed by crash_id. Training: 59,891 rows; validation: 12,834 rows (fixed stratified split, class 1 ≈ 43.7%). The test set is reserved and must not be used.
- 417 predictor columns; 113 are entirely empty in training (the model drops them), leaving 304.
- Of those 304: 35 numeric (float/int), 2 UTC datetimes, 3 booleans, and the rest are pandas string columns.
- Sources: NYC crash records, a NYS roadway inventory (columns prefixed road_), and NOAA hourly weather (columns prefixed weather_). Missing values were deliberately kept as missing during cleaning.

Problems I found in the cleaned training data:
1. 102 string columns contain only numbers. Some are real measurements: weather_relative_humidity (85 distinct values), weather_visibility (38, e.g. "16.093"), weather_wind_direction (47, includes "999"), weather_ceiling_height (82, includes "22000"), weather_pressure_3hr_change (136, e.g. "-1.7"), several sky-cover base heights. Others are codes: *_Quality_Code / *_Source_Code columns, road_Functional_Class_Code, spatial_borocode, weather_Hour/Day/Month/Minute/Year.
2. Dates and times stored in ways the model treats as categories: crash_utc (datetime, 50,132 distinct values), crash_date (text like "2025-04-03T00:00:00.000", 365 values), crash_time (text "13:00", 1,440 values), weather_observation_utc and weather_DATE (12,940 values each).
3. Very high-cardinality text: location (34,520 values, a text copy of the coordinates), weather_REM (raw weather remarks, 23,500), off_street_name (16,774), cross_street_name (4,438), on_street_name (3,881), road_Roadway_Name (3,869), vehicle_type_code1/2 (267/285).
4. Numeric columns with many missing values: weather_precipitation (47.9%), road_Posted_Speed_Limit_MPH (45.8%), road_AADT_Last_Actual (41.6%, traffic counts, skewed), weather_wet_bulb_temperature (33.8%), zip_code (19.8%, stored as a float like 11208.0), road_distance_m (16.1%), weather_wind_speed (8.5%), weather_temperature (3.4%).

## The fixed model (shared by the whole team, I cannot change it)
Every stage is measured by retraining this exact pipeline on the transformed training data and computing positive-class F1 on validation at a 0.5 threshold:

```python
def train_baseline(X_train, y_train):
    X_train = X_train.drop(columns=X_train.columns[X_train.isna().all()])
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = X_train.columns.difference(numeric, sort=False).tolist()
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                                  StandardScaler()), numeric),
        ("categorical", make_pipeline(
            FunctionTransformer(lambda f: f.astype("string").fillna("__MISSING__")),
            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
        ), categorical),
    ], sparse_threshold=1.0)
    classifier = LogisticRegression(solver="liblinear", C=1.0, max_iter=1000,
                                    class_weight="balanced", random_state=42)
    return make_pipeline(preprocessor, classifier).fit(X_train, y_train)
```

Current validation results (before my stage): F1 0.5858, precision 0.594, recall 0.578. The baseline one-hot encoding produces about 168,000 sparse features. For reference, always predicting class 1 gives F1 0.6086.

## Rules for my stage
- Transformation changes HOW columns are represented (type conversion, imputation, missing-value indicators, extracting date/time parts, grouping rare categories, log/scaling, encoding). A separate teammate does feature selection, so do not drop columns just because they look useless. Replacing a column with the features derived from it (e.g. a timestamp replaced by hour/weekday/month) is allowed.
- Learn everything (medians, category groups, encodings, etc.) from the training rows only, then apply it unchanged to validation. No target leakage: if you suggest anything that uses the target, explain how it avoids leakage.
- Keep the crash_id index, the row order and the row count. Output must be a pandas DataFrame that the train_baseline function above can consume.
- The model, threshold and metric stay fixed.

## What I need from you
1. A prioritized list of transformations for this data, with the reason for each and the problem it fixes.
2. Python code as two functions:
   - fit_transformation(X_train) -> state   (learns everything from training data)
   - apply_transformation(X, state) -> DataFrame   (applies to any split)
3. Checks I should run to confirm the transformation behaves correctly (no leakage, same index, no unexpected missing values, etc.).
4. Which transformations you expect to change F1 the most, and any risks.

## Response 1

ChatGPT returned its answer as downloadable files: `COMP333_Transformation_Plan.md` (the plan; an identical `.txt` copy was also provided) and `transformation.py` (the code). Both are reproduced below without changes.

### COMP333_Transformation_Plan.md

`````markdown
# COMP 333 — Data Transformation Plan

## Project context

The task is binary classification of NYC police-reported motor vehicle collisions in 2025:

- Target: whether a collision involved at least one injury or fatality.
- Positive class: `1` (injury/fatality).
- Training: 59,891 rows; validation: 12,834 rows.
- Validation positive-class prevalence: approximately 43.7%.
- 417 predictors initially; 113 entirely empty in training; 304 remain.
- The reserved test set must not be used during transformation development.
- Fixed model: numerical median/constant imputation as specified by the team, standard scaling, categorical one-hot encoding, and balanced logistic regression.
- Baseline validation: F1 0.5858, precision 0.594, recall 0.578.
- Always-positive reference: F1 0.6086.

The transformation stage changes representations; it does not perform the separate teammate's feature-selection work. Preserve the collision index, row order, and row count.

## 1. Prioritized transformation plan

### Priority 1 — Convert genuine numerical strings

Some numeric-looking strings represent measurements and should be numeric, not one-hot categories. Examples include:

- `weather_relative_humidity`
- `weather_visibility`
- `weather_wind_direction`
- `weather_ceiling_height`
- `weather_pressure_3hr_change`
- Sky-cover base heights

Keep codes and identifiers categorical, including `*_Quality_Code`, `*_Source_Code`, `road_Functional_Class_Code`, `spatial_borocode`, and ZIP code. Weather hour/day/month/minute/year fields should be treated according to their meaning and data dictionary, not converted indiscriminately.

Why: one-hot encoding treats values such as 80 and 81 as unrelated categories. Numeric representation lets logistic regression use an ordered measurement.

The supplied code uses a conservative conversion rule: weather-prefixed string columns must be at least 90% parseable as numbers, and known code-like names are excluded. Review `numeric_string_columns` against the data dictionary before finalizing.

### Priority 2 — Extract date/time information

High-cardinality timestamps should not be one-hot encoded as exact instants. Extract year, month, day, weekday, and hour; add cyclical sine/cosine representations for hour and month. Parse `crash_time` (`HH:MM`) into hour, minute, and cyclical time-of-day features.

The code replaces the original timestamp columns with derived components. It also calculates the time gap between `crash_utc` and `weather_observation_utc` when both exist.

Important: verify timezone assumptions and whether weather observations are legitimately available at prediction time. Do not use a post-collision observation if it would constitute future information in the intended prediction setting.

### Priority 3 — Group rare categories

Learn category frequencies from training only. Keep categories meeting the configured minimum count and map other nonmissing values to `__RARE__`.

Initial settings in the code:

- Minimum count: 25
- Maximum retained categories: 200
- Maximum retained raw weather remarks (`weather_REM`): 100

Potential columns include location/street names, weather remarks, and vehicle-type codes. This reduces one-hot dimensionality and limits unstable coefficients for categories with very few observations.

Risk: rare locations or vehicle categories may still contain useful signal. Compare minimum counts of 10, 25, and 50 rather than assuming 25 is optimal.

### Priority 4 — Add missingness indicators

For numeric columns that have missing values in training, add a corresponding `*_is_missing` indicator. Retain the original value column; the fixed baseline will still impute it.

Why: missingness can itself be informative. For example, a roadway inventory field may be missing more often for particular road types.

The indicator-column list is learned from training only and reused unchanged on validation.

### Priority 5 — Transform skewed measurements

For heavily right-skewed, nonnegative traffic counts such as `road_AADT_Last_Actual`, test `log1p`. The supplied code only learns this for AADT columns with training skewness greater than 1.5 and no negative values. It uses a signed-log expression when applying the transform to guard against unexpected negative values.

Do not log-transform variables indiscriminately. In particular, signed pressure changes can be negative.

### Priority 6 — Normalize identifiers and categorical text

Treat ZIP code as a categorical identifier, not a continuous number. Convert values such as `11208.0` into a string representation such as `11208`. Trim surrounding whitespace in categorical values.

Do not apply arbitrary lowercasing to every field without checking whether case is meaningful.

### Additional geographic consideration

If `location` contains parseable latitude/longitude coordinates, consider parsing those coordinates into two numeric columns. Validate the exact format first. This may preserve geographic structure better than one-hot encoding exact coordinate strings. Do not infer coordinates from unrelated text.

## 2. Python implementation

The companion file `transformation.py` contains:

- `fit_transformation(X_train) -> state`
- `apply_transformation(X, state) -> DataFrame`

Example:

```python
from transformation import fit_transformation, apply_transformation

# Learn all transformation decisions from training predictors only.
state = fit_transformation(X_train)

# Apply the same state to both splits.
X_train_t = apply_transformation(X_train, state)
X_val_t = apply_transformation(X_val, state)

# Keep the fixed model unchanged.
model = train_baseline(X_train_t, y_train)
predictions = model.predict(X_val_t)
```

Do not fit the transformation state on validation or test data. Do not pass the target to either transformation function.

The code is a starting implementation, not a substitute for reviewing the data dictionary. In particular, verify numeric weather columns, the `999` wind-direction sentinel, timestamp formats/timezones, and the AADT column name before reporting results.

## 3. Validation checks

Run these checks after transformation:

```python
# Row counts and indexes
assert len(X_train_t) == len(X_train)
assert len(X_val_t) == len(X_val)
assert X_train_t.index.equals(X_train.index)
assert X_val_t.index.equals(X_val.index)

# Identical transformed schemas
assert X_train_t.columns.equals(X_val_t.columns)

# No infinite numerical values
numeric = X_train_t.select_dtypes(include="number")
assert not np.isinf(numeric.to_numpy()).any()

# Remaining missing values are allowed:
# the fixed baseline handles numerical and categorical imputation.
print("Numeric missing:", numeric.isna().sum().sum())
print(
    "Categorical missing:",
    X_train_t.select_dtypes(exclude="number").isna().sum().sum()
)

# Inspect learned numerical-string conversions
print(state["numeric_string_columns"])

# Inspect missingness indicators
indicators = [c for c in X_train_t if c.endswith("_is_missing")]
print("Missing indicators:", len(indicators))
print(X_train_t[indicators].mean().sort_values(ascending=False).head(15))

# Inspect remaining categorical cardinality
numeric_cols = X_train_t.select_dtypes(include="number").columns
categorical_cols = [c for c in X_train_t if c not in numeric_cols]
print(
    X_train_t[categorical_cols]
    .nunique(dropna=False)
    .sort_values(ascending=False)
    .head(20)
)
```

### Leakage review

The transformation functions do not accept or inspect `y_train` or `y_val`. All category counts, retained-category sets, skewness decisions, and missing-indicator decisions are learned from `X_train` only.

Separately inspect predictors for direct or indirect target leakage. If the target is defined using counts such as `number_of_persons_injured` or `number_of_persons_killed`, those columns must not be predictors. Flag them to the feature-selection teammate. Also inspect any fields that directly encode collision outcomes.

## 4. Experiment plan

Change one group of transformations at a time. Use the same fixed stratified split, same model, same threshold (0.5), and same F1 definition for every experiment.

| Experiment | Added transformations |
|---|---|
| E0 | Original baseline |
| E1 | Genuine numerical-string conversion |
| E2 | E1 + date/time extraction |
| E3 | E2 + rare-category grouping |
| E4 | E3 + missingness indicators |
| E5 | E4 + cyclical representations |
| E6 | E5 + AADT log transform |

Also compare rare-category minimum counts of 10, 25, and 50. Record F1, precision, recall, transformed column count, and one-hot feature count.

| Experiment | F1 | Precision | Recall | One-hot features |
|---|---:|---:|---:|---:|
| E0 — Baseline | 0.5858 | 0.594 | 0.578 | 168,000 |
| E1 | — | — | — | — |
| E2 | — | — | — | — |
| E3 | — | — | — | — |
| E4 | — | — | — | — |
| E5 | — | — | — | — |
| E6 | — | — | — | — |

## 5. Expected impact and risks

| Transformation | Expected impact | Main reason / risk |
|---|---|---|
| Numeric string conversion | Very high | Recovers ordered measurement relationships; incorrect conversion of codes is harmful. |
| Date/time extraction | Very high | Captures temporal patterns; check timezone and future-information risks. |
| Rare-category grouping | High | Reduces sparse dimensionality; may merge genuinely informative rare categories. |
| Missingness indicators | Medium-high | Captures informative missingness; may add noise. |
| Cyclical encoding | Medium | Represents wraparound in hour/month/direction. |
| AADT log transform | Medium | Reduces skew; may not help if the relationship is not log-like. |
| ZIP normalization | Low-medium | Correctly treats ZIP as an identifier. |

For wind direction, cyclical sine/cosine encoding is also worth testing because 359° and 1° are close in direction. Confirm that sentinel values are handled before creating those features.

Weather remarks are especially challenging: reducing 23,500 unique strings to a small number of categories saves many features but loses textual detail. The fixed pipeline does not provide TF-IDF or text embeddings, so rare grouping is a practical baseline transformation.

## 6. Final recommendation

Start with numeric conversion and timestamp extraction, then add rare-category grouping and missingness indicators. Evaluate each step independently. Do not assume a transformation helps simply because it is theoretically reasonable; use validation F1 and the fixed evaluation procedure to decide.

The current baseline F1 (0.5858) is below the always-positive reference (0.6086). Transformation may improve the representation, but it may not be sufficient by itself. Report the measured results honestly and keep the reserved test set untouched.
`````

### transformation.py

```python
"""
COMP 333 — NYC motor vehicle collision transformation stage

Usage:
    from transformation import fit_transformation, apply_transformation

    state = fit_transformation(X_train)
    X_train_t = apply_transformation(X_train, state)
    X_val_t = apply_transformation(X_val, state)

Fit ONLY on training predictors. Do not pass y, validation, or test data
to fit_transformation().
"""

import re
import numpy as np
import pandas as pd


RARE_MIN_COUNT = 25
MAX_CATEGORIES = 200
MAX_REMARK_CATEGORIES = 100

WEATHER_CODE_PATTERN = re.compile(
    r"(quality_code|source_code|_hour$|_day$|_month$|_minute$|_year$)",
    re.IGNORECASE,
)

DATE_COLUMNS = [
    "crash_utc",
    "crash_date",
    "weather_observation_utc",
    "weather_DATE",
]


def _base_transform(X, state):
    """Apply deterministic transformations using the fitted schema."""
    X = X.copy()

    # Match the columns seen during fitting, preserving incoming row order/index.
    for col in state["input_columns"]:
        if col not in X.columns:
            X[col] = pd.NA
    X = X[state["input_columns"]].copy()

    parsed_dates = {}

    # Convert explicitly identified numeric-looking weather measurements.
    for col in state["numeric_string_columns"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # NOAA's 999 wind-direction sentinel is treated as missing.
    for col in X.columns:
        if "wind_direction" in col.lower():
            X[col] = pd.to_numeric(X[col], errors="coerce").replace(999, np.nan)

    # ZIP codes are identifiers, not continuous measurements.
    if "zip_code" in X.columns:
        zip_numeric = pd.to_numeric(X["zip_code"], errors="coerce")
        X["zip_code"] = zip_numeric.round().astype("Int64").astype("string")

    # Extract temporal components and cyclical hour/month representations.
    for col in state["date_columns"]:
        if col not in X.columns:
            continue

        dt = pd.to_datetime(X[col], errors="coerce", utc=True)
        parsed_dates[col] = dt

        prefix = col.replace("_utc", "").replace("_DATE", "")
        X[f"{prefix}_year"] = dt.dt.year
        X[f"{prefix}_month"] = dt.dt.month
        X[f"{prefix}_day"] = dt.dt.day
        X[f"{prefix}_weekday"] = dt.dt.dayofweek
        X[f"{prefix}_hour"] = dt.dt.hour

        X[f"{prefix}_hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
        X[f"{prefix}_hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
        X[f"{prefix}_month_sin"] = np.sin(
            2 * np.pi * (dt.dt.month - 1) / 12
        )
        X[f"{prefix}_month_cos"] = np.cos(
            2 * np.pi * (dt.dt.month - 1) / 12
        )

        X = X.drop(columns=[col])

    # Parse HH:MM crash_time into numerical and cyclical features.
    if "crash_time" in X.columns:
        parts = X["crash_time"].astype("string").str.extract(
            r"^\s*(\d{1,2}):(\d{2})"
        )
        hour = pd.to_numeric(parts[0], errors="coerce")
        minute = pd.to_numeric(parts[1], errors="coerce")
        minutes_of_day = hour * 60 + minute

        X["crash_hour"] = hour
        X["crash_minute"] = minute
        X["crash_time_sin"] = np.sin(2 * np.pi * minutes_of_day / 1440)
        X["crash_time_cos"] = np.cos(2 * np.pi * minutes_of_day / 1440)
        X = X.drop(columns=["crash_time"])

    # Time gap between collision and associated weather observation.
    if (
        "crash_utc" in parsed_dates
        and "weather_observation_utc" in parsed_dates
    ):
        gap = (
            parsed_dates["crash_utc"]
            - parsed_dates["weather_observation_utc"]
        )
        X["weather_observation_age_minutes"] = (
            gap.dt.total_seconds() / 60
        )

    # Signed log1p is safe if unexpected negative values occur.
    for col in state["log_columns"]:
        values = pd.to_numeric(X[col], errors="coerce")
        X[col] = np.sign(values) * np.log1p(np.abs(values))

    # Add indicators without removing the original columns.
    for col in state["missing_indicator_columns"]:
        if col in X.columns:
            X[f"{col}_is_missing"] = X[col].isna().astype("int8")

    return X


def fit_transformation(X_train):
    """
    Learn transformation decisions from training predictors only.

    Returns a state dictionary to reuse unchanged on validation/test.
    No target variable is accepted or used.
    """
    X_train = X_train.copy()
    original_columns = X_train.columns.tolist()

    numeric_string_columns = []

    for col in X_train.columns:
        if not col.lower().startswith("weather_"):
            continue
        if col.lower() in {"weather_date", "weather_rem"}:
            continue
        if WEATHER_CODE_PATTERN.search(col):
            continue
        if not (
            pd.api.types.is_string_dtype(X_train[col])
            or X_train[col].dtype == object
        ):
            continue

        converted = pd.to_numeric(X_train[col], errors="coerce")
        nonmissing = X_train[col].notna().sum()
        if nonmissing == 0:
            continue

        conversion_rate = converted.notna().sum() / nonmissing
        if conversion_rate >= 0.90:
            numeric_string_columns.append(col)

    # Add confirmed measurements from the project data dictionary here.
    # Do not add code/identifier columns just because they contain digits.
    additional_measurements = []

    for col in additional_measurements:
        if col in X_train.columns:
            numeric_string_columns.append(col)

    numeric_string_columns = list(dict.fromkeys(numeric_string_columns))
    date_columns = [c for c in DATE_COLUMNS if c in X_train.columns]

    state = {
        "input_columns": original_columns,
        "numeric_string_columns": numeric_string_columns,
        "date_columns": date_columns,
        "log_columns": [],
        "missing_indicator_columns": [],
        "rare_categories": {},
        "categorical_columns": [],
        "output_columns": [],
    }

    X_work = _base_transform(X_train, state)

    # Learn whether AADT is sufficiently right-skewed to log-transform.
    for col in X_work.columns:
        if "AADT" not in col.upper():
            continue
        if not pd.api.types.is_numeric_dtype(X_work[col]):
            continue

        values = X_work[col].dropna()
        if len(values) and values.min() >= 0 and values.skew() > 1.5:
            state["log_columns"].append(col)

    X_work = _base_transform(X_train, state)

    numeric_cols = X_work.select_dtypes(include="number").columns.tolist()
    state["missing_indicator_columns"] = [
        col for col in numeric_cols if X_work[col].isna().any()
    ]

    X_work = _base_transform(X_train, state)

    numeric_cols = X_work.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in X_work.columns if c not in numeric_cols]
    state["categorical_columns"] = categorical_cols

    # Category frequency and retained-category lists are learned on train only.
    for col in categorical_cols:
        values = X_work[col].astype("string").str.strip()
        counts = values.dropna().value_counts()

        max_categories = (
            MAX_REMARK_CATEGORIES if "REM" in col.upper()
            else MAX_CATEGORIES
        )
        frequent = counts[counts >= RARE_MIN_COUNT].index.tolist()
        state["rare_categories"][col] = set(frequent[:max_categories])

    state["output_columns"] = apply_transformation(
        X_train, state
    ).columns.tolist()

    return state


def apply_transformation(X, state):
    """Apply the fitted state to a split; preserve its index and row order."""
    original_index = X.index.copy()
    X_out = _base_transform(X, state)

    for col in state["categorical_columns"]:
        if col not in X_out.columns:
            X_out[col] = pd.NA

        values = X_out[col].astype("string").str.strip()
        frequent = state["rare_categories"][col]

        # Leave missing values missing for the fixed baseline imputer.
        X_out[col] = values.where(
            values.isna() | values.isin(frequent),
            "__RARE__",
        )

    if state["output_columns"]:
        X_out = X_out.reindex(columns=state["output_columns"])

    X_out.index = original_index
    return X_out
```

## Prompt 2

I tested your transformation on our real data with the fixed model. It runs and passes our leakage checks, and validation F1 went from 0.5860 to 0.6172. But checking what the code actually did to our columns, I found these problems:

1. Mixed time zones: crash_hour ends up in local NYC time (it is overwritten by the value parsed from crash_time), but crash_hour_sin and crash_hour_cos are computed from crash_utc in UTC. For the first training crash, crash_time is "13:00" and crash_hour is 13, but its sin/cos correspond to hour 17.
2. crash_date is always midnight ("2025-04-03T00:00:00.000"), so crash_date_hour is always 0 and its sin/cos columns are constant.
3. weather_ceiling_height uses 22000 as NOAA's code for "unlimited". 23,775 training rows keep 22000 as if it were a real height.
4. weather_pressure_3hr_change_Measurement_Code was converted to a number, but it is a code.
5. weather_observation_age_minutes is identical to a column we already have, weather_age_min (correlation 1.0).
6. Missing numeric values are left as NaN, so the fixed model fills them with 0 (e.g. a speed limit of 0 mph). After your transformation, 1,057,513 numeric cells in training are still missing.
7. crash_year, crash_month, crash_day and crash_weekday are float64 in training (8 crashes in the daylight-saving changeover hour have no date) but int32 in validation.
8. The code raised 280 "DataFrame is highly fragmented" warnings and a deprecation warning for Series.dt.dayofweek. We use Python 3.12 and pandas 3.1.

Please fix these and send the complete updated code (fit_transformation and apply_transformation), with a short explanation of each change. Keep the same rules as before: learn everything from training only, keep the crash_id index, row order and row count, don't drop columns except ones replaced by features derived from them, and don't create a feature that already exists.

## Response 2

ChatGPT returned a package with `COMP333_Transformation_Response.md` (the explanation) and an updated `transformation.py`. Both are reproduced below without changes. The package also contained a `__pycache__` folder (compiled Python from running the code), which is not reproduced.

### COMP333_Transformation_Response.md

`````markdown
# COMP 333 — Updated Data Transformation Response

## Project context

The project predicts whether a 2025 NYC police-reported motor vehicle collision involved an injury or fatality. The positive class is `1`. The fixed stratified split has 59,891 training rows and 12,834 validation rows, with approximately 43.7% positive cases. The reserved test set must remain untouched.

The transformation stage should change predictor representations without changing the fixed model. The model remains the team's existing preprocessing and balanced logistic-regression pipeline. The transformation functions do not receive the target and learn all statistics from `X_train` only.

## What the updated transformation does

1. **Converts numeric-looking weather measurements.** Weather string columns are converted only when at least 90% of their nonmissing training values parse as numbers. Known code fields are excluded, including quality, source, and measurement codes and weather calendar-code fields. ZIP code remains categorical.
2. **Handles special NOAA values.** Wind direction `999` is treated as missing. Ceiling height `22000` is treated as the NOAA unlimited-ceiling sentinel rather than a measured height.
3. **Separates UTC and local time.** UTC timestamps get source-specific calendar/hour features. `crash_time` is treated as NYC local wall-clock time and gets its own local hour, minute, and cyclical time-of-day features. `crash_date` is date-only, so no meaningless constant hour is created.
4. **Adds cyclical representations.** Hour and month use sine/cosine features. Wind direction also uses sine/cosine so directions near 0°/360° are represented as close together.
5. **Avoids duplicate weather-age features.** It does not create `weather_observation_age_minutes` if `weather_age_min` already exists.
6. **Groups rare categories.** Category frequencies are learned from training rows only. Categories below 25 observations are grouped into `__RARE__`, with retained-category caps of 200 generally and 100 for remarks.
7. **Adds numeric missingness indicators.** Indicators are created for numeric columns that contain missing values in training, before imputation.
8. **Transforms highly skewed AADT.** AADT columns are log-transformed only when training values are nonnegative and training skewness exceeds 1.5.
9. **Imputes numeric missing values using training medians.** Medians are learned from `X_train`; an all-empty numeric training column uses 0 as its fallback. This ensures the transformed numeric columns contain no missing values.
10. **Freezes the output schema.** Validation is aligned to the training output columns and numeric dtypes. The functions preserve row count, row order, and index.

## Usage

```python
from transformation import fit_transformation, apply_transformation

# Fit transformation decisions on training predictors only.
state = fit_transformation(X_train)

# Apply the same learned state to each split.
X_train_t = apply_transformation(X_train, state)
X_val_t = apply_transformation(X_val, state)

# Keep the team's fixed model unchanged.
model = train_baseline(X_train_t, y_train)
y_val_pred = model.predict(X_val_t)
```

Do not fit on validation or test data. Do not pass `y_train` or `y_val` to either transformation function.

## Validation checks

```python
import numpy as np

assert len(X_train_t) == len(X_train)
assert len(X_val_t) == len(X_val)
assert X_train_t.index.equals(X_train.index)
assert X_val_t.index.equals(X_val.index)
assert X_train_t.columns.equals(X_val_t.columns)

numeric = X_train_t.select_dtypes(include="number")
assert not np.isnan(numeric.to_numpy()).any()
assert np.isfinite(numeric.to_numpy()).all()

print("Transformed columns:", X_train_t.shape[1])
print("Numeric-string conversions:", state["numeric_string_columns"])
print("Log-transformed columns:", state["log_columns"])
print("Missingness indicators:", len(state["missing_indicator_columns"]))
```

Categorical missing values are intentionally retained; the fixed baseline's categorical preprocessing handles them. Numeric values are imputed in this transformation stage using training medians.

## Important checks before reporting results

- Review `state["numeric_string_columns"]` against the dataset's data dictionary. The 90% rule is a conservative automatic heuristic, not a replacement for semantic review.
- Confirm the timezone and meaning of each timestamp, especially `weather_DATE` and `weather_observation_utc`.
- Confirm that weather observations are available at the prediction time. Do not use information recorded after the collision if it would be unavailable in the intended real-world prediction setting.
- Check whether fields such as `number_of_persons_injured` or `number_of_persons_killed` directly define the target. If they do, they must be excluded from predictors by the feature-selection stage.
- Confirm the NOAA sentinel meanings and AADT field semantics with the data dictionary.

## Experiment plan

Use the same fixed split, model, threshold (0.5), and positive-class F1 for every comparison. Change one transformation group at a time:

| Experiment | Added transformations |
|---|---|
| E0 | Original baseline |
| E1 | Genuine numeric-string conversion |
| E2 | E1 + date/time extraction |
| E3 | E2 + rare-category grouping |
| E4 | E3 + missingness indicators |
| E5 | E4 + cyclical representations |
| E6 | E5 + AADT log transform |

Also compare rare-category minimum counts of 10, 25, and 50. Record F1, precision, recall, transformed column count, and one-hot feature count. Do not use the reserved test set for choosing transformations.

## Caveats

- Grouping rare categories reduces sparse dimensionality but can remove useful signal from uncommon streets, locations, or vehicle categories.
- The code uses known sentinel handling for the described NOAA fields; verify these values against the source documentation.
- The implementation intentionally avoids overwriting existing derived-feature names. It does not attempt broad automatic duplicate-column detection; inspect correlations or exact duplicates separately if needed.
- The transformation is a candidate representation, not a guarantee of improved validation performance. Compare measured validation metrics against the original baseline and the always-positive reference, and report the results honestly.
`````

### transformation.py

```python
"""
COMP 333 — NYC collision transformation.

Fit only on training predictors:
    state = fit_transformation(X_train)

Apply unchanged to each split:
    X_train_t = apply_transformation(X_train, state)
    X_val_t = apply_transformation(X_val, state)
"""

import re
import numpy as np
import pandas as pd


RARE_MIN_COUNT = 25
MAX_CATEGORIES = 200
MAX_REMARK_CATEGORIES = 100

CODE_PATTERN = re.compile(
    r"(?:quality|source|measurement)_code$", re.IGNORECASE
)
WEATHER_CALENDAR_CODE_PATTERN = re.compile(
    r"^weather_(?:hour|day|month|minute|year)$", re.IGNORECASE
)

DATE_COLUMNS = [
    "crash_utc",
    "crash_date",
    "weather_observation_utc",
    "weather_DATE",
]
DATE_ONLY_COLUMNS = {"crash_date"}


def _is_code_column(name):
    """Identify fields that are codes/identifiers, not measurements."""
    name = str(name)
    return (
        CODE_PATTERN.search(name) is not None
        or WEATHER_CALENDAR_CODE_PATTERN.match(name) is not None
        or name.lower() in {
            "road_functional_class_code",
            "spatial_borocode",
        }
    )


def _parse_datetime(series):
    """Parse timestamp values consistently; UTC-labelled inputs are UTC."""
    return pd.to_datetime(series, errors="coerce", utc=True)


def _weekday_monday_zero(dt):
    """
    Monday=0 ... Sunday=6 using strftime rather than the deprecated
    Series.dt.dayofweek accessor in the user's pandas environment.
    strftime('%w') returns Sunday=0 ... Saturday=6.
    """
    sunday_zero = pd.to_numeric(dt.dt.strftime("%w"), errors="coerce")
    return (sunday_zero + 6) % 7


def _add_if_new(derived, existing_columns, name, values):
    """Never overwrite an existing input column or another derived column."""
    if name not in existing_columns and name not in derived:
        derived[name] = values


def _base_transform(X, state):
    """Apply deterministic transformations; no statistics are learned here."""
    original_index = X.index.copy()
    X = X.copy()

    # Enforce the training input schema and its column order.
    for col in state["input_columns"]:
        if col not in X.columns:
            X[col] = pd.NA
    X = X.loc[:, state["input_columns"]].copy()

    # Convert only numeric-looking weather measurements selected at fit time.
    for col in state["numeric_string_columns"]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    # Keep code columns categorical even if they arrive as numeric dtype.
    for col in [c for c in X.columns if _is_code_column(c)]:
        X[col] = X[col].astype("string")

    # ZIP code is an identifier, not a continuous measurement.
    if "zip_code" in X.columns:
        z = pd.to_numeric(X["zip_code"], errors="coerce")
        X["zip_code"] = z.round().astype("Int64").astype("string")

    # NOAA special values.
    if "weather_wind_direction" in X.columns:
        wind = pd.to_numeric(X["weather_wind_direction"], errors="coerce")
        X["weather_wind_direction"] = wind.replace(999, np.nan)

    if "weather_ceiling_height" in X.columns:
        ceiling = pd.to_numeric(
            X["weather_ceiling_height"], errors="coerce"
        )
        # In this dataset, 22000 means unlimited, not a measured height.
        X["weather_ceiling_height"] = ceiling.replace(22000, np.nan)

    derived = {}
    columns_to_replace = []

    # UTC/date fields have source-specific names, so UTC hours cannot
    # collide with the local wall-clock hour parsed from crash_time.
    for col in state["date_columns"]:
        if col not in X.columns:
            continue

        dt = _parse_datetime(X[col])
        prefix = col

        _add_if_new(derived, X.columns, f"{prefix}_year", dt.dt.year)
        _add_if_new(derived, X.columns, f"{prefix}_month", dt.dt.month)
        _add_if_new(derived, X.columns, f"{prefix}_day", dt.dt.day)
        _add_if_new(
            derived, X.columns, f"{prefix}_weekday",
            _weekday_monday_zero(dt)
        )

        # crash_date is date-only (midnight); do not create a constant hour.
        if col not in DATE_ONLY_COLUMNS:
            hour = dt.dt.hour
            _add_if_new(derived, X.columns, f"{prefix}_hour", hour)
            _add_if_new(
                derived, X.columns, f"{prefix}_hour_sin",
                np.sin(2 * np.pi * hour / 24)
            )
            _add_if_new(
                derived, X.columns, f"{prefix}_hour_cos",
                np.cos(2 * np.pi * hour / 24)
            )

        _add_if_new(
            derived, X.columns, f"{prefix}_month_sin",
            np.sin(2 * np.pi * (dt.dt.month - 1) / 12)
        )
        _add_if_new(
            derived, X.columns, f"{prefix}_month_cos",
            np.cos(2 * np.pi * (dt.dt.month - 1) / 12)
        )
        columns_to_replace.append(col)

    # crash_time is NYC local wall-clock time. Keep it separate from UTC.
    if "crash_time" in X.columns:
        parts = X["crash_time"].astype("string").str.extract(
            r"^\s*(\d{1,2}):(\d{2})"
        )
        local_hour = pd.to_numeric(parts[0], errors="coerce")
        local_minute = pd.to_numeric(parts[1], errors="coerce")
        local_minutes = local_hour * 60 + local_minute

        _add_if_new(
            derived, X.columns, "crash_local_hour", local_hour
        )
        _add_if_new(
            derived, X.columns, "crash_local_minute", local_minute
        )
        _add_if_new(
            derived, X.columns, "crash_local_time_sin",
            np.sin(2 * np.pi * local_minutes / 1440)
        )
        _add_if_new(
            derived, X.columns, "crash_local_time_cos",
            np.cos(2 * np.pi * local_minutes / 1440)
        )
        columns_to_replace.append("crash_time")

    # Do not recreate weather observation age when weather_age_min exists.
    if (
        "weather_age_min" not in X.columns
        and "crash_utc" in X.columns
        and "weather_observation_utc" in X.columns
        and "weather_observation_age_minutes" not in X.columns
    ):
        crash_dt = _parse_datetime(X["crash_utc"])
        weather_dt = _parse_datetime(X["weather_observation_utc"])
        age = (crash_dt - weather_dt).dt.total_seconds() / 60
        _add_if_new(
            derived, X.columns, "weather_observation_age_minutes", age
        )

    # Wind direction is circular: 359 degrees is close to 1 degree.
    if "weather_wind_direction" in X.columns:
        wind = pd.to_numeric(X["weather_wind_direction"], errors="coerce")
        _add_if_new(
            derived, X.columns, "weather_wind_direction_sin",
            np.sin(2 * np.pi * wind / 360)
        )
        _add_if_new(
            derived, X.columns, "weather_wind_direction_cos",
            np.cos(2 * np.pi * wind / 360)
        )

    # Replace source timestamps only after deriving their components.
    if columns_to_replace:
        X = X.drop(columns=list(dict.fromkeys(columns_to_replace)))

    # Add derived columns in one concat, avoiding repeated column insertion.
    if derived:
        X = pd.concat(
            [X, pd.DataFrame(derived, index=original_index)], axis=1
        )

    # Training-learned log transformations.
    for col in state["log_columns"]:
        if col in X.columns:
            values = pd.to_numeric(X[col], errors="coerce")
            X[col] = np.sign(values) * np.log1p(np.abs(values))

    # Missing indicators are created BEFORE numeric imputation.
    indicators = {
        f"{col}_is_missing": X[col].isna().astype("int8")
        for col in state["missing_indicator_columns"]
        if col in X.columns and f"{col}_is_missing" not in X.columns
    }
    if indicators:
        X = pd.concat(
            [X, pd.DataFrame(indicators, index=original_index)], axis=1
        )

    X = X.copy()  # consolidate blocks
    X.index = original_index
    return X


def fit_transformation(X_train):
    """
    Learn all state from training predictors only.
    Does not accept or inspect the target.
    """
    X_train = X_train.copy()

    state = {
        "input_columns": X_train.columns.tolist(),
        "numeric_string_columns": [],
        "date_columns": [c for c in DATE_COLUMNS if c in X_train.columns],
        "log_columns": [],
        "missing_indicator_columns": [],
        "numeric_columns": [],
        "numeric_medians": {},
        "categorical_columns": [],
        "rare_categories": {},
        "output_columns": [],
    }

    # Identify numeric-looking weather measurements, excluding codes.
    numeric_string_columns = []
    for col in X_train.columns:
        if not str(col).lower().startswith("weather_"):
            continue
        if str(col).lower() in {"weather_date", "weather_rem"}:
            continue
        if _is_code_column(col):
            continue
        if WEATHER_CALENDAR_CODE_PATTERN.match(str(col)):
            continue
        if not (
            pd.api.types.is_string_dtype(X_train[col])
            or X_train[col].dtype == object
        ):
            continue

        nonmissing = X_train[col].notna().sum()
        if nonmissing == 0:
            continue

        converted = pd.to_numeric(X_train[col], errors="coerce")
        if converted.notna().sum() / nonmissing >= 0.90:
            numeric_string_columns.append(col)

    # Add other measurements here only if confirmed by the data dictionary.
    additional_measurements = []
    for col in additional_measurements:
        if col in X_train.columns and not _is_code_column(col):
            numeric_string_columns.append(col)

    state["numeric_string_columns"] = list(
        dict.fromkeys(numeric_string_columns)
    )

    X_work = _base_transform(X_train, state)

    # Learn AADT log decision using training values only.
    for col in X_work.columns:
        if "AADT" not in str(col).upper():
            continue
        if not pd.api.types.is_numeric_dtype(X_work[col]):
            continue

        values = pd.to_numeric(X_work[col], errors="coerce").dropna()
        if (
            len(values) > 0
            and values.min() >= 0
            and values.skew() > 1.5
        ):
            state["log_columns"].append(col)

    X_work = _base_transform(X_train, state)

    numeric_before_indicators = X_work.select_dtypes(
        include=["number"]
    ).columns.tolist()

    state["missing_indicator_columns"] = [
        col for col in numeric_before_indicators
        if X_work[col].isna().any()
    ]

    X_work = _base_transform(X_train, state)

    state["numeric_columns"] = X_work.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Training medians only. All-empty numeric columns use 0 as fallback.
    medians = {}
    for col in state["numeric_columns"]:
        median = pd.to_numeric(X_work[col], errors="coerce").median()
        medians[col] = 0.0 if pd.isna(median) else float(median)
    state["numeric_medians"] = medians

    numeric_set = set(state["numeric_columns"])
    state["categorical_columns"] = [
        col for col in X_work.columns if col not in numeric_set
    ]

    # Learn rare-category groups from training rows only.
    rare_categories = {}
    for col in state["categorical_columns"]:
        values = X_work[col].astype("string").str.strip()
        counts = values.dropna().value_counts()

        limit = (
            MAX_REMARK_CATEGORIES
            if "REM" in str(col).upper()
            else MAX_CATEGORIES
        )
        frequent = counts[counts >= RARE_MIN_COUNT].index.tolist()
        rare_categories[col] = set(frequent[:limit])

    state["rare_categories"] = rare_categories

    # Freeze the exact output schema using the normal application path.
    state["output_columns"] = apply_transformation(
        X_train, state
    ).columns.tolist()

    return state


def apply_transformation(X, state):
    """
    Apply the frozen training state to any split.
    Preserves index, row order, and row count.
    """
    original_index = X.index.copy()
    X_out = _base_transform(X, state)

    # Ensure all expected categorical fields exist.
    for col in state["categorical_columns"]:
        if col not in X_out.columns:
            X_out[col] = pd.NA

    # Normalize categories and use only training-learned frequent values.
    for col in state["categorical_columns"]:
        values = X_out[col].astype("string").str.strip()
        frequent = state["rare_categories"][col]
        X_out[col] = values.where(
            values.isna() | values.isin(frequent),
            "__RARE__",
        )

    # Impute every numeric column with its training median.
    for col in state["numeric_columns"]:
        if col not in X_out.columns:
            X_out[col] = np.nan

        X_out[col] = pd.to_numeric(
            X_out[col], errors="coerce"
        ).astype("float64")
        X_out[col] = X_out[col].fillna(
            state["numeric_medians"][col]
        )

    if state["output_columns"]:
        X_out = X_out.reindex(columns=state["output_columns"])

    # Stable numerical dtype in both training and validation.
    for col in state["numeric_columns"]:
        if col in X_out.columns:
            X_out[col] = X_out[col].astype("float64")

    X_out = X_out.copy()
    X_out.index = original_index
    return X_out
```
