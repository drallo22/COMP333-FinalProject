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
