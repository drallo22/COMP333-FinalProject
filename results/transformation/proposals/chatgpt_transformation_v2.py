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
