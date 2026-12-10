"""Selected redundancy filter for transformed collision predictors.

Adapted from Claude Opus 5.5's filter-only proposal.
"""

import hashlib
import re

import numpy as np
import pandas as pd


PREFERRED_COLUMNS = ("weather_station_id", "weather_station_name", "weather_observation_utc")
MISSING = "__MISSING__"
PROVENANCE = re.compile(
    r"_(Quality_Code|Report_Type|Source_Code|Source_Station_ID|Measurement_Code)$"
)


def _is_numeric(series):
    # same rule as the shared classifier: select_dtypes(include="number")
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _encoded_key(series):
    """Return (kind, array) describing what the shared encoder makes of this column."""
    if _is_numeric(series):
        values = series.astype("float64").fillna(0.0).to_numpy()
        if np.unique(values).size <= 2:
            # a two-valued number is one indicator: same information as a 2-level category
            return "partition", pd.factorize(values, sort=False)[0]
        z = (values - values.mean()) / values.std()
        first = z[np.flatnonzero(z)[0]]
        return "linear", np.round(z * np.sign(first), 9)
    text = series.astype("string").fillna(MISSING)
    return "partition", pd.factorize(text, sort=False)[0]


def _keep_priority(column, position, prefer):
    """Lower sorts first. Columns are identical on training rows, so this is about which
    definition we trust more for future rows, not about training fit."""
    return (
        prefer.index(column) if column in prefer else len(prefer),  # 1. canonical names
        bool(PROVENANCE.search(column)),                            # 2. not provenance metadata
        column.endswith("__missing"),                               # 3. a real value over an indicator
        position,                                                   # 4. earlier column (stable)
    )


def _redundancy_filter(X_train, prefer):
    all_missing = X_train.columns[X_train.isna().all()].tolist()
    constant, groups = [], {}
    for position, column in enumerate(X_train.columns):
        if column in all_missing:
            continue
        kind, array = _encoded_key(X_train[column])
        if np.unique(array).size <= 1:
            constant.append(column)
            continue
        digest = hashlib.sha256(kind.encode() + array.tobytes()).hexdigest()
        groups.setdefault(digest, []).append((position, column, array))

    duplicates, duplicate_of = [], {}
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: _keep_priority(m[1], m[0], prefer))
        _, kept, kept_array = members[0]
        for _, column, array in members[1:]:
            if not np.array_equal(array, kept_array):  # hash collision guard
                raise RuntimeError(f"Hash collision between {kept} and {column}")
            duplicates.append(column)
            duplicate_of[column] = kept
    dropped = set(all_missing) | set(constant) | set(duplicates)
    keep = [c for c in X_train.columns if c not in dropped]
    return keep, {
        "all_missing": all_missing, "constant": constant, "duplicate_of": duplicate_of,
    }


def fit_feature_selection(X_train):
    """Learn the selected input columns from transformed training data."""
    keep, filtered = _redundancy_filter(X_train, list(PREFERRED_COLUMNS))
    return {"input_columns": X_train.columns.tolist(), "keep": keep, **filtered}


def apply_feature_selection(X, state):
    """Keep the learned columns, in training order. Index and row order are unchanged."""
    if X.columns.tolist() != state["input_columns"]:
        raise ValueError("Columns differ from the training columns the selection was fit on.")
    return X[state["keep"]].copy()
