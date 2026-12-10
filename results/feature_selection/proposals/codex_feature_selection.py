"""Conservative feature selection for the shared collision classifier."""

import pandas as pd


PREFERRED_COLUMNS = (
    "weather_station_id",
    "weather_station_name",
    "weather_observation_utc",
)


def encoded_values(series):
    """Match the classifier's input conversion before scaling or one-hot encoding."""
    if series.dtype.kind in "iufc":
        return "numeric", series.astype("float64").fillna(0)
    return "categorical", series.astype("string").fillna("__MISSING__")


def fit_feature_selection(X_train):
    """Drop empty, constant, and exact duplicate model inputs using training only."""
    preferred = [name for name in PREFERRED_COLUMNS if name in X_train]
    ordered = preferred + [name for name in X_train if name not in preferred]
    seen = {}
    dropped = {}
    for name in ordered:
        series = X_train[name]
        if series.isna().all():
            dropped[name] = ("all missing", None)
            continue
        kind, values = encoded_values(series)
        if values.nunique(dropna=False) == 1:
            dropped[name] = ("constant", None)
            continue
        fingerprint = (kind, int(pd.util.hash_pandas_object(values, index=False).sum()))
        matches = seen.setdefault(fingerprint, [])
        for kept, kept_values in matches:
            if values.equals(kept_values):
                dropped[name] = ("duplicate", kept)
                break
        else:
            matches.append((name, values))

    return {
        "keep": [name for name in X_train if name not in dropped],
        "dropped": dropped,
    }


def apply_feature_selection(X, state):
    """Apply the frozen list without inspecting the values of the new rows."""
    return X.loc[:, state["keep"]]
