"""Shared data, split, and validation helpers for the fixed severity baseline."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
THRESHOLD = 0.5
BASELINE_F1 = 0.5858458205452247


def load_data(path="data/integrated/collisions_2025.parquet"):
    """Return eligible predictors and binary labels, both indexed by crash_id."""
    collisions = pd.read_parquet(path).sort_values("crash_id")
    if collisions["crash_id"].isna().any() or not collisions["crash_id"].is_unique:
        raise ValueError("The integrated dataset must have unique, nonmissing crash IDs.")
    collisions = collisions.set_index("crash_id")
    counts = collisions[["number_of_persons_injured", "number_of_persons_killed"]]
    if counts.isna().any().any() or not counts.ge(0).all().all():
        raise ValueError("The overall casualty counts must be complete and nonnegative.")
    target = counts.gt(0).any(axis=1).astype("int8").rename("severity")

    casualty = collisions.columns[collisions.columns.str.startswith("number_of_")].tolist()
    factors = collisions.columns[
        collisions.columns.str.startswith("contributing_factor_vehicle_")
    ].tolist()
    if len(casualty) != 8 or len(factors) != 5:
        raise ValueError("The integrated dataset is missing the expected casualty or factor fields.")
    roadway_ids = ["road_OBJECTID", "road_Id", "road_ROUTE_ID", "road_DOT_ID"]
    undated_traffic = [
        "road_AADT_Current_Estimate", "road_AADT_Single_Unit", "road_AADT_Combination_Unit",
    ]
    actual_year = collisions["road_AADT_Last_Actual_Count_Year"]
    actual_traffic = collisions["road_AADT_Last_Actual"].notna()
    if actual_year.loc[actual_traffic].isna().any() or not actual_year.dropna().lt(2025).all():
        raise ValueError("Retained historical traffic counts must have a year before 2025.")
    has_weather = collisions["weather_observation_utc"].notna()
    if not collisions.loc[has_weather, "weather_observation_utc"].le(
        collisions.loc[has_weather, "crash_utc"]
    ).all():
        raise ValueError("Matched weather reports must be at or before the crash time.")

    return collisions.drop(columns=casualty + factors + roadway_ids + undated_traffic), target


def get_split_ids(target, path="data/splits.csv"):
    """Read the fixed manifest and return ordered crash IDs for each split."""
    manifest = pd.read_csv(path, dtype={"crash_id": str, "split": str}).set_index("crash_id")
    if (
        not manifest.index.is_unique
        or not target.index.is_unique
        or set(manifest.index) != set(target.index)
        or set(manifest["split"]) != {"train", "validation", "test"}
    ):
        raise ValueError("The split manifest must assign every crash ID to exactly one split.")

    # The CSV fixes membership but is sorted by ID. Replay the verified split
    # solely to recover the original training and validation row order.
    target = target.sort_index()
    train, holdout = train_test_split(
        target.index.to_numpy(), test_size=0.30, stratify=target, random_state=SEED,
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, stratify=target.loc[holdout], random_state=SEED,
    )
    splits = {"train": train, "validation": validation, "test": test}
    for name, ids in splits.items():
        if set(ids) != set(manifest.index[manifest["split"].eq(name)]):
            raise ValueError(f"The saved {name} assignment differs from the verified baseline.")
    return splits


def _as_categories(frame):
    return frame.astype("string").fillna("__MISSING__")


def train_baseline(X_train, y_train):
    """Fit the fixed input conversion and classifier on prepared training rows."""
    if not X_train.index.is_unique or not X_train.index.equals(y_train.index):
        raise ValueError("Training features and labels must have the same ordered crash IDs.")
    X_train = X_train.drop(columns=X_train.columns[X_train.isna().all()])
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = X_train.columns.difference(numeric, sort=False).tolist()
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                                  StandardScaler()), numeric),
        ("categorical", make_pipeline(
            FunctionTransformer(_as_categories),
            OneHotEncoder(handle_unknown="ignore", sparse_output=True),
        ), categorical),
    ], sparse_threshold=1.0)
    # LogisticRegression's default L2 regularization matches the baseline notebook.
    classifier = LogisticRegression(
        solver="liblinear", C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED,
    )
    return make_pipeline(preprocessor, classifier).fit(X_train, y_train)


def predict_labels(model, features):
    """Return class predictions at the fixed 0.5 threshold, indexed by crash_id."""
    probabilities = model.predict_proba(features)[:, list(model.classes_).index(1)]
    labels = (probabilities >= THRESHOLD).astype(np.int8)
    return pd.Series(labels, index=features.index, name="prediction")


def evaluate_validation(y_validation, predictions):
    """Return class-1 metrics, the confusion matrix, and F1 minus the original baseline."""
    if not y_validation.index.is_unique or not y_validation.index.equals(predictions.index):
        raise ValueError("Validation labels and predictions must have the same ordered crash IDs.")
    f1 = f1_score(y_validation, predictions, pos_label=1)
    return {
        "f1": f1,
        "precision": precision_score(y_validation, predictions, pos_label=1, zero_division=0),
        "recall": recall_score(y_validation, predictions, pos_label=1, zero_division=0),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_validation, predictions, labels=[0, 1]),
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        ),
        "delta_f1": f1 - BASELINE_F1,
    }
