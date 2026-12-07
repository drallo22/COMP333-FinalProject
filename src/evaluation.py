"""Shared data, split, and validation helpers for the fixed severity baseline."""

from hashlib import sha256
import platform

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


def get_split_ids(target):
    """Return ordered split IDs from the full original target, before preparation."""
    if not target.index.is_unique or target.index.hasnans:
        raise ValueError("The target must have unique, nonmissing crash IDs.")
    target = target.sort_index()
    train, holdout = train_test_split(
        target.index.to_numpy(), test_size=0.30, stratify=target, random_state=SEED,
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, stratify=target.loc[holdout], random_state=SEED,
    )
    return {"train": train, "validation": validation, "test": test}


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


def evaluate_validation(y_validation, predictions, baseline_f1=None):
    """Return class-1 metrics and a delta when this run's baseline is supplied."""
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
        "delta_f1": None if baseline_f1 is None else f1 - baseline_f1,
    }


def baseline_diagnostics(model, X_train, y_train, X_val, y_val):
    """Capture comparable inputs, encoding, and predictions without refitting."""
    import importlib
    from threadpoolctl import threadpool_info

    def frame_hash(frame):
        return sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()

    def matrix_details(frame):
        matrix = model.steps[0][1].transform(frame).tocsr()
        matrix.sort_indices()
        digest = sha256()
        for array in (matrix.data, matrix.indices, matrix.indptr):
            digest.update(array.tobytes())
        return {"shape": list(matrix.shape), "sha256": digest.hexdigest()}

    probabilities = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= THRESHOLD).astype(np.int8)
    classifier = model.steps[-1][1]
    versions = {
        name: importlib.import_module(name).__version__
        for name in ("pandas", "numpy", "scipy", "sklearn", "pyarrow", "geopandas", "shapely", "pyproj")
    }
    return {
        "runtime": {"python": platform.python_version(), "system": platform.system(),
                    "machine": platform.machine(), "packages": versions},
        "numeric_libraries": [
            {key: pool.get(key) for key in ("internal_api", "version", "num_threads", "architecture")}
            for pool in threadpool_info()
        ],
        "training_ids_sha256": sha256("\n".join(map(str, X_train.index)).encode()).hexdigest(),
        "validation_ids_sha256": sha256("\n".join(map(str, X_val.index)).encode()).hexdigest(),
        "training_values_sha256": frame_hash(X_train),
        "validation_values_sha256": frame_hash(X_val),
        "training_labels_sha256": frame_hash(y_train),
        "validation_labels_sha256": frame_hash(y_val),
        "columns": X_train.columns.tolist(),
        "dtypes": X_train.dtypes.astype(str).to_dict(),
        "encoded_train": matrix_details(X_train),
        "encoded_validation": matrix_details(X_val),
        "classifier": classifier.get_params(),
        "iterations": classifier.n_iter_.tolist(),
        "coefficients_sha256": sha256(classifier.coef_.tobytes() + classifier.intercept_.tobytes()).hexdigest(),
        "probabilities_sha256": sha256(probabilities.tobytes()).hexdigest(),
        "predictions_sha256": sha256(predictions.tobytes()).hexdigest(),
        "validation_f1": f1_score(y_val, predictions, pos_label=1),
        "validation_predictions": [
            {"crash_id": str(crash_id), "probability": float(probability), "prediction": int(label)}
            for crash_id, probability, label in zip(X_val.index, probabilities, predictions)
        ],
    }
