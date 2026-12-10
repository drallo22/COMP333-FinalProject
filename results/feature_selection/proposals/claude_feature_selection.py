"""
COMP 333 - Feature selection stage (Claude proposal)
====================================================

Public API:

    state = fit_feature_selection(X_train, y_train)   # learns the kept columns from TRAINING rows only
    X_out = apply_feature_selection(X, state)         # keeps exactly those columns, in that order

`apply_feature_selection` only reads `state["keep"]`; nothing is learned from the rows it
receives. Crash IDs (the index), row order and row count are unchanged.

Step 1 - redundancy filter (unsupervised, y is not used)
    Looks at each column the way the shared classifier's encoder sees it
    (numbers: missing -> 0, then standardized; everything else: text with missing ->
    "__MISSING__", then one-hot) and drops
      * all-missing columns (the shared classifier drops these anyway),
      * constant columns (one encoded value on every training row),
      * duplicates: columns whose encoded form carries exactly the same information as a
        kept column on the training rows. For categories that means "the same grouping of
        rows" (e.g. road_Functional_Class_Code vs road_Functional_Class_Desc: different labels,
        identical one-hot columns up to order). For numbers it means "identical after
        standardizing, up to sign", which the linear model cannot tell apart.
    Within a duplicate group, the column kept is chosen by `_keep_priority` (see below).

Step 2 - group ablation (supervised, training rows only, stratified K-fold CV)
    Columns are put into meaning-based groups (weather provenance metadata, street names,
    location grid, ...). Starting from all groups, each round scores "current set" and
    "current set minus one group" with the UNCHANGED shared `train_baseline` + `predict_labels`
    (balanced logistic regression, one-hot, 0.5 threshold) on the same folds, and removes the
    group whose removal raises positive-class F1 the most, but only if the mean gain is at
    least `min_gain` and the gain is positive in at least `min_folds_improved` folds.
    Repeats until no group qualifies. Validation and test rows are never touched.

Runtime: one shared-classifier fit on ~48k rows takes about a minute on a laptop, so each
round is (groups + 1) x folds fits. Step 2 is therefore OFF by default; turn it on with
config={"run_group_ablation": True} if you have ~30+ minutes.
"""

import hashlib
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

DEFAULT_CONFIG = {
    # Step 2 settings
    # Off by default: it needs dozens of ~1-minute classifier fits. The filter alone takes seconds.
    "run_group_ablation": False,
    "n_splits": 3,
    "cv_seed": 42,
    "min_gain": 0.002,          # mean fold F1 gain needed to drop a group
    "min_folds_improved": 3,    # ... and it must help in at least this many folds (here: all)
    "max_rounds": 10,
    "n_jobs": 8,                # each worker needs ~1.3 GB RAM
    # groups that step 2 may never drop
    "protected_groups": [],
    # duplicate tie-break: listed columns win, earlier in the list first
    "prefer": [
        "weather_station_id",       # integration's canonical station key (== weather_STATION)
        "weather_station_name",     # integration's canonical name (== weather_Station_name)
        "weather_observation_utc",  # integration's canonical report time (== weather_DATE)
    ],
}

MISSING = "__MISSING__"

PROVENANCE = re.compile(
    r"_(Quality_Code|Report_Type|Source_Code|Source_Station_ID|Measurement_Code)$"
)
WEATHER_REPORT_TIME = {
    "weather_DATE", "weather_observation_utc", "weather_Year", "weather_Month",
    "weather_Day", "weather_Hour", "weather_Minute", "weather_age_min",
}
WEATHER_STATION = {
    "weather_assigned_station", "weather_station_distance_m", "weather_used_fallback",
    "weather_STATION", "weather_Station_name", "weather_LATITUDE", "weather_LONGITUDE",
    "weather_ELEVATION", "weather_station_id", "weather_station_name", "weather_borough",
}
ROAD_MATCH = {
    "road_distance_m", "road_name_similarity", "road_candidate_count",
    "road_candidates_within_50m", "road_unresolved_tie", "road_match_status",
    "road_name_agrees",
}
BOROUGH = {"borough", "spatial_borocode", "spatial_boroname", "borough_candidate_count"}


def feature_group(column):
    """Meaning-based group of a column; a missing-value indicator follows its base column."""
    base = column.removesuffix("__missing")
    if base.startswith("weather_") and PROVENANCE.search(base):
        return "weather_provenance"
    if base in WEATHER_REPORT_TIME:
        return "weather_report_time"
    if base in WEATHER_STATION:
        return "weather_station"
    if base.startswith(("weather_", "wx_")):
        return "weather_conditions"
    if base.startswith("vehicle_type"):
        return "vehicles"
    if base.startswith("crash_"):
        return "crash_time"
    if base == "location_grid":
        return "location_grid"
    if base == "zip_code":
        return "zip_code"
    if base in {"latitude", "longitude"}:
        return "coordinates"
    if base in BOROUGH:
        return "borough"
    if base.startswith(("on_street", "off_street", "cross_street")):
        return "street_names"
    if base in {"road_Roadway_Name", "road_Roadway_Name_type"}:
        return "road_name"
    if base in ROAD_MATCH:
        return "road_match_quality"
    if base.startswith("road_"):
        return "road_attributes"
    return "other"


# ------------------------------------------------------------------ step 1: redundancy filter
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


# ------------------------------------------------------------------ step 2: group ablation
def _fold_f1(X, y, columns, train_idx, test_idx):
    from src.evaluation import predict_labels, train_baseline

    model = train_baseline(X.iloc[train_idx][columns], y.iloc[train_idx])
    predictions = predict_labels(model, X.iloc[test_idx][columns])
    return f1_score(y.iloc[test_idx], predictions, pos_label=1)


def _group_ablation(X, y, keep, cfg, verbose):
    folds = list(StratifiedKFold(
        n_splits=cfg["n_splits"], shuffle=True, random_state=cfg["cv_seed"]
    ).split(np.zeros(len(y)), y))
    groups = {}
    for column in keep:
        groups.setdefault(feature_group(column), []).append(column)

    active = sorted(groups)
    history, removed = [], []
    for round_number in range(1, cfg["max_rounds"] + 1):
        candidates = [g for g in active if g not in cfg["protected_groups"]]
        if not candidates or len(active) < 2:
            break
        settings = [None] + candidates
        jobs = [
            (setting, i, [c for c in keep if feature_group(c) in active and feature_group(c) != setting])
            for setting in settings for i in range(len(folds))
        ]
        scores = Parallel(n_jobs=cfg["n_jobs"])(
            delayed(_fold_f1)(X, y, columns, *folds[i]) for _, i, columns in jobs
        )
        table = pd.DataFrame(
            [(s or "<none>", i, f) for (s, i, _), f in zip(jobs, scores)],
            columns=["dropped", "fold", "f1"],
        ).pivot(index="dropped", columns="fold", values="f1")
        gain = table.drop(index="<none>").sub(table.loc["<none>"], axis=1)
        summary = pd.DataFrame({
            "mean_gain": gain.mean(axis=1),
            "folds_improved": gain.gt(0).sum(axis=1),
        }).sort_values("mean_gain", ascending=False)
        history.append({
            "round": round_number,
            "current_cv_f1": float(table.loc["<none>"].mean()),
            "summary": summary,
        })
        if verbose:
            print(f"Round {round_number}: current CV F1 = {table.loc['<none>'].mean():.4f}")
            print(summary.round(4).to_string())
        eligible = summary[
            (summary["mean_gain"] >= cfg["min_gain"])
            & (summary["folds_improved"] >= cfg["min_folds_improved"])
        ]
        if eligible.empty:
            break
        best = eligible.index[0]
        removed.append(best)
        active.remove(best)
        if verbose:
            print(f"-> drop group {best!r}\n")
    final = [c for c in keep if feature_group(c) in active]
    return final, removed, history


# ------------------------------------------------------------------ public API
def fit_feature_selection(X_train, y_train, config=None, verbose=True):
    """Learn which columns to keep, from training rows only."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if not X_train.index.is_unique or not X_train.index.equals(y_train.index):
        raise ValueError("Training features and labels must have the same ordered crash IDs.")
    keep, filtered = _redundancy_filter(X_train, list(cfg["prefer"]))
    if verbose:
        print(f"Filter: {X_train.shape[1]} -> {len(keep)} columns "
              f"({len(filtered['all_missing'])} all-missing, {len(filtered['constant'])} constant, "
              f"{len(filtered['duplicate_of'])} duplicates)")
    removed_groups, history = [], []
    if cfg["run_group_ablation"]:
        keep, removed_groups, history = _group_ablation(X_train, y_train, keep, cfg, verbose)
    return {
        "input_columns": X_train.columns.tolist(),
        "keep": keep,
        "removed_groups": removed_groups,
        "history": history,
        "config": cfg,
        **filtered,
    }


def apply_feature_selection(X, state):
    """Keep the learned columns, in training order. Index and row order are unchanged."""
    if X.columns.tolist() != state["input_columns"]:
        raise ValueError("Columns differ from the training columns the selection was fit on.")
    return X[state["keep"]].copy()


def selection_report(state):
    """One row per input column: kept or why it was dropped."""
    reason = {}
    for c in state["all_missing"]:
        reason[c] = "all missing"
    for c in state["constant"]:
        reason[c] = "constant"
    for c, kept in state["duplicate_of"].items():
        reason[c] = f"duplicate of {kept}"
    kept = set(state["keep"])
    for c in state["input_columns"]:
        if c not in reason and c not in kept:
            reason[c] = f"group {feature_group(c)} removed by CV"
    return pd.DataFrame([
        {"column": c, "group": feature_group(c), "kept": c in kept, "reason": reason.get(c, "")}
        for c in state["input_columns"]
    ])
