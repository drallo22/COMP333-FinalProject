# Cleaning - ChatGPT

Source/application (actual): OpenAI Codex  
Model/version (actual): GPT‑6  
Date: 2026-12-04

## Prompt 1

I’m doing the data cleaning stage of our COMP 333 NYC Collision Severity Prediction project. Below is a data-quality audit of the training split from our integrated dataset.\
\
Propose a cleaning approach and provide runnable pandas code. For each rule, identify the column and audit finding it addresses, explain why the change is justified, and show how I can verify it with before-and-after counts or examples. If the audit only suggests a possible issue, explain what evidence would justify changing the data.\
\
Distinguish missing roadway or weather data caused by an unmatched record from missing attributes within a matched record. Treat different crash IDs with identical recorded values as separate crashes unless there is evidence they are duplicates.\
\
Use two functions: fit_cleaning(X_train) to learn any rules from training data, and apply_cleaning(X, rules) to apply those same rules to another split. Return a cleaned copy with the same crash IDs and row order. Keep the target, split assignments, shared classifier, and threshold fixed. Focus on cleaning.\
\
Return your proposed rules, code, and verification checks in chat. Keep the repository files as they are.\
\
Training-data audit:\
\
\### *Factual audit summary for both LLMs*\
\
Scope: original \*\***59,891 training crashes**\*\*, \*\***417 eligible predictors**\*\*; fixed split and labels unchanged. The tables above give every predictor's missingness, example IDs/nonmissing values, all blank-string counts, all candidate variant groups with individual spelling counts, coordinate screens and duplicate examples. No cleaning or model refitting was performed; no validation/test profiling or evaluation was added. The prior actual baseline remains \*\***0.585973463308963**\*\*, versus reference \*\***0.5858458205452247**\*\*.\
\
\- \*\***Confirmed missingness:**\*\* 408 predictors contain nulls; 113 are entirely null (108 weather, 5 roadway). Examples of entirely null fields are \`road_County_Road_Number\`, \`road_Indigenous_Territory\` and \`weather_sky_cover_layer_1\`. Original-field gaps include \`borough\` 4,945; \`zip_code\` 11,851; \`on_street_name\` 18,459; \`off_street_name\` 41,432; \`cross_street_name\` 24,338; vehicle slots 1–5: 1,037 / 20,413 / 55,293 / 58,711 / 59,565. Optional fields and unused later vehicle slots need interpretation before treating absence as an error.\
\- \*\***Confirmed join outcomes:**\*\* 9,672 roadway-unmatched crashes: 4,513 no strong street-name match; 2,679 close same-name segments with different attributes; 1,878 unusable coordinates; 543 no road within 50 m; 59 competing fuzzy names. Weather-unmatched: 2,007 = 1,878 without assigned station + 8 ambiguous fall-hour timestamps + 121 without a report in the backward 90-minute window.\
\- Missing values also occur \*\***inside matched records**\*\*:\
\
\| Predictor | Missing on unmatched rows | Missing on matched rows | Total missing |\
\|---|---:|---:|---:|\
\| \`road_Posted_Speed_Limit_MPH\` | 9,672 | 17,760 | 27,432 |\
\| \`road_AADT_Last_Actual\` | 9,672 | 15,253 | 24,925 |\
\| \`weather_temperature\` | 2,007 | 1 | 2,008 |\
\| \`weather_wind_speed\` | 2,007 | 3,068 | 5,075 |\
\| \`weather_relative_humidity\` | 2,007 | 1 | 2,008 |\
\| \`weather_visibility\` | 2,007 | 236 | 2,243 |\
\| \`weather_precipitation\` | 2,007 | 26,662 | 28,669 |\
\
These absences are confirmed; source reporting/non-applicability and appropriate handling still need investigation. Missing precipitation has not been interpreted as zero.\
\
\- \*\***Confirmed blanks/formatting:**\*\* \`road_Route_Suffix\` has 4 empty strings; no whitespace-only strings were found. Ten columns have formatting changes under an audit-only whitespace/Unicode normalization, including \`off_street_name\` (4,997 rows), \`road_Route_Display_Value\` (5,666) and \`road_Direction_Code\` (50,219: '0 ' 47,350; '1 ' 2,105; '2 ' 764). Structured \`location\` and weather remarks also contain formatting; that alone is not evidence of an error.\
\- \*\***Candidate categories:**\*\* 718 case/spacing groups across 8 columns. Example \`on_street_name\`: 'BROADWAY' 450, 'Broadway' 3, 'broadway' 1. Example \`vehicle_type_code1\`: 'Van' 367, 'van' 4. \`vehicle_type_code1\` also has 'Pick-up Truck' 1,542 and 'PK' 162; abbreviation equivalence is unconfirmed. Formatting differences are observed; semantic merges need investigation.\
\- \*\***Confirmed coordinate issue:**\*\* \`latitude\`/\`longitude\` are (0,0) for 1,332 crashes; both missing for 546, giving 1,878 unusable crash locations. Zero nonmissing values fall outside global coordinate ranges; none of the usable points fall outside the broad NYC screening box. The box is a heuristic, not an official boundary test.\
\- \*\***Duplicates:**\*\* 0 duplicate or missing training crash IDs. Different IDs share all 417 eligible predictors in 20 pairs (40 rows); comparing only 15 original predictors yields the same counts. A stronger check across all original recorded fields except ID finds 12 pairs (24 rows). These are confirmed identical values, \*\***not confirmed duplicate crash events**\*\*; source-level investigation is required before deduplication.

## Response 1

Clean the confirmed representation problems, keep every crash row, and use the original join outcomes to explain missing roadway and weather values. The code below preserves the predictor columns and their order so it can sit in front of the existing preprocessing and shared classifier. It leaves the target, split assignments, classifier, and threshold untouched.

## Proposed rules

| Column or scope | Audit finding and cleaning decision | Verification or evidence needed |
|---|---|---|
| `road_Route_Suffix` | Convert the 4 literal empty strings to missing values. An empty suffix contains no recorded text. A missing suffix can still mean that a suffix does not apply. | Training empty strings should go from 4 to 0, and the null count should rise by 4. |
| `off_street_name`, `road_Route_Display_Value`, `road_Direction_Code` | Trim leading and trailing whitespace. For `road_Direction_Code`, this converts `'0 '`, `'1 '`, and `'2 '` to `'0'`, `'1'`, and `'2'`. Preserve internal whitespace and Unicode characters. | Print changed-row counts and sample before-and-after values. The 50,219 padded direction codes should change. For the other two fields, compare the observed counts with the audit’s broader normalization counts of 4,997 and 5,666, respectively. |
| `on_street_name`, `vehicle_type_code1` | Collapse the explicit case-only variants of `BROADWAY` and `Van`. Trim outer whitespace in `on_street_name` and in vehicle slots 1–5. Leave `PK` and `Pick-up Truck` as separate categories. | The cited Broadway spellings account for 454 rows and the two Van spellings for 371, before any additional outer-space variants are counted. For other candidate groups, review the actual spellings and counts. A source codebook or a validated crosswalk would justify merging abbreviations such as `PK`. |
| `latitude`, `longitude` | Set both fields to missing for the exact `(0, 0)` pair. That pair represents an unusable location for this NYC dataset. Keep the existing missing pairs and retain all crash rows. | Training should go from 1,332 zero pairs to 0 and from 546 both-missing pairs to 1,878. Investigate any future out-of-range values or apparent NYC outliers against the source coordinates and an authoritative boundary before deciding how to handle them. |
| Roadway and weather predictors | Preserve missing values and audit them using the **actual match outcome** for each join. For example, the 27,432 missing speed limits include 9,672 unmatched crashes and 17,760 crashes with a matched roadway record. | Reproduce the seven audited missingness breakdowns. For matched records, a source definition or raw report is needed to distinguish an unreported attribute from one that does not apply. In particular, keep missing precipitation as missing unless the source explicitly establishes zero for those records. |
| 113 all-null training predictors, original-field gaps, structured `location`, and weather remarks | Record the train-all-null columns for investigation and keep them in the existing feature schema. Keep missing borough, ZIP, street fields, and vehicle slots as recorded. Preserve structured `location` and weather remarks. | Confirm 113 all-null training columns. Source schema definitions could establish which fields are optional or unused. A verified parser and agreement with the original crash coordinates would justify a coordinated edit to `location`. |
| Crash IDs and identical predictor rows | Retain all crashes. The 20 pairs with identical predictors and the 12 pairs with identical original recorded fields have distinct IDs. | Verify exact ID and row-order equality. A source correction, explicit duplicate linkage, or incident-level records tying both IDs to the same crash would justify deduplication. |

## Runnable pandas code

`X_train` and other splits should contain the eligible predictors. Keep crash IDs in the index or in an unchanged column. Pass authoritative roadway and weather match flags separately to the verification code. Their names weren’t supplied in the audit, so the example uses explicit placeholders for the two Series. `True` means the join found a record, even if some of its attributes are null.

```python
import pandas as pd


def fit_cleaning(X_train):
    """Freeze the predictor schema and the approved rules using training only."""
    if not X_train.columns.is_unique:
        raise ValueError("Predictor column names must be unique.")

    trim_candidates = [
        "on_street_name",
        "off_street_name",
        "road_Route_Display_Value",
        "road_Direction_Code",
        *[f"vehicle_type_code{i}" for i in range(1, 6)],
    ]
    approved_spellings = {
        "on_street_name": {"Broadway": "BROADWAY", "broadway": "BROADWAY"},
        "vehicle_type_code1": {"van": "Van"},
    }

    return {
        "columns": X_train.columns.copy(),
        "trim_columns": tuple(c for c in trim_candidates if c in X_train),
        "spelling_maps": {
            c: mapping.copy()
            for c, mapping in approved_spellings.items()
            if c in X_train
        },
        "train_all_null": tuple(X_train.columns[X_train.isna().all()]),
    }


def apply_cleaning(X, rules):
    """Apply frozen rules while preserving rows, index, and feature order."""
    if not X.columns.equals(rules["columns"]):
        raise ValueError("Expected the same columns in the same order as training.")

    cleaned = X.copy()

    # Edit only string cells and preserve existing missing values.
    for column in rules["trim_columns"]:
        values = cleaned[column]
        edited = values.map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        if column in rules["spelling_maps"]:
            edited = edited.replace(rules["spelling_maps"][column])
        cleaned[column] = edited.astype(values.dtype)

    if "road_Route_Suffix" in cleaned:
        suffix = cleaned["road_Route_Suffix"]
        empty = suffix.eq("").fillna(False)
        cleaned["road_Route_Suffix"] = suffix.mask(empty)

    if {"latitude", "longitude"}.issubset(cleaned.columns):
        # Numeric parsing is used only to identify zero pairs, including "0".
        coordinates = cleaned[["latitude", "longitude"]]
        zero_pair = coordinates.apply(pd.to_numeric, errors="coerce").eq(0).all(axis=1)
        cleaned.loc[zero_pair, ["latitude", "longitude"]] = float("nan")

    return cleaned
```

The two spelling maps are explicit choices from the audit. The code does not learn category equivalences from frequencies, compute imputation values, or recalculate rules on validation or test data. No value to impute is established by this audit.

## Verification on the original training split

Use the join flags from the integration—for example, a selected roadway segment or a selected weather report, or a join status that explicitly records success. An assigned weather station alone does not establish a weather match. If the integration output has no match flags, recover the outcomes from the join logs or selected record keys before producing this breakdown. An all-null block of predictors cannot establish the outcome.

```python
rules = fit_cleaning(X_train)
train_clean = apply_cleaning(X_train, rules)

assert len(train_clean) == len(X_train) == 59_891
pd.testing.assert_index_equal(train_clean.index, X_train.index, exact=True)
pd.testing.assert_index_equal(train_clean.columns, X_train.columns, exact=True)

# If crash IDs are a column, set this to its actual name.
# Otherwise this check assumes the index contains the crash IDs.
crash_id_col = None
if crash_id_col is None:
    crash_ids = X_train.index
    assert crash_ids.is_unique and not crash_ids.hasnans
else:
    crash_ids = X_train[crash_id_col]
    assert crash_ids.is_unique and crash_ids.notna().all()
    pd.testing.assert_series_equal(train_clean[crash_id_col], crash_ids)

assert len(rules["train_all_null"]) == 113

suffix_before = X_train["road_Route_Suffix"]
suffix_after = train_clean["road_Route_Suffix"]
assert suffix_before.eq("").sum() == 4
assert suffix_after.eq("").sum() == 0
assert suffix_after.isna().sum() - suffix_before.isna().sum() == 4

for label, frame in [("before", X_train), ("after", train_clean)]:
    coords = frame[["latitude", "longitude"]]
    zero_pairs = int(coords.apply(pd.to_numeric, errors="coerce").eq(0).all(axis=1).sum())
    missing_pairs = int(coords.isna().all(axis=1).sum())
    print(label, {"zero_pairs": zero_pairs, "both_missing": missing_pairs})
    assert (zero_pairs, missing_pairs) == (
        (1332, 546) if label == "before" else (0, 1878)
    )

for column in rules["trim_columns"]:
    before = X_train[column].astype("string")
    after = train_clean[column].astype("string")
    changed = before.ne(after).fillna(False)
    print(column, "changed rows", int(changed.sum()))
    # repr makes trailing spaces visible.
    print(pd.DataFrame({
        "before": before[changed].map(repr),
        "after": after[changed].map(repr),
    }).head(3))

# Exclude an ID column if IDs are stored as a feature-table column.
predictors = X_train.drop(columns=[crash_id_col]) if crash_id_col else X_train
identical_before = predictors.duplicated(keep=False)
assert identical_before.sum() == 40
# Every member of the original identical-value pairs still has its crash row.
pd.testing.assert_index_equal(
    train_clean.index[identical_before], X_train.index[identical_before], exact=True
)
```

Run this second check once the two Boolean Series are available in the same row order and with the same index as `X_train`. `duplicated(keep=False)` above counts members of identical-value groups, which is why the expected count is 40 rows rather than 20 pairs.

```python
# Bind these two Series from your existing integration output:
# train_road_matched
# train_weather_matched

for matched, expected_unmatched in [
    (train_road_matched, 9672),
    (train_weather_matched, 2007),
]:
    pd.testing.assert_index_equal(matched.index, X_train.index, exact=True)
    assert pd.api.types.is_bool_dtype(matched.dtype) and matched.notna().all()
    assert int((~matched).sum()) == expected_unmatched

expected = {
    "road_Posted_Speed_Limit_MPH": (9672, 17760),
    "road_AADT_Last_Actual": (9672, 15253),
    "weather_temperature": (2007, 1),
    "weather_wind_speed": (2007, 3068),
    "weather_relative_humidity": (2007, 1),
    "weather_visibility": (2007, 236),
    "weather_precipitation": (2007, 26662),
}

records = []
for column, expected_counts in expected.items():
    matched = (
        train_road_matched if column.startswith("road_") else train_weather_matched
    )
    for stage, frame in [("before", X_train), ("after", train_clean)]:
        missing = frame[column].isna()
        unmatched_missing = int((missing & ~matched).sum())
        matched_missing = int((missing & matched).sum())
        assert (unmatched_missing, matched_missing) == expected_counts

        records.append({
            "column": column,
            "stage": stage,
            "unmatched_missing": unmatched_missing,
            "matched_missing": matched_missing,
            "total_missing": unmatched_missing + matched_missing,
        })

print(pd.DataFrame(records).to_string(index=False))
```

Apply the same fitted rules with `apply_cleaning(X_val, rules)` and `apply_cleaning(X_test, rules)`. The assertions above are expectations from the supplied training audit. They have not been run against your data.


## Promtp 2

Revise your cleaning code for the actual notebook. crash_id is the DataFrame index. The vehicle columns are vehicle_type_code1, vehicle_type_code2, vehicle_type_code_3, vehicle_type_code_4, and vehicle_type_code_5. Use the existing audit_road_matched and audit_weather_matched Series for verification.

Explain whether mapping only the Broadway and Van examples is a deliberate limited experiment. If you propose extending those mappings, explain how you would verify the extra merges. Show before-and-after counts and examples, confirm the same rows and columns are preserved, and explain why replacing (0, 0) with missing values may leave the model input unchanged under the shared zero imputer. Return revised code and checks in chat.

## Response 2

Yes. Mapping the Broadway and Van spellings is a **deliberately limited experiment**. The audit gives concrete case-only examples for those two values. The code keeps those mappings explicit, applies the same mappings to every split, and leaves the other candidate groups available for review. In particular, `PK` and `Pick-up Truck` remain separate.

The revised code uses `crash_id` as the index, uses the notebook’s exact vehicle column names, and reads `audit_road_matched` and `audit_weather_matched` for verification. It preserves every crash ID, row position, and predictor column. The target, split assignments, shared classifier, and threshold stay fixed.

## Cleaning functions

```python
import pandas as pd


def fit_cleaning(X_train):
    """Freeze the training schema and the explicitly approved cleaning rules."""
    if X_train.index.name != "crash_id" or not X_train.index.is_unique:
        raise ValueError("Expected a unique crash_id index.")
    if X_train.index.hasnans or not X_train.columns.is_unique:
        raise ValueError("Expected nonmissing crash IDs and unique column names.")

    return {
        "columns": X_train.columns.copy(),
        "trim_columns": (
            "on_street_name",
            "off_street_name",
            "road_Route_Display_Value",
            "road_Direction_Code",
            "vehicle_type_code1",
            "vehicle_type_code2",
            "vehicle_type_code_3",
            "vehicle_type_code_4",
            "vehicle_type_code_5",
        ),
        "case_maps": {
            "on_street_name": {"Broadway": "BROADWAY", "broadway": "BROADWAY"},
            "vehicle_type_code1": {"van": "Van"},
        },
        "train_all_null": tuple(X_train.columns[X_train.isna().all()]),
    }


def apply_cleaning(X, rules):
    """Return a cleaned copy with the same crash IDs and predictor columns."""
    if X.index.name != "crash_id" or not X.index.is_unique or X.index.hasnans:
        raise ValueError("Expected a unique, nonmissing crash_id index.")
    if not X.columns.equals(rules["columns"]):
        raise ValueError("Expected the training predictor columns in training order.")

    cleaned = X.copy()

    for column in rules["trim_columns"]:
        original = cleaned[column]
        case_map = rules["case_maps"].get(column, {})

        # Work with cell values so multiple categories can map to the same value.
        values = original.astype(object).map(
            lambda value: case_map.get(value.strip(), value.strip())
            if isinstance(value, str)
            else value
        )
        if isinstance(original.dtype, pd.CategoricalDtype):
            # Infer categories from the cleaned values so new labels are retained.
            cleaned[column] = values.astype("category")
        else:
            cleaned[column] = values.astype(original.dtype)

    suffix = cleaned["road_Route_Suffix"]
    cleaned["road_Route_Suffix"] = suffix.mask(suffix.eq("").fillna(False))

    coordinate_columns = ["latitude", "longitude"]
    numeric_coordinates = cleaned[coordinate_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    zero_pair = numeric_coordinates.eq(0).fillna(False).all(axis=1)
    cleaned.loc[zero_pair, coordinate_columns] = float("nan")

    return cleaned
```

The trimming rule removes only outer whitespace in the listed text fields. `road_Route_Suffix` converts only literal empty strings to missing. The coordinate rule requires **both** coordinates to be zero. Missing roadway and weather attributes are kept as recorded, including missing precipitation. The 113 train-all-null predictors stay in the feature schema.

## Training verification

This cell prints counts and representative crash IDs. It uses `repr` for text examples so you can see trailing spaces.

```python
rules = fit_cleaning(X_train)
X_train_clean = apply_cleaning(X_train, rules)

pd.testing.assert_index_equal(X_train_clean.index, X_train.index, exact=True)
pd.testing.assert_index_equal(X_train_clean.columns, X_train.columns, exact=True)
assert X_train_clean.shape == X_train.shape == (59_891, 417)
assert len(rules["train_all_null"]) == 113

identical_predictors = X_train.duplicated(keep=False)
assert identical_predictors.sum() == 40
assert X_train.index[identical_predictors].isin(X_train_clean.index).all()

# Verify that every column outside the cleaning rules has identical values.
edited_columns = [
    *rules["trim_columns"], "road_Route_Suffix", "latitude", "longitude"
]
pd.testing.assert_frame_equal(
    X_train_clean.drop(columns=edited_columns),
    X_train.drop(columns=edited_columns),
)

before_suffix = X_train["road_Route_Suffix"]
after_suffix = X_train_clean["road_Route_Suffix"]
suffix_counts = pd.DataFrame({
    "before": {
        "empty strings": int(before_suffix.eq("").sum()),
        "missing": int(before_suffix.isna().sum()),
    },
    "after": {
        "empty strings": int(after_suffix.eq("").sum()),
        "missing": int(after_suffix.isna().sum()),
    },
})
assert suffix_counts.loc["empty strings"].tolist() == [4, 0]
assert suffix_counts.loc["missing", "after"] - suffix_counts.loc["missing", "before"] == 4
print(suffix_counts.to_string())

counts = []
examples = []
for column in rules["trim_columns"]:
    before = X_train[column].astype("string")
    after = X_train_clean[column].astype("string")
    changed = before.ne(after).fillna(False)

    counts.append({
        "column": column,
        "rows changed": int(changed.sum()),
        "missing before": int(before.isna().sum()),
        "missing after": int(after.isna().sum()),
    })
    examples.append(pd.DataFrame({
        "column": column,
        "before": before[changed].head(3).map(repr),
        "after": after[changed].head(3).map(repr),
    }))

text_counts = pd.DataFrame(counts).set_index("column")
assert text_counts.loc["road_Direction_Code", "rows changed"] == 50_219
print(text_counts.to_string())
print(pd.concat(examples).to_string())

# Show the exact spelling counts, including the two unmerged truck labels.
for column, spellings in {
    "on_street_name": ["BROADWAY", "Broadway", "broadway"],
    "vehicle_type_code1": ["Van", "van", "Pick-up Truck", "PK"],
}.items():
    spelling_counts = pd.DataFrame({
        "before": X_train[column].value_counts().reindex(spellings, fill_value=0),
        "after": X_train_clean[column].value_counts().reindex(spellings, fill_value=0),
    })
    print(column)
    print(spelling_counts.to_string())

coordinate_columns = ["latitude", "longitude"]
coords_before = X_train[coordinate_columns]
coords_after = X_train_clean[coordinate_columns]
zero_before = (
    coords_before.apply(pd.to_numeric, errors="coerce")
    .eq(0).fillna(False).all(axis=1)
)
zero_after = (
    coords_after.apply(pd.to_numeric, errors="coerce")
    .eq(0).fillna(False).all(axis=1)
)
coordinate_counts = pd.DataFrame({
    "before": [zero_before.sum(), coords_before.isna().all(axis=1).sum()],
    "after": [zero_after.sum(), coords_after.isna().all(axis=1).sum()],
}, index=["zero pair", "both missing"])

assert coordinate_counts["before"].tolist() == [1332, 546]
assert coordinate_counts["after"].tolist() == [0, 1878]
print(coordinate_counts.to_string())

example_ids = X_train.index[zero_before][:3]
print(pd.concat(
    {"before": coords_before.loc[example_ids], "after": coords_after.loc[example_ids]},
    axis=1,
).to_string())
```

The cited Broadway spellings contribute **454** rows to `BROADWAY` after cleaning, and the cited Van spellings contribute **371** rows to `Van`. The final totals can be higher if trimming exposes additional outer-space variants. The text counts for `off_street_name` and `road_Route_Display_Value` can differ from the audit because this code applies outer trimming and the audit also considered Unicode normalization.

### Matched versus unmatched missingness

The existing flags are aligned by `crash_id`. A crash with a matched weather report and missing precipitation counts under **matched missing**, even if the report never recorded precipitation. A crash without a matched report counts under **unmatched missing**.

```python
join_flags = {}
for source, audit_flag, unmatched_count in [
    ("road", audit_road_matched, 9672),
    ("weather", audit_weather_matched, 2007),
]:
    assert audit_flag.index.is_unique
    matched = audit_flag.reindex(X_train.index)
    assert matched.notna().all(), f"Missing {source} join status for a training crash"
    assert matched.isin([True, False]).all()
    matched = matched.astype(bool)
    assert int((~matched).sum()) == unmatched_count
    join_flags[source] = matched

expected_missing = {
    "road_Posted_Speed_Limit_MPH": (9672, 17760),
    "road_AADT_Last_Actual": (9672, 15253),
    "weather_temperature": (2007, 1),
    "weather_wind_speed": (2007, 3068),
    "weather_relative_humidity": (2007, 1),
    "weather_visibility": (2007, 236),
    "weather_precipitation": (2007, 26662),
}

records = []
for column, expected in expected_missing.items():
    matched = join_flags[column.split("_", 1)[0]]
    for stage, frame in [("before", X_train), ("after", X_train_clean)]:
        missing = frame[column].isna()
        unmatched_missing = int((missing & ~matched).sum())
        matched_missing = int((missing & matched).sum())
        assert (unmatched_missing, matched_missing) == expected
        records.append({
            "column": column,
            "stage": stage,
            "unmatched missing": unmatched_missing,
            "matched missing": matched_missing,
        })

print(pd.DataFrame(records).set_index(["column", "stage"]).to_string())

# Apply the same rules to the notebook's other splits.
X_val_clean = apply_cleaning(X_val, rules)
X_test_clean = apply_cleaning(X_test, rules)

for original, cleaned in [(X_val, X_val_clean), (X_test, X_test_clean)]:
    pd.testing.assert_index_equal(cleaned.index, original.index, exact=True)
    pd.testing.assert_index_equal(cleaned.columns, original.columns, exact=True)
```

### Extending the spelling mappings

Review the candidate groups on training data, one column at a time. Use case-folding and whitespace normalization to **find candidates**, then use the raw spellings, counts, and sample crash IDs to approve each merge. For street names, check available borough, ZIP, or roadway context if the equivalence is unclear. For vehicle abbreviations such as `PK`, require a source codebook or validated crosswalk. For each approved group, verify that the canonical count after cleaning equals the group’s total before cleaning, the retired spellings disappear, the missing count stays fixed, and the changed crash IDs are exactly the expected ones. Freeze the approved per-column mappings before applying them to other splits.

### Effect of the shared zero imputer

If the shared imputer fills missing coordinates with zero, the original `(0, 0)` and the cleaned `(NaN, NaN)` both reach the classifier as `(0, 0)`. The cleaning still fixes the coordinate representation in the DataFrame. It can leave the model’s coordinate input identical when preprocessing has no missingness indicator or other step that reads nulls before they are filled.

```python
before_zero_fill = coords_before.apply(pd.to_numeric, errors="raise").fillna(0)
after_zero_fill = coords_after.apply(pd.to_numeric, errors="raise").fillna(0)
pd.testing.assert_frame_equal(before_zero_fill, after_zero_fill, check_dtype=False)
```

That last check isolates the coordinate values after zero filling. To verify the actual model inputs, compare the outputs of the notebook’s existing fitted preprocessing with `transform` on both versions. The audit counts above are expected results, pending execution in the notebook.

