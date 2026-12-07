# Cleaning - Claude

Source/application (actual): Claude  
Model/version (actual): Claude Sonnet 5.5  
Date: 2026-12-04  

## Prompt 1

I’m doing the data cleaning stage of our COMP 333 NYC Collision Severity Prediction project. Below is a data-quality audit of the training split from our integrated dataset.

Propose a cleaning approach and provide runnable pandas code. For each rule, identify the column and audit finding it addresses, explain why the change is justified, and show how I can verify it with before-and-after counts or examples. If the audit only suggests a possible issue, explain what evidence would justify changing the data.

Distinguish missing roadway or weather data caused by an unmatched record from missing attributes within a matched record. Treat different crash IDs with identical recorded values as separate crashes unless there is evidence they are duplicates.

Use two functions: fit_cleaning(X_train) to learn any rules from training data, and apply_cleaning(X, rules) to apply those same rules to another split. Return a cleaned copy with the same crash IDs and row order. Keep the target, split assignments, shared classifier, and threshold fixed. Focus on cleaning.

Return your proposed rules, code, and verification checks in chat. Keep the repository files as they are.

Training-data audit:

### Factual audit summary for both LLMs

Scope: original **59,891 training crashes**, **417 eligible predictors**; fixed split and labels unchanged. The tables above give every predictor's missingness, example IDs/nonmissing values, all blank-string counts, all candidate variant groups with individual spelling counts, coordinate screens and duplicate examples. No cleaning or model refitting was performed; no validation/test profiling or evaluation was added. The prior actual baseline remains **0.585973463308963**, versus reference **0.5858458205452247**.

- **Confirmed missingness:** 408 predictors contain nulls; 113 are entirely null (108 weather, 5 roadway). Examples of entirely null fields are `road_County_Road_Number`, `road_Indigenous_Territory` and `weather_sky_cover_layer_1`. Original-field gaps include `borough` 4,945; `zip_code` 11,851; `on_street_name` 18,459; `off_street_name` 41,432; `cross_street_name` 24,338; vehicle slots 1–5: 1,037 / 20,413 / 55,293 / 58,711 / 59,565. Optional fields and unused later vehicle slots need interpretation before treating absence as an error.
- **Confirmed join outcomes:** 9,672 roadway-unmatched crashes: 4,513 no strong street-name match; 2,679 close same-name segments with different attributes; 1,878 unusable coordinates; 543 no road within 50 m; 59 competing fuzzy names. Weather-unmatched: 2,007 = 1,878 without assigned station + 8 ambiguous fall-hour timestamps + 121 without a report in the backward 90-minute window.
- Missing values also occur **inside matched records**:

| Predictor | Missing on unmatched rows | Missing on matched rows | Total missing |
|---|---:|---:|---:|
| `road_Posted_Speed_Limit_MPH` | 9,672 | 17,760 | 27,432 |
| `road_AADT_Last_Actual` | 9,672 | 15,253 | 24,925 |
| `weather_temperature` | 2,007 | 1 | 2,008 |
| `weather_wind_speed` | 2,007 | 3,068 | 5,075 |
| `weather_relative_humidity` | 2,007 | 1 | 2,008 |
| `weather_visibility` | 2,007 | 236 | 2,243 |
| `weather_precipitation` | 2,007 | 26,662 | 28,669 |

These absences are confirmed; source reporting/non-applicability and appropriate handling still need investigation. Missing precipitation has not been interpreted as zero.

- **Confirmed blanks/formatting:** `road_Route_Suffix` has 4 empty strings; no whitespace-only strings were found. Ten columns have formatting changes under an audit-only whitespace/Unicode normalization, including `off_street_name` (4,997 rows), `road_Route_Display_Value` (5,666) and `road_Direction_Code` (50,219: '0 ' 47,350; '1 ' 2,105; '2 ' 764). Structured `location` and weather remarks also contain formatting; that alone is not evidence of an error.
- **Candidate categories:** 718 case/spacing groups across 8 columns. Example `on_street_name`: 'BROADWAY' 450, 'Broadway' 3, 'broadway' 1. Example `vehicle_type_code1`: 'Van' 367, 'van' 4. `vehicle_type_code1` also has 'Pick-up Truck' 1,542 and 'PK' 162; abbreviation equivalence is unconfirmed. Formatting differences are observed; semantic merges need investigation.
- **Confirmed coordinate issue:** `latitude`/`longitude` are (0,0) for 1,332 crashes; both missing for 546, giving 1,878 unusable crash locations. Zero nonmissing values fall outside global coordinate ranges; none of the usable points fall outside the broad NYC screening box. The box is a heuristic, not an official boundary test.
- **Duplicates:** 0 duplicate or missing training crash IDs. Different IDs share all 417 eligible predictors in 20 pairs (40 rows); comparing only 15 original predictors yields the same counts. A stronger check across all original recorded fields except ID finds 12 pairs (24 rows). These are confirmed identical values, **not confirmed duplicate crash events**; source-level investigation is required before deduplication.

## Response 1

# Cleaning proposal: NYC Collision Severity (COMP 333)

I haven't run any of this against your data. The code was written to run as-is, and the `_demo()` at the bottom exercises every rule on a toy frame. Column names I had to guess are in the settings block at the top; please check them against your repo.

## Rules

| # | Column(s) | Audit finding | Action | Why it is justified | How to verify |
|---|---|---|---|---|---|
| R1 | All text columns; `road_Route_Suffix` | 4 empty strings, no whitespace-only | Blank string → `NaN` | `""` is a second spelling of "missing". Imputers and one-hot encoders treat it as a real category otherwise. Check how many true `NaN` values the column already has. If `NaN` already means "no suffix", the merge is safe. | Blank count 4 → 0; null count +4 |
| R2 | 10 columns, including `off_street_name` (4,997), `road_Route_Display_Value` (5,666), `road_Direction_Code` (50,219) | Whitespace/Unicode formatting differences | NFKC, strip invisible characters, collapse whitespace, trim. Skipped for `location` and weather remarks. | Pure formatting. `'0 '`, `'1 '`, `'2 '` become `'0'`, `'1'`, `'2'`, which stays a string and stays consistent. The audit says structured `location` and remarks are not evidence of an error, so I leave them alone. | Changed-cell counts per column; before/after `value_counts` of `road_Direction_Code` |
| R3 | 8 columns, 718 case/spacing groups (`on_street_name`, `vehicle_type_code1`, …) | `'BROADWAY'` 450 / `'Broadway'` 3 / `'broadway'` 1; `'Van'` 367 / `'van'` 4 | Map each casefolded key to its most frequent training spelling. Merge only if that spelling holds at least 60% of the group (`MIN_DOMINANCE`). Spellings unseen in train are left alone. | Case-only variants of one key are the same label. Near-even splits could mean case carries meaning in a coded field, so those are reported and not merged. The mapping is learned on train only. | Group counts before/after; spellings remaining after merge = 0; `'PK'` and `'Pick-up Truck'` counts unchanged |
| R4 | `latitude`, `longitude` | (0,0) for 1,332 crashes | Set both to `NaN` where lat = 0 and lon = 0 (also out-of-range values, of which there are 0) | (0,0) is outside NYC and is a placeholder. The roadway and weather joins already treated these as unusable, so this makes the data match what the joins did. A single zero is not touched because the audit doesn't show that pattern. | Zero pairs 1,332 → 0; missing coords 546 → 1,878; every other coordinate unchanged |
| R5 | `road_*` and `weather_*` | Missing from unmatched records vs. inside matched records | Leave values as `NaN`. Add flags `clean_road_unmatched`, `clean_weather_unmatched`, `clean_coord_unusable`. | An unmatched row is one where every non-empty column of that group is null. Missing inside a matched row means `NaN` with flag = 0. The two have different causes, so the model shouldn't see them as one thing. | Flag totals vs. audit (9,672 / 2,007 / 1,878); reproduce the matched-missing table (17,760, 15,253, 1, 3,068, 1, 236, 26,662) |
| R6 | `borough` (4,945 missing) from `zip_code` | Possible recoverable gaps | Off by default. Fill only from a ZIP→borough map learned on train. | Needs evidence first (see below). | Purity table, count of rows that would be filled |

**R5 assumption.** The flag logic assumes join-key columns such as a station ID are not part of the `weather_` group. If one exists and is non-null on unmatched rows, add it to `JOIN_KEY_COLS`. The 9,672 and 2,007 totals are your independent check that the definition matches the join.

The 1,878 unusable coordinates should sit inside both unmatched groups, and `verify_cleaning` asserts that.

**Not changed, and what evidence would change it:**

- **Entirely null columns (113).** Dropping them is feature selection, and it would change the classifier's input schema. They are reported, and I'd drop them only if you want to change the feature set.
- **`weather_precipitation` and other matched-missing values.** Zero-filling needs evidence that missing means "no precipitation". That evidence would be source documentation showing the station omits the field when there is none. It would also be a station-level pattern where missing rows have clear present-weather and nonzero-precipitation rows come from the same stations. Without that, missing stays missing, and the flag separates it from unmatched.
- **Speed limit, AADT, wind, visibility.** There is no basis for a deterministic fill. Statistical imputation belongs in the modeling pipeline, not in cleaning.
- **Vehicle slots 2–5.** Absence means no vehicle in that slot, so I don't fill them. Slot 1 (1,037 missing) is ambiguous, and I'd need the data dictionary to say whether it is an error.
- **Street names and ZIP.** These are optional fields, so absence is not an error.
- **`'PK'` vs `'Pick-up Truck'`.** I won't merge them without a data dictionary entry, or evidence from co-occurrence, matching make/model text, or similar severity profiles.
- **Duplicates.** No rows are removed, which also keeps IDs and row order fixed. I would only treat a pair as a duplicate with evidence such as a source system key or note, adjacent IDs, or an exact timestamp, location, and vehicle match. I'd also compare against how often such matches occur by chance. `dup_rows()` in `verify_cleaning` reports the count only.
- **Borough from ZIP (R6).** Turn it on only if the purity table shows each ZIP maps to one borough (≥ 99.9% with enough rows) and the number of rows it would fill is meaningful.

## Code

```python
import copy, re, unicodedata
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

# ---------- project settings: edit to match the repo ----------
ID_COL = "collision_id"
PROTECTED = {ID_COL}              # add target / split columns here if they live inside X
LAT, LON = "latitude", "longitude"
ZIP_COL, BOROUGH_COL = "zip_code", "borough"
ROAD_PREFIX, WEATHER_PREFIX = "road_", "weather_"
JOIN_KEY_COLS = set()             # e.g. {"weather_station_id"}: key columns that may be non-null on unmatched rows
NO_TEXT_NORMALIZE = lambda c: c == "location" or "remark" in c.lower()
ADD_FLAGS = True                  # set False to keep the column schema identical to the input
FILL_BOROUGH_FROM_ZIP = False     # optional rule R6; enable only after checking purity
MIN_DOMINANCE = 0.60

_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")

# ---------- helpers ----------
def _norm(v):
    if not isinstance(v, str):
        return v
    v = _INVISIBLE.sub("", unicodedata.normalize("NFKC", v))
    return re.sub(r"\s+", " ", v).strip()

def _is_blank(v):
    return isinstance(v, str) and v.strip() == ""

def _text_cols(X):
    return [c for c in X.columns if c not in PROTECTED
            and (is_object_dtype(X[c]) or is_string_dtype(X[c]))]

def _zip_key(v):
    if pd.isna(v):
        return np.nan
    v = str(v).strip()
    return v[:-2] if v.endswith(".0") else v

def _variant_map(s):
    counts = s.dropna().astype(str).value_counts()
    df = pd.DataFrame({"spelling": counts.index, "n": counts.values})
    df["key"] = df["spelling"].str.casefold()
    df = df[df.groupby("key")["key"].transform("size") > 1]
    df = df.sort_values(["n", "spelling"], ascending=[False, True])
    maps, report = {}, []
    for key, g in df.groupby("key", sort=False):
        canon = g.iloc[0]["spelling"]
        merged = g.iloc[0]["n"] / g["n"].sum() >= MIN_DOMINANCE
        if merged:
            maps[key] = canon
        report.append({"key": key, "canonical": canon, "merged": merged,
                       "spellings": dict(zip(g["spelling"], g["n"]))})
    return maps, report

def _clean_col(s, c, rules):
    """R1 + R2 + R3 for one text column (stateless except for learned variant maps)."""
    if c in rules["norm_cols"]:
        s = s.map(_norm)                                   # R2
    s = s.mask(s.map(_is_blank).astype(bool))              # R1
    m = rules["variant_maps"].get(c)
    if m:                                                  # R3
        keys = s.map(lambda v: v.casefold() if isinstance(v, str) else np.nan)
        repl = keys.map(m)
        s = s.where(repl.isna(), repl)
    return s

def _all_null_flag(df, cols):
    if not cols:
        return pd.Series(0, index=df.index, dtype="int8")
    return df[cols].isna().all(axis=1).astype("int8")

# ---------- fit / apply ----------
def fit_cleaning(X_train):
    text = _text_cols(X_train)
    rules = {"text_cols": text,
             "norm_cols": [c for c in text if not NO_TEXT_NORMALIZE(c)],
             "variant_maps": {}, "variant_report": {}}
    for c in rules["norm_cols"]:
        s = X_train[c].map(_norm)
        s = s.mask(s.map(_is_blank).astype(bool))
        maps, rep = _variant_map(s)
        if maps: rules["variant_maps"][c] = maps
        if rep:  rules["variant_report"][c] = rep

    def group_cols(prefix):
        return [c for c in X_train.columns if c.startswith(prefix)
                and c not in PROTECTED and c not in JOIN_KEY_COLS
                and X_train[c].notna().any()]
    rules["road_cols"] = group_cols(ROAD_PREFIX)
    rules["weather_cols"] = group_cols(WEATHER_PREFIX)
    rules["all_null_cols"] = [c for c in X_train.columns
                              if c not in PROTECTED and X_train[c].isna().all()]

    rules["zip_to_borough"], rules["zip_borough_table"] = {}, None
    if FILL_BOROUGH_FROM_ZIP and ZIP_COL in X_train and BOROUGH_COL in X_train:
        b = X_train[BOROUGH_COL]
        if BOROUGH_COL in rules["text_cols"]:
            b = _clean_col(b, BOROUGH_COL, rules)
        d = pd.DataFrame({"z": X_train[ZIP_COL].map(_zip_key), "b": b}).dropna()
        g = d.groupby("z")["b"]
        tab = pd.DataFrame({"n": g.size(),
                            "top": g.agg(lambda s: s.value_counts().index[0]),
                            "purity": g.agg(lambda s: s.value_counts(normalize=True).iloc[0])})
        rules["zip_borough_table"] = tab
        rules["zip_to_borough"] = tab.loc[(tab.purity >= 0.999) & (tab.n >= 20), "top"].to_dict()
    return rules

def apply_cleaning(X, rules):
    out = X.copy(deep=True)                                # same index, same row order
    for c in rules["text_cols"]:
        if c in out.columns:
            out[c] = _clean_col(out[c], c, rules)
    if LAT in out.columns and LON in out.columns:          # R4
        la = pd.to_numeric(out[LAT], errors="coerce")
        lo = pd.to_numeric(out[LON], errors="coerce")
        bad = ((la == 0) & (lo == 0)) | (la.abs() > 90) | (lo.abs() > 180)
        out.loc[bad, [LAT, LON]] = np.nan
    if rules["zip_to_borough"] and ZIP_COL in out and BOROUGH_COL in out:   # R6 (optional)
        z = out[ZIP_COL].map(_zip_key)
        fill = out[BOROUGH_COL].isna() & z.isin(list(rules["zip_to_borough"]))
        out.loc[fill, BOROUGH_COL] = z[fill].map(rules["zip_to_borough"])
    if ADD_FLAGS:                                          # R5
        out["clean_road_unmatched"] = _all_null_flag(out, [c for c in rules["road_cols"] if c in out])
        out["clean_weather_unmatched"] = _all_null_flag(out, [c for c in rules["weather_cols"] if c in out])
        if LAT in out and LON in out:
            out["clean_coord_unusable"] = (pd.to_numeric(out[LAT], errors="coerce").isna()
                                           | pd.to_numeric(out[LON], errors="coerce").isna()).astype("int8")
    return out
```

## Verification

Run this on the training split. Pass `expect=AUDIT_TRAIN` to compare against the audit numbers. On validation and test I'd only run the integrity block (the first five assertions), so you don't profile those splits.

```python
AUDIT_TRAIN = {"rows": 59891, "zero_pairs": 1332, "coord_unusable": 1878,
               "road_unmatched": 9672, "weather_unmatched": 2007}
MATCHED_MISSING = {"road_Posted_Speed_Limit_MPH": 17760, "road_AADT_Last_Actual": 15253,
                   "weather_temperature": 1, "weather_wind_speed": 3068,
                   "weather_relative_humidity": 1, "weather_visibility": 236,
                   "weather_precipitation": 26662}

def verify_cleaning(X, rules, expect=None):
    snap = X.copy(deep=True)
    out = apply_cleaning(X, rules)

    # --- integrity ---
    pd.testing.assert_frame_equal(X, snap)                       # input not mutated
    assert out.index.equals(X.index) and out[ID_COL].equals(X[ID_COL])
    assert list(out.columns[:X.shape[1]]) == list(X.columns)
    for c in PROTECTED & set(X.columns):
        assert out[c].equals(X[c]), f"protected column changed: {c}"
    pd.testing.assert_frame_equal(apply_cleaning(out, rules), out)   # idempotent
    print("integrity OK")

    t = [c for c in rules["text_cols"] if c in X]
    nulls_b, nulls_a = X.isna().sum(), out[X.columns].isna().sum()

    # --- R1 blanks ---
    r1 = pd.DataFrame({"blank_before": [int(X[c].map(_is_blank).sum()) for c in t],
                       "blank_after": [int(out[c].map(_is_blank).sum()) for c in t],
                       "null_before": nulls_b[t].values, "null_after": nulls_a[t].values}, index=t)
    print("\nR1 blanks -> NaN\n", r1[r1.blank_before > 0])

    # --- R2 formatting ---
    r2 = {}
    for c in rules["norm_cols"]:
        if c in X:
            n = X[c].map(_norm)
            ch = pd.Series([isinstance(a, str) and a != b for a, b in zip(X[c], n)], index=X.index)
            if ch.any():
                r2[c] = int(ch.sum())
                if c == "road_Direction_Code":
                    print("\nDirection code before:", X[c].value_counts().to_dict(),
                          "\nafter:", n.value_counts().to_dict())
    print("\nR2 cells changed by column (expect ~10 columns):\n", pd.Series(r2).sort_values(ascending=False))

    # --- R3 variants ---
    n_groups = sum(len(v) for v in rules["variant_report"].values())
    n_merged = sum(r["merged"] for v in rules["variant_report"].values() for r in v)
    print(f"\nR3 variant groups: {n_groups} found in {len(rules['variant_report'])} columns, {n_merged} merged")
    for c, rep in rules["variant_report"].items():
        for r in rep[:2]:
            others = [s for s in r["spellings"] if s != r["canonical"]]
            print(f"  {c}: {r['spellings']} -> canonical {r['canonical']!r} "
                  f"(count now {(out[c] == r['canonical']).sum()}, leftover variants "
                  f"{out[c].isin(others).sum()}, merged={r['merged']})")
    if "vehicle_type_code1" in X:
        for v in ("PK", "Pick-up Truck"):
            assert (X["vehicle_type_code1"] == v).sum() == (out["vehicle_type_code1"] == v).sum()

    # --- R4 coordinates ---
    la_b, lo_b = pd.to_numeric(X[LAT], errors="coerce"), pd.to_numeric(X[LON], errors="coerce")
    la_a, lo_a = out[LAT], out[LON]
    zero = (la_b == 0) & (lo_b == 0)
    print(f"\nR4 (0,0) before {int(zero.sum())}, after {int(((la_a == 0) & (lo_a == 0)).sum())}; "
          f"missing coords before {int((la_b.isna() | lo_b.isna()).sum())}, "
          f"after {int((la_a.isna() | lo_a.isna()).sum())}")
    keep = ~zero & la_b.notna() & lo_b.notna()
    assert (la_b[keep] == la_a[keep]).all() and (lo_b[keep] == lo_a[keep]).all()

    # --- R5 match status ---
    if ADD_FLAGS:
        rows = []
        for c, exp in MATCHED_MISSING.items():
            if c in out:
                g = "clean_road_unmatched" if c.startswith(ROAD_PREFIX) else "clean_weather_unmatched"
                rows.append((c, int(out.loc[out[g] == 1, c].isna().sum()),
                             int(out.loc[out[g] == 0, c].isna().sum()), exp))
        print("\nR5 missing split\n", pd.DataFrame(rows, columns=["col", "unmatched", "matched", "audit_matched"]))
        print({f: int(out[f].sum()) for f in FLAGS if f in out})
        assert ((out["clean_coord_unusable"] == 1) & (out["clean_road_unmatched"] == 0)).sum() == 0
        assert ((out["clean_coord_unusable"] == 1) & (out["clean_weather_unmatched"] == 0)).sum() == 0
        if expect:
            assert len(out) == expect["rows"]
            assert int(zero.sum()) == expect["zero_pairs"]
            assert int(out["clean_coord_unusable"].sum()) == expect["coord_unusable"]
            assert int(out["clean_road_unmatched"].sum()) == expect["road_unmatched"]
            assert int(out["clean_weather_unmatched"].sum()) == expect["weather_unmatched"]
            for c, exp in MATCHED_MISSING.items():
                g = "clean_road_unmatched" if c.startswith(ROAD_PREFIX) else "clean_weather_unmatched"
                assert int(out.loc[out[g] == 0, c].isna().sum()) == exp, c
            print("audit counts reproduced")

    # --- nothing else changed ---
    delta = (nulls_a - nulls_b)
    print("\nnull-count changes (expect only R1/R4 columns):\n", delta[delta != 0])
    for c in rules["all_null_cols"]:
        assert out[c].isna().all()
    if "weather_precipitation" in X:
        assert nulls_a["weather_precipitation"] == nulls_b["weather_precipitation"]   # no zero-fill

    # --- duplicates: reported, never removed ---
    dup_rows = lambda D: int(D.drop(columns=[ID_COL]).duplicated(keep=False).sum())
    print(f"\nidentical-value rows (different IDs): before {dup_rows(X)}, after {dup_rows(out[X.columns])} "
          "(a rise means formatting merges created new identical rows; investigate, don't dedupe)")
    assert out[ID_COL].is_unique
    return out

# ---------- runnable toy example ----------
def _demo():
    n = np.nan
    X = pd.DataFrame({
        "collision_id": range(1, 9),
        "latitude":  [40.7, 0, n, 40.8, 40.6, 40.7, 40.7, 0],
        "longitude": [-73.9, 0, n, -73.9, -74.0, -73.9, -73.9, 0],
        "on_street_name": ["BROADWAY", "Broadway", "BROADWAY ", "  BROADWAY", "MAIN ST", None, "MAIN  ST", "main st"],
        "road_Route_Suffix": ["", n, n, n, n, n, n, n],
        "road_Posted_Speed_Limit_MPH": [25, n, n, 30, n, 25, 30, n],
        "road_AADT_Last_Actual": [1000, n, n, 900, 800, 700, 600, n],
        "weather_temperature": [5, n, n, 6, 7, 8, 9, n],
        "weather_precipitation": [n, n, n, 0.1, n, n, n, n],
        "weather_sky_cover_layer_1": [n] * 8,
    })
    rules = fit_cleaning(X)
    out = verify_cleaning(X, rules)
    assert out[FLAGS].sum().tolist() == [3, 3, 3]
    print(out)

_demo()
```

Usage in your pipeline:

```python
rules = fit_cleaning(X_train)
X_train_c = apply_cleaning(X_train, rules)
X_val_c = apply_cleaning(X_val, rules)
X_test_c = apply_cleaning(X_test, rules)
verify_cleaning(X_train, rules, expect=AUDIT_TRAIN)   # train only
```

If the classifier selects columns by the original 417-predictor list, the three `clean_*` flags are ignored. Set `ADD_FLAGS = False` to keep the schema identical. If it is an sklearn pipeline that uses every column, the flags enter the model, which is the intended effect of R5.

If any audit assertion fails, the most likely cause is the R5 definition (a join-key column that should be in `JOIN_KEY_COLS`) or R3 grouping keys that differ slightly from the audit's. Start with those before changing any rule.

## Prompt 2

Revise your cleaning code for the actual notebook. crash_id is the DataFrame index. Your all-null join rule returned zero unmatched rows on the training data. The audit uses road_OBJECTID.notna() and weather_observation_utc.notna() from the integrated data. Use those authoritative match outcomes for verification and check that they reproduce 9,672 unmatched roadway rows and 2,007 unmatched weather rows.

Fix the undefined FLAGS reference and the collision_id assumption. Explain the rationale for the 60% threshold, and make the code and explanation agree on how unseen spellings are handled. Provide a primary cleaning version that preserves the original predictor columns. If you still recommend missingness flags, show them as a separate optional experiment so their effect can be measured independently. Keep ZIP-based borough filling disabled. Return revised code and checks in chat.

## Response 2

I'll run the revised code on a toy frame before sending it, since the last version had an undefined `FLAGS` reference.

# Revised cleaning code

I ran this on a small toy frame with a `crash_id` index, including a `string`-dtype column and the `train=True` branch. I have not run it on your data. The audit-count assertions only mean something on your training split, so a failure there is information, not necessarily a bug.

## What changed and why

**Index and match outcomes.**
- Nothing reads or writes a crash ID column. `crash_id` is the index, and `apply_cleaning` returns a deep copy with the same index and row order.
- Match status now comes only from `road_OBJECTID.isna()` and `weather_observation_utc.isna()`, the same columns the audit used.
- Both columns are in `PROTECTED`, so no rule can change a match outcome (e.g. by turning a blank into `NaN`).
- The old all-null rule returned zero most likely because some `road_*` or `weather_*` column is populated on unmatched rows. I can't tell which one without your data.
- `diagnose_match_groups(X_train, "road_", ROAD_MATCH_COL)` lists those columns. Run it once to confirm the cause.

**Primary version.**
- It adds and drops no columns.
- It applies only blank-to-`NaN` (R1), formatting normalization (R2), case-variant merging (R3) and the (0,0) coordinate fix (R4).
- `verify_cleaning` asserts that every column outside the text columns and lat/lon is identical to the input.

**The 60% threshold.**
- It is a judgment call, not something derived from the data. I did not tune it against the target or any split.
- Its job is to merge a spelling only when one spelling clearly dominates its case-variant group. Any value above 50% guarantees a unique canonical form, and 60% adds a margin so near-ties aren't resolved arbitrarily.
- Your audit examples sit far above it: BROADWAY is about 99% of its group and Van about 99%.
- Run `dominance_sensitivity(rules)` on the training groups. If the merged count is the same at 0.5, 0.6 and 0.75, the threshold hardly matters. If groups cluster between 0.5 and 0.75, look at those groups by hand before accepting the default.

**Unseen spellings.**
- The old code and text disagreed. The code merged any spelling whose casefold matched a learned key, while the text said unseen spellings were left alone.
- The rule is now an exact-spelling lookup learned on train, for example `{'van': 'Van'}`.
- A spelling not seen in training, like `bROADWAY`, is left unchanged. This is tested.
- `unseen_variant_report(X, rules)` counts such cells without changing them. Run it on val/test only if you want that count.
- A consequence: a casefold variant of a key that had only one spelling in training is also left alone.

**Missingness flags** are now a separate, optional step. Each one is derived from the cleaned frame:
- `flag_road_unmatched` (road_OBJECTID null)
- `flag_weather_unmatched` (weather_observation_utc null)
- `flag_coord_unusable` (cleaned lat or lon null)

If `road_OBJECTID` and `weather_observation_utc` are already in the classifier's feature set, the first two flags carry no new information for a tree model. The experiment would mostly test the coordinate flag in that case.

ZIP-based borough filling is not implemented.

## Code

```python
import re, unicodedata
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

# ---------------- notebook settings ----------------
LAT, LON = "latitude", "longitude"
ROAD_MATCH_COL = "road_OBJECTID"               # authoritative roadway match outcome
WEATHER_MATCH_COL = "weather_observation_utc"  # authoritative weather match outcome
PROTECTED = {ROAD_MATCH_COL, WEATHER_MATCH_COL}  # no rule may edit these
NO_TEXT_NORMALIZE = lambda c: c == "location" or "remark" in c.lower()
MIN_DOMINANCE = 0.60
# crash_id is the DataFrame index; no rule reads or writes it.

_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")

def _norm(v):
    if not isinstance(v, str):
        return v
    v = _INVISIBLE.sub("", unicodedata.normalize("NFKC", v))
    return re.sub(r"\s+", " ", v).strip()

def _blank_mask(s):
    return s.map(lambda v: isinstance(v, str) and v.strip() == "").astype(bool)

def _clean_col(s, c, rules):
    """R1 blank->NaN, R2 formatting, R3 case-variant merge (exact-spelling lookup)."""
    dtype = s.dtype
    if c in rules["norm_cols"]:
        s = s.map(_norm)
    s = s.mask(_blank_mask(s))
    m = rules["variant_maps"].get(c)
    if m:
        s = s.map(lambda v: m.get(v, v) if isinstance(v, str) else v)
    return s.astype(dtype)

def _learn_variants(s, min_dominance):
    s = s[s.map(lambda v: isinstance(v, str))]
    counts = s.value_counts()
    df = pd.DataFrame({"spelling": counts.index, "n": counts.values})
    df["key"] = df["spelling"].str.casefold()
    df = df[df.groupby("key")["key"].transform("size") > 1]
    maps, report = {}, []
    for key, g in df.groupby("key", sort=True):
        g = g.sort_values(["n", "spelling"], ascending=[False, True])
        canon, dom = g["spelling"].iloc[0], g["n"].iloc[0] / g["n"].sum()
        merged = bool(dom >= min_dominance)
        if merged:
            for sp in g["spelling"].iloc[1:]:
                maps[sp] = canon
        report.append({"key": key, "canonical": canon, "dominance": float(dom),
                       "merged": merged, "spellings": dict(zip(g["spelling"], g["n"]))})
    return maps, report

# ---------------- fit / apply (primary version: no columns added or dropped) ----------------
def fit_cleaning(X_train):
    text = [c for c in X_train.columns if c not in PROTECTED
            and (is_object_dtype(X_train[c]) or is_string_dtype(X_train[c]))]
    norm = [c for c in text if not NO_TEXT_NORMALIZE(c)]
    rules = {"text_cols": text, "norm_cols": norm, "min_dominance": MIN_DOMINANCE,
             "variant_maps": {}, "variant_report": {}}
    for c in norm:
        s = X_train[c].map(_norm)
        s = s.mask(_blank_mask(s))
        maps, rep = _learn_variants(s, MIN_DOMINANCE)
        if rep:
            rules["variant_report"][c] = rep
        if maps:
            rules["variant_maps"][c] = maps
    return rules

def apply_cleaning(X, rules):
    out = X.copy(deep=True)                      # same index (crash_id), same row order
    for c in rules["text_cols"]:
        if c in out.columns:
            out[c] = _clean_col(out[c], c, rules)
    if LAT in out.columns and LON in out.columns:   # R4
        la = pd.to_numeric(out[LAT], errors="coerce")
        lo = pd.to_numeric(out[LON], errors="coerce")
        bad = ((la == 0) & (lo == 0)) | (la.abs() > 90) | (lo.abs() > 180)
        out.loc[bad, [LAT, LON]] = np.nan
    return out

# ---------------- optional experiment: missingness flags ----------------
FLAG_COLS = ["flag_road_unmatched", "flag_weather_unmatched", "flag_coord_unusable"]

def add_optional_flags(X_clean):
    """Separate step. Call on the output of apply_cleaning to build the 'with flags' variant."""
    out = X_clean.copy()
    out[FLAG_COLS[0]] = X_clean[ROAD_MATCH_COL].isna().astype("int8")
    out[FLAG_COLS[1]] = X_clean[WEATHER_MATCH_COL].isna().astype("int8")
    out[FLAG_COLS[2]] = (X_clean[LAT].isna() | X_clean[LON].isna()).astype("int8")
    return out

# ---------------- diagnostics ----------------
def diagnose_match_groups(X, prefix, match_col):
    """Columns in a group that are NON-null on unmatched rows (why an all-null rule fails)."""
    unm = X[match_col].isna()
    cols = [c for c in X.columns if c.startswith(prefix) and c != match_col]
    nn = X.loc[unm, cols].notna().sum()
    return nn[nn > 0].sort_values(ascending=False)

def dominance_sensitivity(rules, thresholds=(0.5, 0.6, 0.75, 0.9, 0.99)):
    d = pd.Series([r["dominance"] for rep in rules["variant_report"].values() for r in rep])
    return pd.Series({t: int((d >= t).sum()) for t in thresholds}, name="groups_merged"), d

def unseen_variant_report(X, rules):
    """Cells that case-match a merged group but use a spelling not seen in fit; left unchanged."""
    res = {}
    for c, rep in rules["variant_report"].items():
        if c not in X.columns:
            continue
        seen = {r["key"]: set(r["spellings"]) for r in rep if r["merged"]}
        s = apply_cleaning(X[[c]], rules)[c]
        n = int(s.map(lambda v: isinstance(v, str) and v.casefold() in seen
                      and v not in seen[v.casefold()]).sum())
        if n:
            res[c] = n
    return res

# ---------------- verification ----------------
AUDIT_TRAIN = {"rows": 59891, "road_unmatched": 9672, "weather_unmatched": 2007,
               "zero_pairs": 1332, "coord_both_missing": 546, "coord_unusable": 1878,
               "all_null_cols": 113, "dup_rows_all_predictors": 40}
MATCHED_MISSING = {"road_Posted_Speed_Limit_MPH": (9672, 17760), "road_AADT_Last_Actual": (9672, 15253),
                   "weather_temperature": (2007, 1), "weather_wind_speed": (2007, 3068),
                   "weather_relative_humidity": (2007, 1), "weather_visibility": (2007, 236),
                   "weather_precipitation": (2007, 26662)}   # (missing on unmatched, missing on matched)

def verify_cleaning(X, rules, train=False):
    snap = X.copy(deep=True)
    out = apply_cleaning(X, rules)

    # ---- integrity (safe for every split) ----
    pd.testing.assert_frame_equal(X, snap)                       # input untouched
    assert out.index.equals(X.index) and out.index.name == X.index.name   # crash_id, order
    assert out.index.is_unique and out.index.notna().all()
    assert list(out.columns) == list(X.columns) and (out.dtypes == X.dtypes).all()
    for c in PROTECTED & set(X.columns):
        assert out[c].equals(X[c]), f"match column edited: {c}"
    touched = set(rules["text_cols"]) | {LAT, LON}
    untouched = [c for c in X.columns if c not in touched]
    pd.testing.assert_frame_equal(out[untouched], X[untouched])  # everything else identical
    pd.testing.assert_frame_equal(apply_cleaning(out, rules), out)   # idempotent
    print("integrity OK:", out.shape, "| only text columns and lat/lon can differ")

    # ---- match outcomes (authoritative) ----
    road_unm, wx_unm = X[ROAD_MATCH_COL].isna(), X[WEATHER_MATCH_COL].isna()
    print(f"\nroadway unmatched (road_OBJECTID null): {int(road_unm.sum())}")
    print(f"weather unmatched (weather_observation_utc null): {int(wx_unm.sum())}")
    split = []
    for c, (exp_u, exp_m) in MATCHED_MISSING.items():
        if c in out.columns:
            unm = road_unm if c.startswith("road_") else wx_unm
            split.append((c, int(out.loc[unm, c].isna().sum()), int(out.loc[~unm, c].isna().sum()),
                          exp_u, exp_m))
    print("\nmissing split (unmatched vs inside matched records):")
    print(pd.DataFrame(split, columns=["col", "unmatched", "matched", "audit_unmatched", "audit_matched"]))

    # ---- R1 blanks ----
    t = [c for c in rules["text_cols"] if c in X.columns]
    r1 = pd.DataFrame({"blank_before": [int(_blank_mask(X[c]).sum()) for c in t],
                       "blank_after": [int(_blank_mask(out[c]).sum()) for c in t],
                       "null_before": X[t].isna().sum().values, "null_after": out[t].isna().sum().values}, index=t)
    print("\nR1 blank strings -> NaN:\n", r1[r1.blank_before > 0])
    assert (r1.blank_after == 0).all()

    # ---- R2 formatting ----
    r2 = {}
    for c in rules["norm_cols"]:
        if c in X.columns:
            n = int(sum(isinstance(a, str) and a != _norm(a) for a in X[c]))
            if n:
                r2[c] = n
    print("\nR2 cells reformatted per column (location/remarks excluded by design):\n",
          pd.Series(r2, dtype=int).sort_values(ascending=False))
    if "road_Direction_Code" in X.columns:
        print("road_Direction_Code before:", X["road_Direction_Code"].value_counts().to_dict())
        print("road_Direction_Code after: ", out["road_Direction_Code"].value_counts().to_dict())

    # ---- R3 variants ----
    if "vehicle_type_code1" in X.columns:
        for v in ("PK", "Pick-up Truck"):
            assert (X["vehicle_type_code1"] == v).sum() == (out["vehicle_type_code1"] == v).sum()
    if train:
        for c, rep in rules["variant_report"].items():
            for r in rep:
                after = out[c].value_counts()
                if r["merged"]:
                    assert after.get(r["canonical"], 0) == sum(r["spellings"].values()), (c, r["key"])
                    assert all(after.get(s, 0) == 0 for s in r["spellings"] if s != r["canonical"])
        ng = sum(len(v) for v in rules["variant_report"].values())
        nm = sum(r["merged"] for v in rules["variant_report"].values() for r in v)
        print(f"\nR3: {ng} case-variant groups in {len(rules['variant_report'])} columns; "
              f"{nm} merged, {ng - nm} left (dominance < {rules['min_dominance']})")
    print("R3 unseen spellings left unchanged:", unseen_variant_report(X, rules) or "none")

    # ---- R4 coordinates ----
    la_b, lo_b = pd.to_numeric(X[LAT], errors="coerce"), pd.to_numeric(X[LON], errors="coerce")
    zero = (la_b == 0) & (lo_b == 0)
    miss_b = la_b.isna() | lo_b.isna()
    miss_a = out[LAT].isna() | out[LON].isna()
    print(f"\nR4 (0,0) before {int(zero.sum())} -> after {int(((out[LAT]==0)&(out[LON]==0)).sum())}; "
          f"missing before {int(miss_b.sum())} -> after {int(miss_a.sum())}")
    keep = ~zero & ~miss_b
    assert (la_b[keep] == out.loc[keep, LAT]).all() and (lo_b[keep] == out.loc[keep, LON]).all()

    # ---- nothing else changed; no zero-fill ----
    d = out.isna().sum() - X.isna().sum()
    print("\nnull-count changes (expect only R1/R4 columns):\n", d[d != 0])
    if "weather_precipitation" in X.columns:
        assert out["weather_precipitation"].isna().sum() == X["weather_precipitation"].isna().sum()
    dup_b, dup_a = int(X.duplicated(keep=False).sum()), int(out.duplicated(keep=False).sum())
    print(f"\nrows with identical predictors (different crash_id): before {dup_b}, after {dup_a}; none removed")

    # ---- audit reproduction (fit split only) ----
    if train:
        a = AUDIT_TRAIN
        assert len(out) == a["rows"]
        assert int(road_unm.sum()) == a["road_unmatched"], int(road_unm.sum())
        assert int(wx_unm.sum()) == a["weather_unmatched"], int(wx_unm.sum())
        assert int(zero.sum()) == a["zero_pairs"]
        assert int((la_b.isna() & lo_b.isna()).sum()) == a["coord_both_missing"]
        assert int(miss_a.sum()) == a["coord_unusable"]
        assert (miss_a & ~road_unm).sum() == 0 and (miss_a & ~wx_unm).sum() == 0   # implied by audit breakdowns
        assert int(X.isna().all().sum()) == a["all_null_cols"]
        for c, u, m, eu, em in split:
            assert (u, m) == (eu, em), (c, u, m, eu, em)
        print(f"\naudit counts reproduced (identical-predictor rows: audit {a['dup_rows_all_predictors']}, got {dup_b})")
    return out
```

## Usage

```python
rules = fit_cleaning(X_train)

# primary version: original predictor columns only
X_train_c = apply_cleaning(X_train, rules)
X_val_c   = apply_cleaning(X_val, rules)
X_test_c  = apply_cleaning(X_test, rules)

# training-split checks, including the audit reproduction
verify_cleaning(X_train, rules, train=True)
# val/test: integrity checks only (train=False is the default)
# verify_cleaning(X_val, rules); verify_cleaning(X_test, rules)

# one-time diagnostics on train
diagnose_match_groups(X_train, "road_", ROAD_MATCH_COL)
diagnose_match_groups(X_train, "weather_", WEATHER_MATCH_COL)
dominance_sensitivity(rules)[0]

# optional experiment, kept separate
X_train_f = add_optional_flags(X_train_c)
X_val_f   = add_optional_flags(X_val_c)
X_test_f  = add_optional_flags(X_test_c)
```

## Expected check results

**Primary version.**
- `train=True` should reproduce 9,672 roadway-unmatched, 2,007 weather-unmatched, 1,332 (0,0) pairs, 546 both-missing coordinates and 1,878 unusable coordinates.
- It should reproduce the seven matched-missing counts, e.g. 17,760 for speed limit and 26,662 for precipitation.
- It should find 113 entirely null columns.
- If the road or weather counts fail, first check that those two columns are named exactly as in the audit and haven't been modified upstream.
- The assertion that unusable coordinates are a subset of both unmatched groups follows from the audit's breakdowns (1,878 unusable coordinates in the roadway counts, 1,878 without a station in the weather counts). I haven't seen that overlap directly, so a failure there is worth investigating.
- R1 should show `road_Route_Suffix` going from 4 blanks to 0, with its null count up by 4.
- R2 should show changed-cell counts per column. `location` and weather remarks are excluded by design, so you may see fewer than the audit's 10 columns. List which ones differ before treating that as a problem.
- The only null-count changes should be R1 columns and `latitude`/`longitude`.
- The identical-predictor row count (audit: 40, from 20 pairs) is printed, not asserted, because I don't know how the audit treated `NaN` equality. If the count rises after cleaning, formatting merges created new identical rows. Investigate those; don't deduplicate.
- Fixing the order of checks: the audit's 718 groups came from its own variant grouping. Your `fit_cleaning` counts may differ, because R2 runs first and groups on casefold alone. Compare the two before deciding which is right.

**Optional experiment.**
- Evaluate (a) `X_*_c` against the existing baseline of 0.585973463308963, then (b) `X_*_f` against (a).
- Use the same fixed split, classifier and threshold, so the flags' effect is isolated from the cleaning effect.
- Flag totals on train should be 9,672 / 2,007 / 1,878.

## Prompt 3

I tested your revised code on the original training predictors. fit_cleaning() raised AttributeError: Can only use .str accessor with string values, not floating. Fix _learn_variants so it handles columns with no usable strings.

Also, src/evaluation.py removes road_OBJECTID from the predictor table. Make verification accept the existing audit_road_matched and audit_weather_matched Boolean Series separately, aligned by crash_id. If you keep the optional flags experiment, have it accept separate match flags too.

Keep your main cleaning rules and the original 417-column schema. Give me the smallest code changes needed and show how to run the training checks with the actual notebook variables. Keep the test split reserved.

## Response 3

The `AttributeError` is fixed, and verification and the flags now take your match Series. I tested the patched code on a toy frame with an all-NaN object column, an all-NaN float column, an object column of numbers, and match Series that were sorted, shuffled, and missing one ID. I have not run it on your data.

## Why it failed

All-null columns, or object columns with no strings, give an empty `spelling` column of float dtype. `.str.casefold()` then raises. The fix returns early when there are no strings and replaces the `.str` accessor with a plain list comprehension.

## Code changes

Everything else is unchanged, including R1–R4, the 417-column schema, and the "original predictors only" primary output.

**1. In `_learn_variants`, replace the first four lines of the body:**

```python
    s = s[s.map(lambda v: isinstance(v, str))]
    if s.empty:                                   # no usable strings: nothing to merge
        return {}, []
    counts = s.value_counts()
    df = pd.DataFrame({"spelling": counts.index, "n": counts.values})
    df["key"] = [sp.casefold() for sp in df["spelling"]]
```

**2. In the settings block, delete `ROAD_MATCH_COL`, `WEATHER_MATCH_COL` and the old `PROTECTED` line, and use:**

```python
PROTECTED = set()   # match outcomes arrive as separate Boolean Series, not predictor columns
```

**3. Add this helper next to the optional flags, and update `add_optional_flags` and `diagnose_match_groups`:**

```python
def _align_match(X, matched, name):
    """Boolean Series (True = matched) aligned to X by crash_id; fails loudly on gaps."""
    assert matched.index.is_unique, f"{name}: duplicate crash_id"
    m = matched.reindex(X.index)
    assert m.notna().all(), f"{name}: {int(m.isna().sum())} crash_ids missing from the match Series"
    return m.astype(bool)

def add_optional_flags(X_clean, road_matched, weather_matched):
    out = X_clean.copy()
    out[FLAG_COLS[0]] = (~_align_match(X_clean, road_matched, "road")).astype("int8")
    out[FLAG_COLS[1]] = (~_align_match(X_clean, weather_matched, "weather")).astype("int8")
    out[FLAG_COLS[2]] = (X_clean[LAT].isna() | X_clean[LON].isna()).astype("int8")
    return out

def diagnose_match_groups(X, prefix, matched):
    unm = ~_align_match(X, matched, prefix)
    cols = [c for c in X.columns if c.startswith(prefix)]
    nn = X.loc[unm, cols].notna().sum()
    return nn[nn > 0].sort_values(ascending=False)
```

**4. In `verify_cleaning`:**

Change the signature:

```python
def verify_cleaning(X, rules, road_matched=None, weather_matched=None, train=False):
```

Replace the four lines that built `road_unm`/`wx_unm` and printed them, and gate the missing-split table on whether the match Series were passed:

```python
    have_match = road_matched is not None and weather_matched is not None
    if train:
        assert have_match, "train=True needs road_matched and weather_matched"
    if have_match:
        road_unm = ~_align_match(X, road_matched, "road")
        wx_unm = ~_align_match(X, weather_matched, "weather")
        print(f"\nroadway unmatched (audit_road_matched False): {int(road_unm.sum())}")
        print(f"weather unmatched (audit_weather_matched False): {int(wx_unm.sum())}")
    split = []
    for c, (exp_u, exp_m) in MATCHED_MISSING.items():
        if have_match and c in out.columns:      # <- only this condition changed
            ...                                  # body unchanged
    if have_match:
        print("\nmissing split (unmatched vs inside matched records):")
        print(pd.DataFrame(split, columns=["col", "unmatched", "matched", "audit_unmatched", "audit_matched"]))
```

The `train=True` assertions already read `road_unm` and `wx_unm`, so they need no edits.

## How alignment works

`_align_match` reindexes each Series to `X.index`, so row order in the Series doesn't matter. If `audit_road_matched` covers all splits, only the training IDs are used. Any training ID missing from the Series, or any duplicate ID in it, raises an assertion. It does not silently treat missing IDs as unmatched.

## Running the training checks

```python
# training split only; X_test is not touched
rules = fit_cleaning(X_train)
X_train_c = apply_cleaning(X_train, rules)

verify_cleaning(X_train, rules,
                road_matched=audit_road_matched,
                weather_matched=audit_weather_matched,
                train=True)    # should reproduce 9,672 / 2,007 unmatched and all audit counts

diagnose_match_groups(X_train, "road_", audit_road_matched)
diagnose_match_groups(X_train, "weather_", audit_weather_matched)
dominance_sensitivity(rules)[0]
```

Before relying on the audit-count assertions, confirm the Series have the polarity the code assumes (`True` means matched):

```python
(~audit_road_matched.reindex(X_train.index)).sum()     # expect 9672
(~audit_weather_matched.reindex(X_train.index)).sum()  # expect 2007
```

For validation, run `verify_cleaning(X_val, rules)` with no match Series. That runs integrity checks only. The match section and audit assertions are skipped.

Leave the test split alone until the final pass, when you call `apply_cleaning(X_test, rules)` with the already-fitted rules.

## Optional flags experiment

```python
X_train_f = add_optional_flags(X_train_c, audit_road_matched, audit_weather_matched)
X_val_f   = add_optional_flags(X_val_c,   audit_road_matched, audit_weather_matched)
X_train_f[FLAG_COLS].sum()    # expect 9672, 2007, 1878
```

Because `road_OBJECTID` is no longer in the predictor table, the road and weather flags now add real information to the classifier. They are no longer redundant with an existing feature. Evaluate them against `X_*_c` under the same fixed classifier and threshold, as before.

## Prompt 4

I ran your third revision on the actual training split. It preserved all 59,891 rows and 417 predictors and reproduced the unmatched road and weather counts. Please make two small fixes:

1. Update the truck-label check. Your case normalization correctly merged one `PICK-UP TRUCK` into `Pick-up Truck`, increasing its count from 1,542 to 1,543. `PK` stayed at 162. Verify that approved case variants merge correctly and that `PK` and `Pick-up Truck` remain separate. An unchanged count for `Pick-up Truck` should not be required.
2. Explicitly protect `weather_REM` from all text cleaning and add a before-and-after equality check. Your proposal says weather remarks are preserved, but the current code changed 2,798 values in this column.

Return only the code changes and the training checks to rerun. Keep the other cleaning rules, predictor schema, and shared baseline settings as they are. Keep the test split reserved.

## Response 4

Both fixes are in. I tested them on a toy frame with `PICK-UP TRUCK` and `PK` labels and a messy `weather_REM`. I have not run them on your data.

## Why `weather_REM` changed

The old exclusion tested for `"remark"` in the column name, and `weather_REM` doesn't contain it. So R1 and R2 ran on it, and it was also eligible for R3. Listing it in `PROTECTED` removes it from `text_cols`, so no rule touches it, not even blank-to-`NaN`.

## Code changes

**1. In the settings block, replace the `PROTECTED` line:**

```python
PROTECTED = {"weather_REM"}   # raw remarks: excluded from R1, R2 and R3 (match outcomes are separate Series)
```

**2. In `verify_cleaning`'s integrity block, replace the `for c in PROTECTED & set(X.columns):` loop with:**

```python
    for c in PROTECTED & set(X.columns):
        assert c not in rules["text_cols"] and c not in rules["variant_maps"]
        assert out[c].equals(X[c]), f"protected column edited: {c}"      # NaN-aware, value-for-value
        print(f"protected {c}: unchanged ({int(X[c].notna().sum())} non-null values compared)")
```

**3. In the R3 section of `verify_cleaning`, replace the old `if "vehicle_type_code1" in X.columns:` block (the `for v in ("PK", "Pick-up Truck")` loop) with:**

```python
    for c, m in rules["variant_maps"].items():          # every merge is case-only
        assert all(k != v and k.casefold() == v.casefold() for k, v in m.items()), c
    if "vehicle_type_code1" in X.columns:
        col, vm = "vehicle_type_code1", rules["variant_maps"].get("vehicle_type_code1", {})
        assert "PK" not in vm and "PK" not in vm.values()           # PK never merged
        assert (X[col] == "PK").sum() == (out[col] == "PK").sum()   # PK count unchanged
        rep_ = {r["key"]: r for r in rules["variant_report"].get(col, [])}.get("pick-up truck")
        if rep_ and rep_["merged"]:                                  # case variants fold into canonical
            sp = list(rep_["spellings"])
            print("vehicle_type_code1 truck labels before:", {v: int((X[col] == v).sum()) for v in sp + ["PK"]})
            print("vehicle_type_code1 truck labels after: ", {v: int((out[col] == v).sum()) for v in sp + ["PK"]})
```

The truck check no longer requires `Pick-up Truck` to keep its count. It checks three things instead:
- Every learned merge differs only by case (`k.casefold() == v.casefold()`), in every column, so no abbreviation can be merged by accident.
- `PK` is never a source or target of a merge, and its count is unchanged.
- In `train=True` mode, the existing R3 block still asserts that each merged canonical spelling's count after cleaning equals the sum of its group's counts before. That is what makes 1,542 → 1,543 pass.

I also confirmed that artificially adding a `PK → Pick-up Truck` merge makes the check fail.

## Checks to rerun

Refit the rules first, because `text_cols` and the learned variant maps change when `weather_REM` is excluded.

```python
rules = fit_cleaning(X_train)
X_train_c = apply_cleaning(X_train, rules)

verify_cleaning(X_train, rules,
                road_matched=audit_road_matched,
                weather_matched=audit_weather_matched,
                train=True)

assert X_train_c["weather_REM"].equals(X_train["weather_REM"])
assert "weather_REM" not in rules["text_cols"]
```

Expected output:
- `protected weather_REM: unchanged (...)` appears, with the count of non-null values compared.
- `vehicle_type_code1` truck labels show `Pick-up Truck` 1,542 → 1,543, `PICK-UP TRUCK` 1 → 0, and `PK` 162 → 162.
- `weather_REM` no longer appears in the R1 table, the R2 per-column table, or the null-count changes. The 2,798 changed values should now be 0.
- Its blank strings, if any, are left as they were, since R1 no longer applies to it.
- The R2 per-column list is shorter by one column. All other counts and the audit reproduction are unchanged.

Validation still gets integrity checks only (`verify_cleaning(X_val, rules)`), and `X_test` stays untouched until the final `apply_cleaning` pass.