# Selected transformation: Claude Opus 5.5, Response 2 in prompts/transformation/claude.md.
# The code below is unchanged; our only correction is SELECTED_CONFIG at the end of this file.
# See results/transformation/findings.md for the comparison and the reasons.

"""
COMP 333 - Data transformation stage
=====================================

Public API (the two functions the team pipeline calls):

    state = fit_transformation(X_train)          # learns everything from TRAINING rows only
    X_out = apply_transformation(X, state)       # applies the learned state to any split

Design: every split goes through the SAME two-step path.

    1. _prepare(X, state)   deterministic, row-by-row conversions (parse text numbers,
                            derive hour/weekday, parse coordinates, flag weather codes ...).
                            Nothing is learned from the rows being transformed.
    2. learned step         uses only values stored in `state` during fit
                            (medians, clip bounds, frequent categories, skipped duplicates ...).

Because step 1 is row-by-row and step 2 only reads `state`, transforming one validation
row gives exactly the same result as transforming it inside the whole validation set.
The target y is never used.

Duplicate guard: a new feature is only created if no existing column (or earlier new
feature) already carries the same information in training (|correlation| >= 0.99 for
numbers, same grouping of rows for categories, measured by Goodman-Kruskal lambda). Skipped features are listed by
describe_state() and stored in state["skipped_duplicates"].

Written for Python 3.12 and pandas 3.1 (also runs on pandas 2.2).
"""

import copy
import re
import warnings

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# ----------------------------------------------------------------------------------
# Configuration. A dict (key -> value mapping) so you can override single entries:
#     fit_transformation(X_train, config={"min_category_count": 50})
# ----------------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # a category seen fewer times than this in training is replaced by "__RARE__"
    "min_category_count": 30,
    # a text column is "numeric text" if at least this share of its non-missing values parse as numbers
    "numeric_parse_share": 0.95,
    # numeric text with this many distinct values or fewer stays a category, unless its
    # name marks it as a measurement (see MEASUREMENT_PATTERN)
    "max_levels_kept_as_category": 15,
    # add a 0/1 "was missing" column when at least this share of training values is missing
    "missing_indicator_min_share": 0.005,
    # clip numeric values to these training quantiles (limits the pull of extreme outliers)
    "clip_quantiles": (0.005, 0.995),
    # apply log1p to non-negative columns whose (clipped) training skewness is above this
    "log_skew_threshold": 2.0,
    # size of the spatial grid cell that replaces the `location` text (0.01 deg ~ 1 km)
    "grid_size_deg": 0.01,
    "local_timezone": "America/New_York",
    # duplicate guard: a new numeric feature is skipped if |corr| with an existing one is >= this
    "duplicate_corr": 0.99,
    # ... a new category feature is skipped if Goodman-Kruskal lambda (both directions) is >= this
    "duplicate_partition_lambda": 0.95,
    # manual overrides, e.g. {"force_numeric": ["weather_x"], "force_categorical": ["road_y"]}
    "force_numeric": [],
    "force_categorical": [],
}

RARE = "__RARE__"

# How a column NAME decides its role (checked in this order, after the force_* overrides):
#  1. explicit code words anywhere in the name           -> category
CODE_WORD_PATTERN = re.compile(r"(code|quality|source|flag)", re.IGNORECASE)
#  2. measurement words (amounts, physical quantities)   -> number, even with few distinct values
MEASUREMENT_PATTERN = re.compile(
    r"(precip|temperature|humidity|visibility|pressure|speed|height|depth|distance|aadt|"
    r"amount|snow|rain|_age_|age_min|lag|_mm$|_cm$|_km$|_m$|mph)",
    re.IGNORECASE)
#  3. identifiers and date-part columns                  -> category
IDENTIFIER_PATTERN = re.compile(
    r"(zip|route|_number$|_num$|_no$|_id$|^id$|^weather_(year|month|day|hour|minute)$)",
    re.IGNORECASE)

# Columns with dedicated handling (replaced by features derived from them).
TIME_COLUMNS = ["crash_utc", "crash_date", "crash_time"]
WEATHER_TIME_COLUMNS = ["weather_observation_utc", "weather_DATE"]
LOCATION_COLUMN = "location"
WEATHER_REMARKS_COLUMN = "weather_REM"
STREET_COLUMNS = ["on_street_name", "cross_street_name", "off_street_name", "road_Roadway_Name"]
VEHICLE_PATTERN = re.compile(r"^vehicle_type_code", re.IGNORECASE)
WIND_DIRECTION_PATTERN = re.compile(r"wind_direction", re.IGNORECASE)
HEIGHT_PATTERN = re.compile(r"(ceiling|height)", re.IGNORECASE)
LAT_LON_PATTERN = re.compile(r"(^|_)(latitude|longitude)$", re.IGNORECASE)

# NOAA "missing" codes that may survive cleaning. 999 is only a sentinel for wind direction.
WEATHER_MISSING_SENTINELS = [9999.0, 9999.9, 99999.0, 999999.0]
WIND_DIRECTION_SENTINEL = 999.0
UNLIMITED_HEIGHT = 22000.0  # NOAA code for "unlimited" ceiling / no cloud base

NYC_BOX = {"lat": (40.40, 41.00), "lon": (-74.30, -73.60)}

STREET_ABBREVIATIONS = {
    "AVENUE": "AVE", "AV": "AVE", "STREET": "ST", "STR": "ST", "BOULEVARD": "BLVD",
    "ROAD": "RD", "PLACE": "PL", "DRIVE": "DR", "PARKWAY": "PKWY", "EXPRESSWAY": "EXPY",
    "EXPWY": "EXPY", "HIGHWAY": "HWY", "LANE": "LN", "COURT": "CT", "TERRACE": "TER",
    "EAST": "E", "WEST": "W", "NORTH": "N", "SOUTH": "S",
}
STREET_TYPES = [  # checked in order, first match wins
    ("HIGHWAY_BRIDGE_TUNNEL", r"\b(?:EXPY|PKWY|HWY|THRUWAY|TPKE|FWY|FDR|BRIDGE|TUNNEL|RAMP|EXIT|INTERSTATE|I ?\d{2,3})\b"),
    ("BOULEVARD", r"\bBLVD\b"),
    ("AVENUE", r"\bAVE\b"),
    ("STREET", r"\bST\b"),
    ("ROAD", r"\bRD\b"),
]

VEHICLE_GROUPS = [  # checked in order, first match wins
    ("EMERGENCY", r"AMBUL|FIRE|FDNY|POLICE|NYPD|\bEMS\b"),
    ("E_MICROMOBILITY", r"E[- ]?BIKE|E[- ]?SCOOT|SCOOTER|MINIBIKE|MINI BIKE|UNICYCLE|SEGWAY|HOVERBOARD|SKATEBOARD"),
    ("MOTORCYCLE_MOPED", r"MOTORCYCLE|MOTOR ?BIKE|MOPED|DIRT ?BIKE"),
    ("BICYCLE", r"BIKE|BICYCLE|BYCICLE|PEDICAB"),
    ("BUS", r"\bBUS\b|BUS$|OMNIBUS"),
    ("TAXI_LIVERY", r"TAXI|LIVERY|\bCAB\b|LIMO"),
    ("TRUCK_HEAVY", r"TRACTOR|TRAILER|DUMP|BOX ?TRUCK|GARBAGE|REFUSE|SANITATION|CONCRETE|CEMENT|FLAT ?BED|TANK|TOW|ARTICULATED|SEMI|CRANE|BULLDOZER|FORKLIFT"),
    ("TRUCK_VAN_LIGHT", r"PICK[- ]?UP|\bVAN\b|TRUCK|UTIL|COMMERCIAL|DELIVERY|USPS|FEDEX"),
    ("SUV_WAGON", r"SPORT UTILITY|\bSUV\b|WAGON"),
    ("CAR", r"SEDAN|\b[24] ?DR\b|CONVERTIBLE|COUPE|PASSENGER|HATCHBACK|\bCAR\b"),
    ("UNKNOWN", r"^UNK|UNKNOWN"),
]

# METAR present-weather group, e.g. "-RA", "+TSRA", "BR", "FZDZ", "BLSN" (must be a whole token)
WX_TOKEN = (
    r"(?<!\S)((?:[-+]|VC)?(?:(?:MI|PR|BC|DR|BL|SH|TS|FZ)?"
    r"(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY)+|TS))(?!\S)"
)
WX_FLAGS = {
    "wx_precipitation": r"DZ|RA|SN|SG|IC|PL|GR|GS|UP",
    "wx_rain_drizzle": r"RA|DZ",
    "wx_snow_ice": r"SN|SG|IC|PL|GR|GS",
    "wx_fog_mist_haze": r"FG|BR|HZ",
    "wx_thunder": r"TS",
    "wx_freezing": r"FZ",
    "wx_heavy": r"(?:^|\s)\+",
}

WEEKDAY_NAMES = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]

# What a replaced source column falls back to if ALL its derived features are duplicates
# (so the column is never dropped without a replacement).
FALLBACK_ROLE = {"crash_time": "categorical", "weather_obs_time": "categorical",
                 "location": "categorical", "weather_remarks": "categorical", "wind": "numeric"}


# ==================================================================================
# Small helpers
# ==================================================================================
def _to_text(s):
    """Return the Series as pandas 'string' dtype, upper-cased, trimmed, with '' -> <NA>."""
    s = s.astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    return s.mask(s == "")


def _to_float(s):
    """Parse anything (numbers, numeric text, booleans) to float64; unparsable values become NaN."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype("float64")
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype("float64")
    text = s.astype("string").str.strip()
    return pd.to_numeric(text.astype(object).where(text.notna(), None), errors="coerce").astype("float64")


def _int_code(values, width, index):
    """Turn whole numbers (float with NaN) into zero-padded text codes, e.g. 7.0 -> '07'."""
    s = pd.Series(values, index=index, dtype="float64").round().astype("Int64").astype("string")
    return s.str.zfill(width)


def _bool_to_float(mask, missing):
    """True/False -> 1.0/0.0, and NaN where `missing` is True."""
    out = pd.Series(np.where(np.asarray(mask, dtype=bool), 1.0, 0.0), index=missing.index)
    return out.mask(missing)


def _first_match_group(text, groups, other="OTHER"):
    """Label each value with the first (name, regex) in `groups` that matches; NA stays NA."""
    conditions = [text.str.contains(rx, regex=True).fillna(False).to_numpy(dtype=bool) for _, rx in groups]
    labels = np.select(conditions, [name for name, _ in groups], default=other)
    return pd.Series(labels, index=text.index, dtype="string").mask(text.isna())


def _to_utc(s):
    """Any datetime-like Series (tz-aware, naive-assumed-UTC, or text) -> tz-aware UTC."""
    return pd.to_datetime(s, errors="coerce", utc=True)


# ==================================================================================
# Step 0 (fit only): decide the role of every input column
# ==================================================================================
def _name_role(col, cfg):
    """Role suggested by the column name alone: 'numeric', 'code' or None (no opinion)."""
    if col in cfg["force_numeric"]:
        return "numeric", "force_numeric"
    if col in cfg["force_categorical"]:
        return "code", "force_categorical"
    if CODE_WORD_PATTERN.search(col):
        return "code", "name contains a code word"
    if MEASUREMENT_PATTERN.search(col):
        return "numeric", "name is a measurement"
    if IDENTIFIER_PATTERN.search(col):
        return "code", "name is an identifier / date part"
    return None, ""


def _decide_roles(X, cfg):
    roles, reasons = {}, {}
    special = set(TIME_COLUMNS + WEATHER_TIME_COLUMNS + [LOCATION_COLUMN, WEATHER_REMARKS_COLUMN])

    for col in X.columns:
        s = X[col]
        name_role, name_reason = _name_role(col, cfg)
        if s.isna().all():
            role, reason = "passthrough", "empty in training (model drops it)"
        elif col in special:
            role, reason = "special", "replaced by derived features"
        elif pd.api.types.is_bool_dtype(s):
            role, reason = "passthrough", "boolean: one-hot already ideal"
        elif pd.api.types.is_datetime64_any_dtype(s):
            role, reason = "datetime_other", "unexpected datetime -> days since 2025"
        elif pd.api.types.is_numeric_dtype(s):
            if name_role == "code":
                role, reason = "numeric_code", name_reason
            else:
                role, reason = "numeric", name_reason or "numeric dtype"
        else:
            parsed = _to_float(_to_text(s).dropna())
            if parsed.notna().mean() < cfg["numeric_parse_share"]:
                role, reason = ("numeric_text", name_reason) if col in cfg["force_numeric"] \
                    else ("categorical", "text")
            elif name_role == "code":
                role, reason = "categorical", "numeric text, " + name_reason
            elif name_role == "numeric":
                role, reason = "numeric_text", "numeric text, " + name_reason
            elif parsed.nunique() <= cfg["max_levels_kept_as_category"]:
                role, reason = "categorical", "numeric text with few levels"
            else:
                role, reason = "numeric_text", "numeric text with many levels"

        # wind direction is circular -> replaced by sin/cos later
        if role in ("numeric", "numeric_text") and WIND_DIRECTION_PATTERN.search(col):
            role, reason = "wind_direction", "circular -> sin/cos"
        roles[col], reasons[col] = role, reason
    return roles, reasons


# ==================================================================================
# Derived-feature builders (deterministic, row by row)
# ==================================================================================
def _time_features(X, cfg):
    """Replace crash_utc / crash_date / crash_time with local-time parts."""
    index = X.index
    local = pd.Series(pd.NaT, index=index, dtype="datetime64[ns]")

    if "crash_date" in X.columns and "crash_time" in X.columns:
        day = pd.to_datetime(X["crash_date"].astype("string").str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
        hm = X["crash_time"].astype("string").str.extract(r"^\s*(\d{1,2}):(\d{2})")
        minutes = pd.to_numeric(hm[0], errors="coerce") * 60 + pd.to_numeric(hm[1], errors="coerce")
        local = (day + pd.to_timedelta(minutes, unit="min")).astype("datetime64[ns]")
    if "crash_utc" in X.columns:
        from_utc = _to_utc(X["crash_utc"]).dt.tz_convert(cfg["local_timezone"]).dt.tz_localize(None)
        local = local.fillna(from_utc.astype("datetime64[ns]"))

    missing = local.isna()
    hour = local.dt.hour.astype("float64")
    minute = local.dt.minute.astype("float64")
    weekday = local.dt.day_of_week.astype("float64")   # Monday = 0 ... Sunday = 6
    weekend = (weekday >= 5).to_numpy()
    holidays = USFederalHolidayCalendar().holidays(start="2024-01-01", end="2027-12-31")

    out = {}
    out["crash_hour"] = _int_code(hour, 2, index)
    out["crash_weekday"] = weekday.map(lambda d: WEEKDAY_NAMES[int(d)], na_action="ignore").astype("string")
    out["crash_month"] = _int_code(local.dt.month.astype("float64"), 2, index)
    daytype = pd.Series(np.where(weekend, "WEEKEND_", "WEEKDAY_"), index=index, dtype="string")
    out["crash_hour_daytype"] = (daytype + out["crash_hour"]).mask(missing)
    out["crash_is_holiday"] = _bool_to_float(local.dt.normalize().isin(holidays), missing)
    out["crash_time_on_the_hour"] = _bool_to_float(minute == 0, missing)      # rounded / estimated times
    out["crash_time_midnight"] = _bool_to_float((hour == 0) & (minute == 0), missing)  # common "unknown" placeholder
    return out


def _weather_lag(X, cfg):
    """|weather observation time - crash time| in minutes (skipped if it duplicates weather_age_min)."""
    obs = None
    for col in WEATHER_TIME_COLUMNS:
        if col in X.columns:
            t = _to_utc(X[col])
            obs = t if obs is None else obs.fillna(t)
    if obs is None or "crash_utc" not in X.columns:
        return {}
    lag = (obs - _to_utc(X["crash_utc"])).dt.total_seconds().abs() / 60.0
    return {"weather_obs_lag_minutes": lag.astype("float64")}


def _location_grid(X, cfg):
    """Replace the `location` text (a copy of the coordinates) with a ~1 km grid-cell label."""
    text = X[LOCATION_COLUMN].astype("string")
    lat = pd.to_numeric(text.str.extract(r"(?<![\d.-])(4[01]\.\d+)")[0], errors="coerce")
    lon = pd.to_numeric(text.str.extract(r"(-7[34]\.\d+)")[0], errors="coerce")
    ok = lat.between(*NYC_BOX["lat"]) & lon.between(*NYC_BOX["lon"])
    g = cfg["grid_size_deg"]
    lat_i = np.floor(lat.where(ok) / g).astype("Int64").astype("string")
    lon_i = np.floor(lon.where(ok) / g).astype("Int64").astype("string")
    return {"location_grid": (lat_i + "_" + lon_i).astype("string")}


def _weather_remark_flags(X, cfg):
    """Replace raw weather remarks with 0/1 flags for rain, snow, fog, thunder, ..."""
    rem = _to_text(X[WEATHER_REMARKS_COLUMN])
    missing = rem.isna()
    tokens = rem.astype(object).where(~missing, "").str.findall(WX_TOKEN).str.join(" ").astype("string")
    out = {}
    for name, rx in WX_FLAGS.items():
        out[name] = _bool_to_float(tokens.str.contains(rx, regex=True).fillna(False), missing)
    out["wx_special_report"] = _bool_to_float(rem.str.contains("SPECI", regex=False).fillna(False), missing)
    return out


def _wind_direction(values, col):
    """Circular degrees -> sin/cos, plus a flag for code 999 (calm / variable)."""
    missing = values.isna()
    is_999 = values == WIND_DIRECTION_SENTINEL
    deg = values.where(values.between(0, 360) & ~is_999)
    rad = np.deg2rad(deg)
    return {
        col + "_sin": np.sin(rad),
        col + "_cos": np.cos(rad),
        col + "_calm_or_variable": _bool_to_float(is_999, missing),
    }


def _normalize_street(text):
    s = text.str.replace(r"(\d+)(?:ST|ND|RD|TH)\b", r"\1", regex=True)
    pattern = r"\b(" + "|".join(STREET_ABBREVIATIONS) + r")\b"
    return s.str.replace(pattern, lambda m: STREET_ABBREVIATIONS[m.group(0)], regex=True)


# (group name, source columns, builder) for the replaced special columns
SPECIAL_GROUPS = [
    ("crash_time", TIME_COLUMNS, _time_features),
    ("weather_obs_time", WEATHER_TIME_COLUMNS, _weather_lag),
    ("location", [LOCATION_COLUMN], _location_grid),
    ("weather_remarks", [WEATHER_REMARKS_COLUMN], _weather_remark_flags),
]


# ==================================================================================
# Step 1 (fit AND apply): deterministic, row-by-row preparation
# ==================================================================================
def _prepare(X, state, keep_all_derived=False):
    """Deterministic conversions. Returns (dict {column: Series} in output order,
    dict {derived column: group name})."""
    cfg, roles = state["config"], state["roles"]
    skipped = set() if keep_all_derived else set(state["skipped_duplicates"])
    out, derived_group = {}, {}

    def add_derived(features, group):
        for name, series in features.items():
            if name not in skipped:
                out[name] = series
                derived_group[name] = group

    for col in state["input_columns"]:
        role = roles[col]
        s = X[col]

        if role == "special":
            continue                      # built by SPECIAL_GROUPS below
        elif role == "passthrough":
            out[col] = s
        elif role == "datetime_other":
            add_derived({col + "_days_since_2025": (
                (_to_utc(s) - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds() / 86400.0)}, col)
        elif role == "numeric_code":
            v = _to_float(s)
            out[col] = _int_code(v, 1, X.index) if (v.dropna() % 1 == 0).all() else _to_text(s)
        elif role in ("numeric", "numeric_text", "wind_direction"):
            v = _to_float(s)
            if col.lower().startswith("weather_"):
                v = v.mask(v.isin(WEATHER_MISSING_SENTINELS))
            if LAT_LON_PATTERN.search(col):
                box = NYC_BOX["lat"] if "lat" in col.lower() else NYC_BOX["lon"]
                v = v.where(v.between(*box))
            if role == "wind_direction":
                add_derived(_wind_direction(v, col), "wind:" + col)
                continue
            if HEIGHT_PATTERN.search(col) and col.lower().startswith("weather_"):
                unlimited = v == UNLIMITED_HEIGHT
                if state["fit_info"].get(col + "_has_unlimited", False):
                    add_derived({col + "_unlimited": _bool_to_float(unlimited, v.isna())}, col)
                v = v.mask(unlimited, state["fit_info"].get(col + "_unlimited_cap", np.nan))
            out[col] = v
        elif role == "categorical":
            text = _to_text(s)
            if col in STREET_COLUMNS:
                text = _normalize_street(text)
                out[col] = text
                add_derived({col + "_type": _first_match_group(text, STREET_TYPES)}, col)
            elif VEHICLE_PATTERN.search(col):
                out[col] = text
                add_derived({col + "_group": _first_match_group(text, VEHICLE_GROUPS)}, col)
            else:
                out[col] = text

    for group, sources, builder in SPECIAL_GROUPS:
        if any(roles.get(c) == "special" for c in sources):
            add_derived(builder(X, cfg), group)
    return out, derived_group


# ==================================================================================
# Duplicate guard (fit only, training rows only)
# ==================================================================================
def _numeric_reference(X, roles):
    """Existing numeric information in the input: numbers, numeric text and booleans as floats."""
    cols = {}
    for col in X.columns:
        if X[col].isna().all():
            continue
        if roles[col] in ("numeric", "numeric_text", "wind_direction") or pd.api.types.is_bool_dtype(X[col]):
            cols[col] = _to_float(X[col])
    return pd.DataFrame(cols, index=X.index)


def _numeric_duplicate(new, reference, cfg):
    """Name of a reference column with |corr| >= threshold on (almost) the same rows, else None."""
    new = new.astype("float64")
    valid = new.notna()
    if reference.empty or new[valid].nunique() < 2:
        return None
    overlap = reference.notna().mul(valid, axis=0).sum()
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = reference.corrwith(new).abs()
    ok = (overlap >= 0.9 * valid.sum()) & (corr >= cfg["duplicate_corr"])
    return corr[ok].idxmax() if ok.any() else None


def _same_grouping(a, b, min_lambda):
    """True if a and b split the rows the same way.

    Uses Goodman-Kruskal's lambda in both directions: how much knowing one column reduces
    the errors of guessing the other, compared with always guessing its most common value.
    1.0 = perfect one-to-one mapping. Two nearly constant columns do NOT count as duplicates."""
    both = a.notna() & b.notna()
    if both.sum() < 0.9 * a.notna().sum():
        return False
    pairs = pd.DataFrame({"a": a[both].astype(str), "b": b[both].astype(str)}).groupby(["a", "b"]).size()
    n = pairs.sum()

    def lam(given, target):
        best_with = pairs.groupby(level=given).max().sum()      # correct guesses knowing `given`
        best_without = pairs.groupby(level=target).sum().max()  # correct guesses with the mode only
        return 0.0 if best_without == n else (best_with - best_without) / (n - best_without)

    return min(lam(0, 1), lam(1, 0)) >= min_lambda


def _categorical_duplicate(new, reference, cfg):
    """Name of a reference category column that groups rows the same way, else None."""
    n_new = new.nunique()
    for col, (series, n_levels) in reference.items():
        if n_new and 0.8 <= n_levels / n_new <= 1.25 and _same_grouping(new, series, cfg["duplicate_partition_lambda"]):
            return col
    return None


def _find_duplicates(X, prepared, derived_group, roles, cfg):
    """Return {new feature: existing column it duplicates}, checked in creation order."""
    num_ref = _numeric_reference(X, roles)
    cat_ref = {}
    for col in X.columns:
        if roles[col] in ("categorical", "numeric_code") and not X[col].isna().all():
            text = _to_text(X[col])
            cat_ref[col] = (text, text.nunique())

    duplicates = {}
    for name in derived_group:
        new = prepared[name]
        if name in X.columns:                      # same name as an existing column
            duplicates[name] = name
            continue
        if pd.api.types.is_numeric_dtype(new):
            match = _numeric_duplicate(new, num_ref, cfg)
            if match is None:
                num_ref[name] = new.astype("float64")
        else:
            match = _categorical_duplicate(new, cat_ref, cfg)
            if match is None:
                cat_ref[name] = (new, new.nunique())
        if match is not None:
            duplicates[name] = match
    return duplicates, num_ref


# ==================================================================================
# Public API
# ==================================================================================
def fit_transformation(X_train, config=None, verbose=True):
    """Learn every transformation parameter from the TRAINING predictors only (no target)."""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})

    roles, reasons = _decide_roles(X_train, cfg)
    state = {"config": cfg, "input_columns": list(X_train.columns), "roles": roles, "reasons": reasons,
             "fit_info": {}, "numeric": {}, "categorical": {}, "skipped_duplicates": {}, "fallbacks": []}

    # Learn the cap used for NOAA's 22000 "unlimited" code (largest real height in training).
    for col, role in roles.items():
        if role in ("numeric", "numeric_text") and HEIGHT_PATTERN.search(col) and col.lower().startswith("weather_"):
            v = _to_float(X_train[col]).mask(lambda x: x.isin(WEATHER_MISSING_SENTINELS))
            has_unlimited = bool((v == UNLIMITED_HEIGHT).any())
            state["fit_info"][col + "_has_unlimited"] = has_unlimited
            real = v[v != UNLIMITED_HEIGHT].dropna()
            state["fit_info"][col + "_unlimited_cap"] = float(real.max()) if (has_unlimited and len(real)) else UNLIMITED_HEIGHT

    # Duplicate guard: build every candidate feature once, skip those that already exist.
    prepared, derived_group = _prepare(X_train, state, keep_all_derived=True)
    duplicates, num_ref = _find_duplicates(X_train, prepared, derived_group, roles, cfg)
    state["skipped_duplicates"] = duplicates

    # A replaced source column whose derived features were ALL duplicates is kept instead.
    groups = {}
    for name, group in derived_group.items():
        groups.setdefault(group, []).append(name)
    special_sources = {g: s for g, s, _ in SPECIAL_GROUPS}
    for group, names in groups.items():
        if all(n in duplicates for n in names):
            if group in special_sources:
                sources = [c for c in special_sources[group] if roles.get(c) == "special"]
                for c in sources:
                    roles[c], reasons[c] = FALLBACK_ROLE[group], "kept: its derived features already exist"
                state["fallbacks"].extend(sources)
            elif group.startswith("wind:"):
                col = group[len("wind:"):]
                roles[col], reasons[col] = FALLBACK_ROLE["wind"], "kept: sin/cos already exist"
                state["fallbacks"].append(col)

    prepared, _ = _prepare(X_train, state)
    low_q, high_q = cfg["clip_quantiles"]
    seen_missing_patterns = set()  # avoid identical "__missing" columns (e.g. wind sin and cos)

    for col, s in prepared.items():
        if roles.get(col) == "passthrough":
            continue
        if pd.api.types.is_numeric_dtype(s):
            v = s.astype("float64")
            nonnull = v.dropna()
            if nonnull.empty:
                continue  # stays all-missing; model drops it
            p = {"indicator": bool(v.isna().mean() >= cfg["missing_indicator_min_share"]),
                 "low": None, "high": None, "log": False}
            if p["indicator"]:
                missing = v.isna()
                pattern = missing.to_numpy().tobytes()   # the 0/1 missing pattern as bytes
                match = None if pattern not in seen_missing_patterns else "another __missing column"
                if match is None:
                    match = _numeric_duplicate(missing.astype("float64"), num_ref, cfg)
                seen_missing_patterns.add(pattern)
                if match is not None:
                    p["indicator"] = False
                    state["skipped_duplicates"][col + "__missing"] = match
            if nonnull.nunique() > 2:
                p["low"], p["high"] = float(nonnull.quantile(low_q)), float(nonnull.quantile(high_q))
                clipped = nonnull.clip(p["low"], p["high"])
                p["log"] = bool(p["low"] >= 0 and clipped.skew() > cfg["log_skew_threshold"])
                nonnull = np.log1p(clipped) if p["log"] else clipped
            p["median"] = float(nonnull.median())
            state["numeric"][col] = p
        else:
            counts = s.value_counts(dropna=True)
            keep = counts[counts >= cfg["min_category_count"]].index.tolist()
            state["categorical"][col] = {"keep": keep, "levels_before": int(len(counts))}

    output = apply_transformation(X_train, state, _prepared=prepared)
    state["output_columns"] = list(output.columns)
    state["output_dtypes"] = {c: str(t) for c, t in output.dtypes.items()}
    if verbose:
        describe_state(state)
    return state


def apply_transformation(X, state, _prepared=None):
    """Apply a fitted state to any split. Never learns anything from X."""
    missing_cols = [c for c in state["input_columns"] if c not in X.columns]
    if missing_cols:
        raise KeyError(f"Input is missing columns seen in training: {missing_cols[:10]}")

    prepared = _prepared if _prepared is not None else _prepare(X, state)[0]
    result, indicators = {}, {}

    for col, s in prepared.items():
        if col in state["numeric"]:
            p = state["numeric"][col]
            v = s.astype("float64")
            if p["indicator"]:
                indicators[col + "__missing"] = v.isna().astype("float64")
            if p["low"] is not None:
                v = v.clip(p["low"], p["high"])
            if p["log"]:
                v = np.log1p(v)
            result[col] = v.fillna(p["median"])
        elif col in state["categorical"]:
            keep = state["categorical"][col]["keep"]
            text = s.astype("string")
            result[col] = text.where(text.isin(keep) | text.isna(), RARE)
        else:
            result[col] = s  # passthrough (empty-in-training columns, booleans, all-missing derived)

    result.update(indicators)
    out = pd.concat(result, axis=1)
    out.index = X.index

    expected = state.get("output_columns")
    if expected is not None and list(out.columns) != expected:
        raise ValueError("Output columns differ from the fitted output columns.")
    return out


def roles_table(state):
    """One row per input column: its role and why. Use it to audit the automatic decisions."""
    return pd.DataFrame({"role": state["roles"], "reason": state["reasons"]}).rename_axis("column")


def describe_state(state):
    """Print a short, human-readable summary of what fit_transformation decided."""
    roles, reasons = state["roles"], state["reasons"]
    by_role = {}
    for col, role in roles.items():
        by_role.setdefault(role, []).append(col)
    print(f"Input columns: {len(roles)}")
    for role in ("numeric_text", "numeric_code", "wind_direction", "special"):
        print(f"  {role} ({len(by_role.get(role, []))}): {by_role.get(role, [])}")
    text_codes = [c for c in by_role.get("categorical", []) if reasons[c].startswith("numeric text")]
    print(f"  numeric text kept as category ({len(text_codes)}): {text_codes}")
    if state["skipped_duplicates"]:
        print("Skipped because the information already exists:")
        for new, old in state["skipped_duplicates"].items():
            print(f"   {new:40s} duplicates {old}")
    if state["fallbacks"]:
        print(f"Kept (all derived features were duplicates): {state['fallbacks']}")
    logged = [c for c, p in state["numeric"].items() if p["log"]]
    print(f"log1p applied ({len(logged)}): {logged}")
    print(f"Missing indicators added: {sum(p['indicator'] for p in state['numeric'].values())}")
    before = sum(c["levels_before"] for c in state["categorical"].values())
    after = sum(len(c["keep"]) + 1 for c in state["categorical"].values())
    print(f"Categorical levels: {before} before rare-grouping -> {after} after")
    top = sorted(state["categorical"].items(), key=lambda kv: -kv[1]["levels_before"])[:8]
    for col, c in top:
        print(f"   {col:35s} {c['levels_before']:6d} -> {len(c['keep']) + 1:4d} levels")
    if "output_columns" in state:
        print(f"Output columns: {len(state['output_columns'])}")


def clone_state(state):
    """Deep copy (used by the leakage checks to prove apply() never modifies the state)."""
    return copy.deepcopy(state)


# Our correction (see results/transformation/findings.md): a lambda above 1 can never be
# reached, so the category duplicate check never skips a feature. This keeps crash_month,
# which the check had treated as a duplicate of weather_Month (missing when weather is unmatched).
# The numeric duplicate check is unchanged and still skips weather_obs_lag_minutes.
SELECTED_CONFIG = {"duplicate_partition_lambda": 1.01}
