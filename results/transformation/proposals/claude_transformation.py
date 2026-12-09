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
    2. learned step         uses only numbers stored in `state` during fit
                            (medians, clip bounds, which categories are frequent ...).

Because step 1 is row-by-row and step 2 only reads `state`, transforming one validation
row gives exactly the same result as transforming it inside the whole validation set.
That is the property that rules out leakage from validation (see checks.py).
The target y is never used.

Works with Python 3.9+, pandas 1.5+/2.x/3.x, numpy 1.2x/2.x.
"""

import copy
import re

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------
# Configuration. A dict (key -> value mapping) so you can override single entries:
#     fit_transformation(X_train, config={"min_category_count": 50})
# ----------------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # a category seen fewer times than this in training is replaced by "__RARE__"
    "min_category_count": 30,
    # a text column is "numeric text" if at least this share of its non-missing values parse as numbers
    "numeric_parse_share": 0.95,
    # numeric text with this many distinct values or fewer stays a category (one-hot is more flexible)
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
}

RARE = "__RARE__"

# Column names that hold identifiers / codes even when their values are numbers.
CODE_NAME_PATTERN = re.compile(
    r"(code|quality|source|flag|zip|_id$|^id$|_(year|month|day|hour|minute)$)", re.IGNORECASE
)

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


# ==================================================================================
# Small helpers
# ==================================================================================
def _to_text(s):
    """Return the Series as pandas 'string' dtype, upper-cased, trimmed, with '' -> <NA>."""
    s = s.astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    return s.mask(s == "")


def _to_float(s):
    """Parse anything (numbers, numeric text) to float64; unparsable values become NaN."""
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


def _is_datetime(s):
    return pd.api.types.is_datetime64_any_dtype(s)


def _to_utc(s):
    """Any datetime-like Series (tz-aware, naive-assumed-UTC, or text) -> tz-aware UTC."""
    return pd.to_datetime(s, errors="coerce", utc=True)


# ==================================================================================
# Step 0 (fit only): decide the role of every input column
# ==================================================================================
def _decide_roles(X, cfg):
    roles, report = {}, {"numeric_text_as_number": [], "numeric_text_as_code": [], "numeric_as_code": []}
    special = set(TIME_COLUMNS + WEATHER_TIME_COLUMNS + [LOCATION_COLUMN, WEATHER_REMARKS_COLUMN])

    for col in X.columns:
        s = X[col]
        if s.isna().all():
            roles[col] = "passthrough"          # empty in training: the model drops it anyway
        elif col in special:
            roles[col] = "special"
        elif pd.api.types.is_bool_dtype(s):
            roles[col] = "passthrough"          # one-hot of True/False/__MISSING__ is already ideal
        elif _is_datetime(s):
            roles[col] = "datetime_other"
        elif pd.api.types.is_numeric_dtype(s):
            if CODE_NAME_PATTERN.search(col):
                roles[col] = "numeric_code"     # e.g. zip_code 11208.0 -> "11208"
                report["numeric_as_code"].append(col)
            else:
                roles[col] = "numeric"
        else:
            text = _to_text(s).dropna()
            parsed = _to_float(text)
            share = parsed.notna().mean()
            if share >= cfg["numeric_parse_share"]:
                n_levels = parsed.nunique()
                if CODE_NAME_PATTERN.search(col) or n_levels <= cfg["max_levels_kept_as_category"]:
                    roles[col] = "categorical"
                    report["numeric_text_as_code"].append(col)
                else:
                    roles[col] = "numeric_text"
                    report["numeric_text_as_number"].append(col)
            else:
                roles[col] = "categorical"

        # wind direction is circular -> replaced by sin/cos later
        if roles[col] in ("numeric", "numeric_text") and WIND_DIRECTION_PATTERN.search(col):
            roles[col] = "wind_direction"
    return roles, report


# ==================================================================================
# Step 1 (fit AND apply): deterministic, row-by-row preparation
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
    weekday = local.dt.dayofweek.astype("float64")
    weekend = (weekday >= 5).to_numpy()

    from pandas.tseries.holiday import USFederalHolidayCalendar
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
    """Replace the weather observation timestamps with |observation - crash| in minutes."""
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
    tokens = rem.astype(object).where(~missing, "").str.findall(WX_TOKEN).str.join(" ")
    tokens = tokens.astype("string")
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


def _prepare(X, state):
    """Deterministic conversions. Returns a dict {column name: Series}, in output order."""
    cfg, roles = state["config"], state["roles"]
    out = {}

    for col in state["input_columns"]:
        role = roles[col]
        s = X[col]

        if role == "passthrough":
            out[col] = s
        elif role == "special":
            continue  # handled below
        elif role == "datetime_other":
            out[col + "_days_since_2025"] = (
                (_to_utc(s) - pd.Timestamp("2025-01-01", tz="UTC")).dt.total_seconds() / 86400.0)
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
                out.update(_wind_direction(v, col))
                continue
            if HEIGHT_PATTERN.search(col) and col.lower().startswith("weather_"):
                unlimited = v == UNLIMITED_HEIGHT
                if state["fit_info"].get(col + "_has_unlimited", False):
                    out[col + "_unlimited"] = _bool_to_float(unlimited, v.isna())
                v = v.mask(unlimited, state["fit_info"].get(col + "_unlimited_cap", np.nan))
            out[col] = v
        elif role == "categorical":
            text = _to_text(s)
            if col in STREET_COLUMNS:
                text = _normalize_street(text)
                out[col] = text
                out[col + "_type"] = _first_match_group(text, STREET_TYPES)
            elif VEHICLE_PATTERN.search(col):
                out[col] = text
                out[col + "_group"] = _first_match_group(text, VEHICLE_GROUPS)
            else:
                out[col] = text

    present = set(state["input_columns"])
    if any(c in present for c in TIME_COLUMNS):
        out.update(_time_features(X, cfg))
    if any(c in present for c in WEATHER_TIME_COLUMNS):
        out.update(_weather_lag(X, cfg))
    if LOCATION_COLUMN in present and roles[LOCATION_COLUMN] == "special":
        out.update(_location_grid(X, cfg))
    if WEATHER_REMARKS_COLUMN in present and roles[WEATHER_REMARKS_COLUMN] == "special":
        out.update(_weather_remark_flags(X, cfg))
    return out


# ==================================================================================
# Public API
# ==================================================================================
def fit_transformation(X_train, config=None, verbose=True):
    """Learn every transformation parameter from the TRAINING predictors only (no target)."""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})

    roles, report = _decide_roles(X_train, cfg)
    state = {"config": cfg, "input_columns": list(X_train.columns), "roles": roles,
             "fit_info": {}, "numeric": {}, "categorical": {}, "report": report}

    # Learn the cap used for NOAA's 22000 "unlimited" code (largest real height in training).
    for col, role in roles.items():
        if role in ("numeric", "numeric_text") and HEIGHT_PATTERN.search(col) and col.lower().startswith("weather_"):
            v = _to_float(X_train[col]).mask(lambda x: x.isin(WEATHER_MISSING_SENTINELS))
            has_unlimited = bool((v == UNLIMITED_HEIGHT).any())
            state["fit_info"][col + "_has_unlimited"] = has_unlimited
            real = v[v != UNLIMITED_HEIGHT].dropna()
            state["fit_info"][col + "_unlimited_cap"] = float(real.max()) if (has_unlimited and len(real)) else UNLIMITED_HEIGHT

    prepared = _prepare(X_train, state)
    low_q, high_q = cfg["clip_quantiles"]
    seen_missing_patterns = set()  # avoid identical "__missing" columns (e.g. wind sin and cos)

    for col, s in prepared.items():
        if col in roles and roles[col] == "passthrough":
            continue
        if pd.api.types.is_numeric_dtype(s):
            v = s.astype("float64")
            nonnull = v.dropna()
            if nonnull.empty:
                continue  # stays all-missing; model drops it
            p = {"indicator": bool(v.isna().mean() >= cfg["missing_indicator_min_share"]),
                 "low": None, "high": None, "log": False}
            if p["indicator"]:
                pattern = v.isna().to_numpy().tobytes()   # the 0/1 missing pattern as bytes
                if pattern in seen_missing_patterns:
                    p["indicator"] = False
                seen_missing_patterns.add(pattern)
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
        raise KeyError("Input is missing columns seen in training: %s" % missing_cols[:10])

    prepared = _prepared if _prepared is not None else _prepare(X, state)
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
    if expected is not None:
        if list(out.columns) != expected:
            raise ValueError("Output columns differ from the fitted output columns.")
    return out


def describe_state(state):
    """Print a short, human-readable summary of what fit_transformation decided."""
    r, roles = state["report"], state["roles"]
    count = lambda name: sum(1 for v in roles.values() if v == name)  # noqa: E731
    print("Input columns: %d (passthrough %d, special %d)" % (
        len(roles), count("passthrough"), count("special")))
    print("Numeric text -> number (%d): %s" % (len(r["numeric_text_as_number"]), r["numeric_text_as_number"]))
    print("Numeric text kept as code (%d)" % len(r["numeric_text_as_code"]))
    print("Numeric dtype -> code (%d): %s" % (len(r["numeric_as_code"]), r["numeric_as_code"]))
    print("Wind direction -> sin/cos: %s" % [c for c, v in roles.items() if v == "wind_direction"])
    logged = [c for c, p in state["numeric"].items() if p["log"]]
    print("log1p applied (%d): %s" % (len(logged), logged))
    print("Missing indicators added: %d" % sum(p["indicator"] for p in state["numeric"].values()))
    before = sum(c["levels_before"] for c in state["categorical"].values())
    after = sum(len(c["keep"]) + 1 for c in state["categorical"].values())
    print("Categorical levels: %d before rare-grouping -> %d after" % (before, after))
    top = sorted(state["categorical"].items(), key=lambda kv: -kv[1]["levels_before"])[:8]
    for col, c in top:
        print("   %-35s %6d -> %4d levels" % (col, c["levels_before"], len(c["keep"]) + 1))
    if "output_columns" in state:
        print("Output columns: %d" % len(state["output_columns"]))


def clone_state(state):
    """Deep copy (used by the leakage checks to prove apply() never modifies the state)."""
    return copy.deepcopy(state)
