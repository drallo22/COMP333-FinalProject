"""Cleaning rules for the final pipeline: fit on training predictors, apply to any split.

Moved unchanged from the cleaning section of notebooks/final_pipeline.ipynb so that
later stages and experiment notebooks can import them.
"""

# Adapted from Claude Sonnet 5.5's proposal with the prompt-log fixes.
import re, unicodedata
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
LATITUDE_COLUMN, LONGITUDE_COLUMN = 'latitude', 'longitude'
# Raw weather remarks may contain meaningful spacing, so no text rule edits them.
PROTECTED_TEXT_COLUMNS = {'weather_REM'}
SKIP_TEXT_NORMALIZATION = lambda c: c == 'location' or 'remark' in c.lower()
MIN_CASE_DOMINANCE = 0.6
_INVISIBLE_CHARACTERS = re.compile('[\u200b\u200c\u200d\u2060\ufeff]')


def _normalize_text(value):
    if not isinstance(value, str):
        return value
    value = _INVISIBLE_CHARACTERS.sub('', unicodedata.normalize('NFKC', value))
    return re.sub('\\s+', ' ', value).strip()


def _blank_string_mask(series):
    return (
        series.map(
            lambda value: isinstance(value, str)
            and value.strip() == ''
        ).astype(bool)
    )


def _clean_text_column(series, column, rules):
    original_dtype = series.dtype
    if column in rules['norm_cols']:
        series = series.map(_normalize_text)
    series = series.mask(_blank_string_mask(series))
    case_map = rules['variant_maps'].get(column)
    if case_map:
        series = series.map(
            lambda value: case_map.get(value, value)
            if isinstance(value, str)
            else value
        )
    return series.astype(original_dtype)


def _learn_case_variants(series, min_dominance):
    series = series[series.map(lambda v: isinstance(v, str))]
    if series.empty:
        return ({}, [])
    counts = series.value_counts()
    spellings = pd.DataFrame({'spelling': counts.index, 'n': counts.values})
    spellings['key'] = [spelling.casefold() for spelling in spellings['spelling']]
    spellings = spellings[spellings.groupby('key')['key'].transform('size') > 1]
    maps, report = {}, []
    for key, group in spellings.groupby('key', sort=True):
        group = group.sort_values(['n', 'spelling'], ascending=[False, True])
        canonical, dominance = (
            group['spelling'].iloc[0],
            group['n'].iloc[0] / group['n'].sum()
        )
        merged = bool(dominance >= min_dominance)
        if merged:
            for spelling in group['spelling'].iloc[1:]:
                maps[spelling] = canonical
        report.append({
            'key': key,
            'canonical': canonical,
            'dominance': float(dominance),
            'merged': merged,
            'spellings': dict(zip(group['spelling'], group['n']))
        })
    return (maps, report)


def fit_cleaning(X_train):
    text_columns = [
        column
        for column in X_train.columns
        if column not in PROTECTED_TEXT_COLUMNS
        and (
            is_object_dtype(X_train[column])
            or is_string_dtype(X_train[column])
        )
    ]
    normalized_columns = [
        column
        for column in text_columns
        if not SKIP_TEXT_NORMALIZATION(column)
    ]
    rules = {
        'text_cols': text_columns,
        'norm_cols': normalized_columns,
        'min_dominance': MIN_CASE_DOMINANCE,
        'variant_maps': {},
        'variant_report': {}
    }
    # Use training frequencies only; validation must not choose the spelling maps.
    for column in normalized_columns:
        series = X_train[column].map(_normalize_text)
        series = series.mask(_blank_string_mask(series))
        maps, report = _learn_case_variants(series, MIN_CASE_DOMINANCE)
        if report:
            rules['variant_report'][column] = report
        if maps:
            rules['variant_maps'][column] = maps
    return rules


def apply_cleaning(X, rules):
    cleaned = X.copy(deep=True)
    for column in rules['text_cols']:
        if column in cleaned.columns:
            cleaned[column] = _clean_text_column(cleaned[column], column, rules)
    if LATITUDE_COLUMN in cleaned.columns and LONGITUDE_COLUMN in cleaned.columns:
        latitude = pd.to_numeric(cleaned[LATITUDE_COLUMN], errors='coerce')
        longitude = pd.to_numeric(cleaned[LONGITUDE_COLUMN], errors='coerce')
        invalid_coordinates = (
            (latitude == 0)
            & (longitude == 0)
            | (latitude.abs() > 90)
            | (longitude.abs() > 180)
        )
        cleaned.loc[invalid_coordinates, [LATITUDE_COLUMN, LONGITUDE_COLUMN]] = np.nan
    return cleaned


def _align_match_flags(features, matched, name):
    assert matched.index.is_unique, f'{name}: duplicate crash_id'
    # Match flags use crash_id because their row order can differ after splitting.
    m = matched.reindex(features.index)
    assert m.notna().all(), f'{name}: {int(m.isna().sum())} crash_ids missing from the match Series'
    return m.astype(bool)


EXPECTED_TRAINING_AUDIT = {
    'rows': 59891,
    'road_unmatched': 9672,
    'weather_unmatched': 2007,
    'zero_pairs': 1332,
    'coord_both_missing': 546,
    'coord_unusable': 1878,
    'all_null_cols': 113,
    'dup_rows_all_predictors': 40
}
EXPECTED_MISSING_BY_MATCH = {
    'road_Posted_Speed_Limit_MPH': (9672, 17760),
    'road_AADT_Last_Actual': (9672, 15253),
    'weather_temperature': (2007, 1),
    'weather_wind_speed': (2007, 3068),
    'weather_relative_humidity': (2007, 1),
    'weather_visibility': (2007, 236),
    'weather_precipitation': (2007, 26662)
}


def verify_cleaning(
    features,
    rules,
    road_matched=None,
    weather_matched=None,
    train=False
):
    snapshot = features.copy(deep=True)
    cleaned = apply_cleaning(features, rules)
    pd.testing.assert_frame_equal(features, snapshot)
    pd.testing.assert_index_equal(cleaned.index, features.index)
    pd.testing.assert_index_equal(cleaned.columns, features.columns)
    pd.testing.assert_series_equal(cleaned.dtypes, features.dtypes)
    assert cleaned.index.is_unique and (not cleaned.index.hasnans)
    untouched = features.columns.difference(
        set(rules['text_cols'])
        | {LATITUDE_COLUMN, LONGITUDE_COLUMN}
    )
    pd.testing.assert_frame_equal(cleaned[untouched], features[untouched])
    # Frozen rules should not change data that is already cleaned.
    pd.testing.assert_frame_equal(apply_cleaning(cleaned, rules), cleaned)
    for column in PROTECTED_TEXT_COLUMNS & set(features.columns):
        assert column not in rules['text_cols'] and column not in rules['variant_maps']
        pd.testing.assert_series_equal(cleaned[column], features[column])
    assert all(
        source_spelling != target_spelling
        and source_spelling.casefold() == target_spelling.casefold()
        for case_map in rules['variant_maps'].values()
        for source_spelling, target_spelling in case_map.items()
    )
    assert all(
        not _blank_string_mask(cleaned[column]).any()
        for column in rules['text_cols']
    )
    if 'vehicle_type_code1' in features:
        mapping = rules['variant_maps'].get('vehicle_type_code1', {})
        assert 'PK' not in mapping and 'PK' not in mapping.values()
        assert (
            features['vehicle_type_code1'].eq('PK').sum()
            == cleaned['vehicle_type_code1'].eq('PK').sum()
        )
    if train:
        assert features.shape == (59891, 417) and features.isna().all().sum() == 113
        road_unmatched = ~_align_match_flags(features, road_matched, 'road')
        weather_unmatched = ~_align_match_flags(features, weather_matched, 'weather')
        assert (road_unmatched.sum(), weather_unmatched.sum()) == (9672, 2007)
        for column, expected in EXPECTED_MISSING_BY_MATCH.items():
            unmatched = (
                road_unmatched
                if column.startswith('road_')
                else weather_unmatched
            )
            assert (
                (
                    cleaned.loc[unmatched, column].isna().sum(),
                    cleaned.loc[~unmatched, column].isna().sum()
                )
                == expected
            )
        assert (
            (
                (features['latitude'] == 0)
                & (features['longitude'] == 0)
            ).sum()
            == 1332
        )
        assert features[['latitude', 'longitude']].isna().all(axis=1).sum() == 546
        assert cleaned[['latitude', 'longitude']].isna().any(axis=1).sum() == 1878
        assert not ((cleaned['latitude'] == 0) & (cleaned['longitude'] == 0)).any()
        for column, groups in rules['variant_report'].items():
            counts = cleaned[column].value_counts()
            for group in groups:
                if group['merged']:
                    assert (
                        counts.get(group['canonical'], 0)
                        == sum(group['spellings'].values())
                    )
                    assert all(
                        counts.get(spelling, 0) == 0
                        for spelling in group['spellings']
                        if spelling != group['canonical']
                    )
    return cleaned
