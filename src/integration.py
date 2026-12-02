"""Build the selected NYC 2025 collision integration (refined Experiment C)."""

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely


def integrate_collisions(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load the project snapshots and return one integrated row per collision."""
    raw = Path(raw_dir)

    def single_file(folder):
        files = sorted((raw / folder).glob("*.parquet"))
        if len(files) != 1:
            raise ValueError(f"Expected one Parquet file in {raw / folder}, found {len(files)}")
        return files[0]

    crashes = pd.read_parquet(single_file("crashes"))
    boroughs = gpd.read_parquet(single_file("boroughs"))
    roads = gpd.read_parquet(single_file("roadways"))
    weather_files = sorted((raw / "nyc_weather").glob("*.parquet"))
    if not weather_files:
        raise FileNotFoundError(f"No weather Parquet files found in {raw / 'nyc_weather'}")
    weather = pd.concat([pd.read_parquet(path) for path in weather_files], ignore_index=True)
    assert crashes["crash_id"].notna().all() and crashes["crash_id"].is_unique
    assert roads["OBJECTID"].is_unique
    assert not weather.duplicated(["STATION", "DATE"]).any()

    nyc_counties = ["Bronx", "Kings", "New York", "Queens", "Richmond"]
    nyc_roads = roads.loc[roads["County_Name"].isin(nyc_counties)].to_crs(32618)
    valid = (
        crashes["latitude"].between(-90, 90) & crashes["longitude"].between(-180, 180)
        & crashes["latitude"].ne(0) & crashes["longitude"].ne(0)
    )
    points = gpd.GeoDataFrame(
        index=crashes.index[valid],
        geometry=gpd.points_from_xy(
            crashes.loc[valid, "longitude"], crashes.loc[valid, "latitude"]
        ),
        crs=4326,
    ).to_crs(32618)

    borough_hits = gpd.sjoin(
        points.to_crs(boroughs.crs), boroughs[["borocode", "boroname", "geometry"]],
        predicate="intersects",
    )
    borough_counts = borough_hits.index.value_counts().reindex(crashes.index, fill_value=0)
    borough_match = (
        borough_hits.loc[~borough_hits.index.duplicated(keep=False), ["borocode", "boroname"]]
        .add_prefix("spatial_").reindex(crashes.index)
    )
    borough_match["borough_candidate_count"] = borough_counts

    weather_match = _match_weather(crashes, points, weather)
    roadway_match = _match_roads(crashes, points, nyc_roads, valid)
    return crashes.join([borough_match, weather_match, roadway_match], validate="one_to_one")


def _comparison_name(names):
    names = names.str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
    return names.mask(names.eq(""))


def _normalized_street(names):
    names = _comparison_name(names)
    names = names.str.replace(".", "", regex=False).str.replace("'", "", regex=False)
    names = names.str.replace(r"[^A-Z0-9]+", " ", regex=True).str.strip()
    names = names.str.replace(r"\b(\d+)(?:ST|ND|RD|TH)\b", r"\1", regex=True)
    directions = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}
    names = names.str.replace(
        r"^(NORTH|SOUTH|EAST|WEST) (?=\d)", lambda m: directions[m[1]] + " ", regex=True
    )
    names = names.str.replace(
        r" (?<= )(NORTH|SOUTH|EAST|WEST)$", lambda m: " " + directions[m[1]], regex=True
    )
    suffixes = {
        "AVENUE": "AVE", "AV": "AVE", "STREET": "ST", "ROAD": "RD", "BOULEVARD": "BLVD",
        "DRIVE": "DR", "PLACE": "PL", "COURT": "CT", "LANE": "LN", "TERRACE": "TER",
        "PARKWAY": "PKWY", "PKY": "PKWY", "EXPRESSWAY": "EXP", "EXPWY": "EXP",
        "HIGHWAY": "HWY", "TURNPIKE": "TPKE", "SQUARE": "SQ",
    }
    return names.str.replace(
        r"\b([A-Z]+)(?=(?: [NSEW])?$)", lambda m: suffixes.get(m[1], m[1]), regex=True
    ).mask(lambda s: s.eq(""))


@lru_cache(maxsize=None)
def _street_signature(name):
    tokens = name.split()
    directions = dict(zip(("NORTH", "SOUTH", "EAST", "WEST"), "NSEW"))
    first = directions.get(tokens[0], tokens[0])
    last = directions.get(tokens[-1], tokens[-1])
    outer_directions = (first if first in "N S E W".split() else None,
                        last if last in "N S E W".split() else None)
    suffix = tokens[-2] if outer_directions[1] and len(tokens) > 1 else tokens[-1]
    road_types = {"AVE", "ST", "RD", "BLVD", "DR", "PL", "CT", "LN", "TER",
                  "PKWY", "EXP", "HWY", "TPKE", "SQ"}
    numbers = tuple(re.findall(r"\d+", name))
    return "".join(tokens), numbers, outer_directions, suffix if suffix in road_types else None


def _fuzzy_score(reported, inventory):
    left, left_numbers, left_direction, left_type = _street_signature(reported)
    right, right_numbers, right_direction, right_type = _street_signature(inventory)
    if (min(len(left), len(right)) < 8 or left_numbers != right_numbers
        or left_direction != right_direction
        or (left_type and right_type and left_type != right_type)):
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def _match_weather(crashes, points, weather):
    weather["observation_utc"] = pd.to_datetime(weather["DATE"], utc=True)
    weather_fields = ["temperature", "wind_speed", "relative_humidity", "visibility", "precipitation"]
    station_coverage = (
        weather.loc[weather["observation_utc"].dt.year.eq(2025)]
        .set_index("STATION")[weather_fields].notna().groupby(level=0).mean()
    )
    station_coverage["mean_coverage"] = station_coverage.mean(axis=1)
    station_coverage = station_coverage.sort_index().sort_values(
        "mean_coverage", ascending=False, kind="stable"
    )
    primary = station_coverage.head(3).index

    stations = weather.loc[weather["STATION"].isin(primary), [
        "STATION", "LONGITUDE", "LATITUDE"
    ]].drop_duplicates()
    assert stations["STATION"].is_unique
    stations = gpd.GeoDataFrame(
        stations[["STATION"]],
        geometry=gpd.points_from_xy(stations["LONGITUDE"], stations["LATITUDE"]),
        crs=4326,
    ).to_crs(32618)
    nearest_station = gpd.sjoin_nearest(
        points, stations, distance_col="weather_station_distance_m"
    ).sort_values("STATION")
    station_assignment = nearest_station.loc[
        ~nearest_station.index.duplicated(), ["STATION", "weather_station_distance_m"]
    ].rename(columns={"STATION": "weather_assigned_station"}).reindex(crashes.index)

    local_time = pd.to_datetime(crashes["crash_date"].str[:10] + " " + crashes["crash_time"])
    strict_time = local_time.dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    standard_time = local_time.dt.tz_localize(
        "America/New_York", ambiguous=False, nonexistent="NaT"
    )
    dst_status = pd.Series("ordinary", index=crashes.index)
    dst_status.loc[strict_time.isna() & standard_time.notna()] = "ambiguous fall hour"
    dst_status.loc[standard_time.isna()] = "nonexistent spring hour"

    weather_reports = weather.loc[weather["STATION"].isin(primary)].add_prefix("weather_")
    weather_reports = weather_reports.sort_values("weather_observation_utc")
    assignment = station_assignment.copy()
    assignment["weather_used_fallback"] = False
    assignment["crash_utc"] = strict_time.dt.tz_convert("UTC")
    assignment["crash_dst_status"] = dst_status

    eligible = assignment.dropna(subset=["weather_assigned_station", "crash_utc"])
    matched = pd.merge_asof(
        eligible.reset_index(names="collision_row").sort_values("crash_utc"),
        weather_reports,
        left_on="crash_utc", right_on="weather_observation_utc",
        left_by="weather_assigned_station", right_by="weather_STATION",
        direction="backward", tolerance=pd.Timedelta(minutes=90),
    ).set_index("collision_row")
    result = assignment.join(matched[weather_reports.columns], validate="one_to_one")
    result["weather_age_min"] = (
        result["crash_utc"] - result["weather_observation_utc"]
    ).dt.total_seconds() / 60
    return result


def _match_roads(crashes, points, nyc_roads, valid):
    # Preserve the existing count of exact nearest-road ties for diagnostics.
    road_geometries = nyc_roads[["OBJECTID", "Id", "Roadway_Name", "geometry"]]
    nearest_roads = gpd.sjoin_nearest(points, road_geometries, max_distance=50)
    candidate_count = nearest_roads.index.value_counts().reindex(crashes.index, fill_value=0)
    reported_street = _comparison_name(crashes["on_street_name"]).fillna(
        _comparison_name(crashes["off_street_name"]).where(
            _comparison_name(crashes["cross_street_name"]).isna()
        )
    )

    address_street = _comparison_name(crashes["off_street_name"]).where(
        _comparison_name(crashes["cross_street_name"]).isna()
    ).str.replace(r"^\d+[A-Z]?(?:\s*-\s*\d+[A-Z]?)?\s+", "", regex=True)
    crash_street_key = _normalized_street(crashes["on_street_name"]).fillna(
        _normalized_street(address_street)
    )

    candidates = gpd.sjoin(
        points, road_geometries,
        predicate="dwithin", distance=50,
    )
    candidates["road_distance_m"] = shapely.distance(
        candidates.geometry.array, nyc_roads.geometry.loc[candidates["index_right"]].array
    )
    candidates = candidates.drop(columns=["geometry", "index_right"]).reset_index(
        names="collision_row"
    )
    candidates["reported_key"] = candidates["collision_row"].map(crash_street_key)
    candidates["road_key"] = _normalized_street(candidates["Roadway_Name"])
    candidates["name_agrees"] = candidates["reported_key"].eq(candidates["road_key"]) & (
        candidates["reported_key"].notna() & candidates["road_key"].notna()
    )

    nearby_count = candidates["collision_row"].value_counts().reindex(crashes.index, fill_value=0)

    # Keep the distance-only rule for records without a primary street name.
    unnamed = candidates.loc[candidates["reported_key"].isna()].sort_values(
        ["road_distance_m", "OBJECTID"]
    ).drop_duplicates(["collision_row", "Id"])
    nearest_unnamed = unnamed.drop_duplicates("collision_row").set_index("collision_row")
    next_unnamed = unnamed.groupby("collision_row").nth(1).set_index("collision_row")
    unnamed_lead = next_unnamed["road_distance_m"] - nearest_unnamed["road_distance_m"]
    selected_unnamed = nearest_unnamed.loc[
        nearest_unnamed["road_distance_m"].le(10) & (unnamed_lead.isna() | unnamed_lead.ge(10))
    ]

    # Exact normalized names take priority over fuzzy candidates.
    exact = candidates.loc[candidates["name_agrees"]].assign(name_score=1.0)
    fuzzy = candidates.loc[
        candidates["reported_key"].notna() & candidates["road_key"].notna()
        & ~candidates["collision_row"].isin(exact["collision_row"])
    ].copy()
    pairs = fuzzy[["reported_key", "road_key"]].drop_duplicates()
    pairs["name_score"] = [
        _fuzzy_score(reported, inventory)
        for reported, inventory in pairs.itertuples(index=False, name=None)
    ]
    fuzzy = fuzzy.merge(
        pairs.loc[pairs["name_score"].ge(0.90)],
        on=["reported_key", "road_key"], validate="many_to_one",
    )

    name_candidates = pd.concat([exact, fuzzy], ignore_index=True)
    top_score = name_candidates.groupby("collision_row")["name_score"].transform("max")
    close_names = name_candidates.loc[name_candidates["name_score"].ge(top_score - 0.04)]
    name_conflicts = close_names.groupby("collision_row")["road_key"].nunique().loc[lambda x: x.gt(1)].index
    winning_name = name_candidates.loc[
        name_candidates["name_score"].eq(top_score)
        & ~name_candidates["collision_row"].isin(name_conflicts)
    ].sort_values(["road_distance_m", "OBJECTID"])

    equivalence_fields = [
        "Posted_Speed_Limit_MPH", "AADT_Current_Estimate", "Roadway_Type",
        "Roadway_Feature", "Direction_Code", "Functional_Class_Code",
        "Pavement_Type_Code", "One_Way",
    ]
    winning_name = winning_name.join(
        nyc_roads.set_index("OBJECTID")[equivalence_fields], on="OBJECTID", validate="many_to_one"
    )
    distinct_options = winning_name.drop_duplicates(["collision_row", "Id"]).drop_duplicates(
        ["collision_row", "road_key", *equivalence_fields]
    )
    best_named = distinct_options.drop_duplicates("collision_row").set_index("collision_row").copy()
    next_named = distinct_options.groupby("collision_row").nth(1).set_index("collision_row")
    best_named["distance_lead_m"] = next_named["road_distance_m"] - best_named["road_distance_m"]
    clear_named = best_named["distance_lead_m"].isna() | best_named["distance_lead_m"].ge(5)
    selected_named = best_named.loc[clear_named]

    refined_status = pd.Series("unusable coordinates", index=crashes.index)
    refined_status.loc[valid] = "no road within 50 m"
    refined_status.loc[nearest_unnamed.index] = "insufficient distance evidence without name"
    refined_status.loc[selected_unnamed.index] = "matched by distance alone"
    refined_status.loc[valid & nearby_count.gt(0) & crash_street_key.notna()] = (
        "no strong street-name match"
    )
    refined_status.loc[name_conflicts] = "competing fuzzy names"
    refined_status.loc[best_named.index] = "close same-name segments with different attributes"
    refined_status.loc[selected_named.index] = "matched by strong fuzzy name"
    refined_status.loc[selected_named.index[selected_named["name_agrees"]]] = (
        "matched by exact normalized name"
    )

    selected = pd.concat([
        selected_named[["OBJECTID", "road_distance_m", "name_score"]],
        selected_unnamed[["OBJECTID", "road_distance_m"]],
    ]).rename(columns={"OBJECTID": "road_OBJECTID", "name_score": "road_name_similarity"})
    refined_roads = selected.reindex(crashes.index).join(
        nyc_roads.drop(columns="geometry").set_index("OBJECTID").add_prefix("road_"),
        on="road_OBJECTID", validate="many_to_one",
    )
    refined_roads["road_candidate_count"] = candidate_count
    refined_roads["road_candidates_within_50m"] = nearby_count
    refined_roads["road_unresolved_tie"] = candidate_count.gt(1) & refined_roads["road_OBJECTID"].isna()
    refined_roads["road_match_status"] = refined_status
    raw_name = _comparison_name(refined_roads["road_Roadway_Name"])
    refined_roads["road_name_agrees"] = reported_street.eq(raw_name).astype("boolean").where(
        reported_street.notna() & raw_name.notna()
    )
    return refined_roads
