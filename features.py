"""The Tembo Project — grid, GIS helpers, patrol coverage, elephant-poaching priors, feature rows for inference."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point

from migration_data import arcgis_range_alignment
from migration_data import movebank_track_alignment

DATA_DIR = Path(__file__).resolve().parent / "data"

# Project scope: forecast risk for elephant ivory poaching (not general wildlife crime).
THREAT_FOCUS_SLUG = "elephant_ivory_poaching"
TARGET_SPECIES_LABEL = "African elephant (Loxodonta) — ivory-focused incidents"

LAT_MIN, LAT_MAX = 1.5, 13.5    # Cameroon: Lobeke NP → Waza/Kalamaloue NP
LON_MIN, LON_MAX = 8.0, 16.5   # Cameroon: Mt. Cameroon coast → Lobeke/Waza east
GRID_ROWS, GRID_COLS = 20, 20

lat_bins = np.linspace(LAT_MIN, LAT_MAX, GRID_ROWS + 1)
lon_bins = np.linspace(LON_MIN, LON_MAX, GRID_COLS + 1)


def coords_to_cell(lat: float, lon: float) -> tuple[int, int]:
    row = int(np.clip(np.searchsorted(lat_bins, lat) - 1, 0, GRID_ROWS - 1))
    col = int(np.clip(np.searchsorted(lon_bins, lon) - 1, 0, GRID_COLS - 1))
    return row, col


def cell_to_center(row: int, col: int) -> tuple[float, float]:
    lat = (lat_bins[row] + lat_bins[row + 1]) / 2
    lon = (lon_bins[col] + lon_bins[col + 1]) / 2
    return float(lat), float(lon)


def cell_bounds(row: int, col: int) -> tuple[list[float], list[float]]:
    south, north = lat_bins[row], lat_bins[row + 1]
    west, east = lon_bins[col], lon_bins[col + 1]
    return [[south, west], [north, east]]


def cell_id_str(row: int, col: int) -> str:
    return f"{row}_{col}"


@lru_cache(maxsize=1)
def load_water_points() -> list[tuple[float, float]]:
    path = DATA_DIR / "water_sources.geojson"
    if not path.is_file():
        return []
    gj = json.loads(path.read_text(encoding="utf-8"))
    pts: list[tuple[float, float]] = []
    for f in gj.get("features", []):
        g = f.get("geometry") or {}
        coords = g.get("coordinates")
        if g.get("type") == "Point" and coords and len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
            pts.append((lat, lon))
    return pts


def distance_to_water_km(lat: float, lon: float) -> float:
    pts = load_water_points()
    if not pts:
        return 25.0
    p = Point(lon, lat)
    rad = math_degrees_to_approx_km(1.0)
    best = float("inf")
    for wl, ww in pts:
        ddeg = math.hypot(lat - wl, lon - ww)
        best = min(best, ddeg * rad)
    return round(best, 3)


def math_degrees_to_approx_km(scale: float) -> float:
    """Rough scaling at equatorial latitudes for Cameroon (~7°N)."""
    return 111.0 * scale


@lru_cache(maxsize=1)
def load_patrol_zones() -> list[dict]:
    path = DATA_DIR / "patrol_zones.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def patrol_gap_score(hour: int, patrol_times_hhmm: list[str]) -> float:
    """Higher = weaker coverage at this hour (0 best patrolled .. 1 big gap)."""
    if not patrol_times_hhmm:
        return 0.95
    hours_covered = {int(pt.split(":")[0]) % 24 for pt in patrol_times_hhmm}
    if hour in hours_covered or ((hour + 1) % 24) in hours_covered:
        return 0.15
    if 22 <= hour or hour <= 3:
        return 0.85 if hour not in hours_covered else 0.2
    return 0.55


def cell_patrol_bundle(row: int, col: int, hour_of_day: int) -> tuple[float, str | None]:
    lat, lon = cell_to_center(row, col)
    best_zone: str | None = None
    best_dist = float("inf")
    best_gap = 0.5
    for z in load_patrol_zones():
        clat = z.get("center_lat")
        clon = z.get("center_lon")
        if clat is None or clon is None:
            continue
        dd = math.hypot(lat - float(clat), lon - float(clon))
        if dd < best_dist:
            best_dist = dd
            best_zone = z.get("zone_id")
            best_gap = patrol_gap_score(hour_of_day, z.get("patrol_times") or [])
    ranger_n = float(next((zz.get("ranger_count") or 1 for zz in load_patrol_zones() if zz.get("zone_id") == best_zone), 1))
    coverage = np.clip(ranger_n / 6.0, 0.05, 1.0)
    ranger_coverage_score = coverage * (1.0 - best_gap)
    return float(np.clip(ranger_coverage_score, 0.03, 0.98)), best_zone


def _filter_elephant_ivory_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Only rows that refer to elephants; supports TRAFFIC-style `species` column."""
    if df.empty:
        return df
    if "species" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    species = df["species"].astype(str).str.lower()
    mask = species.str.contains("elephant", na=False) | species.str.contains("loxodont", na=False)
    return df.loc[mask].reset_index(drop=True)


@lru_cache(maxsize=1)
def traffic_dataframe() -> pd.DataFrame:
    for name in ("traffic_incidents.csv", "traffic_incidents_sample.csv"):
        path = DATA_DIR / name
        if path.is_file():
            df = pd.read_csv(path)
            if "lat" in df.columns and "location_lat" not in df.columns:
                df = df.rename(columns={"lat": "location_lat", "lon": "location_lon"})
            return _filter_elephant_ivory_rows(df)
    return pd.DataFrame(columns=["date", "species", "location_lat", "location_lon"])


@lru_cache(maxsize=1)
def incident_stats_by_cell() -> tuple[dict[str, int], dict[str, str]]:
    df = traffic_dataframe()
    counts: dict[str, int] = {}
    last_date: dict[str, str] = {}
    if df.empty or "location_lat" not in df.columns:
        return counts, last_date
    for _, row in df.iterrows():
        try:
            r, c = coords_to_cell(float(row["location_lat"]), float(row["location_lon"]))
        except (ValueError, TypeError):
            continue
        cid = cell_id_str(r, c)
        counts[cid] = counts.get(cid, 0) + 1
        ds = str(row.get("date", ""))
        if ds > last_date.get(cid, ""):
            last_date[cid] = ds
    return counts, last_date


def seasonal_herd_compression(lat: float, month: int) -> float:
    """
    Dry-season herd compression on perennial water — complements GIS range & Movebank tracks.
    """
    if month not in (5, 6, 7, 8, 9):
        return float(max(0.2, min(1.0, (-lat - 23.8) / 2.5 + 0.32)))
    south_weight = (-lat - 22.9) / 2.8
    return float(np.clip(0.38 + south_weight * 0.92, 0.0, 1.0))


def compose_migration_score(lat: float, lon: float, month: int) -> tuple[float, float, float]:
    """Returns (combined 0–1, arcgis_alignment, movebank_alignment)."""
    seasonal = seasonal_herd_compression(lat, month)
    arcgis_a = arcgis_range_alignment(lat, lon)
    move_a = movebank_track_alignment(lat, lon)
    combined = float(np.clip(0.28 * seasonal + 0.36 * arcgis_a + 0.36 * move_a, 0.0, 1.0))
    return combined, arcgis_a, move_a


def get_market_demand_index(when: datetime) -> float:
    """Proxy for ivory demand pulses (festive / East Asia gift cycles — hackathon shorthand)."""
    m, d = when.month, when.day
    spikes = [(1, 29, 0.38), (2, 17, 0.48)]
    base = 0.25 + 0.12 * math.sin(math.pi * when.timetuple().tm_yday / 183.0)
    for ms, dd, bump in spikes:
        if m == ms and dd - 14 <= d <= dd + 14:
            base = max(base, bump)
    return float(np.clip(base, 0.0, 1.0))


def get_days_since_last_incident(cell_id: str, when: datetime) -> int:
    _, last_by = incident_stats_by_cell()
    if cell_id not in last_by:
        return 730
    try:
        last = datetime.strptime(last_by[cell_id][:10], "%Y-%m-%d")
        return max(0, (when.date() - last.date()).days)
    except ValueError:
        return 730


def get_historical_count(cell_id: str) -> int:
    counts, _ = incident_stats_by_cell()
    return int(counts.get(cell_id, 0))


@dataclass
class FeatureSnapshot:
    eis_cloud: float
    eis_precip: float
    eis_wind: float
    eis_temp: float
    eis_clim: float
    eis_ndvi: float
    moon_illumination: float
    moon_phase: str


def build_feature_dict(
    row: int,
    col: int,
    snapshot: FeatureSnapshot,
    when: datetime,
    hour_offset: int = 0,
) -> dict:
    lat, lon = cell_to_center(row, col)
    cid = cell_id_str(row, col)
    patrol_cov, patrol_zone_id = cell_patrol_bundle(row, col, when.hour)
    hours_night_boost = when.hour >= 22 or when.hour <= 3
    mig, arcgis_a, move_a = compose_migration_score(lat, lon, when.month)
    base_td = abs(snapshot.eis_temp - snapshot.eis_clim)
    temp_delta = float(
        np.clip(base_td + 0.48 * abs(math.sin(math.pi * int(hour_offset) / 12.0)), 0.0, 18.0)
    )
    return {
        "cell_id": cid,
        "row": row,
        "col": col,
        "lat": lat,
        "lon": lon,
        "patrol_zone_id": patrol_zone_id,
        "cloud_cover_pct": snapshot.eis_cloud,
        "moon_illumination": snapshot.moon_illumination,
        "moon_phase": snapshot.moon_phase,
        "is_rain": 1 if snapshot.eis_precip > 0.5 else 0,
        "wind_speed_kph": snapshot.eis_wind,
        "temp_delta": temp_delta,
        "ndvi_score": snapshot.eis_ndvi,
        "distance_to_water_km": distance_to_water_km(lat, lon),
        "migration_score": mig,
        "arcgis_elephant_range_alignment": arcgis_a,
        "movebank_track_proximity": move_a,
        "forecast_offset_hours": int(hour_offset),
        "ranger_coverage": patrol_cov,
        "hour_of_day": when.hour,
        "is_weekend": 1 if when.weekday() >= 5 else 0,
        "night_hours": 1 if hours_night_boost else 0,
        "days_since_last_incident": get_days_since_last_incident(cid, when),
        "historical_incident_count": get_historical_count(cid),
        "market_demand_index": get_market_demand_index(when),
    }


def build_grid_at_hour(snapshot: FeatureSnapshot, hour_offset: int) -> tuple[datetime, list[dict]]:
    now = datetime.now().replace(second=0, microsecond=0)
    when = now + timedelta(hours=int(hour_offset))
    hoff = int(hour_offset)
    feats: list[dict] = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            feats.append(build_feature_dict(row, col, snapshot, when, hour_offset=hoff))
    return when, feats
