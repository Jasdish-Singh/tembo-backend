"""
Elephant migration & range overlays:
- ArcGIS Hub item → Feature Server layer 20 (African Elephant Range), queried for Kruger bbox.
- Movebank-style GPS corridors: demo GeoJSON (`data/movebank_kruger_corridors.geojson`) replaceable by real Movebank export.

Attribution: cite ArcGIS / service owner and Movebank in API `attributions` field.
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

from shapely import make_valid
from shapely.geometry import MultiLineString, Point, shape
from shapely.ops import unary_union

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

ARCGIS_LAYER_URL = (
    "https://services1.arcgis.com/cc7nIINtrZ67dyVJ/arcgis/rest/services/"
    "Landuse_Cover_VEC/FeatureServer/20/query"
)
# Kruger study extent (WGS84)
KRUGER_XMIN, KRUGER_YMIN = 31.0, -25.5
KRUGER_XMAX, KRUGER_YMAX = 32.1, -22.3

MOVEBANK_DEMO_PATH = DATA_DIR / "movebank_kruger_corridors.geojson"
ARCGIS_CACHE_FILE = CACHE_DIR / "arcgis_elephant_range_kruger.geojson"
CACHE_MAX_AGE_SEC = 86400 * 7


def _fetch_arcgis_geojson() -> dict:
    geom = {"xmin": KRUGER_XMIN, "ymin": KRUGER_YMIN, "xmax": KRUGER_XMAX, "ymax": KRUGER_YMAX, "spatialReference": {"wkid": 4326}}
    q = urllib.parse.urlencode(
        {
            "f": "geojson",
            "where": "1=1",
            "geometry": json.dumps(geom),
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "returnGeometry": "true",
            "outSR": "4326",
            "outFields": "*",
        }
    )
    req = urllib.request.Request(ARCGIS_LAYER_URL + "?" + q, headers={"User-Agent": "TemboProject/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def ensure_arcgis_range_geojson(force_refresh: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not force_refresh and ARCGIS_CACHE_FILE.is_file():
        age = time.time() - ARCGIS_CACHE_FILE.stat().st_mtime
        if age < CACHE_MAX_AGE_SEC:
            return json.loads(ARCGIS_CACHE_FILE.read_text(encoding="utf-8"))
    try:
        gj = _fetch_arcgis_geojson()
        ARCGIS_CACHE_FILE.write_text(json.dumps(gj), encoding="utf-8")
        return gj
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError):
        if ARCGIS_CACHE_FILE.is_file():
            return json.loads(ARCGIS_CACHE_FILE.read_text(encoding="utf-8"))
        return {"type": "FeatureCollection", "features": []}


@lru_cache(maxsize=1)
def elephant_range_geometry_union():
    gj = ensure_arcgis_range_geojson()
    polys: list = []
    for feat in gj.get("features", []):
        g = feat.get("geometry")
        if not g:
            continue
        try:
            geom = make_valid(shape(g))
        except Exception:
            continue
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            polys.append(geom)
        elif geom.geom_type == "GeometryCollection":
            for sub in geom.geoms:
                if sub.geom_type in ("Polygon", "MultiPolygon"):
                    polys.append(sub)
    if not polys:
        return None
    try:
        return unary_union(polys)
    except Exception:
        fixed = [p.buffer(0) for p in polys if not p.is_empty]
        return unary_union(fixed) if fixed else None


@lru_cache(maxsize=1)
def movebank_lines_union():
    path = MOVEBANK_DEMO_PATH
    if not path.is_file():
        return None
    gj = json.loads(path.read_text(encoding="utf-8"))
    lines: list = []
    for feat in gj.get("features", []):
        g = feat.get("geometry")
        if not g:
            continue
        geom = shape(g)
        if geom.geom_type == "LineString":
            lines.append(geom)
        elif geom.geom_type == "MultiLineString":
            lines.extend(geom.geoms)
    if not lines:
        return None
    return MultiLineString(lines) if len(lines) > 1 else lines[0]


def arcgis_range_alignment(lat: float, lon: float) -> float:
    """0–1: inside official range polygon ≈1, decays with distance outside (km-scale)."""
    u = elephant_range_geometry_union()
    if u is None:
        return 0.45
    p = Point(lon, lat)
    if u.contains(p) or u.touches(p):
        return 1.0
    dist_deg = u.distance(p)
    dist_km = dist_deg * 111.0 * math.cos(math.radians(lat))
    return float(max(0.05, math.exp(-dist_km / 120.0)))


def movebank_track_alignment(lat: float, lon: float) -> float:
    """0–1: proximity to Movebank-export-style collar corridor polylines (demo file)."""
    ml = movebank_lines_union()
    if ml is None:
        return 0.38
    p = Point(lon, lat)
    dist_deg = ml.distance(p)
    dist_km = dist_deg * 111.0 * math.cos(math.radians(lat))
    return float(max(0.08, math.exp(-dist_km / 22.0)))


def invalidate_migration_caches():
    elephant_range_geometry_union.cache_clear()
    movebank_lines_union.cache_clear()


MIGRATION_ATTRIBUTIONS: list[dict[str, str]] = [
    {
        "dataset": "African Elephant Range",
        "provider": "ArcGIS Feature Server (Landuse_Cover_VEC layer id 20)",
        "portal": str(ARCGIS_LAYER_URL),
        "notes": "Queried with Kruger bbox; cached under backend/cache. Hub catalog: hub.arcgis.com",
    },
    {
        "dataset": "GPS collar corridors (demo)",
        "provider": "Movebank-style GeoJSON placeholder — replace with real study export",
        "portal": "https://www.movebank.org/",
        "notes": "Kruger-representative tracks in data/movebank_kruger_corridors.geojson; cite studies from Movebank downloads.",
    },
    {
        "dataset": "African Elephant Database (IUCN)",
        "portal": "https://africanelephantdatabase.org/",
        "notes": "Range & population validation cross-check (offline license).",
    },
]


def public_overlay_payload() -> dict:
    gj_range = ensure_arcgis_range_geojson()
    gj_move = (
        json.loads(MOVEBANK_DEMO_PATH.read_text(encoding="utf-8"))
        if MOVEBANK_DEMO_PATH.is_file()
        else {"type": "FeatureCollection", "features": []}
    )
    return {
        "elephant_range_geojson": gj_range,
        "movebank_tracks_geojson": gj_move,
        "attributions": MIGRATION_ATTRIBUTIONS,
        "kruger_bbox": {"lon_min": KRUGER_XMIN, "lat_min": KRUGER_YMIN, "lon_max": KRUGER_XMAX, "lat_max": KRUGER_YMAX},
    }
