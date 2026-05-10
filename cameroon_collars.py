from __future__ import annotations

import csv
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

_COLLAR_PATTERN = re.compile(
    r"Elephant Research - (.+?) - Collar (\d+)\.csv", re.IGNORECASE
)

COLLAR_COLORS = {
    "73057": "#f97316",
    "87528": "#a855f7",
    "47792": "#22c55e",
    "14191": "#3b82f6",
    "14120": "#ef4444",
}


def _parse_file(path: Path) -> tuple[str, str, list[dict]]:
    m = _COLLAR_PATTERN.search(path.name)
    park = m.group(1).strip() if m else path.stem
    collar_id = m.group(2) if m else "unknown"

    # Cameroon land bounding box — excludes Gulf of Guinea ocean fixes
    LAT_MIN, LAT_MAX = 1.5, 13.5
    LON_MIN, LON_MAX = 8.5, 16.5

    points = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                lon = float(row["location-long"])
                lat = float(row["location-lat"])
                if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
                    continue
                points.append({
                    "lon": lon,
                    "lat": lat,
                    "timestamp": row.get("timestamp", ""),
                    "comment": row.get("comments", ""),
                })
            except (ValueError, KeyError):
                continue
    return park, collar_id, points


def collar_geojson_payload() -> dict:
    features = []

    for csv_path in sorted(DATA_DIR.glob("Elephant Research - * - Collar *.csv")):
        park, collar_id, points = _parse_file(csv_path)
        if not points:
            continue

        color = COLLAR_COLORS.get(collar_id, "#94a3b8")

        # LineString track
        coords = [[p["lon"], p["lat"]] for p in points]
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "collar_id": collar_id,
                "park": park,
                "color": color,
                "point_count": len(points),
                "layer": "track",
            },
        })

        # Latest position point
        last = points[-1]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [last["lon"], last["lat"]]},
            "properties": {
                "collar_id": collar_id,
                "park": park,
                "color": color,
                "last_seen": last["timestamp"],
                "layer": "position",
            },
        })

    collars = list({f["properties"]["collar_id"] for f in features})
    return {
        "type": "FeatureCollection",
        "features": features,
        "meta": {
            "collars": len(collars),
            "collar_ids": sorted(collars),
            "country": "Cameroon",
            "source": "Movebank GPS collar data",
        },
    }
