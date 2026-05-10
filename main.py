from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from eis_client import fetch_eis_bundle
from features import THREAT_FOCUS_SLUG
from features import TARGET_SPECIES_LABEL
from features import FeatureSnapshot
from features import build_grid_at_hour
from features import cell_bounds
from features import cell_id_str
from features import cell_to_center
from features import GRID_ROWS
from features import GRID_COLS
from inference_metrics import confidence_bundle
from moon_client import fetch_moon_bundle
from migration_data import ensure_arcgis_range_geojson
from migration_data import invalidate_migration_caches
from migration_data import public_overlay_payload
from predict import load_model
from predict import predict_rows
from predict import risk_label
from predict import top_factors_for
from watsonx_client import generate_ranger_briefing
from cameroon_collars import collar_geojson_payload

load_dotenv()

PRODUCT_NAME = "The Tembo Project"
PRODUCT_TAGLINE = "AI-Powered Predictive Conservation Intelligence"
PRODUCT_DESCRIPTION = (
    "Operational conservation intelligence API: predictive elephant poaching risk heat maps "
    "(72h horizons), ranger prioritization feeds, Watson ML / AutoAI-ready model slot, IBM EIS weather "
    "and environmental proxies, citizen-science-aligned data contracts."
)


@lru_cache(maxsize=1)
def cfg() -> dict:
    return {
        "ibm_key": os.getenv("IBM_EIS_API_KEY") or "",
        "ibm_base": os.getenv("IBM_EIS_BASE_URL") or "https://api.weather.com",
        "moon_url": os.getenv("MOON_API_URL") or "https://api.farmsense.net/v1/moonphases",
        "model_path": os.getenv("MODEL_PATH") or "./model/autoai_pipeline.pkl",
    }


def build_snapshot_now() -> FeatureSnapshot:
    c = cfg()
    e = fetch_eis_bundle(c["ibm_key"] or None, c["ibm_base"])
    moon = fetch_moon_bundle(c["moon_url"], datetime.now())

    return FeatureSnapshot(
        eis_cloud=float(e["cloud_cover_pct"]),
        eis_precip=float(e["precip_rate_mm_h"]),
        eis_wind=float(e["wind_speed_kph"]),
        eis_temp=float(e["temp_c"]),
        eis_clim=float(e["climatology_temp_c"]),
        eis_ndvi=float(e["ndvi_score"]),
        moon_illumination=float(moon["illumination"]),
        moon_phase=str(moon["phase"]),
    )


SNAPSHOT_CACHE: FeatureSnapshot | None = None


def get_snapshot() -> FeatureSnapshot:
    global SNAPSHOT_CACHE

    if SNAPSHOT_CACHE is None:
        SNAPSHOT_CACHE = build_snapshot_now()

    return SNAPSHOT_CACHE


app = FastAPI(
    title=f"{PRODUCT_NAME} API",
    description=PRODUCT_DESCRIPTION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def home():
    return {
        "status": "running",
        "product": PRODUCT_NAME,
        "tagline": PRODUCT_TAGLINE,
    }


@app.get("/health")
async def health():
    return {
        "status": "tembo-operational-core",
        "product": PRODUCT_NAME,
        "tagline": PRODUCT_TAGLINE,
        "grid": "50x50",
        "threat_focus": THREAT_FOCUS_SLUG,
        "target_species": TARGET_SPECIES_LABEL,
        "ibm": [
            "IBM Environmental Intelligence Suite",
            "Watson ML / AutoAI-ready model pipeline",
            "IBM Cloud API host",
            "watsonx.ai assistive ops analytics roadmap",
        ],
    }


@app.get("/weather")
async def get_weather():
    snap = get_snapshot()
    moon_pct = snap.moon_illumination
    moon_label = snap.moon_phase if isinstance(snap.moon_phase, str) else f"{int(moon_pct * 100)}% illuminated"
    condition = (
        "Overcast" if snap.eis_cloud >= 80
        else "Mostly cloudy" if snap.eis_cloud >= 50
        else "Partly cloudy" if snap.eis_cloud >= 20
        else "Clear"
    )
    return {
        "condition": condition,
        "temp_c": round(snap.eis_temp, 1),
        "rain_mm": round(snap.eis_precip, 1),
        "wind_speed_kmh": round(snap.eis_wind, 1),
        "humidity_pct": 65,
        "cloud_cover_pct": round(snap.eis_cloud, 1),
        "moon_phase": round(moon_pct, 3),
        "moon_label": moon_label,
    }


@app.get("/predict")
async def get_predictions(hours_ahead: int = 72, hour_offset: int = 0):
    """
    Returns risk predictions for all grid cells at a selected forecast hour.
    """

    hour_offset = max(0, min(int(hour_offset), int(max(1, hours_ahead)) - 1))

    snap = get_snapshot()
    when, feats = build_grid_at_hour(snap, hour_offset)

    model = load_model(cfg()["model_path"])
    probs = predict_rows(model, feats)

    cells = []

    #ensure_arcgis_range_geojson(force_refresh=False)

    for f, score in zip(feats, probs, strict=False):
        row, col = f["row"], f["col"]
        sw, ne = cell_bounds(row, col)

        p = float(score)
        conf = confidence_bundle(f, p)

        cells.append(
            {
                "cell_id": f["cell_id"],
                "lat": f["lat"],
                "lon": f["lon"],
                "bounds": [sw, ne],
                "risk_score": p,
                "risk_label": risk_label(p),
                **conf,
                "patrol_zone_id": f["patrol_zone_id"],
                "top_factors": top_factors_for(f),
                "forecast_time": when.isoformat(),
                "forecast_offset_hours": f.get("forecast_offset_hours", 0),
            }
        )

    return {
        "product": {
            "name": PRODUCT_NAME,
            "tagline": PRODUCT_TAGLINE,
        },
        "threat_focus": THREAT_FOCUS_SLUG,
        "target_species": TARGET_SPECIES_LABEL,
        "hours_ahead": hours_ahead,
        "hour_offset": hour_offset,
        "forecast_time": when.isoformat(),
        "cells": cells,
        "moon_illumination": snap.moon_illumination,
        "moon_phase": snap.moon_phase,
        "cloud_cover_pct": snap.eis_cloud,
        "precip_rate_mm_h": snap.eis_precip,
        "market_demand_index": feats[0]["market_demand_index"] if feats else 0,
    }


@app.get("/zones")
async def get_zones_geojson():
    """Named patrol zone polygons with interpolated risk scores from the prediction grid."""
    from features import coords_to_cell, load_patrol_zones
    base = await get_predictions(hour_offset=0)
    risk_by_id = {c["cell_id"]: c["risk_score"] for c in base.get("cells", [])}

    features = []
    for i, z in enumerate(load_patrol_zones()):
        clat = z.get("center_lat", 0.0)
        clon = z.get("center_lon", 0.0)
        row, col = coords_to_cell(clat, clon)
        risk = risk_by_id.get(cell_id_str(row, col), 0.0)
        d = 0.28  # ~31 km half-width polygon around each zone
        w, e, s, n = clon - d, clon + d, clat - d, clat + d
        features.append({
            "type": "Feature",
            "properties": {"id": z["zone_id"], "name": z["name"], "risk": risk},
            "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        })
    return {"type": "FeatureCollection", "features": features}


@app.get("/overlays/collars")
async def collar_tracks():
    """Real GPS collar tracks for 6 elephants across Cameroon (Movebank data)."""
    return collar_geojson_payload()


@app.get("/overlays/migration")
async def migration_overlays():
    return public_overlay_payload()


@app.get("/zones/top")
async def get_top_zones(n: int = 5, hour_offset: int = 0):
    base = await get_predictions(hour_offset=max(0, hour_offset))

    ranked = sorted(
        base["cells"],
        key=lambda z: z["risk_score"],
        reverse=True,
    )[: max(1, min(n, 20))]

    patrol_rec: list[str] = []

    for z in ranked:
        patrol_zone_id = z.get("patrol_zone_id") or "?"
        top_factor = z["top_factors"][0] if z["top_factors"] else "review"

        patrol_rec.append(
            f"Zone {patrol_zone_id}: elevated elephant poaching risk — "
            f"surge 22:00–03:00 · {(z['risk_score'] * 100):.0f}% · {top_factor}"
        )

    return {
        "product": {
            "name": PRODUCT_NAME,
            "tagline": PRODUCT_TAGLINE,
        },
        "threat_focus": THREAT_FOCUS_SLUG,
        "target_species": TARGET_SPECIES_LABEL,
        "forecast_time": base["forecast_time"],
        "zones": ranked,
        "patrol_recommendations": patrol_rec,
        "ambient": {
            "moon_illumination": base["moon_illumination"],
            "cloud_cover_pct": base["cloud_cover_pct"],
        },
    }


@app.get("/features/{cell_id}")
async def explain_cell(cell_id: str, hour_offset: int = 0):
    resp = await get_predictions(hours_ahead=72, hour_offset=max(0, int(hour_offset)))

    for c in resp["cells"]:
        if c["cell_id"] == cell_id:
            row_s, col_s = cell_id.split("_", 1)
            row = int(row_s)
            col = int(col_s)
            lat, lon = cell_to_center(row, col)

            raw_feature_row = next(
                (
                    x
                    for x in build_grid_at_hour(get_snapshot(), hour_offset)[1]
                    if x["cell_id"] == cell_id
                ),
                None,
            )

            return {
                "product": {
                    "name": PRODUCT_NAME,
                    "tagline": PRODUCT_TAGLINE,
                },
                "threat_focus": THREAT_FOCUS_SLUG,
                "target_species": TARGET_SPECIES_LABEL,
                "cell_id": cell_id,
                "lat": lat,
                "lon": lon,
                "forecast_time": resp["forecast_time"],
                "risk_score": c["risk_score"],
                "risk_label": c["risk_label"],
                "confidence_score": c.get("confidence_score"),
                "confidence_label": c.get("confidence_label"),
                "confidence_drivers": c.get("confidence_drivers"),
                "top_factors": c["top_factors"],
                "raw_feature_row": raw_feature_row,
            }

    raise HTTPException(status_code=404, detail="Unknown cell_id")


@app.get("/briefing")
async def ranger_briefing(n: int = 5, hour_offset: int = 0):
    """Generate AI ranger briefing via IBM watsonx.ai Granite model."""
    base = await get_predictions(hour_offset=max(0, hour_offset))
    top_zones = sorted(base["cells"], key=lambda z: z["risk_score"], reverse=True)[: max(1, min(n, 20))]
    briefing = generate_ranger_briefing(
        zones=top_zones,
        moon_illumination=base["moon_illumination"],
        cloud_cover_pct=base["cloud_cover_pct"],
    )
    return {
        "product": {"name": PRODUCT_NAME, "tagline": PRODUCT_TAGLINE},
        "threat_focus": THREAT_FOCUS_SLUG,
        "forecast_time": base["forecast_time"],
        "briefing": briefing,
        "top_zones": top_zones[:3],
        "ambient": {
            "moon_illumination": base["moon_illumination"],
            "cloud_cover_pct": base["cloud_cover_pct"],
        },
    }


@app.post("/refresh")
async def refresh_data():
    global SNAPSHOT_CACHE

    invalidate_migration_caches()
    ensure_arcgis_range_geojson(force_refresh=True)
    SNAPSHOT_CACHE = build_snapshot_now()

    return {
        "status": "ok",
        "product": {
            "name": PRODUCT_NAME,
        },
        "moon_illumination": SNAPSHOT_CACHE.moon_illumination,
        "cloud_cover_pct": SNAPSHOT_CACHE.eis_cloud,
        "migration_layers_refetched": True,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
