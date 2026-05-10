"""IBM EIS / Weather Company style fetch with disk cache — trial-friendly."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests
KRUGER_LAT = -24.5
KRUGER_LON = 31.5

CACHE_PATH = Path(__file__).resolve().parent / "cache" / "eis_cache.json"
DEFAULT_FALLBACK = {
    "cloud_cover_pct": 55.0,
    "precip_rate_mm_h": 0.0,
    "wind_speed_kph": 12.0,
    "temp_c": 24.0,
    "climatology_temp_c": 23.0,
    "ndvi_score": 0.52,
}


def _read_disk_cache() -> dict[str, float]:
    if not CACHE_PATH.is_file():
        return dict(DEFAULT_FALLBACK)
    try:
        raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return dict(DEFAULT_FALLBACK)
    return {
        "cloud_cover_pct": float(raw.get("cloud_cover_pct", DEFAULT_FALLBACK["cloud_cover_pct"])),
        "precip_rate_mm_h": float(raw.get("precip_rate_mm_h", 0.0)),
        "wind_speed_kph": float(raw.get("wind_speed_kph", DEFAULT_FALLBACK["wind_speed_kph"])),
        "temp_c": float(raw.get("temp_c", DEFAULT_FALLBACK["temp_c"])),
        "climatology_temp_c": float(raw.get("climatology_temp_c", DEFAULT_FALLBACK["climatology_temp_c"])),
        "ndvi_score": float(raw.get("ndvi_score", DEFAULT_FALLBACK["ndvi_score"])),
    }


def _write_disk_cache(data: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = dict(data)
    out["fetched_at_unix"] = int(time.time())
    CACHE_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")


def fetch_open_meteo_bundle(lat: float = KRUGER_LAT, lon: float = KRUGER_LON) -> dict:
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,precipitation,cloud_cover,wind_speed_10m,is_day",
        "forecast_days": 1,
        "timezone": "auto",
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()
    hourly = data["hourly"]

    return {
        "cloud_cover_pct": hourly["cloud_cover"][0],
        "precip_rate_mm_h": hourly["precipitation"][0],
        "wind_speed_kph": hourly["wind_speed_10m"][0],
        "temp_c": hourly["temperature_2m"][0],
        "climatology_temp_c": 25.0,
        "ndvi_score": 0.65,
        "is_day": hourly["is_day"][0],
    }


def fetch_eis_bundle(api_key: str | None = None, base_url: str = "https://api.weather.com") -> dict:
    """Primary: IBM EIS. Fallback: Open-Meteo. Final: static values."""
    if api_key:
        merged = _read_disk_cache()
        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        lat, lon = KRUGER_LAT, KRUGER_LON
        for path in (
            f"/v3/wx/observations/current?geocode={lat},{lon}&format=json&units=m&language=en-US",
            f"/v1/current/point?geocode={lat},{lon}&format=json&units=m&language=en-US",
        ):
            url = base_url.rstrip("/") + path
            try:
                r = requests.get(url, params={"apiKey": api_key}, timeout=25)
                if r.status_code != 200:
                    continue
                payload = r.json()
                obs = payload.get("observation") or payload.get("observations", [{}])[0] if isinstance(payload.get("observations"), list) else payload
                merged.update({
                    k: float(v) for k, v in {
                        "cloud_cover_pct": obs.get("cloudCoverPct") or obs.get("cloudCover"),
                        "precip_rate_mm_h": obs.get("precip1Hour") or obs.get("precipRate") or obs.get("wx_phrase") and 0,
                        "wind_speed_kph": obs.get("windSpeed") or obs.get("windSpeedKph"),
                        "temp_c": obs.get("temperature") or obs.get("temp"),
                    }.items() if v is not None
                })
                _write_disk_cache(merged)
                return merged
            except (requests.RequestException, ValueError, TypeError):
                continue

    try:
        return fetch_open_meteo_bundle()
    except Exception:
        return {
            "cloud_cover_pct": 75,
            "precip_rate_mm_h": 0.0,
            "wind_speed_kph": 12,
            "temp_c": 24,
            "climatology_temp_c": 25,
            "ndvi_score": 0.65,
            "is_day": 0,
        }
