"""FarmSense moon phase API (optional; falls back to astronomical approximation)."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

import requests



def _synthetic_illumination(d: date) -> float:
    """0–1 illumination using a cheap sine modulation (hackathon-stable offline demo)."""
    t0 = date(2020, 1, 6)  # known new moon reference
    days = (d - t0).days % 29.53058867
    phase = days / 29.53058867
    return max(0.0, min(1.0, 0.5 * (1.0 - math.cos(2 * math.pi * phase))))


def fetch_moon_bundle(base_url: str, when: datetime) -> dict[str, float | str]:
    d = when.date()
    ts = int(when.replace(tzinfo=timezone.utc).timestamp())
    root = base_url.strip() if base_url else "https://api.farmsense.net/v1/moonphases"
    url = root.rstrip("/") + "/?d=" + str(ts)
    try:
        r = requests.get(url, timeout=12)
        if r.status_code == 200:
            arr = r.json()
            if isinstance(arr, list) and arr:
                row = arr[0]
                ill = row.get("Illumination") or row.get("illumination")
                if ill is not None:
                    illumination = float(ill)
                    return {
                        "illumination": max(0.0, min(1.0, illumination / 100.0 if illumination > 1 else illumination)),
                        "phase": str(row.get("Phase", "unknown")),
                    }
    except (requests.RequestException, ValueError, TypeError):
        pass
    illumination = _synthetic_illumination(d)
    return {"illumination": illumination, "phase": "synthetic"}
