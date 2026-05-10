from __future__ import annotations

import os
import requests

_token_cache: dict = {}


def _get_token(api_key: str) -> str:
    import time
    cached = _token_cache.get(api_key)
    if cached and cached["expires_at"] > time.time() + 60:
        return cached["token"]
    r = requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": api_key},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    _token_cache[api_key] = {"token": data["access_token"], "expires_at": time.time() + data.get("expires_in", 3600)}
    return data["access_token"]


def generate_ranger_briefing(zones: list[dict], moon_illumination: float, cloud_cover_pct: float) -> str:
    api_key = os.getenv("WATSONX_API_KEY", "")
    project_id = os.getenv("WATSONX_PROJECT_ID", "")
    url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")

    if not api_key or not project_id:
        return _fallback_briefing(zones, moon_illumination, cloud_cover_pct)

    top = zones[:3]
    zone_lines = "\n".join(
        f"- Zone {z.get('patrol_zone_id','?')}: {int(z['risk_score']*100)}% risk, factors: {', '.join(z['top_factors'][:3])}"
        for z in top
    )
    moon_pct = int(moon_illumination * 100)
    prompt = (
        f"You are an anti-poaching operations analyst for Kruger National Park. "
        f"Write a concise tactical ranger briefing (3-4 sentences) for tonight based on this data:\n"
        f"Moon illumination: {moon_pct}% | Cloud cover: {int(cloud_cover_pct)}%\n"
        f"High-risk zones:\n{zone_lines}\n"
        f"Briefing:"
    )

    try:
        token = _get_token(api_key)
        r = requests.post(
            f"{url.rstrip('/')}/ml/v1/text/generation?version=2023-05-29",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "model_id": "ibm/granite-3-8b-instruct",
                "input": prompt,
                "project_id": project_id,
                "parameters": {"max_new_tokens": 200, "temperature": 0.7, "stop_sequences": ["\n\n"]},
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["results"][0]["generated_text"].strip()
    except Exception:
        return _fallback_briefing(zones, moon_illumination, cloud_cover_pct)


def _fallback_briefing(zones: list[dict], moon_illumination: float, cloud_cover_pct: float) -> str:
    top = zones[0] if zones else {}
    zone_id = top.get("patrol_zone_id", "unknown")
    risk = int(top.get("risk_score", 0) * 100)
    factor = top.get("top_factors", ["unknown activity"])[0] if top.get("top_factors") else "unknown activity"
    moon_pct = int(moon_illumination * 100)
    return (
        f"Priority alert: Zone {zone_id} flagged at {risk}% poaching risk. "
        f"Moon at {moon_pct}% illumination and {int(cloud_cover_pct)}% cloud cover. "
        f"Primary threat indicator: {factor}. Deploy patrol units immediately."
    )
