"""Per-cell calibration-style confidence scores (transparent demo heuristic — not aleatoric variance)."""

from __future__ import annotations

from typing import Any

from migration_data import elephant_range_geometry_union
from migration_data import movebank_lines_union


def confidence_bundle(feat: dict[str, Any], risk_probability: float) -> dict[str, Any]:
    arcgis_loaded = elephant_range_geometry_union() is not None
    movebank_loaded = movebank_lines_union() is not None
    hist_count = int(feat.get("historical_incident_count") or 0)

    score = 0.38
    if arcgis_loaded:
        score += 0.26
    if movebank_loaded:
        score += 0.16
    if hist_count:
        score += min(0.12, hist_count * 0.035)
    # stronger statements when probabilities are nearer 0 / 1 (display-only tilt)
    score += abs(risk_probability - 0.5) * 0.22
    score = max(0.35, min(0.93, score))

    if score >= 0.74:
        label = "high"
    elif score >= 0.58:
        label = "moderate"
    elif score >= 0.46:
        label = "limited"
    else:
        label = "low"

    return {
        "confidence_score": round(score, 4),
        "confidence_label": label,
        "confidencedrivers": {
            "arcgis_african_elephant_range": arcgis_loaded,
            "movebank_track_layer": movebank_loaded,
            "localized_incident_history": hist_count > 0,
            "prediction_sharpness": round(abs(risk_probability - 0.5) * 2, 4),
        },
    }
