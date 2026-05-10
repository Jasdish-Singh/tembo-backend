"""Risk inference: load Watson AutoAI / sklearn export if present else weighted fallback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


FEATURE_ORDER = [
    "cloud_cover_pct",
    "moon_inverse",
    "is_rain",
    "wind_speed_kph",
    "temp_delta",
    "ndvi_score",
    "near_water",
    "migration_score",
    "patrol_understaff",
    "hour_risk",
    "is_weekend",
    "night_hours",
    "recent_incident_urgency",
    "historic_incident_norm",
    "market_demand_index",
]


def _rows_to_matrix(rows: list[dict]) -> np.ndarray:
    out = []
    for r in rows:
        cloud = float(r["cloud_cover_pct"]) / 100.0
        moon_inv = 1.0 - float(r["moon_illumination"])
        rain = float(r["is_rain"])
        wind = float(r["wind_speed_kph"]) / 40.0
        temp_d = float(r["temp_delta"]) / 8.0
        ndvi = float(r["ndvi_score"])
        water = math.exp(-float(r["distance_to_water_km"]) / 12.0)
        mig = float(r["migration_score"])
        patrol = 1.0 - float(r["ranger_coverage"])
        h = float(r["hour_of_day"])
        hour_risk = 0.9 if (h >= 22 or h <= 3) else 0.35
        weakend = float(r["is_weekend"])
        night = float(r["night_hours"])
        days_since = float(r["days_since_last_incident"])
        recent = math.exp(-max(days_since, 0) / 120.0)
        hist_raw = float(r["historical_incident_count"])
        hist = min(hist_raw / 5.0, 1.0)
        mkt = float(r["market_demand_index"])
        out.append([cloud, moon_inv, rain, wind, temp_d, ndvi, water, mig, patrol, hour_risk, weakend, night, recent, hist, mkt])
    return np.asarray(out, dtype=float)


class HeuristicRiskModel:
    """Interpretable linear-risk model tuned for ranger demo narratives."""

    weights = np.array(
        [
            0.55,
            0.9,
            0.35,
            0.25,
            0.22,
            0.42,
            0.72,
            0.62,
            0.58,
            0.52,
            0.28,
            0.42,
            0.58,
            0.74,
            0.51,
        ],
        dtype=float,
    )
    bias = -6.85

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.weights + self.bias
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -18, 18)))
        out = np.column_stack([1.0 - p, p])
        return out


MODEL: Any | None = None


def load_model(env_path_str: str | None) -> Any:
    global MODEL
    if MODEL is not None:
        return MODEL
    path = Path(env_path_str or "./model/autoai_pipeline.pkl").expanduser().resolve()
    if path.is_file():
        MODEL = joblib.load(path)
        return MODEL

    train_path = Path(__file__).resolve().parent / "data" / "training_matrix.csv"
    if train_path.is_file():
        df = pd.read_csv(train_path)
        y = df.pop("incident_occurred").values
        X = df[list(FEATURE_ORDER)].values
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(X, y)
        MODEL = clf
    else:
        MODEL = HeuristicRiskModel()

    return MODEL


def contribution_breakdown(vector: dict) -> dict[str, float]:
    cloud = float(vector["cloud_cover_pct"]) / 100.0
    moon_inv = 1.0 - float(vector["moon_illumination"])
    feats = np.array(_rows_to_matrix([vector])[0])
    contrib = feats * HeuristicRiskModel.weights
    breakdown = dict(zip(FEATURE_ORDER, contrib.tolist(), strict=False))
    return breakdown


def top_factors_for(vector: dict, k: int = 5) -> list[str]:
    b = contribution_breakdown(vector)
    labels = {
        "cloud_cover_pct": "dense cloud masks aerial ISR on elephant movement",
        "moon_inverse": "dark moon lowers odds of detecting ivory crews",
        "is_rain": "rain washes tracks and masks shot noise near herds",
        "wind_speed_kph": "wind disrupts sound/scent cues for counter-poaching teams",
        "temp_delta": "unusual heat shifts elephant use of waterholes & riverine cover",
        "ndvi_score": "dense riverine / mopane cover hides approach to herds",
        "near_water": "elephant herds tied to rivers & pans — higher ivory encounter risk",
        "migration_score": "ArcGIS African Elephant Range × Movebank-style corridors × seasonal herd compression",
        "patrol_understaff": "patrol gap while elephants are aggregated on water",
        "hour_risk": "2200–0300 window typical for armed ivory poaching teams",
        "is_weekend": "thinner law-enforcement staffing vs mobile elephant targets",
        "night_hours": "night escalation around resting herds",
        "recent_incident_urgency": "recent elephant ivory strike pattern in cell",
        "historic_incident_norm": "historical elephant ivory hotspot density",
        "market_demand_index": "ivory demand pulse (calendar proxy)",
    }
    ordered = sorted(b.items(), key=lambda x: -abs(x[1]))
    phrases: list[str] = []
    for key, score in ordered[:k]:
        if abs(score) < 0.01:
            continue
        phrases.append(labels.get(key, key))
    return phrases or ["stable baseline · continue monitoring"]


def predict_rows(model: Any, rows: list[dict]) -> np.ndarray:
    X = _rows_to_matrix(rows)
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    z = X @ HeuristicRiskModel.weights + HeuristicRiskModel.bias
    return (1.0 / (1.0 + np.exp(-np.clip(z, -18, 18))))


def risk_label(score: float) -> str:
    if score >= 0.78:
        return "critical"
    if score >= 0.52:
        return "high"
    if score >= 0.28:
        return "moderate"
    return "low"
