"""
Weather API: live forecast plus your own ML prediction.

Install:  pip install fastapi uvicorn requests pandas numpy scikit-learn
Run:      uvicorn weather_api:app --reload
Docs:     http://127.0.0.1:8000/docs

Data: Open-Meteo (no API key needed for non-commercial use).
"""
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m_max", "temperature_2m_min",
        "precipitation_sum", "wind_speed_10m_max"]
LOOKBACK, HORIZON = 5, 3

app = FastAPI(title="Weather API")


def get_json(url: str, params: dict) -> dict:
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise HTTPException(502, f"Weather provider error: {e}")


def geocode(city: str):
    results = get_json(GEO_URL, {"name": city, "count": 1}).get("results")
    if not results:
        raise HTTPException(404, f"City not found: {city}")
    p = results[0]
    return p["name"], p.get("country"), p["latitude"], p["longitude"]


def daily(url: str, lat: float, lon: float, **extra) -> pd.DataFrame:
    params = {"latitude": lat, "longitude": lon, "daily": ",".join(VARS),
              "timezone": "auto", **extra}
    df = pd.DataFrame(get_json(url, params)["daily"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def features(window: np.ndarray, last_day: pd.Timestamp) -> np.ndarray:
    angle = 2 * np.pi * last_day.dayofyear / 365.25
    return np.r_[window.ravel(), np.sin(angle), np.cos(angle)]


@lru_cache(maxsize=32)
def train(lat: float, lon: float):
    end = date.today() - timedelta(days=7)  # the archive lags a few days
    df = daily(ARCHIVE_URL, lat, lon,
               start_date=end - timedelta(days=365 * 5), end_date=end).dropna()
    values = df[VARS].to_numpy()

    X, y, last = [], [], []
    for i in range(LOOKBACK, len(df) - HORIZON + 1):
        # skip windows that span a gap in the data
        if (df.index[i + HORIZON - 1] - df.index[i - LOOKBACK]).days != LOOKBACK + HORIZON - 1:
            continue
        X.append(features(values[i - LOOKBACK:i], df.index[i - 1]))
        y.append(values[i:i + HORIZON].ravel())
        last.append(values[i - 1])
    X, y, last = np.array(X), np.array(y), np.array(last)

    # time-based split (no shuffling), with a gap to avoid leakage
    cut = int(len(X) * 0.8)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                  n_jobs=-1, random_state=42)
    model.fit(X[:cut - HORIZON], y[:cut - HORIZON])

    # temperature MAE against a "same as last day" baseline
    temp_cols = [h * len(VARS) + v for h in range(HORIZON) for v in (0, 1)]
    persistence = np.tile(last[cut:], HORIZON)
    scores = {
        "model_temp_mae": round(float(mean_absolute_error(
            y[cut:, temp_cols], model.predict(X[cut:])[:, temp_cols])), 2),
        "baseline_temp_mae": round(float(mean_absolute_error(
            y[cut:, temp_cols], persistence[:, temp_cols])), 2),
    }
    model.fit(X, y)  # refit on everything
    return model, scores


@app.get("/forecast/{city}")
def forecast(city: str):
    """Professional forecast from Open-Meteo."""
    name, country, lat, lon = geocode(city)
    df = daily(FORECAST_URL, lat, lon, forecast_days=HORIZON)
    return {"city": name, "country": country,
            "forecast": {d.date().isoformat(): row.to_dict() for d, row in df.iterrows()}}


@app.get("/predict/{city}")
def predict(city: str):
    """Your model: last 5 full days in, today and the next 2 days out."""
    name, country, lat, lon = geocode(city)
    model, scores = train(round(lat, 2), round(lon, 2))

    recent = daily(FORECAST_URL, lat, lon, past_days=LOOKBACK, forecast_days=1)
    recent = recent.iloc[:-1]  # drop today (not finished yet)
    if len(recent) != LOOKBACK or recent[VARS].isna().any().any():
        raise HTTPException(503, "Not enough recent data")

    x = features(recent[VARS].to_numpy(), recent.index[-1])
    preds = model.predict(x.reshape(1, -1))[0].reshape(HORIZON, len(VARS))
    return {
        "city": name, "country": country,
        "predictions": {
            (recent.index[-1] + timedelta(days=i + 1)).date().isoformat():
                {v: round(float(p), 1) for v, p in zip(VARS, row)}
            for i, row in enumerate(preds)
        },
        "validation": scores,
    }
