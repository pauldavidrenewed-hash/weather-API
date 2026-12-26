# weather-API
# Weather API

A small FastAPI app that returns a weather forecast and its own machine learning prediction for any city.

## Features

- `GET /forecast/{city}`: 3-day forecast from Open-Meteo
- `GET /predict/{city}`: Random Forest prediction for today and the next 2 days, using the previous 5 days
- Reports the model's temperature error (MAE) next to a simple baseline
- Predicts maximum and minimum temperature (°C), precipitation (mm) and maximum wind speed (km/h)

## Requirements

- Python 3
- An internet connection

## Installation

```bash
pip install fastapi uvicorn requests pandas numpy scikit-learn
```

## Usage

```bash
uvicorn weather_api:app --reload
```

On Windows, you can use `py -m pip` and `py -m uvicorn` instead.

Open http://127.0.0.1:8000/docs for the interactive documentation, or visit:

```
http://127.0.0.1:8000/predict/Lagos
```

## How it works

1. Finds the city's coordinates.
2. Downloads about 5 years of daily weather.
3. Trains on the older 80% of examples and tests on the newest 20%.
4. Retrains on all examples and predicts from the last 5 full days.

The first request for a city is slower because the model is trained then. Models are cached in memory until the server restarts or they are pushed out by newer cities (limit: 32).

## Limitations

This is a learning project, not a replacement for a professional forecast. The error scores cover temperature only.

## Acknowledgements

- Weather data by [Open-Meteo](https://open-meteo.com/) (CC BY 4.0; free API for non-commercial use)
- Code written with AI assistance (Claude)
