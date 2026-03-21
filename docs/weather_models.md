# Weather Models Reference

> Load this file on demand — not loaded by default.

## Models Used

| Model | Source | Update Schedule | Resolution |
|-------|--------|----------------|------------|
| HRRR  | NOAA via Herbie | Hourly | 3km |
| GFS   | NOAA via Open-Meteo | 6-hourly | ~25km |
| ECMWF | Open-Meteo | 12-hourly | ~9km |
| Open-Meteo Ensemble | Open-Meteo | 6-hourly | Mixed |

## Open-Meteo Ensemble API

Endpoint: `https://ensemble-api.open-meteo.com/v1/ensemble`
No API key required. Returns 50 ensemble members.

## HRRR via Herbie

```python
from herbie import Herbie
H = Herbie("2024-01-01 12:00", model="hrrr", product="sfc")
```

## METAR (Real-time observations)

Source: `https://aviationweather.gov/api/data/metar`
Station IDs: ASOS stations (e.g., KORD for Chicago O'Hare)

## TODO

- Document which ASOS station maps to each Kalshi city
- Document ECMWF access via Open-Meteo
