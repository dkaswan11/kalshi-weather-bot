"""
Weather ensemble data — GFS (31 members) and ECMWF IFS (51 members) via Open-Meteo.

Why ensemble models instead of a single deterministic forecast?
A deterministic model gives one number: "high of 72°F". An ensemble runs the
same model ~30-50 times with slightly different starting conditions. The spread
of those runs tells you how *confident* the model is. If all 31 GFS members say
68-70°F, that's a tight, confident forecast. If they range from 60-80°F, the
atmosphere is uncertain and the edge in a temperature market is lower.

Open-Meteo provides free access to both models via their ensemble API endpoint:
https://ensemble-api.open-meteo.com/v1/ensemble

Member naming in the API response:
- GFS 0.25°:      temperature_2m_member01 ... temperature_2m_member31
- ECMWF IFS 0.4°: temperature_2m_member00 ... temperature_2m_member50

All temperatures are requested in Fahrenheit since Kalshi temperature markets
use °F for US cities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import requests
import pandas as pd

logger = logging.getLogger(__name__)

_ENSEMBLE_API_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
_REQUEST_TIMEOUT = 30  # seconds

# Models available on the ensemble endpoint and their member counts.
# We use both for a combined 82-member ensemble.
ENSEMBLE_MODELS = {
    "gfs025": 31,       # NOAA GFS 0.25° — updated every 6h, 31 perturbed runs
    "ecmwf_ifs04": 51,  # ECMWF IFS 0.4° — updated every 12h, 51 members
}


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class EnsembleForecast:
    """
    Temperature ensemble forecast for a single location.

    members_df: DataFrame where:
      - Index is a DatetimeIndex of forecast valid times (UTC).
      - Each column is one ensemble member (e.g. "gfs025_member01").
      - Values are temperatures in °F.

    models_fetched: which model names were successfully retrieved.
    lat, lon: the coordinates that were queried.
    fetched_at: when this forecast was retrieved (UTC).
    """
    lat: float
    lon: float
    members_df: pd.DataFrame
    models_fetched: list[str] = field(default_factory=list)
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def n_members(self) -> int:
        return len(self.members_df.columns)

    @property
    def valid_times(self) -> list[datetime]:
        return list(self.members_df.index)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_ensemble(
    lat: float,
    lon: float,
    models: Optional[list[str]] = None,
    forecast_days: int = 3,
    session: Optional[requests.Session] = None,
) -> EnsembleForecast:
    """
    Fetch GFS + ECMWF ensemble temperature forecasts for a lat/lon point.

    Args:
        lat: Latitude (e.g. 41.85 for Chicago).
        lon: Longitude (e.g. -87.65 for Chicago).
        models: Which ensemble models to fetch. Defaults to both GFS and ECMWF.
        forecast_days: How many days of forecasts to fetch (1-7).
        session: Optional requests.Session (useful for testing / connection pooling).

    Returns:
        EnsembleForecast with all member temperature arrays aligned to a common
        DatetimeIndex. Missing members are dropped rather than filled with NaN
        so callers always have clean data.

    Raises:
        requests.HTTPError: if the API returns a non-200 response.
        ValueError: if the response is missing expected fields.
    """
    if models is None:
        models = list(ENSEMBLE_MODELS.keys())

    http = session or requests.Session()
    all_frames: list[pd.DataFrame] = []
    fetched_models: list[str] = []

    for model in models:
        try:
            df = _fetch_model(lat, lon, model, forecast_days, http)
            all_frames.append(df)
            fetched_models.append(model)
            logger.info(
                "fetch_ensemble: %s → %d members × %d hours for (%.4f, %.4f)",
                model, len(df.columns), len(df), lat, lon,
            )
        except Exception as exc:
            # One model failing shouldn't kill the whole fetch — degrade gracefully.
            logger.warning("fetch_ensemble: failed to fetch %s: %s", model, exc)

    if not all_frames:
        raise RuntimeError(
            f"All ensemble models failed for ({lat}, {lon}). "
            "Check network connectivity and API availability."
        )

    # Align all models on the same time index (inner join drops non-overlapping hours).
    combined = pd.concat(all_frames, axis=1, join="inner")
    combined.index = pd.to_datetime(combined.index, utc=True)

    return EnsembleForecast(
        lat=lat,
        lon=lon,
        members_df=combined,
        models_fetched=fetched_models,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_model(
    lat: float,
    lon: float,
    model: str,
    forecast_days: int,
    session: requests.Session,
) -> pd.DataFrame:
    """
    Fetch one model from the Open-Meteo ensemble API and return a DataFrame.

    Columns are named "{model}_member{NN}" so they remain identifiable after
    all models are concatenated in fetch_ensemble().
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m",
        "models": model,
        "temperature_unit": "fahrenheit",  # Kalshi markets use °F
        "timezone": "UTC",
        "forecast_days": forecast_days,
    }

    response = session.get(_ENSEMBLE_API_URL, params=params, timeout=_REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()

    hourly = data.get("hourly")
    if not hourly:
        raise ValueError(f"Open-Meteo response missing 'hourly' key for model {model!r}")

    times = hourly.get("time")
    if not times:
        raise ValueError(f"Open-Meteo response missing 'hourly.time' for model {model!r}")

    # Member columns look like "temperature_2m_member01", "temperature_2m_member02", ...
    member_cols = {
        key: values
        for key, values in hourly.items()
        if key.startswith("temperature_2m_member")
    }

    if not member_cols:
        raise ValueError(
            f"Open-Meteo returned no ensemble members for model {model!r}. "
            f"Available keys: {list(hourly.keys())}"
        )

    # Rename columns to include the model name for traceability.
    # "temperature_2m_member01" → "gfs025_member01"
    renamed = {
        key.replace("temperature_2m_", f"{model}_"): values
        for key, values in member_cols.items()
    }

    df = pd.DataFrame(renamed, index=pd.to_datetime(times))
    df.index.name = "valid_time"
    return df
