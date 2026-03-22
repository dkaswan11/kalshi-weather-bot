"""
Real-time METAR observations via aviationweather.gov.

What's a METAR? It's the official weather observation format used by airports
worldwide. Every ASOS (Automated Surface Observing System) station reports
one every hour (or more often when conditions change rapidly).

Why do we need this? Kalshi temperature markets settle against official ASOS
readings. Our ensemble forecasts predict what will happen; METAR tells us
what IS happening right now. Comparing the two helps us:
1. Detect if conditions are trending toward or away from a price bracket.
2. Verify our model bias for a specific station.

API: https://aviationweather.gov/api/data/metar
  - No API key required.
  - Returns JSON array of METAR observation objects.
  - Station codes are ICAO format: 4-letter codes like KORD (Chicago O'Hare),
    KJFK (New York JFK), KLAX (Los Angeles).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_METAR_API_URL = "https://aviationweather.gov/api/data/metar"
_REQUEST_TIMEOUT = 15  # seconds


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class MetarObservation:
    """
    A single METAR temperature observation.

    temp_c: temperature in Celsius as reported.
    temp_f: converted to Fahrenheit (what Kalshi markets use).
    station_id: ICAO station code (e.g. "KORD").
    obs_time: observation timestamp in UTC.
    raw_metar: the full raw METAR string (useful for debugging).
    """
    station_id: str
    temp_c: float
    temp_f: float
    obs_time: datetime
    raw_metar: str

    @classmethod
    def from_api_record(cls, record: dict) -> "MetarObservation":
        """
        Parse one record from the aviationweather.gov JSON response.

        The API returns temperature as a float in Celsius in the "temp" field.
        The station identifier is in "icaoId" (not "stationId" as originally assumed).
        obs_time is a Unix epoch integer (not an ISO-8601 string as originally assumed).
        """
        # API field is "icaoId" — "stationId" / "station_id" do not exist in the response.
        station_id = record.get("icaoId") or record.get("stationId") or record.get("station_id", "")
        temp_c = float(record.get("temp", 0))

        raw_time = record.get("obsTime") or record.get("reportTime", "")
        try:
            # API may return either an ISO-8601 string or a Unix epoch integer.
            if isinstance(raw_time, (int, float)):
                obs_time = datetime.fromtimestamp(raw_time, tz=timezone.utc)
            else:
                obs_time = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            obs_time = datetime.now(timezone.utc)
            logger.warning("Could not parse METAR obs_time %r for %s", raw_time, station_id)

        return cls(
            station_id=station_id,
            temp_c=temp_c,
            temp_f=celsius_to_fahrenheit(temp_c),
            obs_time=obs_time,
            raw_metar=record.get("rawOb", record.get("raw_text", "")),
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_metar(
    station_id: str,
    session: Optional[requests.Session] = None,
) -> MetarObservation:
    """
    Fetch the latest METAR observation for an ICAO station.

    Args:
        station_id: 4-letter ICAO code, e.g. "KORD", "KJFK", "KLAX".
        session: Optional requests.Session (useful for testing).

    Returns:
        MetarObservation with current temperature and observation time.

    Raises:
        requests.HTTPError: if the API returns a non-200 response.
        ValueError: if the station has no current report or response is empty.
    """
    station_id = station_id.upper().strip()
    http = session or requests.Session()

    params = {
        "ids": station_id,
        "format": "json",
        "taf": "false",    # We only want METARs, not Terminal Aerodrome Forecasts
        "hours": 2,        # Fetch last 2 hours — 1h misses stations that report less frequently
    }

    response = http.get(_METAR_API_URL, params=params, timeout=_REQUEST_TIMEOUT)
    response.raise_for_status()

    records: list[dict] = response.json()

    if not records:
        raise ValueError(
            f"No METAR data returned for station {station_id!r}. "
            "Check that the ICAO station code is correct and the station is active."
        )

    # The API returns newest-first; take the first record.
    latest = records[0]
    obs = MetarObservation.from_api_record(latest)

    logger.info(
        "fetch_metar(%s): %.1f°C / %.1f°F at %s",
        station_id, obs.temp_c, obs.temp_f, obs.obs_time.isoformat()
    )
    return obs


def fetch_multiple_metars(
    station_ids: list[str],
    session: Optional[requests.Session] = None,
) -> dict[str, MetarObservation]:
    """
    Fetch the latest METAR for multiple stations in a single API call.

    More efficient than calling fetch_metar() in a loop — the API accepts
    a comma-separated list of station IDs.

    Returns a dict keyed by UPPERCASE station ID. Stations with no data
    are omitted from the result rather than raising.
    """
    if not station_ids:
        return {}

    ids_str = ",".join(s.upper().strip() for s in station_ids)
    http = session or requests.Session()

    params = {
        "ids": ids_str,
        "format": "json",
        "taf": "false",
        "hours": 1,
    }

    response = http.get(_METAR_API_URL, params=params, timeout=_REQUEST_TIMEOUT)
    response.raise_for_status()

    records: list[dict] = response.json()
    result: dict[str, MetarObservation] = {}

    for record in records:
        try:
            obs = MetarObservation.from_api_record(record)
            if obs.station_id:
                result[obs.station_id] = obs
        except Exception as exc:
            logger.warning("fetch_multiple_metars: skipping malformed record: %s", exc)

    logger.info(
        "fetch_multiple_metars: fetched %d/%d stations", len(result), len(station_ids)
    )
    return result


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def celsius_to_fahrenheit(temp_c: float) -> float:
    """°C → °F: multiply by 9/5 and add 32."""
    return round(temp_c * 9 / 5 + 32, 1)
