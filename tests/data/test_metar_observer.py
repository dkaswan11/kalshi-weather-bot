"""
Tests for metar_observer.py.

All tests mock requests.Session so no real HTTP calls are made.
We test:
1. Correct parsing of the aviationweather.gov JSON response.
2. Temperature conversion (°C → °F).
3. fetch_multiple_metars() batching and partial failure handling.
4. Error cases (empty response, HTTP errors, malformed records).
"""

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

import requests

from src.data.metar_observer import (
    MetarObservation,
    fetch_metar,
    fetch_multiple_metars,
    celsius_to_fahrenheit,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metar_record(**overrides) -> dict:
    """Build a minimal fake aviationweather.gov METAR JSON record.

    Uses the real API field names as of 2026: icaoId (not stationId),
    obsTime as a Unix epoch integer (not an ISO string).
    """
    record = {
        "icaoId": "KORD",
        "temp": 20.0,           # 20°C = 68°F
        "obsTime": 1774188900,  # Unix epoch — real API format
        "rawOb": "KORD 151400Z 27010KT 10SM FEW050 BKN250 20/12 A2992",
    }
    record.update(overrides)
    return record


def _mock_response(data, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = data
    resp.raise_for_status = MagicMock()
    return resp


# ---------------------------------------------------------------------------
# celsius_to_fahrenheit
# ---------------------------------------------------------------------------

def test_celsius_to_fahrenheit_freezing():
    assert celsius_to_fahrenheit(0.0) == 32.0


def test_celsius_to_fahrenheit_boiling():
    assert celsius_to_fahrenheit(100.0) == 212.0


def test_celsius_to_fahrenheit_body_temp():
    assert celsius_to_fahrenheit(37.0) == 98.6


def test_celsius_to_fahrenheit_negative():
    assert celsius_to_fahrenheit(-40.0) == -40.0


# ---------------------------------------------------------------------------
# MetarObservation.from_api_record
# ---------------------------------------------------------------------------

def test_from_api_record_parses_temperature():
    obs = MetarObservation.from_api_record(_make_metar_record(temp=20.0))
    assert obs.temp_c == 20.0
    assert obs.temp_f == 68.0


def test_from_api_record_parses_station_id():
    """Real API field is icaoId."""
    obs = MetarObservation.from_api_record(_make_metar_record(icaoId="KJFK"))
    assert obs.station_id == "KJFK"


def test_from_api_record_falls_back_to_stationId():
    """Fallback to legacy stationId field for any older API responses."""
    record = {"stationId": "KORD", "temp": 15.0, "obsTime": 1774188900, "rawOb": ""}
    obs = MetarObservation.from_api_record(record)
    assert obs.station_id == "KORD"


def test_from_api_record_parses_obs_time():
    """obsTime as Unix integer parses to the correct UTC datetime."""
    obs = MetarObservation.from_api_record(
        _make_metar_record(obsTime=1774188900)   # 2026-03-22 14:15 UTC
    )
    assert obs.obs_time.year == 2026
    assert obs.obs_time.month == 3
    assert obs.obs_time.day == 22
    assert obs.obs_time.tzinfo is not None


def test_from_api_record_preserves_raw_metar():
    raw = "KORD 151400Z 27010KT 10SM FEW050 BKN250 20/12 A2992"
    obs = MetarObservation.from_api_record(_make_metar_record(rawOb=raw))
    assert obs.raw_metar == raw


def test_from_api_record_handles_bad_time_gracefully():
    """A malformed obsTime should not raise — fall back to now()."""
    obs = MetarObservation.from_api_record(
        _make_metar_record(obsTime="NOT_A_DATE")
    )
    assert isinstance(obs.obs_time, datetime)


def test_from_api_record_handles_unix_timestamp():
    """obsTime as a Unix epoch integer (e.g. 1774189740) should parse correctly."""
    unix_ts = 1774189740  # 2026-03-22 ~00:09 UTC
    obs = MetarObservation.from_api_record(
        _make_metar_record(obsTime=unix_ts)
    )
    assert isinstance(obs.obs_time, datetime)
    assert obs.obs_time.tzinfo is not None   # must be timezone-aware
    assert obs.obs_time.year == 2026


# ---------------------------------------------------------------------------
# fetch_metar
# ---------------------------------------------------------------------------

def test_fetch_metar_returns_observation():
    session = MagicMock()
    session.get.return_value = _mock_response([_make_metar_record()])

    obs = fetch_metar("KORD", session=session)

    assert isinstance(obs, MetarObservation)
    assert obs.station_id == "KORD"
    assert obs.temp_f == 68.0


def test_fetch_metar_uppercases_station_id():
    """Station ID should be normalised to uppercase before the API call."""
    session = MagicMock()
    session.get.return_value = _mock_response([_make_metar_record(icaoId="KORD")])

    fetch_metar("kord", session=session)

    call_kwargs = session.get.call_args
    assert call_kwargs.kwargs["params"]["ids"] == "KORD"


def test_fetch_metar_raises_on_empty_response():
    """fetch_metar() raises ValueError when no data is returned."""
    session = MagicMock()
    session.get.return_value = _mock_response([])

    with pytest.raises(ValueError, match="No METAR data"):
        fetch_metar("KXYZ", session=session)


def test_fetch_metar_propagates_http_error():
    """fetch_metar() propagates HTTP errors from raise_for_status()."""
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
    session.get.return_value = resp

    with pytest.raises(requests.HTTPError):
        fetch_metar("KORD", session=session)


def test_fetch_metar_takes_first_record_when_multiple_returned():
    """The most recent record (index 0) should be used when API returns many."""
    records = [
        _make_metar_record(temp=22.0, obsTime=1774192500),  # newer
        _make_metar_record(temp=19.0, obsTime=1774188900),  # older
    ]
    session = MagicMock()
    session.get.return_value = _mock_response(records)

    obs = fetch_metar("KORD", session=session)
    assert obs.temp_c == 22.0


# ---------------------------------------------------------------------------
# fetch_multiple_metars
# ---------------------------------------------------------------------------

def test_fetch_multiple_metars_returns_dict_keyed_by_station():
    records = [
        _make_metar_record(icaoId="KORD", temp=20.0),
        _make_metar_record(icaoId="KJFK", temp=25.0),
    ]
    session = MagicMock()
    session.get.return_value = _mock_response(records)

    result = fetch_multiple_metars(["KORD", "KJFK"], session=session)

    assert set(result.keys()) == {"KORD", "KJFK"}
    assert result["KORD"].temp_c == 20.0
    assert result["KJFK"].temp_c == 25.0


def test_fetch_multiple_metars_sends_comma_separated_ids():
    session = MagicMock()
    session.get.return_value = _mock_response([])

    fetch_multiple_metars(["KORD", "KJFK", "KLAX"], session=session)

    call_kwargs = session.get.call_args
    ids_param = call_kwargs.kwargs["params"]["ids"]
    assert "KORD" in ids_param
    assert "KJFK" in ids_param
    assert "KLAX" in ids_param


def test_fetch_multiple_metars_empty_list_returns_empty_dict():
    result = fetch_multiple_metars([], session=MagicMock())
    assert result == {}


def test_fetch_multiple_metars_skips_malformed_records():
    """Records that fail parsing should be skipped, not crash everything."""
    records = [
        {"icaoId": "KORD", "temp": 20.0, "obsTime": 1774188900, "rawOb": ""},
        {"icaoId": None, "temp": None, "obsTime": None, "rawOb": None},  # malformed
    ]
    session = MagicMock()
    session.get.return_value = _mock_response(records)

    # Even with the malformed record, we should get KORD back
    result = fetch_multiple_metars(["KORD"], session=session)
    assert "KORD" in result
