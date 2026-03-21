"""
Tests for weather_ensemble.py.

All tests mock requests.Session so no real HTTP calls are made.
We test:
1. Correct parsing of the Open-Meteo JSON response into a DataFrame.
2. Column naming convention (model prefix + member number).
3. Graceful degradation when one model fails (other model still returned).
4. Error cases (missing fields, empty response).
"""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.weather_ensemble import (
    EnsembleForecast,
    fetch_ensemble,
    _fetch_model,
)


# ---------------------------------------------------------------------------
# Helpers — build fake API responses
# ---------------------------------------------------------------------------

def _make_gfs_response(n_members: int = 3, n_hours: int = 4) -> dict:
    """Build a minimal fake Open-Meteo GFS ensemble JSON response."""
    times = [f"2024-07-15T{h:02d}:00" for h in range(n_hours)]
    hourly: dict = {"time": times}
    for i in range(1, n_members + 1):
        hourly[f"temperature_2m_member{i:02d}"] = [70.0 + i + h * 0.5 for h in range(n_hours)]
    return {
        "latitude": 41.85,
        "longitude": -87.65,
        "hourly": hourly,
    }


def _make_ecmwf_response(n_members: int = 3, n_hours: int = 4) -> dict:
    """Build a minimal fake Open-Meteo ECMWF ensemble JSON response."""
    times = [f"2024-07-15T{h:02d}:00" for h in range(n_hours)]
    hourly: dict = {"time": times}
    for i in range(n_members):
        hourly[f"temperature_2m_member{i:02d}"] = [68.0 + i + h * 0.3 for h in range(n_hours)]
    return {
        "latitude": 41.85,
        "longitude": -87.65,
        "hourly": hourly,
    }


def _mock_response(data: dict, status_code: int = 200) -> MagicMock:
    """Build a mock requests.Response."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = data
    resp.raise_for_status = MagicMock()  # no-op for 200
    return resp


# ---------------------------------------------------------------------------
# _fetch_model
# ---------------------------------------------------------------------------

def test_fetch_model_returns_dataframe_with_correct_shape():
    """_fetch_model() returns a DataFrame with n_hours rows and n_members columns."""
    session = MagicMock()
    session.get.return_value = _mock_response(_make_gfs_response(n_members=3, n_hours=4))

    df = _fetch_model(41.85, -87.65, "gfs025", 3, session)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (4, 3)          # 4 hours × 3 members


def test_fetch_model_columns_prefixed_with_model_name():
    """Column names should be 'gfs025_member01', not 'temperature_2m_member01'."""
    session = MagicMock()
    session.get.return_value = _mock_response(_make_gfs_response(n_members=2, n_hours=2))

    df = _fetch_model(41.85, -87.65, "gfs025", 1, session)

    assert "gfs025_member01" in df.columns
    assert "gfs025_member02" in df.columns
    # Original name should not appear
    assert not any("temperature_2m" in c for c in df.columns)


def test_fetch_model_raises_on_missing_hourly_key():
    """_fetch_model() raises ValueError if 'hourly' key is absent from response."""
    session = MagicMock()
    session.get.return_value = _mock_response({"latitude": 41.85})

    with pytest.raises(ValueError, match="missing 'hourly' key"):
        _fetch_model(41.85, -87.65, "gfs025", 1, session)


def test_fetch_model_raises_when_no_member_columns():
    """_fetch_model() raises ValueError if the response has no member columns."""
    session = MagicMock()
    data = {"hourly": {"time": ["2024-07-15T00:00"], "temperature_2m": [70.0]}}
    session.get.return_value = _mock_response(data)

    with pytest.raises(ValueError, match="no ensemble members"):
        _fetch_model(41.85, -87.65, "gfs025", 1, session)


def test_fetch_model_raises_on_http_error():
    """_fetch_model() propagates HTTP errors from raise_for_status()."""
    import requests as req
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.side_effect = req.HTTPError("503 Service Unavailable")
    session.get.return_value = resp

    with pytest.raises(req.HTTPError):
        _fetch_model(41.85, -87.65, "gfs025", 1, session)


# ---------------------------------------------------------------------------
# fetch_ensemble
# ---------------------------------------------------------------------------

def test_fetch_ensemble_combines_gfs_and_ecmwf():
    """fetch_ensemble() merges GFS and ECMWF into one DataFrame."""
    session = MagicMock()

    gfs_data = _make_gfs_response(n_members=3, n_hours=4)
    ecmwf_data = _make_ecmwf_response(n_members=3, n_hours=4)

    # First call → GFS, second call → ECMWF
    session.get.side_effect = [
        _mock_response(gfs_data),
        _mock_response(ecmwf_data),
    ]

    result = fetch_ensemble(41.85, -87.65, models=["gfs025", "ecmwf_ifs04"], session=session)

    assert isinstance(result, EnsembleForecast)
    assert result.n_members == 6          # 3 GFS + 3 ECMWF
    assert "gfs025" in result.models_fetched
    assert "ecmwf_ifs04" in result.models_fetched
    assert result.lat == 41.85
    assert result.lon == -87.65


def test_fetch_ensemble_degrades_gracefully_on_one_model_failure():
    """fetch_ensemble() returns data from the working model if one fails."""
    session = MagicMock()

    import requests as req
    bad_resp = MagicMock()
    bad_resp.raise_for_status.side_effect = req.HTTPError("500")

    good_resp = _mock_response(_make_gfs_response(n_members=2, n_hours=4))

    # ECMWF fails, GFS succeeds
    session.get.side_effect = [bad_resp, good_resp]

    result = fetch_ensemble(
        41.85, -87.65,
        models=["ecmwf_ifs04", "gfs025"],
        session=session,
    )

    assert result.n_members == 2
    assert result.models_fetched == ["gfs025"]


def test_fetch_ensemble_raises_when_all_models_fail():
    """fetch_ensemble() raises RuntimeError if every model call fails."""
    session = MagicMock()
    session.get.side_effect = ConnectionError("network down")

    with pytest.raises(RuntimeError, match="All ensemble models failed"):
        fetch_ensemble(41.85, -87.65, models=["gfs025"], session=session)


def test_fetch_ensemble_index_is_datetimeindex():
    """The returned DataFrame index should be a timezone-aware DatetimeIndex."""
    session = MagicMock()
    session.get.return_value = _mock_response(_make_gfs_response(n_members=2, n_hours=3))

    result = fetch_ensemble(41.85, -87.65, models=["gfs025"], session=session)
    assert isinstance(result.members_df.index, pd.DatetimeIndex)
    assert result.members_df.index.tzinfo is not None


def test_fetch_ensemble_valid_times_property():
    """EnsembleForecast.valid_times returns a list of datetime objects."""
    session = MagicMock()
    session.get.return_value = _mock_response(_make_gfs_response(n_members=2, n_hours=3))

    result = fetch_ensemble(41.85, -87.65, models=["gfs025"], session=session)
    assert len(result.valid_times) == 3
    assert all(isinstance(t, datetime) for t in result.valid_times)
