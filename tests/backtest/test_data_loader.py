"""
Tests for data_loader.py — mocked HTTP responses, no real API calls.
"""

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest
import requests

from src.backtest.data_loader import (
    DataLoader,
    MarketRecord,
    WeatherRecord,
    BacktestRow,
    parse_ticker,
    CITY_CODE_MAP,    # backwards-compat alias for CITY_SUFFIX_MAP
    CITY_SUFFIX_MAP,
    ALL_WEATHER_SERIES,
    _date_to_ts,
    _dollars_to_cents,
    _midpoint_cents,
)


# ---------------------------------------------------------------------------
# parse_ticker
#
# Real Kalshi ticker format (2026):
#   KXHIGH{SUFFIX}-{YYMONDD}-{BRACKET}
#   e.g. KXHIGHCHI-26MAR22-B64.5 → chicago, 2026-03-22, bracket [64, 65)
# ---------------------------------------------------------------------------

def test_parse_ticker_bracket_market():
    """KXHIGHCHI-26MAR22-B64.5 → chicago, 2026-03-22, bracket [64, 65)."""
    result = parse_ticker("KXHIGHCHI-26MAR22-B64.5")
    assert result is not None
    assert result["city"] == "chicago"
    assert result["date"] == "2026-03-22"
    assert result["bracket_low"] == 64.0
    assert result["bracket_high"] == 65.0


def test_parse_ticker_whole_number_bracket():
    """KXHIGHCHI-24JUL15-B73.5 → bracket [73, 74)."""
    result = parse_ticker("KXHIGHCHI-24JUL15-B73.5")
    assert result is not None
    assert result["bracket_low"] == 73.0
    assert result["bracket_high"] == 74.0


def test_parse_ticker_nyc():
    """City suffix NY → new_york."""
    result = parse_ticker("KXHIGHNY-24AUG01-B85.5")
    assert result is not None
    assert result["city"] == "new_york"


def test_parse_ticker_case_insensitive():
    """Parser should be case-insensitive for the ticker."""
    result = parse_ticker("kxhighchi-26mar22-b64.5")
    assert result is not None
    assert result["city"] == "chicago"


def test_parse_ticker_threshold_returns_none():
    """Threshold markets (T prefix) are above/below markets — not bracket markets, skip them."""
    result = parse_ticker("KXHIGHCHI-26MAR22-T65")
    assert result is None


def test_parse_ticker_unknown_city_returns_none():
    """Unknown city suffix should return None."""
    result = parse_ticker("KXHIGHZZZ-24JUL15-B73.5")
    assert result is None


def test_parse_ticker_wrong_prefix_returns_none():
    """Wrong series prefix should return None."""
    result = parse_ticker("KXLOWCHI-26MAR22-B64.5")
    assert result is None


def test_parse_ticker_bad_date_returns_none():
    """Invalid month abbreviation should return None."""
    result = parse_ticker("KXHIGHCHI-26XYZ22-B64.5")
    assert result is None


def test_parse_ticker_bad_bracket_returns_none():
    """Non-numeric bracket value should return None."""
    result = parse_ticker("KXHIGHCHI-26MAR22-BNOTNUM")
    assert result is None


def test_parse_ticker_all_supported_cities():
    """All series in ALL_WEATHER_SERIES should parse to a known city."""
    import re
    for series in ALL_WEATHER_SERIES:
        suffix = re.sub(r"^KXHIGH", "", series)
        city = CITY_SUFFIX_MAP.get(suffix)
        assert city is not None, f"{series} not in CITY_SUFFIX_MAP"


# ---------------------------------------------------------------------------
# DataLoader — weather fetching (mocked HTTP)
# ---------------------------------------------------------------------------

def _mock_archive_response(temp_f: float) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "daily": {"time": ["2024-07-15"], "temperature_2m_max": [temp_f]}
    }
    return resp


def _mock_forecast_response(temps_f: list[float], date_prefix: str = "2024-07-15") -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    times = [f"{date_prefix}T{h:02d}:00" for h in range(len(temps_f))]
    resp.json.return_value = {
        "hourly": {"time": times, "temperature_2m": temps_f}
    }
    return resp


def test_fetch_weather_record_returns_correct_structure(tmp_path):
    """_fetch_weather_record combines archive + forecast into a WeatherRecord."""
    session = MagicMock()
    # First call = archive (actual high), second call = historical forecast
    session.get.side_effect = [
        _mock_archive_response(75.0),
        _mock_forecast_response([72.0, 74.0, 76.0, 73.0]),
    ]

    loader = DataLoader(cache_dir=tmp_path, session=session, n_synthetic_members=10)
    rec = loader._fetch_weather_record("chicago", 41.98, -87.90, "2024-07-15")

    assert isinstance(rec, WeatherRecord)
    assert rec.actual_high_f == 75.0
    assert rec.forecast_high_f == 76.0     # max of forecast temps
    assert len(rec.ensemble_members) == 10
    assert rec.city == "chicago"
    assert rec.date == "2024-07-15"


def test_fetch_weather_record_ensemble_members_near_forecast(tmp_path):
    """Synthetic ensemble members should be centred around forecast_high."""
    session = MagicMock()
    session.get.side_effect = [
        _mock_archive_response(75.0),
        _mock_forecast_response([72.0, 73.0, 74.0, 75.0, 76.0] * 5),
    ]
    loader = DataLoader(cache_dir=tmp_path, session=session,
                        n_synthetic_members=100, synthetic_noise_std=3.0)
    rec = loader._fetch_weather_record("chicago", 41.98, -87.90, "2024-07-15")

    members = rec.ensemble_members
    mean = sum(members) / len(members)
    assert abs(mean - rec.forecast_high_f) < 1.5  # mean within 1.5°F of forecast


def test_fetch_weather_record_deterministic_seed(tmp_path):
    """Same city/date should always produce the same ensemble members."""
    session1 = MagicMock()
    session1.get.side_effect = [
        _mock_archive_response(75.0),
        _mock_forecast_response([74.0, 75.0, 76.0, 74.0]),
    ]
    session2 = MagicMock()
    session2.get.side_effect = [
        _mock_archive_response(75.0),
        _mock_forecast_response([74.0, 75.0, 76.0, 74.0]),
    ]

    loader1 = DataLoader(cache_dir=tmp_path / "a", session=session1, n_synthetic_members=5)
    loader2 = DataLoader(cache_dir=tmp_path / "b", session=session2, n_synthetic_members=5)

    rec1 = loader1._fetch_weather_record("chicago", 41.98, -87.90, "2024-07-15")
    rec2 = loader2._fetch_weather_record("chicago", 41.98, -87.90, "2024-07-15")

    assert rec1.ensemble_members == rec2.ensemble_members


def test_fetch_actual_high_raises_on_empty_response(tmp_path):
    """_fetch_actual_high raises ValueError when API returns no data."""
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"daily": {"time": [], "temperature_2m_max": []}}
    session.get.return_value = resp

    loader = DataLoader(cache_dir=tmp_path, session=session)
    with pytest.raises(ValueError, match="No actual high data"):
        loader._fetch_actual_high(41.98, -87.90, "2024-07-15")


def test_fetch_actual_high_propagates_http_error(tmp_path):
    """_fetch_actual_high propagates HTTP errors."""
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("503")
    session.get.return_value = resp

    loader = DataLoader(cache_dir=tmp_path, session=session)
    with pytest.raises(requests.HTTPError):
        loader._fetch_actual_high(41.98, -87.90, "2024-07-15")


def test_fetch_forecast_high_takes_max_of_day(tmp_path):
    """_fetch_forecast_high returns the max temperature across all hours on target_date."""
    session = MagicMock()
    # Target date 2024-07-15 with mixed temps
    temps = [70.0, 71.0, 75.0, 73.0, 72.0, 74.0]
    session.get.return_value = _mock_forecast_response(temps)

    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_forecast_high(41.98, -87.90, "2024-07-15", "2024-07-14")
    assert result == 75.0


def test_fetch_forecast_high_raises_when_no_hours_for_target(tmp_path):
    """Raises ValueError if no hours match the target date."""
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    # All times are on 2024-07-14, not 2024-07-15
    resp.json.return_value = {
        "hourly": {
            "time": ["2024-07-14T00:00", "2024-07-14T01:00"],
            "temperature_2m": [70.0, 71.0],
        }
    }
    session.get.return_value = resp

    loader = DataLoader(cache_dir=tmp_path, session=session)
    with pytest.raises(ValueError, match="No forecast hours"):
        loader._fetch_forecast_high(41.98, -87.90, "2024-07-15", "2024-07-14")


# ---------------------------------------------------------------------------
# CSV cache round-trip
# ---------------------------------------------------------------------------

def test_market_csv_round_trip(tmp_path):
    """Write then read market CSV returns identical records."""
    loader = DataLoader(cache_dir=tmp_path)
    records = [
        MarketRecord("KXHIGH-CHI-20240715-73", "chicago", "2024-07-15",
                     73.0, 74.0, "yes", 45, "2024-07-15T20:00:00"),
        MarketRecord("KXHIGH-NYC-20240715-85", "new_york", "2024-07-15",
                     85.0, 86.0, "no",  65, "2024-07-15T20:00:00"),
    ]
    path = tmp_path / "test_markets.csv"
    loader._write_market_csv(path, records)
    loaded = loader._read_market_csv(path)

    assert len(loaded) == 2
    assert loaded[0].ticker == "KXHIGH-CHI-20240715-73"
    assert loaded[0].result == "yes"
    assert loaded[0].last_price_yes == 45
    assert loaded[1].city == "new_york"


def test_weather_csv_round_trip(tmp_path):
    """Write then read weather CSV returns an equivalent WeatherRecord."""
    loader = DataLoader(cache_dir=tmp_path)
    rec = WeatherRecord(
        city="chicago", date="2024-07-15",
        lat=41.98, lon=-87.90,
        forecast_high_f=74.0, actual_high_f=75.0,
        ensemble_members=[72.1, 73.4, 74.8, 76.2, 70.9],
    )
    path = tmp_path / "test_weather.csv"
    loader._write_weather_csv(path, rec)
    loaded = loader._read_weather_csv(path, "chicago", 41.98, -87.90)

    assert loaded is not None
    assert loaded.city == "chicago"
    assert loaded.forecast_high_f == 74.0
    assert loaded.actual_high_f == 75.0
    assert len(loaded.ensemble_members) == 5
    assert abs(loaded.ensemble_members[0] - 72.1) < 0.01


def test_load_weather_record_uses_cache_on_second_call(tmp_path):
    """Second call should use cache — session.get should only be called once."""
    session = MagicMock()
    session.get.side_effect = [
        _mock_archive_response(75.0),
        _mock_forecast_response([72.0, 74.0, 76.0, 73.0]),
    ]

    loader = DataLoader(cache_dir=tmp_path, session=session, n_synthetic_members=5)
    rec1 = loader.load_weather_record("chicago", 41.98, -87.90, "2024-07-15")
    rec2 = loader.load_weather_record("chicago", 41.98, -87.90, "2024-07-15")

    assert session.get.call_count == 2   # Only the 2 calls for the first fetch
    assert rec1.actual_high_f == rec2.actual_high_f


def test_load_weather_record_returns_none_on_failure(tmp_path):
    """load_weather_record returns None (not raises) when fetch fails."""
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("500")
    session.get.return_value = resp

    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader.load_weather_record("chicago", 41.98, -87.90, "2024-07-15")
    assert result is None


def test_load_settled_markets_returns_empty_without_client(tmp_path):
    """Without a KalshiClient, should return empty list (not crash)."""
    loader = DataLoader(cache_dir=tmp_path, kalshi_client=None)
    result = loader.load_settled_markets("KXHIGHCHI", "2024-01-01", "2024-06-30")
    assert result == []


def test_load_settled_markets_accepts_list_of_series(tmp_path):
    """load_settled_markets accepts a list of series tickers."""
    loader = DataLoader(cache_dir=tmp_path, kalshi_client=None)
    result = loader.load_settled_markets(["KXHIGHCHI", "KXHIGHMIA"], "2024-01-01", "2024-06-30")
    assert result == []   # no client, so empty — but no crash


# ---------------------------------------------------------------------------
# _date_to_ts
# ---------------------------------------------------------------------------

def test_date_to_ts_returns_integer():
    ts = _date_to_ts("2024-07-15")
    assert isinstance(ts, int)
    assert ts > 0


def test_date_to_ts_end_of_day_is_later():
    ts_start = _date_to_ts("2024-07-15", end_of_day=False)
    ts_end   = _date_to_ts("2024-07-15", end_of_day=True)
    assert ts_end > ts_start


# ---------------------------------------------------------------------------
# _dollars_to_cents
# ---------------------------------------------------------------------------

def test_dollars_to_cents_typical_value():
    assert _dollars_to_cents("0.4500") == 45

def test_dollars_to_cents_one_cent():
    assert _dollars_to_cents("0.0100") == 1

def test_dollars_to_cents_99_cents():
    assert _dollars_to_cents("0.9900") == 99

def test_dollars_to_cents_rejects_zero():
    """0¢ is a post-settlement price — excluded."""
    assert _dollars_to_cents("0.0000") is None

def test_dollars_to_cents_rejects_100():
    """100¢ is a post-settlement price — excluded."""
    assert _dollars_to_cents("1.0000") is None

def test_dollars_to_cents_none_input():
    assert _dollars_to_cents(None) is None

def test_dollars_to_cents_unparseable():
    assert _dollars_to_cents("not-a-number") is None


# ---------------------------------------------------------------------------
# _midpoint_cents
# ---------------------------------------------------------------------------

def test_midpoint_cents_typical():
    assert _midpoint_cents("0.4000", "0.5000") == 45

def test_midpoint_cents_one_side_none():
    assert _midpoint_cents(None, "0.5000") is None

def test_midpoint_cents_both_none():
    assert _midpoint_cents(None, None) is None

def test_midpoint_cents_excludes_post_settlement_spread():
    """bid=0¢, ask=100¢ (post-settlement spread) → midpoint 50¢ BUT bid=0 is excluded."""
    # Both are at settlement extremes — _dollars_to_cents filters them out
    assert _midpoint_cents("0.0000", "1.0000") is None


# ---------------------------------------------------------------------------
# _fetch_market_vwap
# ---------------------------------------------------------------------------

def _mock_auth():
    auth = MagicMock()
    auth.create_auth_headers.return_value = {"Authorization": "mock"}
    return auth


def _mock_trades_response(trades: list) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"trades": trades, "cursor": None}
    return resp


def test_fetch_market_vwap_computes_vwap(tmp_path):
    """VWAP = sum(yes_price × count) / sum(count)."""
    session = MagicMock()
    session.get.return_value = _mock_trades_response([
        {"yes_price": 40, "count": 10},
        {"yes_price": 60, "count": 10},
    ])
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "2024-07-15T20:00:00Z",
        _mock_auth(),
        "https://api.example.com",
    )
    # VWAP = (40×10 + 60×10) / 20 = 50
    assert result == 50


def test_fetch_market_vwap_weights_by_count(tmp_path):
    """Higher-count trades should dominate the VWAP."""
    session = MagicMock()
    session.get.return_value = _mock_trades_response([
        {"yes_price": 30, "count": 1},    # tiny weight
        {"yes_price": 70, "count": 99},   # dominates
    ])
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "2024-07-15T20:00:00Z",
        _mock_auth(),
        "https://api.example.com",
    )
    # VWAP ≈ (30×1 + 70×99) / 100 = 6960/100 = 69.6 → rounds to 70
    assert result == 70


def test_fetch_market_vwap_returns_none_on_empty_trades(tmp_path):
    """No trades in window → None."""
    session = MagicMock()
    session.get.return_value = _mock_trades_response([])
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "2024-07-15T20:00:00Z",
        _mock_auth(),
        "https://api.example.com",
    )
    assert result is None


def test_fetch_market_vwap_returns_none_on_missing_close_time(tmp_path):
    """Empty close_time → None without making an HTTP call."""
    session = MagicMock()
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "",
        _mock_auth(),
        "https://api.example.com",
    )
    assert result is None
    session.get.assert_not_called()


def test_fetch_market_vwap_returns_none_on_bad_close_time(tmp_path):
    """Unparseable close_time → None without making an HTTP call."""
    session = MagicMock()
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "not-a-timestamp",
        _mock_auth(),
        "https://api.example.com",
    )
    assert result is None
    session.get.assert_not_called()


def test_fetch_market_vwap_returns_none_on_http_error(tmp_path):
    """HTTP error → None (caller falls back to last_price)."""
    session = MagicMock()
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("503")
    session.get.return_value = resp
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "2024-07-15T20:00:00Z",
        _mock_auth(),
        "https://api.example.com",
    )
    assert result is None


def test_fetch_market_vwap_skips_trades_with_zero_count(tmp_path):
    """Trades with count=0 should be ignored — they contribute no weight."""
    session = MagicMock()
    session.get.return_value = _mock_trades_response([
        {"yes_price": 99, "count": 0},   # should be ignored
        {"yes_price": 45, "count": 5},
    ])
    loader = DataLoader(cache_dir=tmp_path, session=session)
    result = loader._fetch_market_vwap(
        "KXHIGHCHI-24JUL15-B73.5",
        "2024-07-15T20:00:00Z",
        _mock_auth(),
        "https://api.example.com",
    )
    assert result == 45


# ---------------------------------------------------------------------------
# _fetch_settled_markets — entry price fallback chain
#
# Kalshi does NOT retain trade history for settled markets — the
# /markets/{ticker}/trades endpoint returns 404 for finalised markets.
# _fetch_settled_markets therefore does NOT call _fetch_market_vwap; it
# uses the entry price directly from the market object (last_price → yes_ask
# → 50¢ neutral fallback).
# ---------------------------------------------------------------------------

def _make_kalshi_client_mock(session: MagicMock) -> MagicMock:
    """Build a minimal KalshiClient mock that exposes the auth headers method."""
    auth = MagicMock()
    auth.create_auth_headers.return_value = {"Authorization": "mock"}
    kalshi = MagicMock()
    kalshi._client.kalshi_auth = auth
    return kalshi


def _mock_markets_page(markets: list, cursor: str = None) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"markets": markets, "cursor": cursor}
    return resp


def test_fetch_settled_markets_uses_previous_price_in_uncertainty_range(tmp_path):
    """previous_price_dollars in [5,95] → used as last_price_yes in cents."""
    session = MagicMock()
    kalshi = _make_kalshi_client_mock(session)
    session.get.return_value = _mock_markets_page([{
        "ticker": "KXHIGHCHI-24JUL15-B73.5",
        "previous_price_dollars": "0.3500",
        "result": "yes",
        "close_time": "2024-07-15T20:00:00Z",
    }])
    loader = DataLoader(cache_dir=tmp_path, session=session, kalshi_client=kalshi)
    records = loader._fetch_settled_markets("KXHIGHCHI", "2024-07-01", "2024-07-31")
    assert len(records) == 1
    assert records[0].last_price_yes == 35


def test_fetch_settled_markets_ignores_near_settlement_price(tmp_path):
    """previous_price_dollars at 1¢ (near-certain outcome) → skip, use 50¢."""
    session = MagicMock()
    kalshi = _make_kalshi_client_mock(session)
    session.get.return_value = _mock_markets_page([{
        "ticker": "KXHIGHCHI-24JUL15-B73.5",
        "previous_price_dollars": "0.0100",  # 1¢ = outcome already certain → exclude
        "result": "no",
        "close_time": "2024-07-15T20:00:00Z",
    }])
    loader = DataLoader(cache_dir=tmp_path, session=session, kalshi_client=kalshi)
    records = loader._fetch_settled_markets("KXHIGHCHI", "2024-07-01", "2024-07-31")
    assert len(records) == 1
    assert records[0].last_price_yes == 50


def test_fetch_settled_markets_falls_back_to_bid_ask_midpoint(tmp_path):
    """When previous_price is absent, use bid/ask midpoint if in [5,95] range."""
    session = MagicMock()
    kalshi = _make_kalshi_client_mock(session)
    session.get.return_value = _mock_markets_page([{
        "ticker": "KXHIGHCHI-24JUL15-B73.5",
        "previous_price_dollars": None,
        "previous_yes_bid_dollars": "0.3000",
        "previous_yes_ask_dollars": "0.4000",
        "result": "yes",
        "close_time": "2024-07-15T20:00:00Z",
    }])
    loader = DataLoader(cache_dir=tmp_path, session=session, kalshi_client=kalshi)
    records = loader._fetch_settled_markets("KXHIGHCHI", "2024-07-01", "2024-07-31")
    assert len(records) == 1
    assert records[0].last_price_yes == 35  # (30+40)/2 = 35


def test_fetch_settled_markets_falls_back_to_50_when_no_data(tmp_path):
    """When no price data at all (or all near-settlement), use 50¢."""
    session = MagicMock()
    kalshi = _make_kalshi_client_mock(session)
    session.get.return_value = _mock_markets_page([{
        "ticker": "KXHIGHCHI-24JUL15-B73.5",
        "previous_price_dollars": None,
        "previous_yes_bid_dollars": None,
        "previous_yes_ask_dollars": None,
        "result": "yes",
        "close_time": "2024-07-15T20:00:00Z",
    }])
    loader = DataLoader(cache_dir=tmp_path, session=session, kalshi_client=kalshi)
    records = loader._fetch_settled_markets("KXHIGHCHI", "2024-07-01", "2024-07-31")
    assert len(records) == 1
    assert records[0].last_price_yes == 50


def test_fetch_settled_markets_makes_no_trades_request(tmp_path):
    """Settled market fetch makes exactly one HTTP call — no VWAP trades request."""
    session = MagicMock()
    kalshi = _make_kalshi_client_mock(session)
    session.get.return_value = _mock_markets_page([{
        "ticker": "KXHIGHCHI-24JUL15-B73.5",
        "last_price": 55,
        "result": "yes",
        "close_time": "2024-07-15T20:00:00Z",
    }])
    loader = DataLoader(cache_dir=tmp_path, session=session, kalshi_client=kalshi)
    loader._fetch_settled_markets("KXHIGHCHI", "2024-07-01", "2024-07-31")
    # Only one HTTP call: the /markets list page — no /trades call.
    assert session.get.call_count == 1
