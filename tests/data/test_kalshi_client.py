"""
Tests for KalshiClient.

Strategy: mock the underlying kalshi_python API objects so we never make
real network calls. We test:
1. Correct data transformation (SDK model → our dataclasses).
2. Retry logic (transient errors are retried; client errors are not).
3. Pagination in get_markets (follows cursor until empty).
"""

import time
import pytest
from unittest.mock import MagicMock, patch, call

import kalshi_python
from kalshi_python import ApiException

from src.data.kalshi_client import KalshiClient, MarketInfo, Orderbook, _retry
from src.config import settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_sdk_client():
    """Patch KalshiClient to skip real RSA auth and return mock sub-APIs."""
    with patch("src.data.kalshi_client.kalshi_python.KalshiClient") as MockClient, \
         patch("src.data.kalshi_client.kalshi_python.MarketsApi") as MockMarketsApi, \
         patch("src.data.kalshi_client.kalshi_python.PortfolioApi") as MockPortfolioApi, \
         patch("src.data.kalshi_client.kalshi_python.Configuration"):

        mock_instance = MockClient.return_value
        mock_markets = MockMarketsApi.return_value
        mock_portfolio = MockPortfolioApi.return_value

        client = KalshiClient(key_id="test-key", private_key_path="/tmp/fake.pem")
        client._markets = mock_markets
        client._portfolio = mock_portfolio

        yield client, mock_markets, mock_portfolio


def _raw_markets_response(markets: list[dict], cursor: str | None = None) -> MagicMock:
    """Build a mock requests.Response for the /markets endpoint."""
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"markets": markets, "cursor": cursor}
    return resp


def _market_dict(**kwargs) -> dict:
    """Build a minimal raw market JSON dict (new _dollars field format)."""
    defaults = dict(
        ticker="KXTEMP-CHI-2024-73T",
        event_ticker="KXTEMP-CHI-2024",
        series_ticker="KXTEMP",
        title="Chicago High Temp",
        subtitle="Will the high be 73°F?",
        status="active",
        yes_bid_dollars="0.4500",
        yes_ask_dollars="0.5500",
        no_bid_dollars="0.4500",
        no_ask_dollars="0.5500",
        close_time=None,
        open_interest_fp="1000.00",
    )
    defaults.update(kwargs)
    return defaults


# ---------------------------------------------------------------------------
# get_markets
# ---------------------------------------------------------------------------

def test_get_markets_returns_market_info(mock_sdk_client):
    """get_markets() parses the new _dollars price fields into int cents."""
    client, _, _ = mock_sdk_client

    with patch("src.data.kalshi_client.requests.get",
               return_value=_raw_markets_response([_market_dict()])):
        result = client.get_markets(series_ticker="KXTEMP")

    assert len(result) == 1
    m = result[0]
    assert isinstance(m, MarketInfo)
    assert m.ticker == "KXTEMP-CHI-2024-73T"
    assert m.yes_bid == 45   # "0.4500" → 45¢
    assert m.yes_ask == 55   # "0.5500" → 55¢
    assert m.no_bid  == 45
    assert m.no_ask  == 55
    assert m.open_interest == 1000
    assert m.status == "active"


def test_get_markets_follows_pagination(mock_sdk_client):
    """get_markets() keeps fetching pages until cursor is None."""
    client, _, _ = mock_sdk_client

    page1 = _raw_markets_response([_market_dict(ticker="MKT-1")], cursor="cursor-abc")
    page2 = _raw_markets_response([_market_dict(ticker="MKT-2")], cursor=None)

    with patch("src.data.kalshi_client.requests.get", side_effect=[page1, page2]):
        result = client.get_markets()

    assert len(result) == 2
    assert result[0].ticker == "MKT-1"
    assert result[1].ticker == "MKT-2"


def test_get_markets_empty_response(mock_sdk_client):
    """get_markets() returns an empty list when no markets exist."""
    client, _, _ = mock_sdk_client

    with patch("src.data.kalshi_client.requests.get",
               return_value=_raw_markets_response([])):
        result = client.get_markets()
    assert result == []


# ---------------------------------------------------------------------------
# get_orderbook
# ---------------------------------------------------------------------------

def _raw_orderbook_response(yes_dollars=None, no_dollars=None) -> MagicMock:
    """Build a mock requests.Response for the /orderbook endpoint."""
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "orderbook_fp": {
            "yes_dollars": yes_dollars or [],
            "no_dollars":  no_dollars  or [],
        }
    }
    return resp


def test_get_orderbook_parses_yes_and_no_levels(mock_sdk_client):
    """get_orderbook() converts string-dollar price levels to int-cent tuples."""
    client, _, _ = mock_sdk_client

    with patch("src.data.kalshi_client.requests.get",
               return_value=_raw_orderbook_response(
                   yes_dollars=[["0.5500", "100.00"]],
                   no_dollars= [["0.4500", "200.00"]],
               )):
        result = client.get_orderbook("KXTEMP-CHI-2024-73T", depth=5)

    assert isinstance(result, Orderbook)
    assert result.ticker == "KXTEMP-CHI-2024-73T"
    assert result.yes_levels == [(55, 100)]
    assert result.no_levels  == [(45, 200)]


def test_get_orderbook_empty_book(mock_sdk_client):
    """get_orderbook() returns empty level lists when the book has no depth."""
    client, _, _ = mock_sdk_client

    with patch("src.data.kalshi_client.requests.get",
               return_value=_raw_orderbook_response()):
        result = client.get_orderbook("KXTEMP-CHI-2024-73T")
    assert result.yes_levels == []
    assert result.no_levels  == []


# ---------------------------------------------------------------------------
# get_balance
# ---------------------------------------------------------------------------

def test_get_balance_returns_cents(mock_sdk_client):
    """get_balance() returns an integer number of cents."""
    client, _, mock_portfolio = mock_sdk_client

    mock_portfolio.get_balance.return_value = MagicMock(balance=50000)
    balance = client.get_balance()

    assert balance == 50000
    assert isinstance(balance, int)


def test_get_balance_none_returns_zero(mock_sdk_client):
    """get_balance() returns 0 if the API returns None for balance."""
    client, _, mock_portfolio = mock_sdk_client

    mock_portfolio.get_balance.return_value = MagicMock(balance=None)
    assert client.get_balance() == 0


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------

def test_retry_succeeds_on_first_try():
    """_retry() returns the result immediately if no exception is raised."""
    fn = MagicMock(return_value="ok")
    assert _retry(fn, "arg1", key="val") == "ok"
    fn.assert_called_once_with("arg1", key="val")


def test_retry_retries_on_transient_error():
    """_retry() retries on 429/5xx and eventually succeeds."""
    err = ApiException(status=503, reason="Service Unavailable")
    fn = MagicMock(side_effect=[err, err, "success"])

    with patch("src.data.kalshi_client.time.sleep"):
        result = _retry(fn)

    assert result == "success"
    assert fn.call_count == 3


def test_retry_does_not_retry_client_errors():
    """_retry() raises immediately on 4xx errors (they won't fix on retry)."""
    err = ApiException(status=404, reason="Not Found")
    fn = MagicMock(side_effect=err)

    with pytest.raises(ApiException) as exc_info:
        _retry(fn)

    assert exc_info.value.status == 404
    fn.assert_called_once()   # no retries


def test_retry_raises_after_all_attempts_exhausted():
    """_retry() raises RuntimeError once the backoff sequence is exhausted."""
    err = ApiException(status=500, reason="Internal Server Error")
    fn = MagicMock(side_effect=err)

    with patch("src.data.kalshi_client.time.sleep"), \
         pytest.raises(RuntimeError, match="failed after"):
        _retry(fn)

    assert fn.call_count == len(settings.BACKOFF_SEQUENCE)


def test_retry_handles_network_errors():
    """_retry() retries on generic connection errors too."""
    fn = MagicMock(side_effect=[ConnectionError("timeout"), "recovered"])

    with patch("src.data.kalshi_client.time.sleep"):
        result = _retry(fn)

    assert result == "recovered"
    assert fn.call_count == 2


# ---------------------------------------------------------------------------
# get_market_result
# ---------------------------------------------------------------------------

def _mock_market_response(status: str, result: str | None) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = {"market": {"status": status, "result": result}}
    resp.raise_for_status = MagicMock()
    return resp


def test_get_market_result_returns_yes_when_settled(mock_sdk_client):
    """Returns 'yes' when the market status is 'settled' and result is 'yes'."""
    client, _, _ = mock_sdk_client
    with patch("src.data.kalshi_client.requests.get",
               return_value=_mock_market_response("settled", "yes")):
        assert client.get_market_result("KXHIGHCHI-26MAR22-B64.5") == "yes"


def test_get_market_result_returns_no_when_settled(mock_sdk_client):
    """Returns 'no' when the market status is 'settled' and result is 'no'."""
    client, _, _ = mock_sdk_client
    with patch("src.data.kalshi_client.requests.get",
               return_value=_mock_market_response("settled", "no")):
        assert client.get_market_result("KXHIGHCHI-26MAR22-B64.5") == "no"


def test_get_market_result_handles_finalized_status(mock_sdk_client):
    """'finalized' is treated identically to 'settled'."""
    client, _, _ = mock_sdk_client
    with patch("src.data.kalshi_client.requests.get",
               return_value=_mock_market_response("finalized", "no")):
        assert client.get_market_result("KXHIGHTBOS-26MAR22-B42.5") == "no"


def test_get_market_result_returns_none_when_active(mock_sdk_client):
    """Returns None when the market is still active/open."""
    client, _, _ = mock_sdk_client
    with patch("src.data.kalshi_client.requests.get",
               return_value=_mock_market_response("active", None)):
        assert client.get_market_result("KXHIGHCHI-26MAR22-B64.5") is None


def test_get_market_result_returns_none_on_network_error(mock_sdk_client):
    """Returns None (does not raise) when the HTTP call fails."""
    client, _, _ = mock_sdk_client
    with patch("src.data.kalshi_client.requests.get",
               side_effect=ConnectionError("timeout")):
        assert client.get_market_result("KXHIGHCHI-26MAR22-B64.5") is None
