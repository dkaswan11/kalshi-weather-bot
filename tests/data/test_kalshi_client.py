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


def _make_market(**kwargs) -> MagicMock:
    """Build a minimal mock Market object."""
    defaults = dict(
        ticker="KXTEMP-CHI-2024-73T",
        event_ticker="KXTEMP-CHI-2024",
        series_ticker="KXTEMP",
        title="Chicago High Temp",
        subtitle="Will the high be 73°F?",
        status="active",
        yes_bid=45,
        yes_ask=55,
        no_bid=45,
        no_ask=55,
        close_time=None,
    )
    defaults.update(kwargs)
    m = MagicMock()
    for k, v in defaults.items():
        setattr(m, k, v)
    return m


# ---------------------------------------------------------------------------
# get_markets
# ---------------------------------------------------------------------------

def test_get_markets_returns_market_info(mock_sdk_client):
    """get_markets() converts SDK Market objects to MarketInfo dataclasses."""
    client, mock_markets, _ = mock_sdk_client

    market = _make_market()
    mock_markets.get_markets.return_value = MagicMock(
        markets=[market], cursor=None
    )

    result = client.get_markets(series_ticker="KXTEMP")

    assert len(result) == 1
    assert isinstance(result[0], MarketInfo)
    assert result[0].ticker == "KXTEMP-CHI-2024-73T"
    assert result[0].yes_bid == 45
    assert result[0].status == "active"


def test_get_markets_follows_pagination(mock_sdk_client):
    """get_markets() keeps fetching pages until cursor is None."""
    client, mock_markets, _ = mock_sdk_client

    page1 = MagicMock(markets=[_make_market(ticker="MKT-1")], cursor="cursor-abc")
    page2 = MagicMock(markets=[_make_market(ticker="MKT-2")], cursor=None)
    mock_markets.get_markets.side_effect = [page1, page2]

    result = client.get_markets()

    assert len(result) == 2
    assert result[0].ticker == "MKT-1"
    assert result[1].ticker == "MKT-2"
    assert mock_markets.get_markets.call_count == 2


def test_get_markets_empty_response(mock_sdk_client):
    """get_markets() returns an empty list when no markets exist."""
    client, mock_markets, _ = mock_sdk_client

    mock_markets.get_markets.return_value = MagicMock(markets=[], cursor=None)
    result = client.get_markets()
    assert result == []


# ---------------------------------------------------------------------------
# get_orderbook
# ---------------------------------------------------------------------------

def test_get_orderbook_parses_yes_and_no_levels(mock_sdk_client):
    """get_orderbook() extracts YES and NO price levels from the SDK response."""
    client, mock_markets, _ = mock_sdk_client

    yes_level = MagicMock(price=55, count=100)
    no_level = MagicMock(price=45, count=200)

    inner_book = MagicMock()
    inner_book.var_true = [yes_level]
    inner_book.var_false = [no_level]

    mock_markets.get_market_orderbook.return_value = MagicMock(orderbook=inner_book)

    result = client.get_orderbook("KXTEMP-CHI-2024-73T", depth=5)

    assert isinstance(result, Orderbook)
    assert result.ticker == "KXTEMP-CHI-2024-73T"
    assert result.yes_levels == [(55, 100)]
    assert result.no_levels == [(45, 200)]


def test_get_orderbook_empty_book(mock_sdk_client):
    """get_orderbook() returns empty level lists when the book is empty."""
    client, mock_markets, _ = mock_sdk_client

    inner_book = MagicMock()
    inner_book.var_true = []
    inner_book.var_false = []
    mock_markets.get_market_orderbook.return_value = MagicMock(orderbook=inner_book)

    result = client.get_orderbook("KXTEMP-CHI-2024-73T")
    assert result.yes_levels == []
    assert result.no_levels == []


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
