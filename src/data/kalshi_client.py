"""
Kalshi API wrapper — authentication, market lookup, balance.

The SDK uses RSA-PSS signing: every request is signed with your private key,
and Kalshi verifies it with the public key you uploaded to their dashboard.
This means no password is ever sent over the wire.

Retry policy:
- 429 (rate limited) and 5xx (server errors) are retried with backoff.
- 4xx client errors (bad ticker, auth failure) are NOT retried — they won't
  fix themselves. We raise immediately so the caller knows something is wrong.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass
from typing import Optional

import requests
import kalshi_python
from kalshi_python import ApiException

from src.config import settings

logger = logging.getLogger(__name__)

# These status codes are transient — worth retrying.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Production API host (default in the SDK).
_KALSHI_HOST = "https://api.elections.kalshi.com/trade-api/v2"


# ---------------------------------------------------------------------------
# Return types — plain dataclasses so callers don't import kalshi_python types
# ---------------------------------------------------------------------------

@dataclass
class MarketInfo:
    ticker: str
    event_ticker: str
    series_ticker: str
    title: str
    subtitle: str
    status: str          # 'open' | 'closed' | 'settled' | 'unopened'
    yes_bid: Optional[int]   # cents (0-99)
    yes_ask: Optional[int]
    no_bid: Optional[int]
    no_ask: Optional[int]
    close_time: Optional[str]
    open_interest: Optional[int] = None   # total contracts traded (if available)


@dataclass
class Orderbook:
    ticker: str
    # Each entry is [price_cents, quantity] sorted best-to-worst.
    yes_levels: list[tuple[int, int]]   # bid side for YES
    no_levels: list[tuple[int, int]]    # bid side for NO  (= ask side for YES)


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

def _retry(fn, *args, **kwargs):
    """
    Call fn(*args, **kwargs) with exponential backoff on transient errors.

    Why not a decorator? We want callers to pass a bound method and its args
    at the call site without wrapping the whole class in decorators.
    The backoff sequence comes from settings so it's testable/configurable.
    """
    last_exc: Optional[Exception] = None

    for attempt, wait in enumerate(settings.BACKOFF_SEQUENCE):
        try:
            return fn(*args, **kwargs)
        except ApiException as exc:
            if exc.status not in _RETRYABLE_STATUS:
                # Client error (400, 401, 403, 404) — re-raise immediately.
                # Retrying won't help; the caller needs to know.
                raise
            last_exc = exc
            logger.warning(
                "Kalshi API transient error (attempt %d/%d): HTTP %s — %s. "
                "Retrying in %.0fs.",
                attempt + 1, len(settings.BACKOFF_SEQUENCE),
                exc.status, exc.reason, wait,
            )
            time.sleep(wait)
        except Exception as exc:
            # Network-level error (connection reset, timeout, etc.)
            last_exc = exc
            logger.warning(
                "Kalshi API network error (attempt %d/%d): %s. "
                "Retrying in %.0fs.",
                attempt + 1, len(settings.BACKOFF_SEQUENCE), exc, wait,
            )
            time.sleep(wait)

    # All retries exhausted.
    raise RuntimeError(
        f"Kalshi API call failed after {len(settings.BACKOFF_SEQUENCE)} attempts."
    ) from last_exc


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class KalshiClient:
    """
    Thin wrapper around kalshi_python that:
    1. Handles RSA auth setup.
    2. Exposes clean methods returning plain dataclasses.
    3. Applies retry logic on every call.
    """

    def __init__(
        self,
        key_id: Optional[str] = None,
        private_key_path: Optional[str] = None,
    ) -> None:
        """
        key_id and private_key_path default to settings values.
        Accept overrides so tests can pass fake paths without touching settings.
        """
        self._key_id = key_id or settings.KALSHI_API_KEY_ID
        self._key_path = str(private_key_path or settings.KALSHI_PRIVATE_KEY_PATH)

        config = kalshi_python.Configuration(host=_KALSHI_HOST)
        self._client = kalshi_python.KalshiClient(configuration=config)
        self._client.set_kalshi_auth(self._key_id, self._key_path)

        # Sub-API objects — thin wrappers around the underlying HTTP client.
        self._markets = kalshi_python.MarketsApi(self._client)
        self._portfolio = kalshi_python.PortfolioApi(self._client)

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def get_markets(
        self,
        series_ticker: Optional[str] = None,
        status: str = "open",
        limit: int = 100,
    ) -> list[MarketInfo]:
        """
        Fetch markets, optionally filtered by series_ticker and status.

        status: Kalshi API values are 'open', 'closed', 'settled', 'unopened'.
                Use 'open' to get markets currently tradeable. Defaults to 'open'.
        series_ticker: e.g. "KXHIGH" narrows results to weather high-temp markets.
        Returns an empty list if no markets match — never raises on empty result.

        Pagination: Kalshi returns a cursor for next-page fetching. We follow
        all pages so callers always get the full result set.
        """
        markets: list[MarketInfo] = []
        cursor: Optional[str] = None

        while True:
            response = _retry(
                self._markets.get_markets,
                series_ticker=series_ticker,
                status=status,
                limit=limit,
                cursor=cursor,
            )
            page = response.markets or []
            for m in page:
                # open_interest: try common SDK attribute names; falls back to None
                # if the field is absent (depends on Kalshi SDK version).
                oi = (
                    getattr(m, "open_interest", None)
                    or getattr(m, "volume", None)
                )
                markets.append(MarketInfo(
                    ticker=m.ticker or "",
                    event_ticker=m.event_ticker or "",
                    series_ticker=m.series_ticker or "",
                    title=m.title or "",
                    subtitle=m.subtitle or "",
                    status=m.status or "",
                    yes_bid=m.yes_bid,
                    yes_ask=m.yes_ask,
                    no_bid=m.no_bid,
                    no_ask=m.no_ask,
                    close_time=str(m.close_time) if m.close_time else None,
                    open_interest=int(oi) if oi is not None else None,
                ))
            cursor = response.cursor
            # If there's no cursor or the page was empty, we've reached the end.
            if not cursor or not page:
                break

        logger.info("get_markets: fetched %d markets (series=%s, status=%s)",
                    len(markets), series_ticker, status)
        return markets

    def get_orderbook(self, ticker: str, depth: int = 10) -> Orderbook:
        """
        Fetch the current order book for a market.

        depth: number of price levels to return (default 10).

        The Kalshi orderbook has two sides keyed "true" (YES) and "false" (NO).
        Each level is [price_cents, quantity].
        """
        response = _retry(self._markets.get_market_orderbook, ticker, depth=depth)
        book = response.orderbook

        yes_levels: list[tuple[int, int]] = []
        no_levels: list[tuple[int, int]] = []

        if book:
            if book.var_true:
                # var_true is the SDK's reserved-word workaround for "true"
                yes_levels = [(int(lvl.price), int(lvl.count))
                              for lvl in book.var_true if lvl.price is not None]
            if book.var_false:
                no_levels = [(int(lvl.price), int(lvl.count))
                             for lvl in book.var_false if lvl.price is not None]

        logger.debug("get_orderbook(%s): %d YES levels, %d NO levels",
                     ticker, len(yes_levels), len(no_levels))
        return Orderbook(ticker=ticker, yes_levels=yes_levels, no_levels=no_levels)

    def get_balance(self) -> int:
        """
        Return current account balance in cents.

        Why cents? Kalshi's API uses integer cents throughout to avoid
        floating-point rounding errors on monetary values.
        """
        response = _retry(self._portfolio.get_balance)
        balance = int(response.balance or 0)
        logger.info("get_balance: %d cents ($%.2f)", balance, balance / 100)
        return balance

    def get_market_result(self, ticker: str) -> Optional[str]:
        """
        Return the settlement result for a market ticker.

        Returns 'yes' or 'no' if the market has settled (status 'settled' or
        'finalized'). Returns None if still open or result cannot be determined.

        Uses raw HTTP instead of the SDK to avoid pydantic rejecting the
        'finalized' status value that Kalshi returns for resolved markets.
        Swallows exceptions and returns None so callers can safely iterate
        over many tickers without one failure stopping the rest.
        """
        url = f"{_KALSHI_HOST}/markets/{ticker}"
        auth = self._client.kalshi_auth
        headers = auth.create_auth_headers("GET", url)
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            market = resp.json().get("market") or {}
            status = (market.get("status") or "").lower()
            if status in ("settled", "finalized"):
                result = (market.get("result") or "").lower()
                return result if result in ("yes", "no") else None
            return None
        except Exception as exc:
            logger.warning("get_market_result(%s): failed — %s", ticker, exc)
            return None

    def create_order(
        self,
        ticker: str,
        side: str,
        price_cents: int,
        quantity: int,
    ) -> str:
        """
        Place a limit maker order and return the Kalshi order ID.

        Args:
            ticker:      Market ticker (e.g. 'KXHIGH-CHI-20240715-73').
            side:        'YES' or 'NO'.
            price_cents: Limit price in cents (1–99).
            quantity:    Number of contracts.

        Returns:
            order_id: Kalshi's UUID string for the order.

        Raises:
            ValueError:   if side is not 'YES' or 'NO'.
            RuntimeError: if the API response has no order_id.
            kalshi_python.ApiException: propagated from the SDK on 4xx errors.

        Why limit orders only?
            Maker limit orders are charged 7% fee on winnings only.
            Market/taker orders are charged 7% on the full notional. Never
            submit a market order — we pass type='limit' and action='buy'
            unconditionally.
        """
        if side not in ("YES", "NO"):
            raise ValueError(f"create_order: invalid side {side!r}. Must be 'YES' or 'NO'.")

        # Kalshi SDK uses yes_price for YES contracts and no_price for NO contracts.
        # We always place a limit buy (action='buy', type='limit').
        import kalshi_python
        if side == "YES":
            request = kalshi_python.CreateOrderRequest(
                ticker=ticker,
                action="buy",
                type="limit",
                count=quantity,
                yes_price=price_cents,
            )
        else:
            request = kalshi_python.CreateOrderRequest(
                ticker=ticker,
                action="buy",
                type="limit",
                count=quantity,
                no_price=price_cents,
            )

        response = _retry(self._portfolio.create_order, request)
        order = response.order
        if not order or not order.order_id:
            raise RuntimeError(
                f"create_order: API returned no order_id for {ticker} {side} "
                f"{quantity}×{price_cents}¢."
            )

        logger.info(
            "create_order: placed %s %s %d×%d¢ → order_id=%s",
            ticker, side, quantity, price_cents, order.order_id,
        )
        return order.order_id

    def create_sell_order(
        self,
        ticker: str,
        side: str,
        price_cents: int,
        quantity: int,
    ) -> str:
        """
        Place a limit sell order for an existing position.

        Used by the early-exit logic to close a position before expiry.
        We sell at the current bid (best price we can get immediately).

        Args:
            ticker:      Market ticker (e.g. 'KXHIGH-CHI-20240715-73').
            side:        'YES' or 'NO' — the side we originally bought.
            price_cents: Limit sell price (the current bid for our side).
            quantity:    Number of contracts to sell.

        Returns:
            order_id: Kalshi UUID string for the sell order.

        Raises:
            ValueError:   if side is not 'YES' or 'NO'.
            RuntimeError: if the API response has no order_id.
        """
        if side not in ("YES", "NO"):
            raise ValueError(
                f"create_sell_order: invalid side {side!r}. Must be 'YES' or 'NO'."
            )

        import kalshi_python
        if side == "YES":
            request = kalshi_python.CreateOrderRequest(
                ticker=ticker,
                action="sell",
                type="limit",
                count=quantity,
                yes_price=price_cents,
            )
        else:
            request = kalshi_python.CreateOrderRequest(
                ticker=ticker,
                action="sell",
                type="limit",
                count=quantity,
                no_price=price_cents,
            )

        response = _retry(self._portfolio.create_order, request)
        order = response.order
        if not order or not order.order_id:
            raise RuntimeError(
                f"create_sell_order: API returned no order_id for {ticker} {side} "
                f"{quantity}×{price_cents}¢."
            )

        logger.info(
            "create_sell_order: placed SELL %s %s %d×%d¢ → order_id=%s",
            ticker, side, quantity, price_cents, order.order_id,
        )
        return order.order_id
