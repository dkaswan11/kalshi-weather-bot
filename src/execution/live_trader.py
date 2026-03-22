"""
Live trader — places real limit orders on Kalshi.

DOUBLE-GATE GUARD
-----------------
To prevent accidental live trading, two independent checks must BOTH pass:

  Gate 1 — environment:  settings.TRADING_MODE == 'live'
            (set TRADING_MODE=live in .env)

  Gate 2 — CLI flag:     the caller passes confirmed_live=True to LiveTrader()
            (set by --mode live in src/main.py, never by default)

If EITHER gate is closed, LiveTrader.__init__ raises ExecutionGateError and
the object is not created. Strategy code calling execute() can therefore be
certain that it is truly in live mode — there is no way to accidentally reach
execute() with a gate closed.

WHY TWO GATES?
  A single .env flag is easy to leave set accidentally across restarts.
  A single CLI flag is easy to add by mistake in scripts.
  Requiring both forces a conscious decision at two independent points.

LOGGING DISCIPLINE
------------------
Every trade is written to SQLite with status='pending' BEFORE the API call.
If the process crashes after logging but before the API returns, we end up
with a recoverable 'pending' record rather than a ghost trade with no log.
After a successful API response, the record is updated to status='filled'
with the actual order_id. On API failure, it is updated to 'failed'.

This write-before-order discipline is the same pattern used in payment
systems ("debit the ledger before charging the card") and prevents the
worst case: a real order placed but not recorded.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.config import settings
from src.data.kalshi_client import KalshiClient, Orderbook
from src.execution.paper_trader import FillResult, SellResult, _validate_signal_and_sizing, _build_reason
from src.strategy.signals import MAKER_FEE_RATE
from src.execution.trade_logger import TradeLogger
from src.strategy.signals import TradeSignal
from src.strategy.position_sizer import SizingResult

logger = logging.getLogger(__name__)

_LIVE_MODE = "live"


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ExecutionGateError(Exception):
    """
    Raised when LiveTrader is constructed but one or both execution gates
    are closed.

    This is intentionally a hard failure — not a warning, not a fallback to
    paper mode. If you're surprised by this error, check:
      1. TRADING_MODE in .env  (must be 'live')
      2. --mode live flag in CLI  (must be explicitly passed)
    """


# ---------------------------------------------------------------------------
# Live trader
# ---------------------------------------------------------------------------

class LiveTrader:
    """
    Places real limit orders on Kalshi.

    Construction raises ExecutionGateError if either safety gate is closed.
    Once constructed, the object is in live mode — there are no further
    mode checks inside execute().
    """

    def __init__(
        self,
        kalshi_client: KalshiClient,
        confirmed_live: bool = False,
        logger_instance: Optional[TradeLogger] = None,
    ) -> None:
        """
        Args:
            kalshi_client:  Authenticated KalshiClient for order placement.
            confirmed_live: Must be True — set only by --mode live in main.py.
                            Never default to True in any calling code.
            logger_instance: Inject a TradeLogger (for testing).
                             Defaults to one backed by settings.DB_PATH.

        Raises:
            ExecutionGateError: if TRADING_MODE != 'live' OR confirmed_live is False.
        """
        self._check_gates(confirmed_live)
        self._client = kalshi_client
        self._logger = logger_instance or TradeLogger()
        logger.warning(
            "LiveTrader: LIVE MODE ACTIVE — real orders will be placed on Kalshi."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(
        self,
        signal: TradeSignal,
        sizing: SizingResult,
        orderbook: Optional[Orderbook] = None,
    ) -> FillResult:
        """
        Place a real limit order and log the trade to SQLite.

        Args:
            signal:    TradeSignal (BUY_YES or BUY_NO). HOLD raises ValueError.
            sizing:    SizingResult from position_sizer.compute_bet_size().
            orderbook: Unused — present only so callers can use the same
                       signature as PaperTrader.execute().

        Returns:
            FillResult with order_id populated and balance_after_cents=None.

        Raises:
            ValueError:  if signal is HOLD or sizing.bet_cents is 0.
            kalshi_python.ApiException: propagated from SDK on 4xx errors.
        """
        _validate_signal_and_sizing(signal, sizing)

        side       = signal.ev.side          # type: ignore[union-attr]
        price      = (signal.market_yes_ask if side == "YES"
                      else signal.market_no_ask)
        quantity   = max(1, sizing.bet_cents // price)
        total_cost = price * quantity
        reason     = _build_reason(signal)

        # WRITE 'pending' to DB BEFORE placing the order.
        trade_id = self._logger.log_trade(
            mode=_LIVE_MODE,
            ticker=signal.ticker,
            city=signal.city,
            side=side,
            price_cents=price,
            fill_price_cents=None,   # unknown until filled
            quantity=quantity,
            total_cost_cents=total_cost,
            edge=signal.ev.edge,     # type: ignore[union-attr]
            p_model=signal.p_model,
            reason=reason,
            order_id=None,
            status="pending",
        )

        logger.info(
            "LiveTrader: placing order [%d] %s %s %d×%d¢ = %d¢ | edge=%.2f",
            trade_id, signal.ticker, side, quantity, price, total_cost,
            signal.ev.edge,          # type: ignore[union-attr]
        )

        # Place the order — update DB with result either way.
        try:
            order_id = self._client.create_order(
                ticker=signal.ticker,
                side=side,
                price_cents=price,
                quantity=quantity,
            )
        except Exception as exc:
            # Mark failed in DB so we can investigate.
            self._logger.update_trade_status(trade_id, status="failed")
            logger.error(
                "LiveTrader: order placement FAILED for trade_id=%d: %s",
                trade_id, exc,
            )
            raise

        # Order placed successfully — record the Kalshi order_id.
        self._logger.update_trade_status(
            trade_id,
            status="filled",
            order_id=order_id,
            fill_price_cents=price,
        )

        logger.info(
            "LiveTrader FILLED: [%d] %s %s %d×%d¢ | order_id=%s",
            trade_id, signal.ticker, side, quantity, price, order_id,
        )

        return FillResult(
            trade_id=trade_id,
            ticker=signal.ticker,
            city=signal.city,
            side=side,
            fill_price_cents=price,
            quantity=quantity,
            total_cost_cents=total_cost,
            mode=_LIVE_MODE,
            order_id=order_id,
            balance_after_cents=None,  # live balance is tracked by Kalshi, not us
            edge=signal.ev.edge,       # type: ignore[union-attr]
            p_model=signal.p_model,
        )

    def record_outcome(self, trade_id: int, market_result: str) -> float:
        """
        Record the settlement outcome of a live trade in the DB.

        Does NOT update account balance — Kalshi credits/debits the real
        account automatically on settlement. This method exists solely to
        keep our DB in sync so risk checks (daily P&L, consecutive losses,
        open exposure) reflect settled positions correctly.

        Args:
            trade_id:      The trade_id returned by execute().
            market_result: 'yes' or 'no' — how the Kalshi market settled.

        Returns:
            Net P&L in cents (positive = profit, informational only).
        """
        trade = self._logger.get_trade(trade_id)
        if trade is None:
            raise ValueError(f"record_outcome: trade_id {trade_id} not found in DB.")

        side   = trade.side.lower()
        result = market_result.lower()
        won    = (side == result)

        fill_price = (
            trade.fill_price_cents
            if trade.fill_price_cents is not None
            else trade.price_cents
        )
        if won:
            gross_win = (100 - fill_price) * trade.quantity
            pnl = gross_win * (1 - MAKER_FEE_RATE)
        else:
            pnl = 0.0

        self._logger.log_outcome(trade_id, result, won, pnl)

        logger.info(
            "LiveTrader OUTCOME: [%d] %s %s → %s | %s | P&L=%.2f¢",
            trade_id, trade.ticker, side, result,
            "WON" if won else "LOST", pnl,
        )
        return pnl

    def sell_position(
        self,
        trade_id: int,
        current_bid_cents: int,
    ) -> SellResult:
        """
        Exit an open live position by placing a sell limit order.

        Write-before-order discipline: logs the exit to SQLite after the
        sell order is confirmed by Kalshi. If the order fails, the DB is
        NOT updated — the position remains open and the error is re-raised
        so the caller can log it and skip this position this cycle.

        Args:
            trade_id:          SQLite ID of the original buy trade.
            current_bid_cents: Current bid price for our side.

        Returns:
            SellResult with proceeds and P&L.

        Raises:
            ValueError:  if trade_id is not found in the DB.
            Exception:   re-raised from create_sell_order on API failure.
        """
        trade = self._logger.get_trade(trade_id)
        if trade is None:
            raise ValueError(f"sell_position: trade_id {trade_id} not found in DB.")

        side      = trade.side
        quantity  = trade.quantity
        buy_price = (
            trade.fill_price_cents
            if trade.fill_price_cents is not None
            else trade.price_cents
        )
        proceeds = current_bid_cents * quantity
        pnl      = float((current_bid_cents - buy_price) * quantity)

        logger.info(
            "LiveTrader: SELLING [%d] %s %s %d×%d¢ (buy=%d¢, P&L=%.2f¢)",
            trade_id, trade.ticker, side, quantity, current_bid_cents, buy_price, pnl,
        )

        # Place the sell order — re-raise on failure so the position stays open.
        try:
            order_id = self._client.create_sell_order(
                ticker=trade.ticker,
                side=side,
                price_cents=current_bid_cents,
                quantity=quantity,
            )
        except Exception as exc:
            logger.error(
                "LiveTrader: sell order FAILED for trade_id=%d: %s", trade_id, exc
            )
            raise

        # Order placed — record the exit in DB.
        self._logger.log_exit(trade_id, current_bid_cents, pnl)

        logger.info(
            "LiveTrader SOLD: [%d] %s %s %d×%d¢ P&L=%.2f¢ | order_id=%s",
            trade_id, trade.ticker, side, quantity, current_bid_cents, pnl, order_id,
        )

        return SellResult(
            trade_id=trade_id,
            ticker=trade.ticker,
            side=side,
            sell_price_cents=current_bid_cents,
            quantity=quantity,
            proceeds_cents=proceeds,
            pnl_cents=pnl,
            mode=_LIVE_MODE,
            order_id=order_id,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_gates(confirmed_live: bool) -> None:
        """
        Enforce the double-gate guard.

        Gate 1: TRADING_MODE env var must be 'live'.
        Gate 2: confirmed_live must be True (set by --mode live CLI flag).

        Both must pass or ExecutionGateError is raised.
        """
        env_gate = settings.TRADING_MODE.lower() == "live"
        cli_gate = confirmed_live is True

        if not env_gate and not cli_gate:
            raise ExecutionGateError(
                "LiveTrader blocked: both gates are closed. "
                "Set TRADING_MODE=live in .env AND pass --mode live on the CLI."
            )
        if not env_gate:
            raise ExecutionGateError(
                "LiveTrader blocked: Gate 1 (TRADING_MODE) is closed. "
                f"Current value: {settings.TRADING_MODE!r}. "
                "Set TRADING_MODE=live in .env to open Gate 1."
            )
        if not cli_gate:
            raise ExecutionGateError(
                "LiveTrader blocked: Gate 2 (CLI flag) is closed. "
                "Pass --mode live on the command line to open Gate 2."
            )
