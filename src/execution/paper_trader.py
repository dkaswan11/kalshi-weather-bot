"""
Paper trader — simulates order fills without placing real orders.

The paper trader mirrors the live trader's interface exactly. Strategy code
calls `execute(signal, sizing, orderbook)` without knowing which executor
it is talking to. This lets you switch from paper to live by swapping one
object — no other code changes needed.

FILL PRICE SIMULATION
---------------------
Real maker limit orders get a fill price from the opposing order side. We
approximate this by reading the live Kalshi orderbook:

  BUY YES:  fill at the best YES ask, which equals 100 - best_no_bid.
            In our Orderbook, no_levels[0][0] is the best NO bid.
            If no orderbook data exists, fall back to signal.market_yes_ask.

  BUY NO:   fill at the best NO ask = 100 - best_yes_bid.
            In our Orderbook, yes_levels[0][0] is the best YES bid.
            Fallback: signal.market_no_ask.

Why use orderbook prices instead of signal prices?
  signal.market_yes_ask reflects the MarketInfo snapshot (fetched seconds
  before signal generation). The orderbook is fetched right before the fill
  simulation, so it's fresher. In paper trading the difference is cosmetic,
  but it builds the right habits for live execution.

BALANCE TRACKING
----------------
The simulated balance starts at settings.STARTING_BANKROLL_CENTS and is
persisted in SQLite under the state key 'paper_balance_cents'. This survives
process restarts — if you restart the bot, the paper balance picks up where
it left off.

Balance changes:
  On BUY:        balance -= total_cost_cents  (cash locked in open position)
  On WIN settle: balance += 100 * quantity * (1 - MAKER_FEE_RATE)
  On LOSS settle: no change (cost was already deducted at buy time)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from src.config import settings
from src.data.kalshi_client import Orderbook
from src.execution.trade_logger import TradeLogger
from src.strategy.signals import Signal, TradeSignal, MAKER_FEE_RATE
from src.strategy.position_sizer import SizingResult

logger = logging.getLogger(__name__)

_BALANCE_STATE_KEY = "paper_balance_cents"
_PAPER_MODE = "paper"


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class FillResult:
    """
    Result of a simulated (or real) order fill.

    Both paper_trader and live_trader return this same type, which is
    what allows strategy code to be agnostic about which executor it uses.
    """
    trade_id: int              # SQLite row ID for this trade log entry
    ticker: str
    city: str
    side: str                  # 'YES' or 'NO'
    fill_price_cents: int      # price per contract at fill time
    quantity: int              # number of contracts filled
    total_cost_cents: int      # fill_price * quantity
    mode: str                  # 'paper' or 'live'
    order_id: Optional[str]    # None for paper, Kalshi order_id for live
    balance_after_cents: Optional[int]  # simulated balance (paper) / None (live)
    edge: float
    p_model: float


@dataclass
class SellResult:
    """
    Result of an early exit (selling an open position before expiry).

    Both paper_trader and live_trader return this same type so callers
    don't need to branch on mode.
    """
    trade_id: int              # SQLite row ID of the original buy trade
    ticker: str
    side: str                  # original side we bought ('YES' or 'NO')
    sell_price_cents: int      # price per contract at sell time (the bid)
    quantity: int
    proceeds_cents: int        # sell_price_cents * quantity
    pnl_cents: float           # (sell_price - buy_price) * quantity (negative = loss)
    mode: str                  # 'paper' or 'live'
    order_id: Optional[str]    # None for paper, Kalshi order_id for live


# ---------------------------------------------------------------------------
# Paper trader
# ---------------------------------------------------------------------------

class PaperTrader:
    """
    Simulates order execution against live Kalshi orderbook data.
    Logs every decision to SQLite. Never places a real order.
    """

    def __init__(
        self,
        logger_instance: Optional[TradeLogger] = None,
        starting_balance_cents: Optional[int] = None,
    ) -> None:
        """
        Args:
            logger_instance:        Inject a TradeLogger (for testing).
                                    Defaults to one backed by settings.DB_PATH.
            starting_balance_cents: Override the starting balance.
                                    Defaults to settings.STARTING_BANKROLL_CENTS.
                                    Only used on first run — persisted balance
                                    takes precedence on subsequent runs.
        """
        self._logger = logger_instance or TradeLogger()
        self._starting = starting_balance_cents or settings.STARTING_BANKROLL_CENTS

        # Initialise the persisted balance if this is the first run.
        if self._logger.get_state(_BALANCE_STATE_KEY) is None:
            self._logger.set_state(_BALANCE_STATE_KEY, str(self._starting))
            logger.info(
                "PaperTrader: initialised simulated balance at %d¢ ($%.2f)",
                self._starting, self._starting / 100,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def balance_cents(self) -> int:
        """Current simulated balance in cents (persisted in SQLite)."""
        raw = self._logger.get_state(_BALANCE_STATE_KEY, str(self._starting))
        return int(raw)

    def execute(
        self,
        signal: TradeSignal,
        sizing: SizingResult,
        orderbook: Optional[Orderbook] = None,
    ) -> FillResult:
        """
        Simulate an order fill and log it to SQLite.

        Args:
            signal:    TradeSignal from signals.generate_signal(). Must be
                       BUY_YES or BUY_NO — raises ValueError for HOLD.
            sizing:    SizingResult from position_sizer.compute_bet_size().
            orderbook: Live Kalshi orderbook for fill price simulation.
                       If None, falls back to signal's market prices.

        Returns:
            FillResult with all fill details and updated balance.

        Raises:
            ValueError:  if signal is HOLD or sizing.bet_cents is 0.
            RuntimeError: if simulated balance is insufficient.
        """
        _validate_signal_and_sizing(signal, sizing)

        fill_price = _simulate_fill_price(signal, orderbook)
        quantity   = max(1, sizing.bet_cents // fill_price)
        total_cost = fill_price * quantity

        if total_cost > self.balance_cents:
            raise RuntimeError(
                f"PaperTrader: insufficient simulated balance "
                f"({self.balance_cents}¢) for trade costing {total_cost}¢."
            )

        new_balance = self.balance_cents - total_cost
        reason = _build_reason(signal)

        # WRITE TO DB FIRST — same discipline as live trading.
        trade_id = self._logger.log_trade(
            mode=_PAPER_MODE,
            ticker=signal.ticker,
            city=signal.city,
            side=signal.ev.side,  # type: ignore[union-attr]
            price_cents=signal.ev.cost_cents,  # type: ignore[union-attr]
            fill_price_cents=fill_price,
            quantity=quantity,
            total_cost_cents=total_cost,
            edge=signal.ev.edge,  # type: ignore[union-attr]
            p_model=signal.p_model,
            reason=reason,
            order_id=None,
            status="simulated",
            simulated_balance_cents=new_balance,
        )

        # Update persisted balance AFTER successful DB write.
        self._logger.set_state(_BALANCE_STATE_KEY, str(new_balance))

        logger.info(
            "PaperTrader FILL: [%d] %s %s %d×%d¢ = %d¢ | "
            "balance %d¢ → %d¢ | edge=%.2f",
            trade_id, signal.ticker, signal.ev.side,  # type: ignore[union-attr]
            quantity, fill_price, total_cost,
            self.balance_cents + total_cost, new_balance,
            signal.ev.edge,  # type: ignore[union-attr]
        )

        return FillResult(
            trade_id=trade_id,
            ticker=signal.ticker,
            city=signal.city,
            side=signal.ev.side,  # type: ignore[union-attr]
            fill_price_cents=fill_price,
            quantity=quantity,
            total_cost_cents=total_cost,
            mode=_PAPER_MODE,
            order_id=None,
            balance_after_cents=new_balance,
            edge=signal.ev.edge,  # type: ignore[union-attr]
            p_model=signal.p_model,
        )

    def record_outcome(
        self,
        trade_id: int,
        market_result: str,
    ) -> float:
        """
        Record the settlement outcome for a paper trade and update balance.

        Args:
            trade_id:      The trade_id returned from execute().
            market_result: 'yes' or 'no' — how the Kalshi market settled.

        Returns:
            Net P&L in cents for this trade (positive = profit).
        """
        trade = self._logger.get_trade(trade_id)
        if trade is None:
            raise ValueError(f"record_outcome: trade_id {trade_id} not found in DB.")

        side   = trade.side.lower()     # 'yes' or 'no'
        result = market_result.lower()  # 'yes' or 'no'
        won    = (side == result)

        if won:
            gross_win = (100 - trade.fill_price_cents) * trade.quantity
            pnl = gross_win * (1 - MAKER_FEE_RATE)
        else:
            # Cost was already deducted at fill time; losing means no payout.
            pnl = 0.0

        # On a win, add the gross payout (100¢ × qty) minus fee back to balance.
        # On a loss, nothing to add — cost was deducted at fill time.
        if won:
            payout = int(100 * trade.quantity * (1 - MAKER_FEE_RATE))
            new_balance = self.balance_cents + payout
            self._logger.set_state(_BALANCE_STATE_KEY, str(new_balance))

        self._logger.log_outcome(trade_id, result, won, pnl)

        logger.info(
            "PaperTrader OUTCOME: [%d] %s %s → %s | %s | P&L=%.2f¢",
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
        Exit an open position early by simulating a sell at current_bid_cents.

        Called when the exit checker determines the position's edge has fallen
        below -MIN_EDGE_THRESHOLD (i.e., the probability model has turned
        strongly against us and we'd do better cutting the loss now).

        Balance accounting:
          At buy time:  balance -= fill_price * quantity  (cash locked in position)
          At sell time: balance += current_bid * quantity  (proceeds returned)
          Net P&L:      (sell_price - buy_price) * quantity  (negative = loss)

        Args:
            trade_id:          SQLite ID of the original buy trade.
            current_bid_cents: Current bid price for our side (what we can sell at).

        Returns:
            SellResult with P&L and updated position details.

        Raises:
            ValueError: if trade_id is not found in the DB.
        """
        trade = self._logger.get_trade(trade_id)
        if trade is None:
            raise ValueError(f"sell_position: trade_id {trade_id} not found in DB.")

        buy_price = (
            trade.fill_price_cents
            if trade.fill_price_cents is not None
            else trade.price_cents
        )
        quantity  = trade.quantity
        proceeds  = current_bid_cents * quantity
        pnl       = float((current_bid_cents - buy_price) * quantity)
        old_balance = self.balance_cents
        new_balance = old_balance + proceeds

        # Write exit record BEFORE updating balance — same write-first discipline
        # as buy execution. If the process crashes after log_exit but before
        # set_state, the DB reflects the exit and the balance is slightly off —
        # far better than the reverse (balance updated but trade still looks open).
        self._logger.log_exit(trade_id, current_bid_cents, pnl)
        self._logger.set_state(_BALANCE_STATE_KEY, str(new_balance))

        logger.info(
            "PaperTrader SELL: [%d] %s %s %d×%d¢ proceeds=%d¢ P&L=%.2f¢ | "
            "balance %d¢ → %d¢",
            trade_id, trade.ticker, trade.side, quantity, current_bid_cents,
            proceeds, pnl, old_balance, new_balance,
        )

        return SellResult(
            trade_id=trade_id,
            ticker=trade.ticker,
            side=trade.side,
            sell_price_cents=current_bid_cents,
            quantity=quantity,
            proceeds_cents=proceeds,
            pnl_cents=pnl,
            mode=_PAPER_MODE,
            order_id=None,
        )


# ---------------------------------------------------------------------------
# Shared helpers (also used by live_trader)
# ---------------------------------------------------------------------------

def _simulate_fill_price(
    signal: TradeSignal,
    orderbook: Optional[Orderbook],
) -> int:
    """
    Determine the fill price for a trade from the live orderbook.

    For BUY_YES:
      Best YES ask = 100 - best_no_bid (no_levels[0][0]).
      Fallback to signal.market_yes_ask.

    For BUY_NO:
      Best NO ask = 100 - best_yes_bid (yes_levels[0][0]).
      Fallback to signal.market_no_ask.

    We use max(1, min(99, price)) to ensure the price stays in a valid range.
    If the orderbook price diverges from the signal price by > 5¢, we log a
    warning — it means market conditions changed between signal gen and fill.
    """
    side = signal.ev.side if signal.ev else "YES"  # type: ignore[union-attr]
    signal_price = (
        signal.market_yes_ask if side == "YES" else signal.market_no_ask
    )

    if orderbook is None:
        return signal_price

    if side == "YES":
        if orderbook.no_levels:
            # no_levels[0][0] = best NO bid → YES ask = 100 - that
            best_yes_ask = 100 - orderbook.no_levels[0][0]
        else:
            best_yes_ask = signal_price
        fill_price = max(1, min(99, best_yes_ask))
    else:  # BUY_NO
        if orderbook.yes_levels:
            # yes_levels[0][0] = best YES bid → NO ask = 100 - that
            best_no_ask = 100 - orderbook.yes_levels[0][0]
        else:
            best_no_ask = signal_price
        fill_price = max(1, min(99, best_no_ask))

    divergence = abs(fill_price - signal_price)
    if divergence > 5:
        logger.warning(
            "_simulate_fill_price: orderbook price %d¢ diverges from signal "
            "price %d¢ by %d¢ for %s. Market may have moved.",
            fill_price, signal_price, divergence, signal.ticker,
        )

    return fill_price


def _validate_signal_and_sizing(signal: TradeSignal, sizing: SizingResult) -> None:
    if signal.signal == Signal.HOLD:
        raise ValueError(
            f"Cannot execute a HOLD signal for {signal.ticker}. "
            "Only BUY_YES, BUY_NO, GUARANTEED_YES, or GUARANTEED_NO signals "
            "should be passed to the executor."
        )
    if signal.ev is None:
        raise ValueError(f"TradeSignal for {signal.ticker} has no EVResult (ev is None).")
    if sizing.bet_cents <= 0:
        raise ValueError(
            f"SizingResult.bet_cents is {sizing.bet_cents} — nothing to trade."
        )


def _build_reason(signal: TradeSignal) -> str:
    ev = signal.ev  # type: ignore[union-attr]
    return (
        f"signal={signal.signal.value} p_model={signal.p_model:.3f} "
        f"p_market={ev.p_market:.3f} edge={ev.edge:.3f} "
        f"ev={ev.ev_cents:.1f}¢"
    )
