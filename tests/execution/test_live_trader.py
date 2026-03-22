"""
Tests for live_trader.py — double-gate guard and order placement.

KEY DESIGN: We never actually place a real order. All tests use a mocked
KalshiClient. The real tests here are:
  1. The double-gate blocks construction when either gate is closed.
  2. execute() logs BEFORE placing the order.
  3. execute() marks trade 'failed' if the API call raises.
  4. execute() returns correct FillResult on success.
"""

import importlib
import os
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

from src.execution.live_trader import LiveTrader, ExecutionGateError
from src.execution.trade_logger import TradeLogger
from src.strategy.signals import Signal, TradeSignal, EVResult
from src.strategy.position_sizer import SizingResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_logger(tmp_path: Path) -> TradeLogger:
    return TradeLogger(db_path=tmp_path / "test.db")


def _mock_client(order_id: str = "test-order-uuid-123") -> MagicMock:
    client = MagicMock()
    client.create_order.return_value = order_id
    return client


def _buy_yes_signal(yes_ask: int = 40, edge: float = 0.20, p_model: float = 0.60) -> TradeSignal:
    ev = EVResult(
        side="YES",
        p_model=p_model,
        p_market=yes_ask / 100,
        cost_cents=yes_ask,
        gross_win_cents=100 - yes_ask,
        net_win_cents=(100 - yes_ask) * 0.93,
        ev_cents=10.0,
        edge=edge,
        fee_cents=(100 - yes_ask) * 0.07,
    )
    return TradeSignal(
        ticker="KXHIGH-CHI-20240715-73",
        city="chicago",
        signal=Signal.BUY_YES,
        ev=ev,
        p_model=p_model,
        market_yes_ask=yes_ask,
        market_no_ask=60,
    )


def _buy_no_signal(no_ask: int = 40, edge: float = 0.20, p_model: float = 0.40) -> TradeSignal:
    ev = EVResult(
        side="NO",
        p_model=p_model,
        p_market=no_ask / 100,
        cost_cents=no_ask,
        gross_win_cents=100 - no_ask,
        net_win_cents=(100 - no_ask) * 0.93,
        ev_cents=10.0,
        edge=edge,
        fee_cents=(100 - no_ask) * 0.07,
    )
    return TradeSignal(
        ticker="KXHIGH-CHI-20240715-73",
        city="chicago",
        signal=Signal.BUY_NO,
        ev=ev,
        p_model=p_model,
        market_yes_ask=60,
        market_no_ask=no_ask,
    )


def _hold_signal() -> TradeSignal:
    return TradeSignal(
        ticker="KXHIGH-CHI-20240715-73",
        city="chicago",
        signal=Signal.HOLD,
        ev=None,
        p_model=0.50,
        market_yes_ask=50,
        market_no_ask=50,
    )


def _sizing(bet: int = 200) -> SizingResult:
    return SizingResult(
        bet_cents=bet,
        kelly_fraction=0.20,
        kelly_bet_cents=200,
        live_bankroll=50_000,
        cap_reason=None,
    )


# ---------------------------------------------------------------------------
# Context manager: temporarily set TRADING_MODE=live in settings
# ---------------------------------------------------------------------------

from contextlib import contextmanager

@contextmanager
def _live_env():
    """Patch settings.TRADING_MODE to 'live' for the duration of the block."""
    from src.config import settings as s
    original = s.TRADING_MODE
    s.TRADING_MODE = "live"
    try:
        yield
    finally:
        s.TRADING_MODE = original


# ---------------------------------------------------------------------------
# Double-gate: Gate 1 (env) closed
# ---------------------------------------------------------------------------

def test_gate1_closed_raises_when_trading_mode_is_paper(tmp_path):
    """If TRADING_MODE != 'live', construction should raise even with CLI gate open."""
    from src.config import settings as s
    s.TRADING_MODE = "paper"  # Gate 1 closed
    try:
        with pytest.raises(ExecutionGateError, match="Gate 1"):
            LiveTrader(
                kalshi_client=_mock_client(),
                confirmed_live=True,  # Gate 2 open
                logger_instance=_make_logger(tmp_path),
            )
    finally:
        s.TRADING_MODE = "paper"


def test_gate1_closed_error_message_contains_current_mode(tmp_path):
    from src.config import settings as s
    s.TRADING_MODE = "paper"
    try:
        with pytest.raises(ExecutionGateError, match="paper"):
            LiveTrader(
                kalshi_client=_mock_client(),
                confirmed_live=True,
                logger_instance=_make_logger(tmp_path),
            )
    finally:
        s.TRADING_MODE = "paper"


# ---------------------------------------------------------------------------
# Double-gate: Gate 2 (CLI) closed
# ---------------------------------------------------------------------------

def test_gate2_closed_raises_when_confirmed_live_is_false(tmp_path):
    """If confirmed_live=False, construction should raise even with env gate open."""
    with _live_env():
        with pytest.raises(ExecutionGateError, match="Gate 2"):
            LiveTrader(
                kalshi_client=_mock_client(),
                confirmed_live=False,  # Gate 2 closed
                logger_instance=_make_logger(tmp_path),
            )


def test_gate2_closed_raises_when_confirmed_live_not_passed(tmp_path):
    """Default confirmed_live=False should also block construction."""
    with _live_env():
        with pytest.raises(ExecutionGateError):
            LiveTrader(
                kalshi_client=_mock_client(),
                logger_instance=_make_logger(tmp_path),
                # confirmed_live not passed → defaults to False
            )


# ---------------------------------------------------------------------------
# Double-gate: both gates closed
# ---------------------------------------------------------------------------

def test_both_gates_closed_raises(tmp_path):
    from src.config import settings as s
    s.TRADING_MODE = "paper"
    try:
        with pytest.raises(ExecutionGateError):
            LiveTrader(
                kalshi_client=_mock_client(),
                confirmed_live=False,
                logger_instance=_make_logger(tmp_path),
            )
    finally:
        s.TRADING_MODE = "paper"


# ---------------------------------------------------------------------------
# Both gates open — construction succeeds
# ---------------------------------------------------------------------------

def test_both_gates_open_construction_succeeds(tmp_path):
    with _live_env():
        lt = LiveTrader(
            kalshi_client=_mock_client(),
            confirmed_live=True,
            logger_instance=_make_logger(tmp_path),
        )
    assert lt is not None


# ---------------------------------------------------------------------------
# execute — log BEFORE order placement
# ---------------------------------------------------------------------------

def test_execute_logs_pending_before_api_call(tmp_path):
    """
    The 'pending' log entry must exist in the DB BEFORE create_order is called.
    We verify this by having create_order inspect the DB mid-call.
    """
    tl = _make_logger(tmp_path)
    trade_ids_at_call_time = []

    def capture_and_return(*args, **kwargs):
        # At the moment create_order is called, check what's in the DB
        open_trades = tl.get_all_trades()
        trade_ids_at_call_time.extend([t.id for t in open_trades if t.status == "pending"])
        return "test-order-uuid"

    client = MagicMock()
    client.create_order.side_effect = capture_and_return

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        lt.execute(_buy_yes_signal(), _sizing())

    assert len(trade_ids_at_call_time) > 0, "No 'pending' trade found when create_order was called"


# ---------------------------------------------------------------------------
# execute — successful fill
# ---------------------------------------------------------------------------

def test_execute_returns_fill_result_with_order_id(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client(order_id="kalshi-live-order-xyz")

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        result = lt.execute(_buy_yes_signal(yes_ask=40), _sizing(200))

    assert result.order_id == "kalshi-live-order-xyz"
    assert result.mode == "live"
    assert result.balance_after_cents is None  # live mode — Kalshi tracks balance


def test_execute_fills_correct_side_and_price(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        result = lt.execute(_buy_yes_signal(yes_ask=40), _sizing(200))

    assert result.side == "YES"
    assert result.fill_price_cents == 40


def test_execute_buy_no_uses_no_ask_price(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        result = lt.execute(_buy_no_signal(no_ask=35), _sizing(200))

    assert result.side == "NO"
    assert result.fill_price_cents == 35


def test_execute_calls_create_order_with_correct_args(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        lt.execute(_buy_yes_signal(yes_ask=40), _sizing(200))

    client.create_order.assert_called_once_with(
        ticker="KXHIGH-CHI-20240715-73",
        side="YES",
        price_cents=40,
        quantity=5,  # 200 // 40 = 5
    )


def test_execute_updates_db_to_filled_on_success(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client(order_id="order-123")

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        result = lt.execute(_buy_yes_signal(), _sizing())

    trade = tl.get_trade(result.trade_id)
    assert trade.status == "filled"
    assert trade.order_id == "order-123"


# ---------------------------------------------------------------------------
# execute — API failure
# ---------------------------------------------------------------------------

def test_execute_marks_trade_failed_when_api_raises(tmp_path):
    tl = _make_logger(tmp_path)
    client = MagicMock()
    client.create_order.side_effect = RuntimeError("API error")

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        with pytest.raises(RuntimeError, match="API error"):
            lt.execute(_buy_yes_signal(), _sizing())

    # The 'pending' record should have been updated to 'failed'
    all_trades = tl.get_all_trades()
    assert len(all_trades) == 1
    assert all_trades[0].status == "failed"


def test_execute_propagates_api_exception(tmp_path):
    """API exception should propagate to the caller (not be swallowed)."""
    tl = _make_logger(tmp_path)
    client = MagicMock()
    client.create_order.side_effect = ValueError("bad request")

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        with pytest.raises(ValueError, match="bad request"):
            lt.execute(_buy_yes_signal(), _sizing())


# ---------------------------------------------------------------------------
# execute — error cases
# ---------------------------------------------------------------------------

def test_execute_raises_on_hold_signal(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        with pytest.raises(ValueError, match="HOLD"):
            lt.execute(_hold_signal(), _sizing())


def test_execute_raises_on_zero_sizing(tmp_path):
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        with pytest.raises(ValueError, match="bet_cents"):
            lt.execute(_buy_yes_signal(), _sizing(bet=0))


# ---------------------------------------------------------------------------
# record_outcome
# ---------------------------------------------------------------------------

def test_record_outcome_win_logs_outcome_to_db(tmp_path):
    """A winning YES trade should log a positive pnl outcome."""
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        fill = lt.execute(_buy_yes_signal(yes_ask=40), _sizing(bet=200))

    pnl = lt.record_outcome(fill.trade_id, "yes")

    # Won: gross_win = (100 - 40) * 5 contracts = 300¢; after 7% fee ≈ 279¢
    assert pnl > 0
    open_trades = tl.get_open_trades(mode="live")
    assert all(t.id != fill.trade_id for t in open_trades)  # no longer open


def test_record_outcome_loss_logs_zero_pnl(tmp_path):
    """A losing YES trade records pnl=0 (cost was already deducted at fill)."""
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        fill = lt.execute(_buy_yes_signal(yes_ask=40), _sizing(bet=200))

    pnl = lt.record_outcome(fill.trade_id, "no")  # we bought YES, market settled NO

    assert pnl == 0.0
    open_trades = tl.get_open_trades(mode="live")
    assert all(t.id != fill.trade_id for t in open_trades)  # no longer open


def test_record_outcome_does_not_alter_kalshi_balance(tmp_path):
    """record_outcome for live trades must not touch any simulated balance state."""
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)
        fill = lt.execute(_buy_yes_signal(), _sizing(bet=200))

    # There should be no 'paper_balance_cents' key set by live record_outcome
    balance_state = tl.get_state("paper_balance_cents")
    lt.record_outcome(fill.trade_id, "yes")
    assert tl.get_state("paper_balance_cents") == balance_state  # unchanged


def test_record_outcome_raises_for_unknown_trade_id(tmp_path):
    """record_outcome raises ValueError when trade_id doesn't exist in DB."""
    tl = _make_logger(tmp_path)
    client = _mock_client()

    with _live_env():
        lt = LiveTrader(kalshi_client=client, confirmed_live=True, logger_instance=tl)

    with pytest.raises(ValueError, match="not found"):
        lt.record_outcome(9999, "yes")
