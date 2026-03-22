"""
Tests for paper_trader.py — simulated order execution.

Covers:
  - Balance initialisation and persistence
  - Fill price simulation from orderbook / fallback
  - Trade logging
  - Balance update after fill
  - record_outcome (win / loss)
  - Error cases (HOLD signal, zero sizing, insufficient balance)
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.data.kalshi_client import Orderbook
from src.execution.paper_trader import PaperTrader, FillResult, SellResult
from src.execution.trade_logger import TradeLogger
from src.strategy.signals import Signal, TradeSignal, EVResult
from src.strategy.position_sizer import SizingResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_logger(tmp_path: Path) -> TradeLogger:
    return TradeLogger(db_path=tmp_path / "test.db")


def _buy_yes_signal(
    yes_ask: int = 40,
    no_ask: int = 60,
    edge: float = 0.20,
    p_model: float = 0.60,
) -> TradeSignal:
    ev = EVResult(
        side="YES",
        p_model=p_model,
        p_market=yes_ask / 100,
        cost_cents=yes_ask,
        gross_win_cents=100 - yes_ask,
        net_win_cents=(100 - yes_ask) * 0.93,
        ev_cents=(100 - yes_ask) * 0.93 * p_model - yes_ask * (1 - p_model),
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
        market_no_ask=no_ask,
    )


def _buy_no_signal(
    yes_ask: int = 60,
    no_ask: int = 40,
    edge: float = 0.20,
    p_model: float = 0.40,
) -> TradeSignal:
    ev = EVResult(
        side="NO",
        p_model=p_model,
        p_market=no_ask / 100,
        cost_cents=no_ask,
        gross_win_cents=100 - no_ask,
        net_win_cents=(100 - no_ask) * 0.93,
        ev_cents=(100 - no_ask) * 0.93 * p_model - no_ask * (1 - p_model),
        edge=edge,
        fee_cents=(100 - no_ask) * 0.07,
    )
    return TradeSignal(
        ticker="KXHIGH-CHI-20240715-73",
        city="chicago",
        signal=Signal.BUY_NO,
        ev=ev,
        p_model=p_model,
        market_yes_ask=yes_ask,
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


def _orderbook(yes_bid: int = 38, no_bid: int = 58) -> Orderbook:
    """
    yes_levels[0][0] = best YES bid → NO ask = 100 - yes_bid
    no_levels[0][0]  = best NO bid  → YES ask = 100 - no_bid
    """
    return Orderbook(
        ticker="KXHIGH-CHI-20240715-73",
        yes_levels=[(yes_bid, 10)],
        no_levels=[(no_bid, 10)],
    )


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def test_balance_initialised_at_starting_amount(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    assert pt.balance_cents == 50_000


def test_balance_not_reset_on_second_instance(tmp_path):
    """If balance already persisted, a new PaperTrader should not reset it."""
    tl = _make_logger(tmp_path)
    pt1 = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    # Simulate a trade by directly reducing balance
    tl.set_state("paper_balance_cents", "45000")

    pt2 = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    assert pt2.balance_cents == 45_000  # persisted value, not starting


# ---------------------------------------------------------------------------
# execute — fill price from orderbook
# ---------------------------------------------------------------------------

def test_execute_buy_yes_fill_price_from_orderbook(tmp_path):
    """BUY_YES fill price = 100 - no_levels[0][0]."""
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    # no_bid = 58 → YES ask = 100 - 58 = 42
    ob = _orderbook(no_bid=58)
    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(), ob)
    assert result.fill_price_cents == 42


def test_execute_buy_no_fill_price_from_orderbook(tmp_path):
    """BUY_NO fill price = 100 - yes_levels[0][0]."""
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    # yes_bid = 38 → NO ask = 100 - 38 = 62
    ob = _orderbook(yes_bid=38)
    result = pt.execute(_buy_no_signal(no_ask=60), _sizing(), ob)
    assert result.fill_price_cents == 62


def test_execute_falls_back_to_signal_price_when_no_orderbook(tmp_path):
    """Without orderbook, fill price should equal signal market price."""
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(), orderbook=None)
    assert result.fill_price_cents == 40


def test_execute_falls_back_to_signal_price_when_orderbook_empty(tmp_path):
    """Empty orderbook levels → fall back to signal price."""
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    empty_ob = Orderbook(ticker="KXHIGH-CHI-20240715-73", yes_levels=[], no_levels=[])
    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(), empty_ob)
    assert result.fill_price_cents == 40


# ---------------------------------------------------------------------------
# execute — balance update
# ---------------------------------------------------------------------------

def test_execute_deducts_total_cost_from_balance(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(bet=200), orderbook=None)
    # fill_price=40, quantity=200//40=5, total_cost=200
    expected_balance = 50_000 - result.total_cost_cents
    assert pt.balance_cents == expected_balance
    assert result.balance_after_cents == expected_balance


def test_execute_balance_persisted_in_sqlite(tmp_path):
    """Balance update should survive a new PaperTrader reading from same DB."""
    tl = _make_logger(tmp_path)
    pt1 = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    result = pt1.execute(_buy_yes_signal(yes_ask=40), _sizing(bet=200), orderbook=None)

    pt2 = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    assert pt2.balance_cents == result.balance_after_cents


# ---------------------------------------------------------------------------
# execute — FillResult fields
# ---------------------------------------------------------------------------

def test_execute_returns_correct_fill_result_fields(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40, edge=0.20, p_model=0.60), _sizing(200), None)

    assert result.ticker == "KXHIGH-CHI-20240715-73"
    assert result.city == "chicago"
    assert result.side == "YES"
    assert result.mode == "paper"
    assert result.order_id is None
    assert result.edge == pytest.approx(0.20)
    assert result.p_model == pytest.approx(0.60)
    assert result.trade_id > 0


def test_execute_quantity_derived_from_sizing_and_fill_price(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    # bet_cents=200, fill_price=40 → quantity=5
    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(200), None)
    assert result.quantity == 5
    assert result.total_cost_cents == 200


# ---------------------------------------------------------------------------
# execute — trade logged to SQLite
# ---------------------------------------------------------------------------

def test_execute_logs_trade_to_db(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(), _sizing(), None)

    trade = tl.get_trade(result.trade_id)
    assert trade is not None
    assert trade.mode == "paper"
    assert trade.status == "simulated"
    assert trade.ticker == "KXHIGH-CHI-20240715-73"


# ---------------------------------------------------------------------------
# execute — error cases
# ---------------------------------------------------------------------------

def test_execute_raises_on_hold_signal(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    with pytest.raises(ValueError, match="HOLD"):
        pt.execute(_hold_signal(), _sizing(), None)


def test_execute_raises_on_zero_sizing(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    with pytest.raises(ValueError, match="bet_cents"):
        pt.execute(_buy_yes_signal(), _sizing(bet=0), None)


def test_execute_raises_on_insufficient_balance(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=10)

    with pytest.raises(RuntimeError, match="insufficient"):
        pt.execute(_buy_yes_signal(yes_ask=40), _sizing(bet=500), None)


# ---------------------------------------------------------------------------
# record_outcome — win
# ---------------------------------------------------------------------------

def test_record_outcome_win_adds_payout_to_balance(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(200), None)
    balance_before = pt.balance_cents

    pt.record_outcome(result.trade_id, "yes")  # we bought YES, market settled YES → WIN

    # On win: payout = int(100 * qty * (1 - 0.07))
    expected_payout = int(100 * result.quantity * (1 - 0.07))
    assert pt.balance_cents == balance_before + expected_payout


def test_record_outcome_win_returns_positive_pnl(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(200), None)
    pnl = pt.record_outcome(result.trade_id, "yes")
    assert pnl > 0


# ---------------------------------------------------------------------------
# record_outcome — loss
# ---------------------------------------------------------------------------

def test_record_outcome_loss_does_not_change_balance(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(200), None)
    balance_after_buy = pt.balance_cents

    pt.record_outcome(result.trade_id, "no")  # we bought YES, market settled NO → LOSS
    assert pt.balance_cents == balance_after_buy


def test_record_outcome_loss_returns_zero_pnl(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(200), None)
    pnl = pt.record_outcome(result.trade_id, "no")
    assert pnl == 0.0


def test_record_outcome_raises_on_unknown_trade_id(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    with pytest.raises(ValueError, match="not found"):
        pt.record_outcome(9999, "yes")


# ---------------------------------------------------------------------------
# Fill price clamping
# ---------------------------------------------------------------------------

def test_fill_price_clamped_to_1_99(tmp_path):
    """Orderbook price outside [1, 99] should be clamped."""
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    # no_bid = 0 → YES ask = 100 - 0 = 100 → clamped to 99
    extreme_ob = Orderbook(
        ticker="KXHIGH-CHI-20240715-73",
        yes_levels=[(99, 10)],
        no_levels=[(0, 10)],
    )
    result = pt.execute(_buy_yes_signal(yes_ask=40), _sizing(200), extreme_ob)
    assert result.fill_price_cents == 99


# ---------------------------------------------------------------------------
# sell_position
# ---------------------------------------------------------------------------

def _buy_and_get_trade_id(tmp_path: Path, buy_price: int = 40, bet: int = 200) -> tuple:
    """Helper: create a PaperTrader, execute a buy, return (pt, tl, trade_id)."""
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    result = pt.execute(_buy_yes_signal(yes_ask=buy_price), _sizing(bet=bet), None)
    return pt, tl, result.trade_id


def test_sell_position_returns_sell_result(tmp_path):
    """sell_position returns a SellResult with correct ticker and side."""
    pt, tl, trade_id = _buy_and_get_trade_id(tmp_path)
    sell = pt.sell_position(trade_id, current_bid_cents=35)
    assert isinstance(sell, SellResult)
    assert sell.trade_id == trade_id
    assert sell.ticker == "KXHIGH-CHI-20240715-73"
    assert sell.side == "YES"
    assert sell.mode == "paper"
    assert sell.order_id is None


def test_sell_position_proceeds_added_to_balance(tmp_path):
    """Balance should increase by sell_price × quantity after sell."""
    pt, tl, trade_id = _buy_and_get_trade_id(tmp_path, buy_price=40, bet=200)
    balance_before_sell = pt.balance_cents
    sell = pt.sell_position(trade_id, current_bid_cents=35)
    assert pt.balance_cents == balance_before_sell + sell.proceeds_cents


def test_sell_position_profit_when_price_rises(tmp_path):
    """Selling higher than buy price produces positive P&L."""
    pt, tl, trade_id = _buy_and_get_trade_id(tmp_path, buy_price=40)
    sell = pt.sell_position(trade_id, current_bid_cents=55)
    # buy_price=40, qty = 200//40 = 5, sell=55 → pnl = (55-40)*5 = 75¢
    assert sell.pnl_cents > 0
    assert sell.pnl_cents == pytest.approx((55 - 40) * sell.quantity)


def test_sell_position_loss_when_price_falls(tmp_path):
    """Selling lower than buy price produces negative P&L."""
    pt, tl, trade_id = _buy_and_get_trade_id(tmp_path, buy_price=40)
    sell = pt.sell_position(trade_id, current_bid_cents=25)
    assert sell.pnl_cents < 0
    assert sell.pnl_cents == pytest.approx((25 - 40) * sell.quantity)


def test_sell_position_removes_trade_from_open_list(tmp_path):
    """After sell_position, the trade should no longer appear in get_open_trades."""
    pt, tl, trade_id = _buy_and_get_trade_id(tmp_path)
    assert any(t.id == trade_id for t in tl.get_open_trades())
    pt.sell_position(trade_id, current_bid_cents=30)
    assert not any(t.id == trade_id for t in tl.get_open_trades())


def test_sell_position_raises_on_unknown_trade_id(tmp_path):
    tl = _make_logger(tmp_path)
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)
    with pytest.raises(ValueError, match="not found"):
        pt.sell_position(9999, current_bid_cents=30)
