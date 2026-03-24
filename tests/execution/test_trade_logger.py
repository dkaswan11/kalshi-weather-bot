"""
Tests for trade_logger.py — SQLite persistence layer.

All tests use a tmp_path database so they never touch the real DB.
"""

import pytest
from pathlib import Path

from src.execution.trade_logger import TradeLogger, TradeRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_logger(tmp_path: Path) -> TradeLogger:
    return TradeLogger(db_path=tmp_path / "test.db")


def _log_one(tl: TradeLogger, **overrides) -> int:
    """Log a minimal trade record with sensible defaults."""
    defaults = dict(
        mode="paper",
        ticker="KXHIGH-CHI-20240715-73",
        city="chicago",
        side="YES",
        price_cents=40,
        quantity=5,
        total_cost_cents=200,
        edge=0.20,
        p_model=0.60,
        reason="test reason",
        status="simulated",
    )
    defaults.update(overrides)
    return tl.log_trade(**defaults)


# ---------------------------------------------------------------------------
# Schema initialisation
# ---------------------------------------------------------------------------

def test_creates_db_file(tmp_path):
    """TradeLogger should create the SQLite file on first use."""
    db = tmp_path / "fresh.db"
    assert not db.exists()
    TradeLogger(db_path=db)
    assert db.exists()


def test_schema_version_stored(tmp_path):
    """meta table should contain schema_version = '1'."""
    tl = _make_logger(tmp_path)
    # Access internal connection to inspect meta
    with tl._conn() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    assert row is not None
    assert row[0] == "1"


# ---------------------------------------------------------------------------
# log_trade
# ---------------------------------------------------------------------------

def test_log_trade_returns_positive_id(tmp_path):
    tl = _make_logger(tmp_path)
    trade_id = _log_one(tl)
    assert isinstance(trade_id, int)
    assert trade_id > 0


def test_log_trade_second_call_increments_id(tmp_path):
    tl = _make_logger(tmp_path)
    id1 = _log_one(tl)
    id2 = _log_one(tl)
    assert id2 == id1 + 1


def test_log_trade_persists_all_fields(tmp_path):
    tl = _make_logger(tmp_path)
    trade_id = _log_one(
        tl,
        mode="live",
        ticker="KXHIGH-NYC-20240801-85",
        city="new_york",
        side="NO",
        price_cents=55,
        fill_price_cents=54,
        quantity=3,
        total_cost_cents=162,
        edge=0.15,
        p_model=0.70,
        reason="my reason",
        order_id="order-abc-123",
        status="filled",
        simulated_balance_cents=48000,
    )
    trade = tl.get_trade(trade_id)
    assert trade is not None
    assert trade.mode == "live"
    assert trade.ticker == "KXHIGH-NYC-20240801-85"
    assert trade.city == "new_york"
    assert trade.side == "NO"
    assert trade.price_cents == 55
    assert trade.fill_price_cents == 54
    assert trade.quantity == 3
    assert trade.total_cost_cents == 162
    assert trade.edge == pytest.approx(0.15)
    assert trade.p_model == pytest.approx(0.70)
    assert trade.reason == "my reason"
    assert trade.order_id == "order-abc-123"
    assert trade.status == "filled"
    assert trade.simulated_balance_cents == 48000


def test_log_trade_optional_fields_default_to_none(tmp_path):
    tl = _make_logger(tmp_path)
    trade_id = _log_one(tl)
    trade = tl.get_trade(trade_id)
    assert trade.fill_price_cents is None
    assert trade.order_id is None
    assert trade.simulated_balance_cents is None


# ---------------------------------------------------------------------------
# update_trade_status
# ---------------------------------------------------------------------------

def test_update_trade_status_changes_status(tmp_path):
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, status="pending")
    tl.update_trade_status(tid, status="filled")
    assert tl.get_trade(tid).status == "filled"


def test_update_trade_status_sets_order_id(tmp_path):
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, status="pending")
    tl.update_trade_status(tid, status="filled", order_id="kalshi-xyz-789")
    assert tl.get_trade(tid).order_id == "kalshi-xyz-789"


def test_update_trade_status_sets_fill_price(tmp_path):
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, status="pending")
    tl.update_trade_status(tid, status="filled", fill_price_cents=42)
    assert tl.get_trade(tid).fill_price_cents == 42


def test_update_trade_status_does_not_overwrite_order_id_with_none(tmp_path):
    """COALESCE in SQL should preserve existing order_id if None is passed."""
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, status="pending", order_id="original-id")
    tl.update_trade_status(tid, status="filled", order_id=None)
    assert tl.get_trade(tid).order_id == "original-id"


# ---------------------------------------------------------------------------
# log_outcome
# ---------------------------------------------------------------------------

def test_log_outcome_returns_positive_id(tmp_path):
    tl = _make_logger(tmp_path)
    tid = _log_one(tl)
    outcome_id = tl.log_outcome(tid, result="yes", won=True, pnl_cents=56.0)
    assert isinstance(outcome_id, int)
    assert outcome_id > 0


# ---------------------------------------------------------------------------
# get_trade
# ---------------------------------------------------------------------------

def test_get_trade_returns_none_for_missing_id(tmp_path):
    tl = _make_logger(tmp_path)
    assert tl.get_trade(9999) is None


# ---------------------------------------------------------------------------
# get_open_trades
# ---------------------------------------------------------------------------

def test_get_open_trades_excludes_settled(tmp_path):
    """A trade with an outcome should not appear in open trades."""
    tl = _make_logger(tmp_path)
    tid = _log_one(tl)
    tl.log_outcome(tid, result="yes", won=True, pnl_cents=50.0)

    open_trades = tl.get_open_trades()
    assert all(t.id != tid for t in open_trades)


def test_get_open_trades_includes_unsettled(tmp_path):
    tl = _make_logger(tmp_path)
    tid = _log_one(tl)
    open_trades = tl.get_open_trades()
    assert any(t.id == tid for t in open_trades)


def test_get_open_trades_excludes_failed(tmp_path):
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, status="failed")
    open_trades = tl.get_open_trades()
    assert all(t.id != tid for t in open_trades)


def test_get_open_trades_filters_by_mode(tmp_path):
    tl = _make_logger(tmp_path)
    paper_id = _log_one(tl, mode="paper")
    live_id  = _log_one(tl, mode="live")

    paper_open = tl.get_open_trades(mode="paper")
    assert any(t.id == paper_id for t in paper_open)
    assert all(t.id != live_id for t in paper_open)


# ---------------------------------------------------------------------------
# get_daily_pnl_cents
# ---------------------------------------------------------------------------

def test_get_daily_pnl_cents_zero_when_no_outcomes(tmp_path):
    tl = _make_logger(tmp_path)
    assert tl.get_daily_pnl_cents() == 0.0


def test_get_daily_pnl_cents_sums_todays_outcomes(tmp_path):
    tl = _make_logger(tmp_path)
    tid1 = _log_one(tl)
    tid2 = _log_one(tl)
    tl.log_outcome(tid1, result="yes", won=True, pnl_cents=50.0)
    tl.log_outcome(tid2, result="no",  won=False, pnl_cents=-30.0)
    assert tl.get_daily_pnl_cents() == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# get_all_trades
# ---------------------------------------------------------------------------

def test_get_all_trades_returns_all_logged(tmp_path):
    tl = _make_logger(tmp_path)
    _log_one(tl)
    _log_one(tl)
    _log_one(tl)
    assert len(tl.get_all_trades()) == 3


def test_get_all_trades_filters_by_mode(tmp_path):
    tl = _make_logger(tmp_path)
    _log_one(tl, mode="paper")
    _log_one(tl, mode="live")
    paper = tl.get_all_trades(mode="paper")
    assert len(paper) == 1
    assert paper[0].mode == "paper"


# ---------------------------------------------------------------------------
# state helpers
# ---------------------------------------------------------------------------

def test_get_state_returns_none_for_missing_key(tmp_path):
    tl = _make_logger(tmp_path)
    assert tl.get_state("nonexistent") is None


def test_get_state_returns_default_for_missing_key(tmp_path):
    tl = _make_logger(tmp_path)
    assert tl.get_state("missing", "fallback") == "fallback"


def test_set_state_then_get_state_round_trips(tmp_path):
    tl = _make_logger(tmp_path)
    tl.set_state("my_key", "my_value")
    assert tl.get_state("my_key") == "my_value"


def test_set_state_overwrites_existing_value(tmp_path):
    tl = _make_logger(tmp_path)
    tl.set_state("counter", "1")
    tl.set_state("counter", "2")
    assert tl.get_state("counter") == "2"


def test_state_persists_across_logger_instances(tmp_path):
    """State should survive creating a new TradeLogger pointed at the same DB."""
    db = tmp_path / "persist.db"
    tl1 = TradeLogger(db_path=db)
    tl1.set_state("session_key", "hello")

    tl2 = TradeLogger(db_path=db)
    assert tl2.get_state("session_key") == "hello"


# ---------------------------------------------------------------------------
# reset_paper_trades
# ---------------------------------------------------------------------------

def test_reset_paper_trades_deletes_paper_trades(tmp_path):
    """All paper trades and their outcomes are removed after reset."""
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, mode="paper")
    tl.log_outcome(tid, result="yes", won=True, pnl_cents=50.0)

    tl.reset_paper_trades(50000)

    assert tl.get_all_trades(mode="paper") == []


def test_reset_paper_trades_preserves_live_trades(tmp_path):
    """Live trades must not be touched by the paper reset."""
    tl = _make_logger(tmp_path)
    _log_one(tl, mode="paper")
    live_id = _log_one(tl, mode="live")

    tl.reset_paper_trades(50000)

    live_trades = tl.get_all_trades(mode="live")
    assert len(live_trades) == 1
    assert live_trades[0].id == live_id


def test_reset_paper_trades_resets_balance(tmp_path):
    """Balance state key is set to the supplied starting balance."""
    tl = _make_logger(tmp_path)
    tl.set_state("paper_balance_cents", "12345")

    tl.reset_paper_trades(50000)

    assert tl.get_state("paper_balance_cents") == "50000"


def test_reset_paper_trades_returns_counts(tmp_path):
    """Return dict contains correct deleted-row counts."""
    tl = _make_logger(tmp_path)
    tid1 = _log_one(tl, mode="paper")
    tid2 = _log_one(tl, mode="paper")
    tl.log_outcome(tid1, result="yes", won=True, pnl_cents=10.0)
    tl.log_outcome(tid2, result="no",  won=False, pnl_cents=-10.0)

    result = tl.reset_paper_trades(50000)

    assert result["trades_deleted"] == 2
    assert result["outcomes_deleted"] == 2
    assert result["balance_cents"] == 50000


def test_reset_paper_trades_empty_db_is_safe(tmp_path):
    """reset_paper_trades on a fresh DB with no trades should not raise."""
    tl = _make_logger(tmp_path)
    result = tl.reset_paper_trades(50000)
    assert result["trades_deleted"] == 0
    assert result["outcomes_deleted"] == 0


# ---------------------------------------------------------------------------
# get_todays_tickers
# ---------------------------------------------------------------------------

def test_get_todays_tickers_includes_open_trade(tmp_path):
    """An open (unsettled) trade logged today appears in todays_tickers."""
    tl = _make_logger(tmp_path)
    _log_one(tl, ticker="KXHIGHCHI-26JUL15-B72.5", mode="paper")
    assert "KXHIGHCHI-26JUL15-B72.5" in tl.get_todays_tickers(mode="paper")


def test_get_todays_tickers_includes_exited_trade(tmp_path):
    """An exited trade logged today still appears in todays_tickers."""
    tl = _make_logger(tmp_path)
    tid = _log_one(tl, ticker="KXHIGHCHI-26JUL15-B72.5", mode="paper", status="exited")
    tl.log_outcome(tid, result="exited", won=False, pnl_cents=-50.0)
    assert "KXHIGHCHI-26JUL15-B72.5" in tl.get_todays_tickers(mode="paper")


def test_get_todays_tickers_excludes_live_in_paper_query(tmp_path):
    """A live trade doesn't appear when querying mode='paper'."""
    tl = _make_logger(tmp_path)
    _log_one(tl, ticker="KXHIGHCHI-26JUL15-B72.5", mode="live")
    assert "KXHIGHCHI-26JUL15-B72.5" not in tl.get_todays_tickers(mode="paper")


def test_get_todays_tickers_returns_empty_for_fresh_db(tmp_path):
    """No trades logged → empty set."""
    tl = _make_logger(tmp_path)
    assert tl.get_todays_tickers() == set()


def test_get_todays_tickers_deduplicates_same_ticker(tmp_path):
    """Multiple trades on the same ticker return it only once."""
    tl = _make_logger(tmp_path)
    _log_one(tl, ticker="KXHIGHCHI-26JUL15-B72.5", mode="paper")
    _log_one(tl, ticker="KXHIGHCHI-26JUL15-B72.5", mode="paper")
    result = tl.get_todays_tickers(mode="paper")
    assert result == {"KXHIGHCHI-26JUL15-B72.5"}
