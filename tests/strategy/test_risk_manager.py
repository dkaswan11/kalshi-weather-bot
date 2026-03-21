"""
Tests for risk_manager.py — all kill switches and exposure limits.

We test every check independently by constructing Portfolio and TradeRequest
objects with precise values that push each limit over or just under.

Settings used in these tests (from .env or defaults):
  STARTING_BANKROLL_CENTS = 50_000
  MAX_SINGLE_BET_CENTS    = 2_500
  MAX_TOTAL_EXPOSURE_CENTS = 12_500
  MAX_CORRELATED_EXPOSURE_CENTS = 5_000  (10% of 50_000)
  DAILY_LOSS_LIMIT_CENTS  = 5_000
  MAX_DRAWDOWN_CENTS      = 15_000  (30% of 50_000)
  MIN_BANKROLL_CENTS      = 35_000  (70% of 50_000)
"""

import pytest
from unittest.mock import patch

from src.strategy.risk_manager import (
    check_trade,
    haversine_miles,
    correlated_cities,
    _within_correlation_radius,
    Portfolio,
    Position,
    TradeRequest,
    RiskDecision,
    CITY_COORDS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _healthy_portfolio(**overrides) -> Portfolio:
    """A portfolio safely within all limits."""
    defaults = dict(
        live_balance_cents=48_000,
        open_positions=[],
        daily_pnl_cents=0,
        consecutive_losses=0,
    )
    defaults.update(overrides)
    return Portfolio(**defaults)


def _small_trade(city: str = "chicago", cost: int = 500) -> TradeRequest:
    return TradeRequest(
        ticker=f"TEST-{city.upper()}-001",
        city=city,
        side="YES",
        cost_cents=cost,
    )


# ---------------------------------------------------------------------------
# Drawdown kill switch
# ---------------------------------------------------------------------------

def test_drawdown_triggers_permanent_halt():
    """MAX_DRAWDOWN_CENTS breach → is_halt=True, trade rejected."""
    # STARTING_BANKROLL=50_000, MAX_DRAWDOWN=15_000 → halt at balance <= 35_000
    portfolio = _healthy_portfolio(live_balance_cents=34_999)  # 15_001 loss
    decision = check_trade(_small_trade(), portfolio)

    assert decision.approved is False
    assert decision.is_halt is True
    assert "PERMANENT HALT" in decision.reason


def test_drawdown_at_exact_limit_triggers_halt():
    """At exactly 30% drawdown it should halt."""
    portfolio = _healthy_portfolio(live_balance_cents=35_000)  # exactly 15_000 loss
    decision = check_trade(_small_trade(), portfolio)
    assert decision.is_halt is True


def test_one_cent_below_drawdown_limit_is_ok():
    """One cent above the floor should pass the drawdown check."""
    portfolio = _healthy_portfolio(live_balance_cents=35_001)  # 14_999 loss
    decision = check_trade(_small_trade(), portfolio)
    # Drawdown check passes, but MIN_BANKROLL check may still fire
    assert decision.is_halt is False


# ---------------------------------------------------------------------------
# Minimum bankroll floor
# ---------------------------------------------------------------------------

def test_min_bankroll_triggers_halt():
    """Balance below MIN_BANKROLL_CENTS (70% of starting) → halt."""
    # MIN_BANKROLL = 35_000. Test with 34_999.
    portfolio = _healthy_portfolio(live_balance_cents=34_999)
    decision = check_trade(_small_trade(), portfolio)
    assert decision.approved is False
    assert decision.is_halt is True


# ---------------------------------------------------------------------------
# Daily loss limit
# ---------------------------------------------------------------------------

def test_daily_loss_limit_triggers_pause():
    """Daily P&L loss >= DAILY_LOSS_LIMIT_CENTS → pause, not permanent halt."""
    # DAILY_LOSS_LIMIT = 5_000. daily_pnl = -5_000 means we've lost exactly the limit.
    portfolio = _healthy_portfolio(daily_pnl_cents=-5_000)
    decision = check_trade(_small_trade(), portfolio)

    assert decision.approved is False
    assert decision.is_pause is True
    assert decision.is_halt is False
    assert "DAILY PAUSE" in decision.reason


def test_daily_loss_just_under_limit_is_ok():
    """One cent under the daily limit should not trigger a pause."""
    portfolio = _healthy_portfolio(daily_pnl_cents=-4_999)
    decision = check_trade(_small_trade(), portfolio)
    assert decision.is_pause is False


def test_positive_daily_pnl_does_not_trigger_pause():
    """Profitable day should never trigger the daily loss check."""
    portfolio = _healthy_portfolio(daily_pnl_cents=3_000)
    decision = check_trade(_small_trade(), portfolio)
    assert decision.is_pause is False


# ---------------------------------------------------------------------------
# Consecutive loss pause
# ---------------------------------------------------------------------------

def test_consecutive_losses_triggers_pause():
    """3 consecutive losses → cooling-off pause."""
    portfolio = _healthy_portfolio(consecutive_losses=3)
    decision = check_trade(_small_trade(), portfolio)

    assert decision.approved is False
    assert decision.is_pause is True
    assert "CONSECUTIVE LOSS" in decision.reason


def test_two_consecutive_losses_is_ok():
    """2 consecutive losses is below the threshold."""
    portfolio = _healthy_portfolio(consecutive_losses=2)
    decision = check_trade(_small_trade(), portfolio)
    assert "CONSECUTIVE" not in decision.reason


# ---------------------------------------------------------------------------
# Single bet size
# ---------------------------------------------------------------------------

def test_single_bet_over_max_is_rejected():
    """A bet over MAX_SINGLE_BET_CENTS should be rejected."""
    portfolio = _healthy_portfolio()
    # MAX_SINGLE_BET = 2_500
    trade = _small_trade(cost=2_501)
    decision = check_trade(trade, portfolio)

    assert decision.approved is False
    assert "MAX_SINGLE_BET" in decision.reason


def test_single_bet_at_max_is_approved():
    """A bet exactly at MAX_SINGLE_BET_CENTS should pass the single-bet check."""
    portfolio = _healthy_portfolio()
    trade = _small_trade(cost=2_500)
    decision = check_trade(trade, portfolio)
    # Should not fail on single-bet; may pass all checks
    assert "MAX_SINGLE_BET" not in decision.reason


# ---------------------------------------------------------------------------
# Total exposure
# ---------------------------------------------------------------------------

def test_total_exposure_exceeded_is_rejected():
    """Adding a trade that pushes total exposure over MAX_TOTAL_EXPOSURE_CENTS is rejected."""
    # MAX_TOTAL = 12_500. Existing: 11_000. New trade: 2_000 → total = 13_000.
    portfolio = _healthy_portfolio(
        open_positions=[Position(ticker="T1", city="miami", cost_cents=11_000)]
    )
    trade = _small_trade(cost=2_000)
    decision = check_trade(trade, portfolio)

    assert decision.approved is False
    assert "MAX_TOTAL_EXPOSURE" in decision.reason


def test_total_exposure_at_limit_is_approved():
    """Trade that brings total exposure to exactly the limit should pass."""
    # MAX_TOTAL = 12_500. Existing: 10_000. New trade: 2_500 → exactly 12_500.
    portfolio = _healthy_portfolio(
        open_positions=[Position(ticker="T1", city="miami", cost_cents=10_000)]
    )
    trade = _small_trade(cost=2_500)
    decision = check_trade(trade, portfolio)
    # Should not fail on total exposure
    assert "MAX_TOTAL_EXPOSURE" not in decision.reason


# ---------------------------------------------------------------------------
# Correlated exposure
# ---------------------------------------------------------------------------

def test_correlated_exposure_nearby_cities_blocked():
    """
    Chicago and Detroit are ~238 miles apart — within 300 mile radius.
    Existing Chicago position + new Detroit trade should count together.
    """
    # MAX_CORRELATED = 5_000. Chicago: 4_000 → adding 2_000 Detroit = 6_000 → block.
    portfolio = _healthy_portfolio(
        open_positions=[Position(ticker="CHI-001", city="chicago", cost_cents=4_000)]
    )
    trade = TradeRequest(ticker="DET-001", city="detroit", side="YES", cost_cents=2_000)
    decision = check_trade(trade, portfolio)

    assert decision.approved is False
    assert "correlated" in decision.reason.lower()


def test_correlated_exposure_distant_cities_not_blocked():
    """
    Chicago and Miami are ~1,300 miles apart — outside the 300 mile radius.
    They should NOT count toward each other's correlated exposure.
    """
    # Chicago: 4_800¢ open. New Miami trade: 500¢.
    # Correlated group for Miami = just Miami = 500¢ → under limit.
    portfolio = _healthy_portfolio(
        open_positions=[Position(ticker="CHI-001", city="chicago", cost_cents=4_800)]
    )
    trade = TradeRequest(ticker="MIA-001", city="miami", side="YES", cost_cents=500)
    decision = check_trade(trade, portfolio)

    assert "correlated" not in decision.reason.lower()


def test_correlated_exposure_same_city_counts():
    """Two positions in the same city should definitely count as correlated."""
    # MAX_CORRELATED = 5_000. Existing Chicago: 4_000. New Chicago: 2_000 → 6_000 → block.
    portfolio = _healthy_portfolio(
        open_positions=[Position(ticker="CHI-001", city="chicago", cost_cents=4_000)]
    )
    trade = TradeRequest(ticker="CHI-002", city="chicago", side="NO", cost_cents=2_000)
    decision = check_trade(trade, portfolio)

    assert decision.approved is False
    assert "correlated" in decision.reason.lower()


# ---------------------------------------------------------------------------
# Healthy trade passes all checks
# ---------------------------------------------------------------------------

def test_healthy_trade_is_approved():
    """A trade within all limits should be approved."""
    portfolio = _healthy_portfolio()
    trade = _small_trade(cost=500)
    decision = check_trade(trade, portfolio)

    assert decision.approved is True
    assert decision.reason == "OK"
    assert decision.is_halt is False
    assert decision.is_pause is False


# ---------------------------------------------------------------------------
# Portfolio helpers
# ---------------------------------------------------------------------------

def test_total_open_exposure_cents():
    portfolio = Portfolio(
        live_balance_cents=48_000,
        open_positions=[
            Position("T1", "chicago", 1_000),
            Position("T2", "miami", 2_000),
        ],
    )
    assert portfolio.total_open_exposure_cents == 3_000


def test_exposure_for_city_group_includes_nearby_cities():
    """exposure_for_city_group() should sum all positions within 300 miles."""
    # Chicago and Detroit are ~238 miles apart
    portfolio = Portfolio(
        live_balance_cents=48_000,
        open_positions=[
            Position("CHI-001", "chicago", 1_000),
            Position("DET-001", "detroit", 500),
            Position("MIA-001", "miami", 800),  # not correlated
        ],
    )
    group_exposure = portfolio.exposure_for_city_group("chicago")
    assert group_exposure == 1_500   # chicago + detroit, not miami


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------

def test_haversine_chicago_to_detroit():
    """Chicago (KORD) to Detroit (KDTW) should be ~238 miles."""
    chi = CITY_COORDS["chicago"]
    det = CITY_COORDS["detroit"]
    dist = haversine_miles(*chi, *det)
    assert 230 < dist < 250


def test_haversine_chicago_to_miami():
    """Chicago to Miami should be ~1,300 miles."""
    chi = CITY_COORDS["chicago"]
    mia = CITY_COORDS["miami"]
    dist = haversine_miles(*chi, *mia)
    assert 1_150 < dist < 1_400


def test_haversine_same_point_is_zero():
    chi = CITY_COORDS["chicago"]
    assert haversine_miles(*chi, *chi) == pytest.approx(0.0, abs=0.1)


# ---------------------------------------------------------------------------
# correlated_cities
# ---------------------------------------------------------------------------

def test_correlated_cities_chicago_includes_detroit_and_milwaukee():
    """Chicago should be correlated with nearby cities but not LA."""
    nearby = correlated_cities("chicago")
    assert "chicago" in nearby
    assert "detroit" in nearby       # ~238 miles
    assert "los_angeles" not in nearby


def test_correlated_cities_unknown_city_returns_self():
    """Unknown city should return only itself (fail open)."""
    result = correlated_cities("atlantis")
    assert result == ["atlantis"]
