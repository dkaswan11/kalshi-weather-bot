"""
Tests for position_sizer.py — quarter-Kelly sizing.
"""

import pytest
from unittest.mock import MagicMock

from src.strategy.position_sizer import (
    kelly_fraction,
    compute_bet_size,
    compute_bet_size_live,
    net_odds_from_ev,
    SizingResult,
)


# ---------------------------------------------------------------------------
# kelly_fraction
# ---------------------------------------------------------------------------

def test_kelly_fraction_known_value():
    """
    Verify Kelly formula: f* = (p*b - q) / b.
    p=0.60, b=1.0 (even odds): f* = (0.60*1.0 - 0.40) / 1.0 = 0.20
    """
    assert kelly_fraction(0.60, 1.0) == pytest.approx(0.20)


def test_kelly_fraction_returns_zero_for_negative_edge():
    """Kelly returns 0 when the bet has no edge (f* would be negative)."""
    # p=0.40, b=1.0: f* = (0.40 - 0.60) / 1.0 = -0.20 → clamp to 0
    assert kelly_fraction(0.40, 1.0) == 0.0


def test_kelly_fraction_with_fractional_odds():
    """b < 1 means you win less than you risk (unfavorable payout)."""
    # p=0.70, b=0.5: f* = (0.70*0.5 - 0.30) / 0.5 = (0.35 - 0.30) / 0.5 = 0.10
    assert kelly_fraction(0.70, 0.50) == pytest.approx(0.10)


def test_kelly_fraction_zero_probability_returns_zero():
    assert kelly_fraction(0.0, 1.0) == 0.0


def test_kelly_fraction_zero_odds_returns_zero():
    assert kelly_fraction(0.60, 0.0) == 0.0


def test_kelly_fraction_fair_odds_at_50_50():
    """At 50/50 odds and probability, f* should be 0."""
    # p=0.50, b=1.0: f* = (0.50 - 0.50) / 1.0 = 0.0
    assert kelly_fraction(0.50, 1.0) == 0.0


# ---------------------------------------------------------------------------
# compute_bet_size
# ---------------------------------------------------------------------------

def test_bet_size_applies_kelly_fraction():
    """Quarter-Kelly: bet = f* * 0.25 * bankroll."""
    # f* = 0.20 (from above), KELLY_FRACTION=0.25, bankroll=10000¢
    # bet = 0.20 * 0.25 * 10000 = 500¢
    result = compute_bet_size(
        p_win=0.60, b=1.0,
        live_bankroll_cents=10_000,
        kelly_fraction_override=0.25,
        max_single_bet_override=99_999,  # no cap
    )
    assert result.bet_cents == pytest.approx(500, abs=1)
    assert result.kelly_fraction == pytest.approx(0.20, rel=0.01)
    assert result.cap_reason is None


def test_bet_size_capped_at_max_single_bet():
    """Bet must not exceed MAX_SINGLE_BET_CENTS even if Kelly says more."""
    result = compute_bet_size(
        p_win=0.95, b=5.0,   # very strong edge → large raw Kelly bet
        live_bankroll_cents=50_000,
        kelly_fraction_override=0.25,
        max_single_bet_override=2_500,
    )
    assert result.bet_cents == 2_500
    assert result.cap_reason == "max_single_bet"
    assert result.kelly_bet_cents > 2_500   # confirms the cap was needed


def test_bet_size_returns_zero_for_no_edge():
    """compute_bet_size() returns 0 when Kelly says don't bet."""
    result = compute_bet_size(
        p_win=0.30, b=1.0,   # negative edge
        live_bankroll_cents=50_000,
        kelly_fraction_override=0.25,
        max_single_bet_override=2_500,
    )
    assert result.bet_cents == 0
    assert result.kelly_fraction == 0.0


def test_bet_size_uses_live_bankroll_not_starting():
    """
    Position sizing uses live_bankroll_cents, not STARTING_BANKROLL_CENTS.
    After losses, live bankroll is smaller, so bet should be smaller.
    """
    full_balance = compute_bet_size(
        p_win=0.60, b=1.0, live_bankroll_cents=50_000,
        kelly_fraction_override=0.25, max_single_bet_override=99_999,
    )
    reduced_balance = compute_bet_size(
        p_win=0.60, b=1.0, live_bankroll_cents=35_000,  # lost 30% of bankroll
        kelly_fraction_override=0.25, max_single_bet_override=99_999,
    )
    assert reduced_balance.bet_cents < full_balance.bet_cents


def test_bet_size_result_contains_live_bankroll():
    """SizingResult should record the bankroll used."""
    result = compute_bet_size(
        p_win=0.60, b=1.0, live_bankroll_cents=42_000,
        kelly_fraction_override=0.25, max_single_bet_override=99_999,
    )
    assert result.live_bankroll == 42_000


# ---------------------------------------------------------------------------
# compute_bet_size_live
# ---------------------------------------------------------------------------

def test_compute_bet_size_live_calls_get_balance():
    """compute_bet_size_live() should fetch balance from kalshi_client."""
    mock_client = MagicMock()
    mock_client.get_balance.return_value = 50_000

    result = compute_bet_size_live(
        p_win=0.60, b=1.0, kalshi_client=mock_client
    )

    mock_client.get_balance.assert_called_once()
    assert result.live_bankroll == 50_000


def test_compute_bet_size_live_uses_fetched_balance_for_sizing():
    """The fetched balance should feed directly into Kelly calculation."""
    mock_client = MagicMock()
    mock_client.get_balance.return_value = 10_000

    result_10k = compute_bet_size_live(0.60, 1.0, mock_client)

    mock_client.get_balance.return_value = 50_000
    result_50k = compute_bet_size_live(0.60, 1.0, mock_client)

    # Larger balance → larger bet (before cap)
    assert result_50k.kelly_bet_cents > result_10k.kelly_bet_cents


# ---------------------------------------------------------------------------
# net_odds_from_ev
# ---------------------------------------------------------------------------

def test_net_odds_calculation():
    """b = net_win / cost."""
    # net_win = 55 * 0.93 = 51.15¢, cost = 45¢ → b ≈ 1.137
    assert net_odds_from_ev(51.15, 45) == pytest.approx(51.15 / 45)


def test_net_odds_raises_on_zero_cost():
    with pytest.raises(ValueError, match="cost_cents"):
        net_odds_from_ev(51.15, 0)
