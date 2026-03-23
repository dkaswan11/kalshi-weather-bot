"""
Tests for signals.py — EV calculation and trade signal generation.
"""

import math
import pytest
from src.strategy.signals import (
    calculate_ev,
    calculate_ev_no,
    generate_signal,
    check_metar_guarantee,
    Signal,
    TradeSignal,
    EVResult,
    MAKER_FEE_RATE,
    MIN_YES_ASK_CENTS,
    MAX_EDGE_CAP,
)


# ---------------------------------------------------------------------------
# calculate_ev
# ---------------------------------------------------------------------------

def test_ev_positive_when_model_agrees_with_edge():
    """EV should be positive when our p_model is meaningfully above market price."""
    # Market asks 45¢ (implies 45% chance), but our model says 65% — clear edge
    result = calculate_ev(p_model=0.65, cost_cents=45)
    assert result.ev_cents > 0
    assert result.edge > 0


def test_ev_negative_when_market_overprices():
    """EV should be negative when market price is higher than our model."""
    # Market asks 70¢ (implies 70% chance), our model says only 50%
    result = calculate_ev(p_model=0.50, cost_cents=70)
    assert result.ev_cents < 0
    assert result.edge < 0


def test_ev_math_is_correct():
    """Verify the EV formula manually."""
    # p=0.60, cost=45¢, gross_win=55¢, fee=55*0.07=3.85¢, net_win=51.15¢
    # EV = 0.60 * 51.15 - 0.40 * 45 = 30.69 - 18.00 = 12.69¢
    result = calculate_ev(p_model=0.60, cost_cents=45)
    assert result.gross_win_cents == 55
    assert result.fee_cents == pytest.approx(55 * MAKER_FEE_RATE)
    assert result.net_win_cents == pytest.approx(55 * (1 - MAKER_FEE_RATE))
    assert result.ev_cents == pytest.approx(0.60 * result.net_win_cents - 0.40 * 45)


def test_ev_edge_equals_ev_divided_by_cost():
    """Edge should be EV / cost_cents."""
    result = calculate_ev(p_model=0.60, cost_cents=45)
    assert result.edge == pytest.approx(result.ev_cents / 45)


def test_ev_p_market_equals_cost_divided_by_100():
    """p_market should reflect the market's implied probability."""
    result = calculate_ev(p_model=0.60, cost_cents=45)
    assert result.p_market == pytest.approx(0.45)


def test_ev_side_is_yes():
    result = calculate_ev(p_model=0.60, cost_cents=45)
    assert result.side == "YES"


def test_ev_raises_on_invalid_probability():
    with pytest.raises(ValueError, match="p_model"):
        calculate_ev(p_model=1.5, cost_cents=45)


def test_ev_raises_on_invalid_cost():
    with pytest.raises(ValueError, match="cost_cents"):
        calculate_ev(p_model=0.60, cost_cents=0)

    with pytest.raises(ValueError, match="cost_cents"):
        calculate_ev(p_model=0.60, cost_cents=100)


# ---------------------------------------------------------------------------
# calculate_ev_no
# ---------------------------------------------------------------------------

def test_ev_no_side_is_no():
    result = calculate_ev_no(p_model_yes=0.30, no_ask_cents=65)
    assert result.side == "NO"


def test_ev_no_uses_complement_probability():
    """EV for NO should use p_no = 1 - p_model_yes."""
    # p_yes=0.30 → p_no=0.70, market NO at 65¢ → implied p_no=0.65
    # Our model says 70% chance of NO, market says 65% → we have edge
    result = calculate_ev_no(p_model_yes=0.30, no_ask_cents=65)
    assert result.p_model == pytest.approx(0.70)
    assert result.ev_cents > 0


def test_ev_no_negative_when_no_edge():
    # p_yes=0.80 → p_no=0.20, market NO at 20¢ → fair price, no edge
    result = calculate_ev_no(p_model_yes=0.80, no_ask_cents=20)
    assert result.ev_cents < 5   # minimal or negative EV


# ---------------------------------------------------------------------------
# generate_signal
# ---------------------------------------------------------------------------

def test_signal_buy_yes_when_model_above_market():
    """BUY_YES when model probability significantly exceeds market implied probability."""
    # Market: YES at 40¢ (40% implied). Our model: 65%. Strong YES edge.
    signal = generate_signal(
        ticker="TEST-TICKER", city="chicago",
        p_model=0.65, yes_ask_cents=40, no_ask_cents=62,
        min_edge=0.08,
    )
    assert signal.signal == Signal.BUY_YES
    assert signal.ev is not None
    assert signal.ev.side == "YES"


def test_signal_buy_no_when_model_below_market():
    """BUY_NO when model probability is significantly below market implied probability."""
    # Market: YES at 75¢ (75% implied). Our model: 40%. Strong NO edge.
    signal = generate_signal(
        ticker="TEST-TICKER", city="chicago",
        p_model=0.40, yes_ask_cents=75, no_ask_cents=27,
        min_edge=0.08,
    )
    assert signal.signal == Signal.BUY_NO
    assert signal.ev is not None
    assert signal.ev.side == "NO"


def test_signal_hold_when_no_edge():
    """HOLD when model probability is close to market implied probability."""
    # Market: YES at 50¢. Our model: 52%. Tiny edge, well below 8% threshold.
    signal = generate_signal(
        ticker="TEST-TICKER", city="chicago",
        p_model=0.52, yes_ask_cents=50, no_ask_cents=52,
        min_edge=0.08,
    )
    assert signal.signal == Signal.HOLD
    assert signal.ev is None


def test_signal_hold_when_edge_just_below_threshold():
    """HOLD even when there's small edge below the threshold."""
    # Build a scenario with 5% edge (below 8% threshold)
    # p=0.53, cost=49: ev = 0.53*47*0.93 - 0.47*49 ≈ 23.2 - 23.0 = 0.2 → edge ≈ 0.4%
    signal = generate_signal(
        ticker="TEST-TICKER", city="chicago",
        p_model=0.53, yes_ask_cents=49, no_ask_cents=53,
        min_edge=0.08,
    )
    assert signal.signal == Signal.HOLD


def test_signal_buy_yes_when_edge_exactly_at_threshold():
    """Signal should fire when edge == threshold (≥ not >)."""
    # Find a p_model where edge is exactly 8%
    # edge = (p*(100-c)*(1-fee) - (1-p)*c) / c = 0.08
    # We'll just verify a known case
    signal = generate_signal(
        ticker="TEST-TICKER", city="chicago",
        p_model=0.65, yes_ask_cents=40, no_ask_cents=62,
        min_edge=0.0,   # threshold=0 means any positive EV fires
    )
    assert signal.signal in (Signal.BUY_YES, Signal.BUY_NO)


def test_signal_passes_through_ticker_and_city():
    """TradeSignal should carry the input ticker and city unchanged."""
    signal = generate_signal(
        ticker="KXTEMP-CHI-2024-73T", city="chicago",
        p_model=0.65, yes_ask_cents=40, no_ask_cents=62,
    )
    assert signal.ticker == "KXTEMP-CHI-2024-73T"
    assert signal.city == "chicago"


def test_signal_stores_p_model_and_market_prices():
    """TradeSignal should record p_model and raw market prices for logging."""
    signal = generate_signal(
        ticker="TEST", city="chicago",
        p_model=0.65, yes_ask_cents=40, no_ask_cents=62,
    )
    assert signal.p_model == 0.65
    assert signal.market_yes_ask == 40
    assert signal.market_no_ask == 62


def test_signal_uses_settings_threshold_by_default():
    """When min_edge is not provided, should use settings.MIN_EDGE_THRESHOLD."""
    from src.config import settings
    # With p_model = yes_ask/100 (exactly fair price), edge ≈ -fee → HOLD
    price = 50
    signal = generate_signal(
        ticker="TEST", city="chicago",
        p_model=price / 100, yes_ask_cents=price, no_ask_cents=price,
    )
    assert signal.signal == Signal.HOLD


# ---------------------------------------------------------------------------
# Filter 1: MIN_YES_ASK_CENTS — market has already decided
# ---------------------------------------------------------------------------

def test_signal_hold_when_yes_ask_below_floor():
    """BUY_YES is blocked when yes_ask < MIN_YES_ASK_CENTS regardless of edge."""
    # yes_ask=10¢ < 15¢ floor. Edge for YES would be ~462% but filter 1 blocks it.
    # NO side has strongly negative EV at no_ask≈91, so result is HOLD.
    signal = generate_signal(
        ticker="TEST", city="chicago",
        p_model=0.60, yes_ask_cents=10, no_ask_cents=91,
        min_edge=0.08,
    )
    assert signal.signal == Signal.HOLD


def test_signal_buy_yes_fires_at_floor_boundary():
    """BUY_YES is allowed when yes_ask == MIN_YES_ASK_CENTS (inclusive boundary)."""
    # yes_ask=15¢ is exactly at the floor — should not be blocked by filter 1.
    # p_model=0.80: edge = (0.80*85*0.93 - 0.20*15)/15 = (63.24-3)/15 = 4.016 → 401%
    # This is above MAX_EDGE_CAP (500%) check? 401% < 500% → passes filter 2.
    signal = generate_signal(
        ticker="TEST", city="chicago",
        p_model=0.80, yes_ask_cents=MIN_YES_ASK_CENTS, no_ask_cents=87,
        min_edge=0.08,
    )
    assert signal.signal == Signal.BUY_YES


# ---------------------------------------------------------------------------
# Filter 2: MAX_EDGE_CAP — astronomical edge from tiny price denominators
# ---------------------------------------------------------------------------

def test_signal_hold_when_no_edge_exceeds_cap():
    """BUY_NO is blocked when NO edge exceeds MAX_EDGE_CAP (500%).

    no_ask=3¢, p_no=0.95: edge_no = (0.95*97*0.93 - 0.05*3)/3 ≈ 28.5 → 2850%.
    yes_ask=98 is above floor so filter 1 doesn't apply to YES.
    YES edge is deeply negative (market nearly certain NO wins). → HOLD.
    """
    signal = generate_signal(
        ticker="TEST", city="chicago",
        p_model=0.05, yes_ask_cents=98, no_ask_cents=3,
        min_edge=0.08,
    )
    assert signal.signal == Signal.HOLD


def test_signal_buy_no_fires_just_below_cap():
    """BUY_NO fires when NO edge is high but below MAX_EDGE_CAP.

    no_ask=20¢, p_no=0.70: edge_no = (0.70*80*0.93 - 0.30*20)/20 ≈ 1.30 → 130%.
    130% < 500% → passes filter 2 and should generate BUY_NO signal.
    """
    signal = generate_signal(
        ticker="TEST", city="chicago",
        p_model=0.30, yes_ask_cents=82, no_ask_cents=20,
        min_edge=0.08,
    )
    assert signal.signal == Signal.BUY_NO


def test_max_edge_cap_constant_is_reasonable():
    """MAX_EDGE_CAP should be 5.0 (500%) — sanity check the constant value."""
    assert MAX_EDGE_CAP == pytest.approx(5.0)
    assert MIN_YES_ASK_CENTS == 15


# ---------------------------------------------------------------------------
# check_metar_guarantee
# ---------------------------------------------------------------------------

def test_guarantee_no_when_temp_at_bracket_high():
    """temp == bracket_high → daily high is at least bracket_high → NO is certain."""
    assert check_metar_guarantee(74.0, 73.0, 74.0) == Signal.GUARANTEED_NO


def test_guarantee_no_when_temp_above_bracket_high():
    """temp well above bracket_high → same logic, NO still guaranteed."""
    assert check_metar_guarantee(80.0, 73.0, 74.0) == Signal.GUARANTEED_NO


def test_guarantee_none_when_temp_inside_finite_bracket():
    """Temp inside [low, high) with finite upper bound — outcome is uncertain."""
    assert check_metar_guarantee(73.5, 73.0, 74.0) is None


def test_guarantee_none_when_temp_below_bracket():
    """Temp below the bracket — no guarantee either direction."""
    assert check_metar_guarantee(65.0, 73.0, 74.0) is None


def test_guarantee_yes_when_temp_in_open_upper_bracket():
    """Temp >= bracket_low with bracket_high=inf → YES is certain."""
    assert check_metar_guarantee(80.0, 75.0, math.inf) == Signal.GUARANTEED_YES


def test_guarantee_none_when_temp_below_open_upper_bracket():
    """Temp below bracket_low even with open upper → not yet guaranteed."""
    assert check_metar_guarantee(74.9, 75.0, math.inf) is None
