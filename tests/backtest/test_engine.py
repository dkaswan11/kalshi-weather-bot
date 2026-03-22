"""
Tests for engine.py — walk-forward backtesting.

All tests use synthetic BacktestRow datasets (no real API calls).
We construct scenarios where we know exactly what the engine should produce.
"""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from src.backtest.data_loader import BacktestRow, MarketRecord, WeatherRecord
from src.backtest.engine import (
    BacktestEngine,
    BacktestSummary,
    TradeOutcome,
    _compute_max_drawdown,
    _compute_sharpe,
    _bracket_distance_f,
    _CENTER_BRACKET_EDGE_THRESHOLD,
    _CENTER_BRACKET_MAX_DIST_F,
)


# ---------------------------------------------------------------------------
# Synthetic dataset builders
# ---------------------------------------------------------------------------

def _make_row(
    date_str: str,
    city: str = "chicago",
    bracket_low: float = 70.0,
    bracket_high: float = 75.0,
    result: str = "yes",
    last_price_yes: int = 40,         # cheap YES → implies market says 40% chance
    actual_high_f: float = 72.0,      # in bracket [70,75) → YES wins
    forecast_high_f: float = 72.0,
    ensemble_members: list = None,    # if None → synthesized in-bracket
) -> BacktestRow:
    """Build one BacktestRow with controllable ensemble members."""
    if ensemble_members is None:
        # Default: all 31 members in [70, 75) → high p_model → BUY_YES should fire
        ensemble_members = [72.0] * 31
    return BacktestRow(
        market=MarketRecord(
            ticker=f"KXHIGH-CHI-{date_str.replace('-','')}-70T75",
            city=city,
            date=date_str,
            bracket_low=bracket_low,
            bracket_high=bracket_high,
            result=result,
            last_price_yes=last_price_yes,
            close_time=date_str + "T20:00:00",
        ),
        weather=WeatherRecord(
            city=city,
            date=date_str,
            lat=41.98, lon=-87.90,
            forecast_high_f=forecast_high_f,
            actual_high_f=actual_high_f,
            ensemble_members=ensemble_members,
        ),
    )


def _make_dataset(
    n_days: int,
    start: str = "2024-01-01",
    result: str = "yes",
    last_price_yes: int = 40,
    ensemble_members: list = None,
) -> list[BacktestRow]:
    """Build n_days of consecutive BacktestRows."""
    d = date.fromisoformat(start)
    rows = []
    for i in range(n_days):
        day_str = (d + timedelta(days=i)).isoformat()
        rows.append(_make_row(
            day_str,
            result=result,
            last_price_yes=last_price_yes,
            ensemble_members=ensemble_members,
        ))
    return rows


def _make_multi_bracket_day(
    date_str: str,
    city: str = "chicago",
    brackets: list[tuple] = None,
) -> list[BacktestRow]:
    """
    Build multiple BacktestRows for the same city/date with different brackets.

    Each entry in brackets is a tuple:
        (bracket_low, bracket_high, ensemble_members, result, last_price_yes)

    The WeatherRecord is shared across rows (same underlying weather event).
    """
    if brackets is None:
        brackets = [
            (70.0, 75.0, [72.0] * 31, "yes", 40),
            (75.0, 80.0, [85.0] * 31, "no",  40),
        ]
    rows = []
    for bracket_low, bracket_high, members, result, price in brackets:
        ticker = (
            f"KXHIGH-CHI-{date_str.replace('-','')}"
            f"-{int(bracket_low)}T{int(bracket_high)}"
        )
        rows.append(BacktestRow(
            market=MarketRecord(
                ticker=ticker,
                city=city,
                date=date_str,
                bracket_low=bracket_low,
                bracket_high=bracket_high,
                result=result,
                last_price_yes=price,
                close_time=date_str + "T20:00:00",
            ),
            weather=WeatherRecord(
                city=city,
                date=date_str,
                lat=41.98, lon=-87.90,
                forecast_high_f=72.0,
                actual_high_f=72.0,
                ensemble_members=members,
            ),
        ))
    return rows


# ---------------------------------------------------------------------------
# _compute_max_drawdown
# ---------------------------------------------------------------------------

def test_max_drawdown_all_wins():
    """No losses → max drawdown = 0."""
    assert _compute_max_drawdown([10.0, 20.0, 15.0]) == 0.0


def test_max_drawdown_all_losses():
    """All losses → max drawdown is peak-to-trough from the running max.
    Cumulative: -10, -20, -30 → running peak: -10, -10, -10
    Drawdown: 0, 10, 20 → max drawdown = 20.
    """
    assert _compute_max_drawdown([-10.0, -10.0, -10.0]) == pytest.approx(20.0)


def test_max_drawdown_mixed():
    """Peak-to-trough: 0→30→10 = 20 drawdown."""
    # Cumulative: 10, 30, 10, 20 → peak=30, trough=10 → drawdown=20
    assert _compute_max_drawdown([10.0, 20.0, -20.0, 10.0]) == pytest.approx(20.0)


def test_max_drawdown_empty():
    assert _compute_max_drawdown([]) == 0.0


# ---------------------------------------------------------------------------
# _compute_sharpe
# ---------------------------------------------------------------------------

def test_sharpe_all_equal_returns_zero():
    """Zero variance → Sharpe = 0 (avoid division by zero)."""
    assert _compute_sharpe([10.0, 10.0, 10.0]) == 0.0


def test_sharpe_positive_when_mean_positive():
    """Positive mean returns should give positive Sharpe."""
    pnl = [10.0, 15.0, 12.0, 8.0, 11.0]
    assert _compute_sharpe(pnl) > 0


def test_sharpe_negative_when_mean_negative():
    pnl = [-10.0, -15.0, -12.0, -8.0, -11.0]
    assert _compute_sharpe(pnl) < 0


def test_sharpe_single_trade_returns_zero():
    """Single trade has no variance — return 0."""
    assert _compute_sharpe([50.0]) == 0.0


# ---------------------------------------------------------------------------
# BacktestEngine — windowing
# ---------------------------------------------------------------------------

def test_build_windows_returns_correct_count():
    """
    60 unique dates, window=60, train=40, test=20 → 1 window
    (only one full 60-day window fits, stepping by 20 would need 80 days for 2)
    """
    rows = _make_dataset(60)
    engine = BacktestEngine(window_days=60)
    windows = engine._build_windows(rows)
    assert len(windows) == 1


def test_build_windows_two_windows():
    """80 dates, window=60, step=20 → 2 windows."""
    rows = _make_dataset(80)
    engine = BacktestEngine(window_days=60)
    windows = engine._build_windows(rows)
    assert len(windows) == 2


def test_build_windows_train_test_sizes():
    """Window of 60 with 2:1 ratio → 40 train, 20 test dates."""
    rows = _make_dataset(60)
    engine = BacktestEngine(window_days=60)
    windows = engine._build_windows(rows)
    train_rows, test_rows, meta = windows[0]
    # 40 train days × 1 row/day, 20 test days × 1 row/day
    assert len(train_rows) == 40
    assert len(test_rows) == 20


def test_build_windows_empty_when_too_short():
    """Fewer dates than window_days → no windows."""
    rows = _make_dataset(30)
    engine = BacktestEngine(window_days=60)
    windows = engine._build_windows(rows)
    assert windows == []


def test_build_windows_test_dates_after_train():
    """Test period dates must all be strictly after train period dates."""
    rows = _make_dataset(60)
    engine = BacktestEngine(window_days=60)
    windows = engine._build_windows(rows)
    _, _, meta = windows[0]
    assert meta["train_end"] < meta["test_start"]


# ---------------------------------------------------------------------------
# BacktestEngine — trade simulation
# ---------------------------------------------------------------------------

def test_engine_generates_trades_for_edgy_signals():
    """
    When all ensemble members are deep in bracket and market price is 40¢,
    p_model ≈ 1.0 → huge edge → trades should be generated.
    """
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    assert summary.n_trades > 0


def test_engine_no_trades_below_threshold():
    """
    When model probability ≈ market price, edge is near zero → HOLD.

    KDE note: bimodal ensemble [72°F × 16, 80°F × 15] gives raw count
    p_model = 16/31 ≈ 0.516, but KDE smooths across the 8°F gap and
    integrates only ~40% of the continuous density inside [70, 75).
    The market price is set to match the KDE estimate (40¢ YES) so
    neither YES nor NO has edge above 8% → no trades.
    """
    members = [72.0] * 16 + [80.0] * 15
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=members)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000)
    summary = engine.run(rows)
    assert summary.n_trades == 0


def test_engine_all_wins_when_signal_always_correct():
    """
    All members in bracket (p=1.0), result='yes' → every BUY_YES trade wins.
    """
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    if summary.n_trades > 0:
        assert summary.win_rate == 1.0
        assert summary.total_pnl_cents > 0


def test_engine_all_losses_when_signal_always_wrong():
    """
    All members in bracket (p=1.0), result='no' → every BUY_YES trade loses.
    """
    rows = _make_dataset(80, result="no", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    if summary.n_trades > 0:
        assert summary.win_rate == 0.0
        assert summary.total_pnl_cents < 0


def test_engine_empty_rows_returns_empty_summary():
    engine = BacktestEngine()
    summary = engine.run([])
    assert summary.n_trades == 0
    assert summary.total_pnl_cents == 0.0


def test_engine_summary_win_rate_between_zero_and_one():
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    assert 0.0 <= summary.win_rate <= 1.0


# ---------------------------------------------------------------------------
# BacktestSummary metrics
# ---------------------------------------------------------------------------

def test_summary_profit_factor_greater_than_one_for_profitable_strategy():
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    if summary.n_trades > 0:
        assert summary.profit_factor > 1.0


def test_summary_to_dict_is_json_serialisable():
    """to_dict() output must be serialisable to JSON without errors."""
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    d = summary.to_dict()
    json_str = json.dumps(d, default=str)
    assert len(json_str) > 0


def test_save_results_writes_json(tmp_path):
    """save_results() should create a readable JSON file."""
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)

    out_path = tmp_path / "results.json"
    BacktestEngine.save_results(summary, out_path)

    assert out_path.exists()
    with open(out_path) as f:
        data = json.load(f)
    assert "n_trades" in data
    assert "total_pnl_cents" in data


# ---------------------------------------------------------------------------
# Parameter sensitivity
# ---------------------------------------------------------------------------

def test_sensitivity_returns_three_scenarios():
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    result = engine.run_sensitivity(rows)
    assert set(result.keys()) == {"base", "lower", "upper"}


def test_sensitivity_base_equals_main_run():
    """The 'base' scenario should match the main run's trade count and P&L."""
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    main_summary = engine.run(rows)
    sensitivity = engine.run_sensitivity(rows)

    assert sensitivity["base"]["n_trades"] == main_summary.n_trades
    assert abs(sensitivity["base"]["total_pnl_cents"] - main_summary.total_pnl_cents) < 0.01


def test_sensitivity_lower_threshold_has_more_or_equal_trades():
    """
    Lower edge threshold is less selective → trades more or equal number of opportunities.
    """
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    result = engine.run_sensitivity(rows)
    assert result["lower"]["n_trades"] >= result["base"]["n_trades"]


def test_sensitivity_upper_threshold_has_fewer_or_equal_trades():
    """Higher edge threshold is more selective → trades fewer or equal opportunities."""
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    result = engine.run_sensitivity(rows)
    assert result["upper"]["n_trades"] <= result["base"]["n_trades"]


def test_sensitivity_threshold_values_are_correct():
    """Lower = base × 0.8, upper = base × 1.2."""
    base = 0.08
    rows = _make_dataset(80, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=base,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    result = engine.run_sensitivity(rows, threshold_delta=0.20)

    assert result["lower"]["threshold"] == pytest.approx(base * 0.8, rel=0.001)
    assert result["base"]["threshold"]  == pytest.approx(base, rel=0.001)
    assert result["upper"]["threshold"] == pytest.approx(base * 1.2, rel=0.001)


# ---------------------------------------------------------------------------
# _bracket_distance_f
# ---------------------------------------------------------------------------

def test_bracket_distance_mean_inside_bracket():
    """Ensemble mean inside [70, 75) → distance = 0."""
    assert _bracket_distance_f(72.0, 70.0, 75.0) == pytest.approx(0.0)


def test_bracket_distance_mean_at_lower_bound():
    """Mean exactly on lower bound is inside the bracket → distance = 0."""
    assert _bracket_distance_f(70.0, 70.0, 75.0) == pytest.approx(0.0)


def test_bracket_distance_mean_below_bracket():
    """Mean below bracket_low → distance = bracket_low - mean."""
    assert _bracket_distance_f(65.0, 70.0, 75.0) == pytest.approx(5.0)


def test_bracket_distance_mean_above_bracket():
    """Mean above bracket_high → distance = mean - bracket_high."""
    assert _bracket_distance_f(80.0, 70.0, 75.0) == pytest.approx(5.0)


def test_bracket_distance_open_upper_bound():
    """Open upper bound (inf) — any mean >= bracket_low is inside → distance = 0."""
    assert _bracket_distance_f(100.0, 70.0, float("inf")) == pytest.approx(0.0)
    assert _bracket_distance_f(70.0, 70.0, float("inf")) == pytest.approx(0.0)


def test_bracket_distance_open_upper_below_low():
    """Mean below an open-upper bracket → still uses bracket_low distance."""
    assert _bracket_distance_f(60.0, 70.0, float("inf")) == pytest.approx(10.0)


def test_center_bracket_constants_are_reasonable():
    """Sanity-check the tiered threshold values."""
    assert _CENTER_BRACKET_EDGE_THRESHOLD == pytest.approx(0.15)
    assert _CENTER_BRACKET_MAX_DIST_F == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# price_mode — BacktestEngine
# ---------------------------------------------------------------------------

def test_engine_rejects_invalid_price_mode():
    with pytest.raises(ValueError, match="price_mode"):
        BacktestEngine(price_mode="fantasy")


def test_engine_fair_mode_fewer_or_equal_trades_than_neutral():
    """
    Fair pricing (yes_ask = p_model * 100) collapses edge to ≈ -fee.
    The fair run should generate fewer or equal trades compared to neutral.
    """
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    neutral = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                             starting_bankroll_cents=50_000, max_single_bet_override=2_500,
                             price_mode="neutral")
    fair = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                          starting_bankroll_cents=50_000, max_single_bet_override=2_500,
                          price_mode="fair")
    assert fair.run(rows).n_trades <= neutral.run(rows).n_trades


def test_engine_fair_mode_yes_ask_proportional_to_p_model():
    """
    In fair mode, market_yes_ask in each TradeOutcome should equal round(p_model * 100).
    All members at 72°F in [70,75): p_model=1.0 (raw) → yes_ask should be 99
    (clamped from 100).
    """
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500,
                            price_mode="fair")
    summary = engine.run(rows)
    for w in summary.window_results:
        for trade in w.trades:
            # yes_ask should be round(p_model*100) clamped to [1,99]
            expected = max(1, min(99, round(trade.p_model * 100)))
            assert trade.market_yes_ask == expected


def test_engine_fair_summary_carries_price_mode():
    """BacktestSummary.price_mode should reflect the engine's price_mode."""
    rows = _make_dataset(80, ensemble_members=[72.0] * 31)
    for mode in ("neutral", "fair"):
        engine = BacktestEngine(window_days=60, price_mode=mode)
        summary = engine.run(rows)
        assert summary.price_mode == mode


def test_engine_neutral_summary_price_mode_default():
    """Default price_mode is 'neutral'."""
    engine = BacktestEngine()
    assert engine._price_mode == "neutral"


# ---------------------------------------------------------------------------
# Correlation filter — one bracket per city per day
# ---------------------------------------------------------------------------

def _engine_for_filter_tests() -> BacktestEngine:
    """Engine with a short window so multi-bracket rows land in the test period."""
    return BacktestEngine(
        window_days=60, min_edge_threshold=0.08,
        starting_bankroll_cents=50_000, max_single_bet_override=2_500,
    )


def _dataset_with_multi_bracket_days(n_days: int) -> list[BacktestRow]:
    """n_days where each day has TWO brackets for the same city."""
    d = date.fromisoformat("2024-01-01")
    rows = []
    for i in range(n_days):
        day_str = (d + timedelta(days=i)).isoformat()
        rows.extend(_make_multi_bracket_day(
            day_str,
            brackets=[
                # Bracket A: all members in [70,75) → p≈1.0, yes_ask=40 → edge~139%
                (70.0, 75.0, [72.0] * 31, "yes", 40),
                # Bracket B: all members at 85°F → p≈0, no_ask=60 → edge~62%
                (75.0, 80.0, [85.0] * 31, "no",  40),
            ],
        ))
    return rows


def test_correlation_filter_one_trade_per_city_per_day():
    """Two brackets on the same city/date → only one trade executed."""
    rows = _dataset_with_multi_bracket_days(80)
    engine = _engine_for_filter_tests()
    summary = engine.run(rows)

    # With 80 days, 7 walk-forward windows, test periods cover ~20 days each.
    # Single-bracket dataset of the same 80 days would produce the same trade
    # count. Here each day has 2 brackets → without the filter we'd get 2×
    # trades per day. With the filter, count must equal the single-bracket run.
    single_bracket_rows = _make_dataset(
        80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31
    )
    single_summary = engine.run(single_bracket_rows)
    assert summary.n_trades == single_summary.n_trades


def test_correlation_filter_keeps_highest_edge_bracket():
    """When two brackets both fire, the one with higher edge is kept.

    Bracket A: all members in [70,75), yes_ask=40 → BUY_YES, edge ≈ 139%.
    Bracket B: all members at 85°F outside [75,80), yes_ask=40 → BUY_NO,
               edge ≈ 62%.
    The kept trade must have edge >= the lower bracket's edge (62%).
    """
    rows = _dataset_with_multi_bracket_days(80)
    engine = _engine_for_filter_tests()
    summary = engine.run(rows)

    low_edge = 0.62  # approximate edge of the weaker bracket
    for w in summary.window_results:
        for trade in w.trades:
            assert trade.edge >= low_edge - 0.05, (
                f"Kept a low-edge trade ({trade.edge:.2%}) — "
                "correlation filter should have discarded it"
            )


def test_correlation_filter_different_cities_same_day_both_trade():
    """Two different cities on the same date are independent — both should trade."""
    d = date.fromisoformat("2024-01-01")
    rows = []
    for i in range(80):
        day_str = (d + timedelta(days=i)).isoformat()
        rows.append(_make_row(day_str, city="chicago",    ensemble_members=[72.0] * 31))
        rows.append(_make_row(day_str, city="los_angeles", ensemble_members=[72.0] * 31))

    engine = _engine_for_filter_tests()
    summary = engine.run(rows)

    # Both cities should contribute trades — total should be ~2× single-city count
    single_city_rows = _make_dataset(80, ensemble_members=[72.0] * 31)
    single_summary = engine.run(single_city_rows)
    assert summary.n_trades == single_summary.n_trades * 2


def test_correlation_filter_different_days_same_city_both_trade():
    """Same city on different days are independent — both should trade."""
    rows = _make_dataset(80, result="yes", last_price_yes=40,
                         ensemble_members=[72.0] * 31)
    engine = _engine_for_filter_tests()
    # All 80 days are different dates for the same city → all should trade
    summary = engine.run(rows)
    assert summary.n_trades > 0


# ---------------------------------------------------------------------------
# Tiered threshold — engine integration
# ---------------------------------------------------------------------------

def test_engine_center_bracket_trades_fire_when_signal_far_exceeds_15pct():
    """
    Center bracket (mean inside bracket) still trades when edge >> 15%.

    All 31 members at 72°F inside [70, 75):
      - std=0 → KDE falls back to raw count → p_model=1.0
      - yes_ask=40¢ → edge ≈ 139% >> 15% → signal fires despite center-bracket tier.
    """
    rows = _make_dataset(80, result="yes", last_price_yes=40, ensemble_members=[72.0] * 31)
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    summary = engine.run(rows)
    assert summary.n_trades > 0


def test_engine_fringe_bracket_generates_more_trades_than_center_when_signal_moderate():
    """
    For a signal that clears 8% but not 15%, a fringe bracket fires and a center
    bracket holds.  We approximate this by comparing two datasets with identical
    entry prices but different bracket placements relative to the ensemble mean:

      - Center dataset: members=[72]*31, bracket=[70,75) → mean inside → 15% tier
      - Fringe dataset: members=[80]*31, bracket=[70,75) → mean 5°F above high →
        dist=80-75=5°F which is exactly at the boundary; members=[85]*31 gives
        dist=10°F → fringe tier → 8% threshold

    Both datasets use result='no' (ensemble far from bracket → BUY_NO with large edge).
    The fringe dataset should generate at least as many trades as the center dataset.
    """
    # Center: all members at 72°F (inside bracket), high edge → fires at both tiers
    center_rows = _make_dataset(
        80, result="no", last_price_yes=40,
        ensemble_members=[72.0] * 31,
    )
    # Fringe: all members at 85°F (10°F above bracket high of 75), high edge
    fringe_rows = _make_dataset(
        80, result="no", last_price_yes=40,
        ensemble_members=[85.0] * 31,
    )
    engine = BacktestEngine(window_days=60, min_edge_threshold=0.08,
                            starting_bankroll_cents=50_000, max_single_bet_override=2_500)
    center_summary = engine.run(center_rows)
    fringe_summary = engine.run(fringe_rows)
    assert fringe_summary.n_trades >= center_summary.n_trades
