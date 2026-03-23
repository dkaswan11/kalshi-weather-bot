"""
Tests for telegram_alerts.py — message formatting and send behaviour.

Strategy:
  - Formatter functions (format_trade_alert, format_daily_summary,
    format_error_alert) are pure — tested directly with no mocking.
  - Send functions (send_trade_alert, send_daily_summary, send_error_alert)
    are tested by patching _fire() and _enabled() — the Telegram Bot API
    is never called.
"""

import pytest
from unittest.mock import patch, MagicMock

from src.monitoring.telegram_alerts import (
    format_trade_alert,
    format_daily_summary,
    format_error_alert,
    format_guaranteed_alert,
    send_trade_alert,
    send_daily_summary,
    send_error_alert,
    send_guaranteed_alert,
)


# ---------------------------------------------------------------------------
# format_trade_alert — paper mode
# ---------------------------------------------------------------------------

def test_trade_alert_contains_ticker():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "KXHIGH-CHI-20240715-73" in msg


def test_trade_alert_contains_city():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "chicago" in msg


def test_trade_alert_contains_side():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="NO", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "NO" in msg


def test_trade_alert_paper_mode_shows_paper_label():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "PAPER" in msg


def test_trade_alert_live_mode_shows_live_label():
    msg = format_trade_alert(
        mode="live", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "LIVE" in msg



def test_trade_alert_total_cost_shown_as_dollars():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "$2.00" in msg


def test_trade_alert_edge_shown_as_percentage():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "20.0%" in msg


def test_trade_alert_p_model_shown_as_percentage():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "60.0%" in msg


def test_trade_alert_balance_shown_when_provided():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60, balance_after_cents=49800,
    )
    assert "$498.00" in msg


def test_trade_alert_balance_absent_when_not_provided():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "Balance" not in msg


def test_trade_alert_order_id_shown_when_provided():
    msg = format_trade_alert(
        mode="live", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60, order_id="kalshi-order-abc",
    )
    assert "kalshi-order-abc" in msg


def test_trade_alert_order_id_absent_when_not_provided():
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "Order ID" not in msg


def test_trade_alert_is_html_formatted():
    """Message should use HTML bold tags for key values."""
    msg = format_trade_alert(
        mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
        side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60,
    )
    assert "<b>" in msg


# ---------------------------------------------------------------------------
# format_daily_summary
# ---------------------------------------------------------------------------

def test_daily_summary_contains_date():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=500.0, win_count=3, loss_count=1, open_positions=2,
    )
    assert "2024-07-15" in msg


def test_daily_summary_positive_pnl_shown_with_plus_sign():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=500.0, win_count=3, loss_count=1, open_positions=2,
    )
    assert "+$5.00" in msg


def test_daily_summary_negative_pnl_shown_with_minus_sign():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=-300.0, win_count=0, loss_count=3, open_positions=0,
    )
    assert "-$3.00" in msg


def test_daily_summary_zero_pnl():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=0.0, win_count=0, loss_count=0, open_positions=0,
    )
    assert "+$0.00" in msg


def test_daily_summary_win_loss_counts():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=500.0, win_count=7, loss_count=3, open_positions=0,
    )
    assert "7W" in msg
    assert "3L" in msg


def test_daily_summary_win_rate_calculation():
    """7W / 3L = 70% win rate."""
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=500.0, win_count=7, loss_count=3, open_positions=0,
    )
    assert "70%" in msg


def test_daily_summary_win_rate_zero_when_no_trades():
    """No trades → no division by zero, just 0%."""
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=0.0, win_count=0, loss_count=0, open_positions=0,
    )
    assert "0%" in msg


def test_daily_summary_open_positions():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=0.0, win_count=1, loss_count=0, open_positions=4,
    )
    assert "4" in msg
    assert "Open" in msg


def test_daily_summary_positive_uses_up_emoji():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=500.0, win_count=3, loss_count=1, open_positions=0,
    )
    assert "📈" in msg


def test_daily_summary_negative_uses_down_emoji():
    msg = format_daily_summary(
        date="2024-07-15", pnl_cents=-300.0, win_count=0, loss_count=3, open_positions=0,
    )
    assert "📉" in msg


# ---------------------------------------------------------------------------
# format_error_alert
# ---------------------------------------------------------------------------

def test_error_alert_contains_message():
    msg = format_error_alert("Kill switch triggered: max drawdown exceeded")
    assert "Kill switch triggered: max drawdown exceeded" in msg


def test_error_alert_contains_alert_label():
    msg = format_error_alert("API outage detected")
    assert "ALERT" in msg


def test_error_alert_uses_alarm_emoji():
    msg = format_error_alert("3 consecutive API errors")
    assert "🚨" in msg


def test_error_alert_is_html_formatted():
    msg = format_error_alert("something broke")
    assert "<b>" in msg


# ---------------------------------------------------------------------------
# send_trade_alert — disabled path (no Telegram config)
# ---------------------------------------------------------------------------

def test_send_trade_alert_does_not_call_fire_when_disabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=False), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_trade_alert(
            mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
            side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60,
        )
        mock_fire.assert_not_called()


# ---------------------------------------------------------------------------
# send_trade_alert — enabled path
# ---------------------------------------------------------------------------

def test_send_trade_alert_calls_fire_when_enabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_trade_alert(
            mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
            side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60,
        )
        mock_fire.assert_called_once()


def test_send_trade_alert_passes_formatted_text_to_fire():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_trade_alert(
            mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
            side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60,
        )
        sent_text = mock_fire.call_args[0][0]
        assert "KXHIGH-CHI-20240715-73" in sent_text
        assert "YES" in sent_text


def test_send_trade_alert_fails_silently_on_fire_exception():
    """If _fire raises, the exception should be swallowed."""
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire", side_effect=RuntimeError("network down")):
        # Should not raise
        send_trade_alert(
            mode="paper", ticker="KXHIGH-CHI-20240715-73", city="chicago",
            side="YES", fill_price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60,
        )


# ---------------------------------------------------------------------------
# send_daily_summary — disabled path
# ---------------------------------------------------------------------------

def test_send_daily_summary_does_not_call_fire_when_disabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=False), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_daily_summary("2024-07-15", 500.0, 3, 1, 2)
        mock_fire.assert_not_called()


def test_send_daily_summary_does_not_raise_when_disabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=False):
        send_daily_summary("2024-07-15", 500.0, 3, 1, 2)


# ---------------------------------------------------------------------------
# send_daily_summary — enabled path
# ---------------------------------------------------------------------------

def test_send_daily_summary_calls_fire_when_enabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_daily_summary("2024-07-15", 500.0, 3, 1, 2)
        mock_fire.assert_called_once()


def test_send_daily_summary_passes_date_in_text():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_daily_summary("2024-07-15", 500.0, 3, 1, 2)
        sent_text = mock_fire.call_args[0][0]
        assert "2024-07-15" in sent_text


def test_send_daily_summary_fails_silently_on_fire_exception():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire", side_effect=ConnectionError("timeout")):
        send_daily_summary("2024-07-15", 500.0, 3, 1, 2)


# ---------------------------------------------------------------------------
# send_error_alert — disabled path
# ---------------------------------------------------------------------------

def test_send_error_alert_does_not_call_fire_when_disabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=False), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_error_alert("Kill switch: max drawdown hit")
        mock_fire.assert_not_called()


def test_send_error_alert_does_not_raise_when_disabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=False):
        send_error_alert("Kill switch: max drawdown hit")


# ---------------------------------------------------------------------------
# send_error_alert — enabled path
# ---------------------------------------------------------------------------

def test_send_error_alert_calls_fire_when_enabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_error_alert("Kill switch: max drawdown hit")
        mock_fire.assert_called_once()


def test_send_error_alert_passes_error_message_in_text():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_error_alert("API outage detected")
        sent_text = mock_fire.call_args[0][0]
        assert "API outage detected" in sent_text


def test_send_error_alert_fails_silently_on_fire_exception():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire", side_effect=OSError("send failed")):
        send_error_alert("something broke")


# ---------------------------------------------------------------------------
# format_guaranteed_alert
# ---------------------------------------------------------------------------

def _guaranteed_kwargs(**overrides):
    base = dict(
        mode="paper", ticker="KXHIGHCHI-26JUL15-B72.5", city="chicago",
        side="NO", signal_type="GUARANTEED_NO",
        fill_price_cents=88, quantity=10, total_cost_cents=880,
        current_temp_f=73.2, bracket_low=72.0, bracket_high=73.0,
        available_contracts=25,
    )
    base.update(overrides)
    return base


def test_guaranteed_alert_contains_lock_emoji():
    msg = format_guaranteed_alert(**_guaranteed_kwargs())
    assert "🔒" in msg


def test_guaranteed_alert_shows_signal_type():
    msg = format_guaranteed_alert(**_guaranteed_kwargs())
    assert "GUARANTEED_NO" in msg


def test_guaranteed_alert_shows_temperature():
    msg = format_guaranteed_alert(**_guaranteed_kwargs(current_temp_f=73.2))
    assert "73.2" in msg


def test_guaranteed_alert_shows_bracket():
    msg = format_guaranteed_alert(**_guaranteed_kwargs(bracket_low=72.0, bracket_high=73.0))
    assert "72" in msg
    assert "73" in msg


def test_guaranteed_alert_shows_depth():
    msg = format_guaranteed_alert(**_guaranteed_kwargs(available_contracts=25))
    assert "25" in msg


def test_send_guaranteed_alert_calls_fire_when_enabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=True), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_guaranteed_alert(**_guaranteed_kwargs())
        mock_fire.assert_called_once()


def test_send_guaranteed_alert_does_not_call_fire_when_disabled():
    with patch("src.monitoring.telegram_alerts._enabled", return_value=False), \
         patch("src.monitoring.telegram_alerts._fire") as mock_fire:
        send_guaranteed_alert(**_guaranteed_kwargs())
        mock_fire.assert_not_called()
