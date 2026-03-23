"""
Telegram alerts — trade notifications, daily P&L summary, and error alerts.

HOW IT WORKS
------------
All three public functions are async-safe: they each fire-and-forget a
coroutine via `asyncio.run()` when called from synchronous code, or can be
awaited directly when called from an async context.

Because Python doesn't let you call `asyncio.run()` inside a running event
loop (it raises RuntimeError), we detect the situation and schedule the send
as a Task on the running loop instead. This means the module works correctly
whether the bot's main loop is sync or async.

FAIL-SILENT CONTRACT
--------------------
If Telegram is not configured (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID are
empty), all three functions log a debug message and return immediately without
raising. Same for any network error during send — we log a warning and
continue. Telegram is monitoring, not a critical path; a lost alert must never
crash the trading loop.

MESSAGE FORMAT
--------------
All messages use Telegram's HTML parse mode so we can bold key figures.
Example trade alert:

  🟢 PAPER TRADE — BUY YES
  Market: KXHIGH-CHI-20240715-73 (chicago)
  Fill:   40¢ × 5 = $2.00
  Edge:   20.0% | p_model: 60.0%
  Balance: $498.00
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Optional

from src.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal send helper
# ---------------------------------------------------------------------------

async def _send(text: str) -> None:
    """
    Send a plain HTML message to the configured Telegram chat.

    Raises on network errors — callers wrap this in try/except.
    """
    # Import here so that missing python-telegram-bot doesn't break the
    # rest of the app if Telegram is not configured.
    from telegram import Bot  # type: ignore[import]

    bot = Bot(token=settings.TELEGRAM_BOT_TOKEN)
    async with bot:
        await bot.send_message(
            chat_id=settings.TELEGRAM_CHAT_ID,
            text=text,
            parse_mode="HTML",
        )


def _fire(text: str) -> None:
    """
    Schedule _send(text) in a way that works in both sync and async contexts.

    - If no event loop is running (sync context): asyncio.run() creates one.
    - If a loop is already running (async context): we schedule a Task and
      do NOT await it (fire-and-forget). The Task will complete on the next
      iteration of the running loop.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and loop.is_running():
        # We're inside an async context — schedule without blocking.
        loop.create_task(_send(text))
    else:
        # Sync context — create a temporary event loop.
        asyncio.run(_send(text))


def _enabled() -> bool:
    """Return True if both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""
    return bool(settings.TELEGRAM_BOT_TOKEN and settings.TELEGRAM_CHAT_ID)


# ---------------------------------------------------------------------------
# Message formatters (pure functions — no I/O, testable without mocking)
# ---------------------------------------------------------------------------

def format_trade_alert(
    mode: str,
    ticker: str,
    city: str,
    side: str,
    fill_price_cents: int,
    quantity: int,
    total_cost_cents: int,
    edge: float,
    p_model: float,
    balance_after_cents: Optional[int] = None,
    order_id: Optional[str] = None,
) -> str:
    """
    Build the HTML string for a trade notification.

    Args:
        mode:                'paper' or 'live'
        ticker:              Kalshi market ticker
        city:                City name (lowercase)
        side:                'YES' or 'NO'
        fill_price_cents:    Price per contract at fill
        quantity:            Number of contracts
        total_cost_cents:    fill_price × quantity
        edge:                Fee-adjusted edge (e.g. 0.20 = 20%)
        p_model:             Our model probability
        balance_after_cents: Simulated balance after trade (paper only)
        order_id:            Kalshi order ID (live only)

    Returns:
        Formatted HTML string ready for Telegram.
    """
    mode_upper = mode.upper()
    emoji = "🟢" if mode == "paper" else "🔴"
    total_dollars = total_cost_cents / 100

    lines = [
        f"{emoji} <b>{mode_upper} TRADE — BUY {side}</b>",
        f"Market: <code>{ticker}</code> ({city})",
        f"Fill:   <b>{fill_price_cents}¢ × {quantity}</b> = ${total_dollars:.2f}",
        f"Edge:   <b>{edge * 100:.1f}%</b> | p_model: {p_model * 100:.1f}%",
    ]

    if balance_after_cents is not None:
        lines.append(f"Balance: ${balance_after_cents / 100:.2f}")

    if order_id:
        lines.append(f"Order ID: <code>{order_id}</code>")

    return "\n".join(lines)


def format_daily_summary(
    date: str,
    pnl_cents: float,
    win_count: int,
    loss_count: int,
    open_positions: int,
) -> str:
    """
    Build the HTML string for the end-of-day P&L summary.

    Args:
        date:           ISO date string (e.g. '2024-07-15')
        pnl_cents:      Net P&L for the day in cents (negative = loss)
        win_count:      Number of winning trades settled today
        loss_count:     Number of losing trades settled today
        open_positions: Number of trades still awaiting settlement

    Returns:
        Formatted HTML string ready for Telegram.
    """
    total = win_count + loss_count
    win_rate = (win_count / total * 100) if total > 0 else 0.0
    pnl_dollars = abs(pnl_cents) / 100
    pnl_sign = "+" if pnl_cents >= 0 else "-"
    pnl_emoji = "📈" if pnl_cents >= 0 else "📉"

    lines = [
        f"{pnl_emoji} <b>Daily Summary — {date}</b>",
        f"P&L: <b>{pnl_sign}${pnl_dollars:.2f}</b>",
        f"Results: {win_count}W / {loss_count}L ({win_rate:.0f}% win rate)",
        f"Open positions: {open_positions}",
    ]

    return "\n".join(lines)


def format_error_alert(error_message: str) -> str:
    """
    Build the HTML string for a critical error notification.

    Args:
        error_message: Human-readable description of the error.

    Returns:
        Formatted HTML string ready for Telegram.
    """
    return f"🚨 <b>ALERT</b>\n{error_message}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def send_trade_alert(
    mode: str,
    ticker: str,
    city: str,
    side: str,
    fill_price_cents: int,
    quantity: int,
    total_cost_cents: int,
    edge: float,
    p_model: float,
    balance_after_cents: Optional[int] = None,
    order_id: Optional[str] = None,
) -> None:
    """
    Send a trade notification to Telegram.

    Fails silently if Telegram is not configured or the send fails.
    Safe to call from both sync and async contexts.

    Args: see format_trade_alert() for parameter descriptions.
    """
    if not _enabled():
        logger.debug("send_trade_alert: Telegram not configured, skipping.")
        return

    text = format_trade_alert(
        mode=mode,
        ticker=ticker,
        city=city,
        side=side,
        fill_price_cents=fill_price_cents,
        quantity=quantity,
        total_cost_cents=total_cost_cents,
        edge=edge,
        p_model=p_model,
        balance_after_cents=balance_after_cents,
        order_id=order_id,
    )

    try:
        _fire(text)
        logger.debug("send_trade_alert: sent for %s", ticker)
    except Exception as exc:
        logger.warning("send_trade_alert: failed to send — %s", exc)


def send_daily_summary(
    date: str,
    pnl_cents: float,
    win_count: int,
    loss_count: int,
    open_positions: int,
) -> None:
    """
    Send the end-of-day P&L summary to Telegram.

    Fails silently if Telegram is not configured or the send fails.
    Safe to call from both sync and async contexts.

    Args: see format_daily_summary() for parameter descriptions.
    """
    if not _enabled():
        logger.debug("send_daily_summary: Telegram not configured, skipping.")
        return

    text = format_daily_summary(
        date=date,
        pnl_cents=pnl_cents,
        win_count=win_count,
        loss_count=loss_count,
        open_positions=open_positions,
    )

    try:
        _fire(text)
        logger.debug("send_daily_summary: sent for %s", date)
    except Exception as exc:
        logger.warning("send_daily_summary: failed to send — %s", exc)


def format_guaranteed_alert(
    mode: str,
    ticker: str,
    city: str,
    side: str,
    signal_type: str,
    fill_price_cents: int,
    quantity: int,
    total_cost_cents: int,
    current_temp_f: float,
    bracket_low: float,
    bracket_high: float,
    available_contracts: int,
    balance_after_cents: Optional[int] = None,
    order_id: Optional[str] = None,
) -> str:
    """
    Build the HTML string for a guaranteed-outcome trade notification.

    Called when a METAR observation physically locks one side of a bracket
    market (e.g., temperature already above bracket_high → NO is certain).

    Args:
        signal_type:          "GUARANTEED_YES" or "GUARANTEED_NO"
        current_temp_f:       Observed METAR temperature that triggered the lock
        bracket_low/high:     The bracket bounds (°F)
        available_contracts:  Orderbook depth at or below GUARANTEED_MAX_PRICE_CENTS
        (other args): same as format_trade_alert
    """
    mode_upper = mode.upper()
    total_dollars = total_cost_cents / 100
    bracket_str = (
        f"[{bracket_low:.0f}, {bracket_high:.0f})"
        if math.isfinite(bracket_high)
        else f"[{bracket_low:.0f}, ∞)"
    )

    lines = [
        f"🔒 <b>{mode_upper} GUARANTEED — BUY {side}</b>",
        f"Signal: <b>{signal_type}</b>",
        f"Market: <code>{ticker}</code> ({city})",
        f"Temp: <b>{current_temp_f:.1f}°F</b> | Bracket: {bracket_str}",
        f"Fill:  <b>{fill_price_cents}¢ × {quantity}</b> = ${total_dollars:.2f}",
        f"Depth: {available_contracts} contracts available",
    ]

    if balance_after_cents is not None:
        lines.append(f"Balance: ${balance_after_cents / 100:.2f}")

    if order_id:
        lines.append(f"Order ID: <code>{order_id}</code>")

    return "\n".join(lines)


def send_guaranteed_alert(
    mode: str,
    ticker: str,
    city: str,
    side: str,
    signal_type: str,
    fill_price_cents: int,
    quantity: int,
    total_cost_cents: int,
    current_temp_f: float,
    bracket_low: float,
    bracket_high: float,
    available_contracts: int,
    balance_after_cents: Optional[int] = None,
    order_id: Optional[str] = None,
) -> None:
    """
    Send a guaranteed-outcome trade notification to Telegram.

    Fails silently if Telegram is not configured or the send fails.
    Args: see format_guaranteed_alert() for parameter descriptions.
    """
    if not _enabled():
        logger.debug("send_guaranteed_alert: Telegram not configured, skipping.")
        return

    text = format_guaranteed_alert(
        mode=mode, ticker=ticker, city=city, side=side,
        signal_type=signal_type,
        fill_price_cents=fill_price_cents, quantity=quantity,
        total_cost_cents=total_cost_cents,
        current_temp_f=current_temp_f,
        bracket_low=bracket_low, bracket_high=bracket_high,
        available_contracts=available_contracts,
        balance_after_cents=balance_after_cents,
        order_id=order_id,
    )

    try:
        _fire(text)
        logger.debug("send_guaranteed_alert: sent for %s", ticker)
    except Exception as exc:
        logger.warning("send_guaranteed_alert: failed to send — %s", exc)


def send_error_alert(error_message: str) -> None:
    """
    Send a critical error notification to Telegram.

    Intended for: kill switch triggers, API outages, 3+ consecutive errors.
    Fails silently if Telegram is not configured or the send fails.
    Safe to call from both sync and async contexts.

    Args:
        error_message: Human-readable description of the error.
    """
    if not _enabled():
        logger.debug("send_error_alert: Telegram not configured, skipping.")
        return

    text = format_error_alert(error_message)

    try:
        _fire(text)
        logger.debug("send_error_alert: sent")
    except Exception as exc:
        logger.warning("send_error_alert: failed to send — %s", exc)
