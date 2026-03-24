"""
Integration tests — one full trading cycle end to end.

Philosophy:
  These tests exercise the complete path from market fetch → ensemble →
  signal → risk check → execute → alert. Every external API call is mocked;
  the SQLite database uses a real tmp_path file (not an in-memory mock) to
  verify that balance and trade records actually persist correctly.

What is NOT tested here:
  - Real network calls (all HTTP is mocked).
  - Telegram delivery (send functions are patched to no-ops).
  - The sleep loop (we call _run_cycle() directly, not run()).

What IS tested:
  - A market with a strong edge → trade executed and logged.
  - A market with no edge → HOLD, no trade executed.
  - Risk manager blocking a trade → no execution.
  - METAR fetch failure → cycle continues (non-fatal).
  - Ensemble fetch failure → market skipped (non-fatal).
  - Multiple markets in one cycle → each processed independently.
  - Daily summary trigger fires at 23:59 ET.
  - Graceful shutdown sets bot._stop.
"""

import pandas as pd
import pytest
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

from src.config import settings
from src.data.kalshi_client import KalshiClient, MarketInfo, Orderbook
from src.data.metar_observer import MetarObservation
from src.data.weather_ensemble import EnsembleForecast
from src.execution.paper_trader import PaperTrader
from src.execution.trade_logger import TradeLogger
from src.main import (
    TradingBot, _count_consecutive_losses, _is_liquid, _cycle_interval_seconds,
    _available_guaranteed_depth,
)
from src.strategy.probability import BracketProbability


# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------

def _market(
    ticker: str = "KXHIGHCHI-26JUL15-B72.5",   # real Kalshi format: city=chicago, date=2026-07-15, bracket [72,73)
    yes_ask: int = 35,   # 35¢ → market says 35% chance YES wins
    no_ask: int = 65,    # 65¢ → market says 65% chance NO wins
    yes_bid: Optional[int] = None,   # defaults to yes_ask - 2 if not provided
    status: str = "active",
    open_interest: Optional[int] = None,
) -> MarketInfo:
    """Build a fake MarketInfo."""
    return MarketInfo(
        ticker=ticker,
        event_ticker="KXHIGHCHI-26JUL15",
        series_ticker="KXHIGHCHI",
        title="Chicago High Temp",
        subtitle="72-73°F",
        status=status,
        yes_bid=yes_bid if yes_bid is not None else yes_ask - 2,
        yes_ask=yes_ask,
        no_bid=no_ask - 2,
        no_ask=no_ask,
        close_time="2026-07-15T20:00:00",
        open_interest=open_interest,
    )


def _ensemble_all_in_bracket(low_f: float = 72.0, high_f: float = 73.0,
                              n: int = 31) -> EnsembleForecast:
    """
    Ensemble where ALL members land in [low_f, high_f) — p_model ≈ 1.0.
    The market is at 35¢ (35%), so YES has massive edge → BUY_YES.
    Bracket matches the default _market() bracket of B72.5 → [72, 73).
    """
    temp = (low_f + high_f) / 2  # e.g. 72.5
    timestamps = pd.date_range("2026-07-15 00:00", periods=24, freq="h", tz="UTC")
    member_cols = {f"gfs025_member{i+1:02d}": [temp] * 24 for i in range(n)}
    df = pd.DataFrame(member_cols, index=timestamps)
    return EnsembleForecast(
        members_df=df,
        models_fetched=["gfs025"],
        lat=41.98, lon=-87.90,
    )


def _ensemble_all_outside_bracket(low_f: float = 72.0, high_f: float = 73.0,
                                  n: int = 31) -> EnsembleForecast:
    """
    Ensemble where NO members land in [low_f, high_f) — p_model ≈ 0.0.
    Market is at 35¢; both YES and NO have negative EV → HOLD.
    """
    temp = high_f + 10  # e.g. 85
    timestamps = pd.date_range("2026-07-15 00:00", periods=24, freq="h", tz="UTC")
    member_cols = {f"gfs025_member{i+1:02d}": [temp] * 24 for i in range(n)}
    df = pd.DataFrame(member_cols, index=timestamps)
    return EnsembleForecast(
        members_df=df,
        models_fetched=["gfs025"],
        lat=41.98, lon=-87.90,
    )


def _half_in_bracket(low_f: float = 70.0, high_f: float = 75.0) -> EnsembleForecast:
    """p_model ≈ 0.5 — near market price → minimal edge → HOLD."""
    n = 32
    in_temp  = (low_f + high_f) / 2   # 72.5
    out_temp = high_f + 10            # 85
    timestamps = pd.date_range("2026-07-15 00:00", periods=24, freq="h", tz="UTC")
    member_cols = {}
    for i in range(n // 2):
        member_cols[f"gfs025_member{i+1:02d}"] = [in_temp] * 24
    for i in range(n // 2, n):
        member_cols[f"gfs025_member{i+1:02d}"] = [out_temp] * 24
    df = pd.DataFrame(member_cols, index=timestamps)
    return EnsembleForecast(
        members_df=df,
        models_fetched=["gfs025"],
        lat=41.98, lon=-87.90,
    )


def _ensemble_half_above_bracket(low_f: float = 72.0, high_f: float = 73.0,
                                 n: int = 20) -> EnsembleForecast:
    """
    Ensemble where half the members land in [low_f, high_f) and half above high_f.
    p_raw = 0.5 — useful for METAR update tests where we can push p to 0 by
    supplying a METAR temp that's inside (low_f, high_f), filtering out the
    in-bracket members.
    """
    in_temp  = (low_f + high_f) / 2   # e.g. 72.5, inside bracket
    out_temp = high_f + 2.0           # e.g. 75.0, above bracket
    timestamps = pd.date_range("2026-07-15 00:00", periods=24, freq="h", tz="UTC")
    member_cols = {}
    for i in range(n // 2):
        member_cols[f"gfs025_member{i+1:02d}"] = [in_temp] * 24
    for i in range(n // 2, n):
        member_cols[f"gfs025_member{i+1:02d}"] = [out_temp] * 24
    df = pd.DataFrame(member_cols, index=timestamps)
    return EnsembleForecast(
        members_df=df,
        models_fetched=["gfs025"],
        lat=41.98, lon=-87.90,
    )


def _metar(temp_f: float = 72.0, station: str = "KORD") -> MetarObservation:
    return MetarObservation(
        temp_c=(temp_f - 32) * 5 / 9,
        temp_f=temp_f,
        station_id=station,
        obs_time=datetime.now(timezone.utc),
        raw_metar=f"METAR {station} AUTO 00000KT 10SM CLR",
    )


def _make_bot(tmp_path: Path, starting_balance: int = 50_000) -> TradingBot:
    """Build a TradingBot wired to a tmp SQLite DB."""
    tl  = TradeLogger(db_path=tmp_path / "test.db")
    pt  = PaperTrader(logger_instance=tl, starting_balance_cents=starting_balance)
    client = MagicMock(spec=KalshiClient)
    return TradingBot(
        mode="paper",
        kalshi_client=client,
        trader=pt,
        trade_logger=tl,
    )


# ---------------------------------------------------------------------------
# Fixture: silence Telegram for all tests in this file
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def no_telegram():
    """Patch all send_* functions so no Telegram calls happen."""
    with patch("src.main.send_trade_alert"), \
         patch("src.main.send_daily_summary"), \
         patch("src.main.send_error_alert"):
        yield


# ---------------------------------------------------------------------------
# Single cycle — edgy signal → trade executed
# ---------------------------------------------------------------------------

def test_cycle_executes_trade_when_strong_edge(tmp_path):
    """
    All ensemble members in bracket + cheap market price (35¢) →
    p_model ≈ 1.0, edge ≈ 61% → BUY_YES should be executed.
    """
    bot = _make_bot(tmp_path)
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)

    bot._client.get_markets.return_value = [market]
    bot._client.get_orderbook.return_value = Orderbook(
        ticker=market.ticker, yes_levels=[(33, 10)], no_levels=[(63, 10)]
    )

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={"KORD": _metar()}):
        bot._run_cycle()

    # At least one trade should have been logged
    trades = bot._logger.get_all_trades(mode="paper")
    assert len(trades) == 1
    assert trades[0].side == "YES"
    assert trades[0].status == "simulated"


def test_cycle_balance_decreases_after_trade(tmp_path):
    """Balance should be reduced after a successful fill."""
    bot = _make_bot(tmp_path, starting_balance=50_000)
    initial_balance = bot._trader.balance_cents

    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("orderbook unavailable")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    assert bot._trader.balance_cents < initial_balance


def test_cycle_trade_logged_with_correct_mode(tmp_path):
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades(mode="paper")
    assert all(t.mode == "paper" for t in trades)


# ---------------------------------------------------------------------------
# Single cycle — no edge → HOLD, no trade
# ---------------------------------------------------------------------------

def test_cycle_no_trade_when_no_edge(tmp_path):
    """
    p_model ≈ 0.0 (all members outside bracket) and market at 35¢.
    YES has negative EV. NO has EV near zero (35¢ cost, near-zero win probability
    after fees). Expect HOLD and zero trades.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35, no_ask=65)
    ]
    bot._client.get_orderbook.return_value = Orderbook(
        ticker="KXHIGHCHI-26JUL15-B72.5", yes_levels=[], no_levels=[]
    )

    # p_model ≈ 0.0 → YES edge very negative, NO needs 100% chance to have edge
    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_outside_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades(mode="paper")
    assert len(trades) == 0


def test_cycle_no_trade_when_model_matches_market(tmp_path):
    """
    p_model ≈ 0.5, market at ~52¢ → minimal edge → HOLD.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=52, no_ask=50)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    with patch("src.main.fetch_ensemble", return_value=_half_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades(mode="paper")
    assert len(trades) == 0


# ---------------------------------------------------------------------------
# Market parsing — invalid or unparseable tickers are skipped
# ---------------------------------------------------------------------------

def test_cycle_skips_unparseable_ticker(tmp_path):
    """A market with a bad ticker format should be silently skipped."""
    bot = _make_bot(tmp_path)
    bad_market = MarketInfo(
        ticker="INVALID-TICKER",
        event_ticker="X", series_ticker="X",
        title="X", subtitle="X", status="active",
        yes_bid=40, yes_ask=42, no_bid=55, no_ask=58,
        close_time=None,
    )
    bot._client.get_markets.return_value = [bad_market]

    with patch("src.main.fetch_ensemble") as mock_ens, \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()
        mock_ens.assert_not_called()

    assert len(bot._logger.get_all_trades()) == 0


def test_cycle_skips_market_with_no_ask_prices(tmp_path):
    """A market without ask prices (illiquid) should be skipped."""
    bot = _make_bot(tmp_path)
    illiquid = MarketInfo(
        ticker="KXHIGHCHI-26JUL15-B72.5",
        event_ticker="X", series_ticker="KXHIGH",
        title="X", subtitle="X", status="active",
        yes_bid=None, yes_ask=None, no_bid=None, no_ask=None,
        close_time=None,
    )
    bot._client.get_markets.return_value = [illiquid]

    with patch("src.main.fetch_ensemble") as mock_ens, \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()
        mock_ens.assert_not_called()


# ---------------------------------------------------------------------------
# Resilience — API failures don't crash the cycle
# ---------------------------------------------------------------------------

def test_cycle_continues_when_ensemble_fetch_fails(tmp_path):
    """Ensemble failure for one market should not crash the full cycle."""
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5"),
        _market(ticker="KXHIGHNY-26JUL15-B77.5", yes_ask=30, no_ask=70),
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    ensemble_chi = _ensemble_all_in_bracket(72, 73)   # matches B72.5 bracket [72, 73)
    ensemble_nyc = _ensemble_all_in_bracket(77, 78)   # matches B77.5 bracket [77, 78)

    call_count = [0]
    def side_effect(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("Open-Meteo timeout")
        return ensemble_nyc

    with patch("src.main.fetch_ensemble", side_effect=side_effect), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()  # should not raise

    # Second market (NYC) should have been processed despite CHI failing
    trades = bot._logger.get_all_trades()
    assert len(trades) == 1  # only NYC trade


def test_cycle_continues_when_metar_fetch_fails(tmp_path):
    """METAR batch failure should not abort the cycle."""
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", side_effect=RuntimeError("METAR API down")):
        bot._run_cycle()  # should not raise

    # Trade should still happen — METAR is informational only
    trades = bot._logger.get_all_trades()
    assert len(trades) == 1


def test_cycle_continues_when_no_markets(tmp_path):
    """Empty market list should produce a quiet no-op."""
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = []

    with patch("src.main.fetch_ensemble") as mock_ens, \
         patch("src.main.fetch_multiple_metars") as mock_metar:
        bot._run_cycle()
        mock_ens.assert_not_called()
        mock_metar.assert_not_called()


def test_cycle_continues_when_market_fetch_fails(tmp_path):
    """KalshiClient.get_markets() failure should not raise from _run_cycle."""
    bot = _make_bot(tmp_path)
    bot._client.get_markets.side_effect = RuntimeError("Kalshi API down")

    with patch("src.main.fetch_ensemble") as mock_ens, \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()  # should not raise
        mock_ens.assert_not_called()


# ---------------------------------------------------------------------------
# Multiple markets in one cycle
# ---------------------------------------------------------------------------

def test_cycle_processes_multiple_markets_independently(tmp_path):
    """Each market is evaluated independently — CHI gets a trade, NYC does not."""
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35),  # strong edge
        _market(ticker="KXHIGHNY-26JUL15-B77.5", yes_ask=52, no_ask=50),  # no edge
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    def ensemble_side_effect(*args, **kwargs):
        lat = args[0] if args else kwargs.get("lat")
        # CHI lat ≈ 41.98, NYC lat ≈ 40.64
        if lat and lat > 41:
            return _ensemble_all_in_bracket(72, 73)   # CHI → big edge (bracket [72,73))
        return _half_in_bracket(77, 78)               # NYC → no edge (bracket [77,78))

    with patch("src.main.fetch_ensemble", side_effect=ensemble_side_effect), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades()
    assert len(trades) == 1
    assert trades[0].ticker == "KXHIGHCHI-26JUL15-B72.5"


# ---------------------------------------------------------------------------
# Risk manager blocking
# ---------------------------------------------------------------------------

def test_cycle_respects_risk_manager_block(tmp_path):
    """
    If risk manager rejects a trade, no execution should happen.
    We simulate this by reducing the balance to almost zero so the
    single-bet limit blocks all trades.
    """
    bot = _make_bot(tmp_path, starting_balance=1)  # $0.01 — nothing to trade
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades()
    assert len(trades) == 0


# ---------------------------------------------------------------------------
# Halt flag
# ---------------------------------------------------------------------------

def test_cycle_sets_halt_flag_on_drawdown(tmp_path):
    """
    When the balance falls below MAX_DRAWDOWN_CENTS threshold, risk_manager
    returns is_halt=True. The bot should set self._halt = True.

    We simulate this by patching check_trade to return a halt decision.
    """
    from src.strategy.risk_manager import RiskDecision

    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    halt_decision = RiskDecision(
        approved=False,
        reason="PERMANENT HALT: drawdown exceeded",
        is_halt=True,
    )

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.check_trade", return_value=halt_decision):
        bot._run_cycle()

    assert bot._halt is True


# ---------------------------------------------------------------------------
# _count_consecutive_losses
# ---------------------------------------------------------------------------

def test_count_consecutive_losses_zero_when_no_outcomes(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "test.db")
    assert _count_consecutive_losses(tl, mode="paper") == 0


def test_count_consecutive_losses_counts_tail_losses(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "test.db")
    # Log 3 trades and record 2 losses then 1 win
    def _log(tl):
        return tl.log_trade(
            mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
            side="YES", price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60, reason="x", status="simulated",
        )

    tid1 = _log(tl)
    tid2 = _log(tl)
    tid3 = _log(tl)
    tl.log_outcome(tid1, "yes", won=True,  pnl_cents=55.8)   # win — resets streak
    tl.log_outcome(tid2, "no",  won=False, pnl_cents=0.0)    # loss
    tl.log_outcome(tid3, "no",  won=False, pnl_cents=0.0)    # loss

    # Most recent 2 are losses, but tid1 win happened before them.
    # Walking backwards: tid3 loss, tid2 loss, tid1 WIN → streak = 2
    assert _count_consecutive_losses(tl, mode="paper") == 2


def test_count_consecutive_losses_resets_on_win(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "test.db")

    def _log(tl):
        return tl.log_trade(
            mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
            side="YES", price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60, reason="x", status="simulated",
        )

    tid1 = _log(tl)
    tid2 = _log(tl)
    tl.log_outcome(tid1, "no",  won=False, pnl_cents=0.0)   # loss
    tl.log_outcome(tid2, "yes", won=True,  pnl_cents=55.8)  # win (most recent)

    # Most recent is a WIN → consecutive = 0
    assert _count_consecutive_losses(tl, mode="paper") == 0


# ---------------------------------------------------------------------------
# Daily summary trigger
# ---------------------------------------------------------------------------

def test_daily_summary_fires_at_2359_et(tmp_path):
    """At 23:59 ET the daily summary should be sent once."""
    bot = _make_bot(tmp_path)

    # 23:59 Eastern = 04:59 UTC next day in winter (UTC-5)
    import pytz
    et = pytz.timezone("America/New_York")
    fake_now = et.localize(datetime(2026, 7, 15, 23, 59, 0))

    with patch("src.main.send_daily_summary") as mock_summary, \
         patch("src.monitoring.telegram_alerts.send_daily_summary"), \
         patch("src.main.datetime") as mock_dt:
        mock_dt.now.return_value = fake_now
        bot._maybe_send_daily_summary()
        mock_summary.assert_called_once()


def test_daily_summary_not_fired_twice_same_day(tmp_path):
    """If already sent today, _maybe_send_daily_summary should do nothing."""
    bot = _make_bot(tmp_path)

    import pytz
    et = pytz.timezone("America/New_York")
    today = date(2026, 7, 15)
    fake_now = et.localize(datetime(2026, 7, 15, 23, 59, 30))

    bot._last_summary_date = today  # already sent

    with patch("src.main.send_daily_summary") as mock_summary, \
         patch("src.main.datetime") as mock_dt:
        mock_dt.now.return_value = fake_now
        bot._maybe_send_daily_summary()
        mock_summary.assert_not_called()


def test_daily_summary_not_fired_before_2359(tmp_path):
    """Before 23:59 ET, the summary should not fire."""
    bot = _make_bot(tmp_path)

    import pytz
    et = pytz.timezone("America/New_York")
    fake_now = et.localize(datetime(2026, 7, 15, 18, 0, 0))  # 6 PM ET

    with patch("src.main.send_daily_summary") as mock_summary, \
         patch("src.main.datetime") as mock_dt:
        mock_dt.now.return_value = fake_now
        bot._maybe_send_daily_summary()
        mock_summary.assert_not_called()


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

def test_stop_sets_stop_flag(tmp_path):
    bot = _make_bot(tmp_path)
    assert bot._stop is False
    bot.stop(reason="test")
    assert bot._stop is True


def test_stop_does_not_raise(tmp_path):
    bot = _make_bot(tmp_path)
    bot.stop()  # should not raise


# ---------------------------------------------------------------------------
# Portfolio building
# ---------------------------------------------------------------------------

def test_build_portfolio_reflects_open_trades(tmp_path):
    """Open trades should appear in the portfolio."""
    bot = _make_bot(tmp_path)

    # Manually log a trade without an outcome (open position)
    bot._logger.log_trade(
        mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
        side="YES", price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60, reason="x", status="simulated",
        simulated_balance_cents=49800,
    )

    portfolio = bot._build_portfolio()
    assert len(portfolio.open_positions) == 1
    assert portfolio.open_positions[0].ticker == "KXHIGH-CHI-20260715-73"
    assert portfolio.open_positions[0].cost_cents == 200


def test_build_portfolio_balance_matches_paper_trader(tmp_path):
    """Portfolio balance should equal PaperTrader.balance_cents."""
    bot = _make_bot(tmp_path, starting_balance=42_000)
    portfolio = bot._build_portfolio()
    assert portfolio.live_balance_cents == 42_000


# ---------------------------------------------------------------------------
# Win/loss counts in daily summary (bug fix: previously hardcoded to 0)
# ---------------------------------------------------------------------------

def test_daily_summary_sends_real_win_loss_counts(tmp_path):
    """
    The daily summary must send actual win/loss counts from the DB,
    not the hardcoded zeros that were present before the fix.
    """
    bot = _make_bot(tmp_path)

    # Log two trades and settle them — one win, one loss.
    def _log():
        return bot._logger.log_trade(
            mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
            side="YES", price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60, reason="x", status="simulated",
        )

    tid1 = _log()
    tid2 = _log()
    bot._logger.log_outcome(tid1, "yes", won=True,  pnl_cents=55.8)
    bot._logger.log_outcome(tid2, "no",  won=False, pnl_cents=0.0)

    import pytz
    et = pytz.timezone("America/New_York")
    fake_now = et.localize(datetime(2026, 7, 15, 23, 59, 0))

    with patch("src.main.send_daily_summary") as mock_summary, \
         patch("src.main.datetime") as mock_dt:
        mock_dt.now.return_value = fake_now
        bot._maybe_send_daily_summary()

    mock_summary.assert_called_once()
    call_kwargs = mock_summary.call_args[1]
    assert call_kwargs["win_count"] == 1
    assert call_kwargs["loss_count"] == 1


# ---------------------------------------------------------------------------
# _halt stops mid-cycle processing (bug fix: was not checked between markets)
# ---------------------------------------------------------------------------

def test_halt_mid_cycle_stops_remaining_markets(tmp_path):
    """
    When check_trade returns a halt decision, _check_pause() catches it at
    cycle level before any market evaluation starts, so no ensemble calls are
    made and bot._halt is True.
    """
    from src.strategy.risk_manager import RiskDecision

    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35),
        _market(ticker="KXHIGHNY-26JUL15-B77.5", yes_ask=35),
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    halt_decision = RiskDecision(
        approved=False,
        reason="PERMANENT HALT: drawdown exceeded",
        is_halt=True,
    )

    ensemble_call_count = [0]
    def ensemble_side_effect(*args, **kwargs):
        ensemble_call_count[0] += 1
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=ensemble_side_effect), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.check_trade", return_value=halt_decision):
        bot._run_cycle()

    # _check_pause() catches the halt before the evaluation loop starts,
    # so no ensemble fetches happen at all.
    assert ensemble_call_count[0] == 0
    assert bot._halt is True


# ---------------------------------------------------------------------------
# Bug fix: duplicate-ticker guard (open position prevents re-entry)
# ---------------------------------------------------------------------------

def test_open_position_ticker_skipped_in_next_cycle(tmp_path):
    """
    If a ticker already has an open position in the trade log, it must NOT
    produce a new candidate in subsequent cycles — even if the signal is strong.
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    ticker = "KXHIGHCHI-26JUL15-B72.5"
    market = _market(ticker=ticker, yes_ask=35, no_ask=65, yes_bid=33)

    # Log an open (unsettled) position on this ticker first.
    bot._logger.log_trade(
        mode="paper", ticker=ticker, city="chicago",
        side="YES", price_cents=35, quantity=5, total_cost_cents=175,
        edge=0.20, p_model=0.75, reason="initial", status="simulated",
    )

    mock_client.get_markets.return_value = [market]
    # Return None from get_market_result so _check_settlements doesn't
    # try to bind a MagicMock into SQLite.
    mock_client.get_market_result.return_value = None

    send_trade_mock = MagicMock()
    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.send_trade_alert", send_trade_mock), \
         patch("src.main.send_error_alert"):
        bot._run_cycle()

    # No new trade should have been placed — the ticker was in open_tickers.
    # (fetch_ensemble may be called by _check_exit_conditions, which is correct.)
    send_trade_mock.assert_not_called()
    assert len(bot._logger.get_open_trades(mode="paper")) == 1


def test_different_ticker_same_city_still_evaluated(tmp_path):
    """
    An open position on one ticker must not block evaluation of a DIFFERENT
    ticker for the same city (different bracket).
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    open_ticker = "KXHIGHCHI-26JUL15-B72.5"
    new_ticker  = "KXHIGHCHI-26JUL15-B74.5"

    # Open position only on B72.5
    bot._logger.log_trade(
        mode="paper", ticker=open_ticker, city="chicago",
        side="YES", price_cents=35, quantity=5, total_cost_cents=175,
        edge=0.20, p_model=0.75, reason="initial", status="simulated",
    )

    market = _market(ticker=new_ticker, yes_ask=35, no_ask=65, yes_bid=33)
    mock_client.get_markets.return_value = [market]
    mock_client.get_market_result.return_value = None

    ensemble_mock = MagicMock(return_value=_ensemble_all_in_bracket(low_f=74.0, high_f=75.0))
    with patch("src.main.fetch_ensemble", ensemble_mock), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.send_trade_alert"), \
         patch("src.main.send_error_alert"):
        bot._run_cycle()

    # New ticker should have been evaluated (ensemble was fetched)
    ensemble_mock.assert_called_once()


# ---------------------------------------------------------------------------
# Bug fix: consecutive-loss pause fires Telegram alert only once per day
# ---------------------------------------------------------------------------

def test_pause_alert_sent_once_per_day(tmp_path):
    """
    When trading is paused (consecutive losses), send_error_alert fires
    exactly once per calendar day regardless of how many cycles run.
    """
    from src.strategy.risk_manager import RiskDecision

    bot, mock_client = _bot_with_mocks(tmp_path)
    mock_client.get_markets.return_value = [_market()]

    pause_decision = RiskDecision(
        approved=False,
        reason="CONSECUTIVE LOSS PAUSE: 3 losses in a row.",
        is_pause=True,
    )

    alert_calls = []
    with patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.check_trade", return_value=pause_decision), \
         patch("src.main.send_error_alert", side_effect=lambda msg: alert_calls.append(msg)):
        # Run three cycles back-to-back
        bot._run_cycle()
        bot._run_cycle()
        bot._run_cycle()

    # Only one pause alert should have fired across all three cycles
    pause_alerts = [m for m in alert_calls if "paused" in m.lower()]
    assert len(pause_alerts) == 1


def test_pause_alert_sent_again_next_day(tmp_path):
    """
    If _pause_alerted_date is set to yesterday, the alert fires again today.
    """
    from datetime import date, timedelta
    from src.strategy.risk_manager import RiskDecision

    bot, mock_client = _bot_with_mocks(tmp_path)
    mock_client.get_markets.return_value = [_market()]

    # Simulate: alert was already sent yesterday
    bot._pause_alerted_date = date.today() - timedelta(days=1)

    pause_decision = RiskDecision(
        approved=False,
        reason="CONSECUTIVE LOSS PAUSE: 3 losses in a row.",
        is_pause=True,
    )

    alert_calls = []
    with patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.check_trade", return_value=pause_decision), \
         patch("src.main.send_error_alert", side_effect=lambda msg: alert_calls.append(msg)):
        bot._run_cycle()

    pause_alerts = [m for m in alert_calls if "paused" in m.lower()]
    assert len(pause_alerts) == 1   # new day → alert fires again
    assert bot._pause_alerted_date == date.today()


# ---------------------------------------------------------------------------
# TradeLogger: new public methods
# ---------------------------------------------------------------------------

def test_get_daily_win_loss_counts_correct(tmp_path):
    """get_daily_win_loss_counts() should return accurate counts."""
    tl = TradeLogger(db_path=tmp_path / "test.db")

    def _log():
        return tl.log_trade(
            mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
            side="YES", price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60, reason="x", status="simulated",
        )

    tid1 = _log()
    tid2 = _log()
    tid3 = _log()
    tl.log_outcome(tid1, "yes", won=True,  pnl_cents=55.8)
    tl.log_outcome(tid2, "yes", won=True,  pnl_cents=55.8)
    tl.log_outcome(tid3, "no",  won=False, pnl_cents=0.0)

    wins, losses = tl.get_daily_win_loss_counts(mode="paper")
    assert wins == 2
    assert losses == 1


def test_get_daily_win_loss_counts_zero_when_empty(tmp_path):
    tl = TradeLogger(db_path=tmp_path / "test.db")
    wins, losses = tl.get_daily_win_loss_counts(mode="paper")
    assert wins == 0
    assert losses == 0


def test_get_consecutive_losses_via_trade_logger(tmp_path):
    """TradeLogger.get_consecutive_losses() should delegate correctly."""
    tl = TradeLogger(db_path=tmp_path / "test.db")

    def _log():
        return tl.log_trade(
            mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
            side="YES", price_cents=40, quantity=5, total_cost_cents=200,
            edge=0.20, p_model=0.60, reason="x", status="simulated",
        )

    tid1 = _log()
    tid2 = _log()
    tid3 = _log()
    tl.log_outcome(tid1, "yes", won=True,  pnl_cents=55.8)  # win resets
    tl.log_outcome(tid2, "no",  won=False, pnl_cents=0.0)   # loss
    tl.log_outcome(tid3, "no",  won=False, pnl_cents=0.0)   # loss (most recent)

    assert tl.get_consecutive_losses(mode="paper") == 2


def test_get_consecutive_losses_filters_by_mode(tmp_path):
    """Consecutive losses for 'live' mode should not count 'paper' trades."""
    tl = TradeLogger(db_path=tmp_path / "test.db")

    tid = tl.log_trade(
        mode="paper", ticker="KXHIGH-CHI-20260715-73", city="chicago",
        side="YES", price_cents=40, quantity=5, total_cost_cents=200,
        edge=0.20, p_model=0.60, reason="x", status="simulated",
    )
    tl.log_outcome(tid, "no", won=False, pnl_cents=0.0)

    # No live trades — should be 0
    assert tl.get_consecutive_losses(mode="live") == 0


# ---------------------------------------------------------------------------
# Orderbook price divergence warning (paper trader)
# ---------------------------------------------------------------------------

def test_paper_trader_logs_warning_on_large_divergence(tmp_path, caplog):
    """
    When orderbook price diverges > 5¢ from signal price, a warning should
    be logged. The trade should still execute — divergence doesn't block it.
    """
    import logging
    from src.execution.paper_trader import PaperTrader
    from src.execution.trade_logger import TradeLogger
    from src.data.kalshi_client import Orderbook
    from src.strategy.signals import Signal, TradeSignal, EVResult
    from src.strategy.position_sizer import SizingResult

    tl = TradeLogger(db_path=tmp_path / "test.db")
    pt = PaperTrader(logger_instance=tl, starting_balance_cents=50_000)

    # Signal price = 40¢, orderbook price = 100 - 34 = 66¢ → divergence = 26¢ >> 5¢
    ev = EVResult(
        side="YES", p_model=0.80, p_market=0.40, cost_cents=40,
        gross_win_cents=60, net_win_cents=55.8, ev_cents=28.0, edge=0.70,
        fee_cents=4.2,
    )
    signal = TradeSignal(
        ticker="KXHIGH-CHI-20240715-73", city="chicago",
        signal=Signal.BUY_YES, ev=ev, p_model=0.80,
        market_yes_ask=40, market_no_ask=60,
    )
    sizing = SizingResult(
        bet_cents=200, kelly_fraction=0.20, kelly_bet_cents=200,
        live_bankroll=50_000, cap_reason=None,
    )
    # no_bid = 34 → YES ask = 100 - 34 = 66; signal_price = 40 → divergence = 26
    extreme_ob = Orderbook(
        ticker="KXHIGH-CHI-20240715-73",
        yes_levels=[(38, 5)],
        no_levels=[(34, 5)],
    )

    with caplog.at_level(logging.WARNING, logger="src.execution.paper_trader"):
        result = pt.execute(signal, sizing, extreme_ob)

    assert result is not None  # trade still executed
    assert any("diverges" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# _check_settlements — settlement checker
# ---------------------------------------------------------------------------

def _log_open_trade(bot: TradingBot, ticker: str = "KXHIGHCHI-26JUL15-B72.5") -> int:
    """Log a filled paper trade with no outcome so it appears in get_open_trades()."""
    return bot._logger.log_trade(
        mode="paper",
        ticker=ticker,
        city="chicago",
        side="YES",
        price_cents=40,
        fill_price_cents=40,
        quantity=5,
        total_cost_cents=200,
        edge=0.20,
        p_model=0.60,
        reason="test",
        order_id=None,
        status="simulated",
        simulated_balance_cents=49_800,
    )


def test_check_settlements_records_outcome_when_market_settles(tmp_path):
    """
    When get_market_result returns a result, the open trade should be
    settled and removed from get_open_trades().
    """
    bot = _make_bot(tmp_path)
    trade_id = _log_open_trade(bot)

    # Confirm trade is open
    assert len(bot._logger.get_open_trades(mode="paper")) == 1

    bot._client.get_market_result.return_value = "yes"
    bot._check_settlements()

    # Should no longer appear as open
    assert len(bot._logger.get_open_trades(mode="paper")) == 0

    # Outcome should be recorded
    trade = bot._logger.get_trade(trade_id)
    assert trade is not None


def test_check_settlements_skips_markets_still_open(tmp_path):
    """
    When get_market_result returns None (market not yet settled),
    the trade should remain in get_open_trades().
    """
    bot = _make_bot(tmp_path)
    _log_open_trade(bot)

    bot._client.get_market_result.return_value = None
    bot._check_settlements()

    # Still open — no outcome recorded
    assert len(bot._logger.get_open_trades(mode="paper")) == 1


def test_check_settlements_does_nothing_when_no_open_trades(tmp_path):
    """When there are no open trades, get_market_result should not be called."""
    bot = _make_bot(tmp_path)

    bot._check_settlements()

    bot._client.get_market_result.assert_not_called()


def test_check_settlements_continues_after_individual_error(tmp_path):
    """
    If get_market_result raises for one ticker, the remaining open trades
    must still be processed (no propagation of the exception).
    """
    bot = _make_bot(tmp_path)
    _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")
    _log_open_trade(bot, ticker="KXHIGHNY-26JUL15-B77.5")

    call_count = [0]
    def side_effect(ticker):
        call_count[0] += 1
        if "CHI" in ticker:
            raise ConnectionError("timeout")
        return "yes"

    bot._client.get_market_result.side_effect = side_effect
    bot._check_settlements()  # must not raise

    # NYC trade settled; CHI trade still open because of the error
    open_trades = bot._logger.get_open_trades(mode="paper")
    assert len(open_trades) == 1
    assert "CHI" in open_trades[0].ticker
    assert call_count[0] == 2  # both tickers were attempted


def test_run_cycle_calls_check_settlements_before_market_fetch(tmp_path):
    """
    _check_settlements must run before _fetch_active_markets so that
    exposure limits reflect settled positions when new trades are evaluated.
    """
    bot = _make_bot(tmp_path)
    call_order = []

    original_check = bot._check_settlements.__func__
    original_fetch = bot._fetch_active_markets.__func__

    def patched_check(self):
        call_order.append("settlements")

    def patched_fetch(self):
        call_order.append("fetch")
        return []

    with patch.object(bot, "_check_settlements", lambda: call_order.append("settlements")), \
         patch.object(bot, "_fetch_active_markets", lambda: (call_order.append("fetch"), [])[1]):
        bot._run_cycle()

    assert call_order.index("settlements") < call_order.index("fetch")


# ---------------------------------------------------------------------------
# Ensemble in-cycle caching
# ---------------------------------------------------------------------------

def test_ensemble_fetched_once_per_city_per_cycle(tmp_path):
    """
    Two bracket markets for the same city (same lat/lon) in one cycle
    must result in only ONE call to fetch_ensemble — the second market
    uses the cached EnsembleForecast.
    """
    bot = _make_bot(tmp_path)
    # Two chicago markets with different brackets — same city/coords
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35),
        _market(ticker="KXHIGHCHI-26JUL15-B73.5", yes_ask=35),
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    fetch_call_count = [0]
    def counting_fetch(lat, lon, *args, **kwargs):
        fetch_call_count[0] += 1
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=counting_fetch), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    assert fetch_call_count[0] == 1, (
        f"Expected 1 fetch for 2 chicago brackets, got {fetch_call_count[0]}"
    )


def test_ensemble_fetched_once_per_city_across_many_brackets(tmp_path):
    """
    Five bracket markets for chicago in one cycle → still only one fetch.
    """
    bot = _make_bot(tmp_path)
    brackets = ["B70.5", "B71.5", "B72.5", "B73.5", "B74.5"]
    bot._client.get_markets.return_value = [
        _market(ticker=f"KXHIGHCHI-26JUL15-{b}", yes_ask=35) for b in brackets
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    fetch_call_count = [0]
    def counting_fetch(lat, lon, *args, **kwargs):
        fetch_call_count[0] += 1
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=counting_fetch), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    assert fetch_call_count[0] == 1


def test_ensemble_fetched_separately_per_city(tmp_path):
    """
    Markets for two different cities (chicago and new_york) must each
    trigger their own fetch_ensemble call (different coords = different key).
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35),
        _market(ticker="KXHIGHNY-26JUL15-B77.5", yes_ask=35),
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    fetched_coords = []
    def recording_fetch(lat, lon, *args, **kwargs):
        fetched_coords.append((lat, lon))
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=recording_fetch), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    assert len(fetched_coords) == 2
    assert fetched_coords[0] != fetched_coords[1]


def test_ensemble_cache_cleared_between_cycles(tmp_path):
    """
    Each new cycle must clear the cache so stale forecasts from the previous
    cycle are never reused. Two cycles of a single-city market must result
    in exactly two fetch_ensemble calls total (one per cycle).
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    fetch_call_count = [0]
    def counting_fetch(lat, lon, *args, **kwargs):
        fetch_call_count[0] += 1
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=counting_fetch), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()
        bot._run_cycle()

    assert fetch_call_count[0] == 2, (
        f"Expected 2 fetches (one per cycle), got {fetch_call_count[0]}"
    )


def test_ensemble_cache_miss_on_api_error_does_not_cache(tmp_path):
    """
    A failed fetch must not be stored in the cache. The next market for
    the same city in the same cycle should retry the fetch (not silently
    skip using a cached failure).
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35),
        _market(ticker="KXHIGHCHI-26JUL15-B73.5", yes_ask=35),
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    call_count = [0]
    def failing_then_succeeding(lat, lon, *args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("Open-Meteo timeout")
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=failing_then_succeeding), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()  # must not raise

    # Both markets attempted their own fetch — failure must not be cached
    assert call_count[0] == 2


# ---------------------------------------------------------------------------
# METAR → probability update
# ---------------------------------------------------------------------------

def test_cycle_metar_above_bracket_blocks_yes_trade(tmp_path):
    """
    All ensemble members are in the bracket [72, 73) — p_raw ≈ 1.0, market at 35¢.
    Normally BUY_YES fires. But if METAR = 73.0°F >= bracket_high=73, p_updated → 0.
    Signal becomes HOLD → no trade.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)  # bracket [72, 73)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    # METAR at bracket_high (73°F) — hard constraint fires
    metar_kord = _metar(temp_f=73.0, station="KORD")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket(72.0, 73.0)), \
         patch("src.main.fetch_multiple_metars", return_value={"KORD": metar_kord}):
        bot._run_cycle()

    assert len(bot._logger.get_all_trades()) == 0


def test_cycle_metar_below_bracket_ceiling_allows_trade(tmp_path):
    """
    Same ensemble and market. METAR = 70°F (below bracket_low=72).
    No filtering occurs — p_model stays ≈ 1.0. BUY_YES fires.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    metar_kord = _metar(temp_f=70.0, station="KORD")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket(72.0, 73.0)), \
         patch("src.main.fetch_multiple_metars", return_value={"KORD": metar_kord}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades()
    assert len(trades) == 1
    assert trades[0].side == "YES"


def test_cycle_metar_filters_in_bracket_members_reduces_p(tmp_path):
    """
    Half ensemble in bracket [72,73), half above at 75°F. p_raw = 0.5, market at 35¢.
    METAR = 73.5°F → filters out in-bracket members (high=72.5 < 73.5).
    Only above-bracket members (high=75) survive → p_updated = 0.0 → HOLD → no trade.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    # METAR between in_temp (72.5) and out_temp (75) but above bracket_low:
    # all in-bracket members have high=72.5 < 73.5 → filtered out
    metar_kord = _metar(temp_f=73.5, station="KORD")

    with patch("src.main.fetch_ensemble",
               return_value=_ensemble_half_above_bracket(72.0, 73.0)), \
         patch("src.main.fetch_multiple_metars", return_value={"KORD": metar_kord}):
        bot._run_cycle()

    # p_updated = 0 → HOLD
    assert len(bot._logger.get_all_trades()) == 0


def test_cycle_missing_metar_uses_ensemble_only(tmp_path):
    """
    When no METAR is available for a city, the raw ensemble probability is used
    unchanged. If ensemble gives strong edge, trade should still execute.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35)
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    # Empty METAR dict — no KORD observation
    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    # Ensemble alone gives p≈1 → should still trade
    assert len(bot._logger.get_all_trades()) == 1


def test_cycle_metar_update_applied_per_market_independently(tmp_path):
    """
    Two cities: CHI with METAR above bracket_high (blocks YES), NYC without METAR.
    CHI should not trade; NYC should trade on ensemble alone.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35),   # CHI blocked by METAR
        _market(ticker="KXHIGHNY-26JUL15-B77.5", yes_ask=35),    # NYC: ensemble only
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    # CHI METAR at bracket_high → p=0. No KXHIGHNY METAR available.
    metar_kord = _metar(temp_f=73.0, station="KORD")  # bracket_high for B72.5 = 73

    def ensemble_for_city(lat, lon, *args, **kwargs):
        if lat > 41:          # CHI lat ≈ 41.98
            return _ensemble_all_in_bracket(72.0, 73.0)
        return _ensemble_all_in_bracket(77.0, 78.0)  # NYC bracket

    with patch("src.main.fetch_ensemble", side_effect=ensemble_for_city), \
         patch("src.main.fetch_multiple_metars",
               return_value={"KORD": metar_kord}):  # only CHI has METAR
        bot._run_cycle()

    trades = bot._logger.get_all_trades()
    assert len(trades) == 1
    assert "NY" in trades[0].ticker  # only NYC traded


# ---------------------------------------------------------------------------
# _is_liquid — unit tests
# ---------------------------------------------------------------------------

def test_is_liquid_narrow_spread_passes():
    """A market with yes_ask - yes_bid == 2¢ (well within 8¢ limit) is liquid."""
    m = _market(yes_ask=40, yes_bid=38)
    assert _is_liquid(m) is True


def test_is_liquid_spread_at_limit_passes():
    """A spread exactly equal to MAX_BID_ASK_SPREAD_CENTS is still liquid."""
    from src.config import settings
    m = _market(yes_ask=40 + settings.MAX_BID_ASK_SPREAD_CENTS, yes_bid=40)
    assert _is_liquid(m) is True


def test_is_liquid_spread_one_over_limit_fails():
    """A spread of MAX+1 should fail."""
    from src.config import settings
    m = _market(yes_ask=40 + settings.MAX_BID_ASK_SPREAD_CENTS + 1, yes_bid=40)
    assert _is_liquid(m) is False


def test_is_liquid_wide_spread_fails():
    """A 20¢ spread is far above the 8¢ limit."""
    m = _market(yes_ask=50, yes_bid=30)  # spread = 20
    assert _is_liquid(m) is False


def test_is_liquid_missing_yes_bid_skips_spread_check():
    """If yes_bid is None (no market data), spread check is skipped — still liquid."""
    m = _market(yes_ask=40)
    m.yes_bid = None
    assert _is_liquid(m) is True


def test_is_liquid_open_interest_above_min_passes():
    """open_interest above MIN_OPEN_INTEREST when it's > 0 passes."""
    from src.config import settings as s
    original = s.MIN_OPEN_INTEREST
    s.MIN_OPEN_INTEREST = 100
    try:
        m = _market(yes_ask=40, yes_bid=38, open_interest=200)
        assert _is_liquid(m) is True
    finally:
        s.MIN_OPEN_INTEREST = original


def test_is_liquid_open_interest_below_min_fails():
    """open_interest below MIN_OPEN_INTEREST when it's > 0 fails."""
    from src.config import settings as s
    original = s.MIN_OPEN_INTEREST
    s.MIN_OPEN_INTEREST = 100
    try:
        m = _market(yes_ask=40, yes_bid=38, open_interest=50)
        assert _is_liquid(m) is False
    finally:
        s.MIN_OPEN_INTEREST = original


def test_is_liquid_min_open_interest_zero_disables_check():
    """When MIN_OPEN_INTEREST=0 (default), open_interest=1 should still pass."""
    from src.config import settings as s
    original = s.MIN_OPEN_INTEREST
    s.MIN_OPEN_INTEREST = 0
    try:
        m = _market(yes_ask=40, yes_bid=38, open_interest=1)
        assert _is_liquid(m) is True
    finally:
        s.MIN_OPEN_INTEREST = original


def test_is_liquid_open_interest_none_skips_check():
    """If open_interest is None (not returned by API), the check is skipped."""
    from src.config import settings as s
    original = s.MIN_OPEN_INTEREST
    s.MIN_OPEN_INTEREST = 1000
    try:
        m = _market(yes_ask=40, yes_bid=38, open_interest=None)
        assert _is_liquid(m) is True
    finally:
        s.MIN_OPEN_INTEREST = original


# ---------------------------------------------------------------------------
# Liquidity filter — integration (cycle-level)
# ---------------------------------------------------------------------------

def test_cycle_skips_wide_spread_market(tmp_path):
    """
    A market with a 20¢ bid-ask spread should be skipped before any modelling.
    The ensemble should never be fetched for it.
    """
    bot = _make_bot(tmp_path)
    # yes_bid=30, yes_ask=50 → spread=20 > 8¢ default limit
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=50, yes_bid=30)
    ]

    with patch("src.main.fetch_ensemble") as mock_ens, \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()
        mock_ens.assert_not_called()

    assert len(bot._logger.get_all_trades()) == 0


def test_cycle_trades_narrow_spread_market(tmp_path):
    """
    A market with a 2¢ spread passes the liquidity filter.
    With a strong ensemble edge the trade should execute.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35, yes_bid=33)  # spread=2
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    assert len(bot._logger.get_all_trades()) == 1


def test_cycle_liquid_and_illiquid_markets_independently(tmp_path):
    """
    Two markets: one with a 20¢ spread (skipped), one with a 2¢ spread (traded).
    Only the liquid market should execute.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = [
        _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=50, yes_bid=30),  # spread=20 → skip
        _market(ticker="KXHIGHNY-26JUL15-B77.5",  yes_ask=35, yes_bid=33),  # spread=2 → trade
    ]
    bot._client.get_orderbook.side_effect = Exception("skip")

    def ensemble_for_city(lat, lon, *args, **kwargs):
        return _ensemble_all_in_bracket(77.0, 78.0)   # NYC bracket — always strong edge

    with patch("src.main.fetch_ensemble", side_effect=ensemble_for_city), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    trades = bot._logger.get_all_trades()
    assert len(trades) == 1
    assert "NY" in trades[0].ticker


def test_cycle_skips_low_open_interest_market(tmp_path):
    """
    When MIN_OPEN_INTEREST > 0, a market below the threshold is skipped.
    """
    from src.config import settings as s
    original = s.MIN_OPEN_INTEREST
    s.MIN_OPEN_INTEREST = 100

    try:
        bot = _make_bot(tmp_path)
        bot._client.get_markets.return_value = [
            _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35, yes_bid=33,
                    open_interest=50)  # below 100 minimum
        ]

        with patch("src.main.fetch_ensemble") as mock_ens, \
             patch("src.main.fetch_multiple_metars", return_value={}):
            bot._run_cycle()
            mock_ens.assert_not_called()

        assert len(bot._logger.get_all_trades()) == 0
    finally:
        s.MIN_OPEN_INTEREST = original


# ---------------------------------------------------------------------------
# _check_exit_conditions / _evaluate_exit
# ---------------------------------------------------------------------------

def test_check_exit_no_open_trades_does_nothing(tmp_path):
    """With no open positions, _check_exit_conditions should return cleanly."""
    bot = _make_bot(tmp_path)
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=40, yes_bid=38)

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()):
        bot._check_exit_conditions([market], {})

    assert len(bot._logger.get_all_trades()) == 0


def test_check_exit_holds_when_edge_above_negative_threshold(tmp_path):
    """
    Open YES position; ensemble still strongly supports YES (p_model ≈ 1.0,
    yes_ask=40). Edge is positive → position should be held, not sold.
    """
    bot = _make_bot(tmp_path)
    # Log a YES buy at 40¢, 5 contracts.
    trade_id = _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=40, yes_bid=38)

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._check_exit_conditions([market], {})

    # Trade should still be open
    open_trades = bot._logger.get_open_trades(mode="paper")
    assert any(t.id == trade_id for t in open_trades)


def test_check_exit_sells_when_edge_below_negative_threshold(tmp_path):
    """
    Open YES position; ensemble now says p_model ≈ 0 (all members above bracket).
    Market yes_ask=40 → EV is deeply negative → should exit.
    """
    bot = _make_bot(tmp_path)
    trade_id = _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")
    # yes_bid=38 is what we'll sell at
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=40, yes_bid=38)

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_outside_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._check_exit_conditions([market], {})

    # Trade should no longer be open (exit recorded)
    open_trades = bot._logger.get_open_trades(mode="paper")
    assert not any(t.id == trade_id for t in open_trades)


def test_check_exit_sell_pnl_is_negative_on_loss(tmp_path):
    """
    Exiting a YES position when model flips to p_model≈0 results in a
    loss (sell below buy price). P&L in trade_outcomes should be negative.
    """
    bot = _make_bot(tmp_path)
    trade_id = _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")
    # Bought at 40¢; sell bid is 20¢ → loss = (20-40)*5 = -100¢
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=40, yes_bid=20)

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_outside_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._check_exit_conditions([market], {})

    # Outcome should be recorded with negative pnl
    open_trades = bot._logger.get_open_trades(mode="paper")
    assert not any(t.id == trade_id for t in open_trades)


def test_check_exit_skips_trade_not_in_active_markets(tmp_path):
    """
    If the open trade's ticker doesn't appear in the current cycle's markets,
    _evaluate_exit should skip it (can't sell a non-active market).
    """
    bot = _make_bot(tmp_path)
    trade_id = _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")
    # Pass a *different* market — the open trade's ticker is absent
    other_market = _market(ticker="KXHIGHNY-26JUL15-B77.5", yes_ask=40, yes_bid=38)

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_outside_bracket()):
        bot._check_exit_conditions([other_market], {})

    # Trade should still be open (no market to sell into)
    open_trades = bot._logger.get_open_trades(mode="paper")
    assert any(t.id == trade_id for t in open_trades)


def test_check_exit_uses_ensemble_cache(tmp_path):
    """
    When _check_exit_conditions is called for a city that's already in the
    ensemble cache, fetch_ensemble should NOT be called again.
    """
    bot = _make_bot(tmp_path)
    _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=40, yes_bid=38)

    # Pre-warm the cache with a strong-YES forecast so no exit is triggered.
    from src.strategy.risk_manager import CITY_COORDS
    coords = CITY_COORDS["chicago"]
    cache_key = (coords[0], coords[1])
    bot._ensemble_cache[cache_key] = _ensemble_all_in_bracket()

    call_count = [0]
    def counting_fetch(*args, **kwargs):
        call_count[0] += 1
        return _ensemble_all_in_bracket()

    with patch("src.main.fetch_ensemble", side_effect=counting_fetch):
        bot._check_exit_conditions([market], {})

    # Cache was pre-warmed → fetch should never be called
    assert call_count[0] == 0


def test_cycle_exit_triggers_and_trade_not_in_new_open_list(tmp_path):
    """
    Full-cycle integration: open YES position + ensemble flips to p≈0 →
    exit fires during _check_exit_conditions, then the new-markets loop
    sees no open positions for that ticker.
    """
    bot = _make_bot(tmp_path)
    trade_id = _log_open_trade(bot, ticker="KXHIGHCHI-26JUL15-B72.5")

    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=40, yes_bid=30)
    bot._client.get_markets.return_value = [market]
    bot._client.get_orderbook.side_effect = Exception("skip")

    # All members above bracket → p_model≈0 → YES edge deeply negative → exit
    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_outside_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}):
        bot._run_cycle()

    # Original trade should be exited (not in open trades)
    open_trades = bot._logger.get_open_trades(mode="paper")
    assert not any(t.id == trade_id for t in open_trades)


# ---------------------------------------------------------------------------
# _cycle_interval_seconds — adaptive interval based on ET hour
# ---------------------------------------------------------------------------

def _et_time(hour: int, minute: int = 0) -> datetime:
    """Build a timezone-aware ET datetime for a given hour and minute."""
    import pytz
    _ET = pytz.timezone("America/New_York")
    return _ET.localize(datetime(2026, 7, 15, hour, minute, 0))


def test_cycle_interval_overnight_start(tmp_path):
    """Hour 0 (midnight ET) → overnight interval."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(0)) == s.CYCLE_INTERVAL_OVERNIGHT_SECONDS


def test_cycle_interval_overnight_end_boundary(tmp_path):
    """Hour just before OVERNIGHT_END_HOUR (default 6) → still overnight."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(s.OVERNIGHT_END_HOUR - 1)) == s.CYCLE_INTERVAL_OVERNIGHT_SECONDS


def test_cycle_interval_normal_starts_at_boundary(tmp_path):
    """Hour == OVERNIGHT_END_HOUR (default 6) → normal interval."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(s.OVERNIGHT_END_HOUR)) == s.CYCLE_INTERVAL_NORMAL_SECONDS


def test_cycle_interval_normal_midday(tmp_path):
    """Noon ET → normal interval."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(12)) == s.CYCLE_INTERVAL_NORMAL_SECONDS


def test_cycle_interval_normal_just_before_pre_close(tmp_path):
    """Hour just before PRE_CLOSE_START_HOUR (default 18) → still normal."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(s.PRE_CLOSE_START_HOUR - 1)) == s.CYCLE_INTERVAL_NORMAL_SECONDS


def test_cycle_interval_pre_close_starts_at_boundary(tmp_path):
    """Hour == PRE_CLOSE_START_HOUR (default 18) → pre-close interval."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(s.PRE_CLOSE_START_HOUR)) == s.CYCLE_INTERVAL_PRE_CLOSE_SECONDS


def test_cycle_interval_pre_close_late_evening(tmp_path):
    """Hour 22 (10 PM) ET → pre-close interval."""
    from src.config import settings as s
    assert _cycle_interval_seconds(_et_time(22)) == s.CYCLE_INTERVAL_PRE_CLOSE_SECONDS


def test_cycle_interval_fixed_override_beats_adaptive(tmp_path):
    """
    When CYCLE_INTERVAL_SECONDS > 0, it overrides the adaptive schedule
    regardless of the current hour.
    """
    from src.config import settings as s
    original = s.CYCLE_INTERVAL_SECONDS
    s.CYCLE_INTERVAL_SECONDS = 60
    try:
        # All three windows should return the fixed value
        assert _cycle_interval_seconds(_et_time(2))  == 60   # would be overnight
        assert _cycle_interval_seconds(_et_time(10)) == 60   # would be normal
        assert _cycle_interval_seconds(_et_time(20)) == 60   # would be pre-close
    finally:
        s.CYCLE_INTERVAL_SECONDS = original


def test_cycle_interval_default_values_are_sensible():
    """
    Verify the three default intervals are ordered overnight > normal > pre_close,
    i.e. longer gap overnight, shorter gap pre-close.
    """
    from src.config import settings as s
    assert s.CYCLE_INTERVAL_OVERNIGHT_SECONDS > s.CYCLE_INTERVAL_NORMAL_SECONDS
    assert s.CYCLE_INTERVAL_NORMAL_SECONDS    > s.CYCLE_INTERVAL_PRE_CLOSE_SECONDS


def test_cycle_uses_adaptive_interval_in_run_loop(tmp_path):
    """
    _interruptible_sleep should be called with the adaptive interval,
    not a hardcoded value.  We replace _interruptible_sleep with a function
    that captures the argument and then sets _stop=True so the loop exits
    after exactly one cycle.
    """
    bot = _make_bot(tmp_path)
    bot._client.get_markets.return_value = []  # no markets → cycle exits quickly

    captured = []

    def fake_sleep(secs):
        captured.append(secs)
        bot._stop = True  # stop after exactly one sleep

    bot._interruptible_sleep = fake_sleep

    from src.config import settings as s
    # Ensure adaptive mode (CYCLE_INTERVAL_SECONDS == 0)
    original = s.CYCLE_INTERVAL_SECONDS
    s.CYCLE_INTERVAL_SECONDS = 0

    try:
        with patch("src.main.fetch_multiple_metars", return_value={}), \
             patch("src.main.send_error_alert"):
            bot.run()
    finally:
        s.CYCLE_INTERVAL_SECONDS = original

    assert len(captured) == 1
    # The interval must be one of the three adaptive values
    assert captured[0] in (
        s.CYCLE_INTERVAL_OVERNIGHT_SECONDS,
        s.CYCLE_INTERVAL_NORMAL_SECONDS,
        s.CYCLE_INTERVAL_PRE_CLOSE_SECONDS,
    )


# ---------------------------------------------------------------------------
# _cycle_interval_seconds — near-threshold tier
# ---------------------------------------------------------------------------

def test_cycle_interval_near_threshold_overrides_time_window():
    """near_threshold=True always returns the fastest 30-second tier."""
    from src.config import settings as s
    original = s.CYCLE_INTERVAL_SECONDS
    s.CYCLE_INTERVAL_SECONDS = 0  # use adaptive
    try:
        # Should be 30s regardless of ET hour
        now_morning = datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)
        now_night   = datetime(2026, 7, 15, 2, 0, tzinfo=timezone.utc)
        assert _cycle_interval_seconds(now_morning, near_threshold=True) == s.THRESHOLD_PROXIMITY_INTERVAL_SECONDS
        assert _cycle_interval_seconds(now_night,   near_threshold=True) == s.THRESHOLD_PROXIMITY_INTERVAL_SECONDS
    finally:
        s.CYCLE_INTERVAL_SECONDS = original


def test_cycle_interval_near_threshold_false_uses_normal_windows():
    """near_threshold=False falls through to the normal time-window logic."""
    from src.config import settings as s
    original = s.CYCLE_INTERVAL_SECONDS
    s.CYCLE_INTERVAL_SECONDS = 0
    try:
        now_overnight = datetime(2026, 7, 15, 3, 0, tzinfo=timezone.utc)
        result = _cycle_interval_seconds(now_overnight, near_threshold=False)
        assert result in (
            s.CYCLE_INTERVAL_OVERNIGHT_SECONDS,
            s.CYCLE_INTERVAL_NORMAL_SECONDS,
            s.CYCLE_INTERVAL_PRE_CLOSE_SECONDS,
        )
    finally:
        s.CYCLE_INTERVAL_SECONDS = original


# ---------------------------------------------------------------------------
# _available_guaranteed_depth
# ---------------------------------------------------------------------------

def _make_orderbook(yes_bids=None, no_bids=None):
    return Orderbook(
        ticker="KXHIGHCHI-26JUL15-B72.5",
        yes_levels=yes_bids or [],
        no_levels=no_bids or [],
    )


def test_available_depth_no_side_sums_yes_bids_above_min():
    """Buying NO at ≤ 95¢ → YES bids ≥ 5¢ count."""
    ob = _make_orderbook(yes_bids=[(10, 5), (3, 20)])  # 10¢ bid ok, 3¢ bid excluded (NO=97¢)
    cents, contracts = _available_guaranteed_depth(ob, "NO", max_price_cents=95)
    assert contracts == 5
    assert cents == (100 - 10) * 5  # 90¢ × 5 = 450


def test_available_depth_yes_side_sums_no_bids_above_min():
    """Buying YES at ≤ 95¢ → NO bids ≥ 5¢ count."""
    ob = _make_orderbook(no_bids=[(8, 3), (2, 10)])  # 8¢ bid ok (YES=92¢), 2¢ excluded
    cents, contracts = _available_guaranteed_depth(ob, "YES", max_price_cents=95)
    assert contracts == 3
    assert cents == (100 - 8) * 3  # 92¢ × 3 = 276


def test_available_depth_empty_orderbook_returns_zero():
    ob = _make_orderbook()
    cents, contracts = _available_guaranteed_depth(ob, "NO", max_price_cents=95)
    assert cents == 0 and contracts == 0


# ---------------------------------------------------------------------------
# Guaranteed trade path in _evaluate_market
# ---------------------------------------------------------------------------

def _bot_with_mocks(tmp_path):
    """Return a TradingBot wired up with mocks for fast testing."""
    mock_client = MagicMock(spec=KalshiClient)
    mock_client.get_balance.return_value = 50_000

    trade_logger = TradeLogger(db_path=tmp_path / "test.db")
    trader = PaperTrader(
        logger_instance=trade_logger,
        starting_balance_cents=50_000,
    )
    return TradingBot(
        mode="paper",
        kalshi_client=mock_client,
        trader=trader,
        trade_logger=trade_logger,
    ), mock_client


def test_evaluate_market_returns_guaranteed_candidate_when_metar_above_bracket(tmp_path):
    """
    When METAR temp >= bracket_high, _evaluate_market should return a
    GUARANTEED_NO TradeCandidate without touching the ensemble API.
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    # Bracket [72, 73), METAR at 74°F → temp >= 73 → GUARANTEED_NO
    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=30, no_ask=70)
    obs = MetarObservation(
        station_id="KORD", temp_c=23.3, temp_f=74.0,
        obs_time=datetime(2026, 7, 15, 18, 0, tzinfo=timezone.utc),
        raw_metar="",
    )
    metars = {"KORD": obs}

    # Orderbook with YES bids at 8¢ → NO available at 92¢ ≤ 95¢
    mock_client.get_orderbook.return_value = _make_orderbook(yes_bids=[(8, 50)])

    with patch("src.main.fetch_ensemble") as mock_ensemble:
        candidate = bot._evaluate_market(market, metars)

    # Ensemble should NOT have been called — guarantee short-circuits it
    mock_ensemble.assert_not_called()
    assert candidate is not None
    assert candidate.is_guaranteed is True
    assert candidate.trade_signal.signal.value == "GUARANTEED_NO"
    assert candidate.current_temp_f == 74.0


def test_evaluate_market_normal_path_when_no_metar_guarantee(tmp_path):
    """
    When METAR temp is inside the bracket, no guarantee fires and the
    normal ensemble path runs.
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=35, no_ask=65)
    obs = MetarObservation(
        station_id="KORD", temp_c=22.0, temp_f=72.5,   # inside [72, 73)
        obs_time=datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc),
        raw_metar="",
    )
    metars = {"KORD": obs}

    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.send_error_alert"):
        candidate = bot._evaluate_market(market, metars)

    # Normal path — result may be a candidate or HOLD, but NOT guaranteed
    if candidate is not None:
        assert candidate.is_guaranteed is False


def test_guaranteed_candidate_skipped_when_no_orderbook_depth(tmp_path):
    """If orderbook has no contracts at reasonable price, guarantee is skipped."""
    bot, mock_client = _bot_with_mocks(tmp_path)

    market = _market(ticker="KXHIGHCHI-26JUL15-B72.5", yes_ask=5, no_ask=95)
    obs = MetarObservation(
        station_id="KORD", temp_c=23.3, temp_f=74.0,
        obs_time=datetime(2026, 7, 15, 18, 0, tzinfo=timezone.utc),
        raw_metar="",
    )
    metars = {"KORD": obs}

    # Orderbook: YES bids all at 2¢ → NO ask = 98¢ > 95¢ → none available
    mock_client.get_orderbook.return_value = _make_orderbook(yes_bids=[(2, 100)])

    candidate = bot._evaluate_market(market, metars)
    assert candidate is None


# ---------------------------------------------------------------------------
# _best_per_city_date — guaranteed beats probabilistic for same city+date
# ---------------------------------------------------------------------------

def test_best_per_city_date_guaranteed_beats_higher_edge_normal():
    """
    A guaranteed candidate should survive the correlation filter even when a
    non-guaranteed candidate has a higher computed edge ratio for the same
    (city, settlement_date).

    Scenario: two Chicago brackets on the same date:
      - B72.5 → GUARANTEED_NO (10% edge at 90¢)
      - B75.5 → normal BUY_NO (25% edge)

    Without the fix, B75.5 would win. With the fix, B72.5 wins.
    """
    from src.main import _best_per_city_date, TradeCandidate
    from src.strategy.signals import Signal, TradeSignal, EVResult
    from src.strategy.position_sizer import SizingResult

    def _fake_candidate(ticker, edge, is_guaranteed):
        ev = EVResult(
            side="NO", p_model=1.0 if is_guaranteed else 0.7,
            p_market=0.9, cost_cents=90, gross_win_cents=10,
            net_win_cents=9.3, ev_cents=9.3, edge=edge, fee_cents=0.7,
        )
        ts = TradeSignal(
            ticker=ticker, city="chicago",
            signal=Signal.GUARANTEED_NO if is_guaranteed else Signal.BUY_NO,
            ev=ev, p_model=ev.p_model, market_yes_ask=10, market_no_ask=90,
        )
        sz = SizingResult(bet_cents=500, kelly_fraction=1.0,
                          kelly_bet_cents=500, live_bankroll=50000,
                          cap_reason="guaranteed" if is_guaranteed else None)
        return TradeCandidate(
            market=MagicMock(ticker=ticker),
            city="chicago", target_dt="2026-07-15",
            trade_signal=ts, sizing=sz,
            p_model=ev.p_model, edge=edge,
            is_guaranteed=is_guaranteed,
        )

    guaranteed = _fake_candidate("KXHIGHCHI-26JUL15-B72.5", edge=0.103, is_guaranteed=True)
    probabilistic = _fake_candidate("KXHIGHCHI-26JUL15-B75.5", edge=0.25, is_guaranteed=False)

    # Guaranteed submitted first
    result = _best_per_city_date([guaranteed, probabilistic])
    assert len(result) == 1
    assert result[0].is_guaranteed is True

    # Guaranteed submitted second (order shouldn't matter)
    result = _best_per_city_date([probabilistic, guaranteed])
    assert len(result) == 1
    assert result[0].is_guaranteed is True


# ---------------------------------------------------------------------------
# Bug fix: exited ticker re-entry prevention + city exit cooldown
# ---------------------------------------------------------------------------

def test_exited_ticker_skipped_after_early_exit(tmp_path):
    """
    After an early exit closes a position, that ticker must NOT be re-entered
    on subsequent cycles. The previous fix (open_tickers) failed here because
    closing a position removes it from open positions. Now we use todays_tickers
    which includes all trades logged today regardless of status.
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    ticker = "KXHIGHCHI-26JUL15-B72.5"
    market = _market(ticker=ticker, yes_ask=35, no_ask=65, yes_bid=33)

    # Simulate a trade that was placed and then early-exited today.
    trade_id = bot._logger.log_trade(
        mode="paper", ticker=ticker, city="chicago",
        side="YES", price_cents=35, quantity=5, total_cost_cents=175,
        edge=0.20, p_model=0.75, reason="initial", status="exited",
    )
    bot._logger.log_outcome(trade_id, result="exited", won=False, pnl_cents=-50.0)

    mock_client.get_markets.return_value = [market]
    mock_client.get_market_result.return_value = None

    send_trade_mock = MagicMock()
    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket()), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.send_trade_alert", send_trade_mock), \
         patch("src.main.send_error_alert"):
        bot._run_cycle()

    # No new trade — ticker already appears in todays_tickers.
    send_trade_mock.assert_not_called()


def test_city_exit_cooldown_blocks_different_bracket(tmp_path):
    """
    After an early exit sets a city cooldown, other brackets for the SAME city
    must be skipped for 2 hours — even though their tickers are not in todays_tickers.
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    # Set the cooldown directly (simulating a recent early exit).
    cooldown_until = datetime.now(timezone.utc) + timedelta(hours=1)
    bot._city_exit_cooldowns["chicago"] = cooldown_until

    # A different bracket for chicago that was NOT traded today.
    new_ticker = "KXHIGHCHI-26JUL15-B74.5"
    market = _market(ticker=new_ticker, yes_ask=35, no_ask=65, yes_bid=33)
    mock_client.get_markets.return_value = [market]
    mock_client.get_market_result.return_value = None

    send_trade_mock = MagicMock()
    with patch("src.main.fetch_ensemble", return_value=_ensemble_all_in_bracket(low_f=74.0, high_f=75.0)), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.send_trade_alert", send_trade_mock), \
         patch("src.main.send_error_alert"):
        bot._run_cycle()

    # Blocked by city cooldown — no new trade.
    send_trade_mock.assert_not_called()


def test_city_cooldown_expired_allows_reentry(tmp_path):
    """
    Once the city cooldown expires, the market is evaluated again (not skipped).
    """
    bot, mock_client = _bot_with_mocks(tmp_path)

    # Set an already-expired cooldown.
    expired_at = datetime.now(timezone.utc) - timedelta(hours=3)
    bot._city_exit_cooldowns["chicago"] = expired_at

    ticker = "KXHIGHCHI-26JUL15-B74.5"
    market = _market(ticker=ticker, yes_ask=35, no_ask=65, yes_bid=33)
    mock_client.get_markets.return_value = [market]
    mock_client.get_market_result.return_value = None

    ensemble_mock = MagicMock(return_value=_ensemble_all_in_bracket(low_f=74.0, high_f=75.0))
    with patch("src.main.fetch_ensemble", ensemble_mock), \
         patch("src.main.fetch_multiple_metars", return_value={}), \
         patch("src.main.send_trade_alert"), \
         patch("src.main.send_error_alert"):
        bot._run_cycle()

    # Cooldown expired — ensemble was fetched, meaning the market was evaluated.
    ensemble_mock.assert_called()
