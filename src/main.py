"""
Entry point — python -m src.main --mode paper|live

TRADING LOOP
------------
Each cycle (adaptive interval based on ET time — overnight 15 min, normal 5 min, pre-close 90 sec):

  1. Fetch all active KXHIGH markets from Kalshi.
  2. Batch-fetch METAR observations for every city in those markets.
  3. For each market:
       a. Parse ticker → city, date, bracket (low_f, high_f).
       b. Fetch ensemble forecast (GFS + ECMWF) for that city/date.
       c. Compute bracket probability from ensemble members.
       d. Generate trade signal (BUY_YES / BUY_NO / HOLD).
       e. Check risk manager — skip if any limit is breached.
       f. Size position using current balance (paper or live).
       g. Execute via PaperTrader or LiveTrader.
       h. Log result and send Telegram alert.
  4. Sleep until next cycle.

DAILY SUMMARY
-------------
At 11:59 PM ET the bot fires a daily P&L summary to Telegram once per day.
It tracks the last date a summary was sent and skips if already done today.

GRACEFUL SHUTDOWN
-----------------
SIGINT (Ctrl+C) and SIGTERM are intercepted. On shutdown:
  - Set stop flag so the main loop exits after the current sleep.
  - In live mode: attempt to cancel open orders via the Kalshi API.
  - Send a Telegram alert with the reason for shutdown.

DOUBLE-GATE GUARD
-----------------
The --mode live flag is Gate 2. Gate 1 is TRADING_MODE=live in .env.
If either gate is missing, LiveTrader construction raises ExecutionGateError
and the bot exits before the first cycle.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from datetime import date, datetime, timezone, timedelta
from typing import Optional

import pytz

from src.config import settings
from src.backtest.data_loader import parse_ticker, CITY_CODE_MAP, ALL_WEATHER_SERIES
from src.data.kalshi_client import KalshiClient, MarketInfo, Orderbook
from src.data.weather_ensemble import fetch_ensemble, EnsembleForecast
from src.data.metar_observer import fetch_multiple_metars, MetarObservation
from src.execution.paper_trader import PaperTrader, FillResult
from src.execution.live_trader import LiveTrader, ExecutionGateError
from src.execution.trade_logger import TradeLogger
from src.monitoring.telegram_alerts import (
    send_trade_alert, send_daily_summary, send_error_alert, send_guaranteed_alert,
)
from src.strategy.position_sizer import compute_bet_size, SizingResult
from src.strategy.probability import bracket_probability, metar_updated_probability
from src.strategy.risk_manager import (
    check_trade, Portfolio, Position, TradeRequest, RiskDecision, CITY_COORDS,
)
from src.strategy.signals import (
    generate_signal, Signal, TradeSignal, EVResult,
    calculate_ev, calculate_ev_no, check_metar_guarantee, MAKER_FEE_RATE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Adaptive cycle interval
# ---------------------------------------------------------------------------

def _cycle_interval_seconds(
    now_et: datetime,
    near_threshold: bool = False,
) -> int:
    """
    Return how long to sleep after this cycle, based on the current ET hour.

    Four windows (highest priority first):
      FIXED      (CYCLE_INTERVAL_SECONDS > 0) → explicit override from .env
      NEAR_THRESHOLD                           → 30s fastest tier
      OVERNIGHT  (00:00 – OVERNIGHT_END_HOUR)  → long interval
      NORMAL     (OVERNIGHT_END_HOUR – PRE_CLOSE_START_HOUR) → medium interval
      PRE_CLOSE  (PRE_CLOSE_START_HOUR – 24:00) → short interval

    near_threshold=True fires when any city METAR is within
    THRESHOLD_PROXIMITY_F degrees of an active bracket threshold AND the
    market hasn't yet repriced to ≥ 95¢. This catches the brief window
    around midnight or late evening when temperatures cross thresholds
    but the market is slow to react.

    Args:
        now_et:        Current time in Eastern Time (timezone-aware datetime).
        near_threshold: True if any market is within proximity of a threshold.

    Returns:
        Number of seconds to sleep.
    """
    # Fixed override takes priority (set in .env as CYCLE_INTERVAL_SECONDS=N).
    if settings.CYCLE_INTERVAL_SECONDS > 0:
        return settings.CYCLE_INTERVAL_SECONDS

    # Fastest tier: a city is within THRESHOLD_PROXIMITY_F°F of a bracket edge
    # and the market hasn't repriced — guaranteed trade window may be opening.
    if near_threshold:
        interval = settings.THRESHOLD_PROXIMITY_INTERVAL_SECONDS
        logger.debug(
            "_cycle_interval_seconds: near threshold → %ds fastest tier", interval,
        )
        return interval

    hour = now_et.hour

    if hour < settings.OVERNIGHT_END_HOUR:
        interval = settings.CYCLE_INTERVAL_OVERNIGHT_SECONDS
        window   = "OVERNIGHT"
    elif hour < settings.PRE_CLOSE_START_HOUR:
        interval = settings.CYCLE_INTERVAL_NORMAL_SECONDS
        window   = "NORMAL"
    else:
        interval = settings.CYCLE_INTERVAL_PRE_CLOSE_SECONDS
        window   = "PRE_CLOSE"

    logger.debug(
        "_cycle_interval_seconds: ET hour=%d window=%s → %ds",
        hour, window, interval,
    )
    return interval


# ---------------------------------------------------------------------------
# City → ICAO station mapping (for METAR fetching)
# ---------------------------------------------------------------------------

CITY_TO_ICAO: dict[str, str] = {
    "chicago":       "KORD",
    "new_york":      "KJFK",
    "los_angeles":   "KLAX",
    "miami":         "KMIA",
    "phoenix":       "KPHX",
    "denver":        "KDEN",
    "seattle":       "KSEA",
    "boston":        "KBOS",
    "atlanta":       "KATL",
    "dallas":        "KDFW",
    "houston":       "KIAH",
    "minneapolis":   "KMSP",
    "detroit":       "KDTW",
    "philadelphia":  "KPHL",
    "san_francisco": "KSFO",
    "las_vegas":     "KLAS",
    "portland":      "KPDX",
    "charlotte":     "KCLT",
    "nashville":     "KBNA",
    "kansas_city":   "KMCI",
    "salt_lake_city":"KSLC",
    "new_orleans":   "KMSY",
    "cincinnati":    "KCVG",
    "indianapolis":  "KIND",
    "st_louis":      "KSTL",
    "memphis":       "KMEM",
    "tampa":         "KTPA",
    "san_antonio":   "KSAT",
    "san_diego":     "KSAN",
    "sacramento":    "KSMF",
}

_ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# Liquidity filter
# ---------------------------------------------------------------------------

def _is_liquid(market: MarketInfo) -> bool:
    """
    Return True if the market passes minimum liquidity requirements.

    Two checks:
    1. Bid-ask spread: yes_ask - yes_bid <= settings.MAX_BID_ASK_SPREAD_CENTS.
       Wide spreads mean the market is thinly traded. Entering a 20¢-wide
       spread costs you real edge even before fees — you're paying an implicit
       premium above fair value.

    2. Open interest: if settings.MIN_OPEN_INTEREST > 0 and the market
       reports open interest, require at least that many contracts.
       MIN_OPEN_INTEREST=0 (default) disables this check entirely.

    Why skip silently (return False) rather than raise? Thin markets are
    routine — they just don't deserve a bet. Callers log a debug message.
    """
    yes_bid = market.yes_bid
    yes_ask = market.yes_ask

    if yes_bid is not None and yes_ask is not None:
        spread = yes_ask - yes_bid
        if spread > settings.MAX_BID_ASK_SPREAD_CENTS:
            logger.debug(
                "_is_liquid: %s YES spread %d¢ exceeds max %d¢ — skipping",
                market.ticker, spread, settings.MAX_BID_ASK_SPREAD_CENTS,
            )
            return False

    if (
        settings.MIN_OPEN_INTEREST > 0
        and market.open_interest is not None
        and market.open_interest < settings.MIN_OPEN_INTEREST
    ):
        logger.debug(
            "_is_liquid: %s open_interest %d < min %d — skipping",
            market.ticker, market.open_interest, settings.MIN_OPEN_INTEREST,
        )
        return False

    return True


# ---------------------------------------------------------------------------
# Correlation filter — one bracket per city per day
# ---------------------------------------------------------------------------

from dataclasses import dataclass as _dataclass

@_dataclass
class TradeCandidate:
    """
    A market that passed signal generation and risk checks, pending execution.

    Separating evaluation from execution lets us apply the correlation filter:
    collect all candidates for the cycle, keep only the highest-edge bracket
    per (city, settlement_date), then execute that shortlist.

    Why one bracket per city per day?  Multiple brackets for the same city on
    the same settlement date resolve against the same observed temperature —
    they are perfectly correlated.  Treating them independently overstates
    diversification and concentrates real risk on a single weather outcome.
    """
    market:       "MarketInfo"
    city:         str
    target_dt:    str           # 'YYYY-MM-DD' settlement date
    trade_signal: "TradeSignal"
    sizing:       "SizingResult"
    p_model:      float
    edge:         float
    # Guaranteed-trade metadata — only populated when a METAR observation
    # physically locks one side before ensemble analysis runs.
    is_guaranteed:       bool          = False
    available_contracts: int           = 0    # orderbook depth at ≤ GUARANTEED_MAX_PRICE_CENTS
    current_temp_f:      Optional[float] = None  # METAR temp that triggered the lock


def _available_guaranteed_depth(
    orderbook: Orderbook,
    side: str,
    max_price_cents: int,
) -> tuple[int, int]:
    """
    Return (total_cents_available, contract_count) for guaranteed trades.

    Computes how much of the guaranteed side we can buy at prices ≤ max_price_cents.

    In Kalshi's complementary market:
      - yes_levels = YES bid prices (people offering to buy YES)
      - no_levels  = NO bid prices  (people offering to buy NO)

    To BUY NO at ≤ max_price:   NO ask = 100 - YES bid ≤ max_price
                                → YES bid ≥ (100 - max_price)
                                → sum over yes_levels where price ≥ threshold

    To BUY YES at ≤ max_price:  YES ask = 100 - NO bid ≤ max_price
                                → NO bid ≥ (100 - max_price)
                                → sum over no_levels where price ≥ threshold

    Returns (total notional cents available, total contract count).
    """
    min_counter = 100 - max_price_cents  # e.g. max_price=95 → min_counter=5

    if side == "NO":
        levels = [(100 - price, qty)
                  for price, qty in orderbook.yes_levels
                  if price >= min_counter]
    else:  # YES
        levels = [(100 - price, qty)
                  for price, qty in orderbook.no_levels
                  if price >= min_counter]

    total_cents = sum(ask * qty for ask, qty in levels)
    total_contracts = sum(qty for _, qty in levels)
    return total_cents, total_contracts


def _best_per_city_date(candidates: list[TradeCandidate]) -> list[TradeCandidate]:
    """
    From a list of trade candidates, keep only the highest-edge bracket per
    (city, settlement_date) pair.

    Mirrors the same filter in BacktestEngine._simulate_test_period() so
    live and backtest behaviour are consistent.

    Guaranteed candidates always beat non-guaranteed ones regardless of edge,
    because a physically-certain outcome (METAR already above bracket) should
    never be discarded in favour of a higher-edge probabilistic bet on the
    same temperature observation.
    """
    best: dict[tuple[str, str], TradeCandidate] = {}
    for c in candidates:
        key = (c.city, c.target_dt)
        if key not in best:
            best[key] = c
        else:
            current = best[key]
            # Guaranteed always wins over probabilistic — certainty trumps edge ratio.
            if c.is_guaranteed and not current.is_guaranteed:
                best[key] = c
            elif not c.is_guaranteed and current.is_guaranteed:
                pass  # keep the guaranteed candidate
            elif c.edge > current.edge:
                best[key] = c

    kept    = list(best.values())
    dropped = len(candidates) - len(kept)
    if dropped:
        logger.info(
            "_best_per_city_date: kept %d/%d candidates "
            "(%d correlated bracket(s) dropped)",
            len(kept), len(candidates), dropped,
        )
    return kept


# ---------------------------------------------------------------------------
# TradingBot — encapsulates state and per-cycle logic
# ---------------------------------------------------------------------------

# After an early exit, block re-entry on the same city for this many seconds.
# Rationale: if the model was wrong enough to trigger an exit, conditions at
# that location are clearly uncertain — don't immediately re-enter a different
# bracket for the same city.
_CITY_EXIT_COOLDOWN_SECONDS = 2 * 60 * 60  # 2 hours


class TradingBot:
    """
    Runs the continuous trading loop.

    Designed for dependency injection: pass in pre-built client/trader objects
    during tests instead of building real ones that hit live APIs.
    """

    def __init__(
        self,
        mode: str,
        kalshi_client: KalshiClient,
        trader,          # PaperTrader | LiveTrader
        trade_logger: TradeLogger,
    ) -> None:
        self.mode = mode
        self._client = kalshi_client
        self._trader = trader
        self._logger = trade_logger

        self._stop = False          # set True by signal handler
        self._halt = False          # set True by drawdown kill switch
        self._last_summary_date: Optional[date] = None
        self._near_threshold: bool = False  # set True when METAR is within 3°F of a bracket edge
        # Track the calendar date when we last sent a pause alert so we only
        # fire it once per day (not once per market per cycle).
        self._pause_alerted_date: Optional[date] = None

        # Ensemble cache — keyed by (lat, lon), cleared at the start of each
        # cycle. The ensemble only changes every 6–12 hours (GFS/ECMWF model
        # runs), so every market for the same city returns identical data within
        # one 5-minute cycle. Caching here cuts ~95% of Open-Meteo API calls
        # and eliminates the main source of per-cycle latency.
        self._ensemble_cache: dict[tuple[float, float], EnsembleForecast] = {}

        # City-level exit cooldown — maps city name → UTC datetime when the
        # cooldown expires. After an early exit for a city, we block all new
        # entries for that city for _CITY_EXIT_COOLDOWN_SECONDS (2 hours).
        # This lives in memory (not the DB) so it resets on bot restart, which
        # is fine — a restart is itself a reset of conditions.
        self._city_exit_cooldowns: dict[str, datetime] = {}

    # ------------------------------------------------------------------
    # Public: start the loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Run the trading loop until stopped.

        Returns when self._stop is True (SIGINT/SIGTERM received).
        """
        if settings.CYCLE_INTERVAL_SECONDS > 0:
            logger.info("TradingBot: loop started (mode=%s, fixed interval=%ds)",
                        self.mode.upper(), settings.CYCLE_INTERVAL_SECONDS)
        else:
            logger.info(
                "TradingBot: loop started (mode=%s, adaptive: overnight=%ds normal=%ds pre_close=%ds)",
                self.mode.upper(),
                settings.CYCLE_INTERVAL_OVERNIGHT_SECONDS,
                settings.CYCLE_INTERVAL_NORMAL_SECONDS,
                settings.CYCLE_INTERVAL_PRE_CLOSE_SECONDS,
            )

        while not self._stop:
            if self._halt:
                logger.critical(
                    "TradingBot: PERMANENT HALT active — no further cycles."
                )
                break

            try:
                self._run_cycle()
            except Exception as exc:
                logger.error("TradingBot: cycle error — %s", exc, exc_info=True)
                send_error_alert(f"Cycle error: {exc}")

            self._maybe_send_daily_summary()

            # Sleep in small increments so Ctrl+C is responsive.
            # Use adaptive interval based on ET time of day.
            now_et = datetime.now(_ET)
            interval = _cycle_interval_seconds(now_et, near_threshold=self._near_threshold)
            logger.info("TradingBot: sleeping %ds until next cycle", interval)
            self._interruptible_sleep(interval)

        logger.info("TradingBot: loop exited cleanly.")

    def stop(self, reason: str = "shutdown requested") -> None:
        """Request a clean stop after the current cycle."""
        logger.info("TradingBot: stop requested — %s", reason)
        self._stop = True

    # ------------------------------------------------------------------
    # Cycle
    # ------------------------------------------------------------------

    def _run_cycle(self) -> None:
        """One full scan: check settlements → fetch markets → process each one."""
        logger.info("TradingBot: starting cycle")

        # Clear per-cycle ensemble cache so we re-fetch at most once per city
        # per cycle, but never carry stale data across cycles.
        self._ensemble_cache.clear()

        # Settle open positions first so exposure limits reflect closed trades
        # before we evaluate new ones.
        self._check_settlements()

        markets = self._fetch_active_markets()
        if not markets:
            logger.info("TradingBot: no active KXHIGH markets found, skipping.")
            return

        # Batch-fetch METARs for all unique cities in this cycle.
        metars = self._fetch_metars_for_markets(markets)
        logger.info("TradingBot: fetched %d METARs", len(metars))

        # Update threshold-proximity flag for next cycle's sleep interval.
        self._near_threshold = self._check_near_threshold(markets, metars)

        # Check open positions for early-exit conditions before evaluating new ones.
        # This also warms the ensemble cache for cities with open positions,
        # so subsequent _process_market calls for the same cities are free.
        self._check_exit_conditions(markets, metars)

        # Cycle-level pause guard — checks daily loss limit and consecutive loss
        # pause conditions once per cycle, sends Telegram alert at most once per
        # calendar day, and skips all new-entry evaluation if paused.
        # Exits are still processed above — we always want to close losing positions.
        if self._check_pause():
            return

        # Build the set of tickers already traded today (open, exited, or
        # settled). Checking only open positions was insufficient — after an
        # early exit the position closes and the ticker re-appeared on the next
        # cycle, causing the bot to re-enter the same market repeatedly.
        todays_tickers: set[str] = self._logger.get_todays_tickers(mode=self.mode)

        now_utc = datetime.now(timezone.utc)

        # Phase 1 — evaluate every market, collect trade candidates.
        candidates: list[TradeCandidate] = []
        skipped = eval_errors = 0
        for market in markets:
            if self._halt:
                logger.critical(
                    "TradingBot: HALT triggered mid-cycle — skipping remaining markets."
                )
                break
            if market.ticker in todays_tickers:
                logger.debug(
                    "TradingBot: skipping %s — already traded today",
                    market.ticker,
                )
                skipped += 1
                continue
            # Check city-level exit cooldown — skip all brackets for a city
            # that had an early exit in the last 2 hours.
            parsed_for_cooldown = parse_ticker(market.ticker)
            if parsed_for_cooldown:
                city_cd = parsed_for_cooldown["city"]
                cooldown_until = self._city_exit_cooldowns.get(city_cd)
                if cooldown_until and now_utc < cooldown_until:
                    logger.info(
                        "TradingBot: skipping %s — city=%s in exit cooldown until %s",
                        market.ticker, city_cd, cooldown_until.isoformat(),
                    )
                    skipped += 1
                    continue
            try:
                candidate = self._evaluate_market(market, metars)
                if candidate is not None:
                    candidates.append(candidate)
                else:
                    skipped += 1
            except Exception as exc:
                logger.warning(
                    "TradingBot: error evaluating %s — %s", market.ticker, exc,
                    exc_info=True,
                )
                eval_errors += 1

        # Phase 2 — correlation filter: one bracket per city per settlement date.
        to_execute = _best_per_city_date(candidates)

        # Phase 3 — execute the shortlist.
        executed = exec_errors = 0
        for candidate in to_execute:
            if self._halt:
                logger.critical(
                    "TradingBot: HALT triggered mid-execution — stopping."
                )
                break
            try:
                self._execute_candidate(candidate)
                executed += 1
            except Exception as exc:
                logger.error(
                    "TradingBot: error executing %s — %s",
                    candidate.market.ticker, exc, exc_info=True,
                )
                send_error_alert(
                    f"Execution failed for {candidate.market.ticker}: {exc}"
                )
                exec_errors += 1

        logger.info(
            "TradingBot: cycle done — %d evaluated, %d→%d executed "
            "(%d correlation-filtered), %d skipped/HOLD, %d errors",
            len(markets), len(candidates), executed,
            len(candidates) - len(to_execute), skipped,
            eval_errors + exec_errors,
        )

    def _evaluate_market(
        self,
        market: MarketInfo,
        metars: dict[str, MetarObservation],
    ) -> Optional[TradeCandidate]:
        """
        Run the evaluation pipeline for one market.

        Returns a TradeCandidate if the market passes signal generation and
        risk checks, or None for HOLD / skipped / rejected.

        Does NOT execute — execution happens after the correlation filter
        (_best_per_city_date) has been applied across all candidates.
        """
        parsed = parse_ticker(market.ticker)
        if parsed is None:
            logger.debug("_evaluate_market: can't parse %s, skipping", market.ticker)
            return None

        city      = parsed["city"]
        target_dt = parsed["date"]       # 'YYYY-MM-DD'
        low_f     = parsed["bracket_low"]
        high_f    = parsed["bracket_high"]

        # YES ask / NO ask — skip if either is missing or outside the valid
        # 1–99¢ range. calculate_ev() raises ValueError on 0 or 100 (a market
        # at 100¢ has already resolved directionally; 0¢ has no liquidity).
        yes_ask = market.yes_ask
        no_ask  = market.no_ask
        if (yes_ask is None or no_ask is None
                or not (1 <= yes_ask <= 99) or not (1 <= no_ask <= 99)):
            logger.debug(
                "_evaluate_market: %s has missing or out-of-range ask prices "
                "(yes_ask=%s no_ask=%s), skipping",
                market.ticker, yes_ask, no_ask,
            )
            return None

        # METAR — resolved before liquidity/ensemble so guarantee check can short-circuit.
        icao = CITY_TO_ICAO.get(city)
        obs: Optional[MetarObservation] = metars.get(icao) if icao else None

        # Guaranteed-outcome check: if the current METAR temperature already makes
        # one side of the bracket physically certain, skip the entire ensemble
        # pipeline and size aggressively (50% bankroll, capped by orderbook depth).
        if obs is not None:
            guarantee = check_metar_guarantee(obs.temp_f, low_f, high_f)
            if guarantee is not None:
                return self._build_guaranteed_candidate(
                    market, city, target_dt, low_f, high_f,
                    obs, guarantee, yes_ask, no_ask,
                )

        # Liquidity filter — skip wide-spread or thin-volume markets.
        if not _is_liquid(market):
            logger.info(
                "_evaluate_market: %s failed liquidity filter (spread or open_interest)",
                market.ticker,
            )
            return None

        # Ensemble forecast → bracket probability.
        coords = CITY_COORDS.get(city)
        if coords is None:
            logger.warning("_evaluate_market: no coords for city %r, skipping", city)
            return None

        cache_key = (coords[0], coords[1])
        if cache_key in self._ensemble_cache:
            forecast = self._ensemble_cache[cache_key]
            logger.debug("_evaluate_market: ensemble cache hit for %s (%s)", city, cache_key)
        else:
            try:
                forecast = fetch_ensemble(coords[0], coords[1])
                self._ensemble_cache[cache_key] = forecast
                logger.debug("_evaluate_market: ensemble cache miss for %s — fetched", city)
            except Exception as exc:
                logger.warning("_evaluate_market: ensemble fetch failed for %s — %s",
                               market.ticker, exc)
                return None

        if forecast.members_df.empty:
            logger.warning("_evaluate_market: empty ensemble for %s", market.ticker)
            return None

        bp = bracket_probability(forecast.members_df, low_f, high_f,
                                 target_date=target_dt)
        p_model = bp.p

        # Apply METAR update: condition the ensemble probability on the current
        # observation. The current temperature is a real-time lower bound on the
        # daily high — members that predicted a lower peak are now impossible.
        if obs is not None:
            p_model_raw = p_model
            p_model = metar_updated_probability(
                bp.member_highs, obs.temp_f, low_f, high_f
            )
            logger.info(
                "%s: METAR %.1f°F (%s) — p_model %.3f → %.3f (bracket [%.0f, %.0f))",
                market.ticker, obs.temp_f, icao, p_model_raw, p_model, low_f, high_f,
            )
        else:
            logger.debug(
                "%s: no METAR for %s, p_model=%.3f (ensemble only)",
                market.ticker, city, p_model,
            )

        # Signal generation.
        trade_signal = generate_signal(
            ticker=market.ticker,
            city=city,
            p_model=p_model,
            yes_ask_cents=yes_ask,
            no_ask_cents=no_ask,
        )

        if trade_signal.signal == Signal.HOLD:
            logger.debug("%s: HOLD (p_model=%.3f)", market.ticker, p_model)
            return None

        # Risk check.
        portfolio = self._build_portfolio()
        cost_per_contract = trade_signal.ev.cost_cents  # type: ignore[union-attr]

        bankroll = self._current_bankroll()
        sizing = compute_bet_size(
            p_win=p_model,
            b=trade_signal.ev.net_win_cents / cost_per_contract,  # type: ignore[union-attr]
            live_bankroll_cents=bankroll,
        )

        if sizing.bet_cents <= 0:
            logger.debug("%s: zero sizing, skipping", market.ticker)
            return None

        risk_req = TradeRequest(
            ticker=market.ticker,
            city=city,
            side=trade_signal.ev.side,  # type: ignore[union-attr]
            cost_cents=sizing.bet_cents,
        )
        decision = check_trade(risk_req, portfolio)

        if not decision.approved:
            logger.info("%s: REJECTED by risk — %s", market.ticker, decision.reason)
            if decision.is_halt:
                self._halt = True
                send_error_alert(f"PERMANENT HALT: {decision.reason}")
            # is_pause is handled once per cycle in _check_pause() — no alert here.
            return None

        return TradeCandidate(
            market=market,
            city=city,
            target_dt=target_dt,
            trade_signal=trade_signal,
            sizing=sizing,
            p_model=p_model,
            edge=trade_signal.ev.edge,  # type: ignore[union-attr]
        )

    def _execute_candidate(self, candidate: TradeCandidate) -> None:
        """Execute a trade candidate that has already passed evaluation and filtering."""
        market       = candidate.market
        trade_signal = candidate.trade_signal
        sizing       = candidate.sizing

        orderbook: Optional[Orderbook] = None
        try:
            orderbook = self._client.get_orderbook(market.ticker)
        except Exception as exc:
            logger.warning("%s: orderbook fetch failed (%s), using signal price",
                           market.ticker, exc)

        fill = self._trader.execute(trade_signal, sizing, orderbook)

        balance_after = fill.balance_after_cents  # None in live mode

        if candidate.is_guaranteed:
            # Guaranteed trades get a distinct 🔒 alert with METAR + bracket context.
            parsed = parse_ticker(market.ticker)
            low_f  = parsed["bracket_low"]  if parsed else 0.0
            high_f = parsed["bracket_high"] if parsed else 0.0
            send_guaranteed_alert(
                mode=fill.mode,
                ticker=fill.ticker,
                city=fill.city,
                side=fill.side,
                signal_type=trade_signal.signal.value,
                fill_price_cents=fill.fill_price_cents,
                quantity=fill.quantity,
                total_cost_cents=fill.total_cost_cents,
                current_temp_f=candidate.current_temp_f or 0.0,
                bracket_low=low_f,
                bracket_high=high_f,
                available_contracts=candidate.available_contracts,
                balance_after_cents=balance_after,
                order_id=fill.order_id,
            )
        else:
            send_trade_alert(
                mode=fill.mode,
                ticker=fill.ticker,
                city=fill.city,
                side=fill.side,
                fill_price_cents=fill.fill_price_cents,
                quantity=fill.quantity,
                total_cost_cents=fill.total_cost_cents,
                edge=fill.edge,
                p_model=fill.p_model,
                balance_after_cents=balance_after,
                order_id=fill.order_id,
            )

        logger.info(
            "TradingBot: EXECUTED %s %s %d×%d¢ (trade_id=%d)%s",
            fill.ticker, fill.side, fill.quantity, fill.fill_price_cents, fill.trade_id,
            " [GUARANTEED]" if candidate.is_guaranteed else "",
        )

    # ------------------------------------------------------------------
    # Guaranteed-trade helpers
    # ------------------------------------------------------------------

    def _build_guaranteed_candidate(
        self,
        market: MarketInfo,
        city: str,
        target_dt: str,
        low_f: float,
        high_f: float,
        obs: MetarObservation,
        guarantee: Signal,
        yes_ask: int,
        no_ask: int,
    ) -> Optional[TradeCandidate]:
        """
        Build a TradeCandidate for a physically-certain outcome.

        Called when check_metar_guarantee() fires — before ensemble analysis.
        Skips Kelly sizing and uses GUARANTEED_SIZING_FRACTION of bankroll
        instead, capped by MAX_TOTAL_EXPOSURE_CENTS and available orderbook depth.

        Args:
            guarantee: Signal.GUARANTEED_NO or Signal.GUARANTEED_YES
        """
        side  = "NO"  if guarantee == Signal.GUARANTEED_NO  else "YES"
        price = no_ask if side == "NO" else yes_ask

        # If the market has already repriced to near-certainty (price at 0 or
        # ≥ 100), there's no meaningful trade to place.
        if not (1 <= price <= 99):
            logger.debug(
                "%s: GUARANTEED_%s skipped — price=%d¢ is out of range",
                market.ticker, side, price,
            )
            return None

        # Fetch orderbook to check how many contracts are available at
        # a reasonable price (≤ GUARANTEED_MAX_PRICE_CENTS).
        orderbook: Optional[Orderbook] = None
        try:
            orderbook = self._client.get_orderbook(market.ticker)
        except Exception as exc:
            logger.warning(
                "%s: orderbook fetch for guaranteed trade failed — %s", market.ticker, exc
            )

        available_cents     = 0
        available_contracts = 0
        if orderbook is not None:
            available_cents, available_contracts = _available_guaranteed_depth(
                orderbook, side, settings.GUARANTEED_MAX_PRICE_CENTS
            )

        if available_cents <= 0:
            import math as _math
            bracket_desc = (
                f"≥ bracket_high={high_f:.0f}"
                if _math.isfinite(high_f)
                else f"≥ bracket_low={low_f:.0f} (open-upper)"
            )
            logger.info(
                "%s: GUARANTEED_%s fired (temp=%.1f°F %s) "
                "but no contracts available at ≤%d¢ — skipping",
                market.ticker, side, obs.temp_f, bracket_desc,
                settings.GUARANTEED_MAX_PRICE_CENTS,
            )
            return None

        # Sizing: 50% of bankroll, capped at max exposure and available liquidity.
        bankroll   = self._current_bankroll()
        base_size  = int(bankroll * settings.GUARANTEED_SIZING_FRACTION)
        bet_cents  = min(base_size, settings.MAX_TOTAL_EXPOSURE_CENTS, available_cents)

        if bet_cents <= 0:
            return None

        # Build EVResult for the executor (uses ev.side and ev.cost_cents).
        gross_win = 100 - price
        fee       = gross_win * MAKER_FEE_RATE
        net_win   = gross_win - fee
        ev = EVResult(
            side=side,
            p_model=1.0,          # certain win
            p_market=price / 100,
            cost_cents=price,
            gross_win_cents=gross_win,
            net_win_cents=net_win,
            ev_cents=net_win,     # EV = net_win since p=1.0
            edge=net_win / price,
            fee_cents=fee,
        )

        trade_signal = TradeSignal(
            ticker=market.ticker,
            city=city,
            signal=guarantee,
            ev=ev,
            p_model=1.0,
            market_yes_ask=yes_ask,
            market_no_ask=no_ask,
        )

        sizing = SizingResult(
            bet_cents=bet_cents,
            kelly_fraction=1.0,       # N/A — guaranteed sizing bypasses Kelly
            kelly_bet_cents=bet_cents,
            live_bankroll=bankroll,
            cap_reason="guaranteed",
        )

        # Enforce risk manager limits — total exposure, halt/pause checks.
        # skip_single_bet_check=True because guaranteed sizing intentionally
        # uses 50% bankroll, which exceeds the per-trade Kelly cap.
        portfolio = self._build_portfolio()
        risk_req  = TradeRequest(
            ticker=market.ticker,
            city=city,
            side=side,
            cost_cents=bet_cents,
            skip_single_bet_check=True,
        )
        decision = check_trade(risk_req, portfolio)
        if not decision.approved:
            logger.info(
                "%s: GUARANTEED_%s rejected by risk — %s", market.ticker, side, decision.reason
            )
            if decision.is_halt:
                self._halt = True
                send_error_alert(f"PERMANENT HALT: {decision.reason}")
            return None

        logger.info(
            "%s: GUARANTEED_%s — temp=%.1f°F, bracket=[%.0f, %.0f), "
            "depth=%d contracts / %d¢, sizing=%d¢",
            market.ticker, side, obs.temp_f, low_f, high_f,
            available_contracts, available_cents, bet_cents,
        )

        return TradeCandidate(
            market=market,
            city=city,
            target_dt=target_dt,
            trade_signal=trade_signal,
            sizing=sizing,
            p_model=1.0,
            edge=ev.edge,
            is_guaranteed=True,
            available_contracts=available_contracts,
            current_temp_f=obs.temp_f,
        )

    def _check_near_threshold(
        self,
        markets: list[MarketInfo],
        metars: dict[str, MetarObservation],
    ) -> bool:
        """
        Return True if any city's METAR is within THRESHOLD_PROXIMITY_F degrees
        of an active bracket threshold AND the market hasn't already repriced.

        This triggers the 30-second cycle tier so the bot can catch guaranteed
        trades before the market prices in the certainty.

        A market is considered "not yet repriced" if yes_ask is between 5¢ and 95¢
        — outside that range the market has already closed one side out.
        """
        for market in markets:
            parsed = parse_ticker(market.ticker)
            if not parsed:
                continue

            city = parsed["city"]
            icao = CITY_TO_ICAO.get(city)
            if not icao:
                continue

            obs = metars.get(icao)
            if not obs:
                continue

            yes_ask = market.yes_ask
            if yes_ask is None or yes_ask < 5 or yes_ask > 95:
                continue  # already repriced or no data

            low_f  = parsed["bracket_low"]
            high_f = parsed["bracket_high"]
            dist   = min(abs(obs.temp_f - low_f), abs(obs.temp_f - high_f))

            if dist <= settings.THRESHOLD_PROXIMITY_F:
                logger.debug(
                    "_check_near_threshold: %s temp=%.1f°F within %.1f°F of "
                    "bracket [%.0f, %.0f) — activating fast scan",
                    city, obs.temp_f, dist, low_f, high_f,
                )
                return True

        return False

    # ------------------------------------------------------------------
    # Cycle-level pause guard
    # ------------------------------------------------------------------

    def _check_pause(self) -> bool:
        """
        Return True if risk conditions require skipping all new entries this cycle.

        Uses a zero-cost probe through check_trade() so the pause logic stays
        entirely inside risk_manager — no duplication here.

        Pause conditions (daily loss limit, consecutive losses) are portfolio-level:
        if one market is paused, all are paused.  Checking once per cycle instead
        of once per market means the Telegram alert fires at most once per calendar
        day rather than once per market per cycle.

        Halt conditions (drawdown, min-bankroll) are also handled here and flip
        self._halt, which prevents future cycles from running.

        Exit-condition checks (_check_exit_conditions) still run even when paused
        so we can close losing positions during a pause.
        """
        portfolio = self._build_portfolio()
        # A zero-cost probe reaches the pause/halt checks (checks 1-4) without
        # triggering the per-trade size/exposure rejections (checks 5-7).
        probe = TradeRequest(ticker="__probe__", city="chicago", side="YES", cost_cents=0)
        decision = check_trade(probe, portfolio)

        if decision.is_halt:
            self._halt = True
            send_error_alert(f"PERMANENT HALT: {decision.reason}")
            return True

        if decision.is_pause:
            today = date.today()
            if self._pause_alerted_date != today:
                self._pause_alerted_date = today
                send_error_alert(f"Trading paused for today: {decision.reason}")
                logger.warning("_check_pause: paused — %s", decision.reason)
            else:
                logger.info(
                    "_check_pause: still paused (alert already sent today)"
                )
            return True

        return False

    # ------------------------------------------------------------------
    # Portfolio snapshot
    # ------------------------------------------------------------------

    def _build_portfolio(self) -> Portfolio:
        """
        Build a Portfolio snapshot from the trade log + live balance.

        Open positions come from the DB (trades with no outcome yet).
        Daily P&L comes from settled outcomes today.
        Consecutive losses are inferred from the last N outcomes.
        """
        bankroll = self._current_bankroll()
        open_trades = self._logger.get_open_trades(mode=self.mode)
        daily_pnl = self._logger.get_daily_pnl_cents(mode=self.mode)

        positions = [
            Position(
                ticker=t.ticker,
                city=t.city,
                cost_cents=t.total_cost_cents,
            )
            for t in open_trades
        ]

        # Consecutive losses: count recent outcomes from the DB.
        consecutive = _count_consecutive_losses(self._logger, mode=self.mode)

        return Portfolio(
            live_balance_cents=bankroll,
            open_positions=positions,
            daily_pnl_cents=int(daily_pnl),
            consecutive_losses=consecutive,
        )

    def _current_bankroll(self) -> int:
        """
        Return the current bankroll in cents.

        Paper mode: use the simulated balance tracked in SQLite.
        Live mode:  fetch the real Kalshi balance (fresh API call).
        """
        if self.mode == "paper" and isinstance(self._trader, PaperTrader):
            return self._trader.balance_cents
        # Live mode — always fetch fresh balance.
        return self._client.get_balance()

    # ------------------------------------------------------------------
    # Data fetching helpers
    # ------------------------------------------------------------------

    def _check_settlements(self) -> None:
        """
        Check all open positions and record outcomes for any that have settled.

        Called at the start of every cycle so exposure limits and P&L
        reflect closed positions before we evaluate new ones.

        Each ticker is checked independently — a network error on one
        doesn't prevent the others from settling.
        """
        open_trades = self._logger.get_open_trades(mode=self.mode)
        if not open_trades:
            return

        settled = 0
        for trade in open_trades:
            try:
                result = self._client.get_market_result(trade.ticker)
                if result is None:
                    continue  # still open
                self._trader.record_outcome(trade.id, result)
                settled += 1
                logger.info(
                    "_check_settlements: %s → %s (trade_id=%d)",
                    trade.ticker, result, trade.id,
                )
            except Exception as exc:
                logger.warning(
                    "_check_settlements: error on trade_id=%d %s — %s",
                    trade.id, trade.ticker, exc,
                )

        if settled:
            logger.info(
                "_check_settlements: recorded %d/%d outcomes",
                settled, len(open_trades),
            )

    def _check_exit_conditions(
        self,
        markets: list[MarketInfo],
        metars: dict[str, MetarObservation],
    ) -> None:
        """
        Check all open positions for early-exit conditions.

        For each open trade, re-runs the probability model with the latest
        ensemble and METAR data. If the current edge is worse than
        -MIN_EDGE_THRESHOLD, sells the position at the current bid.

        Why exit early? If the model now says the position has strong negative
        EV, holding to expiry is worse in expectation than recovering whatever
        the current bid offers. A 30¢ sell on a 40¢ loser saves 10¢ per
        contract vs holding to zero.

        Uses the cycle's ensemble cache — no extra API calls for cities
        already evaluated this cycle.
        """
        open_trades = self._logger.get_open_trades(mode=self.mode)
        if not open_trades:
            return

        market_by_ticker: dict[str, MarketInfo] = {m.ticker: m for m in markets}
        exited = 0

        for trade in open_trades:
            try:
                did_exit = self._evaluate_exit(trade, market_by_ticker, metars)
                if did_exit:
                    exited += 1
                    # Block re-entry for this city for 2 hours — if the model
                    # was wrong enough to trigger an exit, conditions there are
                    # clearly uncertain.
                    cooldown_until = datetime.now(timezone.utc) + timedelta(
                        seconds=_CITY_EXIT_COOLDOWN_SECONDS
                    )
                    self._city_exit_cooldowns[trade.city] = cooldown_until
                    logger.info(
                        "_check_exit_conditions: city=%s exit cooldown set until %s",
                        trade.city, cooldown_until.isoformat(),
                    )
            except Exception as exc:
                logger.warning(
                    "_check_exit_conditions: error on trade_id=%d %s — %s",
                    trade.id, trade.ticker, exc,
                )

        if exited:
            logger.info("_check_exit_conditions: exited %d position(s)", exited)

    def _evaluate_exit(
        self,
        trade,                                     # TradeRecord
        market_by_ticker: dict[str, MarketInfo],
        metars: dict[str, MetarObservation],
    ) -> bool:
        """
        Decide whether to exit one open position.

        Returns True if an exit was triggered, False if the position is held.

        Exit condition: re-evaluate EV using the current p_model (updated
        ensemble + METAR) and current market ask price. If the edge is worse
        than -MIN_EDGE_THRESHOLD, sell at the current bid.

        This uses the same edge formula as entry (calculate_ev / calculate_ev_no)
        so the exit threshold is symmetric with the entry threshold.
        """
        market = market_by_ticker.get(trade.ticker)
        if market is None:
            return False  # market not in active list this cycle — skip

        parsed = parse_ticker(trade.ticker)
        if parsed is None:
            return False

        city      = parsed["city"]
        target_dt = parsed["date"]
        low_f     = parsed["bracket_low"]
        high_f    = parsed["bracket_high"]

        coords = CITY_COORDS.get(city)
        if coords is None:
            return False

        # Re-use the cycle's ensemble cache to avoid duplicate API calls.
        cache_key = (coords[0], coords[1])
        if cache_key in self._ensemble_cache:
            forecast = self._ensemble_cache[cache_key]
        else:
            try:
                forecast = fetch_ensemble(coords[0], coords[1])
                self._ensemble_cache[cache_key] = forecast
            except Exception as exc:
                logger.warning(
                    "_evaluate_exit: ensemble fetch failed for %s — %s",
                    trade.ticker, exc,
                )
                return False

        if forecast.members_df.empty:
            return False

        bp = bracket_probability(forecast.members_df, low_f, high_f,
                                 target_date=target_dt)
        p_model = bp.p

        icao = CITY_TO_ICAO.get(city)
        obs: Optional[MetarObservation] = metars.get(icao) if icao else None
        if obs is not None:
            p_model = metar_updated_probability(
                bp.member_highs, obs.temp_f, low_f, high_f
            )

        side = trade.side.upper()

        # Calculate current edge with updated p_model and current market prices.
        if side == "YES":
            if market.yes_ask is None or market.yes_bid is None:
                return False
            if not (1 <= market.yes_ask <= 99):
                return False   # market resolved — nothing to exit into
            ev       = calculate_ev(p_model, market.yes_ask)
            sell_bid = market.yes_bid
        else:
            if market.no_ask is None or market.no_bid is None:
                return False
            if not (1 <= market.no_ask <= 99):
                return False   # market resolved — nothing to exit into
            ev       = calculate_ev_no(p_model, market.no_ask)
            sell_bid = market.no_bid

        if ev.edge >= -settings.MIN_EDGE_THRESHOLD:
            logger.debug(
                "_evaluate_exit: %s %s edge=%.3f ≥ -%.3f — holding",
                trade.ticker, side, ev.edge, settings.MIN_EDGE_THRESHOLD,
            )
            return False

        # Edge is worse than -threshold → exit the position.
        logger.info(
            "_evaluate_exit: %s %s p_model=%.3f edge=%.3f < -%.3f → EXIT at %d¢",
            trade.ticker, side, p_model, ev.edge, settings.MIN_EDGE_THRESHOLD, sell_bid,
        )

        sell = self._trader.sell_position(trade.id, sell_bid)
        send_error_alert(
            f"EARLY EXIT [{self.mode.upper()}] {trade.ticker} {side} "
            f"{sell.quantity}×{sell_bid}¢ | P&L={sell.pnl_cents:+.0f}¢ | "
            f"edge={ev.edge:.3f}"
        )
        return True

    def _fetch_active_markets(self) -> list[MarketInfo]:
        """
        Fetch all open bracket markets across every city-specific series.

        Kalshi weather markets live in city-specific series (KXHIGHCHI, KXHIGHTBOS,
        etc.) — there is no single "KXHIGH" umbrella series. We fetch each city's
        series independently and merge the results.

        Only bracket (B-prefix) markets are kept; threshold (T-prefix) markets
        are skipped because parse_ticker() returns None for them.
        """
        seen: set[str] = set()
        all_markets: list[MarketInfo] = []
        for series in ALL_WEATHER_SERIES:
            try:
                markets = self._client.get_markets(series_ticker=series, status="open")
                for m in markets:
                    # Skip unparseable tickers (threshold markets, unknown cities, etc.)
                    if parse_ticker(m.ticker) is None:
                        continue
                    # Deduplicate — same ticker should never appear in two series,
                    # but guard against mock/API quirks returning duplicates.
                    if m.ticker not in seen:
                        seen.add(m.ticker)
                        all_markets.append(m)
            except Exception as exc:
                logger.warning("_fetch_active_markets: failed for %s — %s", series, exc)

        if not all_markets:
            send_error_alert("Failed to fetch any active weather markets across all series.")
        return all_markets

    def _fetch_metars_for_markets(
        self,
        markets: list[MarketInfo],
    ) -> dict[str, MetarObservation]:
        """
        Batch-fetch the latest METAR for every unique city in `markets`.

        Returns a dict keyed by ICAO station ID.
        Silently skips cities with no known ICAO code.
        """
        # Collect unique ICAO codes for all cities in this cycle's markets.
        icao_codes: set[str] = set()
        for market in markets:
            parsed = parse_ticker(market.ticker)
            if parsed:
                city = parsed["city"]
                icao = CITY_TO_ICAO.get(city)
                if icao:
                    icao_codes.add(icao)

        if not icao_codes:
            return {}

        try:
            return fetch_multiple_metars(list(icao_codes))
        except Exception as exc:
            logger.warning("_fetch_metars_for_markets: batch METAR failed — %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Daily summary
    # ------------------------------------------------------------------

    def _maybe_send_daily_summary(self) -> None:
        """
        Send the daily P&L summary if it's 23:59 ET or later and we haven't
        sent one today yet.

        Why 23:59? Kalshi weather markets typically settle by late evening ET.
        Sending at 23:59 captures most of the day's settled outcomes.
        """
        now_et = datetime.now(_ET)
        today = now_et.date()

        if self._last_summary_date == today:
            return  # already sent today

        if now_et.hour == 23 and now_et.minute >= 59:
            daily_pnl = self._logger.get_daily_pnl_cents(mode=self.mode)
            open_trades = self._logger.get_open_trades(mode=self.mode)
            win_count, loss_count = self._logger.get_daily_win_loss_counts(
                mode=self.mode
            )
            send_daily_summary(
                date=today.isoformat(),
                pnl_cents=daily_pnl,
                win_count=win_count,
                loss_count=loss_count,
                open_positions=len(open_trades),
            )
            self._last_summary_date = today
            logger.info("TradingBot: daily summary sent for %s", today)

    # ------------------------------------------------------------------
    # Sleep helpers
    # ------------------------------------------------------------------

    def _interruptible_sleep(self, seconds: int) -> None:
        """
        Sleep for `seconds` in 1-second increments.

        Wakes early if self._stop is set (e.g. by signal handler).
        """
        for _ in range(seconds):
            if self._stop:
                break
            time.sleep(1)


# ---------------------------------------------------------------------------
# Portfolio helpers
# ---------------------------------------------------------------------------

def _count_consecutive_losses(trade_logger: TradeLogger, mode: str) -> int:
    """Delegate to TradeLogger.get_consecutive_losses() — public API only."""
    try:
        return trade_logger.get_consecutive_losses(mode=mode)
    except Exception as exc:
        logger.warning("_count_consecutive_losses: DB error — %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Graceful shutdown handler
# ---------------------------------------------------------------------------

def _make_shutdown_handler(bot: TradingBot, client: KalshiClient, mode: str):
    """
    Return a signal handler that stops the bot cleanly.

    In live mode: attempt to cancel all open Kalshi orders before exiting.
    Always: send a Telegram shutdown alert.
    """
    def handler(signum, frame):
        sig_name = signal.Signals(signum).name
        logger.warning("TradingBot: received %s — initiating graceful shutdown", sig_name)
        bot.stop(reason=f"signal {sig_name}")

        if mode == "live":
            _cancel_open_orders(client)

        send_error_alert(f"Bot shutting down ({sig_name}). Check open positions.")

    return handler


def _cancel_open_orders(client: KalshiClient) -> None:
    """
    Attempt to cancel all open limit orders via the Kalshi API.

    This is best-effort — if the API call fails, we log and continue.
    The bot is shutting down anyway; we don't want cancellation errors
    to block the exit.
    """
    try:
        # Kalshi API: DELETE /portfolio/orders cancels all resting orders.
        # The SDK exposes this as cancel_all_orders or similar.
        # We use the underlying PortfolioApi if available.
        logger.info("_cancel_open_orders: attempting to cancel all open orders")
        client._portfolio.cancel_all_orders()  # type: ignore[attr-defined]
        logger.info("_cancel_open_orders: all open orders cancelled")
    except AttributeError:
        logger.warning("_cancel_open_orders: cancel_all_orders not available in SDK version")
    except Exception as exc:
        logger.error("_cancel_open_orders: failed — %s", exc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kalshi Weather Bot")
    parser.add_argument(
        "--mode",
        choices=["paper", "live"],
        default="paper",
        help="Trading mode. Defaults to paper (simulated). 'live' places real orders.",
    )
    parser.add_argument(
        "--reset-paper",
        action="store_true",
        help=(
            "Delete all paper trade history and reset the paper balance to "
            "STARTING_BANKROLL_CENTS, then exit. Does not start the bot."
        ),
    )
    return parser.parse_args()


def main() -> None:
    # Configure logging — loguru → stdlib bridge so all modules use the same sink.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )

    args = parse_args()

    # --reset-paper: wipe paper trade history and exit — no bot startup needed.
    if args.reset_paper:
        trade_logger = TradeLogger()
        result = trade_logger.reset_paper_trades(settings.STARTING_BANKROLL_CENTS)
        print(
            f"Paper trading reset complete.\n"
            f"  Trades deleted:   {result['trades_deleted']}\n"
            f"  Outcomes deleted: {result['outcomes_deleted']}\n"
            f"  Balance reset to: ${result['balance_cents'] / 100:.2f}"
        )
        sys.exit(0)

    # Gate consistency check (before touching any APIs).
    if args.mode == "live" and not settings.IS_LIVE:
        logger.error(
            "Flag says --mode live but TRADING_MODE in .env is 'paper'. "
            "Set TRADING_MODE=live in .env to enable live trading."
        )
        sys.exit(1)

    if args.mode == "paper" and settings.IS_LIVE:
        logger.warning(
            ".env says TRADING_MODE=live but --mode paper was passed. "
            "Running in paper mode."
        )

    effective_mode = args.mode

    try:
        settings.validate()
    except EnvironmentError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)

    logger.info("Kalshi Weather Bot starting — mode=%s", effective_mode.upper())
    if settings.CYCLE_INTERVAL_SECONDS > 0:
        cycle_desc = f"fixed {settings.CYCLE_INTERVAL_SECONDS}s"
    else:
        cycle_desc = (
            f"adaptive overnight={settings.CYCLE_INTERVAL_OVERNIGHT_SECONDS}s "
            f"normal={settings.CYCLE_INTERVAL_NORMAL_SECONDS}s "
            f"pre_close={settings.CYCLE_INTERVAL_PRE_CLOSE_SECONDS}s"
        )
    logger.info("Bankroll: $%.2f | Max bet: $%.2f | Cycle: %s",
                settings.STARTING_BANKROLL_CENTS / 100,
                settings.MAX_SINGLE_BET_CENTS / 100,
                cycle_desc)
    logger.info("Telegram alerts: %s", "enabled" if settings.TELEGRAM_ENABLED else "disabled")

    # Build shared components.
    client = KalshiClient()
    trade_logger = TradeLogger()

    # Build trader — LiveTrader raises ExecutionGateError if gates are closed.
    try:
        if effective_mode == "live":
            trader = LiveTrader(
                kalshi_client=client,
                confirmed_live=True,
                logger_instance=trade_logger,
            )
        else:
            trader = PaperTrader(logger_instance=trade_logger)
    except ExecutionGateError as exc:
        logger.error("Execution gate error: %s", exc)
        sys.exit(1)

    # Build and wire the bot.
    bot = TradingBot(
        mode=effective_mode,
        kalshi_client=client,
        trader=trader,
        trade_logger=trade_logger,
    )

    # Register signal handlers for graceful shutdown.
    shutdown = _make_shutdown_handler(bot, client, effective_mode)
    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    send_error_alert(
        f"Kalshi Weather Bot started ({effective_mode.upper()}). "
        f"Cycle: {cycle_desc}."
    )

    bot.run()

    logger.info("Kalshi Weather Bot stopped.")


if __name__ == "__main__":
    main()
