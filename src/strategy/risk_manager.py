"""
Risk manager — enforces all position limits before every trade.

This module is the last line of defence between a trade signal and an order.
It is stateless: you pass in a Portfolio (current state of the world) and a
TradeRequest (what you want to do), and it returns a RiskDecision.

Checks run in this order (first failure short-circuits the rest):
  1. Drawdown kill switch — PERMANENT halt if total losses exceed 30% of starting bankroll.
  2. MIN_BANKROLL_TO_TRADE — halt if current balance < 70% of starting bankroll.
  3. Daily loss limit — pause for the day if daily P&L loss exceeds 10% of starting bankroll.
  4. Consecutive loss pause — pause if N losses in a row (cooling-off period).
  5. Max single bet — reject if this single trade cost > MAX_SINGLE_BET_CENTS.
  6. Max total exposure — reject if adding this trade would push total open > MAX_TOTAL_EXPOSURE_CENTS.
  7. Max correlated exposure — reject if cities within 300 miles would exceed 10% of starting bankroll.

Why check drawdown first?
  The drawdown kill switch is the most severe check — once triggered, we should
  NEVER trade again regardless of any other signal. Checking it first ensures
  it can't be bypassed by any of the softer limits below it.

Why use STARTING_BANKROLL_CENTS for drawdown and not live balance?
  Because if we used the live balance, a 30% drawdown rule would reset after
  each win. We want a permanent anchor: "we started with $500, if we ever fall
  below $350 we stop forever." That's the safety net against catastrophic loss.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

from src.config import settings

logger = logging.getLogger(__name__)

# Consecutive losses before we pause. Not in CLAUDE.md but is standard practice.
_MAX_CONSECUTIVE_LOSSES = 3

# Radius in miles for correlated exposure groups.
_CORRELATION_RADIUS_MILES = 300.0

# Earth radius in miles (for haversine distance calculation).
_EARTH_RADIUS_MILES = 3_958.8

# Known cities and their ASOS station coordinates.
# These are the major US cities Kalshi lists for temperature markets.
# Key: lowercase city name. Value: (latitude, longitude).
CITY_COORDS: dict[str, tuple[float, float]] = {
    "chicago":       (41.98, -87.90),    # KORD
    "new_york":      (40.64, -73.78),    # KJFK
    "los_angeles":   (33.94, -118.41),   # KLAX
    "miami":         (25.80, -80.29),    # KMIA
    "phoenix":       (33.44, -112.01),   # KPHX
    "denver":        (39.86, -104.67),   # KDEN
    "seattle":       (47.45, -122.31),   # KSEA
    "boston":        (42.36, -71.01),    # KBOS
    "atlanta":       (33.64, -84.43),    # KATL
    "dallas":        (32.90, -97.04),    # KDFW
    "houston":       (29.99, -95.34),    # KIAH
    "minneapolis":   (44.88, -93.22),    # KMSP
    "detroit":       (42.21, -83.35),    # KDTW
    "philadelphia":  (39.87, -75.24),    # KPHL
    "san_francisco": (37.62, -122.38),   # KSFO
    "las_vegas":     (36.08, -115.15),   # KLAS
    "portland":      (45.59, -122.60),   # KPDX
    "charlotte":     (35.21, -80.95),    # KCLT
    "nashville":     (36.12, -86.68),    # KBNA
    "kansas_city":   (39.30, -94.71),    # KMCI
    "salt_lake_city":(40.79, -111.98),   # KSLC
    "new_orleans":   (29.99, -90.26),    # KMSY
    "cincinnati":    (39.05, -84.67),    # KCVG
    "indianapolis":  (39.72, -86.29),    # KIND
    "st_louis":      (38.75, -90.37),    # KSTL
    "memphis":       (35.04, -89.98),    # KMEM
    "tampa":         (27.98, -82.53),    # KTPA
    "san_antonio":   (29.53, -98.47),    # KSAT
    "san_diego":     (32.73, -117.19),   # KSAN
    "sacramento":    (38.70, -121.59),   # KSMF
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Position:
    """One open position in our portfolio."""
    ticker: str
    city: str          # lowercase, matches CITY_COORDS keys
    cost_cents: int    # total amount we paid for this position


@dataclass
class Portfolio:
    """
    Snapshot of current account state — passed into every risk check.

    live_balance_cents: current account balance from Kalshi API.
    open_positions:     all currently open (unfilled/unresolved) positions.
    daily_pnl_cents:    P&L since midnight UTC today. Negative = loss so far.
    consecutive_losses: number of consecutive losing trades (resets on any win).
    """
    live_balance_cents: int
    open_positions: list[Position] = field(default_factory=list)
    daily_pnl_cents: int = 0
    consecutive_losses: int = 0

    @property
    def total_open_exposure_cents(self) -> int:
        """Sum of all open position costs — our current money at risk."""
        return sum(p.cost_cents for p in self.open_positions)

    def exposure_for_city_group(self, city: str) -> int:
        """
        Sum of open position costs for all cities within 300 miles of `city`.

        This includes the named city itself. Used to enforce the correlated
        exposure limit — nearby cities share weather systems, so their
        outcomes aren't independent.
        """
        total = 0
        for pos in self.open_positions:
            if _within_correlation_radius(city, pos.city):
                total += pos.cost_cents
        return total


@dataclass
class TradeRequest:
    """What the caller wants to do — passed into check_trade()."""
    ticker: str
    city: str       # lowercase, matches CITY_COORDS keys
    side: str       # "YES" or "NO"
    cost_cents: int # total cost of the proposed trade
    # Set True for guaranteed trades — bypasses MAX_SINGLE_BET_CENTS.
    # Guaranteed outcomes use 50% bankroll sizing, which intentionally
    # exceeds the per-bet Kelly cap. Total exposure cap still applies.
    skip_single_bet_check: bool = False


@dataclass
class RiskDecision:
    """
    Result of check_trade(). The caller must respect this before placing orders.

    approved:   True = the trade is within all limits and may proceed.
    reason:     Human-readable explanation (always set, even on approval).
    is_halt:    True = permanent halt (drawdown breach). Stop all trading immediately.
    is_pause:   True = temporary pause (daily loss or consecutive losses).
                Re-check tomorrow or after cooling-off period.
    """
    approved: bool
    reason: str
    is_halt: bool = False
    is_pause: bool = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_trade(request: TradeRequest, portfolio: Portfolio) -> RiskDecision:
    """
    Run all risk checks for a proposed trade. Return the first failure found.

    Args:
        request:   The trade we want to make.
        portfolio: Current account state.

    Returns:
        RiskDecision. If approved=False, the trade must NOT be placed.
        If is_halt=True, all further trading must stop permanently.
    """

    # 1. Drawdown kill switch — most severe, check first.
    drawdown = settings.STARTING_BANKROLL_CENTS - portfolio.live_balance_cents
    if drawdown >= settings.MAX_DRAWDOWN_CENTS:
        reason = (
            f"PERMANENT HALT: drawdown of {drawdown}¢ (${drawdown/100:.2f}) "
            f"has reached the 30% limit of {settings.MAX_DRAWDOWN_CENTS}¢. "
            f"Starting bankroll: {settings.STARTING_BANKROLL_CENTS}¢. "
            f"Current balance: {portfolio.live_balance_cents}¢."
        )
        logger.critical(reason)
        return RiskDecision(approved=False, reason=reason, is_halt=True)

    # 2. Minimum bankroll floor.
    if portfolio.live_balance_cents < settings.MIN_BANKROLL_CENTS:
        reason = (
            f"HALT: live balance {portfolio.live_balance_cents}¢ is below the "
            f"minimum trading floor of {settings.MIN_BANKROLL_CENTS}¢ "
            f"(70% of starting bankroll)."
        )
        logger.critical(reason)
        return RiskDecision(approved=False, reason=reason, is_halt=True)

    # 3. Daily loss limit.
    daily_loss = -min(portfolio.daily_pnl_cents, 0)   # positive number = how much we've lost today
    if daily_loss >= settings.DAILY_LOSS_LIMIT_CENTS:
        reason = (
            f"DAILY PAUSE: daily loss of {daily_loss}¢ (${daily_loss/100:.2f}) "
            f"has reached the limit of {settings.DAILY_LOSS_LIMIT_CENTS}¢. "
            f"No more trades today."
        )
        logger.warning(reason)
        return RiskDecision(approved=False, reason=reason, is_pause=True)

    # 4. Consecutive loss pause.
    if portfolio.consecutive_losses >= _MAX_CONSECUTIVE_LOSSES:
        reason = (
            f"CONSECUTIVE LOSS PAUSE: {portfolio.consecutive_losses} losses in a row. "
            f"Cooling off. Review model assumptions before resuming."
        )
        logger.warning(reason)
        return RiskDecision(approved=False, reason=reason, is_pause=True)

    # 5. Single bet size (skipped for guaranteed trades — they use 50% bankroll
    #    sizing by design, which intentionally exceeds the Kelly per-bet cap).
    if not request.skip_single_bet_check and request.cost_cents > settings.MAX_SINGLE_BET_CENTS:
        reason = (
            f"REJECTED: single bet of {request.cost_cents}¢ exceeds "
            f"MAX_SINGLE_BET_CENTS ({settings.MAX_SINGLE_BET_CENTS}¢). "
            f"Position sizer should have capped this."
        )
        logger.warning(reason)
        return RiskDecision(approved=False, reason=reason)

    # 6. Total open exposure.
    new_total = portfolio.total_open_exposure_cents + request.cost_cents
    if new_total > settings.MAX_TOTAL_EXPOSURE_CENTS:
        reason = (
            f"REJECTED: adding {request.cost_cents}¢ would bring total exposure to "
            f"{new_total}¢, exceeding MAX_TOTAL_EXPOSURE_CENTS "
            f"({settings.MAX_TOTAL_EXPOSURE_CENTS}¢). "
            f"Current exposure: {portfolio.total_open_exposure_cents}¢."
        )
        logger.warning(reason)
        return RiskDecision(approved=False, reason=reason)

    # 7. Correlated exposure (cities within 300 miles).
    correlated = portfolio.exposure_for_city_group(request.city) + request.cost_cents
    if correlated > settings.MAX_CORRELATED_EXPOSURE_CENTS:
        reason = (
            f"REJECTED: correlated exposure for '{request.city}' group would reach "
            f"{correlated}¢, exceeding MAX_CORRELATED_EXPOSURE_CENTS "
            f"({settings.MAX_CORRELATED_EXPOSURE_CENTS}¢)."
        )
        logger.warning(reason)
        return RiskDecision(approved=False, reason=reason)

    logger.info(
        "check_trade APPROVED: %s %s %d¢ | total_exposure=%d¢, "
        "correlated=%d¢, daily_loss=%d¢",
        request.ticker, request.side, request.cost_cents,
        new_total, correlated, daily_loss,
    )
    return RiskDecision(approved=True, reason="OK")


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Great-circle distance between two lat/lon points in miles.

    Uses the haversine formula — accurate for the distances we care about
    (hundreds of miles between US cities). For context, Chicago to Detroit
    is ~238 miles, Chicago to Milwaukee is ~91 miles.
    """
    lat1_r, lon1_r = math.radians(lat1), math.radians(lon1)
    lat2_r, lon2_r = math.radians(lat2), math.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return _EARTH_RADIUS_MILES * c


def _within_correlation_radius(city_a: str, city_b: str) -> bool:
    """
    Return True if city_a and city_b are within 300 miles of each other.

    If either city is not in CITY_COORDS, we assume they are NOT correlated
    (fail open — don't incorrectly block a trade due to missing data).
    """
    coords_a = CITY_COORDS.get(city_a)
    coords_b = CITY_COORDS.get(city_b)

    if coords_a is None or coords_b is None:
        if city_a != city_b:
            # Only warn if they're different cities — same city always correlates
            logger.warning(
                "_within_correlation_radius: unknown city %r or %r. "
                "Assuming not correlated.",
                city_a, city_b,
            )
        return city_a == city_b   # only correlate with itself if unknown

    dist = haversine_miles(*coords_a, *coords_b)
    return dist <= _CORRELATION_RADIUS_MILES


def correlated_cities(city: str) -> list[str]:
    """
    Return all cities in CITY_COORDS that are within 300 miles of `city`.
    Includes `city` itself. Useful for logging and debugging.
    """
    if city not in CITY_COORDS:
        logger.warning("correlated_cities: %r not in CITY_COORDS", city)
        return [city]

    return [
        other for other in CITY_COORDS
        if _within_correlation_radius(city, other)
    ]
