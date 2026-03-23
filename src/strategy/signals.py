"""
EV calculation and trade signal generation.

How Kalshi contracts work:
  - Every contract pays $1.00 (100 cents) if it resolves YES, $0 if NO.
  - You buy YES at yes_ask_cents (e.g., 45¢) to win (100 - 45) = 55¢.
  - You buy NO at no_ask_cents (e.g., 52¢) to win (100 - 52) = 48¢.
  - The market's implied probability of YES = yes_ask_cents / 100.

Kalshi fee structure (maker, limit orders only):
  - Fee is charged on WINNINGS, not on cost.
  - We use MAKER_FEE_RATE = 7% of gross profit.
  - Why limit orders? They qualify for maker fees, ~75% cheaper than taker.

Edge calculation:
  EV_yes = p_model * gross_win * (1 - FEE) - (1 - p_model) * cost
  edge_yes = EV_yes / cost

  We only generate a signal when edge >= MIN_EDGE_THRESHOLD (default 8%).
  This 8% threshold is designed to cover the fee + require real disagreement
  with the market price, not just noise.

Signal logic:
  - If model probability >> market implied probability → BUY_YES has edge.
  - If model probability << market implied probability → BUY_NO has edge.
  - Otherwise → HOLD (market price is fair; no edge to exploit).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.config import settings

logger = logging.getLogger(__name__)

# Kalshi maker fee: 7% of gross winnings per contract.
# Why hardcoded here and not in settings? It's a Kalshi platform constant,
# not something we tune. If Kalshi changes their fee schedule, update here.
MAKER_FEE_RATE: float = 0.07

# Signal quality filters — applied inside generate_signal() before any trade is emitted.
#
# MIN_YES_ASK_CENTS: when yes_ask < this, the market has already priced YES as nearly
#   impossible. Our model disagreeing at a 1–14¢ price is almost always noise, not edge.
#   Backtest analysis: BUY_YES at <15¢ had a 3% win rate (–$420 P&L on 0.6% of trades).
#
# MAX_EDGE_CAP: edges above 500% are artifacts from tiny price denominators (1–4¢ cost).
#   The ratio is meaningless at these extremes — the market has already resolved
#   directionally and we are chasing a near-certain loser or a near-zero payout.
MIN_YES_ASK_CENTS: int = 15
MAX_EDGE_CAP: float = 5.0


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class Signal(Enum):
    BUY_YES       = "BUY_YES"        # Our model says YES is underpriced
    BUY_NO        = "BUY_NO"         # Our model says NO is underpriced
    HOLD          = "HOLD"           # No edge above threshold
    GUARANTEED_YES = "GUARANTEED_YES" # Physical observation locks YES (open-upper bracket)
    GUARANTEED_NO  = "GUARANTEED_NO"  # Physical observation locks NO (temp ≥ bracket_high)


@dataclass
class EVResult:
    """
    Full EV breakdown for one side of a market.

    Useful for logging and for understanding why a signal was/wasn't generated.
    """
    side: str              # "YES" or "NO"
    p_model: float         # Our model's probability of this side winning
    p_market: float        # Market's implied probability (ask / 100)
    cost_cents: int        # What we'd pay per contract
    gross_win_cents: int   # Gross profit if we win (before fees)
    net_win_cents: float   # Gross win after subtracting maker fee
    ev_cents: float        # Expected value per contract
    edge: float            # EV / cost — the signal threshold is checked against this
    fee_cents: float       # Fee amount per contract on a win


@dataclass
class TradeSignal:
    """
    The output of generate_signal() — everything needed to size and place a trade.

    ev: the EVResult for the recommended side.
    signal: BUY_YES, BUY_NO, or HOLD.
    ticker: Kalshi market ticker, e.g. "KXTEMP-CHI-2024-0715-73T".
    city: city name (lowercase), used for correlated exposure checks.
    """
    ticker: str
    city: str
    signal: Signal
    ev: Optional[EVResult]      # None when signal is HOLD
    p_model: float              # Our model's bracket probability
    market_yes_ask: int         # Market ask for YES (cents)
    market_no_ask: int          # Market ask for NO (cents)


# ---------------------------------------------------------------------------
# Core calculations
# ---------------------------------------------------------------------------

def calculate_ev(
    p_model: float,
    cost_cents: int,
    payout_cents: int = 100,
    fee_rate: float = MAKER_FEE_RATE,
) -> EVResult:
    """
    Calculate expected value for buying YES at cost_cents.

    Args:
        p_model:      Our model's probability of YES resolving.
        cost_cents:   Price per contract in cents (the ask price).
        payout_cents: Contract payout on win — always 100 on Kalshi.
        fee_rate:     Maker fee as fraction of gross winnings.

    Returns:
        EVResult with full breakdown.

    Why calculate EV this way?
      If we bet 45¢ and win, we get back 100¢ total, so gross profit = 55¢.
      After 7% fee on 55¢ = 3.85¢ fee → net profit = 51.15¢.
      EV = 0.60 * 51.15 - 0.40 * 45 = 30.69 - 18.00 = 12.69¢ per contract.
      Edge = 12.69 / 45 = 0.282 = 28.2% — strong edge.
    """
    if not (0.0 <= p_model <= 1.0):
        raise ValueError(f"p_model must be in [0, 1], got {p_model}")
    if cost_cents <= 0 or cost_cents >= payout_cents:
        raise ValueError(
            f"cost_cents must be between 1 and {payout_cents - 1}, got {cost_cents}"
        )

    p_lose = 1.0 - p_model
    p_market = cost_cents / payout_cents

    gross_win = payout_cents - cost_cents        # profit before fees if we win
    fee = gross_win * fee_rate                   # fee deducted from winnings
    net_win = gross_win - fee                    # actual profit per winning contract

    ev = p_model * net_win - p_lose * cost_cents  # expected profit per contract
    edge = ev / cost_cents                         # edge as fraction of stake

    return EVResult(
        side="YES",
        p_model=p_model,
        p_market=p_market,
        cost_cents=cost_cents,
        gross_win_cents=gross_win,
        net_win_cents=net_win,
        ev_cents=ev,
        edge=edge,
        fee_cents=fee,
    )


def calculate_ev_no(
    p_model_yes: float,
    no_ask_cents: int,
    payout_cents: int = 100,
    fee_rate: float = MAKER_FEE_RATE,
) -> EVResult:
    """
    Calculate expected value for buying NO at no_ask_cents.

    p_model_yes: our model's probability of YES. NO wins when YES loses.
    so p_no = 1 - p_model_yes.
    """
    p_no = 1.0 - p_model_yes
    # Reuse calculate_ev with the NO probability and NO cost
    result = calculate_ev(p_no, no_ask_cents, payout_cents, fee_rate)
    # Relabel the result as NO
    result.side = "NO"
    result.p_model = p_no        # probability of NO winning
    result.p_market = no_ask_cents / payout_cents
    return result


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def generate_signal(
    ticker: str,
    city: str,
    p_model: float,
    yes_ask_cents: int,
    no_ask_cents: int,
    min_edge: Optional[float] = None,
) -> TradeSignal:
    """
    Compare model probability vs market price and return a trade signal.

    Args:
        ticker:        Kalshi market ticker.
        city:          City name (lowercase), used for correlated exposure checks.
        p_model:       Our ensemble probability of YES resolving.
        yes_ask_cents: Current ask price for YES contracts (cents).
        no_ask_cents:  Current ask price for NO contracts (cents).
        min_edge:      Override for MIN_EDGE_THRESHOLD (defaults to settings value).

    Returns:
        TradeSignal with BUY_YES, BUY_NO, or HOLD signal.

    Logic:
        - Calculate EV for both YES and NO.
        - If YES edge >= threshold: BUY_YES.
        - Elif NO edge >= threshold: BUY_NO.
        - If both have edge (rare): pick the higher edge side.
        - Otherwise: HOLD.
    """
    threshold = min_edge if min_edge is not None else settings.MIN_EDGE_THRESHOLD

    ev_yes = calculate_ev(p_model, yes_ask_cents)
    ev_no  = calculate_ev_no(p_model, no_ask_cents)

    # Filter 1: yes_ask below floor — market has already decided.
    # Backtest: BUY_YES at <15¢ was a near-certain loser (3% win rate).
    yes_available = yes_ask_cents >= MIN_YES_ASK_CENTS

    # Filter 2: cap astronomical edge caused by tiny price denominators.
    # edge > 500% means cost is 1–4¢ and the market has resolved directionally;
    # the apparent edge is a ratio artifact, not a real opportunity.
    yes_qualifies = yes_available and threshold <= ev_yes.edge <= MAX_EDGE_CAP
    no_qualifies  = threshold <= ev_no.edge <= MAX_EDGE_CAP

    if yes_qualifies and no_qualifies:
        # Both have edge — pick the higher one. This is very rare and usually
        # indicates a stale or illiquid market. Log it for review.
        logger.warning(
            "generate_signal(%s): BOTH YES and NO have edge "
            "(yes=%.3f, no=%.3f). Picking higher edge side. "
            "Market may be stale — review manually.",
            ticker, ev_yes.edge, ev_no.edge,
        )
        chosen_ev = ev_yes if ev_yes.edge >= ev_no.edge else ev_no
        signal = Signal.BUY_YES if chosen_ev.side == "YES" else Signal.BUY_NO

    elif yes_qualifies:
        signal = Signal.BUY_YES
        chosen_ev = ev_yes

    elif no_qualifies:
        signal = Signal.BUY_NO
        chosen_ev = ev_no

    else:
        signal = Signal.HOLD
        chosen_ev = None

    filter_notes = []
    if not yes_available:
        filter_notes.append(f"yes_ask={yes_ask_cents}¢ < {MIN_YES_ASK_CENTS}¢ floor")
    if ev_yes.edge > MAX_EDGE_CAP:
        filter_notes.append(f"yes_edge={ev_yes.edge:.0%} > {MAX_EDGE_CAP:.0%} cap")
    if ev_no.edge > MAX_EDGE_CAP:
        filter_notes.append(f"no_edge={ev_no.edge:.0%} > {MAX_EDGE_CAP:.0%} cap")
    filter_str = f" [filtered: {'; '.join(filter_notes)}]" if filter_notes else ""

    logger.info(
        "generate_signal(%s): p_model=%.3f, p_market_yes=%.3f, "
        "ev_yes=%.2f¢ (edge=%.3f), ev_no=%.2f¢ (edge=%.3f) → %s%s",
        ticker, p_model, yes_ask_cents / 100,
        ev_yes.ev_cents, ev_yes.edge,
        ev_no.ev_cents, ev_no.edge,
        signal.value, filter_str,
    )

    return TradeSignal(
        ticker=ticker,
        city=city,
        signal=signal,
        ev=chosen_ev,
        p_model=p_model,
        market_yes_ask=yes_ask_cents,
        market_no_ask=no_ask_cents,
    )


# ---------------------------------------------------------------------------
# Guaranteed signal detection
# ---------------------------------------------------------------------------

def check_metar_guarantee(
    temp_f: float,
    bracket_low: float,
    bracket_high: float,
) -> Optional[Signal]:
    """
    Check whether a real-time METAR observation makes one side of a bracket
    market physically certain — no model needed.

    GUARANTEED_NO:
      current_temp_f >= bracket_high means the observed temperature already
      proves the daily high is AT LEAST bracket_high, so it cannot fall in
      [bracket_low, bracket_high).  The NO contract is a 100% lock.

    GUARANTEED_YES:
      current_temp_f >= bracket_low AND bracket has no upper bound (inf).
      The daily high is confirmed at or above bracket_low, so YES is certain.
      Note: current Kalshi B-prefix brackets always have finite upper bounds,
      so this fires only for open-upper brackets if they are ever introduced.

    Returns Signal.GUARANTEED_NO, Signal.GUARANTEED_YES, or None.
    """
    if temp_f >= bracket_high:
        return Signal.GUARANTEED_NO
    if temp_f >= bracket_low and not math.isfinite(bracket_high):
        return Signal.GUARANTEED_YES
    return None
