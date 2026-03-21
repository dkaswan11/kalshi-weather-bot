"""
Quarter-Kelly position sizing.

Why Kelly at all?
  Kelly criterion is a formula that tells you what fraction of your bankroll
  to bet on a favorable outcome to maximize long-run growth. Betting more
  than Kelly leads to ruin; betting less is "too cautious" but much safer.

Why quarter-Kelly?
  Full Kelly has brutal variance — swings of 30-50% bankroll are common.
  Quarter-Kelly (f* × 0.25) gives roughly 75% of the long-run growth rate
  with far smaller drawdowns. Most professional sports bettors use 1/4 to 1/2 Kelly.

The formula:
  f* = (p * b - q) / b
    p = probability of winning
    q = 1 - p (probability of losing)
    b = net profit per dollar staked (net_win_cents / cost_cents)

  bet_fraction = f* * KELLY_FRACTION   (KELLY_FRACTION = 0.25)
  bet_size_cents = bet_fraction * live_bankroll_cents

CRITICAL: We use the LIVE balance from Kalshi API — not STARTING_BANKROLL_CENTS.
  Why? The position size should reflect what you actually have right now.
  If you've grown from $500 to $600, you can take slightly larger positions.
  If you've shrunk to $420, you must bet smaller to protect against ruin.
  STARTING_BANKROLL_CENTS is only used in risk_manager for the drawdown kill switch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from src.config import settings

if TYPE_CHECKING:
    # Import only for type hints — avoids circular imports.
    from src.data.kalshi_client import KalshiClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class SizingResult:
    """
    Output of compute_bet_size().

    bet_cents:        Recommended bet in cents after Kelly + all caps.
    kelly_fraction:   The raw f* value (before KELLY_FRACTION multiplier).
    kelly_bet_cents:  Bet size from Kelly formula before MAX_SINGLE_BET cap.
    live_bankroll:    The bankroll used in the calculation (live balance).
    cap_reason:       Why the bet was capped, if it was ("max_single_bet" or None).
    """
    bet_cents: int
    kelly_fraction: float
    kelly_bet_cents: int
    live_bankroll: int
    cap_reason: Optional[str]


# ---------------------------------------------------------------------------
# Pure Kelly math — no I/O, fully testable
# ---------------------------------------------------------------------------

def kelly_fraction(p_win: float, b: float) -> float:
    """
    Compute the optimal Kelly fraction f*.

    Args:
        p_win: probability of winning the bet.
        b:     net odds = (net profit per contract) / (cost per contract).
               Example: buy YES at 45¢, net win = 51.15¢ → b = 51.15 / 45 = 1.137

    Returns:
        f* in range [0, 1]. Returns 0 if the bet has no edge (f* would be negative).

    Derivation of the formula:
        Kelly maximises E[log(wealth)].
        The solution is f* = (p*b - q) / b = (p*b - (1-p)) / b.
        When f* ≤ 0, the bet has negative EV — we set it to 0 (don't bet).
    """
    if p_win <= 0 or b <= 0:
        return 0.0
    q = 1.0 - p_win
    f_star = (p_win * b - q) / b
    return max(0.0, f_star)


def compute_bet_size(
    p_win: float,
    b: float,
    live_bankroll_cents: int,
    kelly_fraction_override: Optional[float] = None,
    max_single_bet_override: Optional[int] = None,
) -> SizingResult:
    """
    Compute the recommended bet size in cents.

    Args:
        p_win:                 Probability of winning (from ensemble model).
        b:                     Net odds per dollar staked (net_win / cost).
        live_bankroll_cents:   Current account balance from Kalshi API.
        kelly_fraction_override: Override KELLY_FRACTION from settings (for testing).
        max_single_bet_override: Override MAX_SINGLE_BET_CENTS from settings (for testing).

    Returns:
        SizingResult with the final bet size and intermediate values.

    Note: this function only applies the single-bet cap. Total exposure and
    correlated exposure caps are enforced by risk_manager.check_trade().
    """
    kf = kelly_fraction_override if kelly_fraction_override is not None else settings.KELLY_FRACTION
    max_bet = max_single_bet_override if max_single_bet_override is not None else settings.MAX_SINGLE_BET_CENTS

    f_star = kelly_fraction(p_win, b)
    raw_kelly_cents = int(f_star * kf * live_bankroll_cents)

    cap_reason = None
    if raw_kelly_cents > max_bet:
        final_bet = max_bet
        cap_reason = "max_single_bet"
    else:
        final_bet = raw_kelly_cents

    # Minimum meaningful bet: 1 cent. If Kelly says 0, we bet nothing.
    final_bet = max(0, final_bet)

    logger.debug(
        "compute_bet_size: p_win=%.3f, b=%.3f, bankroll=%d¢ → "
        "f*=%.4f, kelly_bet=%d¢, final=%d¢ (cap=%s)",
        p_win, b, live_bankroll_cents,
        f_star, raw_kelly_cents, final_bet, cap_reason,
    )

    return SizingResult(
        bet_cents=final_bet,
        kelly_fraction=f_star,
        kelly_bet_cents=raw_kelly_cents,
        live_bankroll=live_bankroll_cents,
        cap_reason=cap_reason,
    )


def compute_bet_size_live(
    p_win: float,
    b: float,
    kalshi_client: "KalshiClient",
) -> SizingResult:
    """
    Fetch live balance from Kalshi API, then compute bet size.

    This is what the main trading loop should call. The live balance is
    fetched fresh each time so position sizing always reflects current reality.

    Args:
        p_win:         Probability of winning.
        b:             Net odds per dollar staked.
        kalshi_client: Authenticated KalshiClient to call get_balance().
    """
    live_balance = kalshi_client.get_balance()
    logger.info(
        "compute_bet_size_live: fetched live balance = %d¢ ($%.2f)",
        live_balance, live_balance / 100,
    )
    return compute_bet_size(p_win, b, live_bankroll_cents=live_balance)


# ---------------------------------------------------------------------------
# Convenience: net_odds helper
# ---------------------------------------------------------------------------

def net_odds_from_ev(net_win_cents: float, cost_cents: int) -> float:
    """
    Convert net_win_cents and cost_cents into the 'b' term for Kelly.

    Args:
        net_win_cents: net profit per contract after fees (from EVResult.net_win_cents).
        cost_cents:    cost per contract (the ask price).

    Returns:
        b = net_win_cents / cost_cents.
    """
    if cost_cents <= 0:
        raise ValueError(f"cost_cents must be > 0, got {cost_cents}")
    return net_win_cents / cost_cents
