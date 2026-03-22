"""
Ensemble → bracket probability.

Core idea: instead of assuming temperature follows a normal distribution
(which may not hold in complex weather patterns), we count how many
ensemble members land in a bracket and divide by total members.
This is called an "empirical CDF" approach — we let the model runs
themselves define the distribution rather than imposing a shape on it.

Example:
  31 GFS members predict Chicago highs: [68, 69, 70, 71, 71, 72, 72, 73, ...]
  Bracket: [70, 74)
  Members in bracket: 18 out of 31
  P(high in [70, 74)) = 18/31 = 0.581

Bracket convention (matching Kalshi):
  - Lower bound is INCLUSIVE: temp >= low_f
  - Upper bound is EXCLUSIVE: temp < high_f
  - So bracket [73, 74) means exactly 73°F rounded to nearest integer.
    Use high_f = float('inf') for the "above X" bracket.
    Use low_f = float('-inf') for the "below X" bracket.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class BracketProbability:
    """
    Result of a bracket probability calculation.

    p: probability that the daily high falls in [low_f, high_f). Range [0, 1].
    n_members: total ensemble members used in the calculation.
    n_in_bracket: how many members landed in the bracket.
    member_highs: the daily maximum temperature for each member (°F).
    low_f, high_f: the bracket bounds used.
    """
    p: float
    n_members: int
    n_in_bracket: int
    low_f: float
    high_f: float
    member_highs: list[float] = field(default_factory=list)

    @property
    def mean_high(self) -> float:
        """Ensemble mean of the daily high — useful for sanity-checking."""
        return float(np.mean(self.member_highs)) if self.member_highs else 0.0

    @property
    def std_high(self) -> float:
        """Ensemble spread — larger std = less confident forecast = lower edge."""
        return float(np.std(self.member_highs)) if self.member_highs else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def bracket_probability(
    members_df: pd.DataFrame,
    low_f: float,
    high_f: float,
    target_date: Optional[str] = None,
) -> BracketProbability:
    """
    Compute P(daily high ∈ [low_f, high_f)) from an ensemble forecast DataFrame.

    Args:
        members_df: DataFrame from EnsembleForecast.members_df.
                    Index is DatetimeIndex (UTC), columns are ensemble members,
                    values are hourly temperatures in °F.
        low_f:  Lower bound, inclusive. Use float('-inf') for open lower bound.
        high_f: Upper bound, exclusive. Use float('inf') for open upper bound.
        target_date: ISO date string "YYYY-MM-DD" to filter to a specific day.
                     If None, uses all rows (the full forecast window).

    Returns:
        BracketProbability with probability and supporting statistics.

    Raises:
        ValueError: if members_df is empty or has no numeric columns.
    """
    if members_df.empty:
        raise ValueError("members_df is empty — nothing to compute probability from.")

    df = members_df.copy()

    if target_date is not None:
        # Filter to the requested day (handles both timezone-aware and naive indices)
        date_mask = df.index.normalize() == pd.Timestamp(target_date, tz="UTC")
        df = df[date_mask]
        if df.empty:
            raise ValueError(
                f"No ensemble data for date {target_date!r}. "
                f"Available dates: {sorted(set(members_df.index.normalize().astype(str)))}"
            )

    # Daily maximum: the highest temperature any member reaches across all hours.
    # This models "the daily high" — the value Kalshi temperature markets settle on.
    # axis=0 → max across rows (hours) for each member column.
    member_highs: pd.Series = df.max(axis=0)

    n_members = len(member_highs)
    if n_members == 0:
        raise ValueError("No ensemble members found in DataFrame columns.")

    # Count members whose daily high falls in [low_f, high_f)
    in_bracket = (member_highs >= low_f) & (member_highs < high_f)
    n_in_bracket = int(in_bracket.sum())
    p = n_in_bracket / n_members

    logger.debug(
        "bracket_probability [%.1f, %.1f): %.3f (%d/%d members), "
        "mean_high=%.1f°F, std=%.1f°F",
        low_f, high_f, p, n_in_bracket, n_members,
        member_highs.mean(), member_highs.std(),
    )

    return BracketProbability(
        p=p,
        n_members=n_members,
        n_in_bracket=n_in_bracket,
        low_f=low_f,
        high_f=high_f,
        member_highs=member_highs.tolist(),
    )


def metar_updated_probability(
    member_highs: list[float],
    current_temp_f: float,
    bracket_low: float,
    bracket_high: float,
) -> float:
    """
    Update P(daily high ∈ [bracket_low, bracket_high)) using a real-time
    METAR temperature observation as a lower-bound constraint.

    WHY THIS WORKS
    --------------
    The current temperature is a lower bound on the day's final high: if the
    thermometer reads 74°F right now, the daily high must be ≥ 74°F. This
    eliminates ensemble members that predicted a lower daily high, shifting the
    conditional distribution toward warmer outcomes.

    This is simply Bayesian conditioning on the observation:
        P(high ∈ bracket | high ≥ current_temp)
      = P(high ∈ bracket AND high ≥ current_temp) / P(high ≥ current_temp)
    implemented empirically using the ensemble member highs.

    Special cases
    -------------
    - current_temp ≥ bracket_high: the high has already passed the bracket
      ceiling (high ≥ current_temp ≥ bracket_high). YES cannot win. Returns 0.0.
    - All members filtered (observed temp above all forecasts, which is unusual):
      the ensemble is too low to condition on. Falls back to the unconditional
      probability to avoid returning a misleadingly precise zero.

    Args:
        member_highs:   Daily-high forecast for each ensemble member (°F).
        current_temp_f: Current METAR temperature (°F) — lower bound on daily high.
        bracket_low:    Bracket lower bound, inclusive.
        bracket_high:   Bracket upper bound, exclusive.

    Returns:
        Conditional probability in [0.0, 1.0].
    """
    highs = np.array(member_highs, dtype=float)
    n_total = len(highs)

    if n_total == 0:
        return 0.0

    # Hard constraint: daily high ≥ current_temp ≥ bracket_high → YES is dead.
    if current_temp_f >= bracket_high:
        return 0.0

    # Condition on high ≥ current_temp (eliminate impossible members).
    surviving = highs[highs >= current_temp_f]

    if len(surviving) == 0:
        # All ensemble members predicted a high below what we're currently
        # observing — the forecast is clearly too cold. Fall back to the
        # unconditional probability (computed from all members) rather than
        # returning 0, which would incorrectly signal certainty.
        n_in = int(((highs >= bracket_low) & (highs < bracket_high)).sum())
        logger.debug(
            "metar_updated_probability: all %d members below observed %.1f°F — "
            "returning unconditional probability",
            n_total, current_temp_f,
        )
        return n_in / n_total

    n_in_surviving = int(
        ((surviving >= bracket_low) & (surviving < bracket_high)).sum()
    )
    p_updated = n_in_surviving / len(surviving)

    logger.debug(
        "metar_updated_probability: %.1f°F obs → %d/%d members survive "
        "(%d in bracket [%.1f, %.1f)) → p=%.3f",
        current_temp_f, len(surviving), n_total,
        n_in_surviving, bracket_low, bracket_high, p_updated,
    )
    return p_updated


def bracket_distribution(
    members_df: pd.DataFrame,
    brackets: list[tuple[float, float]],
    target_date: Optional[str] = None,
) -> list[BracketProbability]:
    """
    Compute probabilities for multiple brackets at once.

    Useful for examining the full distribution across all Kalshi market
    brackets for a given city/date — they should roughly sum to 1.0
    (exactly 1.0 if the brackets are exhaustive and non-overlapping).

    Args:
        brackets: List of (low_f, high_f) tuples.

    Returns:
        List of BracketProbability, one per bracket, in input order.
    """
    return [
        bracket_probability(members_df, low_f, high_f, target_date)
        for low_f, high_f in brackets
    ]
