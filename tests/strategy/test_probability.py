"""
Tests for probability.py — ensemble → bracket probability.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from src.strategy.probability import (
    bracket_probability,
    bracket_distribution,
    metar_updated_probability,
    BracketProbability,
    _kde_bracket_probability,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(member_highs: dict[str, float], date: str = "2024-07-15") -> pd.DataFrame:
    """
    Build a minimal ensemble DataFrame with 4 hours per day.
    member_highs: {member_name: max_temperature} — max will appear at hour 2.
    """
    hours = pd.date_range(f"{date} 00:00", periods=4, freq="h", tz="UTC")
    data = {}
    for member, high in member_highs.items():
        # Put the max at index 2, lower temps at other hours
        data[member] = [high - 3, high - 1, high, high - 2]
    return pd.DataFrame(data, index=hours)


# ---------------------------------------------------------------------------
# bracket_probability
# ---------------------------------------------------------------------------

def test_all_members_in_bracket():
    """P = 1.0 when all members land in the bracket (raw counting)."""
    df = _make_df({"m1": 72.0, "m2": 73.0, "m3": 71.5})
    result = bracket_probability(df, low_f=70.0, high_f=75.0, use_kde=False)
    assert result.p == 1.0
    assert result.n_in_bracket == 3
    assert result.n_members == 3


def test_no_members_in_bracket():
    """P = 0.0 when no members land in the bracket (raw counting)."""
    df = _make_df({"m1": 80.0, "m2": 82.0, "m3": 85.0})
    result = bracket_probability(df, low_f=70.0, high_f=75.0, use_kde=False)
    assert result.p == 0.0
    assert result.n_in_bracket == 0


def test_partial_bracket_probability():
    """P = 6/10 when 6 of 10 members land in the bracket (raw counting)."""
    members = {f"m{i}": 72.0 for i in range(6)}          # 6 in bracket [70, 75)
    members.update({f"m{i+6}": 80.0 for i in range(4)})  # 4 outside
    df = _make_df(members)
    result = bracket_probability(df, low_f=70.0, high_f=75.0, use_kde=False)
    assert result.p == pytest.approx(0.6)
    assert result.n_in_bracket == 6


def test_lower_bound_is_inclusive():
    """Exactly at low_f should be IN the bracket."""
    df = _make_df({"m1": 70.0})
    result = bracket_probability(df, low_f=70.0, high_f=75.0)
    assert result.n_in_bracket == 1


def test_upper_bound_is_exclusive():
    """Exactly at high_f should be OUTSIDE the bracket."""
    df = _make_df({"m1": 75.0})
    result = bracket_probability(df, low_f=70.0, high_f=75.0)
    assert result.n_in_bracket == 0


def test_open_lower_bound():
    """float('-inf') as low_f means 'below high_f'."""
    df = _make_df({"m1": 60.0, "m2": 70.0, "m3": 79.0})
    result = bracket_probability(df, low_f=float("-inf"), high_f=80.0)
    assert result.n_in_bracket == 3


def test_open_upper_bound():
    """float('inf') as high_f means 'above low_f'."""
    df = _make_df({"m1": 90.0, "m2": 85.0, "m3": 70.0})
    result = bracket_probability(df, low_f=85.0, high_f=float("inf"))
    assert result.n_in_bracket == 2   # 90 and 85, not 70


def test_target_date_filters_correctly():
    """target_date should only use data from that specific day."""
    hours_day1 = pd.date_range("2024-07-15 00:00", periods=4, freq="h", tz="UTC")
    hours_day2 = pd.date_range("2024-07-16 00:00", periods=4, freq="h", tz="UTC")
    all_hours = hours_day1.append(hours_day2)

    # Day 1: member high = 73 (in bracket). Day 2: member high = 80 (not in bracket).
    data = {"m1": [73, 72, 73, 71, 80, 79, 80, 78]}
    df = pd.DataFrame(data, index=all_hours)

    result_day1 = bracket_probability(df, low_f=70.0, high_f=75.0, target_date="2024-07-15")
    result_day2 = bracket_probability(df, low_f=70.0, high_f=75.0, target_date="2024-07-16")

    assert result_day1.n_in_bracket == 1
    assert result_day2.n_in_bracket == 0


def test_target_date_not_in_df_raises():
    """Requesting a date not present in the DataFrame should raise ValueError."""
    df = _make_df({"m1": 72.0})
    with pytest.raises(ValueError, match="No ensemble data for date"):
        bracket_probability(df, low_f=70.0, high_f=75.0, target_date="2099-01-01")


def test_empty_dataframe_raises():
    """bracket_probability() raises ValueError on empty input."""
    with pytest.raises(ValueError, match="empty"):
        bracket_probability(pd.DataFrame(), low_f=70.0, high_f=75.0)


def test_mean_high_and_std_high():
    """BracketProbability.mean_high and std_high should be computed correctly."""
    df = _make_df({"m1": 70.0, "m2": 80.0})
    result = bracket_probability(df, low_f=60.0, high_f=90.0)
    assert result.mean_high == pytest.approx(75.0)
    assert result.std_high == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# bracket_distribution
# ---------------------------------------------------------------------------

def test_bracket_distribution_returns_one_per_bracket():
    """bracket_distribution() returns the same number of results as input brackets."""
    df = _make_df({"m1": 72.0, "m2": 75.0, "m3": 80.0})
    brackets = [(70.0, 74.0), (74.0, 78.0), (78.0, 82.0)]
    results = bracket_distribution(df, brackets)
    assert len(results) == 3


def test_bracket_distribution_sums_to_one_for_exhaustive_brackets():
    """Exhaustive, non-overlapping brackets should sum to approximately 1.0."""
    members = {f"m{i}": float(i + 65) for i in range(20)}  # highs from 65 to 84
    df = _make_df(members)
    # Exhaustive brackets covering all possible values
    brackets = [(float("-inf"), 70.0), (70.0, 75.0), (75.0, 80.0), (80.0, float("inf"))]
    results = bracket_distribution(df, brackets)
    total_p = sum(r.p for r in results)
    assert total_p == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# metar_updated_probability
# ---------------------------------------------------------------------------

def test_metar_above_bracket_high_returns_zero():
    """
    If current_temp >= bracket_high, the daily high must be >= bracket_high,
    so it cannot fall in [bracket_low, bracket_high). Always returns 0.0.
    """
    highs = [72.0, 73.0, 74.0, 75.0]  # ensemble: some in bracket, some above
    # current_temp = 74 >= bracket_high = 74 → hard zero
    assert metar_updated_probability(highs, 74.0, 73.0, 74.0) == 0.0


def test_metar_at_bracket_high_returns_zero():
    """Exact equality on the boundary: current_temp == bracket_high → 0.0."""
    highs = [73.5, 73.8, 74.2, 75.0]
    assert metar_updated_probability(highs, 74.0, 73.0, 74.0) == 0.0


def test_metar_well_above_bracket_high_returns_zero():
    """METAR reading several degrees above bracket_high → still 0.0."""
    highs = [72.0, 73.0, 74.0]
    assert metar_updated_probability(highs, 80.0, 73.0, 74.0) == 0.0


def test_metar_filters_low_members_increases_probability():
    """
    10 members predict 70°F (below bracket [73,74)), 10 predict 73.5°F (in bracket).
    p_raw = 0.5 (10/20).
    METAR = 72°F → members with high < 72 are filtered.
      Surviving: 10 with high = 73.5 (all in bracket).
    p_updated = 10/10 = 1.0.
    """
    highs = [70.0] * 10 + [73.5] * 10
    p = metar_updated_probability(highs, 72.0, 73.0, 74.0)
    assert p == pytest.approx(1.0)


def test_metar_filters_high_members_decreases_probability():
    """
    10 members predict 73.5°F (in bracket [73,74)), 10 predict 76°F (above bracket).
    p_raw = 0.5 (10/20).
    METAR = 74.5°F → members with high < 74.5 are filtered.
      Surviving: 10 with high = 76 (above bracket, none in [73, 74)).
    p_updated = 0/10 = 0.0.
    """
    highs = [73.5] * 10 + [76.0] * 10
    p = metar_updated_probability(highs, 74.5, 73.0, 74.0)
    assert p == pytest.approx(0.0)


def test_metar_below_all_members_leaves_probability_unchanged():
    """
    If current_temp is below all member_highs, no filtering occurs.
    The probability should equal the unconditional bracket probability.
    """
    highs = [73.5] * 6 + [76.0] * 4  # p_raw = 0.6
    # current_temp = 60°F → all members survive (all highs > 60)
    p = metar_updated_probability(highs, 60.0, 73.0, 74.0)
    assert p == pytest.approx(0.6)


def test_metar_partial_filtering_correct_ratio():
    """
    20 members: 5 at 70°F, 5 at 73.5°F (in bracket), 10 at 76°F (above bracket).
    p_raw = 5/20 = 0.25.
    METAR = 72°F → filters out the 5 at 70°F.
    Surviving 15: 5 at 73.5 (in bracket), 10 at 76 (above).
    p_updated = 5/15 ≈ 0.333.
    """
    highs = [70.0] * 5 + [73.5] * 5 + [76.0] * 10
    p = metar_updated_probability(highs, 72.0, 73.0, 74.0)
    assert p == pytest.approx(5 / 15)


def test_metar_no_members_returns_unconditional():
    """
    When the observed temp exceeds all ensemble member highs (unusual — ensemble
    is too cold), fall back to the unconditional bracket probability rather than
    returning a misleading 0.
    """
    # All members predict high = 65°F; METAR = 72°F (surprisingly warm day)
    highs = [65.0] * 4  # none in bracket [73, 74) — unconditional p = 0.0
    p = metar_updated_probability(highs, 72.0, 73.0, 74.0)
    # Unconditional: 0/4 = 0.0
    assert p == pytest.approx(0.0)


def test_metar_no_members_in_bracket_but_all_above_returns_original():
    """
    All members at 75°F (above bracket [73,74)), METAR = 76°F > all members.
    Observation > all members → fall back to unconditional = 0.0.
    """
    highs = [75.0] * 10
    p = metar_updated_probability(highs, 76.0, 73.0, 74.0)
    assert p == pytest.approx(0.0)


def test_metar_empty_member_highs_returns_zero():
    """Empty member_highs list should return 0.0 without raising."""
    p = metar_updated_probability([], 72.0, 73.0, 74.0)
    assert p == 0.0


def test_metar_open_upper_bracket():
    """bracket_high = float('inf') — current_temp never reaches it, filtering still works."""
    # Bracket is "above 73°F" — p_raw = 1.0 (all above 73)
    highs = [74.0, 75.0, 76.0]
    # METAR = 74.5 → members with high < 74.5 (i.e. 74.0) are filtered
    # Surviving: 75 and 76. Both in [73, inf). p_updated = 2/2 = 1.0.
    p = metar_updated_probability(highs, 74.5, 73.0, float("inf"))
    assert p == pytest.approx(1.0)


def test_metar_update_is_monotone_with_rising_observation():
    """
    As the current METAR temperature rises, p_updated should be monotone:
    once it exceeds bracket_high it locks to 0.0.
    """
    highs = [70.0, 71.0, 72.0, 73.5, 74.5, 75.0]  # bracket [73, 74): 1 member (73.5)
    # At 60°F: all 6 members survive (all highs >= 60), 1 in bracket → p = 1/6
    p_60 = metar_updated_probability(highs, 60.0, 73.0, 74.0)
    # At 70.5°F: member 70.0 filtered (70 < 70.5), 5 remain, 1 in bracket → p = 1/5
    p_70 = metar_updated_probability(highs, 70.5, 73.0, 74.0)
    # At 74°F (>= bracket_high): hard zero regardless of members
    p_74 = metar_updated_probability(highs, 74.0, 73.0, 74.0)

    assert p_60 == pytest.approx(1 / 6)
    assert p_70 == pytest.approx(1 / 5)
    assert p_74 == 0.0


# ---------------------------------------------------------------------------
# _kde_bracket_probability — unit tests for the KDE helper
# ---------------------------------------------------------------------------

def _highs(values: list[float]) -> np.ndarray:
    return np.array(values, dtype=float)


def test_kde_returns_float_in_0_1():
    """KDE result is always in [0, 1]."""
    highs = _highs([70.0, 71.0, 72.0, 73.0, 74.0, 75.0])
    p = _kde_bracket_probability(highs, 71.0, 74.0)
    assert p is not None
    assert 0.0 <= p <= 1.0


def test_kde_members_clustered_in_bracket_gives_high_probability():
    """
    31 members tightly clustered at 72.5°F inside bracket [70, 75).
    KDE should give a probability close to 1.0 — essentially all the
    fitted density mass lies well within the bracket.
    """
    highs = _highs([72.5 + i * 0.05 for i in range(31)])  # spread ~1.5°F
    p = _kde_bracket_probability(highs, 70.0, 75.0)
    assert p is not None
    assert p >= 0.90


def test_kde_members_far_from_bracket_gives_low_probability():
    """
    31 members at ~85°F, bracket is [70, 75). Almost zero KDE mass in bracket.
    """
    highs = _highs([84.5 + i * 0.05 for i in range(31)])
    p = _kde_bracket_probability(highs, 70.0, 75.0)
    assert p is not None
    assert p <= 0.05


def test_kde_falls_back_on_single_member():
    """KDE requires at least 2 members — returns None for 1 member."""
    p = _kde_bracket_probability(_highs([72.0]), 70.0, 75.0)
    assert p is None


def test_kde_falls_back_on_empty_array():
    """KDE returns None for empty array (fewer than 2 members)."""
    p = _kde_bracket_probability(_highs([]), 70.0, 75.0)
    assert p is None


def test_kde_falls_back_on_zero_variance():
    """All identical members → zero std → KDE returns None, use raw counting."""
    highs = _highs([72.0] * 31)
    p = _kde_bracket_probability(highs, 70.0, 75.0)
    assert p is None


def test_kde_handles_open_upper_bound():
    """bracket_probability with high_f=inf uses large finite substitute."""
    highs = _highs([80.0 + i * 0.5 for i in range(20)])
    p = _kde_bracket_probability(highs, 79.0, float("inf"))
    assert p is not None
    assert p >= 0.90  # most members are above 79°F


def test_kde_handles_open_lower_bound():
    """bracket_probability with low_f=-inf uses large finite substitute."""
    highs = _highs([65.0 + i * 0.5 for i in range(20)])
    p = _kde_bracket_probability(highs, float("-inf"), 80.0)
    assert p is not None
    assert p >= 0.90  # all members are below 75°F, well within (-inf, 80)


def test_kde_close_to_raw_for_unimodal_realistic_ensemble():
    """
    For a realistic unimodal ensemble (30 members, std ~3°F), the KDE probability
    should be close to the raw member count — within 10 percentage points.

    This is the key property: KDE smooths the estimate but doesn't move it far
    from the empirical fraction.
    """
    rng = np.random.default_rng(42)
    # 30 members, mean 73°F, std 3°F — half expected in [70, 75)
    highs_raw = rng.normal(73.0, 3.0, 30)
    highs = _highs(highs_raw.tolist())
    df = _make_df({f"m{i}": float(v) for i, v in enumerate(highs_raw)})

    result_raw = bracket_probability(df, 70.0, 75.0, use_kde=False)
    result_kde = bracket_probability(df, 70.0, 75.0, use_kde=True)

    assert result_kde.kde_used is True
    # KDE and raw estimates should be close
    assert abs(result_kde.p - result_raw.p) <= 0.10


def test_kde_flag_is_false_when_use_kde_false():
    """kde_used should be False when use_kde=False is passed."""
    df = _make_df({"m1": 72.0, "m2": 73.0, "m3": 71.5})
    result = bracket_probability(df, 70.0, 75.0, use_kde=False)
    assert result.kde_used is False


def test_kde_flag_is_true_when_kde_succeeds():
    """kde_used should be True when KDE runs successfully."""
    # Need enough distinct members for KDE to succeed (≥2, nonzero variance)
    df = _make_df({"m1": 72.0, "m2": 73.0, "m3": 71.5})
    result = bracket_probability(df, 70.0, 75.0, use_kde=True)
    assert result.kde_used is True


def test_kde_n_in_bracket_is_always_raw_count():
    """
    n_in_bracket in the result is always the raw discrete count,
    regardless of whether KDE was used. This is the 'ground truth' member count
    that callers (like the METAR updater) depend on.
    """
    members = {f"m{i}": 72.0 for i in range(6)}
    members.update({f"m{i+6}": 80.0 for i in range(4)})
    df = _make_df(members)
    result = bracket_probability(df, 70.0, 75.0, use_kde=True)
    # Raw count is always exactly 6/10, regardless of KDE p value
    assert result.n_in_bracket == 6
    assert result.n_members == 10
