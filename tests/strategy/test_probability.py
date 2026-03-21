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
    BracketProbability,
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
    """P = 1.0 when all members land in the bracket."""
    df = _make_df({"m1": 72.0, "m2": 73.0, "m3": 71.5})
    result = bracket_probability(df, low_f=70.0, high_f=75.0)
    assert result.p == 1.0
    assert result.n_in_bracket == 3
    assert result.n_members == 3


def test_no_members_in_bracket():
    """P = 0.0 when no members land in the bracket."""
    df = _make_df({"m1": 80.0, "m2": 82.0, "m3": 85.0})
    result = bracket_probability(df, low_f=70.0, high_f=75.0)
    assert result.p == 0.0
    assert result.n_in_bracket == 0


def test_partial_bracket_probability():
    """P = 6/10 when 6 of 10 members land in the bracket."""
    members = {f"m{i}": 72.0 for i in range(6)}          # 6 in bracket [70, 75)
    members.update({f"m{i+6}": 80.0 for i in range(4)})  # 4 outside
    df = _make_df(members)
    result = bracket_probability(df, low_f=70.0, high_f=75.0)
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
