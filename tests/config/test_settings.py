"""Tests for settings.py — config loading and validation."""

import os
import pytest
from unittest.mock import patch


def test_validate_passes_with_valid_config(tmp_path):
    """validate() should succeed when all values are within limits."""
    key_file = tmp_path / "kalshi_private.pem"
    key_file.touch()

    env = {
        "KALSHI_API_KEY_ID": "test-key-id",
        "KALSHI_PRIVATE_KEY_PATH": str(key_file),
        "TRADING_MODE": "paper",
        "STARTING_BANKROLL_CENTS": "50000",
        "MAX_SINGLE_BET_CENTS": "2500",
        "MAX_TOTAL_EXPOSURE_CENTS": "12500",
        "DAILY_LOSS_LIMIT_CENTS": "5000",
        "KELLY_FRACTION": "0.25",
        "MIN_EDGE_THRESHOLD": "0.08",
    }

    with patch.dict(os.environ, env, clear=False):
        # Re-import after patching env to pick up new values
        import importlib
        from src.config import settings as s
        importlib.reload(s)
        s.validate()  # should not raise


def test_max_single_bet_exceeds_5_percent_raises():
    """validate() should raise if MAX_SINGLE_BET_CENTS > 5% of bankroll."""
    env = {
        "KALSHI_API_KEY_ID": "test",
        "KALSHI_PRIVATE_KEY_PATH": "/tmp/fake.pem",
        "TRADING_MODE": "paper",
        "STARTING_BANKROLL_CENTS": "50000",
        "MAX_SINGLE_BET_CENTS": "9999",   # > 5% of 50000 (2500)
        "MAX_TOTAL_EXPOSURE_CENTS": "12500",
    }
    with patch.dict(os.environ, env, clear=False):
        import importlib
        from src.config import settings as s
        importlib.reload(s)
        with pytest.raises(EnvironmentError, match="MAX_SINGLE_BET_CENTS"):
            s.validate()
