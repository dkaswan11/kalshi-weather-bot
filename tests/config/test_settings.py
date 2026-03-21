"""Tests for settings.py — config loading and validation."""

import os
import importlib
import pytest
from unittest.mock import patch


@pytest.fixture(autouse=True)
def restore_settings():
    """
    Reload settings from the real .env after each test in this file.

    Why needed? Some tests call importlib.reload(settings) with patched env
    vars to verify validation logic. If we don't reload afterwards, the module
    stays in the patched state and pollutes other test modules that import
    settings (e.g. risk_manager checks MAX_SINGLE_BET_CENTS at call time).
    """
    yield
    # Always reload from the real environment after each test
    from src.config import settings as s
    importlib.reload(s)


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
        from src.config import settings as s
        importlib.reload(s)
        with pytest.raises(EnvironmentError, match="MAX_SINGLE_BET_CENTS"):
            s.validate()
