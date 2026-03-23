"""
Settings — loads and validates all environment variables.

Why load from .env instead of hardcoding? So secrets never touch the codebase.
python-dotenv reads the .env file and injects values into os.environ at startup.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (two levels up from this file: src/config/ → root)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")


def _require(key: str) -> str:
    """Get an env var or raise immediately — fail fast, fail loud."""
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is missing or empty. "
            f"Copy .env.example to .env and fill in your values."
        )
    return value


def _get_int(key: str, default: int) -> int:
    """Get an env var as int with a fallback default."""
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise EnvironmentError(f"Environment variable '{key}' must be an integer, got: {raw!r}")


def _get_float(key: str, default: float) -> float:
    """Get an env var as float with a fallback default."""
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise EnvironmentError(f"Environment variable '{key}' must be a float, got: {raw!r}")


# ---------------------------------------------------------------------------
# Kalshi API
# ---------------------------------------------------------------------------

KALSHI_API_KEY_ID: str = _require("KALSHI_API_KEY_ID")

# Private key path — must exist on disk
_raw_key_path = _require("KALSHI_PRIVATE_KEY_PATH")
KALSHI_PRIVATE_KEY_PATH: Path = Path(_raw_key_path)
if not KALSHI_PRIVATE_KEY_PATH.is_absolute():
    KALSHI_PRIVATE_KEY_PATH = (_PROJECT_ROOT / KALSHI_PRIVATE_KEY_PATH).resolve()

# ---------------------------------------------------------------------------
# Trading mode
# ---------------------------------------------------------------------------

_raw_mode = os.getenv("TRADING_MODE", "paper").lower()
if _raw_mode not in ("paper", "live"):
    raise EnvironmentError(f"TRADING_MODE must be 'paper' or 'live', got: {_raw_mode!r}")
TRADING_MODE: str = _raw_mode

# Safety guard: live mode is opt-in only, confirmed at runtime by --mode live flag.
# This constant is checked in main.py before any order is placed.
IS_LIVE: bool = TRADING_MODE == "live"

# ---------------------------------------------------------------------------
# Position limits (all monetary values stored in cents)
# ---------------------------------------------------------------------------

STARTING_BANKROLL_CENTS: int = _get_int("STARTING_BANKROLL_CENTS", 50_000)   # $500.00
MAX_SINGLE_BET_CENTS: int    = _get_int("MAX_SINGLE_BET_CENTS", 2_500)        # $25.00
MAX_TOTAL_EXPOSURE_CENTS: int = _get_int("MAX_TOTAL_EXPOSURE_CENTS", 12_500)  # $125.00
DAILY_LOSS_LIMIT_CENTS: int  = _get_int("DAILY_LOSS_LIMIT_CENTS", 5_000)      # $50.00

# Derived kill-switch thresholds
MAX_DRAWDOWN_CENTS: int = int(STARTING_BANKROLL_CENTS * 0.30)   # 30% drawdown
MIN_BANKROLL_CENTS: int = int(STARTING_BANKROLL_CENTS * 0.70)   # 70% floor

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------

KELLY_FRACTION: float       = _get_float("KELLY_FRACTION", 0.25)       # quarter-Kelly
MIN_EDGE_THRESHOLD: float   = _get_float("MIN_EDGE_THRESHOLD", 0.08)    # 8% edge required

# Liquidity filters — markets that fail these are skipped before any modelling.
# MAX_BID_ASK_SPREAD_CENTS: YES bid-ask spread wider than this → skip.
#   Wide spreads mean low activity and large fill uncertainty.
#   8¢ is chosen to exclude thinly traded markets while allowing normal liquidity.
# MIN_OPEN_INTEREST: open-interest contracts below this → skip.
#   0 = disabled (no minimum enforced). Set >0 to require proven trading activity.
MAX_BID_ASK_SPREAD_CENTS: int = _get_int("MAX_BID_ASK_SPREAD_CENTS", 8)
MIN_OPEN_INTEREST: int        = _get_int("MIN_OPEN_INTEREST", 0)         # 0 = disabled

# Correlated exposure: cities within 300 miles share this cap
MAX_CORRELATED_EXPOSURE_CENTS: int = int(STARTING_BANKROLL_CENTS * 0.10)  # 10%

# ---------------------------------------------------------------------------
# API safety
# ---------------------------------------------------------------------------

KALSHI_READ_RATE_LIMIT: int  = 20   # requests/second (Basic tier)
KALSHI_WRITE_RATE_LIMIT: int = 10   # requests/second (Basic tier)

BACKOFF_SEQUENCE: list[float] = [1.0, 2.0, 4.0, 8.0, 30.0]  # seconds between retries
MAX_CONSECUTIVE_ERRORS: int   = 3    # errors in 5 min → pause + alert
CONNECTION_LOSS_TIMEOUT: int  = 30   # seconds → cancel all open orders

# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------

TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: str   = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_ENABLED: bool  = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)

NWS_USER_AGENT: str = os.getenv(
    "NWS_USER_AGENT", "KalshiWeatherBot/1.0 (configure NWS_USER_AGENT in .env)"
)

# ---------------------------------------------------------------------------
# Adaptive cycle interval
#
# The bot scans at different rates depending on the time of day (ET):
#
#   OVERNIGHT  (00:00 – OVERNIGHT_END_HOUR ET)
#     Long gap: Kalshi weather markets exist but price discovery is slow
#     overnight. Scanning every 15 minutes is sufficient and saves API calls.
#
#   NORMAL     (OVERNIGHT_END_HOUR – PRE_CLOSE_START_HOUR ET)
#     Standard 5-minute cadence: enough time resolution to catch new edges
#     without hammering the API unnecessarily.
#
#   PRE_CLOSE  (PRE_CLOSE_START_HOUR ET – midnight)
#     Short gap: temperature markets approach expiry during the afternoon/
#     evening, prices move quickly as afternoon highs are confirmed, and
#     METAR observations become the dominant signal. 90-second cadence
#     captures these fast-moving windows.
#
# CYCLE_INTERVAL_SECONDS is kept as a backward-compatible override: if set,
# it overrides all three adaptive intervals (useful for testing or users who
# prefer a fixed interval).
# ---------------------------------------------------------------------------

CYCLE_INTERVAL_OVERNIGHT_SECONDS: int = _get_int("CYCLE_INTERVAL_OVERNIGHT_SECONDS", 900)   # 15 min
CYCLE_INTERVAL_NORMAL_SECONDS: int    = _get_int("CYCLE_INTERVAL_NORMAL_SECONDS", 300)       # 5 min
CYCLE_INTERVAL_PRE_CLOSE_SECONDS: int = _get_int("CYCLE_INTERVAL_PRE_CLOSE_SECONDS", 90)    # 90 sec

# ET hour (0-23) boundaries for the three windows.
# OVERNIGHT runs from midnight to OVERNIGHT_END_HOUR.
# NORMAL runs from OVERNIGHT_END_HOUR to PRE_CLOSE_START_HOUR.
# PRE_CLOSE runs from PRE_CLOSE_START_HOUR to midnight.
OVERNIGHT_END_HOUR: int     = _get_int("OVERNIGHT_END_HOUR", 6)    # 6 AM ET
PRE_CLOSE_START_HOUR: int   = _get_int("PRE_CLOSE_START_HOUR", 18) # 6 PM ET

# Backward-compatible override: if set in .env, this single value overrides
# all adaptive intervals. Useful for tests or simple fixed-interval deployments.
CYCLE_INTERVAL_SECONDS: int = _get_int("CYCLE_INTERVAL_SECONDS", 0)  # 0 = use adaptive

# ---------------------------------------------------------------------------
# Guaranteed trade parameters
#
# When a METAR observation makes a market outcome physically certain (e.g.,
# current temperature already exceeds a bracket's upper bound), we skip
# Kelly sizing and use an aggressive fixed fraction of bankroll instead.
# ---------------------------------------------------------------------------

# Fraction of current bankroll to deploy on a guaranteed trade.
# 50% because this is not a probabilistic bet — the outcome is confirmed.
# Still capped by MAX_TOTAL_EXPOSURE_CENTS to protect against edge cases.
GUARANTEED_SIZING_FRACTION: float = _get_float("GUARANTEED_SIZING_FRACTION", 0.50)

# Maximum price (cents) we'll pay for a guaranteed contract.
# At 95¢ we lock in a ~5¢ gross profit (minus 7% fee ≈ 4.6¢ net) per contract.
# Above 95¢ the profit margin is too thin to justify the trade friction.
GUARANTEED_MAX_PRICE_CENTS: int = _get_int("GUARANTEED_MAX_PRICE_CENTS", 95)

# ---------------------------------------------------------------------------
# Threshold-proximity cycle acceleration
#
# When any city's METAR reading is within THRESHOLD_PROXIMITY_F degrees of an
# active bracket threshold AND the market hasn't yet repriced to near-certainty,
# the bot switches to a faster scan interval to catch the guaranteed-trade
# window before the market closes or reprices.
# ---------------------------------------------------------------------------

THRESHOLD_PROXIMITY_F: float = _get_float("THRESHOLD_PROXIMITY_F", 3.0)
THRESHOLD_PROXIMITY_INTERVAL_SECONDS: int = _get_int(
    "THRESHOLD_PROXIMITY_INTERVAL_SECONDS", 30
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DB_PATH: Path   = _PROJECT_ROOT / "data" / "trades.db"
LOG_DIR: Path   = _PROJECT_ROOT / "logs"
CACHE_DIR: Path = _PROJECT_ROOT / "data" / "cache"


def validate() -> None:
    """
    Run all validation checks at startup.
    Call this once in main.py before doing anything else.
    Raises EnvironmentError with a clear message if anything is wrong.
    """
    if IS_LIVE and not KALSHI_PRIVATE_KEY_PATH.exists():
        raise EnvironmentError(
            f"Live mode requires a private key at {KALSHI_PRIVATE_KEY_PATH}. "
            f"File not found."
        )

    if MAX_SINGLE_BET_CENTS > STARTING_BANKROLL_CENTS * 0.05:
        raise EnvironmentError(
            f"MAX_SINGLE_BET_CENTS ({MAX_SINGLE_BET_CENTS}) exceeds 5% of "
            f"STARTING_BANKROLL_CENTS ({STARTING_BANKROLL_CENTS}). "
            f"Reduce MAX_SINGLE_BET_CENTS to {int(STARTING_BANKROLL_CENTS * 0.05)} or less."
        )

    if MAX_TOTAL_EXPOSURE_CENTS > STARTING_BANKROLL_CENTS * 0.25:
        raise EnvironmentError(
            f"MAX_TOTAL_EXPOSURE_CENTS ({MAX_TOTAL_EXPOSURE_CENTS}) exceeds 25% of bankroll. "
            f"Hard limit: {int(STARTING_BANKROLL_CENTS * 0.25)}."
        )

    if not (0.0 < KELLY_FRACTION <= 0.5):
        raise EnvironmentError(
            f"KELLY_FRACTION must be between 0 and 0.5, got {KELLY_FRACTION}."
        )

    if not (0.0 < MIN_EDGE_THRESHOLD < 1.0):
        raise EnvironmentError(
            f"MIN_EDGE_THRESHOLD must be between 0 and 1, got {MIN_EDGE_THRESHOLD}."
        )

    # Create runtime directories if they don't exist
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
