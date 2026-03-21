"""
Entry point — python -m src.main --mode paper|live

The --mode flag is a second gate on top of TRADING_MODE in .env.
Both must say "live" before any real orders are placed.
"""

import argparse
import sys
from loguru import logger

from src.config import settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kalshi Weather Bot")
    parser.add_argument(
        "--mode",
        choices=["paper", "live"],
        default="paper",
        help="Trading mode. Defaults to paper (simulated). 'live' places real orders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Double-gate: both .env and --mode flag must agree on live trading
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

    # Validate config — raises EnvironmentError with a clear message if broken
    try:
        settings.validate()
    except EnvironmentError as exc:
        logger.error(f"Configuration error: {exc}")
        sys.exit(1)

    logger.info(f"Kalshi Weather Bot starting — mode={effective_mode.upper()}")
    logger.info(f"Bankroll: ${settings.STARTING_BANKROLL_CENTS / 100:.2f}")
    logger.info(f"Max single bet: ${settings.MAX_SINGLE_BET_CENTS / 100:.2f}")
    logger.info(f"Telegram alerts: {'enabled' if settings.TELEGRAM_ENABLED else 'disabled'}")

    # TODO: wire up data pipeline, strategy, execution loop
    logger.info("Bot initialized. No trading loop implemented yet — scaffold only.")


if __name__ == "__main__":
    main()
