"""
Live execution — places REAL orders on Kalshi.

REQUIRES: --mode live flag at runtime AND TRADING_MODE=live in .env.
Both gates must be open. This is intentional — one accidental flag should
not be enough to start spending real money.

All orders are LIMIT orders only. Market orders are prohibited.
Every order is logged to SQLite BEFORE being sent to the API.
"""

# TODO: implement
