"""
Simulated execution — default trading mode.

Mirrors the live trader's interface exactly so strategy code doesn't know
which executor it's talking to. Logs all decisions to SQLite.

Paper trades use real market prices but do NOT send orders to Kalshi.
"""

# TODO: implement
