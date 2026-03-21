"""
Kill switches + exposure limits.

Checks that are run BEFORE every trade:
- Single-bet size ≤ MAX_SINGLE_BET_CENTS
- Total open exposure ≤ MAX_TOTAL_EXPOSURE_CENTS
- Correlated exposure (cities within 300 miles) ≤ MAX_CORRELATED_EXPOSURE_CENTS
- Daily P&L loss ≤ DAILY_LOSS_LIMIT_CENTS
- Total drawdown from starting bankroll ≤ MAX_DRAWDOWN_CENTS (permanent stop)

Any breach → reject trade + log reason. Drawdown breach → halt all trading.
"""

# TODO: implement
