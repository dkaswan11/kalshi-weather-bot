"""
Kalshi API wrapper — authentication, market lookup, order placement.

All order functions use limit orders only (maker fees are ~75% cheaper than taker).
All calls use exponential backoff via _retry().
"""

# TODO: implement


def _retry(fn, *args, **kwargs):
    """Exponential backoff wrapper. Sequence: 1s, 2s, 4s, 8s, 30s."""
    raise NotImplementedError
