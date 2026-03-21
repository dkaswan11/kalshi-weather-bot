"""
Quarter-Kelly position sizing.

Full Kelly maximizes long-run growth but has brutal drawdowns.
Quarter-Kelly (KELLY_FRACTION=0.25) is a common conservative adjustment
that gives ~75% of Kelly growth with far less variance.

f* = (p * b - q) / b   where b = win_payoff / stake, p = win_prob, q = 1-p
bet_size = f* * KELLY_FRACTION * bankroll
"""

# TODO: implement
