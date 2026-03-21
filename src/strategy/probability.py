"""
Ensemble → bracket probability.

Takes raw model output (list of temperature forecasts from N ensemble members)
and converts it to P(temp falls in bracket X) for each Kalshi market bracket.

Uses empirical CDF from ensemble members rather than assuming a normal distribution.
"""

# TODO: implement
