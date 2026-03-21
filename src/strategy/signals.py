"""
EV calculation + trade signal generation.

Expected Value (EV) = P(win) * profit_per_contract - P(lose) * cost_per_contract
Edge = EV / cost_per_contract

Only generate a signal when edge > MIN_EDGE_THRESHOLD (default 8%).
"""

# TODO: implement
