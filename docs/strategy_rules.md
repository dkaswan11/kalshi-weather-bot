# Strategy Rules Reference

> Load this file on demand — not loaded by default.

## EV Calculation

```
EV = P(win) * (payout - cost) - P(lose) * cost
Edge = EV / cost
```

Only trade when `edge >= MIN_EDGE_THRESHOLD` (default 8%).

## Kelly Position Sizing

```
f* = (p * b - q) / b
  where b = net_payout_per_dollar_risked
        p = probability of winning
        q = 1 - p

bet_size = f* * KELLY_FRACTION * current_bankroll
```

KELLY_FRACTION = 0.25 (quarter-Kelly — conservative, reduces variance)

## Risk Limits

| Limit | Value | Enforcement |
|-------|-------|-------------|
| MAX_SINGLE_BET | 5% of bankroll | Before each trade |
| MAX_TOTAL_EXPOSURE | 25% of bankroll | Before each trade |
| MAX_CORRELATED_EXPOSURE | 10% of bankroll | Before each trade |
| DAILY_LOSS_LIMIT | 10% of bankroll | After each trade |
| MAX_DRAWDOWN | 30% from start | After each trade (permanent stop) |

## Correlation Rule

Cities within 300 miles share the same correlated exposure bucket.
Rationale: nearby cities often have the same weather system, so their
outcomes are not independent — treating them as correlated prevents
over-concentration.
