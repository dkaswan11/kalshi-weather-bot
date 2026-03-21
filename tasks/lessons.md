# Lessons Learned

Patterns and mistakes to avoid repeating.
Updated after every correction during development.

---

## 2026-03-21 — Project Start

**Rule**: Always validate position limits in code, not just config.
**Why**: Config can be changed accidentally. Code enforcement is the last line of defense.
**Pattern**: `risk_manager.check_trade()` runs before every order, regardless of config values.

**Rule**: Default mode is always paper. Live requires two explicit gates.
**Why**: Accidental live trading with real money is a catastrophic, irreversible mistake.
**Pattern**: Both `TRADING_MODE=live` in .env AND `--mode live` CLI flag must be set.

**Rule**: Log to SQLite BEFORE sending to the API.
**Why**: If the API call succeeds but the log fails, you have an untracked position.
        If the log succeeds but the API fails, you have a ghost trade — bad but recoverable.
**Pattern**: `paper_trader.execute()` and `live_trader.execute()` both write DB row first.

**Rule**: Limit orders only, no market orders.
**Why**: Maker fees on Kalshi are ~75% cheaper than taker fees. Over many trades this
        significantly impacts profitability. Market orders also have slippage risk.
