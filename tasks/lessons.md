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

---

## 2026-03-21 — Full project audit (post-build)

### Bug: Kalshi `status="active"` is invalid
**Rule**: Use `status="open"` when fetching tradeable markets from Kalshi's API.
**Why**: The valid values are `open`, `closed`, `settled`, `unopened`. Passing `active`
        returns a 400 bad_request error. This caused the main loop to crash on every cycle.
**Fix**: Changed default in `kalshi_client.get_markets()` and the call in `main.py`.

### Bug: Daily summary always showed 0 wins / 0 losses
**Rule**: Never hardcode placeholder values in output paths; always query the real data.
**Why**: `_maybe_send_daily_summary()` had stub code that set `win_count = 0` and
        `loss_count = 0` with a comment saying "TODO: add proper query". The summary
        message was useless — it always showed "0W / 0L" regardless of actual results.
**Fix**: Added `TradeLogger.get_daily_win_loss_counts()` and `get_consecutive_losses()`
        as proper public methods. Removed the private `_conn()` access from `main.py`.

### Bug: Halt flag not checked mid-cycle
**Rule**: Check kill-switch flags between every loop iteration, not just at loop entry.
**Why**: If the drawdown halt was triggered by market #3 in a 10-market cycle,
        markets #4–#10 still executed. A kill switch must be instant.
**Fix**: Added `if self._halt: break` at the top of the market-processing for loop
        in `_run_cycle()`.

### Bug: `execute()` only caught `RuntimeError`, not all exceptions
**Rule**: Use `except Exception` when catching errors from external boundaries (DB,
        network, third-party libs) unless you specifically want to let some errors propagate.
**Why**: `live_trader.execute()` can raise `ApiException` from the Kalshi SDK. Catching
        only `RuntimeError` would let SDK errors propagate uncaught through `_process_market()`,
        reaching the outer `except Exception` in `_run_cycle()` without logging the trade as
        failed in the DB first.
**Fix**: Changed `except RuntimeError` to `except Exception` around the execute() call.

### Design: Hot-loop imports are wasteful
**Rule**: Never put `from module import X` inside a function body if the function is
        called in a tight loop (e.g., once per market per cycle).
**Why**: `_process_market()` had `from src.strategy.risk_manager import CITY_COORDS`
        on every single call. Python caches modules so it doesn't re-read disk, but the
        dict lookup + attribute access still adds up over hundreds of calls per hour.
**Fix**: Moved `CITY_COORDS` to the module-level import at the top of `main.py`.

### Design: Private method access across module boundaries is fragile
**Rule**: If module A needs to query module B's data, add a public method to B.
        Never call `b._private_method()` from a different module.
**Why**: `_count_consecutive_losses()` in `main.py` called `trade_logger._conn()` to
        run raw SQL. This bypassed the logger's public API, silently broke the abstraction,
        and would fail if `_conn()` was ever renamed.
**Fix**: Added `TradeLogger.get_consecutive_losses()` as a public method. The helper
        in `main.py` now delegates to it.

### Audit: Things that were correct and should stay that way
- `check_trade()` is called BEFORE `execute()` — verified at lines 309 → 329.
- Paper trader balance persists in SQLite `state` table, survives restarts.
- All 7 risk checks run in severity order (drawdown → min bankroll → daily loss
  → consecutive losses → single bet → total exposure → correlated exposure).
- All `.env` variables from `.env.example` are used in `settings.py`.
- `send_trade_alert()` is called after every successful fill.
- Zero markets, API timeouts, empty orderbooks, and malformed tickers all handled
  gracefully — cycle continues, errors logged, never crashes.
- `nws_afd.py` is an intentional stub (Phase 2 feature, documented in CLAUDE.md).
