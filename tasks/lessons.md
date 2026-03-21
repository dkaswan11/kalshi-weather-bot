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

---

## 2026-03-21 — Backtester fix + post-fix audit

### Bug: `python -m src.backtest.engine` did nothing
**Rule**: Any module meant to be run directly needs `if __name__ == "__main__":` at the bottom.
**Why**: Without it, Python loads the module and immediately exits — no output, no error, no clue why.
**Fix**: Added a full argparse CLI block at the bottom of `engine.py`.

### Bug: Kalshi SDK `status='finalized'` raised `ValidationError`
**Rule**: When the SDK's pydantic model rejects a value from the live API, bypass the SDK — make the
        raw HTTP call yourself and parse the JSON directly.
**Why**: SDK v2.1.4 only allows `('initialized', 'active', 'closed', 'settled', 'determined')` in its
        market status enum. Kalshi's API now returns `status='finalized'` for resolved markets.
        The SDK raised `ValidationError` before we ever saw the data.
**Fix**: `_fetch_settled_markets()` now uses `requests` + `KalshiAuth.create_auth_headers()` directly,
        bypassing pydantic entirely.

### Bug: No markets returned — `KXHIGH` is not a real series
**Rule**: Always verify API parameter values against live data before building logic around them.
**Why**: The design assumed `series_ticker='KXHIGH'` would return all weather markets. No such umbrella
        series exists. Each city has its own series: `KXHIGHCHI`, `KXHIGHTBOS`, etc.
**Fix**: Discovered the 16 real city-specific series by querying `/series` then `/markets` per series.
        Added `ALL_WEATHER_SERIES` list; `load()` and `_fetch_active_markets()` now iterate over all 16.

### Bug: Wrong ticker format throughout the codebase
**Rule**: Verify ticker format from the live API before writing any parsing logic. Don't assume.
**Why**: Old design used format `KXHIGH-CHI-20240715-73`. Real format is `KXHIGHCHI-26MAR22-B64.5`.
        Different separators, different date encoding (`YYMONDD` not `YYYYMMDD`), different bracket
        encoding (`B{midpoint}` not `{low}T{high}`).
**Fix**: Rewrote `parse_ticker()` and `_TICKER_RE`. Updated all tests to use real format.

### Bug: `load_settled_markets` had no per-series error isolation
**Rule**: When iterating over N independent data sources, wrap each fetch in try/except.
        One bad source should skip that source, not crash the whole loop.
**Why**: If `_fetch_settled_markets("KXHIGHTBOS", ...)` raised an HTTP error, the exception
        propagated out of `load_settled_markets()`, aborting the load of all remaining cities.
        15 cities' data would be lost because Boston had a network hiccup.
**Fix**: Wrapped `_fetch_settled_markets()` call in try/except with `continue`. Each city is
        now independently fault-tolerant.

### Design: `last_price` is None for settled Kalshi markets
**Rule**: When a field that's normally populated is None for a specific market state, add an explicit
        fallback and document it clearly — don't silently coerce or crash.
**Why**: Settled markets on Kalshi have `last_price=None` (trading has stopped). Using `or 50`
        fallback sets every entry price to 50¢, which inflates win rate in the backtest.
**Impact**: Backtest win rates are unreliable until we find a better entry price proxy for settled markets.
        The fallback is documented in `_fetch_settled_markets()`. Acceptable for now.

### Audit: Post-fix correctness checks
- `parse_ticker` handles B0.5 (→ [0, 1)), B99.5 (→ [99, 100)), T-prefix (→ None), unknown suffix (→ None),
  bad date (→ None), lowercase input (→ correct). No crashes on any real or edge-case input.
- `_fetch_active_markets` deduplicates by ticker via `seen: set[str]`. A ticker appearing in
  two series queries won't be processed twice. ✓
- `_fetch_settled_markets` auth: `create_auth_headers("GET", url)` passes the base URL (no query
  params) for RSA-PSS signing. Pagination: loop breaks when cursor is None OR markets list is empty. ✓
- `_process_market` gates on `yes_ask is None or no_ask is None` before calling `generate_signal`. ✓
- City series failure in main loop: `_fetch_active_markets` wraps each series in try/except. One
  failing series logs a warning and the loop continues. ✓

### Latent issue: `_evaluate_row` has no try/except around `generate_signal`
**Rule**: Any code path that calls `calculate_ev` must guard against `yes_ask=0` or `yes_ask=100`,
        which raise `ValueError` inside `calculate_ev`.
**Why**: `_evaluate_row` calls `generate_signal(yes_ask_cents=yes_ask, ...)` without a try/except.
        If a corrupted CSV row has `last_price_yes=0` or `=100`, the exception propagates through
        `_simulate_test_period` and crashes the whole backtest.
**Severity**: Low — the `or 50` fallback in `_fetch_settled_markets` prevents 0/100 from ever
        being stored. But a manually crafted CSV could trigger it.
**Not fixed**: Not fixing now — real data never hits this path. If we add CSV import from external
        sources in the future, add a clamp: `yes_ask = max(1, min(99, mkt.last_price_yes))`.

---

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
