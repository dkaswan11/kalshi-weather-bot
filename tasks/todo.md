# Build Plan — Kalshi Weather Bot

## Phase 0 — Scaffolding (this session)
- [x] Initialize git repo + .gitignore
- [x] Create .env.example
- [x] Create requirements.txt
- [x] Create full src/ directory structure with __init__.py files
- [x] Create tests/ directory mirroring src/
- [x] Implement src/config/settings.py (env loading + validation)
- [x] Create src/main.py entry point
- [x] Create stub files for all modules (with WHY comments)
- [x] Create docs/ placeholder files
- [x] Create project-memory/, tasks/ management files

## Phase 1 — Data Pipeline
- [ ] `src/data/kalshi_client.py` — Kalshi SDK wrapper
  - [ ] RSA-PSS auth initialization
  - [ ] `get_markets(ticker_prefix)` — list active weather markets
  - [ ] `get_orderbook(ticker)` — current bid/ask
  - [ ] `place_limit_order(ticker, side, price, quantity)` — limit orders only
  - [ ] `cancel_order(order_id)`
  - [ ] `get_positions()` — current open positions
  - [ ] Exponential backoff wrapper for all calls
- [ ] `src/data/weather_ensemble.py` — ensemble forecast fetcher
  - [ ] Open-Meteo ensemble API client
  - [ ] HRRR via Herbie (latest available run)
  - [ ] Combine models into ensemble DataFrame
- [ ] `src/data/metar_observer.py` — real-time ASOS data
  - [ ] Fetch latest METAR for a station ID
  - [ ] Parse temperature from METAR string
- [ ] `src/data/nws_afd.py` — AFD parser
  - [ ] Fetch AFD for a NWS office (e.g., LOT for Chicago)
  - [ ] Extract confidence keywords
- [ ] Write tests for all data modules (with mocked HTTP)

## Phase 2 — Strategy Engine
- [ ] `src/strategy/probability.py`
  - [ ] `ensemble_to_bracket_probs(temps, brackets)` — empirical CDF
- [ ] `src/strategy/signals.py`
  - [ ] `calculate_ev(p_win, payout, cost)` → EV in cents
  - [ ] `calculate_edge(ev, cost)` → float
  - [ ] `generate_signal(market, probs)` → TradeSignal or None
- [ ] `src/strategy/position_sizer.py`
  - [ ] `kelly_bet_size(p, b, bankroll)` → cents
- [ ] `src/strategy/risk_manager.py`
  - [ ] `check_trade(signal, portfolio)` → approved/rejected + reason
  - [ ] `check_daily_loss(portfolio)` → halt if exceeded
  - [ ] `check_drawdown(portfolio)` → permanent halt if exceeded
- [ ] Write tests for all strategy modules

## Phase 3 — Execution
- [ ] `src/execution/paper_trader.py`
  - [ ] SQLite schema for trade log
  - [ ] `execute(signal)` — log to DB, return fake fill
- [ ] `src/execution/live_trader.py`
  - [ ] `execute(signal)` — log to DB FIRST, then send to Kalshi
  - [ ] Handle partial fills
  - [ ] Handle API errors with backoff
- [ ] Wire up main.py trading loop (paper mode first)
- [ ] Run paper trading for 1 full cycle without errors

## Phase 4 — Monitoring
- [ ] `src/monitoring/telegram_alerts.py`
  - [ ] `send_trade_alert(signal, fill)`
  - [ ] `send_kill_switch_alert(reason)`
  - [ ] `send_daily_summary(portfolio)`

## Phase 5 — Backtesting
- [ ] `src/backtest/data_loader.py` — historical weather + settlement data
- [ ] `src/backtest/engine.py` — walk-forward backtesting
- [ ] Run backtest on 6 months of data

## Review (fill in after each phase)
- Phase 0 completed: 2026-03-21
