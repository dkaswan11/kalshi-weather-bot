
# Kalshi Weather Bot
## Developer

Learning through building. Prefers understanding WHY before HOW. Uses Windows 11 + WSL2 Ubuntu + VS Code with WSL extension for this project. Claude Code builds everything; Beast guides, reviews, and learns.

## Project

**Kalshi Weather Bot** — trades temperature prediction markets using ensemble weather model data



## Tech Stack
- Python 3.12, WSL2 Ubuntu, VS Code
- Kalshi API via `kalshi_python_sync` SDK (RSA-PSS auth)
- Weather data: Open-Meteo ensemble API, HRRR via Herbie, NWS API, METAR via aviationweather.gov
- Storage: SQLite for trade logs and market data
- Monitoring: python-telegram-bot for alerts
## Project Structure
```
kalshi-weather-bot/
├── CLAUDE.md # This file
├── CURRENT_TASK.md # Session-specific state (update every session)
├── tasks/
│ ├── todo.md # Checkable task list
│ └── lessons.md # Mistakes and patterns learned
├── project-memory/
│ ├── handoff.md # Cross-session handoff summary
│ └── summary-log.md # One-line session entries
├── src/
│ ├── config/settings.py # Env var loading + validation
│ ├── data/
│ │ ├── kalshi_client.py # Kalshi API wrapper
│ │ ├── weather_ensemble.py # Open-Meteo + HRRR + ECMWF
│ │ ├── metar_observer.py # Real-time ASOS station data
│ │ └── nws_afd.py # Area Forecast Discussion parser
│ ├── strategy/
│ │ ├── probability.py # Ensemble → bracket probability
│ │ ├── signals.py # EV calculation + trade signals
│ │ ├── position_sizer.py # Quarter-Kelly implementation
│ │ └── risk_manager.py # Kill switches + exposure limits
│ ├── execution/
│ │ ├── paper_trader.py # Simulated execution (DEFAULT)
│ │ └── live_trader.py # Real execution (REQUIRES --mode live)
│ ├── backtest/
│ │ ├── engine.py # Walk-forward backtesting
│ │ └── data_loader.py # Historical data fetcher + cache
│ └── monitoring/
│ └── telegram_alerts.py # Trade alerts + daily P&L
├── tests/ # Mirrors src/ structure
├── .env # API keys (NEVER commit)
├── .env.example # Template with all required vars
├── .gitignore
└── requirements.txt

```
## Commands
```bash
source .venv/bin/activate
pytest tests/ -v # Run all tests
python -m src.main --mode paper # Paper trading (DEFAULT)
python -m src.main --mode live # Live trading (DANGEROUS)
python -m src.backtest.engine # Run backtests

```
## Agent Docs (load on demand, not by default)
- `docs/kalshi_api.md` — SDK patterns, auth flow, rate limits, weather ticker format
- `docs/weather_models.md` — HRRR/GFS/ECMWF update schedules, API endpoints, parsing
- `docs/strategy_rules.md` — EV thresholds, Kelly parameters, risk limits
---
## SAFETY RULES — MANDATORY, NEVER OVERRIDE
### Money Protection
- **NEVER** hardcode API keys, private keys, or secrets anywhere
- Load ALL secrets from `.env` via `python-dotenv`
- **NEVER** commit `.env`, `*.pem`, or any file containing keys
- Default trading mode MUST be `paper` — live mode requires explicit `--mode live` flag
- **Log every trade decision BEFORE executing** — write to SQLite + console
- All order placement functions MUST have try/except with error logging
- **NEVER** place market orders — limit orders only (maker fees are 75% cheaper)
### Position Limits (Kalshi — enforced in code, not just config)
- `MAX_SINGLE_BET`: 5% of bankroll ($25 on $500)
- `MAX_TOTAL_EXPOSURE`: 25% of bankroll ($125 on $500)
- `MAX_CORRELATED_EXPOSURE`: 10% of bankroll (cities within 300 miles)
- `MIN_EDGE_THRESHOLD`: 0.08 (8% edge after fees required to trade)
- `KELLY_FRACTION`: 0.25 (quarter-Kelly)
- `DAILY_LOSS_LIMIT`: 10% of bankroll → stop all trading for the day
- `MAX_DRAWDOWN`: 30% of starting bankroll → stop all trading permanently
- `MIN_BANKROLL_TO_TRADE`: 70% of starting bankroll ($350 on $500)
### API Safety
- All API calls: try/except with exponential backoff (1s, 2s, 4s, 8s, max 30s)
- Rate limit awareness: 20 reads/sec, 10 writes/sec on Kalshi Basic tier
- Connection loss > 30 seconds → cancel all open orders
- 3+ consecutive API errors in 5 minutes → pause trading, send Telegram alert
---
## Git & GitHub Workflow
### Repository Setup
- Remote: `origin` → Beast's GitHub (repo name: `kalshi-weather-bot`)
- Beast creates the GitHub repo manually before first push
- Main branch: `main` — always deployable, never broken
- Dev branch: `dev` — all active work happens here
- Feature branches: `feature/{short-description}` off `dev` for major new modules
### Initial Repo Setup (run once after project scaffolding)
```bash
git init
git checkout -b main
git add -A
git commit -m "feat: initial project scaffolding"
git remote add origin [https://github.com/dkaswan11/kalshi-weather-bot.git](https://github.com/dkaswan11/kalshi-weather-bot.git)
git push -u origin main
git checkout -b dev
git push -u origin dev

```
### When to Commit
- After completing any checkable item in `tasks/todo.md`
- After passing `pytest tests/ -v` with no failures
- After any working milestone (new module, bug fix, config change)
- **NEVER** commit broken code to `main`
- **NEVER** commit `.env`, `*.pem`, `__pycache__/`, `.venv/`, or `*.db` files
### Commit Message Format
```
type: short description

# Types:
# feat: new feature or module
# fix: bug fix
# refactor: code restructure without behavior change
# test: adding or updating tests
# docs: documentation changes
# config: environment, dependencies, CI changes
# safety: risk management or kill switch changes

```
### Commit Flow (do this every time)
```bash
git add -A
git status # ALWAYS review staged files before committing
git diff --cached # Scan for secrets, .env content, key files
git commit -m "type: description"

```
### When to Push
- Push `dev` after every successful working session
- Push `main` only when:
1. All tests pass on `dev`
2. Paper trading runs without errors for at least 1 full cycle
3. Beast explicitly says "merge to main" or "push to main"
- Standard push: `git push origin dev`
- Main push (Beast-approved only): `git checkout main && git merge dev && git push origin main && git checkout dev`
### When to Create Feature Branches
- `feature/data-pipeline` — weather data fetching system
- `feature/strategy-engine` — probability estimation + signal generation
- `feature/backtester` — walk-forward backtesting system
- `feature/live-execution` — paper and live trading execution
- Create: `git checkout -b feature/xyz dev`
- Merge back: `git checkout dev && git merge feature/xyz && git branch -d feature/xyz`
### .gitignore (create during project init — CRITICAL)
```
.env
*.pem
keys/
*.db
__pycache__/
.venv/
*.pyc
.pytest_cache/
data/cache/
logs/
*.log
.DS_Store
node_modules/

```
### Pre-Push Safety Check (run before EVERY push)
```bash
grep -rn "KALSHI\|api_key\|private_key\|secret\|password\|token=" --include="*.py" src/
# If ANY hardcoded values found → FIX before pushing

```
---
## Operating Rules
### Plan Mode Default
- Enter plan mode for ANY non-trivial task (3+ steps or architectural decisions)
- If something goes sideways, STOP and re-plan — do not keep pushing
- Write detailed specs upfront to reduce ambiguity
### Verification Before Done
- Never mark a task complete without proving it works
- Run `pytest tests/ -v` after every implementation session
- Run `grep -r "hardcoded\|sk-\|secret\|password" src/` to check for leaked secrets
- Ask: "Would a staff engineer approve this for a system handling real money?"
### Autonomous Bug Fixing
- When given a bug report: just fix it, don't ask for hand-holding
- Point at logs, errors, failing tests → then resolve them
### Self-Improvement Loop
- After ANY correction from Beast: update `tasks/lessons.md` with the pattern
- Write rules to prevent the same mistake
- Review `tasks/lessons.md` at session start
### Communication Style
- Beast is learning Python through this project — explain non-obvious code briefly
- When introducing a new concept (decorators, async, generators, etc.), add a 1-line comment
- Keep explanations simple but not dumbed down
- If Beast asks "why", answer the mechanism, not just the procedure
### Task Management
- Plan First: Write plan to `tasks/todo.md` with checkable items
- Check in before starting implementation
- Mark items complete as you go
- High-level summary at each step
- Add review section to `tasks/todo.md` after completion
### Core Principles
- **Simplicity First**: Make every change as simple as possible
- **No Laziness**: Find root causes. No temporary fixes.
- **Minimal Impact**: Changes should only touch what is necessary
- **No Over-Engineering**: Skip elegance for simple, obvious fixes
---
## Graceful Session End & Handoff

When context is getting full OR after completing a major task:
1. Stop working
2. Summarize: what was completed, current state, key decisions, next steps
3. Commit current work:
    ```bash
    git add -A && git commit -m "wip: session checkpoint — [brief description]"git push origin dev

    ```
4. Update `CURRENT_TASK.md` with session state
5. Update `project-memory/handoff.md`:
    ```markdown
    # Handoff Summary — [Date]## Project Goal## What Was Completed This Session## Key Files Changed## Current Project State## Open Issues or Blockers## Next Steps

    ```
6. Append one-line entry to `project-memory/summary-log.md`
7. Ask Beast: "Session nearing limit. Ready to /compact?"
---
## .env.example
```
# Kalshi API
KALSHI_API_KEY_ID=
KALSHI_PRIVATE_KEY_PATH=./keys/kalshi_private.pem

# Trading Configuration
TRADING_MODE=paper
STARTING_BANKROLL_CENTS=50000
MAX_SINGLE_BET_CENTS=2500
MAX_TOTAL_EXPOSURE_CENTS=12500
DAILY_LOSS_LIMIT_CENTS=5000
KELLY_FRACTION=0.25
MIN_EDGE_THRESHOLD=0.08

# Monitoring
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# NWS API (no key needed, but good practice to identify yourself)
NWS_USER_AGENT=KalshiWeatherBot/1.0 (your@email.com)

```