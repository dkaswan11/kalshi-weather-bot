# Setup Guide — Kalshi Weather Bot

Everything you need to configure and run the bot, from a fresh clone to first
paper-trading cycle.

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.12+ | Check with `python3 --version` |
| WSL2 Ubuntu | any | Windows users only — native Linux/macOS also works |
| Kalshi account | — | Must be approved for API access |
| Git | any | Already installed on most systems |

---

## Step 1 — Clone and create the virtual environment

```bash
git clone https://github.com/dkaswan11/kalshi-weather-bot.git
cd kalshi-weather-bot

python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS/WSL
# .venv\Scripts\activate           # Windows CMD (not recommended)

pip install -r requirements.txt
```

---

## Step 2 — Get your Kalshi API credentials

The bot authenticates with RSA-PSS signing — no username/password is ever sent
over the wire. You need two things from the Kalshi dashboard:

### 2a. Generate an API key pair on Kalshi

1. Log in at [kalshi.com](https://kalshi.com).
2. Go to **Settings → API Keys → Create new key**.
3. Download the private key file (`.pem`). **You only get one chance to download it.**
4. Copy the **Key ID** shown on screen (a UUID string like `abc123...`).

### 2b. Store the private key

```bash
mkdir -p keys
cp ~/Downloads/kalshi_private.pem keys/kalshi_private.pem
chmod 600 keys/kalshi_private.pem   # restrict permissions
```

> **Never commit `keys/` to git.** It is already in `.gitignore`.

---

## Step 3 — Create and fill in `.env`

```bash
cp .env.example .env
```

Open `.env` in your editor and fill in every value:

```
# ── REQUIRED ──────────────────────────────────────────────────────────────────

# Your Kalshi API Key ID (UUID from the dashboard)
KALSHI_API_KEY_ID=your-key-id-here

# Path to your RSA private key file
KALSHI_PRIVATE_KEY_PATH=./keys/kalshi_private.pem

# ── TRADING MODE ──────────────────────────────────────────────────────────────

# paper = simulated trades, no real money (safe default)
# live  = real orders on Kalshi — requires BOTH this AND --mode live on the CLI
TRADING_MODE=paper

# ── POSITION LIMITS (in cents — $1.00 = 100) ──────────────────────────────────

# Your actual account balance in cents. E.g. $500 = 50000.
# Used to calculate Kelly bet sizes and risk limits.
STARTING_BANKROLL_CENTS=50000

# Maximum single bet. Hard limit: 5% of bankroll. ($25 on $500)
MAX_SINGLE_BET_CENTS=2500

# Maximum total open exposure at once. Hard limit: 25% of bankroll. ($125 on $500)
MAX_TOTAL_EXPOSURE_CENTS=12500

# Daily loss limit. Bot stops all trading for the day if hit. ($50 on $500)
DAILY_LOSS_LIMIT_CENTS=5000

# ── STRATEGY PARAMETERS ───────────────────────────────────────────────────────

# Fraction of full Kelly bet to place. 0.25 = quarter-Kelly (recommended).
# Lower = more conservative. Never set above 0.5.
KELLY_FRACTION=0.25

# Minimum edge (after fees) required to place a trade. 0.08 = 8%.
# Lower = more trades but lower quality. 0.08 is a reasonable conservative floor.
MIN_EDGE_THRESHOLD=0.08

# ── LIQUIDITY FILTERS ─────────────────────────────────────────────────────────

# Skip markets where YES bid-ask spread exceeds this (cents). Default: 8.
# Wide spreads mean thin markets and poor fills.
MAX_BID_ASK_SPREAD_CENTS=8

# Skip markets with fewer than this many contracts of open interest.
# 0 = disabled (no minimum). Increase if you want proven liquidity only.
MIN_OPEN_INTEREST=0

# ── MONITORING (optional but recommended) ─────────────────────────────────────

# Get these from @BotFather on Telegram:
#   1. Message @BotFather → /newbot → follow prompts → copy the token
#   2. Start your bot in Telegram, then visit:
#      https://api.telegram.org/bot<TOKEN>/getUpdates
#      to find your chat_id
# Leave blank to disable Telegram alerts entirely.
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# ── LOOP TIMING ───────────────────────────────────────────────────────────────

# How often the bot scans all markets (seconds). Default: 300 = 5 minutes.
CYCLE_INTERVAL_SECONDS=300

# ── NWS API ───────────────────────────────────────────────────────────────────

# No key needed, but NWS asks you to identify yourself. Use your real email.
NWS_USER_AGENT=KalshiWeatherBot/1.0 (your@email.com)
```

> **Never commit `.env` to git.** It is already in `.gitignore`.

---

## Step 4 — Verify the configuration loads cleanly

```bash
source .venv/bin/activate
python -c "from src.config import settings; settings.validate(); print('Config OK')"
```

Expected output:
```
Config OK
```

If you see an `EnvironmentError`, read the message — it will name the exact
variable that is missing or out of range.

---

## Step 5 — Run the test suite

```bash
pytest tests/ -v
```

All tests should pass. If any fail, check the error message before proceeding.
Tests use mocked APIs — no real Kalshi or weather calls are made.

---

## Step 6 — Start paper trading

```bash
python -m src.main --mode paper
```

The bot will:
1. Validate config and connect to Kalshi.
2. Scan all active KXHIGH weather markets every 5 minutes.
3. Fetch ensemble weather forecasts and current METAR observations.
4. Log all decisions to `data/trades.db` (SQLite).
5. Send a Telegram alert for every trade and a daily P&L summary at 23:59 ET
   (if Telegram is configured).

**No real money is spent in paper mode.** All fills are simulated against a
virtual balance starting at `STARTING_BANKROLL_CENTS`.

Watch the log output — the first cycle may take 30–60 seconds while weather
data is fetched. Subsequent cycles use the ensemble cache and are faster.

---

## Step 7 — Switching to live trading (when ready)

Live trading requires **two independent gates** — both must be open before any
real order is placed. This is intentional to prevent accidents.

**Gate 1 — `.env` file:**

```
TRADING_MODE=live
```

**Gate 2 — CLI flag:**

```bash
python -m src.main --mode live
```

If either gate is missing, the bot exits with a clear error before doing
anything. Forgetting one gate will never silently fall back to live mode.

**Before going live, confirm:**
- [ ] Paper trading has run for at least one full day without errors.
- [ ] `data/trades.db` shows reasonable simulated fills (not zero trades, not
      every market trading).
- [ ] `STARTING_BANKROLL_CENTS` matches your actual Kalshi balance.
- [ ] `MAX_SINGLE_BET_CENTS` ≤ 5% of your balance.
- [ ] Telegram alerts are working (you received them during paper trading).

---

## File layout after setup

```
kalshi-weather-bot/
├── .env                  ← your secrets (never commit)
├── keys/
│   └── kalshi_private.pem  ← your Kalshi RSA key (never commit)
├── data/
│   └── trades.db         ← SQLite trade log (auto-created on first run)
├── logs/                 ← log files (auto-created on first run)
└── ...
```

---

## Environment variable reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `KALSHI_API_KEY_ID` | Yes | — | UUID from Kalshi dashboard |
| `KALSHI_PRIVATE_KEY_PATH` | Yes | — | Path to `.pem` file |
| `TRADING_MODE` | Yes | `paper` | `paper` or `live` |
| `STARTING_BANKROLL_CENTS` | No | `50000` | Account balance in cents |
| `MAX_SINGLE_BET_CENTS` | No | `2500` | Per-trade limit (max 5% of bankroll) |
| `MAX_TOTAL_EXPOSURE_CENTS` | No | `12500` | Total open positions limit (max 25%) |
| `DAILY_LOSS_LIMIT_CENTS` | No | `5000` | Daily stop-loss in cents |
| `KELLY_FRACTION` | No | `0.25` | Quarter-Kelly sizing fraction |
| `MIN_EDGE_THRESHOLD` | No | `0.08` | Minimum edge required to trade (8%) |
| `MAX_BID_ASK_SPREAD_CENTS` | No | `8` | Liquidity filter: max bid-ask spread |
| `MIN_OPEN_INTEREST` | No | `0` | Liquidity filter: min contracts (0 = off) |
| `TELEGRAM_BOT_TOKEN` | No | `` | Telegram bot token (leave blank to disable) |
| `TELEGRAM_CHAT_ID` | No | `` | Your Telegram chat ID |
| `CYCLE_INTERVAL_SECONDS` | No | `300` | Seconds between full market scans |
| `NWS_USER_AGENT` | No | default string | Your email for NWS API identification |

---

## Troubleshooting

**`EnvironmentError: Required environment variable 'KALSHI_API_KEY_ID' is missing`**
→ You haven't filled in `.env`, or you ran the bot without activating the venv.

**`FileNotFoundError` for the private key**
→ The path in `KALSHI_PRIVATE_KEY_PATH` doesn't exist. Check `ls keys/`.

**`ExecutionGateError: Gate 1 (TRADING_MODE) is closed`**
→ You passed `--mode live` but `.env` still has `TRADING_MODE=paper`.

**`ExecutionGateError: Gate 2 (CLI flag) is closed`**
→ You set `TRADING_MODE=live` in `.env` but forgot `--mode live` on the CLI.

**`MAX_SINGLE_BET_CENTS exceeds 5% of STARTING_BANKROLL_CENTS`**
→ Your bet limit is too large for your bankroll. Lower `MAX_SINGLE_BET_CENTS`
or raise `STARTING_BANKROLL_CENTS` to match your real balance.

**`0 METAR stations` in the log**
→ The aviationweather.gov API is rate-limiting or temporarily down. The bot
continues without METAR — it uses ensemble forecasts only for that cycle.

**Telegram alerts not arriving**
→ Verify the token and chat ID. Make sure you've started a conversation with
your bot in Telegram before the bot tries to send. Leave both fields blank to
disable alerts entirely.
