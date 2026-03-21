"""
Telegram alerts — trade notifications + daily P&L summary.

Sends a message when:
- A trade signal is generated (paper or live)
- A kill switch triggers
- 3+ consecutive API errors occur
- Daily P&L summary (scheduled)

Uses python-telegram-bot in async mode.
Silently no-ops if TELEGRAM_ENABLED=False (bot token not configured).
"""

# TODO: implement
