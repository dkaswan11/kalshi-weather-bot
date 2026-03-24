"""
SQLite trade logger — shared by paper_trader and live_trader.

Why SQLite?
  - Zero infrastructure: no separate database server to run.
  - Single file: easy to inspect, copy, back up.
  - Persistent across process restarts: if the bot crashes mid-session,
    all trade history survives. We can reconcile on restart.
  - ACID: each write is atomic, so a crash mid-write can't half-log a trade.

Schema has two tables:
  trades     — one row per order placed (before we know the outcome)
  outcomes   — one row per settled trade (once Kalshi resolves the market)

Why two tables?
  A trade is recorded the moment we decide to act — before the market settles.
  An outcome is recorded only when the market resolves (potentially hours later).
  Keeping them separate means the trades table is never "partial" — every row
  represents a complete decision record even if settlement hasn't happened yet.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

from src.config import settings

logger = logging.getLogger(__name__)

# Current schema version — bump when adding columns so we can detect old DBs.
_SCHEMA_VERSION = 1

_CREATE_TRADES = """
CREATE TABLE IF NOT EXISTS trades (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at               TEXT    NOT NULL,  -- ISO 8601 UTC
    mode                    TEXT    NOT NULL,  -- 'paper' or 'live'
    ticker                  TEXT    NOT NULL,
    city                    TEXT    NOT NULL,
    side                    TEXT    NOT NULL,  -- 'YES' or 'NO'
    price_cents             INTEGER NOT NULL,  -- price per contract at decision time
    fill_price_cents        INTEGER,           -- actual fill price (may differ for live)
    quantity                INTEGER NOT NULL,  -- number of contracts
    total_cost_cents        INTEGER NOT NULL,  -- price_cents * quantity
    edge                    REAL    NOT NULL,  -- edge at entry (e.g. 0.21)
    p_model                 REAL    NOT NULL,  -- our model probability
    reason                  TEXT    NOT NULL,  -- human-readable reason string
    order_id                TEXT,              -- Kalshi order ID (NULL for paper)
    status                  TEXT    NOT NULL,  -- 'simulated'|'pending'|'filled'|'failed'|'cancelled'
    simulated_balance_cents INTEGER            -- balance after this trade (paper mode only)
)
"""

_CREATE_OUTCOMES = """
CREATE TABLE IF NOT EXISTS trade_outcomes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id    INTEGER NOT NULL REFERENCES trades(id),
    settled_at  TEXT    NOT NULL,  -- ISO 8601 UTC
    result      TEXT    NOT NULL,  -- 'yes' or 'no' (how the market settled)
    won         INTEGER NOT NULL,  -- 1 if we won, 0 if we lost
    pnl_cents   REAL    NOT NULL   -- net P&L including fees (negative = loss)
)
"""

_CREATE_STATE = """
CREATE TABLE IF NOT EXISTS state (
    key     TEXT PRIMARY KEY,
    value   TEXT NOT NULL
)
"""

_CREATE_META = """
CREATE TABLE IF NOT EXISTS meta (
    key     TEXT PRIMARY KEY,
    value   TEXT NOT NULL
)
"""


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    id: int
    logged_at: str
    mode: str
    ticker: str
    city: str
    side: str
    price_cents: int
    fill_price_cents: Optional[int]
    quantity: int
    total_cost_cents: int
    edge: float
    p_model: float
    reason: str
    order_id: Optional[str]
    status: str
    simulated_balance_cents: Optional[int]


@dataclass
class OutcomeRecord:
    id: int
    trade_id: int
    settled_at: str
    result: str
    won: bool
    pnl_cents: float


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

class TradeLogger:
    """
    Handles all SQLite reads and writes for trade records.

    Thread safety: uses a new connection per call via context manager.
    This is safe for single-threaded use (our bot). For multi-threaded
    use, switch to connection pooling or a single serialised connection.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._path = Path(db_path or settings.DB_PATH)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # Schema initialisation
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        with self._conn() as conn:
            conn.execute(_CREATE_TRADES)
            conn.execute(_CREATE_OUTCOMES)
            conn.execute(_CREATE_STATE)
            conn.execute(_CREATE_META)
            conn.execute(
                "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
                (str(_SCHEMA_VERSION),),
            )

    # ------------------------------------------------------------------
    # Trade logging
    # ------------------------------------------------------------------

    def log_trade(
        self,
        *,
        mode: str,
        ticker: str,
        city: str,
        side: str,
        price_cents: int,
        quantity: int,
        total_cost_cents: int,
        edge: float,
        p_model: float,
        reason: str,
        fill_price_cents: Optional[int] = None,
        order_id: Optional[str] = None,
        status: str = "simulated",
        simulated_balance_cents: Optional[int] = None,
    ) -> int:
        """
        Insert a trade record and return its row ID.

        IMPORTANT: always call this BEFORE placing the actual order (live mode)
        or before finalising the simulated fill (paper mode). If the process
        crashes after logging but before the order is placed, we end up with
        a 'pending' record that we can investigate — far safer than losing
        the record entirely.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO trades
                    (logged_at, mode, ticker, city, side, price_cents,
                     fill_price_cents, quantity, total_cost_cents, edge,
                     p_model, reason, order_id, status, simulated_balance_cents)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (now, mode, ticker, city, side, price_cents,
                 fill_price_cents, quantity, total_cost_cents, edge,
                 p_model, reason, order_id, status, simulated_balance_cents),
            )
            trade_id = cur.lastrowid
        logger.debug("log_trade: id=%d mode=%s ticker=%s side=%s qty=%d price=%d¢",
                     trade_id, mode, ticker, side, quantity, price_cents)
        return trade_id

    def update_trade_status(
        self,
        trade_id: int,
        status: str,
        order_id: Optional[str] = None,
        fill_price_cents: Optional[int] = None,
    ) -> None:
        """Update a trade's status after the API call completes (live mode)."""
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE trades
                   SET status = ?,
                       order_id = COALESCE(?, order_id),
                       fill_price_cents = COALESCE(?, fill_price_cents)
                 WHERE id = ?
                """,
                (status, order_id, fill_price_cents, trade_id),
            )

    def log_exit(
        self,
        trade_id: int,
        sell_price_cents: int,
        pnl_cents: float,
    ) -> None:
        """
        Record an early exit (sell before expiry).

        Marks the trade as 'exited' in both tables so it disappears from
        get_open_trades() and its P&L is included in daily_pnl_cents.

        Unlike log_outcome() — which records a market settlement result
        ('yes'/'no') — this records result='exited' so it's distinguishable
        in analytics. won is derived from pnl_cents > 0.
        """
        won = pnl_cents > 0
        self.log_outcome(trade_id, "exited", won=won, pnl_cents=pnl_cents)
        self.update_trade_status(
            trade_id,
            status="exited",
            fill_price_cents=sell_price_cents,
        )

    def log_outcome(
        self,
        trade_id: int,
        result: str,
        won: bool,
        pnl_cents: float,
    ) -> int:
        """
        Record the settlement outcome for a trade.
        Called when the market resolves and we know whether we won.
        Returns the outcome row ID.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO trade_outcomes (trade_id, settled_at, result, won, pnl_cents)
                VALUES (?, ?, ?, ?, ?)
                """,
                (trade_id, now, result, int(won), pnl_cents),
            )
            return cur.lastrowid

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def get_state(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM state WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row else default

    def set_state(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                (key, value),
            )

    # ------------------------------------------------------------------
    # Queries used by paper_trader and risk_manager
    # ------------------------------------------------------------------

    def get_open_trades(self, mode: Optional[str] = None) -> list[TradeRecord]:
        """Return trades that have not yet had an outcome recorded."""
        sql = """
            SELECT t.* FROM trades t
            LEFT JOIN trade_outcomes o ON o.trade_id = t.id
            WHERE o.id IS NULL
              AND t.status NOT IN ('failed', 'cancelled')
        """
        params: list = []
        if mode:
            sql += " AND t.mode = ?"
            params.append(mode)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_trade(r) for r in rows]

    def get_daily_pnl_cents(self, mode: Optional[str] = None) -> float:
        """
        Sum of P&L for all trades settled today (UTC).
        Negative = net loss. Used for daily loss limit check.
        """
        today = datetime.now(timezone.utc).date().isoformat()
        sql = """
            SELECT COALESCE(SUM(o.pnl_cents), 0)
            FROM trade_outcomes o
            JOIN trades t ON t.id = o.trade_id
            WHERE o.settled_at LIKE ?
        """
        params: list = [f"{today}%"]
        if mode:
            sql += " AND t.mode = ?"
            params.append(mode)
        with self._conn() as conn:
            row = conn.execute(sql, params).fetchone()
        return float(row[0]) if row else 0.0

    def get_daily_win_loss_counts(
        self, mode: Optional[str] = None
    ) -> tuple[int, int]:
        """
        Return (win_count, loss_count) for trades settled today (UTC).

        Used by the daily summary Telegram alert to show realistic stats.
        """
        today = datetime.now(timezone.utc).date().isoformat()
        sql = """
            SELECT o.won, COUNT(*) as n
            FROM trade_outcomes o
            JOIN trades t ON t.id = o.trade_id
            WHERE o.settled_at LIKE ?
        """
        params: list = [f"{today}%"]
        if mode:
            sql += " AND t.mode = ?"
            params.append(mode)
        sql += " GROUP BY o.won"
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()

        wins = losses = 0
        for row in rows:
            if row[0] == 1:   # won = 1
                wins = row[1]
            else:             # won = 0
                losses = row[1]
        return wins, losses

    def get_consecutive_losses(self, mode: Optional[str] = None) -> int:
        """
        Count the current consecutive-loss streak from the most recent outcomes.

        Walks backwards through settled outcomes until a win is found.
        Returns 0 if the most recent outcome was a win or no outcomes exist.
        """
        sql = """
            SELECT o.won
            FROM trade_outcomes o
            JOIN trades t ON t.id = o.trade_id
            WHERE 1=1
        """
        params: list = []
        if mode:
            sql += " AND t.mode = ?"
            params.append(mode)
        sql += " ORDER BY o.settled_at DESC LIMIT 10"

        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()

        consecutive = 0
        for row in rows:
            if row[0] == 0:   # won = 0 → loss
                consecutive += 1
            else:
                break         # win resets the streak
        return consecutive

    def get_trade(self, trade_id: int) -> Optional[TradeRecord]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM trades WHERE id = ?", (trade_id,)
            ).fetchone()
        return _row_to_trade(row) if row else None

    def get_todays_tickers(self, mode: Optional[str] = None) -> set[str]:
        """
        Return all distinct tickers that had a trade logged today (UTC).

        Includes open, exited, and settled trades — anything logged since
        midnight UTC. Used to prevent re-entering a ticker that was already
        traded today, even if the position was subsequently closed.
        """
        today = datetime.now(timezone.utc).date().isoformat()
        sql = "SELECT DISTINCT ticker FROM trades WHERE logged_at LIKE ?"
        params: list = [f"{today}%"]
        if mode:
            sql += " AND mode = ?"
            params.append(mode)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return {row[0] for row in rows}

    def get_all_trades(self, mode: Optional[str] = None) -> list[TradeRecord]:
        sql = "SELECT * FROM trades"
        params: list = []
        if mode:
            sql += " WHERE mode = ?"
            params.append(mode)
        sql += " ORDER BY logged_at"
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_trade(r) for r in rows]

    def reset_paper_trades(self, starting_balance_cents: int) -> dict:
        """
        Delete all paper trade history and reset the paper balance.

        Removes all rows from trade_outcomes and trades where mode='paper',
        then resets state.paper_balance_cents to starting_balance_cents.

        Returns a dict with counts of deleted rows so the caller can log a
        confirmation message.
        """
        with self._conn() as conn:
            outcome_count = conn.execute(
                "DELETE FROM trade_outcomes WHERE trade_id IN "
                "(SELECT id FROM trades WHERE mode='paper')"
            ).rowcount
            trade_count = conn.execute(
                "DELETE FROM trades WHERE mode='paper'"
            ).rowcount
            conn.execute(
                "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                ("paper_balance_cents", str(starting_balance_cents)),
            )

        logger.info(
            "reset_paper_trades: deleted %d trades, %d outcomes — "
            "balance reset to %d¢ ($%.2f)",
            trade_count, outcome_count,
            starting_balance_cents, starting_balance_cents / 100,
        )
        return {
            "trades_deleted": trade_count,
            "outcomes_deleted": outcome_count,
            "balance_cents": starting_balance_cents,
        }

    # ------------------------------------------------------------------
    # Connection helper
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield an auto-committing connection; roll back on error."""
        conn = sqlite3.connect(self._path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")   # safer for concurrent reads
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _row_to_trade(row: sqlite3.Row) -> TradeRecord:
    return TradeRecord(
        id=row["id"],
        logged_at=row["logged_at"],
        mode=row["mode"],
        ticker=row["ticker"],
        city=row["city"],
        side=row["side"],
        price_cents=row["price_cents"],
        fill_price_cents=row["fill_price_cents"],
        quantity=row["quantity"],
        total_cost_cents=row["total_cost_cents"],
        edge=row["edge"],
        p_model=row["p_model"],
        reason=row["reason"],
        order_id=row["order_id"],
        status=row["status"],
        simulated_balance_cents=row["simulated_balance_cents"],
    )


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
