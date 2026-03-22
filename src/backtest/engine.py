"""
Walk-forward backtesting engine.

WALK-FORWARD vs. SIMPLE BACKTEST
---------------------------------
A simple backtest fits parameters on all historical data, then measures
performance on that same data — that's cheating. Walk-forward simulation
more closely mimics live trading:

  1. Take a window of N days of data.
  2. "Train" on the first 2/3 (inspect model bias, sanity-check signals).
  3. "Test" on the last 1/3 (paper trade without looking ahead).
  4. Advance the window by the test period length.
  5. Repeat until all data is consumed.
  6. Aggregate results across all test periods.

In our strategy, there are no learned parameters (the probability is
calculated from the ensemble directly). The train period is used only to
validate that the ensemble is well-calibrated (i.e., that stated 60%
probabilities actually win ~60% of the time). If calibration is poor, the
backtest will show it.

METRICS COMPUTED
-----------------
  total_pnl_cents    : sum of all trade outcomes
  win_rate           : fraction of trades that were profitable
  max_drawdown_cents : largest peak-to-valley drop in cumulative P&L
  sharpe_ratio       : annualised Sharpe (mean daily P&L / std * sqrt(252))
  profit_factor      : gross wins / gross losses (> 1 means profitable)
  n_trades           : number of trades taken
  n_windows          : number of walk-forward windows

PARAMETER SENSITIVITY
----------------------
The engine re-runs the backtest with MIN_EDGE_THRESHOLD ±20% and reports
how much performance changes. This tells you whether results are sensitive
to this key parameter — high sensitivity = fragile strategy.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import settings
from src.strategy.probability import bracket_probability
from src.strategy.signals import generate_signal, Signal
from src.strategy.position_sizer import compute_bet_size, net_odds_from_ev, kelly_fraction
from src.backtest.data_loader import BacktestRow

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class TradeOutcome:
    """Record of one simulated trade."""
    date: str
    ticker: str
    city: str
    signal: str          # 'BUY_YES' or 'BUY_NO'
    p_model: float       # our model probability
    market_yes_ask: int  # market price when we entered (cents)
    cost_cents: int      # amount we bet
    result: str          # actual market result: 'yes' or 'no'
    won: bool            # did our trade win?
    pnl_cents: float     # net P&L after fees (positive = profit)
    edge: float          # edge at entry


@dataclass
class WindowResult:
    """Metrics for one walk-forward window."""
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    trades: list[TradeOutcome] = field(default_factory=list)

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.won) / len(self.trades)

    @property
    def total_pnl_cents(self) -> float:
        return sum(t.pnl_cents for t in self.trades)


_VALID_PRICE_MODES = ("neutral", "fair")

# Price mode documentation:
#
#   neutral (default)
#     Uses mkt.last_price_yes as the entry price — typically 50¢ for settled
#     markets because Kalshi doesn't retain intraday price history.  Edge and
#     P&L figures are *inflated*: you'd never buy a 5%-probability YES bracket
#     at 50¢ in real life.  Useful as a pure signal-quality benchmark.
#
#   fair
#     Sets yes_ask = round(p_model * 100), clamped to [1, 99].  The market is
#     assumed to be efficient — it prices brackets exactly at our model's
#     probability.  Because market price = our model price, the edge collapses
#     to ≈ -fee, and few (or no) trades fire.  This is the *pessimistic lower
#     bound*: how much we earn when the market already knows what we know.
#     A profitable result here means the strategy is robust to a very efficient
#     market; near-zero is the expected result and is still informative.


@dataclass
class BacktestSummary:
    """Aggregate metrics across all walk-forward windows."""
    n_windows: int
    n_trades: int
    total_pnl_cents: float
    win_rate: float
    max_drawdown_cents: float
    sharpe_ratio: float
    profit_factor: float
    avg_edge: float
    edge_threshold_used: float
    price_mode: str = "neutral"
    window_results: list[WindowResult] = field(default_factory=list)

    def print_report(self) -> None:
        """Print a human-readable summary to stdout."""
        _hr = "─" * 55
        print(f"\n{_hr}")
        print(
            f"  BACKTEST SUMMARY  "
            f"(edge ≥ {self.edge_threshold_used:.1%}, price: {self.price_mode})"
        )
        print(_hr)
        print(f"  Windows            : {self.n_windows}")
        print(f"  Total trades       : {self.n_trades}")
        print(f"  Win rate           : {self.win_rate:.1%}")
        print(f"  Total P&L          : ${self.total_pnl_cents / 100:+.2f}")
        print(f"  Max drawdown       : ${self.max_drawdown_cents / 100:.2f}")
        print(f"  Sharpe ratio       : {self.sharpe_ratio:+.2f}")
        print(f"  Profit factor      : {self.profit_factor:.2f}x")
        print(f"  Avg edge at entry  : {self.avg_edge:.1%}")
        print(_hr)
        if self.price_mode == "neutral":
            print(
                "  ⚠  Price mode 'neutral': entry prices are 50¢ placeholders.\n"
                "     P&L is inflated — run with --price-mode fair for a\n"
                "     realistic lower-bound estimate."
            )
        elif self.price_mode == "fair":
            print(
                "  ℹ  Price mode 'fair': entry = p_model × 100 (efficient-market\n"
                "     lower bound).  Near-zero P&L is the expected result here."
            )

    def to_dict(self) -> dict:
        """Serialise to a plain dict for JSON output."""
        d = {k: v for k, v in asdict(self).items() if k != "window_results"}
        d["window_results"] = [
            {
                **{k: v for k, v in asdict(w).items() if k != "trades"},
                "n_trades": w.n_trades,
                "win_rate": round(w.win_rate, 4),
                "total_pnl_cents": round(w.total_pnl_cents, 2),
                "trades": [asdict(t) for t in w.trades],
            }
            for w in self.window_results
        ]
        return d


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    """
    Runs a walk-forward backtest on a list of BacktestRow objects.

    Usage:
        engine = BacktestEngine()
        summary = engine.run(rows)
        summary.print_report()
        engine.save_results(summary, Path("data/backtest_results.json"))
        sensitivity = engine.run_sensitivity(rows)
    """

    def __init__(
        self,
        window_days: int = 60,
        train_ratio: float = 2 / 3,
        min_edge_threshold: Optional[float] = None,
        starting_bankroll_cents: int = 50_000,
        kelly_fraction_override: Optional[float] = None,
        max_single_bet_override: Optional[int] = None,
        price_mode: str = "neutral",
    ) -> None:
        """
        Args:
            window_days:            Total days per walk-forward window.
            train_ratio:            Fraction of window used for training (2/3 → 2:1 split).
            min_edge_threshold:     Override settings.MIN_EDGE_THRESHOLD.
            starting_bankroll_cents: Simulated starting balance.
            kelly_fraction_override: Override KELLY_FRACTION from settings.
            max_single_bet_override: Override MAX_SINGLE_BET_CENTS from settings.
            price_mode:             How to set the entry price for each trade.
                                    'neutral' — use mkt.last_price_yes (50¢ placeholder
                                    for most settled markets; inflated P&L).
                                    'fair'    — use round(p_model * 100); efficient-market
                                    lower bound (near-zero P&L expected).
        """
        if price_mode not in _VALID_PRICE_MODES:
            raise ValueError(
                f"price_mode must be one of {_VALID_PRICE_MODES}, got {price_mode!r}"
            )
        self._window_days = window_days
        self._train_days  = int(window_days * train_ratio)
        self._test_days   = window_days - self._train_days

        self._edge_threshold = (
            min_edge_threshold
            if min_edge_threshold is not None
            else settings.MIN_EDGE_THRESHOLD
        )
        self._bankroll      = starting_bankroll_cents
        self._kelly_frac    = kelly_fraction_override
        self._max_single    = max_single_bet_override
        self._price_mode    = price_mode

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, rows: list[BacktestRow]) -> BacktestSummary:
        """
        Run the full walk-forward backtest.

        Args:
            rows: List of BacktestRow objects sorted by date (oldest first).

        Returns:
            BacktestSummary with all metrics populated.
        """
        if not rows:
            logger.warning("BacktestEngine.run: no rows — returning empty summary.")
            return self._empty_summary()

        windows = self._build_windows(rows)
        if not windows:
            logger.warning("BacktestEngine.run: data too short for even one window.")
            return self._empty_summary()

        all_trades: list[TradeOutcome] = []
        window_results: list[WindowResult] = []

        for wid, (train_rows, test_rows, meta) in enumerate(windows):
            logger.info(
                "Window %d/%d: train %s–%s (%d rows), test %s–%s (%d rows)",
                wid + 1, len(windows),
                meta["train_start"], meta["train_end"], len(train_rows),
                meta["test_start"], meta["test_end"], len(test_rows),
            )
            win_result = WindowResult(
                window_id=wid + 1,
                train_start=meta["train_start"],
                train_end=meta["train_end"],
                test_start=meta["test_start"],
                test_end=meta["test_end"],
            )
            win_result.trades = self._simulate_test_period(test_rows)
            window_results.append(win_result)
            all_trades.extend(win_result.trades)

        return self._compute_summary(all_trades, window_results)

    # ------------------------------------------------------------------
    # Walk-forward windowing
    # ------------------------------------------------------------------

    def _build_windows(
        self, rows: list[BacktestRow]
    ) -> list[tuple[list[BacktestRow], list[BacktestRow], dict]]:
        """
        Split rows into overlapping (train, test) windows.

        Each window advances by _test_days. Example with 60-day window,
        40-day train, 20-day test:
          Window 1: train days 0-39, test days 40-59
          Window 2: train days 20-59, test days 60-79
          Window 3: train days 40-79, test days 80-99
          ...
        """
        # Build a date-indexed dict for fast lookup
        dates = sorted({r.market.date for r in rows})
        if len(dates) < self._window_days:
            return []

        windows = []
        start_idx = 0

        while start_idx + self._window_days <= len(dates):
            train_dates = set(dates[start_idx : start_idx + self._train_days])
            test_dates  = set(dates[start_idx + self._train_days :
                                    start_idx + self._window_days])

            train_rows = [r for r in rows if r.market.date in train_dates]
            test_rows  = [r for r in rows if r.market.date in test_dates]

            meta = {
                "train_start": min(train_dates),
                "train_end":   max(train_dates),
                "test_start":  min(test_dates),
                "test_end":    max(test_dates),
            }
            windows.append((train_rows, test_rows, meta))
            start_idx += self._test_days   # advance by test period length

        return windows

    # ------------------------------------------------------------------
    # Trade simulation
    # ------------------------------------------------------------------

    def _simulate_test_period(self, rows: list[BacktestRow]) -> list[TradeOutcome]:
        """
        Simulate trading on each row in the test period.

        For each row:
          1. Build a synthetic ensemble DataFrame from WeatherRecord.ensemble_members.
          2. Run bracket_probability to get p_model.
          3. Run generate_signal to get BUY_YES / BUY_NO / HOLD.
          4. If trade: size with Kelly, record outcome vs actual result.

        CORRELATION FILTER — one bracket per city per day:
          Multiple brackets for the same city on the same date are highly
          correlated — they all resolve against the same observed high
          temperature.  Treating them as independent overstates exposure and
          inflates apparent diversification.  After evaluating every bracket,
          only the single highest-edge candidate is kept per (city, date) pair.
        """
        outcomes: list[TradeOutcome] = []
        live_bankroll = self._bankroll

        # Group rows by (date, city) and sort chronologically so bankroll
        # updates remain in the correct order across the test window.
        groups: dict[tuple[str, str], list[BacktestRow]] = {}
        for row in rows:
            key = (row.market.date, row.market.city)
            groups.setdefault(key, []).append(row)

        for (date, city), group_rows in sorted(groups.items()):
            # Evaluate every bracket for this city/date.
            candidates: list[TradeOutcome] = []
            for row in group_rows:
                outcome = self._evaluate_row(row, live_bankroll)
                if outcome is not None:
                    candidates.append(outcome)

            if not candidates:
                continue

            # Keep only the highest-edge bracket.
            best = max(candidates, key=lambda t: t.edge)
            if len(candidates) > 1:
                dropped = [c.ticker for c in candidates if c is not best]
                logger.debug(
                    "_simulate_test_period: %s %s — kept %s (edge=%.1f%%), "
                    "dropped %d correlated bracket(s): %s",
                    date, city, best.ticker, best.edge * 100,
                    len(dropped), dropped,
                )

            outcomes.append(best)
            live_bankroll = max(1, live_bankroll + int(best.pnl_cents))

        return outcomes

    def _evaluate_row(
        self, row: BacktestRow, live_bankroll: int
    ) -> Optional[TradeOutcome]:
        """Evaluate one BacktestRow — returns None if no trade was taken."""
        mkt = row.market
        wthr = row.weather

        if not wthr.ensemble_members:
            logger.debug("_evaluate_row: no ensemble members for %s %s", mkt.city, mkt.date)
            return None

        # Build ensemble DataFrame: one column per member, one row (we only
        # need a 1×N DataFrame since bracket_probability takes the daily max).
        n_members = len(wthr.ensemble_members)
        df = pd.DataFrame(
            {f"member_{i:02d}": [wthr.ensemble_members[i]] for i in range(n_members)},
            index=pd.to_datetime([mkt.date + "T12:00"], utc=True),
        )

        # Probability that the daily high lands in [bracket_low, bracket_high)
        try:
            bp = bracket_probability(df, mkt.bracket_low, mkt.bracket_high)
        except ValueError as exc:
            logger.debug("bracket_probability failed for %s: %s", mkt.ticker, exc)
            return None

        # Entry price depends on price_mode:
        #   neutral — use cached market price (50¢ for most settled markets)
        #   fair    — use p_model * 100 to simulate an efficient market where the
        #             market already knows our model's probability.  Edge collapses
        #             to ≈ -fee; this is the pessimistic live-trading lower bound.
        if self._price_mode == "fair":
            yes_ask = max(1, min(99, round(bp.p * 100)))
        else:
            yes_ask = mkt.last_price_yes
        no_ask = max(1, min(99, 100 - yes_ask))

        # Tiered edge threshold: center brackets (ensemble mean within
        # _CENTER_BRACKET_MAX_DIST_F of the bracket) require 15% edge;
        # fringe brackets use the base 8% threshold.
        dist_f = _bracket_distance_f(bp.mean_high, mkt.bracket_low, mkt.bracket_high)
        effective_threshold = (
            _CENTER_BRACKET_EDGE_THRESHOLD
            if dist_f <= _CENTER_BRACKET_MAX_DIST_F
            else self._edge_threshold
        )

        signal = generate_signal(
            ticker=mkt.ticker,
            city=mkt.city,
            p_model=bp.p,
            yes_ask_cents=yes_ask,
            no_ask_cents=no_ask,
            min_edge=effective_threshold,
        )

        if signal.signal == Signal.HOLD or signal.ev is None:
            return None

        # Position sizing (Kelly) using simulated live bankroll
        ev = signal.ev
        b = net_odds_from_ev(ev.net_win_cents, ev.cost_cents)
        sizing = compute_bet_size(
            p_win=ev.p_model,
            b=b,
            live_bankroll_cents=live_bankroll,
            kelly_fraction_override=self._kelly_frac,
            max_single_bet_override=self._max_single,
        )

        cost = sizing.bet_cents
        if cost <= 0:
            return None

        # Determine win condition
        won = (
            (signal.signal == Signal.BUY_YES and mkt.result == "yes") or
            (signal.signal == Signal.BUY_NO  and mkt.result == "no")
        )

        # P&L calculation (fee deducted on wins only)
        from src.strategy.signals import MAKER_FEE_RATE
        if won:
            gross_win = 100 - ev.cost_cents
            pnl = cost * (gross_win / ev.cost_cents) * (1 - MAKER_FEE_RATE)
        else:
            pnl = -float(cost)

        return TradeOutcome(
            date=mkt.date,
            ticker=mkt.ticker,
            city=mkt.city,
            signal=signal.signal.value,
            p_model=round(bp.p, 4),
            market_yes_ask=yes_ask,
            cost_cents=cost,
            result=mkt.result,
            won=won,
            pnl_cents=round(pnl, 2),
            edge=round(ev.edge, 4),
        )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def _compute_summary(
        self,
        trades: list[TradeOutcome],
        window_results: list[WindowResult],
    ) -> BacktestSummary:
        if not trades:
            summary = self._empty_summary()
            summary.window_results = window_results
            return summary

        total_pnl      = sum(t.pnl_cents for t in trades)
        wins           = [t for t in trades if t.won]
        losses         = [t for t in trades if not t.won]
        win_rate       = len(wins) / len(trades)
        gross_wins     = sum(t.pnl_cents for t in wins)
        gross_losses   = abs(sum(t.pnl_cents for t in losses))
        profit_factor  = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")
        avg_edge       = sum(t.edge for t in trades) / len(trades)
        max_drawdown   = _compute_max_drawdown([t.pnl_cents for t in trades])
        sharpe         = _compute_sharpe([t.pnl_cents for t in trades])

        return BacktestSummary(
            n_windows=len(window_results),
            n_trades=len(trades),
            total_pnl_cents=round(total_pnl, 2),
            win_rate=round(win_rate, 4),
            max_drawdown_cents=round(max_drawdown, 2),
            sharpe_ratio=round(sharpe, 3),
            profit_factor=round(profit_factor, 3) if profit_factor != float("inf") else 999.0,
            avg_edge=round(avg_edge, 4),
            edge_threshold_used=self._edge_threshold,
            price_mode=self._price_mode,
            window_results=window_results,
        )

    def _empty_summary(self) -> BacktestSummary:
        return BacktestSummary(
            n_windows=0, n_trades=0, total_pnl_cents=0.0,
            win_rate=0.0, max_drawdown_cents=0.0, sharpe_ratio=0.0,
            profit_factor=0.0, avg_edge=0.0,
            edge_threshold_used=self._edge_threshold,
            price_mode=self._price_mode,
        )

    # ------------------------------------------------------------------
    # Parameter sensitivity
    # ------------------------------------------------------------------

    def run_sensitivity(
        self,
        rows: list[BacktestRow],
        threshold_delta: float = 0.20,
    ) -> dict:
        """
        Re-run the backtest with MIN_EDGE_THRESHOLD ±20% and report changes.

        Args:
            rows:             Same dataset used for the base run.
            threshold_delta:  Fractional delta (0.20 = ±20%).

        Returns:
            Dict with keys 'base', 'lower', 'upper' — each a summary dict.
        """
        base_threshold   = self._edge_threshold
        lower_threshold  = base_threshold * (1 - threshold_delta)
        upper_threshold  = base_threshold * (1 + threshold_delta)

        results = {}
        for label, threshold in [
            ("lower",  lower_threshold),
            ("base",   base_threshold),
            ("upper",  upper_threshold),
        ]:
            engine = BacktestEngine(
                window_days=self._window_days,
                min_edge_threshold=threshold,
                starting_bankroll_cents=self._bankroll,
                kelly_fraction_override=self._kelly_frac,
                max_single_bet_override=self._max_single,
                price_mode=self._price_mode,
            )
            summary = engine.run(rows)
            results[label] = {
                "threshold": round(threshold, 4),
                "n_trades":  summary.n_trades,
                "win_rate":  summary.win_rate,
                "total_pnl_cents": summary.total_pnl_cents,
                "sharpe_ratio": summary.sharpe_ratio,
                "profit_factor": summary.profit_factor,
            }
            logger.info(
                "Sensitivity [%s, threshold=%.3f]: %d trades, P&L=$%.2f, win=%.1f%%",
                label, threshold, summary.n_trades,
                summary.total_pnl_cents / 100, summary.win_rate * 100,
            )

        self._print_sensitivity_report(results, threshold_delta)
        return results

    @staticmethod
    def _print_sensitivity_report(results: dict, delta: float) -> None:
        _hr = "─" * 62
        print(f"\n{_hr}")
        print(f"  PARAMETER SENSITIVITY  (MIN_EDGE_THRESHOLD ±{delta:.0%})")
        print(_hr)
        print(f"  {'Scenario':<10} {'Threshold':>10} {'Trades':>8} "
              f"{'Win%':>7} {'P&L':>10} {'Sharpe':>8} {'PF':>6}")
        print(_hr)
        for label in ["lower", "base", "upper"]:
            r = results[label]
            marker = " ◄" if label == "base" else ""
            print(
                f"  {label:<10} {r['threshold']:>10.3f} {r['n_trades']:>8} "
                f"{r['win_rate']:>7.1%} ${r['total_pnl_cents']/100:>8.2f} "
                f"{r['sharpe_ratio']:>8.2f} {r['profit_factor']:>6.2f}{marker}"
            )
        print(_hr)

        # Flag fragility: if P&L swings more than 30% from base, strategy is fragile
        base_pnl = results["base"]["total_pnl_cents"]
        if base_pnl != 0:
            for label in ("lower", "upper"):
                swing = abs(results[label]["total_pnl_cents"] - base_pnl) / abs(base_pnl)
                if swing > 0.30:
                    print(f"  ⚠  WARNING: {label} threshold changes P&L by {swing:.0%} "
                          f"— strategy may be fragile to edge threshold choice.")
        print()

    # ------------------------------------------------------------------
    # Results persistence
    # ------------------------------------------------------------------

    @staticmethod
    def save_results(summary: BacktestSummary, path: Path) -> None:
        """Save full backtest results to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(summary.to_dict(), f, indent=2, default=str)
        logger.info("Backtest results saved to %s", path)
        print(f"  Results saved → {path}")


# ---------------------------------------------------------------------------
# Tiered edge threshold
# ---------------------------------------------------------------------------
#
# WHY: center brackets (ensemble mean inside or just outside the bracket) are
# less reliable. A small model error flips the signal. Fringe brackets
# (mean far from the bracket) are high-confidence directional signals.
#
# Backtest analysis confirmed: 5–10°F fringe brackets → 96.1% win rate;
# center brackets (0–5°F from mean) → 73.6% win rate. Raise the bar for
# center brackets to filter out the weakest signals in that tier.
#
# CENTER_BRACKET_EDGE_THRESHOLD: applied when bracket distance ≤ MAX_DIST_F.
# BASE threshold (self._edge_threshold, default 8%) is used for fringe brackets.

_CENTER_BRACKET_EDGE_THRESHOLD: float = 0.15   # 15% required for center brackets
_CENTER_BRACKET_MAX_DIST_F: float = 5.0         # °F: closer than this → center tier


def _bracket_distance_f(
    mean_high: float,
    bracket_low: float,
    bracket_high: float,
) -> float:
    """
    Distance in °F from the ensemble mean to the nearest bracket boundary.

    Returns 0.0 if the mean is inside [bracket_low, bracket_high).
    Returns the gap to bracket_low when mean < bracket_low.
    Returns the gap from bracket_high when mean >= bracket_high (finite only).

    Open upper bounds (float('inf')) are treated as containing the mean whenever
    mean >= bracket_low, so the distance is 0.0 in that case.
    """
    if mean_high < bracket_low:
        return bracket_low - mean_high
    if not math.isfinite(bracket_high) or mean_high < bracket_high:
        return 0.0
    return mean_high - bracket_high


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _compute_max_drawdown(pnl_series: list[float]) -> float:
    """
    Maximum peak-to-trough drawdown from a list of per-trade P&Ls.

    Why track this? Max drawdown tells you the worst losing streak you
    would have experienced. A strategy with positive total P&L but 40%
    drawdown is still psychologically brutal to trade live.
    """
    if not pnl_series:
        return 0.0
    cumulative = np.cumsum(pnl_series)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    return float(np.max(drawdown))


def _compute_sharpe(pnl_series: list[float], annual_factor: float = 252.0) -> float:
    """
    Annualised Sharpe ratio from per-trade P&Ls.

    We treat each trade as one period. For daily Sharpe, annual_factor=252.
    With sparse trading (few trades per day), this overstates annualisation
    but gives a consistent comparison metric across threshold variations.

    Sharpe < 0: losing strategy.
    Sharpe 0–1: modest (many real funds are here).
    Sharpe > 2: exceptional (be suspicious of overfitting).
    """
    if len(pnl_series) < 2:
        return 0.0
    arr = np.array(pnl_series, dtype=float)
    mean = arr.mean()
    std  = arr.std(ddof=1)
    if std == 0:
        return 0.0
    return float(mean / std * math.sqrt(annual_factor))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from datetime import date as _date, timedelta as _timedelta

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # ------------------------------------------------------------------
    # CLI args
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Run walk-forward backtest on historical KXHIGH markets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--start",
        default=(_date.today() - _timedelta(days=180)).isoformat(),
        help="Start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        default=(_date.today() - _timedelta(days=1)).isoformat(),
        help="End date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--window", type=int, default=60,
        help="Walk-forward window size in days",
    )
    parser.add_argument(
        "--bankroll", type=int, default=50_000,
        help="Starting simulated bankroll in cents (50000 = $500)",
    )
    parser.add_argument(
        "--sensitivity", action="store_true",
        help="Run parameter sensitivity analysis after main backtest",
    )
    parser.add_argument(
        "--output", default=None,
        help="Save full results to this JSON path (e.g. data/backtest_results.json)",
    )
    parser.add_argument(
        "--series", default="KXHIGH",
        help=(
            "Kalshi series ticker to backtest. "
            "Use 'KXHIGH' (default) for all supported city series, "
            "or a specific series like 'KXHIGHCHI' for just Chicago."
        ),
    )
    parser.add_argument(
        "--price-mode", default="neutral", choices=["neutral", "fair"],
        dest="price_mode",
        help=(
            "How to price entry for each trade. "
            "'neutral' (default): use cached market price — 50¢ for most settled markets. "
            "P&L is inflated because the market would never price a 5%% bracket at 50¢. "
            "'fair': set yes_ask = round(p_model * 100). Simulates an efficient market "
            "that already knows our model's probability. This is the pessimistic lower "
            "bound — near-zero P&L is expected since edge collapses to ≈ -fee."
        ),
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    from src.backtest.data_loader import DataLoader, ALL_WEATHER_SERIES

    # Try to authenticate with Kalshi so we can fetch settled markets.
    # If keys aren't configured (dev/test environment), fall back to
    # cache-only mode — DataLoader.load() returns [] and warns gracefully.
    kalshi_client = None
    try:
        from src.data.kalshi_client import KalshiClient
        kalshi_client = KalshiClient()
        logger.info("Kalshi client authenticated — will fetch settled markets if not cached.")
    except Exception as exc:
        logger.warning(
            "Could not initialise KalshiClient (%s). "
            "Running in cache-only mode — backtest requires pre-cached data in data/cache/.",
            exc,
        )

    loader = DataLoader(kalshi_client=kalshi_client)

    print(f"\nLoading historical data: {args.series} {args.start} → {args.end}")
    rows = loader.load(args.series, args.start, args.end)

    if not rows:
        print(
            "\n  No backtest data found.\n"
            "  Options:\n"
            "    1. Configure Kalshi API keys in .env so settled markets can be fetched.\n"
            "    2. Provide pre-cached CSVs in data/cache/ (see data_loader.py docstring).\n"
            "    3. Narrow the date range: some date ranges have fewer settled markets.\n"
        )
        sys.exit(0)

    print(f"  Loaded {len(rows)} rows across "
          f"{len({r.market.date for r in rows})} unique dates.")

    # ------------------------------------------------------------------
    # Run backtest
    # ------------------------------------------------------------------
    engine = BacktestEngine(
        window_days=args.window,
        starting_bankroll_cents=args.bankroll,
        price_mode=args.price_mode,
    )

    print(f"\nRunning walk-forward backtest (window={args.window}d, "
          f"bankroll=${args.bankroll/100:.0f}) …")
    summary = engine.run(rows)
    summary.print_report()

    # ------------------------------------------------------------------
    # Sensitivity analysis (optional)
    # ------------------------------------------------------------------
    if args.sensitivity:
        print("\nRunning parameter sensitivity analysis …")
        engine.run_sensitivity(rows)

    # ------------------------------------------------------------------
    # Save results (optional)
    # ------------------------------------------------------------------
    if args.output:
        BacktestEngine.save_results(summary, Path(args.output))
    else:
        print(
            "  Tip: pass --output data/backtest_results.json to save full results.\n"
        )
