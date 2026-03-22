"""
Historical data fetcher + CSV cache for backtesting.

Two data sources are combined to build a backtest dataset:

1. KALSHI SETTLED MARKETS (via API)
   get_markets(status='settled', series_ticker='KXHIGH') returns every
   temperature market that has already resolved, including the YES/NO result
   and the last traded price before settlement.

2. OPEN-METEO WEATHER DATA (via HTTP)
   a) Historical Forecast API  — what the deterministic model predicted
      for a given city on a given date (the "forecast" we would have had).
      Endpoint: https://historical-forecast-api.open-meteo.com/v1/forecast

   b) Weather Archive API      — what the temperature actually was
      (ERA5 reanalysis, the official settlement truth).
      Endpoint: https://archive-api.open-meteo.com/v1/archive

ENSEMBLE LIMITATION:
   Open-Meteo does not archive historical ensemble member runs — only
   current/near-future ensemble data is available. For backtesting, we
   synthesize ensemble spread by taking the deterministic forecast and
   adding Gaussian noise scaled to known GFS forecast error statistics.

   Default synthetic ensemble:
     - Members: 31 (matching live GFS ensemble count)
     - Noise std: 3.0°F (typical GFS 24h temperature forecast error)
     - Seed: fixed per (lat, lon, date) for reproducibility

   This is documented as a limitation. When you deploy live, you get real
   ensemble members; the backtest approximates their spread.

CACHING:
   All fetched data is saved as CSV in data/cache/ so re-runs don't hit
   the API again. Cache key = (series_ticker or lat/lon) + date range.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Union

import numpy as np
import requests

from src.config import settings

logger = logging.getLogger(__name__)

_ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
_REQUEST_TIMEOUT = 30

# ---------------------------------------------------------------------------
# Kalshi weather series registry
#
# Actual Kalshi ticker format (as of 2026): KXHIGH{SUFFIX}-{YYMONDD}-{BRACKET}
#   e.g. KXHIGHCHI-26MAR22-B64.5
#
#   SUFFIX   = city suffix in the series name (part after "KXHIGH")
#   YYMONDD  = date encoded as 2-digit year + 3-letter month + 2-digit day
#              e.g. 26MAR22 → 2026-03-22
#   BRACKET  = B{midpoint}  → bracket [midpoint-0.5, midpoint+0.5)
#                             e.g. B64.5 → [64, 65)
#            = T{threshold} → above/below threshold market (skipped for bracket strategy)
# ---------------------------------------------------------------------------

# Map from the suffix after "KXHIGH" in a series ticker → canonical city name.
# Only cities that have entries in CITY_COORDS are included.
CITY_SUFFIX_MAP: dict[str, str] = {
    "CHI":   "chicago",
    "MIA":   "miami",
    "LAX":   "los_angeles",
    "TBOS":  "boston",
    "TSEA":  "seattle",
    "TMIN":  "minneapolis",
    "TPHX":  "phoenix",
    "DEN":   "denver",
    "THOU":  "houston",
    "TDAL":  "dallas",
    "TSFO":  "san_francisco",
    "TATL":  "atlanta",
    "TLV":   "las_vegas",
    "PHIL":  "philadelphia",
    "TSATX": "san_antonio",
    "NY":    "new_york",
}

# Backwards-compatibility alias (tests and external code may import CITY_CODE_MAP).
CITY_CODE_MAP = CITY_SUFFIX_MAP

# All active Kalshi daily-high-temperature series that map to cities in CITY_COORDS.
# Pass this list (or a subset) to DataLoader.load() instead of the old "KXHIGH" shorthand.
ALL_WEATHER_SERIES: list[str] = [
    "KXHIGHCHI",    # Chicago
    "KXHIGHMIA",    # Miami
    "KXHIGHLAX",    # Los Angeles
    "KXHIGHTBOS",   # Boston
    "KXHIGHTSEA",   # Seattle
    "KXHIGHTMIN",   # Minneapolis
    "KXHIGHTPHX",   # Phoenix
    "KXHIGHDEN",    # Denver
    "KXHIGHTHOU",   # Houston
    "KXHIGHTDAL",   # Dallas
    "KXHIGHTSFO",   # San Francisco
    "KXHIGHTATL",   # Atlanta
    "KXHIGHTLV",    # Las Vegas
    "KXHIGHPHIL",   # Philadelphia
    "KXHIGHTSATX",  # San Antonio
    "KXHIGHNY",     # New York
]

# City → (lat, lon) — duplicated from risk_manager so data_loader has no strategy import.
CITY_COORDS: dict[str, tuple[float, float]] = {
    "chicago":       (41.98, -87.90), "new_york":      (40.64, -73.78),
    "los_angeles":   (33.94, -118.41),"miami":         (25.80, -80.29),
    "phoenix":       (33.44, -112.01),"denver":        (39.86, -104.67),
    "seattle":       (47.45, -122.31),"boston":        (42.36, -71.01),
    "atlanta":       (33.64, -84.43), "dallas":        (32.90, -97.04),
    "houston":       (29.99, -95.34), "minneapolis":   (44.88, -93.22),
    "detroit":       (42.21, -83.35), "philadelphia":  (39.87, -75.24),
    "san_francisco": (37.62, -122.38),"las_vegas":     (36.08, -115.15),
    "portland":      (45.59, -122.60),"charlotte":     (35.21, -80.95),
    "nashville":     (36.12, -86.68), "kansas_city":   (39.30, -94.71),
    "salt_lake_city":(40.79, -111.98),"new_orleans":   (29.99, -90.26),
    "cincinnati":    (39.05, -84.67), "indianapolis":  (39.72, -86.29),
    "st_louis":      (38.75, -90.37), "memphis":       (35.04, -89.98),
    "tampa":         (27.98, -82.53), "san_antonio":   (29.53, -98.47),
    "san_diego":     (32.73, -117.19),"sacramento":    (38.70, -121.59),
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class MarketRecord:
    """One settled Kalshi temperature market."""
    ticker: str
    city: str             # canonical lowercase city name
    date: str             # YYYY-MM-DD — the day of the temperature reading
    bracket_low: float    # lower bound of bracket (°F), inclusive
    bracket_high: float   # upper bound of bracket (°F), exclusive
    result: str           # 'yes' or 'no' — how the market settled
    last_price_yes: int   # last traded price for YES in cents (our entry proxy)
    close_time: str       # ISO 8601 close timestamp


@dataclass
class WeatherRecord:
    """Historical weather data for one city + date."""
    city: str
    date: str             # YYYY-MM-DD
    lat: float
    lon: float
    forecast_high_f: float   # deterministic model forecast of daily high (°F)
    actual_high_f: float     # observed daily max from ERA5 archive (°F)
    ensemble_members: list[float] = field(default_factory=list)
    # ^ synthesized members: forecast_high_f + Gaussian noise (see module docstring)


@dataclass
class BacktestRow:
    """One complete row ready for the engine: market + matching weather."""
    market: MarketRecord
    weather: WeatherRecord


# ---------------------------------------------------------------------------
# Ticker parsing
# ---------------------------------------------------------------------------

# Kalshi temperature ticker format (actual as of 2026):
#   KXHIGH{SUFFIX}-{YYMONDD}-{BRACKET}
#   e.g. KXHIGHCHI-26MAR22-B64.5   (Chicago, March 22 2026, bracket [64, 65))
#        KXHIGHTBOS-26MAR22-T56    (Boston, threshold above/below 56° — skipped)
#
# BRACKET types:
#   B{midpoint} — bracket market, [midpoint-0.5, midpoint+0.5)
#   T{temp}     — threshold market (above OR below), not usable as a bracket → returns None
_TICKER_RE = re.compile(
    r"KXHIGH(?P<suffix>[A-Z0-9]+)-(?P<date>\d{2}[A-Z]{3}\d{2})-(?P<bracket>[BT]\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_ticker(ticker: str) -> Optional[dict]:
    """
    Parse a Kalshi KXHIGH market ticker into its components.

    Supports the current Kalshi format: KXHIGH{SUFFIX}-{YYMONDD}-{BRACKET}
    e.g. KXHIGHCHI-26MAR22-B64.5 → chicago, 2026-03-22, bracket [64, 65)

    Returns None if:
    - The ticker doesn't match the KXHIGH format
    - The city suffix is not in CITY_SUFFIX_MAP
    - The date cannot be parsed
    - The bracket is a threshold market (T prefix) — we only trade brackets

    Returned dict keys: city (str), date (str YYYY-MM-DD),
                        bracket_low (float), bracket_high (float).
    """
    m = _TICKER_RE.match(ticker)
    if not m:
        return None

    # Threshold markets (T prefix) are above/below markets — skip them.
    # We only trade bracket (B prefix) markets where the bracket is unambiguous.
    bracket_str = m.group("bracket").upper()
    if bracket_str.startswith("T"):
        return None

    suffix = m.group("suffix").upper()
    city = CITY_SUFFIX_MAP.get(suffix)
    if city is None:
        logger.warning("parse_ticker: unknown city suffix %r in %r", suffix, ticker)
        return None

    # Date format: YYMONDD → e.g. 26MAR22 → 2026-03-22
    raw_date = m.group("date")
    try:
        parsed_date = datetime.strptime(raw_date.upper(), "%y%b%d").date()
    except ValueError:
        logger.warning("parse_ticker: bad date %r in %r", raw_date, ticker)
        return None

    # Bracket: B{midpoint} → [midpoint-0.5, midpoint+0.5)
    # e.g. B64.5 → [64.0, 65.0)
    try:
        midpoint     = float(bracket_str[1:])   # remove "B" prefix
        bracket_low  = midpoint - 0.5
        bracket_high = midpoint + 0.5
    except ValueError:
        logger.warning("parse_ticker: bad bracket value %r in %r", bracket_str, ticker)
        return None

    return {
        "city": city,
        "date": parsed_date.isoformat(),
        "bracket_low": bracket_low,
        "bracket_high": bracket_high,
    }


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Fetches, parses, and caches historical market + weather data.

    Usage:
        loader = DataLoader()
        rows = loader.load("KXHIGH", "2024-01-01", "2024-06-30")
        # rows: list[BacktestRow] sorted by date
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        kalshi_client=None,
        session: Optional[requests.Session] = None,
        n_synthetic_members: int = 31,
        synthetic_noise_std: float = 3.0,
        rng_seed: Optional[int] = 42,
    ) -> None:
        """
        Args:
            cache_dir:             Where to write CSV caches (default: settings.CACHE_DIR).
            kalshi_client:         Authenticated KalshiClient. Pass None to skip Kalshi fetch.
            session:               requests.Session (injected for testing).
            n_synthetic_members:   Number of synthetic ensemble members to generate.
            synthetic_noise_std:   Std dev (°F) of Gaussian noise added to forecast.
                                   3.0°F is typical GFS 24h MAE for US cities.
            rng_seed:              Seed for reproducibility. Set None for random.
        """
        self._cache_dir = Path(cache_dir or settings.CACHE_DIR)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._kalshi = kalshi_client
        self._session = session or requests.Session()
        self._n_members = n_synthetic_members
        self._noise_std = synthetic_noise_std
        self._rng = np.random.default_rng(rng_seed)

    # ------------------------------------------------------------------
    # Top-level load
    # ------------------------------------------------------------------

    def load(
        self,
        series_ticker: Union[str, list[str]],
        start_date: str,
        end_date: str,
    ) -> list[BacktestRow]:
        """
        Load a complete backtest dataset for a date range.

        Args:
            series_ticker: A single Kalshi series ticker (e.g. "KXHIGHCHI"),
                           a list of tickers, or "KXHIGH" as shorthand for
                           ALL_WEATHER_SERIES (all supported cities).
            start_date:    YYYY-MM-DD start of backtest range (inclusive).
            end_date:      YYYY-MM-DD end of backtest range (inclusive).

        Fetches (or loads from cache) both Kalshi market results and
        historical weather forecasts, then joins them by (city, date).

        Returns rows sorted by date, oldest first.
        """
        # Expand shorthand "KXHIGH" → all city series
        if series_ticker == "KXHIGH":
            series_list = ALL_WEATHER_SERIES
        elif isinstance(series_ticker, str):
            series_list = [series_ticker]
        else:
            series_list = list(series_ticker)

        markets = self.load_settled_markets(series_list, start_date, end_date)
        if not markets:
            display = series_ticker if isinstance(series_ticker, str) else f"{len(series_list)} series"
            logger.warning("load: no settled markets found for %s %s–%s",
                           display, start_date, end_date)
            return []

        # Collect all unique (city, date) pairs so we can batch-fetch weather
        city_date_pairs = {(m.city, m.date) for m in markets}
        weather_map: dict[tuple[str, str], WeatherRecord] = {}
        for city, d in city_date_pairs:
            coords = CITY_COORDS.get(city)
            if coords is None:
                logger.warning("load: no coords for city %r, skipping", city)
                continue
            lat, lon = coords
            rec = self.load_weather_record(city, lat, lon, d)
            if rec:
                weather_map[(city, d)] = rec

        rows: list[BacktestRow] = []
        for mkt in markets:
            weather = weather_map.get((mkt.city, mkt.date))
            if weather is None:
                logger.debug("load: no weather data for %s %s — skipping", mkt.city, mkt.date)
                continue
            rows.append(BacktestRow(market=mkt, weather=weather))

        rows.sort(key=lambda r: r.market.date)
        logger.info("load: assembled %d backtest rows (%s %s–%s)",
                    len(rows), series_ticker, start_date, end_date)
        return rows

    # ------------------------------------------------------------------
    # Kalshi settled markets
    # ------------------------------------------------------------------

    def load_settled_markets(
        self,
        series_tickers: Union[str, list[str]],
        start_date: str,
        end_date: str,
    ) -> list[MarketRecord]:
        """
        Load settled Kalshi markets for one or more series, using per-series cache.

        Each series is cached separately so adding a new city doesn't invalidate
        the cache for cities already fetched.
        """
        if isinstance(series_tickers, str):
            series_tickers = [series_tickers]

        all_markets: list[MarketRecord] = []
        for series in series_tickers:
            cache_path = self._market_cache_path(series, start_date, end_date)

            if cache_path.exists():
                logger.info("load_settled_markets[%s]: loading from cache %s", series, cache_path)
                all_markets.extend(self._read_market_csv(cache_path))
                continue

            if self._kalshi is None:
                logger.warning(
                    "load_settled_markets[%s]: no KalshiClient and no cache at %s. Skipping.",
                    series, cache_path,
                )
                continue

            try:
                markets = self._fetch_settled_markets(series, start_date, end_date)
            except Exception as exc:
                logger.warning(
                    "load_settled_markets[%s]: fetch failed (%s). "
                    "Skipping this series — others continue.",
                    series, exc,
                )
                continue
            self._write_market_csv(cache_path, markets)
            all_markets.extend(markets)

        return all_markets

    def _fetch_settled_markets(
        self, series_ticker: str, start_date: str, end_date: str
    ) -> list[MarketRecord]:
        """
        Fetch all settled markets via raw HTTP, bypassing the SDK's pydantic model.

        Why raw requests instead of the SDK's get_markets()?
        The Kalshi API now returns status='finalized' for resolved markets.
        The installed SDK (2.1.4) only allows ('initialized', 'active', 'closed',
        'settled', 'determined') in its pydantic model — so it raises
        ValidationError before we ever see the data. Making the HTTP call
        ourselves and parsing the raw JSON avoids this entirely.

        Entry price limitation:
          Kalshi does not expose intraday price history for settled markets.
          'previous_price_dollars' is captured at the settlement tick and is
          1¢/99¢ for ~94% of bracket markets (outcome already certain).
          We accept it only when it's in [5, 95] (genuine uncertainty), then
          fall back to bid/ask midpoint in the same range, then 50¢.
          50¢ is the honest neutral baseline when no pre-entry price exists;
          the backtest should be read as a signal-quality test rather than
          a realistic P&L simulation.  VWAP via /trades is not attempted
          because Kalshi returns 404 for that endpoint on finalized markets.
        """
        _BASE = "https://api.elections.kalshi.com/trade-api/v2"
        auth  = self._kalshi._client.kalshi_auth  # KalshiAuth from the SDK

        records: list[MarketRecord] = []
        cursor: Optional[str] = None
        start_ts = _date_to_ts(start_date)
        end_ts   = _date_to_ts(end_date, end_of_day=True)

        while True:
            params: dict = {
                "series_ticker": series_ticker,
                "status": "settled",
                "min_close_ts": start_ts,
                "max_close_ts": end_ts,
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor

            url = f"{_BASE}/markets"
            headers = auth.create_auth_headers("GET", url)
            headers["Content-Type"] = "application/json"

            resp = self._session.get(url, params=params, headers=headers,
                                     timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()

            for m in data.get("markets") or []:
                ticker = m.get("ticker") or ""
                parsed = parse_ticker(ticker)
                if parsed is None:
                    continue

                close_time = str(m.get("close_time") or "")

                # Entry price: best available pre-settlement price in cents.
                # VWAP is not attempted here — see docstring.
                #
                # Kalshi does not keep intraday price snapshots for settled
                # markets. The 'previous_price_dollars' field is captured at
                # the moment just before the final settlement tick. For ~94%
                # of bracket markets this is already 1¢ or 99¢ (outcome is
                # already certain), so it is NOT a useful pre-entry proxy.
                # We only accept prices in [5, 95] (genuinely uncertain range).
                # The ~6% of markets still in that range get a real price;
                # the rest fall back to 50¢ (neutral baseline).
                #
                # The bid/ask midpoint is filtered the same way inside
                # _midpoint_cents (it rejects values outside [1,99]).
                # We add an additional [5,95] gate here for consistency.
                prev_cents = _dollars_to_cents(m.get("previous_price_dollars"))
                mid_cents  = _midpoint_cents(
                    m.get("previous_yes_bid_dollars"),
                    m.get("previous_yes_ask_dollars"),
                )
                # Only use these prices if they reflect genuine uncertainty.
                entry_price: int
                if prev_cents is not None and 5 <= prev_cents <= 95:
                    entry_price = prev_cents
                elif mid_cents is not None and 5 <= mid_cents <= 95:
                    entry_price = mid_cents
                else:
                    entry_price = 50

                records.append(MarketRecord(
                    ticker=ticker,
                    city=parsed["city"],
                    date=parsed["date"],
                    bracket_low=parsed["bracket_low"],
                    bracket_high=parsed["bracket_high"],
                    result=(m.get("result") or "").lower(),
                    last_price_yes=entry_price,
                    close_time=close_time,
                ))

            cursor = data.get("cursor")
            if not cursor or not data.get("markets"):
                break

        logger.info("_fetch_settled_markets: fetched %d records", len(records))
        return records

    def _fetch_market_vwap(
        self,
        ticker: str,
        close_time: str,
        auth,
        base_url: str,
    ) -> Optional[int]:
        """
        Compute the VWAP of YES-side trades in the final 2 hours before market close.

        Why VWAP over the last 2 hours?
        A limit-order bot entering a position would fill at prices prevailing
        in the run-up to close, not at a single last-traded snapshot. The 2-hour
        window captures the price discovery period when weather data is firmest
        and trading volume is highest, giving a realistic entry price estimate.

        Returns the VWAP in cents (rounded), or None if:
        - close_time is missing/unparseable
        - no trades exist in the window
        - the HTTP request fails for any reason (caller falls back to last_price)
        """
        if not close_time:
            return None

        # Parse close_time; handle both 'Z' suffix and '+00:00' offset.
        try:
            close_dt = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
        except ValueError:
            logger.warning("_fetch_market_vwap: unparseable close_time %r for %s",
                           close_time, ticker)
            return None

        window_start = close_dt - timedelta(hours=2)
        min_ts = int(window_start.timestamp())
        max_ts = int(close_dt.timestamp())

        url = f"{base_url}/markets/{ticker}/trades"
        headers = auth.create_auth_headers("GET", url)
        headers["Content-Type"] = "application/json"

        total_value = 0   # sum(yes_price × count)
        total_count = 0   # sum(count)
        cursor: Optional[str] = None

        while True:
            params: dict = {"min_ts": min_ts, "max_ts": max_ts, "limit": 200}
            if cursor:
                params["cursor"] = cursor

            try:
                resp = self._session.get(url, params=params, headers=headers,
                                         timeout=_REQUEST_TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                # 404 is expected for settled/finalized markets (Kalshi only keeps
                # trade history for active markets). Log at DEBUG so it doesn't
                # flood logs during backtest cache refresh; other errors at WARNING.
                is_404 = "404" in str(exc)
                log = logger.debug if is_404 else logger.warning
                log("_fetch_market_vwap: request failed for %s: %s", ticker, exc)
                return None

            for trade in data.get("trades") or []:
                price = trade.get("yes_price")
                count = trade.get("count") or 0
                if price is not None and count > 0:
                    total_value += price * count
                    total_count += count

            cursor = data.get("cursor")
            if not cursor or not data.get("trades"):
                break

        if total_count == 0:
            return None

        return round(total_value / total_count)

    # ------------------------------------------------------------------
    # Weather data
    # ------------------------------------------------------------------

    def load_weather_record(
        self,
        city: str,
        lat: float,
        lon: float,
        target_date: str,
    ) -> Optional[WeatherRecord]:
        """
        Load weather record for one city/date, using cache if available.
        Returns None on fetch failure (logs warning).
        """
        cache_path = self._weather_cache_path(lat, lon, target_date)

        if cache_path.exists():
            return self._read_weather_csv(cache_path, city, lat, lon)

        try:
            rec = self._fetch_weather_record(city, lat, lon, target_date)
            self._write_weather_csv(cache_path, rec)
            return rec
        except Exception as exc:
            logger.warning("load_weather_record: failed for %s %s: %s", city, target_date, exc)
            return None

    def _fetch_weather_record(
        self,
        city: str,
        lat: float,
        lon: float,
        target_date: str,
    ) -> WeatherRecord:
        """
        Fetch deterministic forecast + actual observed high for one city/date.
        Synthesizes ensemble spread from forecast + Gaussian noise.
        """
        # Fetch actual high (ERA5 reanalysis — settlement truth)
        actual_high = self._fetch_actual_high(lat, lon, target_date)

        # Fetch deterministic forecast (what the model predicted 24h before)
        forecast_day_before = (
            date.fromisoformat(target_date) - timedelta(days=1)
        ).isoformat()
        forecast_high = self._fetch_forecast_high(lat, lon, target_date, forecast_day_before)

        # Synthesize ensemble members from the deterministic forecast
        # seed = deterministic hash of (lat, lon, date) for reproducibility
        seed = int(hashlib.md5(f"{lat:.3f}_{lon:.3f}_{target_date}".encode()).hexdigest(), 16) % (2**31)
        rng = np.random.default_rng(seed)
        noise = rng.normal(loc=0.0, scale=self._noise_std, size=self._n_members)
        members = (forecast_high + noise).tolist()

        return WeatherRecord(
            city=city,
            date=target_date,
            lat=lat,
            lon=lon,
            forecast_high_f=round(forecast_high, 1),
            actual_high_f=round(actual_high, 1),
            ensemble_members=members,
        )

    def _fetch_actual_high(self, lat: float, lon: float, target_date: str) -> float:
        """Fetch observed daily max temperature (°F) from ERA5 archive."""
        resp = self._session.get(
            _ARCHIVE_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": target_date,
                "end_date": target_date,
                "daily": "temperature_2m_max",
                "temperature_unit": "fahrenheit",
                "timezone": "UTC",
            },
            timeout=_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        values = data.get("daily", {}).get("temperature_2m_max", [])
        if not values:
            raise ValueError(f"No actual high data for {lat},{lon} on {target_date}")
        return float(values[0])

    def _fetch_forecast_high(
        self,
        lat: float,
        lon: float,
        target_date: str,
        forecast_init_date: str,
    ) -> float:
        """
        Fetch the deterministic GFS forecast high for target_date,
        initialized on forecast_init_date (the day before = 24h forecast).
        """
        resp = self._session.get(
            _FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": forecast_init_date,
                "end_date": target_date,
                "hourly": "temperature_2m",
                "models": "gfs_seamless",
                "temperature_unit": "fahrenheit",
                "timezone": "UTC",
            },
            timeout=_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        temps = hourly.get("temperature_2m", [])

        # Extract hours that fall on target_date and find the max
        target_prefix = target_date + "T"
        target_temps = [
            t for h, t in zip(times, temps)
            if h and h.startswith(target_prefix) and t is not None
        ]
        if not target_temps:
            raise ValueError(
                f"No forecast hours for {target_date} from init {forecast_init_date}"
            )
        return float(max(target_temps))

    # ------------------------------------------------------------------
    # CSV cache helpers
    # ------------------------------------------------------------------

    def _market_cache_path(self, series_ticker: str, start: str, end: str) -> Path:
        safe = f"markets_{series_ticker}_{start}_{end}.csv".replace("/", "-")
        return self._cache_dir / safe

    def _weather_cache_path(self, lat: float, lon: float, target_date: str) -> Path:
        key = f"weather_{lat:.3f}_{lon:.3f}_{target_date}.csv".replace("-", "")
        return self._cache_dir / key

    def _write_market_csv(self, path: Path, records: list[MarketRecord]) -> None:
        if not records:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
            writer.writeheader()
            for r in records:
                writer.writerow(asdict(r))
        logger.debug("Cached %d market records to %s", len(records), path)

    def _read_market_csv(self, path: Path) -> list[MarketRecord]:
        records: list[MarketRecord] = []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    records.append(MarketRecord(
                        ticker=row["ticker"],
                        city=row["city"],
                        date=row["date"],
                        bracket_low=float(row["bracket_low"]),
                        bracket_high=float(row["bracket_high"]),
                        result=row["result"],
                        last_price_yes=int(row["last_price_yes"]),
                        close_time=row["close_time"],
                    ))
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed market CSV row: %s", exc)
        return records

    def _write_weather_csv(self, path: Path, rec: WeatherRecord) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["city", "date", "lat", "lon",
                             "forecast_high_f", "actual_high_f", "members"])
            members_str = "|".join(f"{v:.2f}" for v in rec.ensemble_members)
            writer.writerow([rec.city, rec.date, rec.lat, rec.lon,
                             rec.forecast_high_f, rec.actual_high_f, members_str])
        logger.debug("Cached weather record to %s", path)

    def _read_weather_csv(
        self, path: Path, city: str, lat: float, lon: float
    ) -> Optional[WeatherRecord]:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    members = [float(v) for v in row["members"].split("|") if v]
                    return WeatherRecord(
                        city=row.get("city", city),
                        date=row["date"],
                        lat=float(row.get("lat", lat)),
                        lon=float(row.get("lon", lon)),
                        forecast_high_f=float(row["forecast_high_f"]),
                        actual_high_f=float(row["actual_high_f"]),
                        ensemble_members=members,
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning("Malformed weather CSV row in %s: %s", path, exc)
        return None


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _dollars_to_cents(val) -> Optional[int]:
    """
    Convert a Kalshi dollar-string ('0.4500') to integer cents (45).

    Returns None if:
    - val is None / empty
    - val cannot be parsed as a float
    - the resulting cents is outside [1, 99] (post-settlement 0¢/100¢ prices
      are deliberately excluded — they reflect finalized outcomes, not
      meaningful pre-settlement market prices)
    """
    if val is None:
        return None
    try:
        cents = round(float(val) * 100)
        return cents if 1 <= cents <= 99 else None
    except (TypeError, ValueError):
        return None


def _midpoint_cents(bid_dollars, ask_dollars) -> Optional[int]:
    """
    Return the bid/ask midpoint in integer cents, or None if not computable.
    The midpoint is only returned if both values parse and the result falls
    in [1, 99] (same reasoning as _dollars_to_cents).
    """
    bid = _dollars_to_cents(bid_dollars)
    ask = _dollars_to_cents(ask_dollars)
    if bid is None or ask is None:
        return None
    mid = round((bid + ask) / 2)
    return mid if 1 <= mid <= 99 else None


def _date_to_ts(date_str: str, end_of_day: bool = False) -> int:
    """Convert YYYY-MM-DD to a Unix timestamp (seconds). Used for Kalshi API filters."""
    import datetime as dt
    d = dt.datetime.fromisoformat(date_str)
    if end_of_day:
        d = d.replace(hour=23, minute=59, second=59)
    return int(d.timestamp())
