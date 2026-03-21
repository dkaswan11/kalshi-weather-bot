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
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from src.config import settings

logger = logging.getLogger(__name__)

_ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
_REQUEST_TIMEOUT = 30

# Mapping from 3-letter Kalshi city codes → canonical city name (matches risk_manager.CITY_COORDS)
CITY_CODE_MAP: dict[str, str] = {
    "CHI": "chicago",      "NYC": "new_york",     "LAX": "los_angeles",
    "MIA": "miami",        "PHX": "phoenix",       "DEN": "denver",
    "SEA": "seattle",      "BOS": "boston",        "ATL": "atlanta",
    "DAL": "dallas",       "DFW": "dallas",        "HOU": "houston",
    "MSP": "minneapolis",  "DET": "detroit",       "PHL": "philadelphia",
    "SFO": "san_francisco","LAS": "las_vegas",     "PDX": "portland",
    "CLT": "charlotte",    "BNA": "nashville",     "MCI": "kansas_city",
    "SLC": "salt_lake_city","MSY": "new_orleans",  "CVG": "cincinnati",
    "IND": "indianapolis", "STL": "st_louis",      "MEM": "memphis",
    "TPA": "tampa",        "SAT": "san_antonio",   "SAN": "san_diego",
    "SMF": "sacramento",
}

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

# Kalshi temperature ticker format (KXHIGH series):
#   KXHIGH-{CITY3}-{YYYYMMDD}-{TEMP}
#   e.g. KXHIGH-CHI-20240715-73   (Chicago, July 15 2024, bracket starting at 73°F)
#
# The bracket is always 1°F wide for exact-temperature markets.
# For range markets the format may be KXHIGH-CHI-20240715-70T75 (bracket [70, 75)).
_TICKER_RE = re.compile(
    r"KXHIGH-(?P<city>[A-Z]{2,4})-(?P<date>\d{8})-(?P<bracket>.+)",
    re.IGNORECASE,
)


def parse_ticker(ticker: str) -> Optional[dict]:
    """
    Parse a KXHIGH market ticker into its components.

    Returns None if the ticker doesn't match the expected format.
    Returned dict keys: city (str), date (str YYYY-MM-DD),
                        bracket_low (float), bracket_high (float).
    """
    m = _TICKER_RE.match(ticker)
    if not m:
        return None

    city_code = m.group("city").upper()
    city = CITY_CODE_MAP.get(city_code)
    if city is None:
        logger.warning("parse_ticker: unknown city code %r in %r", city_code, ticker)
        return None

    raw_date = m.group("date")   # YYYYMMDD
    try:
        parsed_date = date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:8]))
    except ValueError:
        logger.warning("parse_ticker: bad date %r in %r", raw_date, ticker)
        return None

    # Parse bracket: either a single number (1°F wide) or "LOWtHIGH" range
    bracket_str = m.group("bracket").upper()
    if "T" in bracket_str:
        parts = bracket_str.split("T")
        try:
            bracket_low  = float(parts[0])
            bracket_high = float(parts[1])
        except (ValueError, IndexError):
            logger.warning("parse_ticker: bad bracket %r in %r", bracket_str, ticker)
            return None
    else:
        try:
            bracket_low  = float(bracket_str)
            bracket_high = bracket_low + 1.0
        except ValueError:
            logger.warning("parse_ticker: bad bracket %r in %r", bracket_str, ticker)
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
        series_ticker: str,
        start_date: str,
        end_date: str,
    ) -> list[BacktestRow]:
        """
        Load a complete backtest dataset for a date range.

        Fetches (or loads from cache) both Kalshi market results and
        historical weather forecasts, then joins them by (city, date).

        Returns rows sorted by date, oldest first.
        """
        markets = self.load_settled_markets(series_ticker, start_date, end_date)
        if not markets:
            logger.warning("load: no settled markets found for %s %s–%s",
                           series_ticker, start_date, end_date)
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
        series_ticker: str,
        start_date: str,
        end_date: str,
    ) -> list[MarketRecord]:
        """
        Load settled Kalshi markets, using cache if available.
        """
        cache_path = self._market_cache_path(series_ticker, start_date, end_date)

        if cache_path.exists():
            logger.info("load_settled_markets: loading from cache %s", cache_path)
            return self._read_market_csv(cache_path)

        if self._kalshi is None:
            logger.warning(
                "load_settled_markets: no KalshiClient provided and no cache at %s. "
                "Returning empty list.",
                cache_path,
            )
            return []

        markets = self._fetch_settled_markets(series_ticker, start_date, end_date)
        self._write_market_csv(cache_path, markets)
        return markets

    def _fetch_settled_markets(
        self, series_ticker: str, start_date: str, end_date: str
    ) -> list[MarketRecord]:
        """Fetch all settled markets via Kalshi API, filter to date range."""
        from src.data.kalshi_client import _retry

        records: list[MarketRecord] = []
        cursor = None
        start_ts = _date_to_ts(start_date)
        end_ts   = _date_to_ts(end_date, end_of_day=True)

        while True:
            resp = _retry(
                self._kalshi._markets.get_markets,
                series_ticker=series_ticker,
                status="settled",
                min_close_ts=start_ts,
                max_close_ts=end_ts,
                limit=200,
                cursor=cursor,
            )
            page = resp.markets or []
            for m in page:
                parsed = parse_ticker(m.ticker or "")
                if parsed is None:
                    continue
                records.append(MarketRecord(
                    ticker=m.ticker or "",
                    city=parsed["city"],
                    date=parsed["date"],
                    bracket_low=parsed["bracket_low"],
                    bracket_high=parsed["bracket_high"],
                    result=(m.result or "").lower(),
                    last_price_yes=int(m.last_price or m.yes_ask or 50),
                    close_time=str(m.close_time) if m.close_time else "",
                ))
            cursor = resp.cursor
            if not cursor or not page:
                break

        logger.info("_fetch_settled_markets: fetched %d records", len(records))
        return records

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

def _date_to_ts(date_str: str, end_of_day: bool = False) -> int:
    """Convert YYYY-MM-DD to a Unix timestamp (seconds). Used for Kalshi API filters."""
    import datetime as dt
    d = dt.datetime.fromisoformat(date_str)
    if end_of_day:
        d = d.replace(hour=23, minute=59, second=59)
    return int(d.timestamp())
