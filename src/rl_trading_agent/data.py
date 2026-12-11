"""Price data for the RL execution environment.

Real data comes from the Yahoo Finance public chart API (no key needed).
If the network fetch fails, the loader falls back to clearly labelled
synthetic geometric-Brownian-motion prices so the package still runs
offline -- the fallback is always flagged in the returned metadata and
in any experiment output, never silently passed off as real data.
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

YAHOO_URL = (
    "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?range={range_}&interval=1d"
)


def fetch_yahoo_daily(symbol: str, range_: str = "6y", timeout: int = 25) -> pd.DataFrame:
    """Fetch daily OHLCV bars from Yahoo Finance.

    Returns a DataFrame with columns Date/Open/High/Low/Close/Volume.
    Raises RuntimeError on any network or parsing failure.
    """
    url = YAHOO_URL.format(symbol=symbol, range_=range_)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
    except Exception as exc:  # network error, timeout, bad JSON
        raise RuntimeError(f"Yahoo Finance fetch failed for {symbol}: {exc}") from exc
    try:
        result = payload["chart"]["result"][0]
        quote = result["indicators"]["quote"][0]
        stamps = result["timestamp"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Yahoo Finance returned an unexpected payload for {symbol}") from exc
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(stamps, unit="s", utc=True).tz_convert("Asia/Kolkata").date,
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": quote["volume"],
        }
    )
    return df.dropna().reset_index(drop=True)


def gbm_prices(
    n: int,
    s0: float = 100.0,
    mu: float = 0.0,
    sigma: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    """Simulate a geometric-Brownian-motion price path (SYNTHETIC data)."""
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0, 1.0, size=n)
    log_rets = (mu - 0.5 * sigma**2) + sigma * shocks
    path = np.empty(n)
    path[0] = s0
    path[1:] = s0 * np.exp(np.cumsum(log_rets[1:]))
    return path


def synthetic_frame(n: int = 1500, s0: float = 100.0, sigma: float = 0.02, seed: int = 0) -> pd.DataFrame:
    """Build a synthetic OHLCV frame from a GBM path (labelled synthetic)."""
    prices = gbm_prices(n, s0=s0, sigma=sigma, seed=seed)
    rng = np.random.default_rng(seed + 1)
    opens = np.concatenate([[prices[0]], prices[:-1]])
    highs = np.maximum(opens, prices) * (1 + rng.uniform(0, 0.002, size=n))
    lows = np.minimum(opens, prices) * (1 - rng.uniform(0, 0.002, size=n))
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    dates = pd.date_range("2020-01-01", periods=n, freq="B").date
    return pd.DataFrame(
        {"Date": dates, "Open": opens, "High": highs, "Low": lows, "Close": prices, "Volume": volume}
    )


def load_data(symbol: str = "AAPL", range_: str = "6y") -> tuple[pd.DataFrame, str]:
    """Load daily bars, preferring real Yahoo data.

    Returns (frame, source) where source is "yahoo" or "synthetic-gbm".
    """
    try:
        return fetch_yahoo_daily(symbol, range_=range_), "yahoo"
    except RuntimeError:
        return synthetic_frame(), "synthetic-gbm"


def daily_volatility(close: np.ndarray) -> float:
    """Annualised-free daily log-return volatility (std of log returns)."""
    log_rets = np.diff(np.log(close))
    return float(np.std(log_rets))


class WindowSampler:
    """Samples fixed-length price/volume windows from a daily frame.

    Train and test splits are separated by calendar date so out-of-sample
    evaluation never sees training windows.
    """

    def __init__(self, frame: pd.DataFrame, split_date: str = "2024-01-01"):
        self.frame = frame.reset_index(drop=True)
        split = pd.to_datetime(split_date).date()
        dates = pd.to_datetime(self.frame["Date"]).dt.date
        self.train = self.frame[dates < split].reset_index(drop=True)
        self.test = self.frame[dates >= split].reset_index(drop=True)
        if len(self.train) < 50 or len(self.test) < 50:
            raise ValueError("not enough bars on one side of the split date")

    def sample_windows(self, n: int, steps: int, split: str, seed: int = 0):
        """Return a list of (prices, volumes) windows, each steps+1 long."""
        frame = self.train if split == "train" else self.test
        closes = frame["Close"].to_numpy(dtype=float)
        volumes = frame["Volume"].to_numpy(dtype=float)
        max_start = len(frame) - (steps + 1)
        if max_start < 1:
            raise ValueError("frame too short for the requested window length")
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, max_start + 1, size=n)
        return [
            (closes[s : s + steps + 1].copy(), volumes[s : s + steps + 1].copy())
            for s in starts
        ]

    def sigma(self, split: str = "train") -> float:
        frame = self.train if split == "train" else self.test
        return daily_volatility(frame["Close"].to_numpy(dtype=float))
