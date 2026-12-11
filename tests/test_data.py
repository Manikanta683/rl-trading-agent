"""Tests for data loading, the GBM fallback and window sampling."""

import io
import json

import numpy as np
import pandas as pd
import pytest

import rl_trading_agent.data as data_mod
from rl_trading_agent.data import (
    WindowSampler,
    daily_volatility,
    fetch_yahoo_daily,
    gbm_prices,
    load_data,
    synthetic_frame,
)

CANNED = {
    "chart": {
        "result": [
            {
                "timestamp": [1704067200, 1704153600, 1704240000],
                "indicators": {
                    "quote": [
                        {
                            "open": [100.0, 101.0, 102.0],
                            "high": [101.0, 102.0, 103.0],
                            "low": [99.0, 100.0, 101.0],
                            "close": [100.5, 101.5, 102.5],
                            "volume": [1000, 2000, 1500],
                        }
                    ]
                },
            }
        ]
    }
}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_gbm_prices_shape_and_sign():
    path = gbm_prices(50, s0=100.0, seed=1)
    assert len(path) == 50
    assert path[0] == pytest.approx(100.0)
    assert np.all(path > 0)

def test_gbm_reproducible_with_seed():
    assert np.allclose(gbm_prices(20, seed=7), gbm_prices(20, seed=7))
    assert not np.allclose(gbm_prices(20, seed=7), gbm_prices(20, seed=8))


def test_synthetic_frame_columns():
    df = synthetic_frame(n=100)
    assert list(df.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 100
    assert (df["Close"] > 0).all()


def test_fetch_yahoo_parses_canned_payload(monkeypatch):
    def fake_urlopen(req, timeout=25):
        return FakeResponse(json.dumps(CANNED).encode())

    monkeypatch.setattr(data_mod.urllib.request, "urlopen", fake_urlopen)
    df = fetch_yahoo_daily("FAKE")
    assert list(df["Close"]) == [100.5, 101.5, 102.5]
    assert list(df["Volume"]) == [1000, 2000, 1500]


def test_fetch_yahoo_raises_on_network_error(monkeypatch):
    def boom(req, timeout=25):
        raise ConnectionError("no network")

    monkeypatch.setattr(data_mod.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError):
        fetch_yahoo_daily("FAKE")


def test_load_data_falls_back_to_synthetic(monkeypatch):
    def _down(*args, **kwargs):
        raise RuntimeError("down")

    monkeypatch.setattr(data_mod, "fetch_yahoo_daily", _down)
    frame, source = load_data("FAKE")
    assert source == "synthetic-gbm"
    assert len(frame) > 100


def test_daily_volatility_known_series():
    close = np.array([100.0, 101.0, 100.0, 102.0])
    assert daily_volatility(close) == pytest.approx(np.std(np.diff(np.log(close))))


def _frame(n=300, start="2023-01-01"):
    dates = pd.date_range(start, periods=n, freq="B").date
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n)))
    return pd.DataFrame(
        {"Date": dates, "Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": np.full(n, 1_000_000.0)}
    )


def test_window_sampler_split_and_shapes():
    sampler = WindowSampler(_frame(), split_date="2023-07-01")
    assert sampler.train["Date"].max() < sampler.test["Date"].min()
    windows = sampler.sample_windows(5, 10, "train", seed=0)
    assert len(windows) == 5
    for prices, volumes in windows:
        assert len(prices) == 11 and len(volumes) == 11
    assert sampler.sigma("train") > 0

def test_window_sampler_rejects_short_frame():
    with pytest.raises(ValueError):
        WindowSampler(_frame(n=40), split_date="2023-07-01")
