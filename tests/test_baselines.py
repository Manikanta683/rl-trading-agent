"""Tests for TWAP / VWAP / Almgren-Chriss baselines."""

import numpy as np
import pytest

from rl_trading_agent.baselines import (
    almgren_chriss_policy,
    twap_policy,
    vwap_policy,
)
from rl_trading_agent.env import EnvConfig, ExecutionEnv


def make_env(prices=None, volumes=None, **cfg_kwargs):
    env = ExecutionEnv(EnvConfig(**cfg_kwargs))
    env.set_window(
        np.asarray(prices if prices is not None else np.full(11, 100.0), dtype=float),
        np.asarray(volumes, dtype=float) if volumes is not None else None,
    )
    env.reset()
    return env


def test_twap_sells_equal_slices():
    env = make_env()
    shares = []
    for _ in range(10):
        _, _, _, info = env.step(twap_policy(env))
        shares.append(info["shares"])
    assert all(s == pytest.approx(1000.0) for s in shares)
    assert sum(shares) == pytest.approx(10_000.0)


def test_twap_last_step_liquidates():
    env = make_env()
    for _ in range(9):
        env.step(twap_policy(env))
    assert twap_policy(env) == pytest.approx(1.0)


def test_vwap_follows_volume_profile():
    volumes = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
    env = make_env(volumes=volumes)
    # first step: volume share 1/55 of the original order (10 trading days)
    assert env.step(vwap_policy(env))[3]["shares"] == pytest.approx(10_000.0 / 55.0)
    # whole episode still liquidates exactly the order
    total = 10_000.0 / 55.0
    for _ in range(9):
        total += env.step(vwap_policy(env))[3]["shares"]
    assert total == pytest.approx(10_000.0)


def test_vwap_flat_volume_equals_twap():
    env = make_env(volumes=np.ones(11))
    assert vwap_policy(env) == pytest.approx(twap_policy(env))


def test_ac_zero_risk_aversion_is_twap():
    env = make_env()
    assert almgren_chriss_policy(env, risk_aversion=0.0) == pytest.approx(0.1)


def test_ac_front_loads_with_risk_aversion():
    env = make_env()
    frac = almgren_chriss_policy(env, risk_aversion=1.0)
    assert frac > 0.1  # sells faster than TWAP early on
    assert frac <= 1.0


def test_ac_last_step_liquidates():
    env = make_env()
    for _ in range(9):
        env.step(0.0)
    assert almgren_chriss_policy(env, risk_aversion=1.0) == pytest.approx(1.0)
