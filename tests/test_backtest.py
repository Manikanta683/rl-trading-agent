"""Tests for backtest accounting and evaluation."""

import numpy as np
import pytest

from rl_trading_agent.backtest import evaluate, run_agent_episode, run_episode, summarize
from rl_trading_agent.baselines import twap_policy
from rl_trading_agent.env import ACTION_GRID, EnvConfig, ExecutionEnv


def make_env(prices=None):
    env = ExecutionEnv(EnvConfig())
    env.set_window(np.asarray(prices if prices is not None else np.full(11, 100.0), dtype=float))
    return env


def test_sell_all_at_once_costs_20bps():
    env = make_env()
    out = run_episode(env, lambda e: 1.0)
    assert out["is_bps"] == pytest.approx(20.0)
    assert out["reward"] == pytest.approx(-20.0)
    assert out["shares_sold"] == pytest.approx(10_000.0)


def test_reward_equals_negative_shortfall():
    # Rising price path: selling slowly should earn a negative shortfall
    # (sold above arrival), and reward must equal -IS exactly.
    env = make_env(prices=np.linspace(100.0, 110.0, 11))
    out = run_episode(env, twap_policy)
    assert out["reward"] == pytest.approx(-out["is_bps"], abs=1e-6)
    assert out["is_bps"] < 0  # sold above the arrival price on a rising path


def test_twap_flat_path_shortfall_small_positive():
    env = make_env()
    out = run_episode(env, twap_policy)
    assert 0.0 < out["is_bps"] < 10.0
    assert out["reward"] == pytest.approx(-out["is_bps"], abs=1e-6)


def test_agent_episode_with_always_sell_all():
    class SellAll:
        def act(self, obs, mask, training=True):
            return 10

    env = make_env()
    out = run_agent_episode(env, SellAll(), discrete=False)
    assert out["is_bps"] == pytest.approx(20.0)


def test_summarize_statistics():
    s = summarize([10.0, 20.0, 30.0])
    assert s["n"] == 3
    assert s["mean_is_bps"] == pytest.approx(20.0)
    assert s["median_is_bps"] == pytest.approx(20.0)
    assert s["std_is_bps"] == pytest.approx(np.std([10.0, 20.0, 30.0]))


def test_evaluate_reports_all_methods_and_win_rate():
    env = make_env()
    windows = [(np.full(11, 100.0), np.ones(11)) for _ in range(3)]
    res = evaluate(env, windows, {"TWAP": twap_policy})
    assert "TWAP" in res
    assert res["TWAP"]["n"] == 3
    assert res["TWAP"]["pct_beat_twap"] == pytest.approx(0.0)
