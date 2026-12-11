"""Tests for the execution environment."""

import numpy as np
import pytest

from rl_trading_agent.env import ACTION_GRID, EnvConfig, ExecutionEnv


def make_env(prices=None, **cfg_kwargs):
    env = ExecutionEnv(EnvConfig(**cfg_kwargs))
    if prices is None:
        prices = np.full(11, 100.0)
    env.set_window(np.asarray(prices, dtype=float))
    return env


class TestReset:
    def test_obs_shape_and_start_values(self):
        env = make_env()
        obs = env.reset()
        assert obs.shape == (4,)
        assert obs[0] == pytest.approx(1.0)  # time remaining
        assert obs[1] == pytest.approx(1.0)  # inventory remaining
        assert obs[2] == pytest.approx(0.0)  # price deviation
        assert obs[3] == pytest.approx(0.0)  # last return

    def test_reset_requires_window(self):
        env = ExecutionEnv()
        with pytest.raises(RuntimeError):
            env.reset()

    def test_window_wrong_length(self):
        env = ExecutionEnv()
        with pytest.raises(ValueError):
            env.set_window(np.full(5, 100.0))

    def test_window_nonpositive_price(self):
        env = ExecutionEnv()
        with pytest.raises(ValueError):
            env.set_window(np.array([100.0] * 10 + [0.0]))


class TestStep:
    def test_sell_everything_at_once_flat_path(self):
        env = make_env()
        env.reset()
        _, reward, done, info = env.step(1.0)
        # exec price 100 * (1 - 0.002) = 99.80 -> 20 bps on the full order
        assert info["exec_price"] == pytest.approx(99.80)
        assert reward == pytest.approx(-20.0)
        assert done is True
        assert info["inventory"] == pytest.approx(0.0)

    def test_half_sale_cost(self):
        env = make_env()
        env.reset()
        _, reward, done, info = env.step(0.5)
        # exec 100 * (1 - 0.002*0.5) = 99.90; cost = 0.10/100 * 0.5 * 10000 = 5 bps
        assert info["exec_price"] == pytest.approx(99.90)
        assert reward == pytest.approx(-5.0)
        assert done is False
        assert info["inventory"] == pytest.approx(5000.0)

    def test_zero_sale_costs_nothing(self):
        env = make_env()
        env.reset()
        _, reward, done, info = env.step(0.0)
        assert reward == pytest.approx(0.0)
        assert info["shares"] == pytest.approx(0.0)
        assert done is False

    def test_permanent_impact_shifts_next_mid(self):
        env = make_env()
        env.reset()
        env.step(0.5)
        # next mid = 100 * (1 - 0.001*0.5) = 99.95
        _, _, _, info = env.step(0.0)
        assert info["mid"] == pytest.approx(99.95)

    def test_risk_penalty(self):
        env = make_env(risk_aversion=1.0, sigma=0.02)
        env.reset()
        _, reward, _, _ = env.step(0.5)
        # cost 5 bps + risk 1.0 * 0.02^2 * 0.5^2 * 10000 = 1 bp
        assert reward == pytest.approx(-6.0)

    def test_invalid_fraction(self):
        env = make_env()
        env.reset()
        with pytest.raises(ValueError):
            env.step(1.5)

    def test_done_after_horizon(self):
        env = make_env()
        env.reset()
        for _ in range(10):
            _, _, done, _ = env.step(0.1)
        assert done is True
        with pytest.raises(RuntimeError):
            env.step(0.1)

    def test_final_step_forces_full_sale(self):
        env = make_env()
        env.reset()
        for _ in range(9):
            env.step(0.0)
        _, _, done, info = env.step(0.0)  # asked for 0, must sell all
        assert info["shares"] == pytest.approx(10_000.0)
        assert done is True


class TestMaskAndDiscretize:
    def test_mask_mid_episode_all_legal(self):
        env = make_env()
        env.reset()
        assert env.action_mask().all()

    def test_mask_final_step_only_sell_all(self):
        env = make_env()
        env.reset()
        for _ in range(9):
            env.step(0.0)
        mask = env.action_mask()
        assert mask.sum() == 1 and mask[-1]

    def test_discretize_in_range(self):
        env = make_env()
        obs = env.reset()
        state = env.discretize(obs)
        assert 0 <= state < env.n_states

    def test_discretize_moves_with_price(self):
        env = make_env(prices=np.linspace(100.0, 120.0, 11))
        obs = env.reset()
        s0 = env.discretize(obs)
        env.step(0.0)
        obs = env._obs()
        s1 = env.discretize(obs)
        assert s0 != s1

    def test_action_grid_endpoints(self):
        assert ACTION_GRID[0] == pytest.approx(0.0)
        assert ACTION_GRID[-1] == pytest.approx(1.0)
        assert len(ACTION_GRID) == 11
