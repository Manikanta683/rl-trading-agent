"""Smoke tests for the training loops (tiny runs, synthetic data)."""

import numpy as np

from rl_trading_agent.data import WindowSampler, synthetic_frame
from rl_trading_agent.env import EnvConfig, ExecutionEnv
from rl_trading_agent.train import train_dqn, train_q_learning


def _setup():
    frame = synthetic_frame(n=1500, seed=0)
    sampler = WindowSampler(frame, split_date="2024-01-01")
    env = ExecutionEnv(EnvConfig(sigma=sampler.sigma("train")))
    return env, sampler


def test_train_q_learning_updates_q_table():
    env, sampler = _setup()
    agent = train_q_learning(env, sampler, n_episodes=20, seed=0)
    assert np.any(agent.q != 0.0)
    assert agent.epsilon < 1.0  # decay applied


def test_train_dqn_returns_agent_and_losses():
    env, sampler = _setup()
    agent, losses = train_dqn(env, sampler, n_episodes=10, seed=0)
    assert agent is not None
    assert isinstance(losses, list)
