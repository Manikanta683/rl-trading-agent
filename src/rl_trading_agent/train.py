"""Training loops for the tabular and deep agents.

Episodes sample random windows from the sampler's training split, so the
agent sees many different real price paths instead of one fixed series.
"""

from __future__ import annotations

import numpy as np

from .agents import DQNAgent, QLearningAgent
from .data import WindowSampler
from .env import ACTION_GRID, ExecutionEnv


def train_q_learning(
    env: ExecutionEnv,
    sampler: WindowSampler,
    n_episodes: int = 5_000,
    seed: int = 0,
    **agent_kwargs,
) -> QLearningAgent:
    agent = QLearningAgent(env.n_states, **agent_kwargs)
    rng = np.random.default_rng(seed)
    for _ in range(n_episodes):
        prices, volumes = sampler.sample_windows(1, env.config.steps, "train", seed=int(rng.integers(0, 2**31)))[0]
        env.set_window(prices, volumes)
        obs = env.reset()
        state = env.discretize(obs)
        while True:
            mask = env.action_mask()
            action = agent.act(state, mask, training=True)
            obs2, reward, done, _ = env.step(float(ACTION_GRID[action]))
            if done:
                agent.update(state, action, reward, state, True, mask)
                break
            next_state = env.discretize(obs2)
            agent.update(state, action, reward, next_state, False, env.action_mask())
            state, obs = next_state, obs2
        agent.decay_epsilon()
    return agent


def train_dqn(
    env: ExecutionEnv,
    sampler: WindowSampler,
    n_episodes: int = 2_000,
    seed: int = 0,
    train_every: int = 4,
    target_sync_every: int = 200,
    **agent_kwargs,
) -> tuple[DQNAgent, list[float]]:
    agent = DQNAgent(seed=seed, **agent_kwargs)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    step_count = 0
    for _ in range(n_episodes):
        prices, volumes = sampler.sample_windows(1, env.config.steps, "train", seed=int(rng.integers(0, 2**31)))[0]
        env.set_window(prices, volumes)
        obs = env.reset()
        while True:
            mask = env.action_mask()
            action = agent.act(obs, mask, training=True)
            obs2, reward, done, _ = env.step(float(ACTION_GRID[action]))
            agent.store(obs, action, reward, obs2, done)
            step_count += 1
            if step_count % train_every == 0:
                loss = agent.train_step()
                if loss is not None:
                    losses.append(loss)
            if step_count % target_sync_every == 0:
                agent.sync_target()
            obs = obs2
            if done:
                break
        agent.decay_epsilon()
    return agent, losses
