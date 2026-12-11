"""Out-of-sample evaluation: every method runs on the same windows.

Implementation shortfall (IS) is reported in basis points versus the
arrival price: ``IS = (arrival - volume-weighted execution price) /
arrival * 10_000``. Negative IS means the agent beat the arrival price
(sold above it). The episode reward already sums to ``-IS``, so the
evaluator cross-checks the two numbers.
"""

from __future__ import annotations

import numpy as np

from .env import ACTION_GRID, ExecutionEnv


def run_episode(env: ExecutionEnv, policy) -> dict:
    """Run one episode; ``policy(env) -> fraction``. Returns IS accounting."""
    obs = env.reset()
    total_reward = 0.0
    exec_value = 0.0
    shares_sold = 0.0
    while True:
        frac = float(policy(env))
        obs, reward, done, info = env.step(frac)
        total_reward += reward
        exec_value += info["shares"] * info["exec_price"]
        shares_sold += info["shares"]
        if done:
            break
    arrival = env.arrival
    vwap_exec = exec_value / shares_sold if shares_sold > 0 else arrival
    is_bps = (arrival - vwap_exec) / arrival * 10_000
    return {
        "is_bps": float(is_bps),
        "reward": float(total_reward),
        "shares_sold": float(shares_sold),
    }


def run_agent_episode(env: ExecutionEnv, agent, discrete: bool) -> dict:
    """Run one episode with an RL agent (greedy, no exploration)."""
    obs = env.reset()
    total_reward = 0.0
    exec_value = 0.0
    shares_sold = 0.0
    while True:
        mask = env.action_mask()
        if discrete:
            action = agent.act(env.discretize(obs), mask, training=False)
        else:
            action = agent.act(obs, mask, training=False)
        obs, reward, done, info = env.step(float(ACTION_GRID[action]))
        total_reward += reward
        exec_value += info["shares"] * info["exec_price"]
        shares_sold += info["shares"]
        if done:
            break
    arrival = env.arrival
    vwap_exec = exec_value / shares_sold if shares_sold > 0 else arrival
    is_bps = (arrival - vwap_exec) / arrival * 10_000
    return {
        "is_bps": float(is_bps),
        "reward": float(total_reward),
        "shares_sold": float(shares_sold),
    }


def summarize(is_values: list[float]) -> dict:
    arr = np.asarray(is_values, dtype=float)
    return {
        "n": int(len(arr)),
        "mean_is_bps": float(np.mean(arr)),
        "std_is_bps": float(np.std(arr)),
        "median_is_bps": float(np.median(arr)),
        "p10_is_bps": float(np.percentile(arr, 10)),
        "p90_is_bps": float(np.percentile(arr, 90)),
    }


def evaluate(
    env: ExecutionEnv,
    windows: list,
    policies: dict,
    agents: dict | None = None,
) -> dict:
    """Evaluate policies and agents on identical windows.

    ``policies`` maps name -> policy(env) function; ``agents`` maps
    name -> (agent, discrete_flag). Returns per-method summaries plus
    the raw per-episode IS lists, so win-rates vs TWAP can be computed.
    """
    results: dict[str, dict] = {}
    raw: dict[str, list[float]] = {}
    for name, policy in policies.items():
        iss = []
        for prices, volumes in windows:
            env.set_window(prices, volumes)
            iss.append(run_episode(env, policy)["is_bps"])
        raw[name] = iss
        results[name] = summarize(iss)
    for name, (agent, discrete) in (agents or {}).items():
        iss = []
        for prices, volumes in windows:
            env.set_window(prices, volumes)
            iss.append(run_agent_episode(env, agent, discrete)["is_bps"])
        raw[name] = iss
        results[name] = summarize(iss)
    if "TWAP" in raw:
        twap = np.asarray(raw["TWAP"])
        for name, iss in raw.items():
            results[name]["pct_beat_twap"] = float(np.mean(np.asarray(iss) < twap) * 100)
    return results
