"""Full experiment: train Q-learning + DQN on real AAPL windows and compare
out-of-sample implementation shortfall against TWAP / VWAP / Almgren-Chriss.

Usage:  python examples/run_experiment.py [--symbol AAPL] [--episodes-q 5000]
        [--episodes-dqn 2000] [--n-eval 500]

Writes results/results.json and prints the comparison table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from rl_trading_agent.backtest import evaluate
from rl_trading_agent.baselines import (
    almgren_chriss_policy,
    twap_policy,
    vwap_policy,
)
from rl_trading_agent.data import WindowSampler, load_data
from rl_trading_agent.env import EnvConfig, ExecutionEnv
from rl_trading_agent.train import train_dqn, train_q_learning

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="AAPL")
    parser.add_argument("--episodes-q", type=int, default=5000)
    parser.add_argument("--episodes-dqn", type=int, default=2000)
    parser.add_argument("--n-eval", type=int, default=500)
    args = parser.parse_args()

    frame, source = load_data(args.symbol)
    sampler = WindowSampler(frame, split_date="2024-01-01")
    sigma = sampler.sigma("train")
    print(f"data: {args.symbol} ({source}), train bars={len(sampler.train)}, "
          f"test bars={len(sampler.test)}, sigma={sigma:.4f}")

    env = ExecutionEnv(EnvConfig(sigma=sigma))

    t0 = time.time()
    print(f"training Q-learning ({args.episodes_q} episodes)...")
    q_agent = train_q_learning(env, sampler, n_episodes=args.episodes_q, seed=0)
    print(f"  done in {time.time() - t0:.1f}s, epsilon={q_agent.epsilon:.3f}")

    t0 = time.time()
    print(f"training DQN ({args.episodes_dqn} episodes)...")
    dqn_agent, losses = train_dqn(env, sampler, n_episodes=args.episodes_dqn, seed=0)
    print(f"  done in {time.time() - t0:.1f}s, "
          f"mean final-100 loss={np.mean(losses[-100:]):.4f}" if losses else "  no losses recorded")

    windows = sampler.sample_windows(args.n_eval, env.config.steps, "test", seed=123)
    policies = {
        "TWAP": twap_policy,
        "VWAP": vwap_policy,
        "AC(lam=1)": partial(almgren_chriss_policy, risk_aversion=1.0),
    }
    agents = {"Q-learning": (q_agent, True), "DQN": (dqn_agent, False)}
    results = evaluate(env, windows, policies, agents)

    print(f"\nOut-of-sample implementation shortfall (bps vs arrival, "
          f"n={args.n_eval} test windows, lower is better):")
    print(f"{'method':<14} {'mean':>8} {'std':>8} {'median':>8} {'p10':>8} {'p90':>8} {'beat TWAP':>9}")
    for name, s in results.items():
        print(f"{name:<14} {s['mean_is_bps']:>8.2f} {s['std_is_bps']:>8.2f} "
              f"{s['median_is_bps']:>8.2f} {s['p10_is_bps']:>8.2f} {s['p90_is_bps']:>8.2f} "
              f"{s.get('pct_beat_twap', float('nan')):>8.1f}%")

    out = {
        "symbol": args.symbol,
        "data_source": source,
        "train_bars": len(sampler.train),
        "test_bars": len(sampler.test),
        "sigma": sigma,
        "episodes_q": args.episodes_q,
        "episodes_dqn": args.episodes_dqn,
        "n_eval": args.n_eval,
        "results": results,
    }
    out_path = ROOT / "results" / "results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
