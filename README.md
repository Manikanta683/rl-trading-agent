# RL Trading Agent — Optimal Execution with Reinforcement Learning

A reinforcement-learning agent that learns *how* to sell a large order
without moving the market against itself. The agent must liquidate
10,000 shares over 10 steps; every trade pushes the execution price
down (temporary impact) and shifts later prices down (permanent impact).
The reward is the negative implementation shortfall versus the arrival
price, in basis points.

## Honest headline

**Neither RL agent beats TWAP out of sample.** On 500 held-out AAPL
windows (2024–2025), TWAP has the best mean implementation shortfall.
The DQN wins a slim majority of individual episodes (53%) but with
much higher variance and a worse mean; tabular Q-learning loses to
TWAP on both mean and win rate. The full numbers are below — no
cherry-picking, no edge claimed.

## Results (out-of-sample, AAPL, 500 test windows)

Mean implementation shortfall in bps vs arrival price. Lower is better;
negative means the order sold above the arrival price on average.

| Method | Mean IS (bps) | Std | Median | % episodes beating TWAP |
|---|---:|---:|---:|---:|
| TWAP | **−65.45** | 287.24 | −61.96 | — |
| VWAP | −58.74 | 307.56 | −61.14 | 42.2% |
| Almgren–Chriss (λ=1) | −23.91 | 165.67 | −22.90 | 36.6% |
| Q-learning (tabular) | −42.17 | 227.52 | −92.42 | 43.8% |
| DQN (numpy, from scratch) | −49.23 | 361.82 | −181.64 | 53.0% |

A second run with different training and evaluation seeds gives the same
picture: TWAP −31.53, DQN −30.16 (52.2% of episodes), Q-learning −2.90
(44.0%), VWAP −26.67, AC −3.29 mean bps.

Why everything is negative: AAPL trended up through the 2024–25 test
period, so spreading a sale over 10 days sells above the arrival price
on average. That drift dominates the absolute numbers — but every method
faces the same windows, so the *comparison* is fair, and the comparison
says the RL agents add no reliable edge here. The DQN's better median
but worse mean and fat tail (p90 +458 bps vs TWAP +269) says it learned
to wait for rising prices — which pays in a rising market and blows up
when the market drops.

## What is in here

- `src/rl_trading_agent/env.py` — `ExecutionEnv`: discrete action grid
  (fractions of remaining inventory), temporary + permanent linear
  impact, optional Almgren–Chriss risk penalty, forced liquidation on
  the final step, action masking.
- `src/rl_trading_agent/agents.py` — tabular Q-learning and a DQN
  implemented from scratch in numpy (2-hidden-layer MLP, experience
  replay, target network, Adam). No PyTorch.
- `src/rl_trading_agent/baselines.py` — TWAP, VWAP and the closed-form
  Almgren–Chriss trajectory.
- `src/rl_trading_agent/backtest.py` — paired evaluation: every method
  runs on the same windows; IS accounting is cross-checked against the
  summed episode reward.
- `src/rl_trading_agent/data.py` — real daily bars from the Yahoo
  Finance chart API (AAPL, train 2020–2023 / test 2024–2025), with a
  clearly labelled synthetic GBM fallback if the network is down.
- `examples/run_experiment.py` — trains both agents and prints the
  comparison table (`results/results.json`).

## Method and limits — read before citing this

- **Daily bars only.** The environment replays 10-day windows of daily
  closes; it is not an intraday limit-order-book simulator. Real
  execution happens at much finer granularity.
- **Impact parameters are illustrative** (20 bps temporary / 10 bps
  permanent impact for selling the whole order in one step), not
  calibrated to AAPL's real market impact.
- **Single asset, single regime.** Results are for AAPL 2024–25, a
  strong uptrend. A different asset or a downtrend could rank the
  methods differently; nothing here generalises without re-running.
- **DQN training is noisy.** Final-100-batch loss stayed high
  (~1,700 MSE on Q-values measured in bps²), so the DQN policy is a
  rough approximation, not a converged optimum.
- **No fees, no borrow, no slippage beyond the modelled impact**, and
  no transaction costs in the reward.
- **The 0.146-style "reversal" levels from social media do not appear
  here** — they were backtested separately and failed (16–34% hit
  rates); this project tests a learned policy instead.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests/ -q            # 56 tests
python examples/run_experiment.py     # train + evaluate, ~20 s
```

## Tests

56 pytest tests, all passing: environment dynamics (reward math,
done conditions, forced final sale, action masking), data loading and
the GBM fallback, agent learning (Q-update rule, epsilon-greedy,
DQN forward/backward shapes, Adam fitting, target-network sync),
baseline accounting (TWAP/VWAP/AC slice sizes), and backtest
accounting (episode reward equals −IS exactly).
