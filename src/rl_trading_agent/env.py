"""Optimal-execution environment for reinforcement learning.

The agent must sell a fixed order of ``order_size`` shares over ``steps``
discrete steps. At each step it chooses what fraction of its *remaining*
inventory to sell. Trading moves the price against it:

* temporary impact: the execution price is pushed down in proportion to
  the fraction of the order sold in that step;
* permanent impact: the mid price for all later steps is pushed down in
  proportion to the fraction of the order sold.

The reward is the negative implementation shortfall of the step's trade,
in basis points versus the arrival price, minus an optional
Almgren-Chriss style risk penalty on the inventory still held. The
episode ends when the inventory is gone or the horizon is reached; the
final step forces a full sale of whatever is left.

State (continuous, 4 features) is ``[time_remaining, inventory_remaining,
price_deviation, last_return]`` where the price features are normalised
by the daily volatility ``sigma``. The tabular agent discretises this
state into (time, inventory, price) bins.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Discrete action grid: fractions of *remaining* inventory to sell.
ACTION_GRID = np.linspace(0.0, 1.0, 11)


@dataclass
class EnvConfig:
    steps: int = 10
    order_size: float = 10_000.0
    temp_impact: float = 0.002  # 20 bps if the whole order goes in one step
    perm_impact: float = 0.001  # 10 bps of permanent impact for a full sale
    risk_aversion: float = 0.0  # lambda on the variance penalty (bps units)
    sigma: float = 0.02  # daily log-return volatility, for normalisation
    time_bins: int = 5
    inventory_bins: int = 5
    price_bin_edges: tuple = (-1.5, -0.5, 0.5, 1.5)


class ExecutionEnv:
    """Single-asset optimal-execution environment."""

    def __init__(self, config: EnvConfig | None = None):
        self.config = config or EnvConfig()
        self.n_actions = len(ACTION_GRID)
        self.n_states = (
            self.config.time_bins
            * self.config.inventory_bins
            * (len(self.config.price_bin_edges) + 1)
        )
        self._prices: np.ndarray | None = None
        self._volumes: np.ndarray | None = None
        self.t = 0
        self.inventory = 0.0
        self.arrival = 0.0
        self._perm_mult = 1.0
        self._prev_mid = 0.0

    # -- episode setup -------------------------------------------------
    def set_window(self, prices: np.ndarray, volumes: np.ndarray | None = None) -> None:
        """Load a price path (steps+1 closes) for the next episode."""
        prices = np.asarray(prices, dtype=float)
        if len(prices) != self.config.steps + 1:
            raise ValueError(f"window must have {self.config.steps + 1} prices")
        if np.any(prices <= 0):
            raise ValueError("prices must be positive")
        self._prices = prices
        self._volumes = (
            np.asarray(volumes, dtype=float)
            if volumes is not None
            else np.ones_like(prices)
        )

    def reset(self) -> np.ndarray:
        if self._prices is None:
            raise RuntimeError("call set_window() before reset()")
        self.t = 0
        self.inventory = float(self.config.order_size)
        self.arrival = float(self._prices[0])
        self._perm_mult = 1.0
        self._prev_mid = self.arrival
        return self._obs()

    # -- state ---------------------------------------------------------
    def _mid(self) -> float:
        return float(self._prices[self.t]) * self._perm_mult

    def _obs(self) -> np.ndarray:
        cfg = self.config
        t_rem = (cfg.steps - self.t) / cfg.steps
        inv_rem = self.inventory / cfg.order_size
        price_dev = float(np.clip(np.log(self._mid() / self.arrival) / cfg.sigma, -3.0, 3.0))
        last_ret = float(
            np.clip(np.log(self._mid() / self._prev_mid) / cfg.sigma, -3.0, 3.0)
        )
        return np.array([t_rem, inv_rem, price_dev, last_ret], dtype=float)

    def discretize(self, obs: np.ndarray) -> int:
        """Map a continuous observation to a tabular state index."""
        cfg = self.config
        t_bin = min(int((1.0 - obs[0]) * cfg.time_bins), cfg.time_bins - 1)
        inv_bin = min(int((1.0 - obs[1]) * cfg.inventory_bins), cfg.inventory_bins - 1)
        price_bin = int(np.digitize(obs[2], cfg.price_bin_edges))
        return (t_bin * cfg.inventory_bins + inv_bin) * (
            len(cfg.price_bin_edges) + 1
        ) + price_bin

    def action_mask(self) -> np.ndarray:
        """Boolean mask of legal actions; the final step forces a full sale."""
        mask = np.ones(self.n_actions, dtype=bool)
        if self.t == self.config.steps - 1:
            mask[:] = False
            mask[-1] = True
        return mask

    # -- dynamics ------------------------------------------------------
    def step(self, fraction: float) -> tuple[np.ndarray, float, bool, dict]:
        """Sell ``fraction`` of the remaining inventory this step.

        Returns (obs, reward, done, info). Reward is the negative
        implementation shortfall of this step's trade, in basis points.
        """
        cfg = self.config
        if self.t >= cfg.steps or self.inventory <= 0:
            raise RuntimeError("episode is done; call reset()")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {fraction}")
        if self.t == cfg.steps - 1:
            fraction = 1.0  # forced liquidation on the last step

        mid = self._mid()
        shares = fraction * self.inventory
        exec_price = mid * (1.0 - cfg.temp_impact * (shares / cfg.order_size))
        # Shortfall contribution of this step, in basis points of arrival.
        cost_bps = (self.arrival - exec_price) / self.arrival * (shares / cfg.order_size) * 10_000
        # Optional variance penalty on inventory still held after the trade.
        inv_after = self.inventory - shares
        risk_bps = (
            cfg.risk_aversion
            * (cfg.sigma**2)
            * (inv_after / cfg.order_size) ** 2
            * 10_000
        )
        reward = -cost_bps - risk_bps

        # Permanent impact shifts the mid price for all later steps.
        self._perm_mult *= 1.0 - cfg.perm_impact * (shares / cfg.order_size)
        self._prev_mid = mid
        self.inventory = inv_after
        self.t += 1
        done = bool(self.inventory <= 1e-9 or self.t >= cfg.steps)
        info = {
            "shares": shares,
            "exec_price": exec_price,
            "mid": mid,
            "cost_bps": cost_bps,
            "inventory": self.inventory,
        }
        return self._obs(), float(reward), done, info
