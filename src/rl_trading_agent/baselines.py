"""Deterministic execution baselines: TWAP, VWAP and Almgren-Chriss.

Each baseline is a function ``policy(env) -> fraction`` returning the
fraction of the *remaining* inventory to sell at the current step. They
run through the same environment as the RL agents, so the comparison is
apples-to-apples.
"""

from __future__ import annotations

import numpy as np


def twap_policy(env) -> float:
    """Sell an equal share of the original order at every step."""
    steps_left = env.config.steps - env.t
    remaining = env.inventory / env.config.order_size
    return min(1.0, (1.0 / env.config.steps) / max(remaining, 1e-12))


def vwap_policy(env) -> float:
    """Sell in proportion to the day's volume share of the window.

    The fraction of the *remaining* inventory to sell is the day's
    volume divided by the volume still to come (including today).
    """
    vols = env._volumes
    # Only the `steps` trading days count; index `steps` is the day after.
    remaining_vol = float(np.sum(vols[env.t : env.config.steps]))
    if remaining_vol <= 0:
        return twap_policy(env)
    return float(min(1.0, vols[env.t] / remaining_vol))


def almgren_chriss_policy(env, risk_aversion: float = 1.0) -> float:
    """Almgren-Chriss optimal trajectory (discrete, linear impact).

    With temporary-impact coefficient eta, permanent-impact gamma and
    risk aversion lam, the optimal trading rate follows a sinh profile;
    see Almgren & Chriss (2001). Here eta/gamma come from the env
    config (per unit of order fraction) and sigma from the env's daily
    volatility. lam = 0 reduces to TWAP.
    """
    cfg = env.config
    steps_left = cfg.steps - env.t
    if steps_left <= 1:
        return 1.0
    eta = cfg.temp_impact
    sigma = cfg.sigma
    lam = risk_aversion
    if lam <= 0 or eta <= 0 or sigma <= 0:
        return twap_policy(env)
    kappa = np.sqrt(lam * sigma**2 / eta)
    # Remaining inventory should follow x(t) ~ sinh(kappa * steps_left).
    # Fraction of *remaining* inventory to sell this step:
    num = np.sinh(kappa * steps_left) - np.sinh(kappa * (steps_left - 1))
    den = np.sinh(kappa * steps_left)
    frac = float(num / den) if den > 0 else 1.0 / steps_left
    return float(np.clip(frac, 0.0, 1.0))
