"""Reinforcement-learning agents for optimal execution.

Two agents, one interface:

* ``QLearningAgent`` -- tabular Q-learning on the discretised state.
* ``DQNAgent`` -- a small deep Q-network implemented from scratch in
  numpy (no PyTorch): a 2-hidden-layer MLP, experience replay, a target
  network and Adam. State is the continuous 4-feature observation.

Both expose ``act(obs_or_state, mask, training)`` returning an action
index into ``ACTION_GRID`` and ``update(...)`` for learning from a
transition.
"""

from __future__ import annotations

import numpy as np

from .env import ACTION_GRID


class QLearningAgent:
    """Tabular Q-learning with epsilon-greedy exploration."""

    def __init__(
        self,
        n_states: int,
        n_actions: int = len(ACTION_GRID),
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: int = 0,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n_states, n_actions), dtype=float)

    def act(self, state: int, mask: np.ndarray, training: bool = True) -> int:
        legal = np.flatnonzero(mask)
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))
        q_masked = np.where(mask, self.q[state], -np.inf)
        return int(np.argmax(q_masked))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        target = reward
        if not done:
            q_next = np.where(next_mask, self.q[next_state], -np.inf)
            target += self.gamma * float(np.max(q_next))
        self.q[state, action] += self.alpha * (target - self.q[state, action])

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s2, done) transitions."""

    def __init__(self, capacity: int = 5_000, seed: int = 0):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.next_states: list[np.ndarray] = []
        self.dones: list[bool] = []

    def __len__(self) -> int:
        return len(self.states)

    def add(self, s, a, r, s2, done) -> None:
        if len(self.states) >= self.capacity:
            for lst in (self.states, self.actions, self.rewards, self.next_states, self.dones):
                lst.pop(0)
        self.states.append(np.asarray(s, dtype=float))
        self.actions.append(int(a))
        self.rewards.append(float(r))
        self.next_states.append(np.asarray(s2, dtype=float))
        self.dones.append(bool(done))

    def sample(self, batch: int):
        idx = self.rng.integers(0, len(self.states), size=batch)
        return (
            np.stack([self.states[i] for i in idx]),
            np.array([self.actions[i] for i in idx]),
            np.array([self.rewards[i] for i in idx]),
            np.stack([self.next_states[i] for i in idx]),
            np.array([self.dones[i] for i in idx]),
        )


class MLP:
    """Small ReLU MLP with a hand-written backward pass."""

    def __init__(self, sizes: list[int], seed: int = 0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.W = [
            rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))
            for n_in, n_out in zip(sizes[:-1], sizes[1:])
        ]
        self.b = [np.zeros(n_out) for n_out in sizes[1:]]

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.xs = [x]
        self.zs = []
        h = x
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            z = h @ w + b
            self.zs.append(z)
            h = np.maximum(z, 0.0) if i < len(self.W) - 1 else z
            self.xs.append(h)
        return h

    def backward(self, grad_out: np.ndarray):
        """Gradients of the (mean) loss w.r.t. W and b."""
        batch = grad_out.shape[0]
        grads_w = [None] * len(self.W)
        grads_b = [None] * len(self.b)
        g = grad_out
        for i in reversed(range(len(self.W))):
            grads_w[i] = self.xs[i].T @ g / batch
            grads_b[i] = g.mean(axis=0)
            if i > 0:
                g = g @ self.W[i].T * (self.zs[i - 1] > 0)
        return grads_w, grads_b

    def params(self):
        return self.W + self.b

    def copy_from(self, other: "MLP") -> None:
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class Adam:
    """Adam optimiser over a list of parameter arrays."""

    def __init__(self, params, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads) -> None:
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class DQNAgent:
    """Deep Q-network: numpy MLP + replay buffer + target network."""

    def __init__(
        self,
        obs_dim: int = 4,
        n_actions: int = len(ACTION_GRID),
        hidden: tuple[int, int] = (64, 64),
        gamma: float = 0.99,
        lr: float = 1e-3,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        buffer_capacity: int = 5_000,
        batch: int = 64,
        seed: int = 0,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch = batch
        self.rng = np.random.default_rng(seed)
        self.net = MLP([obs_dim, *hidden, n_actions], seed=seed)
        self.target = MLP([obs_dim, *hidden, n_actions], seed=seed + 1)
        self.target.copy_from(self.net)
        self.opt = Adam(self.net.params(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity, seed=seed)

    def act(self, obs: np.ndarray, mask: np.ndarray, training: bool = True) -> int:
        legal = np.flatnonzero(mask)
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))
        q = self.net.forward(np.asarray(obs, dtype=float)[None, :])[0]
        return int(np.argmax(np.where(mask, q, -np.inf)))

    def store(self, s, a, r, s2, done) -> None:
        self.buffer.add(s, a, r, s2, done)

    def train_step(self) -> float | None:
        """One gradient step on a sampled batch. Returns the MSE loss."""
        if len(self.buffer) < self.batch:
            return None
        s, a, r, s2, done = self.buffer.sample(self.batch)
        q = self.net.forward(s)
        q_a = q[np.arange(self.batch), a]
        q2 = self.target.forward(s2)
        target = r + self.gamma * np.max(q2, axis=1) * (~done)
        err = q_a - target
        loss = float(np.mean(err**2))
        grad_out = np.zeros_like(q)
        grad_out[np.arange(self.batch), a] = 2.0 * err / self.batch
        grads_w, grads_b = self.net.backward(grad_out)
        self.opt.step(self.net.params(), grads_w + grads_b)
        return loss

    def sync_target(self) -> None:
        self.target.copy_from(self.net)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
