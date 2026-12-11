"""Tests for the tabular Q-learning agent and the numpy DQN."""

import numpy as np
import pytest

from rl_trading_agent.agents import Adam, DQNAgent, MLP, QLearningAgent, ReplayBuffer

MASK_ALL = np.ones(11, dtype=bool)


class TestQLearning:
    def test_update_rule_terminal(self):
        agent = QLearningAgent(n_states=4, alpha=0.1, gamma=0.99)
        agent.update(0, 3, -5.0, 0, True, MASK_ALL)
        assert agent.q[0, 3] == pytest.approx(-0.5)

    def test_update_rule_bootstraps_next_max(self):
        agent = QLearningAgent(n_states=4, alpha=0.5, gamma=0.9)
        agent.q[1, 2] = 10.0
        agent.update(0, 3, 2.0, 1, False, MASK_ALL)
        # target = 2 + 0.9*10 = 11; Q = 0 + 0.5*(11-0) = 5.5
        assert agent.q[0, 3] == pytest.approx(5.5)

    def test_greedy_act_picks_best_legal_action(self):
        agent = QLearningAgent(n_states=4, epsilon=0.0)
        agent.q[0] = [0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 99]  # best is illegal
        mask = MASK_ALL.copy()
        mask[-1] = False
        assert agent.act(0, mask, training=True) == 2

    def test_epsilon_greedy_returns_legal_actions(self):
        agent = QLearningAgent(n_states=4, epsilon=1.0, seed=0)
        for _ in range(50):
            a = agent.act(0, MASK_ALL, training=True)
            assert 0 <= a < 11

    def test_decay_floors_at_minimum(self):
        agent = QLearningAgent(n_states=4, epsilon=0.06, epsilon_min=0.05, epsilon_decay=0.5)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.05)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.05)


class TestReplayBuffer:
    def test_sample_shapes(self):
        buf = ReplayBuffer(capacity=10, seed=0)
        for i in range(8):
            buf.add(np.zeros(4), i % 11, -1.0, np.ones(4), False)
        s, a, r, s2, d = buf.sample(4)
        assert s.shape == (4, 4) and a.shape == (4,) and r.shape == (4,)
        assert s2.shape == (4, 4) and d.shape == (4,)

    def test_capacity_evicts_oldest(self):
        buf = ReplayBuffer(capacity=3, seed=0)
        for i in range(5):
            buf.add(np.full(4, i), 0, 0.0, np.zeros(4), False)
        assert len(buf) == 3
        assert buf.states[0][0] == pytest.approx(2.0)


class TestMLP:
    def test_forward_shape(self):
        net = MLP([4, 64, 64, 11], seed=0)
        out = net.forward(np.zeros((5, 4)))
        assert out.shape == (5, 11)

    def test_backward_gradient_shapes(self):
        net = MLP([4, 8, 11], seed=0)
        net.forward(np.zeros((3, 4)))
        gw, gb = net.backward(np.ones((3, 11)))
        for w, g in zip(net.W, gw):
            assert w.shape == g.shape
        for b, g in zip(net.b, gb):
            assert b.shape == g.shape

    def test_adam_fits_fixed_targets(self):
        rng = np.random.default_rng(0)
        net = MLP([4, 32, 11], seed=0)
        opt = Adam(net.params(), lr=0.01)
        x = rng.normal(size=(32, 4))
        y = rng.normal(size=(32, 11))

        def loss():
            return float(np.mean((net.forward(x) - y) ** 2))

        first = loss()
        for _ in range(300):
            pred = net.forward(x)
            err = pred - y
            grad = 2.0 * err / len(x)
            gw, gb = net.backward(grad)
            opt.step(net.params(), gw + gb)
        assert loss() < first * 0.5


class TestDQNAgent:
    def test_act_returns_legal_action(self):
        agent = DQNAgent(seed=0)
        mask = MASK_ALL.copy()
        mask[5] = False
        for _ in range(20):
            a = agent.act(np.zeros(4), mask, training=True)
            assert 0 <= a < 11 and a != 5

    def test_train_step_none_until_buffer_fills(self):
        agent = DQNAgent(seed=0)
        agent.store(np.zeros(4), 0, -1.0, np.zeros(4), False)
        assert agent.train_step() is None

    def test_train_step_returns_loss_after_warmup(self):
        agent = DQNAgent(seed=0)
        rng = np.random.default_rng(0)
        for i in range(70):
            agent.store(rng.normal(size=4), i % 11, -1.0, rng.normal(size=4), False)
        loss = agent.train_step()
        assert loss is not None and np.isfinite(loss) and loss >= 0

    def test_sync_target_copies_weights(self):
        agent = DQNAgent(seed=0)
        rng = np.random.default_rng(0)
        for i in range(70):
            agent.store(rng.normal(size=4), i % 11, -1.0, rng.normal(size=4), False)
        agent.train_step()
        before = [np.max(np.abs(a - b)) for a, b in zip(agent.net.W, agent.target.W)]
        assert any(d > 0 for d in before)
        agent.sync_target()
        after = [np.max(np.abs(a - b)) for a, b in zip(agent.net.W, agent.target.W)]
        assert all(d == pytest.approx(0.0) for d in after)

    def test_decay_epsilon(self):
        agent = DQNAgent(epsilon=1.0, epsilon_min=0.1, epsilon_decay=0.5, seed=0)
        agent.decay_epsilon()
        assert agent.epsilon == pytest.approx(0.5)
