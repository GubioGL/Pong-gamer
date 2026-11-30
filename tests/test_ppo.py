import numpy as np
import pytest

pytest.importorskip("jax")

from agentes.mlp import MLPQNet  # noqa: E402
from rl.dqn import evaluate  # noqa: E402
from rl.ppo import PPOConfig, gae, train  # noqa: E402


def test_gae_matches_hand_computation_and_stops_at_episode_end():
    # one environment, three steps, the episode ends at the second one
    adv = gae(rewards=np.array([[1.0], [2.0], [3.0]]), values=np.array([[0.5], [0.5], [0.5]]),
              dones=np.array([[0.0], [1.0], [0.0]]), last_value=np.array([4.0]), gamma=0.5, lam=0.5)
    d2 = 3.0 + 0.5 * 4.0 - 0.5
    d1 = 2.0 - 0.5
    d0 = 1.0 + 0.5 * 0.5 - 0.5
    np.testing.assert_allclose(adv[:, 0], [d0 + 0.25 * d1, d1, d2])


class SignEnv:
    """Action 1 is right when the observation is positive, action 0 otherwise; 20-step episodes."""
    OBS_SIZE, N_ACTIONS = 1, 2

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.t, self.x = 0, self.rng.choice([-1.0, 1.0])
        return [self.x]

    def step(self, a):
        r = 1.0 if a == int(self.x > 0) else -1.0
        self.t, self.x = self.t + 1, self.rng.choice([-1.0, 1.0])
        return [self.x], r, self.t >= 20, {"truncated": False}


def test_ppo_learns_a_trivial_task_and_logs_episodes():
    model = MLPQNet(1, 2, hidden=(16,))
    cfg = PPOConfig(total_steps=8_000, lr=3e-3)
    params, history = train(SignEnv, model, cfg, seed=0)
    assert evaluate(SignEnv, model, params, episodes=3) == 20.0
    assert history[-1]["env_steps"] <= cfg.total_steps and "eval_return" in history[-1]
