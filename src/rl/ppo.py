"""Proximal Policy Optimization (Schulman et al. 2017, arXiv:1707.06347), shared by every agent.

The agent's model is the policy: model.apply(params, obs) gives one logit per action. The critic
(state value, used only during training) is the same classical MLP for every agent, so the models
differ in the policy alone.

    params, history = train(lambda s: PongEnv(seed=s, points_to_win=3), MLPQNet(6, 3), PPOConfig(), seed=0)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from agentes.mlp import MLPQNet
from rl.dqn import evaluate, write_history


@dataclass
class PPOConfig:
    total_steps: int = 500_000       # decisions, summed over the parallel environments
    n_envs: int = 8
    rollout: int = 128               # decisions per environment between updates
    epochs: int = 4
    minibatch: int = 256
    gamma: float = 0.99
    lam: float = 0.95                # generalized advantage estimation
    clip: float = 0.2
    entropy_coef: float = 0.01
    lr: float = 3e-4                 # policy
    lr_out: float | None = None      # policy "out" leaves (None = lr)
    critic_lr: float = 1e-3
    grad_clip: float = 0.5
    anneal: bool = True              # learning rates fall linearly to 0
    eval_every: int = 0              # decisions between greedy evaluations (0 = off)
    eval_episodes: int = 5


def gae(rewards, values, dones, last_value, gamma, lam):
    """Advantages for arrays of shape (time, envs); `dones` cuts the sum at episode ends."""
    adv = np.zeros_like(rewards)
    running, next_value = 0.0, last_value
    for t in range(len(rewards) - 1, -1, -1):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * alive * next_value - values[t]
        running = delta + gamma * lam * alive * running
        adv[t], next_value = running, values[t]
    return adv


def make_functions(model, critic, params, cfg: PPOConfig, n_updates):
    def rate(lr):
        return optax.linear_schedule(lr, 0.0, n_updates) if cfg.anneal else lr

    labels = model.labels(params) if hasattr(model, "labels") else jax.tree_util.tree_map(lambda _: "base", params)
    lr_out = cfg.lr if cfg.lr_out is None else cfg.lr_out
    actor_opt = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.multi_transform(
        {"base": optax.adam(rate(cfg.lr), eps=1e-5), "out": optax.adam(rate(lr_out), eps=1e-5)}, labels))
    critic_opt = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(rate(cfg.critic_lr), eps=1e-5))
    policy = jax.vmap(model.apply, (None, 0))
    value = jax.vmap(critic.apply, (None, 0))

    @jax.jit
    def act(actor, critic_params, obs):
        return jax.nn.log_softmax(policy(actor, obs)), value(critic_params, obs)[:, 0]

    @jax.jit
    def update(actor, critic_params, actor_state, critic_state, obs, actions, old_logp, adv, target):
        def actor_loss(p):
            logp_all = jax.nn.log_softmax(policy(p, obs))
            logp = logp_all[jnp.arange(obs.shape[0]), actions]
            a = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = jnp.exp(logp - old_logp)
            surrogate = jnp.minimum(ratio * a, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
            entropy = -(jnp.exp(logp_all) * logp_all).sum(-1).mean()
            return -surrogate - cfg.entropy_coef * entropy, entropy

        def critic_loss(c):
            return 0.5 * ((value(c, obs)[:, 0] - target) ** 2).mean()

        (_, entropy), g_a = jax.value_and_grad(actor_loss, has_aux=True)(actor)
        v_loss, g_c = jax.value_and_grad(critic_loss)(critic_params)
        up_a, actor_state = actor_opt.update(g_a, actor_state, actor)
        up_c, critic_state = critic_opt.update(g_c, critic_state, critic_params)
        return (optax.apply_updates(actor, up_a), optax.apply_updates(critic_params, up_c),
                actor_state, critic_state, v_loss, entropy)

    return act, update, actor_opt, critic_opt


def train(env_factory, model, cfg: PPOConfig, seed=0, log_path=None):
    """Train one policy; returns (params, history). history = list of per-episode dicts."""
    rng = np.random.default_rng(seed)
    envs = [env_factory(seed * 1000 + i) for i in range(cfg.n_envs)]
    n_obs, n_actions = envs[0].OBS_SIZE, envs[0].N_ACTIONS
    critic = MLPQNet(n_obs, 1, hidden=(64, 64))
    params = model.init(jax.random.PRNGKey(seed))
    critic_params = critic.init(jax.random.PRNGKey(seed + 1))
    batch = cfg.n_envs * cfg.rollout
    n_iter = cfg.total_steps // batch
    n_minibatches = max(1, batch // cfg.minibatch)
    act, update, actor_opt, critic_opt = make_functions(model, critic, params, cfg,
                                                        max(1, n_iter * cfg.epochs * n_minibatches))
    actor_state, critic_state = actor_opt.init(params), critic_opt.init(critic_params)
    greedy = jax.jit(lambda p, o: jnp.argmax(model.apply(p, o)))

    obs = np.array([e.reset() for e in envs], np.float32)
    ep_return, ep_steps = np.zeros(cfg.n_envs), np.zeros(cfg.n_envs, int)
    shape = (cfg.rollout, cfg.n_envs)
    history, steps, eval_score, v_loss, entropy = [], 0, None, float("nan"), float("nan")
    t0 = time.perf_counter()
    for _ in range(n_iter):
        o_buf = np.zeros((*shape, n_obs), np.float32)
        a_buf = np.zeros(shape, np.int32)
        logp_buf, v_buf, r_buf, d_buf = (np.zeros(shape, np.float32) for _ in range(4))
        for t in range(cfg.rollout):
            logp, values = (np.asarray(x) for x in act(params, critic_params, obs))
            cdf = np.cumsum(np.exp(logp), axis=1)
            actions = np.minimum((cdf < rng.random((cfg.n_envs, 1)) * cdf[:, -1:]).sum(1), n_actions - 1)
            o_buf[t], a_buf[t], v_buf[t] = obs, actions, values
            logp_buf[t] = logp[np.arange(cfg.n_envs), actions]
            for i, env in enumerate(envs):
                next_obs, r, done, info = env.step(int(actions[i]))
                steps += 1
                ep_return[i] += r
                ep_steps[i] += 1
                if done:
                    if info.get("truncated", False):                 # time limit: bootstrap its value
                        final = jnp.asarray([next_obs] * cfg.n_envs, jnp.float32)
                        r += cfg.gamma * float(act(params, critic_params, final)[1][0])
                    history.append({"episode": len(history) + 1, "env_steps": steps,
                                    "return": round(float(ep_return[i]), 4), "steps": int(ep_steps[i]),
                                    "entropy": round(entropy, 4), "loss": v_loss, "eval_return": eval_score,
                                    "wall_time": round(time.perf_counter() - t0, 3)})
                    ep_return[i], ep_steps[i] = 0.0, 0
                    next_obs = env.reset()
                obs[i], r_buf[t, i], d_buf[t, i] = next_obs, r, done
        adv = gae(r_buf, v_buf, d_buf, np.asarray(act(params, critic_params, obs)[1]), cfg.gamma, cfg.lam)
        data = [x.reshape(batch, *x.shape[2:]) for x in (o_buf, a_buf, logp_buf, adv, adv + v_buf)]
        for _ in range(cfg.epochs):
            for idx in np.array_split(rng.permutation(batch), n_minibatches):
                params, critic_params, actor_state, critic_state, loss, ent = update(
                    params, critic_params, actor_state, critic_state, *(x[idx] for x in data))
        v_loss, entropy = float(loss), float(ent)
        if cfg.eval_every and steps // cfg.eval_every > (steps - batch) // cfg.eval_every:
            eval_score = evaluate(env_factory, model, params, cfg.eval_episodes, act=greedy)

    if log_path is not None:
        write_history(history, log_path, cfg, model, params, seed)
    return params, history
