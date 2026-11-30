"""Diagnostic only (NOT in the project): same DQN and agents, but each decision is held for k frames
(action repeat, as in Atari). Changes the task for EVERY agent. usage: repeat.py agent k steps [seed]"""
import sys, dataclasses
sys.path[:0] = ["/home/gubio/CODESPACE/Pong-gamer/src", "/home/gubio/CODESPACE/Pong-gamer"]
import jax, jax.numpy as jnp, numpy as np
from avaliacao import match_env, match_stats
from experimentos import GAMES, make_agent
from games.pong.env import follow_ball_policy
from rl.dqn import evaluate, train

class Repeat:
    N_ACTIONS, OBS_SIZE = 3, 6
    def __init__(self, env, k): self.env, self.k = env, k
    def reset(self): return self.env.reset()
    def step(self, a):
        total = 0.0
        for _ in range(self.k):
            o, r, d, info = self.env.step(a); total += r
            if d: break
        return o, total, d, info
    winner = property(lambda self: self.env.winner)

g = GAMES["pong"]; agent, k, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
env = lambda s: Repeat(g["env"](s), k)
print("rule-based with repeat", k, match_stats(follow_ball_policy, lambda s: Repeat(match_env(s), k), 5), flush=True)
m = make_agent(agent, "pong")
cfg = dataclasses.replace(g["dqn"], total_steps=steps, eval_every=steps // 10, eval_episodes=10, lr=3.32e-4,
                          lr_out=3.08e-3, batch_size=64, target_update=250, grad_clip=100.0,
                          eps_decay_steps=15000, warmup=500, buffer_size=50000)
if agent != "mlp":                       # quantum: also the usual VQC learning rates
    if len(sys.argv) > 5: cfg = dataclasses.replace(cfg, lr=float(sys.argv[5]), lr_out=float(sys.argv[6]))
p, h = train(env, m, cfg, seed=seed, log_path=f"repeat_{agent}_k{k}_s{seed}_{cfg.lr}.csv")
ev = []
for row in h:
    if row["eval_return"] is not None and (not ev or ev[-1] != row["eval_return"]): ev.append(row["eval_return"])
act = jax.jit(lambda p, o: jnp.argmax(m.apply(p, o)))
print(agent, "k", k, "seed", seed, "lr", cfg.lr, cfg.lr_out, "evals", [round(e, 2) for e in ev])
print(" return3", evaluate(env, m, p, episodes=20, act=act), "match21",
      match_stats(lambda o: int(act(p, jnp.asarray(o, jnp.float32))), lambda s: Repeat(match_env(s), k), 10), flush=True)
