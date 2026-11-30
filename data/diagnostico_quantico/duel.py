"""Diagnostic only (NOT in the project): DQN with the output reparametrised as Q = m + s (q - m),
m = mean over actions (no new parameters). s = 1 is the unchanged agent.
usage: duel.py agent s steps"""
import sys, pickle, dataclasses
sys.path[:0] = ["/home/gubio/CODESPACE/Pong-gamer/src", "/home/gubio/CODESPACE/Pong-gamer"]
import jax, numpy as np
from experimentos import GAMES, make_agent
from rl.dqn import evaluate, train

g = GAMES["pong"]; agent, s, steps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
Xt = pickle.load(open("teacher.pkl", "rb"))[2]
base = make_agent(agent, "pong")
if s != 1.0:
    raw = base.apply
    def apply(p, x):
        q = raw(p, x); m = q.mean(); return m + s * (q - m)
    base.apply = apply
cfg = dataclasses.replace(g["dqn"], total_steps=steps, eval_every=steps // 5, eval_episodes=10, lr=3.32e-4,
                          lr_out=3.08e-3, batch_size=64, target_update=250, grad_clip=100.0,
                          eps_decay_steps=15000, warmup=500, buffer_size=50000)
p, h = train(g["env"], base, cfg, seed=0)
evals = []
for row in h:
    if row["eval_return"] is not None and (not evals or evals[-1] != row["eval_return"]): evals.append(row["eval_return"])
q = np.asarray(jax.vmap(base.apply, in_axes=(None, 0))(p, Xt)); so = np.sort(q, 1)
print(agent, "s", s, "steps", steps, "evals", [round(e, 2) for e in evals])
print(" final return3 %.2f | Q mean %.3f std %.3f gap med %.4f greedy %s loss %.2e w %s" % (
    evaluate(g["env"], base, p, episodes=20, seed=10_000), q.mean(), q.mean(1).std(),
    np.median(so[:, -1] - so[:, -2]), np.round(np.bincount(q.argmax(1), minlength=3) / len(q), 2),
    np.mean([r["loss"] for r in h[-20:]]), np.round(np.asarray(p["w"]), 2)), flush=True)
