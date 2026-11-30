"""Diagnostic: short DQN run (MLP-tuned settings), then Q-value statistics on fixed states.
usage: qstats.py agent steps"""
import sys, pickle, dataclasses
sys.path[:0] = ["/home/gubio/CODESPACE/Pong-gamer/src", "/home/gubio/CODESPACE/Pong-gamer"]
import jax, numpy as np
from experimentos import GAMES, make_agent
from rl.dqn import evaluate, train

g = GAMES["pong"]; agent, steps = sys.argv[1], int(sys.argv[2])
Xt = pickle.load(open("teacher.pkl", "rb"))[2]
m = make_agent(agent, "pong")
cfg = dataclasses.replace(g["dqn"], total_steps=steps, eval_every=0, lr=3.32e-4, lr_out=3.08e-3, batch_size=64,
                          target_update=250, grad_clip=100.0, eps_decay_steps=15000, warmup=500, buffer_size=50000)
f = jax.jit(jax.vmap(m.apply, in_axes=(None, 0)))
def stats(tag, p, hist=()):
    q = np.asarray(f(p, Xt)); s = np.sort(q, 1)
    loss = np.mean([h["loss"] for h in hist[-20:]]) if hist else float("nan")
    print("%s %s: Q mean %.3f std(states) %.3f gap med %.4f greedy actions %s loss %.2e w %s b %s" % (
        agent, tag, q.mean(), q.mean(1).std(), np.median(s[:, -1] - s[:, -2]),
        np.round(np.bincount(q.argmax(1), minlength=3) / len(q), 2), loss,
        np.round(np.asarray(p["w"]), 2) if isinstance(p, dict) else None,
        np.round(np.asarray(p["b"]), 2) if isinstance(p, dict) else None), flush=True)
stats("init", m.init(jax.random.PRNGKey(0)))
p, h = train(g["env"], m, cfg, seed=0)
stats(f"{steps}", p, h)
print("return3", evaluate(g["env"], m, p, episodes=10))
