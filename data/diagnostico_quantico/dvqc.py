"""Diagnostic only (NOT in the project): VQC with a dueling read-out, Q = V + A - mean(A),
V = wv * mean_i <Z_i> + bv from the same circuit (2 extra parameters).
usage: dvqc.py distill steps | dvqc.py dqn repeat steps [lr lr_out]"""
import sys, pickle, dataclasses
sys.path[:0] = ["/home/gubio/CODESPACE/Pong-gamer/src", "/home/gubio/CODESPACE/Pong-gamer"]
import jax, jax.numpy as jnp, numpy as np, optax, pennylane as qml
from agentes.vqc import QubitQNet
from experimentos import GAMES
from rl.dqn import evaluate, train


class Duel(QubitQNet):
    def _circuit(self, x, theta, lam):
        zz = super()._circuit(x, theta, lam)
        return zz + [qml.expval(qml.Z(i)) for i in range(self.n_qubits)]

    def init(self, key):
        return {**super().init(key), "wv": jnp.ones(()), "bv": jnp.zeros(())}

    def apply(self, p, x):
        e = self.expvals(p, x)
        a = p["w"] * e[:3] + p["b"]
        return p["wv"] * e[3:].mean() + p["bv"] + a - a.mean()

    def labels(self, p):
        return {**super().labels(p), "wv": "out", "bv": "out"}


class Repeat:
    N_ACTIONS, OBS_SIZE = 3, 6

    def __init__(self, env, k):
        self.env, self.k = env, k

    def reset(self):
        return self.env.reset()

    def step(self, a):
        total = 0.0
        for _ in range(self.k):
            o, r, d, info = self.env.step(a)
            total += r
            if d:
                break
        return o, total, d, info


g = GAMES["pong"]
m = Duel(6, 3, layers=4)
if sys.argv[1] == "distill":
    rng = np.random.default_rng(0)
    X, Q, Xt, Qt = pickle.load(open("teacher.pkl", "rb"))
    p = m.init(jax.random.PRNGKey(1))
    opt = optax.adam(1e-2)
    st = opt.init(p)
    f = jax.jit(jax.vmap(m.apply, in_axes=(None, 0)))

    @jax.jit
    def up(p, st, x, y):
        l, gr = jax.value_and_grad(lambda r: optax.huber_loss(f(r, x), y).mean())(p)
        u, st = opt.update(gr, st, p)
        return optax.apply_updates(p, u), st, l

    n = int(sys.argv[2])
    for i in range(1, n + 1):
        k = rng.integers(0, len(X), 64)
        p, st, l = up(p, st, X[k], Q[k])
        if i % (n // 4) == 0:
            P = np.asarray(f(p, Xt))
            print("duel distill step", i, "rmse %.4f agree %.3f return3 %.2f" % (
                np.sqrt(((P - Qt) ** 2).mean()), (P.argmax(1) == Qt.argmax(1)).mean(),
                evaluate(g["env"], m, p, episodes=5)), flush=True)
else:
    k, steps = int(sys.argv[2]), int(sys.argv[3])
    lr, lro = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 4 else (3.32e-4, 3.08e-3)
    env = lambda s: Repeat(g["env"](s), k)
    cfg = dataclasses.replace(g["dqn"], total_steps=steps, eval_every=steps // 10, eval_episodes=10, lr=lr,
                              lr_out=lro, batch_size=64, target_update=250, grad_clip=100.0,
                              eps_decay_steps=15000, warmup=500, buffer_size=50000)
    p, h = train(env, m, cfg, seed=0, log_path=f"duelvqc_k{k}_{lr}.csv")
    ev = []
    for r in h:
        if r["eval_return"] is not None and (not ev or ev[-1] != r["eval_return"]):
            ev.append(r["eval_return"])
    q = np.asarray(jax.vmap(m.apply, in_axes=(None, 0))(p, pickle.load(open("teacher.pkl", "rb"))[2]))
    s = np.sort(q, 1)
    print("duel dqn k", k, "lr", lr, lro, "evals", [round(e, 2) for e in ev], "return3",
          evaluate(env, m, p, episodes=20),
          "Q mean %.3f gap med %.4f loss %.2e" % (q.mean(), np.median(s[:, -1] - s[:, -2]),
                                                  np.mean([r["loss"] for r in h[-20:]])), flush=True)
