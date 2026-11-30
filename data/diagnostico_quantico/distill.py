"""Diagnostic: regress each agent onto the Q-values of a DQN-trained MLP (no bootstrapping).
usage: distill.py teacher            -> trains the MLP teacher (tuned config), saves data
       distill.py agent steps lr lr_out"""
import sys, time, pickle, dataclasses
sys.path[:0] = ["/home/gubio/CODESPACE/Pong-gamer/src", "/home/gubio/CODESPACE/Pong-gamer"]
import jax, jax.numpy as jnp, numpy as np, optax
from experimentos import GAMES, make_agent
from rl.dqn import evaluate, train

g = GAMES["pong"]; rng = np.random.default_rng(0)
if sys.argv[1] == "teacher":
    m = make_agent("mlp", "pong")
    cfg = dataclasses.replace(g["dqn"], total_steps=150_000, eval_every=0, lr=3.32e-4, lr_out=3.08e-3,
                              batch_size=64, target_update=250, grad_clip=100.0, eps_decay_steps=15000,
                              warmup=500, buffer_size=50000)
    p, _ = train(g["env"], m, cfg, seed=1)
    q = jax.jit(jax.vmap(m.apply, in_axes=(None, 0)))
    def collect(n, seed):
        env = g["env"](seed); o = env.reset(); X = []
        while len(X) < n:
            X.append(o)
            a = int(np.argmax(q(p, jnp.asarray([o], jnp.float32))[0])) if rng.random() > 0.2 else int(rng.integers(3))
            o, _, d, _ = env.step(a)
            if d: o = env.reset()
        return np.array(X, np.float32)
    X, Xt = collect(20000, 1), collect(4000, 2)
    Q, Qt = np.asarray(q(p, X)), np.asarray(q(p, Xt))
    s = np.sort(Qt, 1); gap = s[:, 2] - s[:, 1]
    print("teacher return3", evaluate(g["env"], m, p, episodes=10))
    print("Q mean %.3f std over states %.3f; action gap median %.4f p90 %.4f" %
          (Qt.mean(), Qt.mean(1).std(), np.median(gap), np.percentile(gap, 90)))
    pickle.dump((X, Q, Xt, Qt), open("teacher.pkl", "wb"))
    sys.exit()

agent, steps, lr, lr_out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
ADV = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0   # extra weight on the action differences
X, Q, Xt, Qt = pickle.load(open("teacher.pkl", "rb"))
m = make_agent(agent, "pong"); p = m.init(jax.random.PRNGKey(1))
opt = optax.multi_transform({"base": optax.adam(lr), "out": optax.adam(lr_out)}, m.labels(p))
st = opt.init(p); f = jax.vmap(m.apply, in_axes=(None, 0))

@jax.jit
def up(p, st, x, y):
    def loss(r):
        q = f(r, x); d = (q - q.mean(1, keepdims=True)) - (y - y.mean(1, keepdims=True))
        return optax.huber_loss(q, y).mean() + ADV * (0.5 * d ** 2).mean()
    l, gr = jax.value_and_grad(loss)(p)
    u, st = opt.update(gr, st, p)
    return optax.apply_updates(p, u), st, l

pred = jax.jit(f); t = time.time()
print(agent, "lr", lr, lr_out, "adv_weight", ADV, flush=True)
for i in range(1, steps + 1):
    k = rng.integers(0, len(X), 64)
    p, st, l = up(p, st, X[k], Q[k])
    if i % (steps // 4) == 0:
        P = np.asarray(pred(p, Xt))
        rmse = float(np.sqrt(((P - Qt) ** 2).mean()))
        agree = float((P.argmax(1) == Qt.argmax(1)).mean())
        w = np.round(np.asarray(p["w"]), 2) if isinstance(p, dict) else None
        print(f"  step {i:6d} rmse {rmse:.4f} agree {agree:.3f} return3 {evaluate(g['env'], m, p, episodes=5):.2f} w {w} t {time.time()-t:.0f}s", flush=True)
