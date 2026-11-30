"""Diagnostic: can each agent imitate the rule-based player (supervised, no RL)?
usage: sup.py agent steps lr lr_out"""
import sys, time
sys.path[:0] = ["/home/gubio/CODESPACE/Pong-gamer/src", "/home/gubio/CODESPACE/Pong-gamer"]
import jax, jax.numpy as jnp, numpy as np, optax
from experimentos import GAMES, make_agent
from games.pong.env import follow_ball_policy
from rl.dqn import evaluate

agent, steps, lr, lr_out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
g = GAMES["pong"]
rng = np.random.default_rng(0)

def collect(n, seed):
    env = g["env"](seed); o = env.reset(); X, Y = [], []
    while len(X) < n:
        X.append(o); Y.append(follow_ball_policy(o))
        a = Y[-1] if rng.random() < 0.7 else int(rng.integers(3))
        o, _, d, _ = env.step(a)
        if d: o = env.reset()
    return np.array(X, np.float32), np.array(Y)

X, Y = collect(20000, 1); Xt, Yt = collect(4000, 2)
m = make_agent(agent, "pong"); p = m.init(jax.random.PRNGKey(1))
opt = optax.multi_transform({"base": optax.adam(lr), "out": optax.adam(lr_out)}, m.labels(p))
st = opt.init(p); f = jax.vmap(m.apply, in_axes=(None, 0))

@jax.jit
def up(p, st, x, y):
    l, gr = jax.value_and_grad(lambda q: optax.softmax_cross_entropy_with_integer_labels(f(q, x), y).mean())(p)
    u, st = opt.update(gr, st, p)
    return optax.apply_updates(p, u), st, l

pred = jax.jit(f)
t = time.time()
print(agent, "lr", lr, lr_out, "class freq", np.bincount(Yt, minlength=3) / len(Yt))
for i in range(1, steps + 1):
    k = rng.integers(0, len(X), 64)
    p, st, l = up(p, st, X[k], Y[k])
    if i % (steps // 4) == 0:
        acc = float((np.argmax(pred(p, Xt), 1) == Yt).mean())
        ret = evaluate(g["env"], m, p, episodes=5)
        w = np.round(np.asarray(p["w"]), 2) if "w" in p and not isinstance(p, list) else None
        print(f"  step {i:5d} ce {float(l):.3f} acc {acc:.3f} return3 {ret:.2f} w {w} t {time.time()-t:.0f}s", flush=True)
