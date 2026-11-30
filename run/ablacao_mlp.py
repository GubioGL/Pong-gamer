"""What helps the MLP with DQN? One change at a time over the tuned settings (Pong, 500k decisions).

    python run/ablacao_mlp.py --variante net256 --semente 1
Output: data/ablacao_mlp/<variant>/pong/mlp/seed_<n>.csv and match21_seed_<n>.json.
The base case (2x64, Adam, no frame skip) is data/experimentos_ajustado.
"""

# --- repository layout: src/ and run/ go on the import path, and relative paths
# --- such as "data/..." are resolved from the repository root. Keep this block in every script.
import os as _os
import sys as _sys
from pathlib import Path as _Path

_HERE = _Path(__file__).resolve().parent if "__file__" in globals() else _Path.cwd()
_ROOT = next(p for p in (_HERE, *_HERE.parents) if (p / "src").is_dir() and (p / "run").is_dir())
for _p in (_ROOT / "run", _ROOT / "src", _HERE, _ROOT):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
_os.chdir(_ROOT)
# ---------------------------------------------------------------------------------

import argparse
import dataclasses
import json

import jax
import jax.numpy as jnp

from agentes.mlp import MLPQNet
from avaliacao import match_env, match_stats
from experimentos import GAMES
from games.pong import PongEnv
from paths import DATA
from rl.dqn import train

TUNED = dict(lr=0.000332, lr_out=0.00308, batch_size=64, target_update=250, grad_clip=100.0,
             eps_decay_steps=15_000, warmup=500, gamma=0.99, buffer_size=50_000)
# variant -> (hidden layers, optimizer, frame skip)
VARIANTS = {"net128": ((128, 128), "adam", 1), "net256": ((256, 256), "adam", 1),
            "rmsprop": ((64, 64), "rmsprop", 1), "adam_decay": ((64, 64), "adam_decay", 1),
            "frameskip4": ((64, 64), "adam", 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variante", choices=list(VARIANTS), required=True)
    ap.add_argument("--semente", type=int, required=True)
    args = ap.parse_args()
    hidden, optimizer, skip = VARIANTS[args.variante]
    cfg = dataclasses.replace(GAMES["pong"]["dqn"], optimizer=optimizer, **TUNED)

    def env(seed):
        return PongEnv(seed=seed, points_to_win=3, max_steps=5_000, frame_skip=skip)

    def test_env(seed):
        return PongEnv(config=dataclasses.replace(match_env(seed).cfg, frame_skip=skip), seed=seed)

    model = MLPQNet(6, 3, hidden=hidden)
    path = DATA / "ablacao_mlp" / args.variante / "pong" / "mlp" / f"seed_{args.semente}.csv"
    params, _ = train(env, model, cfg, seed=args.semente, log_path=path)
    act = jax.jit(lambda p, o: jnp.argmax(model.apply(p, o)))
    stats = match_stats(lambda o: int(act(params, jnp.asarray(o, jnp.float32))), test_env)
    path.with_name(f"match21_seed_{args.semente}.json").write_text(json.dumps(stats))
    print(args.variante, args.semente, stats)


if __name__ == "__main__":
    main()
