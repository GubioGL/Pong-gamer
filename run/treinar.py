"""Train agents (PPO by default) and save the learning curves in data/ppo/<game>/<agent>/.

    python run/treinar.py --jogo pong --agente vqc --sementes 0 1 2 3 4
    python run/treinar.py --jogo snake --agente mlp cv --sementes 0 --passos 5000   # quick test
    python run/treinar.py --jogo pong --agente mlp --sementes 0 1 2 --set lr=1e-3 --saida data/ajuste_ppo/lr1e-3

Settings come from src/experimentos.py (same for every agent: fair comparison).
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
import time

import jax
import jax.numpy as jnp

from avaliacao import match_stats
from experimentos import AGENTS, GAMES, make_agent
from paths import DATA
from rl import dqn, ppo


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jogo", choices=list(GAMES), required=True)
    ap.add_argument("--agente", choices=AGENTS, nargs="+", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0])
    ap.add_argument("--passos", type=int, default=None, help="override total_steps (quick tests)")
    ap.add_argument("--algo", choices=("ppo", "dqn"), default="ppo", help="dqn only to reproduce earlier runs")
    ap.add_argument("--saida", default=None, help="output folder (default data/ppo)")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="CHAVE=VALOR",
                    help="override a config field, e.g. --set lr=1e-3 --set n_envs=16 (tuning only)")
    args = ap.parse_args()

    g = GAMES[args.jogo]
    cfg = g[args.algo]
    if args.passos:
        cfg = dataclasses.replace(cfg, total_steps=args.passos)
        if args.algo == "dqn":
            cfg = dataclasses.replace(cfg, eps_decay_steps=min(cfg.eps_decay_steps, args.passos // 2),
                                      warmup=min(cfg.warmup, args.passos // 5))
    for item in args.sets:                                   # tuning overrides, cast to the field's type
        key, _, val = item.partition("=")
        fields = {f.name: f for f in dataclasses.fields(cfg)}
        if key not in fields:
            raise SystemExit(f"unknown config field {key!r}; options: {', '.join(fields)}")
        kind = type(getattr(cfg, key))
        cfg = dataclasses.replace(cfg, **{key: (val.lower() == "true") if kind is bool else kind(float(val)) if kind is int else kind(val)})
    out = _Path(args.saida) if args.saida else DATA / args.algo
    for agent in args.agente:
        for seed in args.sementes:
            t = time.perf_counter()
            path = out / args.jogo / agent / f"seed_{seed}.csv"
            model = make_agent(agent, args.jogo)
            params, hist = {"ppo": ppo, "dqn": dqn}[args.algo].train(g["env"], model, cfg, seed=seed, log_path=path)
            last = hist[-10:]
            mean = sum(h["return"] for h in last) / max(1, len(last))
            print(f"{args.jogo:5s} {agent:9s} seed {seed}: {len(hist)} episodes, "
                  f"mean return (last 10) {mean:.2f}, {time.perf_counter() - t:.0f}s -> {path}")
            if args.jogo == "pong":                          # final test on 21-point matches
                act = jax.jit(lambda p, o: jnp.argmax(model.apply(p, o)))
                stats = match_stats(lambda o: int(act(params, jnp.asarray(o, jnp.float32))))
                path.with_name(f"match21_seed_{seed}.json").write_text(json.dumps(stats))
                print(f"      21-point test: {stats}")


if __name__ == "__main__":
    main()
