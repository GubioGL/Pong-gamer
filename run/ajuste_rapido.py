"""Two-round random search of the DQN/optimizer settings (Pong, one tuning seed), then final seeds.

    python run/ajuste_rapido.py --agente mlp --passos 50000 --saida data/ajuste50k --finais 1 2 3 4 5
    python run/ajuste_rapido.py --agente mlp --passos 100000 --de data/ajuste50k --saida data/ajuste100k --finais 1 2 3 4 5
    python run/ajuste_rapido.py --agente mlp --passos 600 --n1 2 --n2 1 --finais 1 --saida /tmp/x  # smoke

Round 1: the current defaults (trial 0) plus random configurations. Round 2: variations of the
best round-1 configurations. Every agent gets the same search space and number of trials.
`select` (20 greedy episodes) chooses the configuration; `test` (50 other episodes) is never used
to choose and is the number to report. Rows are written to <saida>/resumo.csv as trials finish.
With --finais, the default and the best configuration are then trained on those (new) seeds;
results go to <saida>/final_<agent>.csv and the figure to paper/figures/<saida name>_<agent>.pdf.
--de skips the search: the best configuration of <de>/resumo.csv is used as is (final runs only).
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
import csv
import dataclasses
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm

from avaliacao import match_stats
from paths import DATA, save_figure

KEYS = ("lr", "lr_out", "batch_size", "target_update", "grad_clip", "eps_decay_steps", "warmup", "gamma", "buffer_size")
CHOICES = {"batch_size": (16, 32, 64, 128), "target_update": (50, 100, 250, 500, 1000),
           "grad_clip": (1.0, 10.0, 100.0), "eps_decay_steps": (0.2, 0.3, 0.5, 0.7),  # fraction of steps
           "warmup": (200, 500, 1000), "gamma": (0.95, 0.98, 0.99), "buffer_size": (10_000, 20_000, 50_000)}
LOG_RANGES = {"lr": (1e-4, 3e-2), "lr_out": (1e-3, 1e-1)}
EVAL_EVERY, EVAL_EPISODES, TEST_EPISODES = 2_500, 10, 50   # search/tuning use the training match


def draw(key, rng, steps):
    if key in LOG_RANGES:
        lo, hi = LOG_RANGES[key]
        return float(f"{lo * (hi / lo) ** rng.random():.3g}")
    v = rng.choice(CHOICES[key])
    return int(v * steps) if key == "eps_decay_steps" else v


def mutate(base, rng, steps):
    """Copy of `base` with learning rates jittered and two other settings redrawn."""
    new = dict(base)
    for k, (lo, hi) in LOG_RANGES.items():
        new[k] = float(f"{min(hi, max(lo, base[k] * 2 ** rng.uniform(-1, 1))):.3g}")
    for k in rng.sample(list(CHOICES), 2):
        new[k] = draw(k, rng, steps)
    return new


def _setup():
    """Pin the worker to two cores (avoids thread contention); imports happen after it."""
    worker = (mp.current_process()._identity or (1,))[0]
    cpus = sorted(_os.sched_getaffinity(0))
    if len(cpus) > 2:
        _os.sched_setaffinity(0, {cpus[(2 * worker) % len(cpus)], cpus[(2 * worker + 1) % len(cpus)]})


def run_trial(job):
    agent, rnd, trial, conf, steps, seed, out = job
    _setup()
    from experimentos import GAMES, make_agent
    from rl.dqn import evaluate, train

    g = GAMES["pong"]
    cfg = dataclasses.replace(g["dqn"], total_steps=steps, eval_every=0, **conf)
    model = make_agent(agent, "pong")
    t = time.perf_counter()
    params, _ = train(g["env"], model, cfg, seed=seed,
                      log_path=_Path(out) / "pong" / agent / f"trial_{trial:02d}.csv")
    select = evaluate(g["env"], model, params, episodes=20, seed=10_000)
    test = evaluate(g["env"], model, params, episodes=TEST_EPISODES, seed=30_000)
    return {"agent": agent, "round": rnd, "trial": trial, **conf, "select": round(select, 3),
            "test": round(test, 3), "seconds": round(time.perf_counter() - t)}


def run_final(job):
    """Train one configuration on one new seed; return its test statistics and greedy-eval curve."""
    agent, name, conf, steps, seed, out = job
    _setup()
    import jax
    import jax.numpy as jnp
    from experimentos import GAMES, make_agent
    from rl.dqn import evaluate, train

    g = GAMES["pong"]
    cfg = dataclasses.replace(g["dqn"], total_steps=steps, eval_every=min(EVAL_EVERY, steps),
                              eval_episodes=EVAL_EPISODES, **conf)
    model = make_agent(agent, "pong")
    params, hist = train(g["env"], model, cfg, seed=seed,
                         log_path=_Path(out) / name / "pong" / agent / f"seed_{seed}.csv")
    # the history only shows an evaluation at the next episode end: recover the step it was made at
    curve = {h["env_steps"] // cfg.eval_every * cfg.eval_every: h["eval_return"]
             for h in hist if h["eval_return"] is not None}
    curve[steps] = evaluate(g["env"], model, params, episodes=EVAL_EPISODES, seed=10_000)
    act = jax.jit(lambda p, o: jnp.argmax(model.apply(p, o)))
    stats = match_stats(lambda o: int(act(params, jnp.asarray(o, jnp.float32))), g["env"], TEST_EPISODES)
    return {"agent": agent, "config": name, "seed": seed, **stats}, curve


def references():
    from experimentos import GAMES
    from games.pong.env import PongEnv, follow_ball_policy

    rng = random.Random(0)
    return {"random": match_stats(lambda o: rng.randrange(PongEnv.N_ACTIONS), GAMES["pong"]["env"], TEST_EPISODES),
            "rule-based": match_stats(follow_ball_policy, GAMES["pong"]["env"], TEST_EPISODES)}


def plot(agent, steps, results, ref, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=(2, 1), sharey=True)
    colors = {"default": "tab:gray", "tuned": "tab:blue"}
    every = min(EVAL_EVERY, steps)
    grid = np.arange(every, steps + 1, every)
    for i, (conf, color) in enumerate(colors.items()):
        runs = [(row, c) for row, c in results if row["config"] == conf]
        ys = np.array([np.interp(grid, sorted(c), [c[k] for k in sorted(c)]) for _, c in runs])
        for y in ys:
            a.plot(grid, y, color=color, lw=0.6, alpha=0.35)
        a.plot(grid, ys.mean(0), color=color, lw=2.2, label=f"{conf} (mean of {len(ys)} seeds)")
        b.scatter([i] * len(runs), [row["test"] for row, _ in runs], color=color)
        b.hlines(np.mean([row["test"] for row, _ in runs]), i - 0.25, i + 0.25, color=color, lw=2.2)
    for ax in (a, b):
        for label, color in (("random", "tab:red"), ("rule-based", "tab:green")):
            ax.axhline(ref[label]["test"], color=color, ls="--", lw=1, label=label if ax is a else None)
    a.set(xlabel="environment steps", ylabel="return (greedy policy)", title=f"Pong, {agent}: learning")
    b.set_xticks([0, 1], list(colors))
    b.set(xlim=(-0.5, 1.5), title=f"final test ({TEST_EPISODES} matches per seed)")
    a.legend(fontsize=8, loc="upper left")
    return save_figure(fig, name)


def run_finals(pool, bar, agent, default, tuned, steps, seeds, out):
    confs = {"default": default, "tuned": tuned}
    futures = [pool.submit(run_final, (agent, name, c, steps, seed, str(out)))
               for name, c in confs.items() for seed in seeds]
    results = []
    for fut in as_completed(futures):
        results.append(fut.result())
        bar.update()
        bar.write(f"final {results[-1][0]}")
    results.sort(key=lambda r: (r[0]["config"], r[0]["seed"]))
    ref = references()
    with (out / f"final_{agent}.csv").open("w", newline="") as ff:
        fw = csv.DictWriter(ff, fieldnames=list(results[0][0]))
        fw.writeheader()
        fw.writerows(r for r, _ in results)
        fw.writerows({"agent": k, "config": "reference", **v} for k, v in ref.items())
    bar.write(f"reference {ref}")
    bar.write(f"figure: {plot(agent, steps, results, ref, f'{out.name}_{agent}')}")


def load_best(path, agent, default):
    """Configuration with the highest `select` score for `agent` in a search summary."""
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["agent"] == agent]
    if not rows:
        raise SystemExit(f"no trials for {agent} in {path}")
    best = max(rows, key=lambda r: float(r["select"]))
    return {k: type(default[k])(float(best[k])) for k in KEYS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--agente", nargs="+", default=["mlp", "vqc"])
    ap.add_argument("--passos", type=int, default=10_000)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--n1", type=int, default=32)
    ap.add_argument("--n2", type=int, default=16)
    ap.add_argument("--processos", type=int, default=6)
    ap.add_argument("--saida", default=str(DATA / "ajuste10k"))
    ap.add_argument("--finais", type=int, nargs="*", default=[], help="seeds for the final runs")
    ap.add_argument("--de", help="search folder to take the best configuration from (no new search)")
    args = ap.parse_args()
    if args.de and not args.finais:
        ap.error("--de needs --finais")

    from experimentos import GAMES
    d, steps = GAMES["pong"]["dqn"], args.passos
    default = {k: getattr(d, k) for k in KEYS}
    default["eps_decay_steps"] = min(d.eps_decay_steps, steps // 2)   # same rule as treinar.py --passos
    default["warmup"] = min(d.warmup, steps // 5)
    out = _Path(args.saida)
    out.mkdir(parents=True, exist_ok=True)
    if args.de:
        tuned = {a: load_best(_Path(args.de) / "resumo.csv", a, default) for a in args.agente}
        with ProcessPoolExecutor(args.processos, mp_context=mp.get_context("spawn"), max_tasks_per_child=1
                                 ) as pool, tqdm(total=len(args.agente) * 2 * len(args.finais), unit="run",
                                                 smoothing=0.05, mininterval=5) as bar:
            for agent in args.agente:
                bar.write(f"tuned {agent}: {tuned[agent]}")
                run_finals(pool, bar, agent, default, tuned[agent], steps, args.finais, out)
        return

    # a fresh process per trial (max_tasks_per_child=1) frees the memory held by compiled functions
    with (out / "resumo.csv").open("w", newline="") as f, ProcessPoolExecutor(
            args.processos, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool, tqdm(
            total=len(args.agente) * (args.n1 + args.n2 + 2 * len(args.finais)), unit="run",
            smoothing=0.05, mininterval=5) as bar:
        w = csv.DictWriter(f, fieldnames=["agent", "round", "trial", *KEYS, "select", "test", "seconds"])
        w.writeheader()
        for agent in args.agente:
            rng = random.Random(0)                     # same round-1 configurations for every agent
            done = []

            def run_round(rnd, confs, first):
                jobs = [(agent, rnd, first + i, c, steps, args.semente, str(out))
                        for i, c in enumerate(confs)]
                for fut in as_completed([pool.submit(run_trial, j) for j in jobs]):
                    row = fut.result()
                    done.append(row)
                    w.writerow(row)
                    f.flush()
                    bar.update()
                    bar.write(f"{agent} r{rnd} trial {row['trial']:2d}: select {row['select']:6.2f} "
                              f"test {row['test']:6.2f} ({row['seconds']}s)")

            run_round(1, [default] + [{k: draw(k, rng, steps) for k in KEYS} for _ in range(args.n1 - 1)], 0)
            top = sorted(done, key=lambda r: -r["select"])[:4]
            run_round(2, [mutate({k: top[i % len(top)][k] for k in KEYS}, rng, steps)
                          for i in range(args.n2)], args.n1)
            assert len(done) == args.n1 + args.n2
            best = max(done, key=lambda r: r["select"])
            base = next(r for r in done if r["trial"] == 0)
            bar.write(f"BEST {agent}: trial {best['trial']} select {best['select']} test {best['test']} "
                  f"(default test {base['test']}) " + " ".join(f"--set {k}={best[k]}" for k in KEYS))
            if not args.finais:
                continue
            run_finals(pool, bar, agent, default, {k: best[k] for k in KEYS}, steps, args.finais, out)


if __name__ == "__main__":
    main()
