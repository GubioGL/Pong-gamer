"""Literature-comparable Pong evaluation: 21-point matches scored by point difference (-21..+21).

Training keeps its short 3-point matches; only the final test uses this protocol. The success
thresholds below were fixed (2026-11-29) before any run under this protocol: do not move them
after seeing results.
"""
from __future__ import annotations

import numpy as np

from games.pong.env import PongEnv

MATCH_POINTS = 21
# Safety cap only: the fraction of matches that reach it is reported as `truncated`.
MATCH_MAX_STEPS = 200_000
EVAL_MATCHES = 30
FRAME_SKIP = 4  # the agent decides every 4 frames; the rule-based and random players too
EVAL_SEED = 30_000
# Best mean final return in Wang et al. 2026 (arXiv:2603.10289, Table 1): 15.0, 4096-weight MLP.
LITERATURE_LEVEL = 15.0
# Mean reward of about 20 in Freinberger et al. 2024 (arXiv:2412.08725, Atari Pong).
SOLVED_LEVEL = 18.0


def match_env(seed):
    return PongEnv(seed=seed, points_to_win=MATCH_POINTS, max_steps=MATCH_MAX_STEPS, frame_skip=FRAME_SKIP)


def match_stats(policy, env_factory=match_env, episodes=EVAL_MATCHES, seed=EVAL_SEED):
    """Statistics of `policy(obs) -> action` over fresh matches."""
    rows = []
    for k in range(episodes):
        env = env_factory(seed + k)
        obs, done, total, info = env.reset(), False, 0.0, {}
        while not done:
            obs, r, done, info = env.step(policy(obs))
            total += r
        scored, conceded = info["score_player"], info["score_cpu"]
        rows.append((total, scored, conceded, scored - conceded, env.winner == "player", info["truncated"]))
    names = ("test", "scored", "conceded", "point_diff", "win_rate", "truncated")
    return {n: round(float(np.mean(c)), 3) for n, c in zip(names, zip(*rows))}


def bootstrap_ci(values, n=10_000, seed=0):
    """95% percentile bootstrap interval of the mean (one value per training seed)."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(point_diffs, random_diff, rule_diff):
    """Level reached by one agent, from its point difference in each training seed."""
    mean, (lo, hi) = float(np.mean(point_diffs)), bootstrap_ci(point_diffs)
    if len(point_diffs) < 5:
        level = "inconclusive (fewer than 5 seeds)"
    elif lo <= random_diff:
        level = "0: not shown to learn"
    elif lo <= 0:
        level = "1: learns (above random)"
    elif lo <= rule_diff:
        level = "2: wins on average"
    elif mean < LITERATURE_LEVEL:
        level = "3: beats the rule-based player"
    elif mean < SOLVED_LEVEL:
        level = "4: literature level"
    else:
        level = "5: solved"
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "level": level}
