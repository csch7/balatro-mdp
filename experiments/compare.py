"""Win rate and score of several methods on the same games. Every method plays the same `episodes`
games: game i uses seed "<seed>:<i>", so all methods see the same shuffled decks (paired comparison).
What the methods maximize is cfg.reward_mode; win rate and score are reported in every mode."""
from __future__ import annotations

import math
import time

from game.config import Config
from game.episode import run_episode
from game.mdp import BalatroMDP
from planners.registry import build_policy

from .progress import bar


def _mean_se(xs) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1) / n)


def compare_policies(cfg: Config, methods: list, episodes: int, seed, reference: str | None = None) -> list[dict]:
    """Run each method spec for `episodes` games; if `reference` names a method listed earlier, also
    report paired differences against it. Returns one row per method; `outcomes` holds every game."""
    mdp = BalatroMDP(cfg)
    rows, outcomes = [], {}
    for spec in bar(methods, desc=f"methods ({cfg.reward_mode}, target {cfg.target})"):
        policy = build_policy(spec, mdp)
        t0, games = time.time(), {"won": [], "points": [], "reward": []}
        loop = bar(range(episodes), desc=policy.label, unit="game")
        for ep in loop:
            out = run_episode(mdp, policy, f"{seed}:{ep}")
            games["won"].append(int(out.won)); games["points"].append(out.points); games["reward"].append(out.reward)
            loop.set_postfix(win=f"{sum(games['won']) / len(games['won']):.3f}",
                             score=f"{sum(games['points']) / len(games['points']):.0f}")
        p = sum(games["won"]) / episodes
        score, score_se = _mean_se(games["points"])
        row = {"method": policy.label, "reward_mode": cfg.reward_mode, "target": cfg.target, "episodes": episodes,
               "wins": sum(games["won"]), "win_rate": p, "se": math.sqrt(p * (1 - p) / episodes),
               "mean_score": score, "score_se": score_se}
        line = f"  {policy.label:46s} win={p:.3f} +/- {row['se']:.3f}  score={score:6.0f} +/- {score_se:4.0f}"
        if cfg.reward_mode == "both":
            row["mean_reward"], row["reward_se"] = _mean_se(games["reward"])
            line += f"  objective={row['mean_reward']:.4f}"
        if policy.sim is not None:
            row["sec_per_game"] = (time.time() - t0) / episodes
            row["calls_per_game"] = policy.sim.calls / episodes
            line += f"  {row['sec_per_game']:5.1f}s/game  {row['calls_per_game']:7.0f} calls/game"
        for k, v in policy.stats().items():
            row[k] = v
            line += f"  {k.replace('_', ' ')} {v:.3f}"
        if reference in outcomes and policy.label != reference:
            ref = outcomes[reference]
            md, sd = _mean_se([a - b for a, b in zip(games["won"], ref["won"])])
            ms, ss = _mean_se([a - b for a, b in zip(games["points"], ref["points"])])
            row.update(vs_reference=md, vs_reference_se=sd, vs_reference_score=ms, vs_reference_score_se=ss)
            line += f"  vs {reference}: win {md:+.3f} +/- {sd:.3f}, score {ms:+.0f} +/- {ss:.0f}"
        row["outcomes"] = games
        print(line, flush=True)
        rows.append(row)
        outcomes[policy.label] = games
    return rows
