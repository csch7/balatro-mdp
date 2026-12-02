"""The win / score / both objectives (cfg.reward_mode)."""
import random

import pytest

from game import BalatroMDP, deck_config, run_episode, score_hand
from planners import build_policy
from solvers import ExactSolver, ReferenceSolver


def _play_all(s):
    return ("play", tuple(range(min(5, len(s.hand)))))


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        deck_config("tiny", reward_mode="target")


def test_rewards_per_mode():
    for mode in ("win", "score", "both"):
        mdp = BalatroMDP(deck_config("tiny", reward_mode=mode, target=1))
        s = mdp.initial_state(random.Random(0))
        a = _play_all(s)
        pts = score_hand([s.hand[i] for i in a[1]], mdp.cfg.hand_table)
        ns, r, done = mdp.step(s, a, random.Random(0))
        if mode == "win":
            assert (r, ns.score, done) == (1.0, 1, True)       # round ends at the target
        elif mode == "score":
            assert (r, ns.score, done) == (float(pts), 0, False)
        else:
            assert r == pytest.approx(1.0 + mdp.cfg.score_weight * pts) and ns.score == 1 and not done
            ns2, r2, _ = mdp.step(ns, _play_all(ns), random.Random(0))
            assert r2 < 1.0 and ns2.score == 1                  # the win is paid only once


@pytest.mark.parametrize("mode", ["score", "both"])
def test_exact_matches_reference(mode):
    mdp = BalatroMDP(deck_config("tiny", reward_mode=mode))
    s = mdp.initial_state(random.Random(3))
    fast, ref = ExactSolver(mdp, 5e8).solve(s), ReferenceSolver(mdp, 200_000)
    assert max(abs(fast[a] - ref.q(s, a)) for a in fast) < 1e-9 * max(1.0, max(fast.values()))


def test_both_ranks_win_first():
    """V_both = V_win + w * E[chips], so its best action is (near-)optimal for winning."""
    s = BalatroMDP(deck_config("tiny")).initial_state(random.Random(5))
    q_win = ExactSolver(BalatroMDP(deck_config("tiny", reward_mode="win")), 5e8).solve(s)
    q_both = ExactSolver(BalatroMDP(deck_config("tiny", reward_mode="both")), 5e8).solve(s)
    best = max(q_both, key=q_both.get)
    assert max(q_win.values()) - q_win[best] < 1e-3


def test_outcome_reports_win_and_points():
    for mode in ("win", "score", "both"):
        mdp = BalatroMDP(deck_config("standard", reward_mode=mode))
        for spec in ("greedy", {"type": "uct", "iters": 20}):
            out = run_episode(mdp, build_policy(spec, mdp), "7:0")
            assert out.won == (out.points >= mdp.cfg.target)
            if mode == "score":
                assert out.reward == out.points
            if mode == "win":
                assert out.reward == float(out.won)
