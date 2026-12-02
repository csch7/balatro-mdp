"""What does UCT actually do? (configs/uct_policy.yaml)

Plays a set of full games with UCT and records every decision: the hand, the action UCT chose, how
much it searched each alternative, and what a simpler policy (greedy by default) would have done in
the same spot. From those records it makes two kinds of figures:

  1. a turn-by-turn walkthrough of one game (uct_walkthrough.png), and
  2. a summary over all games: when UCT discards and disagrees with the simple policy
     (uct_situations.png), and which hands it plays and keeps (uct_hand_types.png).

Game i uses seed "<seed>:<i>", the same as in the full-game experiment, so these are the very
games behind those win rates (for the same seed and UCT settings).
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from game.config import Config, config_from_dict
from game.episode import Episode, episode_rngs
from game.mdp import BalatroMDP, State
from game.rules import Action, card_label, evaluate
from planners.registry import build_policy
from planners.uct import UCT

from .progress import bar


# --- recording decisions --------------------------------------------------------------------

def describe_action(state: State, action: Action) -> dict:
    """An action in readable form: play or discard, which cards, and the poker hand involved.
    For a play, `hand_type` is the hand played; for a discard, it is the hand in the cards kept."""
    kind, idx = action
    chosen = [state.hand[i] for i in idx]
    kept = [c for i, c in enumerate(state.hand) if i not in idx]
    shown = chosen if kind == "play" else kept
    return {"action": kind,
            "cards": [card_label(c) for c in chosen],
            "hand_type": evaluate(shown)[0] if shown else None}


def search_summary(node, cfg: Config, scale: float, top_k: int) -> list[dict]:
    """The `top_k` root actions UCT ranks highest after a search (most visits, ties by value), with their visit counts and
    estimated values (win probability in "win" mode, chips in "score" mode)."""
    order = sorted(range(len(node.actions)), key=lambda i: UCT.rank(node, i), reverse=True)
    return [{**describe_action(node.rep, node.actions[i]),
             "visits": node.Na[i],
             "value": node.Wa[i] / node.Na[i] * scale if node.Na[i] else None}
            for i in order[:top_k]]


def record_game(mdp: BalatroMDP, uct, other, seed, top_k: int) -> dict:
    """Play one game with UCT and return every decision it made. At each turn, also ask `other`
    (a no-search policy) what it would do in the same state; it does not affect the game."""
    deck_rng, policy_rng = episode_rngs(seed)
    other_rng = random.Random(f"other:{seed}")     # so `other` never changes UCT's searches
    game = Episode(mdp, deck_rng)
    decisions = []
    while not game.done:
        s = game.state
        root = uct.search(s, policy_rng)             # the same search UCT.act runs
        candidates = search_summary(root, mdp.cfg, uct.scale, top_k)
        chosen = root.actions[UCT.best_index(root)]
        alternative = other.act(s, other_rng)
        decisions.append({
            "turn": len(decisions) + 1,
            "hands_left": s.hands_left,
            "discards_left": s.discards_left,
            "score_before": game.points,
            "hand": [card_label(c) for c in s.hand],
            **describe_action(s, chosen),
            "value": candidates[0]["value"],
            "candidates": candidates,
            "other": describe_action(s, alternative),
            "agrees": alternative == chosen,
        })
        game.step(chosen)
    return {"seed": seed, "points": game.points, "won": game.points >= mdp.cfg.target,
            "decisions": decisions}


def play_other(mdp: BalatroMDP, policy, seed) -> list[dict]:
    """The plays `policy` makes in its own game with this seed (for comparing hand types)."""
    deck_rng, policy_rng = episode_rngs(seed)
    game, plays = Episode(mdp, deck_rng), []
    while not game.done:
        action = policy.act(game.state, policy_rng)
        if action[0] == "play":
            plays.append(describe_action(game.state, action))
        game.step(action)
    return plays


# --- summaries ------------------------------------------------------------------------------

def by_situation(games: list[dict]) -> list[dict]:
    """For each (hands left, discards left): how often UCT discards and how often it disagrees
    with the other policy. Ordered from the start of the round to the end."""
    groups = defaultdict(list)
    for g in games:
        for d in g["decisions"]:
            groups[(d["hands_left"], d["discards_left"])].append(d)
    rows = []
    for (hands, discards), ds in sorted(groups.items(), reverse=True):
        rows.append({"hands_left": hands, "discards_left": discards, "decisions": len(ds),
                     "discard_rate": sum(d["action"] == "discard" for d in ds) / len(ds),
                     "disagree_rate": sum(not d["agrees"] for d in ds) / len(ds)})
    return rows


def hand_type_counts(games: list[dict], other_plays: list[list[dict]]) -> dict:
    """Hand types UCT plays, hand types the other policy plays in its own games, and the hand
    UCT is holding on to when it discards."""
    uct_plays = Counter(d["hand_type"] for g in games for d in g["decisions"] if d["action"] == "play")
    kept = Counter(d["hand_type"] or "nothing" for g in games for d in g["decisions"] if d["action"] == "discard")
    other = Counter(p["hand_type"] for plays in other_plays for p in plays)
    return {"uct_plays": dict(uct_plays), "other_plays": dict(other), "uct_keeps_when_discarding": dict(kept)}


def print_walkthrough(game: dict, other_label: str):
    """The walkthrough figure as text, for the log."""
    print(f"\nGame {game['seed']}: {'won' if game['won'] else 'lost'} with {game['points']} chips")
    for d in game["decisions"]:
        alt = d["other"]
        note = "" if d["agrees"] else f"   ({other_label} would {alt['action']} {' '.join(alt['cards'])})"
        print(f"  turn {d['turn']} (hands {d['hands_left']}, discards {d['discards_left']}, "
              f"score {d['score_before']}): {' '.join(d['hand'])}")
        kind = "plays" if d["action"] == "play" else "discards"
        held = d["hand_type"] if d["action"] == "play" else f"keeping {d['hand_type'] or 'nothing'}"
        print(f"    UCT {kind} {' '.join(d['cards'])} [{held}]  "
              f"value {d['value']:.3f}, {d['candidates'][0]['visits']} visits{note}")


# --- the experiment -------------------------------------------------------------------------

def run_uct_policy(conf, out_dir):
    cfg = config_from_dict(conf["game"])
    mdp = BalatroMDP(cfg)
    p = conf["params"]
    uct = build_policy(conf["uct"], mdp)
    other = build_policy(conf["compare_to"], mdp)
    seeds = [f"{p['seed']}:{i}" for i in range(p["games"])]

    games = [record_game(mdp, uct, other, s, p["top_k"]) for s in bar(seeds, desc="UCT games", unit="game")]
    other_plays = [play_other(mdp, other, s) for s in seeds]
    wins = sum(g["won"] for g in games)
    print(f"UCT ({uct.label}) on the {conf['game'].get('deck', 'standard')} deck, target {cfg.target}: "
          f"won {wins} of {len(games)} games")

    situations = by_situation(games)
    print(f"\nWhen does UCT discard, and disagree with {other.label}?")
    print("  hands  discards  decisions  UCT discards  disagrees")
    for r in situations:
        print(f"  {r['hands_left']:5d}  {r['discards_left']:8d}  {r['decisions']:9d}  "
              f"{r['discard_rate']:11.0%}  {r['disagree_rate']:9.0%}")
    hand_types = hand_type_counts(games, other_plays)

    shown = games[p["walkthrough_game"]]
    print_walkthrough(shown, other.label)

    results = {"uct": uct.label, "compare_to": other.label, "wins": wins, "games": games,
               "situations": situations, "hand_types": hand_types}
    if conf.get("plot", True):
        from . import policy_plots                # optional matplotlib dependency
        out = Path(out_dir)
        results["figures"] = [
            policy_plots.plot_walkthrough(shown, cfg, other.label, out / "uct_walkthrough.png"),
            policy_plots.plot_situations(situations, other.label, out / "uct_situations.png"),
            policy_plots.plot_hand_types(hand_types, other.label, out / "uct_hand_types.png"),
        ]
    return results
