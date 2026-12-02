"""Real games. The deck is shuffled once and cards come off the top, as in Balatro.

Two policies run with the same seed therefore face the same card order (common random numbers),
whatever they do. The policy gets its own random generator, so search never changes the cards.
"""
from __future__ import annotations

import random
from typing import NamedTuple

from .mdp import BalatroMDP, State
from .rules import score_hand


def episode_rngs(seed) -> tuple[random.Random, random.Random]:
    """Independent (deck, policy) generators for one episode; `seed` may be an int or a str."""
    return random.Random(f"deck:{seed}"), random.Random(f"policy:{seed}")


class Episode:
    def __init__(self, mdp: BalatroMDP, deck_rng: random.Random):
        cfg = mdp.cfg
        order = list(cfg.full_deck())
        deck_rng.shuffle(order)
        h = cfg.hand_size
        self.mdp, self._order, self._pos = mdp, order, h
        self.state = State(tuple(sorted(order[:h])), tuple(sorted(order[h:])), cfg.hands, cfg.discards, 0)
        self.total = 0.0      # return under cfg.reward_mode
        self.points = 0       # chips scored, uncapped

    @property
    def done(self) -> bool:
        return self.mdp.is_terminal(self.state)

    def step(self, a):
        if a[0] == "play":
            self.points += score_hand([self.state.hand[i] for i in a[1]], self.mdp.cfg.hand_table)
        k = self.mdp.draw_count(self.state, a)
        drawn = self._order[self._pos:self._pos + k]
        self._pos += k
        self.state, r, done = self.mdp.apply_draw(self.state, a, drawn)
        self.total += r
        return self.state, r, done


class Outcome(NamedTuple):
    reward: float    # the return being maximized (cfg.reward_mode)
    won: bool        # reached the target
    points: int      # chips scored in the round (in "win" mode play stops at the target)


def run_episode(mdp: BalatroMDP, policy, seed) -> Outcome:
    """Play one game with `policy`."""
    deck_rng, policy_rng = episode_rngs(seed)
    ep = Episode(mdp, deck_rng)
    while not ep.done:
        ep.step(policy.act(ep.state, policy_rng))
    return Outcome(ep.total, ep.points >= mdp.cfg.target, ep.points)
