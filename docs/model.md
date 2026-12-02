# Model and methods

## The MDP

- **State** `(hand, deck, hands_left, discards_left, score)`. The deck is the unordered set of undrawn cards, so the state is Markov: draws are uniform from that set.
- **Actions** choose 1 to 5 cards from the hand to play or to discard. An 8-card hand gives 218 subsets x 2 = 436 actions.
- **Transitions** remove the chosen cards and refill the hand with a uniform draw. Each k-card draw from an m-card deck has probability 1 / C(m, k). `BalatroMDP.step` samples a draw (the generative model) and `BalatroMDP.transitions` enumerates all of them (small decks only).
- **Rewards.** A play scores (base chips + chips of scoring cards) x mult with level-1 values. See [Rewards](#rewards) for what each `reward_mode` turns that into.
- **Suit symmetry.** `BalatroMDP.canonical` maps a state to the smallest key over all suit relabelings, so states that differ only by suit share a value and a UCT node.

Simplifications compared with real Balatro: one blind of Ante 1, no jokers, tarot/planet cards, money, shop or hand levels.

## Rewards

`reward_mode` in the `game` section (or `--reward` on the command line) sets the objective for every method,
the exact solver included:

| Mode | Reward | Round ends | V(s) means | State score |
|---|---|---|---|---|
| `win` (default) | 1 when the score first reaches the target | at the target, or when hands run out | probability of beating the blind | capped at target |
| `score` | the chips of each play | when hands run out | expected total chips | not tracked (always 0) |
| `both` | 1 on reaching the target + `score_weight` x chips | when hands run out | P(win) + score_weight x E[chips] | capped at target |

- `score` and `both` keep playing after the target so that extra chips count. Real Balatro ends the round at
  the blind, so their scores are "how far past the blind could you get", not a Balatro round.
- `both` is close to lexicographic: with `score_weight` 1e-6 (the default), a round's chips (a few thousand at
  most) are worth under 0.005 of win probability, so a method gives up at most about half a percentage point of
  win chance for chips, and in practice uses chips to break ties. Lower `score_weight` for a stricter order.
- State space. `score` mode drops the score from the state and `both` caps it at the target, as `win` does, so
  neither makes the exact solver's state space larger. Both lose `win`'s early stop at the target, so an exact
  solve does more work, up to the `tree_size` bound (which never counted that stop).
- UCT divides rewards by `cfg.reward_scale` (1, or the target in `score` mode) so UCB1's exploration constant
  keeps its meaning; set `scale` in a UCT spec to override it.
- Every comparison reports win rate and mean score (chips scored, `score_se` its standard error) whatever the
  mode; per-game `won`, `points` and `reward` are in `results.json`. In `win` mode the score is the chips at the
  point the round ended, so it stops near the target.

## Decks

Decks are YAML files in `configs/decks/`:

| Deck | Cards | Hand | Hands / discards | Exact solve |
|---|---|---|---|---|
| `standard` | 52 | 8 | 4 / 3 | no (about 10^46 evaluations) |
| `red`, `blue`, `black` | 52 | 8 | 4 / 4, 5 / 3, 3 / 3 | no |
| `painted` | 52 | 10 | 4 / 3 | no |
| `abandoned` | 40 (no J, Q, K) | 8 | 4 / 3 | no (about 6 x 10^39) |
| `medium` | 21 (8 to A, 3 suits) | 5 | 3 / 2 | no (about 3.6 x 10^16) |
| `small` | 14 (8 to A, 2 suits) | 5 | 2 / 1 | yes, about 10 to 20 s per root |
| `tiny` | 12 (9 to A, 2 suits) | 5 | 2 / 1 | yes, a few seconds |

`solvers/exact.py: tree_size` gives these bounds, and `ExactSolver.solve` raises `TooBig` above 5 x 10^8.
An experiment's `game` section picks a deck and sets the blind, for example
`{deck: abandoned, reward_mode: win, target: 450}`.

## Methods

Every method implements `act(state, rng)` (`policies/base.py`) and is built from a config entry by
`planners/registry.py`.

- **Exact backward induction** (`solvers/exact.py`): V(s) = max_a [ r(s,a) + E V(s') ], memoized on the canonical key. Plays that end the episode skip draw enumeration, and the hands_left = 1, discards_left = 0 case has a closed form. `ReferenceSolver` is a shortcut-free second implementation used for cross-checking.
- **Sparse sampling** (`type: sparse`, Kearns, Mansour & Ng 2002): every action at every node, C sampled next states, depth H, optional rollout `leaf` policy. Cost is about (|A| C)^H simulator calls, independent of |S|.
- **UCT** (`type: uct`, Kocsis & Szepesvari 2006): UCB1 selection W_a/N_a + c sqrt(ln N / N_a), progressive widening over the first 1 + floor(widen_c N^widen_alpha) actions of an action ordering (`ordered` or `shuffled`), a `rollout` policy for new leaves (null = 0), and a transposition table keyed by the canonical state (`key: plain` turns that off). The move played is the most visited root action.
- **Flat Monte Carlo** (`type: flat_mc`): the top m ranked actions, n rollouts each, best mean wins.
- **Baselines** (`policies/baselines.py`): greedy play (`type: greedy`, best 5-card hand, never discard; `tie_break: smallest` for the bad variant), the discard heuristic (`type: heuristic`, discard non-scoring cards while the best hand is in `discard_on`), and uniform random play.

## Games and randomness

Win-rate experiments play real games (`game/episode.py`): the deck is shuffled once from the game's seed and dealt from the top. The planner has its own random generator for simulations, so its search cannot change the cards. All methods in an experiment play the same seeds, so they face the same card order, and differences between methods are paired.

## Experiments

| `main.py` name (config in `configs/`) | Module | What it measures |
|---|---|---|
| `regret-table` | `experiments/regret.py` | regret V*(s) - Q*(s, a) on the `small` deck vs simulator calls (Table 2, regret plot) |
| `full-game` | `experiments/full_game.py` | win rates of the listed methods on one deck and target (default greedy vs UCT, Big Blind) |
| `baselines` | `experiments/full_game.py` | no-search policies at targets 300, 450, 600 |
| `search` | `experiments/full_game.py` | UCT and flat MC vs the discard heuristic, paired on identical seeds |
| `validation` | `experiments/validation.py` | ExactSolver vs ReferenceSolver; simulated optimal play vs V* |
| `tiny-diagnostics` | `experiments/validation.py` | sparse-sampling ties at C = 1, UCT bias on shallow variants |
| `ablation` | `experiments/ablation.py` | UCT with one setting changed at a time |
| `uct-policy` | `experiments/uct_policy.py` | what UCT does: a turn-by-turn walkthrough of one game, when it discards and differs from greedy, and which hands it plays and keeps (figures) |
| `demo` | `experiments/demo.py` | tree sizes, one exact solve, regret of a few methods on that hand |
