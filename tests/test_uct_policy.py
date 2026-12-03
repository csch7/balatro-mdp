"""The uct-policy experiment: recorded decisions and its figures."""
from game import BalatroMDP, deck_config, run_episode
from experiments.uct_policy import by_situation, hand_type_counts, play_other, record_game, run_uct_policy
from experiments.figures import make_figures
from planners import build_policy


def test_recorded_game_matches_a_normal_game():
    mdp = BalatroMDP(deck_config("standard", target=450))
    uct = build_policy({"type": "uct", "iters": 30}, mdp)
    greedy = build_policy("greedy", mdp)
    game = record_game(mdp, uct, greedy, "0:0", top_k=3)
    assert game["points"] == run_episode(mdp, uct, "0:0").points   # same game as run_episode plays
    for d in game["decisions"]:
        assert d["action"] in ("play", "discard") and len(d["candidates"]) <= 3
        assert d["candidates"][0]["cards"] == d["cards"]            # chosen = most visited
    rows = by_situation([game])
    assert sum(r["decisions"] for r in rows) == len(game["decisions"])
    counts = hand_type_counts([game], [play_other(mdp, greedy, "0:0")])
    assert sum(counts["uct_plays"].values()) == sum(d["action"] == "play" for d in game["decisions"])


def test_experiment_saves_figures(tmp_path):
    conf = {"game": {"deck": "standard", "target": 300},
            "params": {"games": 2, "seed": 0, "top_k": 3, "walkthrough_game": 1},
            "uct": {"type": "uct", "iters": 20}, "compare_to": "greedy"}
    results = run_uct_policy(conf, tmp_path)
    assert len(results["games"]) == 2
    paths = make_figures("uct-policy", results, conf, tmp_path)
    assert len(paths) == 3 and all((tmp_path / p.split("/")[-1]).stat().st_size > 0 for p in paths)
