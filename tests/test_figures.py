"""Every experiment has figures, and the comparison figure works on compare_policies rows."""
from experiments import EXPERIMENTS
from experiments.compare import compare_policies
from experiments.figures import FIGURES, make_figures
from game import deck_config


def test_every_experiment_has_figures():
    assert set(FIGURES) == set(EXPERIMENTS)


def test_comparison_figure_at_two_targets(tmp_path):
    rows = []
    for target in (300, 450):
        rows += compare_policies(deck_config("standard", target=target), ["greedy", "heuristic"], episodes=3, seed=0)
    paths = make_figures("baselines", {"rows": rows}, {}, tmp_path)
    assert len(paths) == 1 and (tmp_path / "win_rate_and_score.png").stat().st_size > 0
