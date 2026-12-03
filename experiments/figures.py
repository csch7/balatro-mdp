"""Figures made automatically at the end of every saved run (main.py). `--no-plots` turns them off.

FIGURES maps each experiment to a function (results, conf, out_dir) -> list of saved figure
paths. To give a new experiment figures, write the plot in plotting.py and add a line here.
"""
from __future__ import annotations

from pathlib import Path

from game.config import config_from_dict


def comparison_figures(results, conf, out_dir):
    """full-game, baselines, search, ablation: win rate and score per method."""
    from .plotting import plot_comparison
    return [plot_comparison(results["rows"], out_dir / "win_rate_and_score.png")]


def regret_figures(results, conf, out_dir):
    from .plotting import plot_regret
    return [plot_regret(results["rows"], out_dir / "regret_vs_calls.png")]


def demo_figures(results, conf, out_dir):
    from .plotting import plot_method_regret
    return [plot_method_regret(results["methods"], out_dir / "demo_regret.png")]


def validation_figures(results, conf, out_dir):
    from .plotting import plot_validation
    return [plot_validation(results["small_roots"], out_dir / "exact_vs_simulated.png")]


def tiny_diagnostics_figures(results, conf, out_dir):
    from .plotting import plot_regret
    return [plot_regret(results["regret_rows"], out_dir / "regret_vs_calls.png")]


def uct_policy_figures(results, conf, out_dir):
    from .policy_plots import plot_hand_types, plot_situations, plot_walkthrough
    cfg = config_from_dict(conf["game"])
    shown = results["games"][conf["params"]["walkthrough_game"]]
    other = results["compare_to"]
    return [plot_walkthrough(shown, cfg, other, out_dir / "uct_walkthrough.png"),
            plot_situations(results["situations"], other, out_dir / "uct_situations.png"),
            plot_hand_types(results["hand_types"], other, out_dir / "uct_hand_types.png")]


FIGURES = {
    "demo": demo_figures,
    "regret-table": regret_figures,
    "full-game": comparison_figures,
    "baselines": comparison_figures,
    "search": comparison_figures,
    "validation": validation_figures,
    "tiny-diagnostics": tiny_diagnostics_figures,
    "ablation": comparison_figures,
    "uct-policy": uct_policy_figures,
}


def make_figures(experiment: str, results: dict, conf: dict, out_dir) -> list[str]:
    """Save `experiment`'s figures into out_dir. A plotting error is reported, not raised, so a
    finished run never loses its results to a figure."""
    try:
        paths = FIGURES[experiment](results, conf, Path(out_dir))
    except Exception as err:                       # noqa: BLE001
        print(f"\ncould not make figures for {experiment}: {type(err).__name__}: {err}")
        return []
    print(f"\nfigures: {', '.join(Path(p).name for p in paths)}")
    return paths
