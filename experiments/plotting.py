"""Figures for experiment results (needs matplotlib). Each function takes the rows an experiment
returns, saves one PNG and returns its path. experiments/figures.py says which experiment uses which."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return str(path)


def plot_regret(rows, path) -> str:
    """Regret vs simulator calls (log x) for UCT, sparse sampling and the zero-call baselines."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    uct = [(r["calls_per_decision"], r["regret"]) for r in rows if r["type"] == "uct"]
    sp = [(r["calls_per_decision"], r["regret"]) for r in rows if r["type"] == "sparse"]
    if uct:
        ax.plot(*zip(*uct), "o-", label="UCT")
    if sp:
        ax.plot(*zip(*sp), "s--", label="Sparse sampling (various H, C)")
    styles = iter([":", "-.", "--", (0, (1, 3))])
    for r in rows:
        if r["type"] not in ("uct", "sparse", "flat_mc"):
            ax.axhline(r["regret"], color="gray", ls=next(styles, "--"), lw=1)
            ax.text(ax.get_xlim()[0] * 1.1 if uct or sp else 1, r["regret"] + 0.005, r["method"],
                    fontsize=8, color="gray", ha="left")
    ax.set_xscale("log"); ax.set_xlabel("simulator calls per decision"); ax.set_ylabel("regret vs exact V*")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_comparison(rows, path) -> str:
    """Win rate and mean score of each method, with +/- 1 standard error. Rows at several targets
    (baselines, search) get one bar per target."""
    methods = list(dict.fromkeys(r["method"] for r in rows))      # in the order they ran
    targets = list(dict.fromkeys(r["target"] for r in rows))
    height = 0.8 / len(targets)
    fig, (win_ax, score_ax) = plt.subplots(1, 2, figsize=(11, 0.45 * len(methods) * len(targets) + 1.6),
                                           sharey=True)
    for k, target in enumerate(targets):
        by_method = {r["method"]: r for r in rows if r["target"] == target}
        y = [methods.index(m) + (k - (len(targets) - 1) / 2) * height for m in by_method]
        label = f"target {target}"
        win_ax.barh(y, [r["win_rate"] for r in by_method.values()], height,
                    xerr=[r["se"] for r in by_method.values()], label=label)
        score_ax.barh(y, [r["mean_score"] for r in by_method.values()], height,
                      xerr=[r["score_se"] for r in by_method.values()], label=label)
        score_ax.axvline(target, color="gray", lw=0.8, ls="--")
    win_ax.set_yticks(range(len(methods)), methods, fontsize=8)
    win_ax.invert_yaxis()
    win_ax.set_xlim(0, 1.05); win_ax.set_xlabel("win rate (+/- 1 s.e.)")
    score_ax.set_xlabel("mean chips scored (+/- 1 s.e.; dashed: target)")
    episodes = sorted({r["episodes"] for r in rows})
    fig.suptitle(f"{rows[0]['reward_mode']!r} objective, {'/'.join(map(str, episodes))} games per method",
                 fontsize=9, x=0.01, ha="left")
    if len(targets) > 1:
        win_ax.legend(fontsize=8, frameon=False, ncol=len(targets), loc="lower right", bbox_to_anchor=(1, 1))
    for ax in (win_ax, score_ax):
        ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_method_regret(rows, path) -> str:
    """Mean regret of each method on one root (the demo)."""
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(rows) + 1.2))
    ax.barh([r["method"] for r in rows], [r["regret"] for r in rows], color="#8d99ae")
    ax.invert_yaxis()
    ax.set_xlabel("regret V*(s0) - Q*(s0, chosen action)")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_validation(rows, path) -> str:
    """Exact V* of each root next to the simulated return of the optimal policy (+/- 2 s.e.)."""
    fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(rows) + 2), 3.4))
    x = range(len(rows))
    ax.plot(x, [r["v_star"] for r in rows], "o", color="black", label="exact V*")
    ax.errorbar([i + 0.15 for i in x], [r["simulated"] for r in rows], yerr=[2 * r["se"] for r in rows],
                fmt="s", color="#2a9d8f", capsize=3, label="optimal policy, simulated (+/- 2 s.e.)")
    ax.set_xticks(list(x), [f"root {i}" for i in x], fontsize=8)
    ax.set_ylabel("value")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)
