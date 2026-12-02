"""Figures for the uct-policy experiment (experiments/uct_policy.py). Needs matplotlib.

Each function takes the plain records that experiment builds and saves one PNG.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from game.config import Config  # noqa: E402
from game.rules import HAND_NAMES  # noqa: E402

PLAY_COLOR = "#2a9d8f"      # cards played
DISCARD_COLOR = "#e76f51"   # cards discarded
OTHER_COLOR = "#8d99ae"     # everything else
RED_SUITS = "♥♦"


def _value_name(cfg: Config) -> str:
    return {"win": "est. win prob.", "score": "est. chips", "both": "est. value"}[cfg.reward_mode]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _what_uct_did(d: dict) -> str:
    """E.g. "UCT plays Full House" or "UCT discards 3 cards, keeping Two Pair"."""
    if d["action"] == "play":
        return f"UCT plays {d['hand_type']}"
    return f"UCT discards {_plural(len(d['cards']), 'card')}, keeping {d['hand_type'] or 'nothing'}"


def _draw_hand(ax, hand: list[str], chosen: list[str], color: str):
    """Draw the hand as a row of cards; the chosen cards are filled with `color`."""
    for i, card in enumerate(hand):
        picked = card in chosen
        ax.add_patch(FancyBboxPatch((i + 0.08, 0.1), 0.84, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=color if picked else "white", edgecolor="#333333", lw=1))
        text_color = "white" if picked else ("#c0392b" if card[-1] in RED_SUITS else "black")
        ax.text(i + 0.5, 0.5, card, ha="center", va="center", fontsize=10, color=text_color,
                fontweight="bold" if picked else "normal")
    ax.set_xlim(0, max(len(hand), 8)); ax.set_ylim(0, 1); ax.axis("off")


def _draw_candidates(ax, candidates: list[dict], cfg: Config):
    """Horizontal bars: how many search iterations UCT spent on each of its top actions."""
    labels = [f"{c['action']} {' '.join(c['cards'])}" for c in candidates][::-1]
    visits = [c["visits"] for c in candidates][::-1]
    colors = [OTHER_COLOR] * len(candidates)
    colors[-1] = PLAY_COLOR if candidates[0]["action"] == "play" else DISCARD_COLOR   # the chosen one
    bars = ax.barh(range(len(candidates)), visits, color=colors)
    ax.set_yticks(range(len(candidates)), labels, fontsize=7)
    for bar, c in zip(bars, candidates[::-1]):
        if c["value"] is not None:
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {c['value']:.2f}",
                    va="center", fontsize=7)
    ax.set_xlim(0, max(visits) * 1.25)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def plot_walkthrough(game: dict, cfg: Config, other_label: str, path) -> str:
    """One row per turn of one game. Left: the hand, with the cards UCT played (green) or
    discarded (orange). Right: UCT's most-searched actions, with visit counts and value estimates."""
    turns = game["decisions"]
    fig, axes = plt.subplots(len(turns), 2, figsize=(11, 1.55 * len(turns)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.25, 1]})
    for (hand_ax, search_ax), d in zip(axes, turns):
        color = PLAY_COLOR if d["action"] == "play" else DISCARD_COLOR
        _draw_hand(hand_ax, d["hand"], d["cards"], color)
        verdict = "" if d["agrees"] else f"  ({other_label}: {d['other']['action']} {' '.join(d['other']['cards'])})"
        hand_ax.set_title(f"Turn {d['turn']}: {_plural(d['hands_left'], 'hand')}, "
                          f"{_plural(d['discards_left'], 'discard')} left, score {d['score_before']} / {cfg.target}\n"
                          f"{_what_uct_did(d)}{verdict}",
                          fontsize=8, loc="left")
        _draw_candidates(search_ax, d["candidates"], cfg)
    axes[0][1].set_title(f"UCT's top actions: visits ({_value_name(cfg)} at bar end)", fontsize=8, loc="left")
    axes[-1][1].set_xlabel("search visits", fontsize=8)
    outcome = "won" if game["won"] else "lost"
    fig.suptitle(f"One game played by UCT ({outcome}, {game['points']} chips vs target {cfg.target})",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return str(path)


def plot_situations(rows: list[dict], other_label: str, path) -> str:
    """For each (hands left, discards left), the share of UCT's decisions that are discards and
    the share that differ from `other_label`, with the number of decisions above each pair."""
    labels = [f"{r['hands_left']}H {r['discards_left']}D" for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(rows)), 3.6))
    ax.bar([i - 0.2 for i in x], [r["discard_rate"] for r in rows], width=0.4, color=DISCARD_COLOR,
           label="UCT discards")
    ax.bar([i + 0.2 for i in x], [r["disagree_rate"] for r in rows], width=0.4, color=OTHER_COLOR,
           label=f"UCT differs from {other_label} (same state)")
    for i, r in zip(x, rows):
        ax.text(i, 1.02, f"n={r['decisions']}", ha="center", fontsize=7, color="#555555")
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_xlabel("situation: hands (H) and discards (D) left, start of round on the left")
    ax.set_ylabel("share of decisions"); ax.set_ylim(0, 1.1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=200)
    plt.close(fig)
    return str(path)


def plot_hand_types(counts: dict, other_label: str, path) -> str:
    """Left: share of plays by hand type, UCT vs `other_label`. Right: the hand UCT keeps when it
    discards (what it is building toward)."""
    names = list(HAND_NAMES)

    def shares(counter: dict, keys) -> list[float]:
        total = sum(counter.values()) or 1
        return [counter.get(k, 0) / total for k in keys]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    y = range(len(names))
    left.barh([i + 0.2 for i in y], shares(counts["uct_plays"], names), height=0.4, color=PLAY_COLOR, label="UCT")
    left.barh([i - 0.2 for i in y], shares(counts["other_plays"], names), height=0.4, color=OTHER_COLOR,
              label=other_label)
    left.set_yticks(list(y), names, fontsize=8); left.set_xlabel("share of plays")
    left.set_title("Hands played (each method in its own games)", fontsize=9, loc="left"); left.legend(fontsize=8, frameon=False)

    kept = counts["uct_keeps_when_discarding"]
    kept_names = [n for n in names if n in kept] + (["nothing"] if "nothing" in kept else [])
    right.barh(range(len(kept_names)), shares(kept, kept_names), color=DISCARD_COLOR)
    right.set_yticks(range(len(kept_names)), kept_names, fontsize=8); right.set_xlabel("share of discards")
    right.set_title(f"What UCT keeps when it discards ({sum(kept.values())} discards)", fontsize=9, loc="left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=200)
    plt.close(fig)
    return str(path)
