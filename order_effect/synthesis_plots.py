"""Figures for the cross-run synthesis, drawn from its tables.

Color always means dataset (CVD-checked, fixed order) and each dataset also has its own marker.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .plots import GRID, INK, INK2, _short, plt  # shares the Agg backend and rcParams

DATASETS = ("sst2", "cola", "subj", "irony")
NAME = {"sst2": "SST-2", "cola": "CoLA", "subj": "SUBJ", "irony": "irony"}
COLOR = dict(zip(DATASETS, ("#257de0", "#f47230", "#00b894", "#c2397b")))
MARKER = dict(zip(DATASETS, ("o", "^", "s", "D")))
MODELS = ("Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "SmolLM2-1.7B")
THRESHOLD = 12 / 23


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def _main(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.dataset.isin(DATASETS)]


def fig_effects(t: dict, out: Path) -> None:
    """Reverse minus random disagreement per dataset and model, 4 shots."""
    c = _main(t["cells"])
    c = c[c.shots == 4]
    present = [d for d in DATASETS if (c.dataset == d).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(1.9 * len(present) + 1.2, 2.5), sharey=True, squeeze=False)
    models = [m for m in MODELS if (c.model.map(_short) == m).any()] or sorted(set(c.model.map(_short)))
    for ax, d in zip(axes[0], present):
        for r in c[c.dataset == d].itertuples():
            y = models.index(_short(r.model))
            ax.errorbar(r.disagreement_diff_pp, y, fmt=MARKER[d], color=COLOR[d], ms=6, mec="white", mew=0.6, capsize=2,
                        xerr=[[max(0, r.disagreement_diff_pp - r.disagreement_lo)],
                              [max(0, r.disagreement_hi - r.disagreement_diff_pp)]])
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_title(NAME[d])
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    axes[0][0].set_yticks(range(len(models)), models)
    axes[0][0].invert_yaxis()
    fig.supxlabel("reverse minus random pair, disagreement (pp); left of 0 favours reversal", fontsize=8.5, color=INK2)
    _save(fig, out, "s1_effects")


def fig_mechanism(t: dict, out: Path) -> None:
    """Odd share against the relative cut in disagreement, one point per cell."""
    c = _main(t["cells"]).dropna(subset=["relative_cut"])
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for d in DATASETS:
        s = c[c.dataset == d]
        if len(s):
            ax.scatter(100 * s.odd_share, 100 * s.relative_cut, marker=MARKER[d], color=COLOR[d], s=15 + 2 * s.shots,
                       edgecolor="white", linewidth=0.6, label=NAME[d], zorder=3)
    ax.axvline(100 * THRESHOLD, color=INK, linewidth=1, linestyle="--")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.annotate("12/23", (100 * THRESHOLD, 1), xycoords=("data", "axes fraction"), xytext=(3, -9),
                textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xlabel("odd share of order variance (%)")
    ax.set_ylabel("cut in disagreement,\nreverse vs random pair (%)")
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(fontsize=7.5)
    _save(fig, out, "s2_mechanism")


def fig_budget(t: dict, out: Path) -> None:
    """Disagreement against prompts per review, reverse pairs and random orders, 1.5B."""
    b = _main(t["budgets"])
    b = b[b.shots == 4]
    model = "Qwen/Qwen2.5-1.5B" if (b.model == "Qwen/Qwen2.5-1.5B").any() else b.model.iloc[0]
    b = b[b.model == model].groupby(["dataset", "design", "prompts"]).disagreement.mean().reset_index()
    present = [d for d in DATASETS if (b.dataset == d).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(1.9 * len(present) + 0.8, 2.4), squeeze=False)
    for ax, d in zip(axes[0], present):
        for design, ls, face in (("random orders", "--", "white"), ("reverse pairs", "-", COLOR[d])):
            s = b[(b.dataset == d) & (b.design == design)]
            ax.plot(s.prompts, 100 * s.disagreement, ls, marker=MARKER[d], color=COLOR[d], mfc=face, ms=5, lw=1.5)
        ax.set_title(NAME[d])
        ax.set_ylim(bottom=0)
        ax.set_xticks([2, 4, 6, 8, 12])
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    axes[0][0].set_ylabel("disagreement (%)")
    fig.supxlabel("prompts per review (solid, filled: reverse pairs; dashed, open: random orders)", fontsize=8.5,
                  color=INK2)
    _save(fig, out, "s3_budget")


def fig_pairings(t: dict, out: Path) -> None:
    """The 16 fixed pairings, each averaged over models, per dataset."""
    p = _main(t["pairings"])
    p = p[p.shots == 4].groupby(["dataset", "model", "pairing"]).dis_vs_random.mean()
    p = p.groupby(["dataset", "pairing"]).mean()
    table = 100 * p.unstack("dataset")
    table = table.loc[table.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for d in [d for d in DATASETS if d in table]:
        ax.plot(range(len(table)), table[d], MARKER[d], color=COLOR[d], ms=5, mec="white", mew=0.5, label=NAME[d])
    ax.hlines(table.mean(axis=1), np.arange(len(table)) - 0.35, np.arange(len(table)) + 0.35, color=INK, lw=1.5,
              label="mean")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(table)), [f"{n}\n(reversal)" if n == "4321" else n for n in table.index], fontsize=6.5)
    ax.set_xlabel("pairing: which original position fills slots 1 to 4 of the second prompt")
    ax.set_ylabel("disagreement vs\nrandom pair (pp)")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(fontsize=7, ncol=5, loc="upper left")
    _save(fig, out, "s4_pairings")


def fig_shots(t: dict, out: Path) -> None:
    """Order spread, odd share and both effects against the number of examples, 1.5B."""
    c = _main(t["cells"])
    c = c[c.model.str.endswith("Qwen2.5-1.5B")]
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.3))
    for ax, (col, scale, label) in zip(axes, (("dis_single", 100, "single-order disagreement (%)"),
                                              ("odd_share", 100, "odd share (%)"),
                                              ("disagreement_diff_pp", 1, "change in disagreement (pp)"),
                                              ("accuracy_diff_pp", 1, "change in accuracy (pp)"))):
        for d in DATASETS:
            s = c[c.dataset == d].sort_values("shots")
            if len(s):
                ax.plot(np.arange(3)[[(4, 8, 16).index(k) for k in s.shots]], scale * s[col], "-", marker=MARKER[d],
                        color=COLOR[d], ms=5, lw=1.5, label=NAME[d])
        ax.set_xticks(range(3), [4, 8, 16])
        ax.set_xlabel("examples")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    axes[1].axhline(100 * THRESHOLD, color=INK, linewidth=1, linestyle="--")
    for ax in axes[2:]:
        ax.axhline(0, color=INK2, linewidth=0.8)
    if len(c):
        axes[0].legend(fontsize=7)
    _save(fig, out, "s5_shots")


def make_synthesis_figures(tables: dict, out: Path) -> None:
    for fn in (fig_effects, fig_mechanism, fig_budget, fig_pairings, fig_shots):
        fn(tables, Path(out))
