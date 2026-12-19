"""Publication figures, drawn only from the CSV tables (so replay can redraw them).

Colors: the first three slots of a CVD-validated categorical palette (blue,
orange, aqua) plus distinct markers, so identity never relies on color alone.
Diverging heatmaps use blue <-> red around a neutral gray midpoint, with a
symmetric scale. Accuracy dot plots do not start at zero (no bars are used).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "^", "s"]
CLASSES = ("negative", "positive")  # display names of class 0 and class 1
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#ec4647", "#efefef", "#257de0"])
METHOD_LABEL = {"single": "single order", "calibrated": "calibrated", "random_pair": "random pair",
                "reverse_pair": "reverse pair", "nonreverse_pair": "non-reverse pair",
                "random_four": "random four", "full_ensemble": "full ensemble"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "figure.constrained_layout.use": True})


def _short(model: str) -> str:
    return model.split("/")[-1]


def _finish(fig, out: Path, name: str, scope: str, dpi: int) -> None:
    title = fig._suptitle.get_text() if fig._suptitle else ""
    not_final = scope.startswith(("SYNTHETIC", "DEVELOPMENTAL"))
    fig.suptitle(f"[{scope}] {title}" if not_final else title, color=INK, fontsize=10)
    if scope.startswith("SYNTHETIC"):
        fig.text(0.5, 0.5, "SYNTHETIC", fontsize=60, color="#d0d0d0", alpha=0.35, ha="center", va="center",
                 rotation=25, zorder=0)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=max(dpi, 200))
    plt.close(fig)


def fig_orders(t: Path, out: Path, scope: str, dpi: int, classes=CLASSES) -> None:
    """Accuracy of all 24 orders per demonstration set, by model."""
    df = pd.read_csv(t / "per_order.csv")
    models = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, len(models), figsize=(max(5.5, 3.4 * len(models) + 0.6), 3.2), sharey=True,
                             squeeze=False)
    rng = np.random.default_rng(0)
    for ax, model in zip(axes[0], models):
        d = df[df.model == model]
        seeds = list(dict.fromkeys(d.demo_seed))
        for x, seed in enumerate(seeds):
            s = d[d.demo_seed == seed]
            for cls, name in ((0, f"last demo {classes[0]}"), (1, f"last demo {classes[1]}")):
                v = 100 * s[s.last_class == cls].accuracy.to_numpy()
                ax.scatter(x + (cls - 0.5) * 0.3 + rng.uniform(-0.08, 0.08, v.size), v, s=22,
                           marker=MARKERS[cls], color=SERIES[cls], edgecolor="white", linewidth=0.6,
                           label=name if x == 0 else None, zorder=3)
            ax.hlines(100 * s.accuracy.mean(), x - 0.35, x + 0.35, color=INK, linewidth=1.5, zorder=4,
                      label="set mean" if x == 0 else None)
        ax.set_xticks(range(len(seeds)), [f"set {s}" for s in seeds])
        ax.set_title(_short(model))
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    axes[0][0].set_ylabel("single-order accuracy (%)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=7.5)
    fig.suptitle("Accuracy of each of the 24 demonstration orders")
    _finish(fig, out, "01_orders", scope, dpi)


def fig_position(t: Path, out: Path, scope: str, dpi: int, classes=CLASSES) -> None:
    """Heatmap: mean P(positive) shift when a positive demo occupies each position."""
    df = pd.read_csv(t / "position.csv", dtype={"demo_seed": str})
    df = df[df.demo_seed == "mean"]
    models = list(dict.fromkeys(df.model))
    rows = ["negative", "positive", "all"]
    lim = max(1.0, float(np.abs(df.effect_pp).max()))
    fig, axes = plt.subplots(1, len(models), figsize=(max(6.0, 3.6 * len(models) + 2.0), 2.8), squeeze=False)
    for ax, model in zip(axes[0], models):
        d = df[df.model == model].pivot(index="true_class", columns="position", values="effect_pp").loc[rows]
        im = ax.imshow(d.to_numpy(), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax.text(j, i, f"{d.iat[i, j]:+.1f}", ha="center", va="center", color=INK, fontsize=8)
        ax.set_xticks(range(4), ["1", "2", "3", "4 (last)"])
        ax.set_yticks(range(3), [f"{c} items" for c in (*classes, "all")])
        ax.set_xlabel("demonstration position")
        ax.set_title(_short(model))
        ax.spines[:].set_visible(False)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9)
    cbar.set_label(f"{classes[1]} minus {classes[0]} demo\nat position (pp of mean P)", color=INK2)
    fig.suptitle("Position effects (association, averaged over sets)")
    _finish(fig, out, "02_position", scope, dpi)


def fig_cost(t: Path, out: Path, scope: str, dpi: int, classes=CLASSES) -> None:
    """Accuracy and disagreement per method, methods ordered by deployment cost (two panels)."""
    df = pd.read_csv(t / "summary.csv")
    order = ["single", "calibrated", "random_pair", "reverse_pair", "random_four", "full_ensemble"]
    models = list(dict.fromkeys(df.model))
    cost = df.drop_duplicates("method").set_index("method").cost
    ticks = [f"{METHOD_LABEL[m]}\n({cost[m]}{'+bias' if m == 'calibrated' else ''} eval.)" for m in order]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3))
    for k, model in enumerate(models):
        d = df[df.model == model].set_index("method").loc[order]
        x = np.arange(len(order)) + 0.15 * (k - (len(models) - 1) / 2)
        axes[0].errorbar(x, 100 * d.accuracy, yerr=100 * d.accuracy_sd_within_sets, fmt=MARKERS[k], color=SERIES[k],
                         ms=6, mec="white", mew=0.6, capsize=2, elinewidth=1, label=_short(model), zorder=3)
        axes[1].plot(x, 100 * d.disagreement, MARKERS[k], color=SERIES[k], ms=6, mec="white", mew=0.6,
                     label=_short(model), zorder=3)
    for ax, label in ((axes[0], "accuracy (%)\nbars = SD over candidates within set"),
                      (axes[1], "disagreement between two draws (%)")):
        ax.set_xticks(range(len(order)), ticks, fontsize=6.5, rotation=35, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    axes[1].set_ylim(bottom=0)
    if len(models) > 1:
        axes[0].legend(fontsize=7.5)
    fig.suptitle("Methods ordered by prompt evaluations per review")
    _finish(fig, out, "03_cost", scope, dpi)


def fig_stability(t: Path, out: Path, scope: str, dpi: int, classes=CLASSES) -> None:
    """Paired differences with 95% bootstrap intervals."""
    df = pd.read_csv(t / "paired_effects.csv")
    models = list(dict.fromkeys(df.model))
    comps = list(dict.fromkeys(df.comparison))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.42 * len(comps) + 1.4), sharey=True)
    for ax, metric, note in ((axes[0], "disagreement", "negative = fewer disagreements"),
                             (axes[1], "accuracy", "positive = more accurate")):
        for k, model in enumerate(models):
            d = df[(df.model == model) & (df.metric == metric)].set_index("comparison").loc[comps]
            y = np.arange(len(comps)) + 0.18 * (k - (len(models) - 1) / 2)
            ax.errorbar(d.estimate, y, xerr=[d.estimate - d.lower, d.upper - d.estimate], fmt=MARKERS[k],
                        color=SERIES[k], ms=5, mec="white", mew=0.6, capsize=2, label=_short(model), zorder=3)
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlabel(f"{metric} difference (pp)\n{note}")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    labels = [c.replace("_", " ").replace(" - ", " − ") + ("  ★" if df[df.comparison == c].primary.any() else "")
              for c in comps]
    axes[0].set_yticks(range(len(comps)), labels)
    axes[0].invert_yaxis()
    if len(models) > 1:
        axes[1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Paired differences, 95% stratified bootstrap over reviews (★ primary)")
    _finish(fig, out, "04_stability", scope, dpi)


def fig_examples(t: Path, out: Path, scope: str, dpi: int, classes=CLASSES) -> None:
    """All 24 order probabilities for the predefined example reviews (primary model)."""
    df = pd.read_csv(t / "example_probs.csv") if (t / "example_probs.csv").stat().st_size > 1 else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(7.0, 0.45 * max(1, df.query_id.nunique() if len(df) else 1) + 1.4))
    if df.empty:
        ax.text(0.5, 0.5, "no reviews met the predefined selection rules", ha="center", va="center", color=INK2)
        ax.set_axis_off()
    else:
        df = df[df.model == df.model.iloc[0]]
        reviews = list(dict.fromkeys(df.query_id))
        for i, q in enumerate(reviews):
            d = df[df.query_id == q]
            for cls, name in ((0, f"order ending {classes[0]}"), (1, f"order ending {classes[1]}")):
                v = d[d.last_class == cls].p
                ax.scatter(v, np.full(v.size, i) + (cls - 0.5) * 0.25, marker=MARKERS[cls], color=SERIES[cls], s=18,
                           edgecolor="white", linewidth=0.5, label=name if i == 0 else None, zorder=3)
            ax.scatter(d.p.mean(), i, marker="D", color=INK, s=26, label="full ensemble" if i == 0 else None,
                       zorder=4)
        ax.axvline(0.5, color=INK2, linewidth=0.8, linestyle="--")
        first = df.drop_duplicates("query_id").set_index("query_id").loc[reviews]
        ax.set_yticks(range(len(reviews)), [f"{q} (y={classes[int(r.true_label)]}) {r.category.replace('_', ' ')}"
                                            for q, r in first.iterrows()], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"P({classes[1]}) for each of the 24 orders")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        ax.set_title(f"{_short(df.model.iloc[0])}, demo set {df.demo_seed.iloc[0]}", color=INK)
    fig.suptitle("Probability variation across orders for selected reviews")
    _finish(fig, out, "05_examples", scope, dpi)


FIGURES = {"01_orders": fig_orders, "02_position": fig_position, "03_cost": fig_cost,
           "04_stability": fig_stability, "05_examples": fig_examples}


def make_all(tables: Path, out: Path, scope: str, dpi: int, classes=CLASSES) -> list[Path]:
    """Draw every figure as PDF and PNG; returns the PNG paths."""
    for fn in FIGURES.values():
        fn(Path(tables), Path(out), scope, dpi, classes)
    return [Path(out) / f"{name}.png" for name in FIGURES]
