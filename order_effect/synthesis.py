"""Cross-run analysis of every finished run, from replay bundles only (CPU).

A *cell* is one dataset x model x shot count; it pools all demonstration sets
found in the bundles. See EXPERIMENTS.md for the questions (E1-E4, A1-A6).

Order variance. For one review, let z be the 24 log odds and r the index of
the reversed order. z splits into even = (z + z[r]) / 2 and odd = (z - z[r]) / 2,
which are orthogonal, so var(z) = var(even) + mean(odd^2). A reverse pair's mean
has variance var(even). The mean of two distinct random orders has variance
var(z) * 11/23. Reversal therefore wins exactly when odd / var(z) > 12/23, which
is also the share that structureless (iid) order noise would give.
"""
from __future__ import annotations

import json
import tempfile
from itertools import combinations, permutations
from math import comb, erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import _latex_escape
from .export import load_bundle, safe_extract, write_sums
from .methods import ALL_PAIRS, REVERSE_PAIRS, calibrate, candidate_probabilities, stable_sigmoid
from .metrics import method_stats
from .prompts import LETTER_CLASS, LETTERS, ORDERS, pattern

THRESHOLD = 12 / 23
_INDEX = {o: i for i, o in enumerate(ORDERS)}
REVERSE_INDEX = np.array([_INDEX[o[::-1]] for o in ORDERS])
PAIR = np.array(ALL_PAIRS)
REV = np.array(REVERSE_PAIRS)
BUDGETS = (2, 4, 6, 8, 12)
SUBSET_SAMPLES = 2000


def _projection(columns: np.ndarray) -> np.ndarray:
    """Projection onto the span of ``columns`` after removing the constant."""
    X = columns - columns.mean(axis=0)
    return X @ np.linalg.pinv(X)


_PATTERNS = sorted({pattern(o) for o in ORDERS})
H_PATTERN = _projection(np.array([[pattern(o) == p for p in _PATTERNS] for o in ORDERS], float))
H_ADDITIVE = _projection(np.array([[o[k] == c for k in range(4) for c in LETTERS] for o in ORDERS], float))
# Share of variance iid noise gives each component: its dimension / 23.
NULL_SHARES = {"odd": 12 / 23, "pattern": 5 / 23, "additive": 9 / 23}


def position_pairings() -> dict[str, np.ndarray]:
    """All 16 ways to pair each order with a fixed rearrangement of its positions.

    The name lists which original position fills slots 1-4; "4321" is reversal.
    A rearrangement and its inverse give the same pairs, so only one is kept.
    Together the 16 classes contain each of the 276 pairs exactly once.
    """
    out: dict[str, np.ndarray] = {}
    seen = set()
    for tau in permutations(range(4)):
        if tau == (0, 1, 2, 3):
            continue
        pairs = frozenset(tuple(sorted((i, _INDEX["".join(o[k] for k in tau)]))) for i, o in enumerate(ORDERS))
        if pairs not in seen:
            seen.add(pairs)
            out["".join(str(k + 1) for k in tau)] = np.array(sorted(pairs))
    return out


def variance_parts(Z: np.ndarray) -> dict[str, np.ndarray]:
    """Per-review order variance of the log odds and its components, each [N]."""
    D = Z - Z.mean(axis=0)
    return {"total": (D ** 2).mean(axis=0), "odd": (((Z - Z[REVERSE_INDEX]) / 2) ** 2).mean(axis=0),
            "pattern": ((H_PATTERN @ D) ** 2).mean(axis=0), "additive": ((H_ADDITIVE @ D) ** 2).mean(axis=0)}


def _phi(x: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (1 + erf(v / sqrt(2))) for v in np.ravel(x)]).reshape(np.shape(x))


def predicted_disagreement(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """2q(1-q) with q = Phi(mean / sd): what the margin and the spread alone imply."""
    q = _phi(mean / np.sqrt(np.maximum(var, 1e-12)))
    return 2 * q * (1 - q)


def budget_subsets(k: int, paired: bool, rng: np.random.Generator) -> np.ndarray:
    """[C, k] order subsets of size k: all of them if few, else a fixed-seed sample."""
    n, size = (12, k // 2) if paired else (24, k)
    if comb(n, size) <= 11_000:
        rows = np.array(list(combinations(range(n), size)))
    else:
        rows = np.array([rng.choice(n, size, replace=False) for _ in range(SUBSET_SAMPLES)])
    return REV[rows].reshape(len(rows), k) if paired else rows


def load_runs(root: Path) -> list[dict]:
    """Unique score groups from every final analysis under ``root``."""
    groups: dict[str, dict] = {}
    for bundle in sorted(Path(root).glob("analysis/*/replay.zip")):
        with tempfile.TemporaryDirectory() as tmp:
            safe_extract(bundle, Path(tmp))
            loaded, config, manifest = load_bundle(Path(tmp))
        scope = config["scope"]
        if scope["synthetic"] or not scope["final"]:
            continue
        for g in loaded:
            groups[g["fingerprint"]] = {**g, "dataset": scope.get("tag", "sst2"), "shots": scope.get("shots", 4),
                                        "labels": manifest["labels"]}
    if not groups:
        raise FileNotFoundError(f"no final replay bundles under {root}/analysis")
    return sorted(groups.values(), key=lambda g: (g["dataset"], g["shots"], g["model"], g["demo_seed"]))


def cells(groups: list[dict]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for g in groups:
        out.setdefault((g["dataset"], g["shots"], g["model"]), []).append(g)
    for key, gs in out.items():
        if any(list(g["query_ids"]) != list(gs[0]["query_ids"]) for g in gs):
            raise ValueError(f"{key}: demonstration sets must score the same reviews")
    return out


def analyze_group(g: dict) -> dict:
    """Everything computed for one model x dataset x shots x demonstration set."""
    Z, b, y = np.asarray(g["Z"], float), np.asarray(g["b"], float), np.asarray(g["y"])
    P, Pc = stable_sigmoid(Z), calibrate(Z, b)
    base = {"dataset": g["dataset"], "shots": g["shots"], "model": g["model"], "demo_seed": g["demo_seed"]}

    def stats(source, rows):
        return method_stats([candidate_probabilities(source, rows)], y)

    single = method_stats([P], y)
    rand, rev = stats(P, PAIR), stats(P, REV)
    parts = variance_parts(Z)
    mean = Z.mean(axis=0)
    even = np.maximum(parts["total"] - parts["odd"], 0)
    predicted = {"single": predicted_disagreement(mean, parts["total"]),
                 "random_pair": predicted_disagreement(mean, parts["total"] * 11 / 23),
                 "reverse_pair": predicted_disagreement(mean, even)}
    last = np.array([LETTER_CLASS[o[-1]] for o in ORDERS]) == 1
    first = np.array([LETTER_CLASS[o[0]] for o in ORDERS]) == 1
    row = {**base, "accuracy_single": single.review_accuracy.mean(),
           "accuracy_full": ((P.mean(axis=0) > 0.5) == (y == 1)).mean(),
           "accuracy_random": rand.review_accuracy.mean(), "accuracy_reverse": rev.review_accuracy.mean(),
           "accuracy_range": np.ptp(single.candidate_accuracy),
           "predicted_positive": single.q.mean(),
           "dis_single": single.disagreement.mean(), "dis_random": rand.disagreement.mean(),
           "dis_reverse": rev.disagreement.mean(), "order_sd_log_odds": np.sqrt(parts["total"].mean()),
           **{f"{k}_share": parts[k].sum() / parts["total"].sum() for k in NULL_SHARES},
           "median_abs_margin": float(np.median(np.abs(mean))),
           "first_effect_log_odds": (Z[first].mean(0) - Z[~first].mean(0)).mean(),
           "last_effect_log_odds": (Z[last].mean(0) - Z[~last].mean(0)).mean(),
           **{f"predicted_dis_{k}": v.mean() for k, v in predicted.items()}}
    pairings = []
    for name, rows in position_pairings().items():
        s = stats(P, rows)
        pairings.append({**base, "pairing": name, "reversal": name == "4321", "pairs": len(rows),
                         "disagreement": s.disagreement.mean(), "accuracy": s.review_accuracy.mean(),
                         "dis_vs_random": s.disagreement.mean() - rand.disagreement.mean()})
    budgets = []
    rng = np.random.default_rng(31415)
    for k in BUDGETS:
        for paired in (False, True):
            s = stats(P, budget_subsets(k, paired, rng))
            budgets.append({**base, "prompts": k, "design": "reverse pairs" if paired else "random orders",
                            "disagreement": s.disagreement.mean(), "accuracy": s.review_accuracy.mean()})
    variants = []
    for cal, (log_odds, prob) in (("raw", (Z, P)), ("calibrated", (Z - b[:, None], Pc))):
        for design, rows in (("single", np.arange(24)[:, None]), ("random_pair", PAIR), ("reverse_pair", REV)):
            for space, s in (("probability", stats(prob, rows)),
                             ("log_odds", method_stats([stable_sigmoid(log_odds[rows].mean(axis=1))], y))):
                variants.append({**base, "calibration": cal, "design": design, "average": space,
                                 "accuracy": s.review_accuracy.mean(), "disagreement": s.disagreement.mean()})
    return {"row": row, "pairings": pairings, "budgets": budgets, "variants": variants,
            "effects": {"disagreement": rev.disagreement - rand.disagreement,
                        "accuracy": rev.review_accuracy - rand.review_accuracy},
            "dis_random": rand.disagreement, "total": parts["total"], "odd": parts["odd"]}


def _weights(y: np.ndarray, n_sets: int, B: int, rng: np.random.Generator, resample_sets: bool):
    """Bootstrap weights: reviews within class [B, N] and demonstration sets [B, S]; rows sum to 1."""
    W = np.zeros((B, y.size))
    for c in np.unique(y):
        m = np.flatnonzero(y == c)
        W[:, m] = rng.multinomial(m.size, np.full(m.size, 1 / m.size), size=B)
    V = rng.multinomial(n_sets, np.full(n_sets, 1 / n_sets), size=B) if resample_sets else np.ones((B, n_sets))
    return W / y.size, V / n_sets


def _boot(D: np.ndarray, W: np.ndarray, V: np.ndarray) -> np.ndarray:
    """[B] resampled means of D [S, N]."""
    return ((V @ D) * W).sum(axis=1)


def compute(groups: list[dict], replicates: int = 2000, seed: int = 31415) -> dict[str, pd.DataFrame]:
    done = {key: [analyze_group(g) for g in gs] for key, gs in cells(groups).items()}
    labels = {key: np.asarray(gs[0]["y"]) for key, gs in cells(groups).items()}
    tables = {name: pd.DataFrame([r for rs in done.values() for a in rs for r in a[name]])
              for name in ("pairings", "budgets", "variants")}
    tables["groups"] = pd.DataFrame([a["row"] for rs in done.values() for a in rs])
    rows, draws = [], {}
    shared: dict[tuple, np.ndarray] = {}  # runs on the same reviews / sets share the resampled reviews / sets
    for j, (key, rs) in enumerate(done.items()):
        dataset, shots, model = key
        W, V = _weights(labels[key], len(rs), replicates, np.random.default_rng([seed, j]), len(rs) > 1)
        W = shared.setdefault(("reviews", dataset[:4], labels[key].tobytes()), W)
        V = shared.setdefault(("sets", dataset[:4], len(rs)), V)
        stack = {k: np.array([a[k] for a in rs]) for k in ("dis_random", "total", "odd")}
        share = _boot(stack["odd"], W, V) / _boot(stack["total"], W, V)
        out = {"dataset": dataset, "shots": shots, "model": model, "n_sets": len(rs), "n_reviews": labels[key].size,
               "odd_share": stack["odd"].sum() / stack["total"].sum(),
               "odd_share_lo": np.percentile(share, 2.5), "odd_share_hi": np.percentile(share, 97.5)}
        for metric in ("disagreement", "accuracy"):
            D = 100 * np.array([a["effects"][metric] for a in rs])
            d = draws[(*key, metric)] = _boot(D, W, V)
            out |= {f"{metric}_diff_pp": D.mean(), f"{metric}_lo": np.percentile(d, 2.5),
                    f"{metric}_hi": np.percentile(d, 97.5)}
        g = tables["groups"]
        g = g[(g.dataset == dataset) & (g.shots == shots) & (g.model == model)]
        for col in ("accuracy_single", "accuracy_full", "accuracy_random", "accuracy_reverse", "accuracy_range",
                    "predicted_positive", "dis_single", "dis_random",
                    "dis_reverse",
                    "pattern_share", "additive_share", "order_sd_log_odds", "median_abs_margin",
                    "first_effect_log_odds", "last_effect_log_odds", "predicted_dis_single",
                    "predicted_dis_random_pair", "predicted_dis_reverse_pair"):
            out[col] = g[col].mean()
        out["relative_cut"] = 1 - out["dis_reverse"] / out["dis_random"] if out["dis_random"] > 0 else np.nan
        rows.append(out)
    tables["cells"] = pd.DataFrame(rows)

    pooled = []
    c = tables["cells"]
    main = ~c.dataset.str.startswith("sst2w")
    scopes = {"4-shot, all models and datasets": main & (c.shots == 4),
              "every cell": c.shots > 0}
    above_chance = main & (c.shots == 4) & (c.accuracy_single >= 0.6)
    scopes["4-shot, accuracy at least 60% (added after seeing results)"] = above_chance
    scopes |= {f"4-shot, {m.split('/')[-1]}": main & (c.shots == 4) & (c.model == m)
               for m in dict.fromkeys(c.model)}
    scopes |= {f"{s}-shot, Qwen2.5-1.5B": main & (c.shots == s) & (c.model == "Qwen/Qwen2.5-1.5B") for s in (8, 16)}
    for name, mask in scopes.items():
        sub = c[mask]
        if sub.empty:
            continue
        for metric in ("disagreement", "accuracy"):
            d = np.mean([draws[(r.dataset, r.shots, r.model, metric)] for r in sub.itertuples()], axis=0)
            est, lo, hi = sub[f"{metric}_diff_pp"], sub[f"{metric}_lo"], sub[f"{metric}_hi"]
            pooled.append({"scope": name, "metric": metric, "cells": len(sub), "mean_diff_pp": est.mean(),
                           "lower": np.percentile(d, 2.5), "upper": np.percentile(d, 97.5),
                           "cells_negative": int((est < 0).sum()), "cells_interval_below_0": int((hi < 0).sum()),
                           "cells_interval_above_0": int((lo > 0).sum())})
    tables["pooled"] = pd.DataFrame(pooled)
    tables["tests"] = hypothesis_numbers(tables)
    return tables


def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank())) if len(a) > 2 else float("nan")


def hypothesis_numbers(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per prespecified quantity (EXPERIMENTS.md, H1-H5 and A5). X1-X4 were added after partial results."""
    c, g = t["cells"], t["groups"]
    main = c[~c.dataset.str.startswith("sst2w") & (c.shots == 4)]
    rows = [("H1", "4-shot cells with odd share above 12/23", (main.odd_share > THRESHOLD).sum(), len(main)),
            ("H1", "4-shot cells with whole interval above 12/23", (main.odd_share_lo > THRESHOLD).sum(), len(main)),
            ("H2", "Spearman, odd share vs relative cut in disagreement (all cells)",
             spearman(c.odd_share, c.relative_cut), len(c)),
            ("H4", "Spearman, single-order disagreement vs reduction in pp (all cells)",
             spearman(c.dis_single, -c.disagreement_diff_pp), len(c))]
    p = t["pairings"]
    p = p[~p.dataset.str.startswith("sst2w") & (p.shots == 4)]
    cell_means = p.groupby(["dataset", "model", "pairing"]).dis_vs_random.mean().unstack()
    ranks = cell_means.rank(axis=1)["4321"]
    overall = cell_means.mean().sort_values()
    rows += [("H3", "rank of reversal among 16 pairings, averaged over cells (1 = best)",
              float(overall.rank()["4321"]), 16),
             ("H3", "cells where reversal ranks first", int((ranks == 1).sum()), len(ranks)),
             ("H3", "cells where reversal ranks in the top three", int((ranks <= 3).sum()), len(ranks))]
    s = c[~c.dataset.str.startswith("sst2w") & (c.model == "Qwen/Qwen2.5-1.5B")]
    for shots, block in s.groupby("shots"):
        rows.append(("H5", f"mean odd share at {shots} shots, Qwen2.5-1.5B", block.odd_share.mean(), len(block)))
    for m in ("single", "random_pair", "reverse_pair"):
        actual = g[f"dis_{m.split('_')[0]}"]
        rows.append(("A5", f"mean |predicted - actual| disagreement, {m} (pp)",
                     100 * (g[f"predicted_dis_{m}"] - actual).abs().mean(), len(g)))
    wins = g.dis_reverse < g.dis_random
    rows += [("X1", "model x demonstration-set groups where reversal has lower disagreement", int(wins.sum()), len(g)),
             ("X1", "groups where 'odd share above 12/23' matches the winner",
              int(((g.odd_share > THRESHOLD) == wins).sum()), len(g)),
             ("X1", "Spearman, odd share vs relative cut in disagreement (groups)",
              spearman(g.odd_share, 1 - g.dis_reverse / g.dis_random.where(g.dis_random > 0)), len(g))]
    pull, change = c.accuracy_full - c.accuracy_random, c.accuracy_reverse - c.accuracy_random
    rows += [("X2", "Spearman, (24-order minus random-pair accuracy) vs (reverse minus random-pair accuracy) (cells)",
              spearman(pull, change), len(c)),
             ("X2", "cells where both accuracy differences have the same sign", int((pull * change > 0).sum()), len(c))]
    moves_both_ends = np.array([n[0] != "1" and n[-1] != "4" for n in overall.index])
    for which, mask in (("move both end examples", moves_both_ends), ("keep one in place", ~moves_both_ends)):
        rows.append(("X4", f"pairings that {which} and beat random pairing, averaged over cells",
                     int((overall[mask] < 0).sum()), int(mask.sum())))
    v = t["variants"]
    v = v[(v.calibration == "calibrated") & (v.average == "probability")]
    v = v.groupby(["dataset", "shots", "model", "design"]).disagreement.mean().unstack()
    rows.append(("X3", "cells where reverse beats random pair in disagreement after calibration",
                 int((v.reverse_pair < v.random_pair).sum()), len(v)))
    return pd.DataFrame(rows, columns=["id", "quantity", "value", "n"])


def write_synthesis(root: Path, outdir: Path, replicates: int = 2000) -> dict[str, pd.DataFrame]:
    """Tables, LaTeX, figures and checksums for every finished run under ``root``."""
    from .synthesis_plots import make_synthesis_figures

    groups = load_runs(root)
    tables = compute(groups, replicates)
    outdir = Path(outdir)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(outdir / "tables" / f"{name}.csv", index=False, float_format="%.8g")
    c = tables["cells"]
    main = ~c.dataset.str.startswith("sst2w") & (c.shots == 4)
    for name, text in (("cells", cells_tex(c[main])), ("cells_extra", cells_tex(c[~main])),
                       ("calibration", calibration_tex(tables["variants"])), ("values", values_tex(tables))):
        (outdir / f"{name}.tex").write_text(text, encoding="utf-8")
    make_synthesis_figures(tables, outdir / "figures")
    (outdir / "runs.json").write_text(json.dumps(
        [{k: g[k] for k in ("dataset", "shots", "model", "model_revision", "precision", "demo_seed", "fingerprint")}
         for g in groups], indent=1), encoding="utf-8")
    write_sums(outdir, [p.relative_to(outdir).as_posix() for p in outdir.rglob("*")
                        if p.is_file() and p.name != "SHA256SUMS"])
    return tables


DATA_NAMES = {"sst2": "SST-2", "cola": "CoLA", "subj": "SUBJ", "irony": "Irony", "sst2w1": "SST-2, bad/good",
              "sst2w2": "SST-2, Input/Label"}
_BANNER = "% Generated by order_effect synthesize. Do not edit."


def cells_tex(c: pd.DataFrame) -> str:
    lines = [_BANNER, r"\begin{tabular}{llrrrrrrlrl}", r"\toprule",
             r" & & & & & \multicolumn{3}{c}{Disagreement (\%)} & Reverse $-$ random & "
             r"\multicolumn{2}{c}{Odd share} \\",
             r"Data & Model & Shots & Sets & Acc. & single & random & reverse & pp [95\%] & (\%) & [95\%] \\",
             r"\midrule"]
    previous = None
    for r in c.sort_values(["dataset", "shots", "model"], key=_table_order).itertuples():
        if previous not in (None, r.dataset):
            lines.append(r"\addlinespace[2pt]")
        previous = r.dataset
        lines.append(f"{DATA_NAMES.get(r.dataset, _latex_escape(r.dataset))} & {_latex_escape(r.model.split('/')[-1])} "
                     f"& {r.shots} & {r.n_sets} & "
                     f"{100 * r.accuracy_single:.1f} & {100 * r.dis_single:.1f} & {100 * r.dis_random:.1f} & "
                     f"{100 * r.dis_reverse:.1f} & ${r.disagreement_diff_pp:+.2f}$ "
                     f"[${r.disagreement_lo:+.2f}$, ${r.disagreement_hi:+.2f}$] & {100 * r.odd_share:.0f} & "
                     f"[{100 * r.odd_share_lo:.0f}, {100 * r.odd_share_hi:.0f}] \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _table_order(col: pd.Series) -> pd.Series:
    if col.name == "dataset":
        return col.map({d: i for i, d in enumerate(DATA_NAMES)})
    return col.map(lambda m: (not m.startswith("Qwen/"), m)) if col.name == "model" else col


def calibration_tex(v: pd.DataFrame) -> str:
    """Accuracy and disagreement of calibration x reversal, 4 shots, averaged over sets and then models."""
    v = v[(v.shots == 4) & ~v.dataset.str.startswith("sst2w") & (v.average == "probability")]
    m = v.groupby(["dataset", "model", "calibration", "design"])[["accuracy", "disagreement"]].mean()
    m = 100 * m.groupby(["dataset", "calibration", "design"]).mean()
    lines = [_BANNER, r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Accuracy (\%)} & \multicolumn{4}{c}{Disagreement (\%)} \\",
             "Data" + r" & single & reverse & calibrated & both" * 2 + r" \\", r"\midrule"]
    designs = [("raw", "single"), ("raw", "reverse_pair"), ("calibrated", "single"), ("calibrated", "reverse_pair")]
    for d in [d for d in DATA_NAMES if d in set(v.dataset)]:
        lines.append(" & ".join([DATA_NAMES[d], *(f"{m.loc[(d, *k), metric]:.1f}" for metric in
                                                  ("accuracy", "disagreement") for k in designs)]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def values_tex(t: dict[str, pd.DataFrame]) -> str:
    r"""Every number the report text quotes, read there as \val{key}; no measured value is typed by hand."""
    out: dict[str, str] = {}
    percent = {"accuracy_single": "acc", "accuracy_full": "full", "accuracy_range": "range",
               "predicted_positive": "pos", "dis_single": "single",
               "dis_random": "random", "dis_reverse": "reverse", "relative_cut": "cut", "odd_share": "odd",
               "odd_share_lo": "oddlo", "odd_share_hi": "oddhi", "pattern_share": "pattern",
               "additive_share": "additive"}
    points = {"disagreement_diff_pp": "dd", "disagreement_lo": "ddlo", "disagreement_hi": "ddhi",
              "accuracy_diff_pp": "da", "accuracy_lo": "dalo", "accuracy_hi": "dahi"}
    c = t["cells"]
    for r in c.to_dict("records"):
        key = f"{r['dataset']}/{r['model'].split('/')[-1]}/{r['shots']}"
        out |= {f"{key}/{k}": f"{100 * r[col]:.1f}" for col, k in percent.items()}
        out |= {f"{key}/{k}": f"{r[col]:+.2f}" for col, k in points.items()}
    v = t["variants"]
    v = v[v.average == "probability"].groupby(["dataset", "model", "shots", "calibration", "design"])
    for (d, m, s, cal, design), r in v[["accuracy", "disagreement"]].mean().iterrows():
        key = f"{d}/{m.split('/')[-1]}/{s}/{cal}/{design.split('_')[0]}"
        out |= {f"{key}/acc": f"{100 * r.accuracy:.1f}", f"{key}/dis": f"{100 * r.disagreement:.1f}"}
    v = t["variants"]
    v = v[(v.shots == 4) & ~v.dataset.str.startswith("sst2w") & (v.design == "reverse_pair") & (v.calibration == "raw")]
    for space, x in v.groupby(["average", "dataset", "model"]).disagreement.mean().groupby("average").mean().items():
        out[f"average/{space.replace('_', '')}"] = f"{100 * x:.2f}"
    for r in t["pooled"].itertuples():
        name = r.scope.split(" (")[0].replace("%", "").replace(" ", "").replace(",", "/")
        key = f"pool/{name}/{r.metric[:3]}"
        out |= {f"{key}/est": f"{r.mean_diff_pp:+.2f}", f"{key}/lo": f"{r.lower:+.2f}", f"{key}/hi": f"{r.upper:+.2f}",
                f"{key}/n": str(r.cells), f"{key}/neg": str(r.cells_negative),
                f"{key}/below": str(r.cells_interval_below_0), f"{key}/above": str(r.cells_interval_above_0)}
    counts: dict[str, int] = {}
    for r in t["tests"].itertuples():
        counts[r.id] = k = counts.get(r.id, 0) + 1
        whole = float(r.value).is_integer() and not r.quantity.startswith(("Spearman", "mean"))
        value = (f"{r.value:.0f}" if whole else f"{100 * r.value:.1f}" if "odd share at" in r.quantity
                 else f"{r.value:.2f}")
        out |= {f"test/{r.id}/{k}": value, f"test/{r.id}/{k}/n": str(r.n)}
    b = t["budgets"]
    b = b[(b.shots == 4) & ~b.dataset.str.startswith("sst2w")]
    b = b.groupby(["prompts", "design", "dataset", "model"]).disagreement.mean().groupby(["prompts", "design"]).mean()
    for (k, design), x in b.items():
        out[f"budget/{k}/{design.split()[0]}"] = f"{100 * x:.2f}"
    out |= {"n/cells": str(len(c)), "n/groups": str(len(t["groups"])),
            "n/scores": f"{int((24 * c.n_sets * c.n_reviews).sum()):,}".replace(",", "{,}")}
    return "\n".join([_BANNER, *(f"\\expandafter\\def\\csname val@{k}\\endcsname{{{x}}}" for k, x in out.items()), ""])
