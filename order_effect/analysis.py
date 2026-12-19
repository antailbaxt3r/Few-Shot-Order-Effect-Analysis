"""Turn validated scores into tables, report numbers, figures and checksums.

Input is a list of *score groups* (one per model x demonstration set), each a
dict with model, demo_seed, query_ids, Z [24, N], b [24] and y [N]. The same
function serves live analysis (from shards) and CPU replay (from a bundle).
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import sha256_file
from .config import FINAL_PROFILES, analysis_settings, fingerprint
from .methods import (
    METHODS,
    OPPOSITE_ENDPOINT_REVERSE,
    REVERSE_PAIRS,
    SAME_ENDPOINT_REVERSE,
    calibrate,
    candidate_probabilities,
    method_matrix,
    stable_sigmoid,
)
from .metrics import (
    MethodStats,
    bootstrap_indices,
    bootstrap_interval,
    method_stats,
    position_effects,
    predict_positive,
)
from .prompts import LETTER_CLASS, ORDERS, order_metadata

COMPARISONS = [  # (first, second, primary?) -> first minus second
    ("reverse_pair", "random_pair", True),
    ("reverse_pair", "nonreverse_pair", False),
    ("calibrated", "single", False),
    ("random_pair", "single", False),
    ("reverse_pair", "single", False),
    ("random_four", "random_pair", False),
    ("full_ensemble", "random_pair", False),
]
NEGATION = re.compile(r"\b(not|no|never|nothing|none|nor|hardly|barely|without)\b|n't\b", re.I)
CONTRAST = re.compile(r"\b(but|though|although|yet|however|despite|while|whereas|still)\b", re.I)


def scope_for(profile: str, task: dict | None = None, shots: int = 4) -> dict:
    """Run scope label carried into every output. Extra datasets add their tag and class names."""
    label = {"fixture": "SYNTHETIC fixture", "pilot": "DEVELOPMENTAL pilot"}.get(profile, profile)
    prefix = {"fixture": "SYNTHETIC-", "pilot": "DEVELOPMENTAL-"}.get(profile, "")
    scope = {"profile": profile, "label": label, "prefix": prefix, "synthetic": profile == "fixture",
             "final": profile in FINAL_PROFILES}
    if task is not None:
        scope.update(prefix=f"{prefix}{task['tag']}-", tag=task["tag"], classes=task["label_names"])
    if shots != 4:
        scope.update(prefix=f"{scope['prefix']}{shots}shot-", shots=shots)
    return scope


def compute_tables(groups: list[dict], settings: dict, scope: dict) -> dict:
    """All quantitative tables as DataFrames plus the example probability table."""
    lab = scope["label"]
    per_order, per_set, position, endpoints, failures, example_probs = [], [], [], [], [], []
    stats: dict[tuple[str, int], dict[str, MethodStats]] = {}
    meta = [order_metadata(o) for o in ORDERS]
    for g in groups:
        Z, b, y = np.asarray(g["Z"], np.float64), np.asarray(g["b"], np.float64), np.asarray(g["y"])
        P, Pc = stable_sigmoid(Z), calibrate(Z, b)
        key = (g["model"], g["demo_seed"])
        base = {"scope": lab, "model": g["model"], "demo_seed": g["demo_seed"]}
        hit, hit_c = predict_positive(P) == (y == 1), predict_positive(Pc) == (y == 1)
        for k, m in enumerate(meta):
            per_order.append({**base, "order": m["order"], "reverse": m["reverse"], "pattern": m["pattern"],
                              "first_class": m["first_class"], "last_class": m["last_class"],
                              "same_endpoints": m["same_endpoints"], "accuracy": hit[k].mean(),
                              "calibrated_accuracy": hit_c[k].mean(),
                              "predicted_positive": predict_positive(P[k]).mean(),
                              "calibrated_predicted_positive": predict_positive(Pc[k]).mean(),
                              "brier": ((P[k] - y) ** 2).mean(), "calibration_bias_log_odds": b[k],
                              "calibration_p_positive": float(stable_sigmoid(b[k]))})
        stats[key] = {}
        for name, (cost, _, _) in METHODS.items():
            st = method_stats(method_matrix(P, Pc, name), y)
            stats[key][name] = st
            per_set.append({**base, "method": name, "cost": cost, **st.summary()})
        eff = position_effects(P, list(ORDERS), LETTER_CLASS)
        for k in range(4):
            for cls, mask in (("negative", y == 0), ("positive", y == 1), ("all", np.ones_like(y, bool))):
                position.append({**base, "position": k + 1, "is_last": k == 3, "true_class": cls,
                                 "effect_pp": 100 * eff[k][mask].mean(), "n_reviews": int(mask.sum())})
        single_acc = hit.mean(axis=1)
        for sub, pairs in (("same_endpoints", SAME_ENDPOINT_REVERSE),
                           ("opposite_endpoints", OPPOSITE_ENDPOINT_REVERSE), ("all_reverse", REVERSE_PAIRS)):
            rows = np.array(pairs)
            st = method_stats([candidate_probabilities(P, rows)], y)
            endpoints.append({**base, "subgroup": sub, "pairs": len(pairs), "accuracy": st.summary()["accuracy"],
                              "disagreement": st.summary()["disagreement"],
                              "within_pair_gap": float(np.abs(P[rows[:, 0]] - P[rows[:, 1]]).mean()),
                              "member_single_accuracy": float(single_acc[rows.ravel()].mean())})
        if g["demo_index"] == 0:
            f_rows, e_rows = select_failures(g, P, Pc, stats[key], lab)
            failures += f_rows
            example_probs += e_rows

    per_set_df = pd.DataFrame(per_set)
    position_df = pd.DataFrame(position)
    mean_pos = (position_df.groupby(["scope", "model", "position", "is_last", "true_class"], sort=False)
                .agg(effect_pp=("effect_pp", "mean"), n_reviews=("n_reviews", "first")).reset_index())
    mean_pos.insert(2, "demo_seed", "mean")
    return {"per_order": pd.DataFrame(per_order), "per_set": per_set_df, "summary": summarize(per_set_df),
            "paired_effects": paired_effects(groups, stats, settings, lab),
            "position": pd.concat([position_df, mean_pos], ignore_index=True),
            "endpoints": pd.DataFrame(endpoints), "failures": pd.DataFrame(failures),
            "example_probs": pd.DataFrame(example_probs)}


def summarize(per_set: pd.DataFrame) -> pd.DataFrame:
    """Average set-level metrics equally over demonstration sets."""
    g = per_set.groupby(["scope", "model", "method"], sort=False)
    out = g.agg(candidates=("candidates", "first"), cost=("cost", "first"), n_sets=("demo_seed", "nunique"),
                accuracy=("accuracy", "mean"), accuracy_sd_within_sets=("accuracy_sd", "mean"),
                accuracy_range_within_sets=("accuracy_range", "mean"),
                accuracy_sd_across_sets=("accuracy", lambda s: float(np.std(s, ddof=0))),
                disagreement=("disagreement", "mean"), any_flip=("any_flip", "mean"),
                predicted_positive=("predicted_positive", "mean"), prob_sd=("prob_sd", "mean"),
                brier=("brier", "mean")).reset_index()
    return out


def paired_effects(groups: list[dict], stats: dict, settings: dict, lab: str) -> pd.DataFrame:
    """Review-level paired differences averaged over sets, stratified bootstrap CIs (pp)."""
    rows = []
    for model in dict.fromkeys(g["model"] for g in groups):
        gs = [g for g in groups if g["model"] == model]
        y = np.asarray(gs[0]["y"])
        for g in gs:
            if list(g["query_ids"]) != list(gs[0]["query_ids"]) or not np.array_equal(g["y"], y):
                raise ValueError("demonstration sets of one model must score the same reviews")
        idx = bootstrap_indices(y, settings["bootstrap_replicates"], settings["bootstrap_seed"])
        for first, second, primary in COMPARISONS:
            for metric, attr, better in (("accuracy", "review_accuracy", "positive"),
                                         ("disagreement", "disagreement", "negative")):
                diff = np.mean([getattr(stats[(model, g["demo_seed"])][first], attr)
                                - getattr(stats[(model, g["demo_seed"])][second], attr) for g in gs], axis=0)
                est, lo, hi = bootstrap_interval(100 * diff, idx)
                rows.append({"scope": lab, "model": model, "comparison": f"{first} - {second}", "metric": metric,
                             "estimate": est, "lower": lo, "upper": hi, "units": "percentage points",
                             "favors_first_when": better, "primary": primary, "n_reviews": int(y.size),
                             "n_sets": len(gs), "replicates": settings["bootstrap_replicates"],
                             "resampling_seed": settings["bootstrap_seed"]})
    return pd.DataFrame(rows)


def _ranked(mask: np.ndarray, key: np.ndarray, ids: list[str], taken: set, k: int) -> tuple[list[int], int]:
    """Top-k indices where mask holds, by key descending then query ID; skip taken."""
    cand = sorted((i for i in np.flatnonzero(mask)), key=lambda i: (-key[i], ids[i]))
    qualifying = len(cand)
    picks = [i for i in cand if ids[i] not in taken][:k]
    taken.update(ids[i] for i in picks)
    return picks, qualifying


def select_failures(g: dict, P: np.ndarray, Pc: np.ndarray, st: dict, lab: str) -> tuple[list[dict], list[dict]]:
    """Predefined case selection on the first demonstration set ."""
    y, ids = np.asarray(g["y"]), list(g["query_ids"])
    pred = predict_positive(P)
    flips = pred.any(axis=0) & ~pred.all(axis=0)
    spread = P.max(axis=0) - P.min(axis=0)
    full_p = P.mean(axis=0)
    full_wrong = predict_positive(full_p) != (y == 1)
    gap = st["random_pair"].review_accuracy - st["reverse_pair"].review_accuracy
    all_correct = (pred == (y == 1)).all(axis=0)
    taken: set = set()
    chosen = []
    for category, mask, key, k in (("largest_flip_range", flips, spread, 3),
                                   ("confident_full_ensemble_error", full_wrong, np.abs(full_p - 0.5), 2),
                                   ("reverse_below_random_pair", gap > 0, gap, 2),
                                   ("stable_correct_control", all_correct, -spread, 1)):
        picks, qualifying = _ranked(mask, key, ids, taken, k)
        chosen += [(category, i, qualifying) for i in picks]
    rows, probs = [], []
    for category, i, qualifying in chosen:
        lo, hi = int(np.argmin(P[:, i])), int(np.argmax(P[:, i]))
        rows.append({"scope": lab, "model": g["model"], "demo_seed": g["demo_seed"], "category": category,
                     "qualifying_in_category": qualifying, "query_id": ids[i], "true_label": int(y[i]),
                     "p_min": P[lo, i], "order_min": ORDERS[lo], "p_max": P[hi, i], "order_max": ORDERS[hi],
                     "prob_range": spread[i], "flips": bool(flips[i]), "full_ensemble_p": full_p[i],
                     "calibrated_prob_range": float(Pc[:, i].max() - Pc[:, i].min()),
                     **{f"{m}_expected_accuracy": st[m].review_accuracy[i]
                        for m in ("single", "calibrated", "random_pair", "reverse_pair")}})
        for k, order in enumerate(ORDERS):
            probs.append({"scope": lab, "model": g["model"], "demo_seed": g["demo_seed"], "category": category,
                          "query_id": ids[i], "true_label": int(y[i]), "order": order,
                          "last_class": LETTER_CLASS[order[-1]], "p": P[k, i], "calibrated_p": Pc[k, i]})
    return rows, probs


def analysis_fingerprint(groups: list[dict], settings: dict) -> str:
    return fingerprint({"groups": sorted(g["fingerprint"] for g in groups), "settings": settings})


def _fmt(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}"


def report_numbers(tables: dict, scope: dict) -> dict[str, str]:
    """Macro name -> measured value text for the primary (first) model."""
    s, e, pos, ends = tables["summary"], tables["paired_effects"], tables["position"], tables["endpoints"]
    model = s["model"].iloc[0]
    sm = s[s.model == model].set_index("method")
    ps = tables["per_set"]
    po = tables["per_order"][tables["per_order"].model == model]
    single = ps[(ps.model == model) & (ps.method == "single")]
    n = {"RunScope": scope["label"], "PrimaryModel": model.split("/")[-1],
         "NReviews": str(int(pos[(pos.model == model) & (pos.true_class == "all")]["n_reviews"].iloc[0])),
         "NSets": str(int(sm.loc["single", "n_sets"])),
         "SingleAccMin": _fmt(100 * po["accuracy"].min()), "SingleAccMax": _fmt(100 * po["accuracy"].max()),
         "SingleAccRange": _fmt(100 * single["accuracy_range"].mean()),
         "SingleAccSD": _fmt(100 * sm.loc["single", "accuracy_sd_within_sets"])}
    for method, tag in (("single", "Single"), ("calibrated", "Calibrated"), ("random_pair", "RandomPair"),
                        ("reverse_pair", "ReversePair"), ("random_four", "RandomFour"), ("full_ensemble", "Full")):
        n[f"Acc{tag}"] = _fmt(100 * sm.loc[method, "accuracy"])
        n[f"Dis{tag}"] = _fmt(100 * sm.loc[method, "disagreement"])
    for metric, tag in (("disagreement", "Dis"), ("accuracy", "Acc")):
        r = e[(e.model == model) & (e.comparison == "reverse_pair - random_pair") & (e.metric == metric)].iloc[0]
        n[f"{tag}Diff"], n[f"{tag}DiffLo"], n[f"{tag}DiffHi"] = (_fmt(r.estimate, 2), _fmt(r.lower, 2),
                                                                 _fmt(r.upper, 2))
    last = pos[(pos.model == model) & (pos.demo_seed == "mean") & pos.is_last.astype(bool)].set_index("true_class")
    for cls, tag in (("all", "All"), ("negative", "Neg"), ("positive", "Pos")):
        n[f"Recency{tag}"] = _fmt(last.loc[cls, "effect_pp"])
    em = ends[ends.model == model].groupby("subgroup")[["accuracy", "disagreement"]].mean()
    for sub, tag in (("same_endpoints", "SameEnd"), ("opposite_endpoints", "OppEnd")):
        n[f"{tag}Acc"] = _fmt(100 * em.loc[sub, "accuracy"])
        n[f"{tag}Dis"] = _fmt(100 * em.loc[sub, "disagreement"])
    return n


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_report_tables(folder: Path, tables: dict, scope: dict) -> None:
    """main.tex, effects.tex, numbers.tex and findings.md from validated tables."""
    folder.mkdir(parents=True, exist_ok=True)
    banner = f"% Generated by order_effect from validated CSVs. Scope: {scope['label']}. Do not edit.\n"
    s = tables["summary"]
    lines = [banner, r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Model & Method & Cost & Acc. (\%) & SD (pp) & Disagr. (\%) & Any flip (\%) & Brier \\", r"\midrule"]
    for model, block in s.groupby("model", sort=False):
        for _, r in block.iterrows():
            lines.append(f"{_latex_escape(model.split('/')[-1])} & {r.method.replace('_', ' ')} & {r.cost} & "
                         f"{100 * r.accuracy:.1f} & {100 * r.accuracy_sd_within_sets:.1f} & "
                         f"{100 * r.disagreement:.1f} & {100 * r.any_flip:.1f} & {r.brier:.3f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (folder / "main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    e = tables["paired_effects"]
    lines = [banner, r"\begin{tabular}{lllr}", r"\toprule",
             r"Model & Comparison & Metric & Difference (pp) [95\% CI] \\", r"\midrule"]
    for _, r in e.iterrows():
        mark = r"$^\star$" if r.primary else ""
        comparison = r.comparison.replace("_", " ").replace(" - ", " $-$ ")
        lines.append(f"{_latex_escape(r.model.split('/')[-1])} & {comparison}{mark} & "
                     f"{r.metric} & ${r.estimate:+.2f}$ [${r.lower:+.2f}$, ${r.upper:+.2f}$] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "effects.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    numbers = report_numbers(tables, scope)
    tex = [banner, r"\def\ResultsAvailable{1}"]
    tex += [f"\\newcommand{{\\{k}}}{{{_latex_escape(v)}}}" for k, v in numbers.items()]
    (folder / "numbers.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def write_findings(path: Path, tables: dict, scope: dict, manifest: dict) -> None:
    """Plain-text summary of the measured values."""
    n = report_numbers(tables, scope)
    neg, pos = scope.get("classes", ("negative", "positive"))
    head = [f"# Findings ({scope['label']}{', dataset ' + scope['tag'] if 'tag' in scope else ''})", ""]
    if scope["synthetic"]:
        head += ["**SYNTHETIC: produced by the deterministic fixture scorer. Not a scientific result.**", ""]
    elif not scope["final"]:
        head += ["**DEVELOPMENTAL: run on development reviews. Not a final result.**", ""]
    body = [
        f"- Run scope: profile `{scope['profile']}`, models {manifest['models']}, "
        f"{n['NSets']} demonstration set(s), {n['NReviews']} reviews, 24 orders, query split "
        f"`{manifest['query_split']}`.",
        f"- Primary model: {n['PrimaryModel']}.",
        f"- Single-order accuracy: mean {n['AccSingle']}%, range across all orders and sets "
        f"{n['SingleAccMin']}% to {n['SingleAccMax']}%; mean within-set range {n['SingleAccRange']} pp.",
        f"- Disagreement (%): single {n['DisSingle']}, calibrated {n['DisCalibrated']}, random pair "
        f"{n['DisRandomPair']}, reverse pair {n['DisReversePair']}, random four {n['DisRandomFour']}, "
        f"full ensemble {n['DisFull']}.",
        f"- Accuracy (%): single {n['AccSingle']}, calibrated {n['AccCalibrated']}, random pair "
        f"{n['AccRandomPair']}, reverse pair {n['AccReversePair']}, random four {n['AccRandomFour']}, "
        f"full ensemble {n['AccFull']}.",
        f"- Primary comparison, reverse minus random pair: disagreement {n['DisDiff']} pp "
        f"[{n['DisDiffLo']}, {n['DisDiffHi']}] (negative favors reverse); accuracy {n['AccDiff']} pp "
        f"[{n['AccDiffLo']}, {n['AccDiffHi']}] (positive favors reverse). 95% stratified bootstrap over "
        f"reviews, conditional on these demonstration sets.",
        f"- Recency association (last demo {pos} minus {neg}, mean P({pos})): all {n['RecencyAll']} pp, "
        f"{neg} reviews {n['RecencyNeg']} pp, {pos} reviews {n['RecencyPos']} pp.",
        f"- Reverse pairs with matching endpoint labels: accuracy {n['SameEndAcc']}%, disagreement "
        f"{n['SameEndDis']}%; opposite endpoints: accuracy {n['OppEndAcc']}%, disagreement {n['OppEndDis']}% "
        f"(exploratory).",
        f"- Failure-case rows selected: {len(tables['failures'])} (see tables/failures.csv).",
        ""]
    path.write_text("\n".join(head + body), encoding="utf-8")


DATA_DICTIONARY = """# Data dictionary

Units: accuracy, disagreement, any_flip, predicted_positive are proportions in [0, 1].
Differences in paired_effects.csv and position.csv are percentage points (pp).
Every table has a `scope` column (SYNTHETIC fixture, DEVELOPMENTAL pilot, core, full).
Decision rule: positive iff p > 0.5.
"negative" is class 0 and "positive" class 1; manifest.json `labels` gives the dataset's own label words.
"review" means one evaluation item.

## per_order.csv (one row per model x demo set x order)
accuracy / calibrated_accuracy: fraction of reviews correct with raw / calibrated probabilities.
predicted_positive: fraction predicted positive. brier: mean (p - y)^2.
calibration_bias_log_odds: log odds of the content-free "N/A" query (b); calibration_p_positive = sigmoid(b).
pattern: label pattern (N/P) of the four demonstrations; first_class / last_class: 0 negative, 1 positive.

## per_set.csv (one row per model x demo set x method)
candidates: number of candidate outputs (24, 276, 12, 264, 10626, 1). cost: prompt evaluations per review.
accuracy: mean candidate accuracy; accuracy_sd / min / max / range: population SD and extremes over
candidates (best and worst are descriptive oracle extremes). disagreement: mean over reviews of 2q(1-q),
q = fraction of candidates predicting positive. any_flip: fraction of reviews with 0 < q < 1 (descriptive;
candidate counts differ). prob_sd: mean over reviews of the SD of candidate probabilities.
brier: mean over reviews and candidates of (p - y)^2.

## summary.csv (one row per model x method)
Set-level values from per_set.csv averaged equally over demonstration sets.
accuracy_sd_within_sets: mean of the within-set SDs. accuracy_sd_across_sets: SD of set means.

## paired_effects.csv
estimate: mean over reviews of (first - second) per-review value, averaged over sets, in pp.
lower / upper: 2.5th / 97.5th percentiles from `replicates` stratified bootstrap resamples of reviews
(within true class, seed `resampling_seed`, indices shared across methods and sets). Conditional on the
sampled demonstration sets. favors_first_when: sign of the estimate that favors the first method.

## position.csv
effect_pp: mean P with a positive demo at `position` minus mean P with a negative demo there (12 orders
each), averaged over reviews of `true_class`. Position 4 (is_last) is the recency association.
demo_seed = "mean" rows average the sets equally.

## endpoints.csv
Reverse pairs split by whether the first and last demonstrations share a label (4 pairs) or not (8).
within_pair_gap: mean |P_order - P_reverse|. member_single_accuracy: mean single-order accuracy of members.

## failures.csv / example_probs.csv
Predefined selection on the first demo set: 3 largest single-order probability ranges among reviews whose
prediction flips, 2 most confident full-ensemble errors, 2 largest (random pair - reverse pair) expected
accuracy gaps, 1 stable correct control (all orders correct, smallest range). Deduplicated, ties broken by
query ID. qualifying_in_category gives how many reviews qualified. example_probs.csv lists all 24 order
probabilities for each selected review. Review text appears only in private/ (never in replay bundles).
"""


def write_tables(folder: Path, tables: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
    (folder / "DATA_DICTIONARY.md").write_text(DATA_DICTIONARY, encoding="utf-8")


def write_private_examples(folder: Path, failures: pd.DataFrame, texts: dict[str, str]) -> None:
    """Failure cases with review text and heuristic cue flags (hypotheses only). Private."""
    if failures.empty:
        return
    folder.mkdir(parents=True, exist_ok=True)
    df = failures.copy()
    df["text"] = [texts.get(q, "") for q in df.query_id]
    df["cue_negation"] = [bool(NEGATION.search(t)) for t in df.text]
    df["cue_contrast"] = [bool(CONTRAST.search(t)) for t in df.text]
    df["annotation_hypothesis"] = ""
    df.to_csv(folder / "failures_with_text.csv", index=False, float_format="%.6g")
    (folder / "README.txt").write_text(
        "PRIVATE: contains dataset text. Do not publish. Cue flags are keyword heuristics;\n"
        "write any explanation in annotation_hypothesis and treat it as a hypothesis.\n", encoding="utf-8")


def write_checksums(folder: Path) -> None:
    """SHA256SUMS over every file in ``folder`` except itself and private/."""
    lines = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = path.relative_to(folder).as_posix()
        if rel == "SHA256SUMS" or rel.startswith("private/"):
            continue
        lines.append(f"{sha256_file(path)}  {rel}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_analysis(outdir: Path, groups: list[dict], settings: dict, scope: dict, manifest: dict,
                   figure_dpi: int, texts: dict[str, str] | None = None) -> dict:
    """Compute and write tables, report assets and figures into a fresh ``outdir``."""
    from .plots import make_all

    outdir = Path(outdir)
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)
    tables = compute_tables(groups, settings, scope)
    write_tables(outdir / "tables", tables)
    if texts:
        write_private_examples(outdir / "private", tables["failures"], texts)
    write_report_tables(outdir / "report_tables", tables, scope)
    write_findings(outdir / "findings.md", tables, scope, manifest)
    make_all(outdir / "tables", outdir / "figures", scope["label"], figure_dpi,
             scope.get("classes", ("negative", "positive")))
    manifest = {**manifest, "scope": scope, "analysis_settings": settings,
                "analysis_fingerprint": analysis_fingerprint(groups, settings),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    return tables


def write_run_numbers(path: Path, cfg: dict, groups: list[dict], timing: list[dict], environment: str) -> None:
    """Append hardware, time, versions, revisions and seeds (live runs only) to numbers.tex."""
    inference_env = environment.split("## analysis")[0]  # versions used for scoring, not for analysis
    versions = dict(line.split(" ", 1) for line in inference_env.splitlines() if " " in line
                    and not line.startswith("#"))
    gpus = sorted({r["gpu"] for r in timing}) or ["unknown"]
    precisions = sorted({g["precision"] for g in groups})
    minutes = sum(float(r["elapsed_s"]) for r in timing) / 60
    rates = [float(r["prompts_per_s"]) for r in timing]
    values = {"RunGPU": ", ".join(gpus), "RunPrecision": ", ".join(precisions),
              "RunScoringMinutes": f"{minutes:.1f}", "RunPromptsPerSec": f"{np.median(rates):.1f}" if rates else "n/a",
              "RunTorch": versions.get("torch", "n/a"), "RunTransformers": versions.get("transformers", "n/a"),
              "RunDatasets": versions.get("datasets", "n/a"),
              "ModelRevisions": "; ".join(f"{g['model'].split('/')[-1]} {g['model_revision'][:10]}"
                                          for g in {g["model"]: g for g in groups}.values()),
              "DatasetRevision": str(cfg.get("dataset_revision", ""))[:10],
              "DataSeed": str(cfg["data_seed"]), "DemoSeeds": ", ".join(map(str, cfg["demo_seeds"][:cfg["demo_sets"]])),
              "BootstrapSeed": str(cfg["bootstrap_seed"]), "BootstrapReplicates": str(cfg["bootstrap_replicates"])}
    lines = [f"\\newcommand{{\\{k}}}{{{_latex_escape(v)}}}" for k, v in values.items()]
    with open(path, "a", encoding="utf-8") as f:
        f.write("% run facts (live analysis only)\n" + "\n".join(lines) + "\n")


def analyze_run(root: Path, cfg: dict, data, groups_plan: list, pins: dict) -> Path:
    """Analyze a complete run from validated shards; also writes replay.zip and checksums."""
    from .experiment import TIMING_FIELDS, _timing_rows, environment_report, load_score_groups
    from .export import build_replay_bundle, source_hash

    groups = load_score_groups(groups_plan, data)
    settings = analysis_settings(cfg)
    scope = scope_for(cfg["profile"], cfg.get("task"), cfg["shots"])
    afp = analysis_fingerprint(groups, settings)
    outdir = Path(root) / "analysis" / f"{scope['prefix']}{cfg['profile']}-{afp[:12]}"
    manifest = {"profile": cfg["profile"], "models": cfg["models"], "demo_seeds": [g["demo_seed"] for g in groups],
                "query_split": cfg["query_split"], "n_reviews": len(groups[0]["query_ids"]),
                "groups": [{k: g[k] for k in ("fingerprint", "model", "model_revision", "precision", "demo_seed",
                                              "demos", "n_queries")} for g in groups],
                "data_fingerprint": data.fingerprint, "split_checksum": data.public["split_checksum"],
                "dataset": data.public["dataset"], "dataset_revision": data.public["dataset_revision"],
                "exclusions": data.public["exclusions"], "pins": pins, "source_sha256": source_hash(),
                "labels": cfg["labels"], "calibration_text": cfg["calibration_text"],
                "seeds": {"data_seed": cfg["data_seed"], "demo_seeds": cfg["demo_seeds"],
                          "bootstrap_seed": cfg["bootstrap_seed"]}}
    texts = {q: data.text[q] for q in groups[0]["query_ids"]}
    cfg = {**cfg, "dataset_revision": data.public["dataset_revision"]}
    write_analysis(outdir, groups, settings, scope, manifest, cfg["figure_dpi"], texts)
    fps = {g["fingerprint"] for g in groups}
    latest: dict[tuple, dict] = {}
    for r in _timing_rows(root, fps):
        latest[(r["fingerprint"], r["order"])] = r
    with open(outdir / "timing.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        w.writeheader()
        w.writerows(latest.values())
    (outdir / "environment.txt").write_text(environment_report({"analysis_host": "cpu analysis"}), encoding="utf-8")
    envs = sorted((Path(root) / "logs").glob("environment-*.txt"))
    if envs:
        (outdir / "environment.txt").write_text(
            "## inference (latest run)\n" + envs[-1].read_text(encoding="utf-8") + "\n## analysis\n"
            + environment_report(), encoding="utf-8")
    complete = {"profile": cfg["profile"], "complete": True, "expected_shards": 24 * len(groups),
                "completed_shards": 24 * len(groups), "expected_scores": sum(24 * (len(g["query_ids"]) + 1)
                                                                             for g in groups),
                "groups": [{"model": g["model"], "demo_seed": g["demo_seed"], "complete": 24, "expected": 24}
                           for g in groups]}
    (outdir / "completeness.json").write_text(json.dumps(complete, indent=1), encoding="utf-8")
    write_run_numbers(outdir / "report_tables" / "numbers.tex", cfg, groups, list(latest.values()),
                      (outdir / "environment.txt").read_text(encoding="utf-8"))
    build_replay_bundle(outdir / "replay.zip", groups, settings, scope, outdir, cfg["figure_dpi"])
    write_checksums(outdir)
    return outdir
