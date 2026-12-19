"""Cross-run synthesis: exact identities, planted effects and an end-to-end run on fake bundles."""
import json

import numpy as np
import pandas as pd
import pytest

from order_effect.analysis import scope_for, write_analysis
from order_effect.export import build_replay_bundle, verify_sums
from order_effect.methods import ALL_PAIRS, REVERSE_PAIRS
from order_effect.prompts import LETTER_CLASS, ORDERS
from order_effect.synthesis import (
    BUDGETS,
    THRESHOLD,
    analyze_group,
    budget_subsets,
    compute,
    position_pairings,
    variance_parts,
    write_synthesis,
)

CLS = np.array([[2 * LETTER_CLASS[c] - 1 for c in o] for o in ORDERS], float)  # [24, 4], +1 positive


def _group(Z, y, seed=0, **kw):
    return {"model": "m/a", "demo_seed": seed, "demo_index": 0, "dataset": "sst2", "shots": 4, "Z": Z,
            "b": np.zeros(24), "y": y, "query_ids": [f"validation-{i}" for i in range(len(y))],
            "fingerprint": f"f{seed}", **kw}


def _noise(n=200, weights=(0, 0, 0, 0), noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    Z = rng.normal((2 * y - 1) * 0.4, 1.0, n) + (CLS @ np.array(weights, float))[:, None] \
        + rng.normal(0, noise, (24, n)) if noise else None
    return Z, y


def test_variance_identities_hold_exactly():
    Z, _ = _noise(weights=(0.2, 0, 0.1, 0.5))
    v = variance_parts(Z)
    rev = np.array([(Z[i] + Z[j]) / 2 for i, j in REVERSE_PAIRS]).var(axis=0)
    rand = np.array([(Z[i] + Z[j]) / 2 for i, j in ALL_PAIRS]).var(axis=0)
    assert np.allclose(v["total"], Z.var(axis=0))
    assert np.allclose(rev, v["total"] - v["odd"])
    assert np.allclose(rand, v["total"] * 11 / 23)
    assert np.array_equal(rev < rand, v["odd"] / v["total"] > THRESHOLD)
    assert (v["pattern"] <= v["additive"] + v["total"]).all()


def test_iid_noise_gives_null_shares():
    Z = np.random.default_rng(1).normal(size=(24, 20_000))
    v = variance_parts(Z)
    for part, null in (("odd", 12 / 23), ("pattern", 5 / 23), ("additive", 9 / 23)):
        assert v[part].sum() / v["total"].sum() == pytest.approx(null, abs=0.01)


def test_pairings_partition_all_pairs():
    p = position_pairings()
    assert len(p) == 16
    assert sorted(tuple(r) for rows in p.values() for r in rows) == sorted(ALL_PAIRS)
    assert {tuple(r) for r in p["4321"]} == set(REVERSE_PAIRS)


def test_budget_subsets_are_closed_under_reversal():
    rng = np.random.default_rng(0)
    rev = {i: j for a, b in REVERSE_PAIRS for i, j in ((a, b), (b, a))}
    for k in BUDGETS:
        rows = budget_subsets(k, True, rng)
        assert rows.shape[1] == k and all(len(set(r)) == k and {rev[i] for i in r} == set(r) for r in rows)
        assert all(len(set(r)) == k for r in budget_subsets(k, False, rng))


def test_planted_recency_favours_reversal_and_planted_symmetry_does_not():
    """A linear position trend cancels in a reverse pair. An effect shared by both ends does not.

    The 12/23 rule is about variance. For the second case disagreement is not asserted: with a few
    discrete effect sizes, more variance need not mean more flips across the 0.5 threshold.
    """
    trend = analyze_group(_group(*_noise(weights=(-0.6, -0.2, 0.2, 0.6))))
    ends = analyze_group(_group(*_noise(weights=(0.6, -0.6, -0.6, 0.6))))
    assert trend["row"]["odd_share"] > 0.8 and trend["effects"]["disagreement"].mean() < -0.02
    assert ends["row"]["odd_share"] < 0.2
    assert (ends["total"] - ends["odd"]).mean() > ends["total"].mean() * 11 / 23
    best = min(trend["pairings"], key=lambda r: r["disagreement"])
    assert best["reversal"]


def test_margin_model_matches_gaussian_orders():
    r = analyze_group(_group(*_noise(n=2000, noise=0.5)))["row"]
    for m, col in (("single", "dis_single"), ("random_pair", "dis_random"), ("reverse_pair", "dis_reverse")):
        assert r[f"predicted_dis_{m}"] == pytest.approx(r[col], abs=0.02)


def test_intervals_cover_estimate_and_widen_with_set_variation():
    def cell(weight):
        groups = [_group(*_noise(weights=(0, 0, 0, weight(s)), seed=1), seed=s) for s in range(4)]
        return compute(groups, 300)["cells"].iloc[0]

    same, varied = cell(lambda s: 0.5), cell(lambda s: 0.3 * s)
    for c in (same, varied):
        assert c.disagreement_lo <= c.disagreement_diff_pp <= c.disagreement_hi
    assert varied.odd_share_hi - varied.odd_share_lo > same.odd_share_hi - same.odd_share_lo


def test_write_synthesis_end_to_end(tmp_path):
    settings = {"bootstrap_replicates": 50, "bootstrap_seed": 1, "tie_label": 0, "analysis_version": "t"}
    task = {"tag": "cola", "label_names": ["unacceptable", "acceptable"]}
    demos = {c: {"id": c, "label": LETTER_CLASS[c], "text_sha256": "0"} for c in "ABCD"}
    for j, (profile, t, shots) in enumerate([("core", None, 4), ("deep", None, 4), ("core", task, 8),
                                             ("fixture", None, 4)]):
        scope = scope_for(profile, t, shots)
        groups = [_group(*_noise(weights=(0, 0, 0, .5), seed=s), seed=s, demo_index=s, demos=demos, model_revision="r",
                         precision="float32", fingerprint=f"{t and t['tag']}-{shots}-{s}") for s in range(2 + (j == 1))]
        out = tmp_path / "analysis" / f"{scope['prefix']}{profile}"
        manifest = {"profile": profile, "models": ["m/a"], "query_split": "evaluation", "labels": ["a", "b"]}
        write_analysis(out, groups, settings, scope, manifest, 60)
        build_replay_bundle(out / "replay.zip", groups, settings, scope, out, 60)
    t = write_synthesis(tmp_path, tmp_path / "syn", replicates=100)
    cells = t["cells"].set_index(["dataset", "shots"])
    assert len(cells) == 2  # the fixture bundle is ignored
    assert cells.loc[("sst2", 4), "n_sets"] == 3  # core sets are contained in deep, not counted twice
    verify_sums(tmp_path / "syn")
    assert len(json.loads((tmp_path / "syn" / "runs.json").read_text())) == 5
    assert len(list((tmp_path / "syn" / "figures").glob("*.pdf"))) == 5
    tests = pd.read_csv(tmp_path / "syn" / "tables" / "tests.csv")
    assert set(tests.id) == {"H1", "H2", "H3", "H4", "A5", "X1", "X2", "X3", "X4"}  # H5 needs the 1.5B model
    values = (tmp_path / "syn" / "values.tex").read_text()
    assert f"val@sst2/a/4/odd\\endcsname{{{100 * cells.loc[('sst2', 4), 'odd_share']:.1f}}}" in values
    assert "val@test/X1/2/n\\endcsname{5}" in values and "nan" not in values.split("val@test/H2")[0]
    assert (tmp_path / "syn" / "cells.tex").read_text().count("SST-2") == 1
