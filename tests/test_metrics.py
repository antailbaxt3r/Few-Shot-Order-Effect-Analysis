from itertools import combinations

import numpy as np
import pytest

from order_effect.analysis import compute_tables, scope_for
from order_effect.methods import candidate_probabilities
from order_effect.metrics import (
    bootstrap_indices,
    bootstrap_interval,
    method_stats,
    pair_disagreement,
    position_effects,
    predict_positive,
    recency_effect,
)
from order_effect.prompts import LETTER_CLASS, ORDERS


def test_disagreement_values():
    assert pair_disagreement(np.array([0.0, 1.0])).tolist() == [0.0, 0.0]
    assert pair_disagreement(0.5) == 0.5
    assert pair_disagreement(0.25) == 0.375


def test_tie_rule():
    assert predict_positive(np.array([0.5, 0.5000001, 0.4999])).tolist() == [False, True, False]


def test_tiny_regression_example():
    """One positive review, three orders with p = 0.1, 0.6, 0.7."""
    P = np.array([[0.1], [0.6], [0.7]])
    pairs = np.array(list(combinations(range(3), 2)))
    cand = candidate_probabilities(P, pairs)
    assert np.allclose(cand[:, 0], [0.35, 0.40, 0.65])
    st = method_stats([cand], np.array([1]))
    assert np.isclose(st.candidate_accuracy.mean(), 1 / 3)
    collapsed = method_stats([P.mean(axis=0, keepdims=True)], np.array([1]))  # the aggregation bug
    assert collapsed.candidate_accuracy.mean() == 0.0


def test_exact_pair_expectation_by_hand():
    P = np.array([[0.9, 0.2], [0.4, 0.6], [0.7, 0.45], [0.3, 0.8]])
    y = np.array([1, 0])
    pairs = list(combinations(range(4), 2))
    hand_acc = np.mean([[((P[i, n] + P[j, n]) / 2 > 0.5) == (y[n] == 1) for n in range(2)] for i, j in pairs])
    hand_q = [np.mean([(P[i, n] + P[j, n]) / 2 > 0.5 for i, j in pairs]) for n in range(2)]
    st = method_stats([candidate_probabilities(P, np.array(pairs))], y)
    assert np.isclose(st.candidate_accuracy.mean(), hand_acc)
    assert np.isclose(st.disagreement.mean(), np.mean([2 * q * (1 - q) for q in hand_q]))
    assert np.isclose(st.review_accuracy.mean(), hand_acc)


def test_chunking_does_not_change_stats():
    rng = np.random.default_rng(0)
    P = rng.uniform(size=(5, 7))
    y = rng.integers(0, 2, 7)
    whole = method_stats([P], y)
    split = method_stats([P[:2], P[2:]], y)
    for a, b in zip(whole.__dict__.values(), split.__dict__.values()):
        assert np.allclose(a, b)


def test_recency_and_positions():
    orders = list(ORDERS)
    last = np.array([LETTER_CLASS[o[-1]] for o in orders])
    P = np.where(last == 1, 0.8, 0.3)[:, None] * np.ones((1, 3))
    assert np.allclose(recency_effect(P, last), 0.5)
    eff = position_effects(P, orders, LETTER_CLASS)
    assert eff.shape == (4, 3) and np.allclose(eff[3], 0.5)
    # fixing the last label changes the other positions: an association, as documented
    assert np.allclose(eff[:3], -0.5 / 3)


def test_bootstrap_identical_methods_zero():
    y = np.array([0, 0, 1, 1, 1])
    idx = bootstrap_indices(y, 500, 1)
    assert bootstrap_interval(np.zeros(5), idx) == (0.0, 0.0, 0.0)


def test_bootstrap_reproducible_and_stratified():
    y = np.array([0] * 4 + [1] * 6)
    a, b = bootstrap_indices(y, 300, 31415), bootstrap_indices(y, 300, 31415)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, bootstrap_indices(y, 300, 1))
    assert np.all(y[a[:, :4]] == 0) and np.all(y[a[:, 4:]] == 1)  # class counts preserved per replicate


def test_bootstrap_sign_and_pairing():
    y = np.array([0, 1] * 10)
    idx = bootstrap_indices(y, 400, 3)
    better = np.full(20, 2.0)
    est, lo, hi = bootstrap_interval(better, idx)
    assert est == 2.0 and lo == hi == 2.0
    a = np.linspace(0, 1, 20)
    est, lo, hi = bootstrap_interval(a + 1.0 - a, idx)  # paired difference of shifted copies
    assert np.isclose(est, 1.0) and np.isclose(lo, 1.0) and np.isclose(hi, 1.0)


def _group(Z, seed=1, index=0, y=None):
    n = Z.shape[1]
    return {"model": "m", "demo_seed": seed, "demo_index": index, "query_ids": [f"q{i}" for i in range(n)],
            "Z": Z, "b": np.zeros(24), "y": np.array([0, 1] * (n // 2)) if y is None else y,
            "fingerprint": "fp"}


def test_paired_effects_units_and_identity():
    rng = np.random.default_rng(5)
    tables = compute_tables([_group(rng.normal(size=(24, 10)))],
                            {"bootstrap_replicates": 200, "bootstrap_seed": 31415}, scope_for("fixture"))
    e = tables["paired_effects"]
    assert set(e.units) == {"percentage points"}
    cal = e[(e.comparison == "calibrated - single")]  # b = 0 so calibrated == single
    assert np.allclose(cal[["estimate", "lower", "upper"]].to_numpy(), 0.0)
    primary = e[e.primary]
    assert set(primary.comparison) == {"reverse_pair - random_pair"} and set(primary.metric) == {"accuracy",
                                                                                                 "disagreement"}
    s = tables["summary"].set_index("method")
    assert s.loc["full_ensemble", "disagreement"] == 0.0
    assert s.loc["random_four", "candidates"] == 10626


def test_sets_must_share_reviews():
    rng = np.random.default_rng(0)
    g1, g2 = _group(rng.normal(size=(24, 4))), _group(rng.normal(size=(24, 4)), seed=2, index=1)
    g2["y"] = np.array([1, 0, 1, 0])
    with pytest.raises(ValueError, match="same reviews"):
        compute_tables([g1, g2], {"bootstrap_replicates": 10, "bootstrap_seed": 1}, scope_for("fixture"))
