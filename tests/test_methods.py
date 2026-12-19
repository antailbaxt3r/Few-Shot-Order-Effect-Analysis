import numpy as np

from order_effect.methods import (
    ALL_PAIRS,
    METHODS,
    NONREVERSE_PAIRS,
    OPPOSITE_ENDPOINT_REVERSE,
    REVERSE_PAIRS,
    SAME_ENDPOINT_REVERSE,
    calibrate,
    candidate_chunks,
    candidate_count,
    order_groups,
    stable_sigmoid,
)


def logit(p):
    return np.log(p / (1 - p))


def test_calibration_cases():
    Z = np.array([[logit(0.8)], [logit(0.3)]])
    assert np.allclose(calibrate(Z, np.zeros(2)), stable_sigmoid(Z))           # equal prior: unchanged
    assert np.isclose(calibrate(Z[:1], np.array([logit(0.8)]))[0, 0], 0.5)     # p = prior -> 0.5
    assert np.isclose(calibrate(Z[:1], np.array([logit(0.5)]))[0, 0], 0.8)     # neutral prior keeps 0.8
    extreme = calibrate(np.array([[800.0, -800.0]]), np.array([-800.0]))
    assert np.all(np.isfinite(extreme)) and extreme[0, 0] == 1.0


def test_calibration_equals_divide_and_renormalize():
    p, q = 0.7, 0.6
    ratio = (p / q) / (p / q + (1 - p) / (1 - q))
    assert np.isclose(calibrate(np.array([[logit(p)]]), np.array([logit(q)]))[0, 0], ratio)


def test_reverse_pairs():
    orders, reverse, pairs = order_groups()
    covered = sorted(i for pair in reverse for i in pair)
    assert len(reverse) == 12 and covered == list(range(24))
    for i, j in reverse:
        assert orders[i][::-1] == orders[j] and orders[j][::-1] == orders[i]  # involution
    assert len(set(pairs)) == len(ALL_PAIRS) == 276
    assert set(REVERSE_PAIRS) <= set(ALL_PAIRS)
    assert len(NONREVERSE_PAIRS) == 264
    assert len(SAME_ENDPOINT_REVERSE) == 4 and len(OPPOSITE_ENDPOINT_REVERSE) == 8


def test_candidate_counts():
    for method in METHODS:
        rows = np.concatenate(list(candidate_chunks(method)))
        assert len(rows) == candidate_count(method)
        assert len({tuple(r) for r in rows}) == len(rows)
    four = np.concatenate(list(candidate_chunks("random_four", chunk=1000)))
    assert len(four) == 10_626 and all(len(set(r)) == 4 for r in four[:50])
