"""Calibration and the ensembling methods, all built from cached scores.

Notation for one model and one demonstration set:
    Z  [24, N]  log odds log p(positive) - log p(negative) per order and review
    P  [24, N]  sigmoid(Z), probability of " positive" among the two answers
    b  [24]     log odds of the content-free query "N/A" for each order

Every method is a list of *candidates*. A candidate is a set of order indices
whose probabilities are averaged for each review: a single order (size 1), a
pair (size 2), four orders, or all 24. Metrics are computed per candidate and
then averaged over candidates, which equals the expectation of deploying the
method with a uniformly chosen candidate.
"""
from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations

import numpy as np

from .prompts import ORDERS, order_metadata


def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)) without overflow for large |x|."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def calibrate(Z: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Contextual calibration (Zhao et al., 2021), binary, one content-free input.

    With p_c the class probabilities for a review and q_c those for "N/A",
    the calibrated distribution is p_c / q_c renormalized. In log odds this is
    Z - b, so the calibrated positive probability is sigmoid(Z - b).
    """
    return stable_sigmoid(np.asarray(Z, np.float64) - np.asarray(b, np.float64)[:, None])


def order_groups() -> tuple[list[str], list[tuple[int, int]], list[tuple[int, int]]]:
    """Orders, the 12 (order, reverse) index pairs, and all 276 unordered pairs."""
    orders = list(ORDERS)
    index = {o: i for i, o in enumerate(orders)}
    reverse = [(i, index[o[::-1]]) for i, o in enumerate(orders) if i < index[o[::-1]]]
    pairs = list(combinations(range(len(orders)), 2))
    return orders, reverse, pairs


_ORDERS, REVERSE_PAIRS, ALL_PAIRS = order_groups()
NONREVERSE_PAIRS = [p for p in ALL_PAIRS if p not in set(REVERSE_PAIRS)]
SAME_ENDPOINT_REVERSE = [p for p in REVERSE_PAIRS if order_metadata(_ORDERS[p[0]])["same_endpoints"]]
OPPOSITE_ENDPOINT_REVERSE = [p for p in REVERSE_PAIRS if not order_metadata(_ORDERS[p[0]])["same_endpoints"]]

# name -> (prompt evaluations per review at deployment, uses calibrated P, description)
METHODS = {
    "single": (1, False, "one order"),
    "calibrated": (1, True, "one order, contextual calibration (+1 cached N/A query per order)"),
    "random_pair": (2, False, "mean of two distinct uniformly chosen orders (all 276 pairs)"),
    "reverse_pair": (2, False, "mean of an order and its reverse (12 pairs)"),
    "nonreverse_pair": (2, False, "sensitivity: the 264 pairs that are not reverses"),
    "random_four": (4, False, "mean of four distinct orders (all 10,626 sets)"),
    "full_ensemble": (24, False, "mean of all 24 orders"),
}
PRIMARY_METHODS = ("single", "calibrated", "random_pair", "reverse_pair", "random_four", "full_ensemble")


def candidate_count(method: str, n_orders: int = 24) -> int:
    from math import comb
    return {"single": n_orders, "calibrated": n_orders, "random_pair": comb(n_orders, 2),
            "reverse_pair": n_orders // 2, "nonreverse_pair": comb(n_orders, 2) - n_orders // 2,
            "random_four": comb(n_orders, 4), "full_ensemble": 1}[method]


def candidate_chunks(method: str, chunk: int = 2048) -> Iterator[np.ndarray]:
    """Yield [c, k] arrays of order indices, one row per candidate, in chunks."""
    if method in ("single", "calibrated"):
        yield np.arange(24)[:, None]
    elif method == "random_pair":
        yield np.array(ALL_PAIRS)
    elif method == "reverse_pair":
        yield np.array(REVERSE_PAIRS)
    elif method == "nonreverse_pair":
        yield np.array(NONREVERSE_PAIRS)
    elif method == "full_ensemble":
        yield np.arange(24)[None, :]
    elif method == "random_four":
        it = combinations(range(24), 4)
        while True:
            block = [c for _, c in zip(range(chunk), it)]
            if not block:
                return
            yield np.array(block)
    else:
        raise KeyError(f"unknown method {method!r}")


def candidate_probabilities(P: np.ndarray, index_rows: np.ndarray) -> np.ndarray:
    """[c, N] probabilities: each candidate's mean over its orders' probabilities."""
    return P[index_rows].mean(axis=1)


def method_matrix(P: np.ndarray, Pcal: np.ndarray, method: str) -> Iterator[np.ndarray]:
    """Candidate probability chunks for ``method`` (calibrated uses Pcal)."""
    source = Pcal if METHODS[method][1] else P
    for rows in candidate_chunks(method):
        yield candidate_probabilities(source, rows)
