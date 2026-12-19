"""Accuracy, stability, confidence, recency and the paired bootstrap.

Decision rule: predict positive exactly when p > 0.5 (a tie predicts negative).

For one method and one demonstration set with C candidates and N reviews:
    candidate accuracy   a_c = mean_n [ pred(c, n) == y_n ]
    q_n                  fraction of candidates predicting positive on review n
    disagreement_n       2 q_n (1 - q_n): probability that two candidates drawn
                         independently with replacement disagree on review n
    expected accuracy_n  fraction of candidates correct on review n
    prob SD_n            population SD over candidates of the probability
    Brier_n              mean over candidates of (p - y_n)^2
Set-level values average these over reviews (or over candidates for accuracy;
both give the same mean). Study-level values average sets equally.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


def predict_positive(p: np.ndarray) -> np.ndarray:
    """Hard decision with the fixed tie rule: positive iff p > 0.5."""
    return np.asarray(p) > 0.5


def pair_disagreement(q: np.ndarray) -> np.ndarray:
    """P(two independent draws disagree) for a positive-vote fraction q."""
    q = np.asarray(q, dtype=np.float64)
    return 2.0 * q * (1.0 - q)


@dataclass
class MethodStats:
    """Per-candidate and per-review statistics of one method on one set."""
    candidate_accuracy: np.ndarray  # [C]
    review_accuracy: np.ndarray     # [N] expected accuracy per review
    q: np.ndarray                   # [N] fraction of candidates predicting positive
    prob_sd: np.ndarray             # [N]
    brier: np.ndarray               # [N]

    @property
    def disagreement(self) -> np.ndarray:
        return pair_disagreement(self.q)

    def summary(self) -> dict:
        acc = self.candidate_accuracy
        return {"candidates": int(acc.size), "accuracy": float(acc.mean()), "accuracy_sd": float(acc.std(ddof=0)),
                "accuracy_min": float(acc.min()), "accuracy_max": float(acc.max()),
                "accuracy_range": float(acc.max() - acc.min()),
                "disagreement": float(self.disagreement.mean()),
                "any_flip": float(np.mean((self.q > 0) & (self.q < 1))),
                "predicted_positive": float(self.q.mean()), "prob_sd": float(self.prob_sd.mean()),
                "brier": float(self.brier.mean())}


def method_stats(chunks: Iterable[np.ndarray], y: np.ndarray) -> MethodStats:
    """Accumulate statistics over candidate-probability chunks of shape [c, N].

    Metrics are computed for each candidate and then averaged. Averaging the
    probabilities of all candidates first would collapse every method into the
    full ensemble, which is the aggregation bug this design avoids.
    """
    y = np.asarray(y)
    n = y.size
    accs, count = [], 0
    correct = np.zeros(n)
    positive = np.zeros(n)
    s1, s2, brier = np.zeros(n), np.zeros(n), np.zeros(n)
    for P in chunks:
        P = np.asarray(P, dtype=np.float64)
        pred = predict_positive(P)
        hit = pred == (y == 1)
        accs.append(hit.mean(axis=1))
        correct += hit.sum(axis=0)
        positive += pred.sum(axis=0)
        s1 += P.sum(axis=0)
        s2 += (P * P).sum(axis=0)
        brier += ((P - y) ** 2).sum(axis=0)
        count += P.shape[0]
    mean = s1 / count
    var = np.maximum(s2 / count - mean ** 2, 0.0)
    return MethodStats(np.concatenate(accs), correct / count, positive / count, np.sqrt(var), brier / count)


def recency_effect(P: np.ndarray, last_class: np.ndarray) -> np.ndarray:
    """Per review: mean P over the 12 orders ending in a positive demo minus the
    mean over the 12 ending in a negative demo. An association, not a causal
    effect: fixing the last label constrains the other positions."""
    last_class = np.asarray(last_class)
    return P[last_class == 1].mean(axis=0) - P[last_class == 0].mean(axis=0)


def position_effects(P: np.ndarray, orders: list[str], letter_class: dict) -> np.ndarray:
    """[4, N]: for each position k, mean P with a positive demo at k minus mean P
    with a negative demo at k (12 orders each)."""
    rows = []
    for k in range(4):
        cls = np.array([letter_class[o[k]] for o in orders])
        rows.append(P[cls == 1].mean(axis=0) - P[cls == 0].mean(axis=0))
    return np.array(rows)


def bootstrap_indices(y: np.ndarray, replicates: int, seed: int) -> np.ndarray:
    """[B, N] review indices resampled with replacement within each true class.

    The same matrix is applied to every method and set, so paired differences
    stay paired and each replicate keeps the original class counts.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    blocks = []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        blocks.append(members[rng.integers(0, members.size, size=(replicates, members.size))])
    return np.concatenate(blocks, axis=1)


def bootstrap_interval(values: np.ndarray, indices: np.ndarray) -> tuple[float, float, float]:
    """(estimate, 2.5th percentile, 97.5th percentile) of the mean of per-review values."""
    values = np.asarray(values, dtype=np.float64)
    means = values[indices].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)
