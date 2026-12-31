"""Degree-constrained two-site shortfalls for a fixed residue edge set."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from metrictm import two_point_penalty


@dataclass
class Certificate:
    """Selected edge indices and twice their weight (1 or 2)."""
    ids: np.ndarray
    twice: np.ndarray

    def shortfall(self, penalties):
        return np.dot(self.twice, penalties[self.ids]) / 2


class EdgeSet:
    def __init__(self, length, edges):
        self.length = int(length)
        raw = np.asarray(edges)
        if raw.dtype.kind not in "iu":
            raise ValueError("edges must be integer site indices")
        self.edges = np.array(raw, dtype=np.intp, copy=True)
        if (self.length < 1 or self.edges.ndim != 2 or self.edges.shape[1] != 2
                or np.any(self.edges < 0) or np.any(self.edges >= length)
                or np.any(self.edges[:, 0] >= self.edges[:, 1])):
            raise ValueError("expected edges 0 <= i < j < length")
        left, right = self.edges.T
        self.lookup = np.full((length, length), -1, dtype=np.intp)
        ids = np.arange(len(self.edges))
        self.lookup[left, right] = self.lookup[right, left] = ids
        if not np.array_equal(self.lookup[left, right], ids):
            raise ValueError("duplicate edge")
        self.edges.setflags(write=False)

    def features(self, coords):
        left, right = self.edges.T
        return np.linalg.norm(coords[..., left, :] - coords[..., right, :], axis=-1)

    def greedy(self, penalties):
        available = np.ones(self.length, dtype=bool)
        pairs = []
        for k in np.argsort(-penalties, kind="stable"):
            i, j = self.edges[k]
            if available[i] and available[j]:
                available[i] = available[j] = False
                pairs.append(k)
                if len(pairs) == self.length // 2:
                    break
        return Certificate(np.asarray(pairs, dtype=np.intp), np.full(len(pairs), 2, dtype=np.int8))

    def fractional(self, penalties):
        """Full fractional optimum on this graph by symmetric assignment lifting.

        Missing edges and diagonal entries have weight zero. Dropping them from
        the returned permutation leaves a feasible vector on the original graph.
        """
        costs = np.zeros((self.length, self.length))
        left, right = self.edges.T
        costs[left, right] = costs[right, left] = penalties
        rows, cols = linear_sum_assignment(costs, maximize=True)
        selected = self.lookup[rows, cols]
        ids, twice = np.unique(selected[selected >= 0], return_counts=True)
        return Certificate(ids, twice.astype(np.int8))


def full_edges(length):
    return np.column_stack(np.triu_indices(length, k=1))


def sparse_edges(length, n_models, seed):
    """Union of the eight feature matchings used by the manuscript test42 screen."""
    rng = np.random.default_rng(seed)
    rng.integers(n_models)  # The same generator first selected the shared reference.
    matchings = [rng.permutation(length)[:2*(length//2)].reshape(-1, 2) for _ in range(8)]
    return np.unique(np.sort(np.concatenate(matchings), axis=1), axis=0)


def upper_bound(length, cert, penalties):
    return 1 - cert.shortfall(penalties) / length


def penalties_for(a, b, d):
    return two_point_penalty(np.abs(a-b) / d)
