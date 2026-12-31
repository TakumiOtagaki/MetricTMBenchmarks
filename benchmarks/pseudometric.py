"""Pose-free lower bounds for fixed-correspondence traces (float64)."""
import operator

import numpy as np

from metrictm import two_point_penalty


class MatchingGeometry:
    """One fixed scale and fixed disjoint-edge matchings for an ensemble.

    A feature vector contains the segment lengths of the shared, sorted edge
    list, in angstroms. The final axis always indexes those distinct edges.
    Preceding axes are model or query batch axes and follow NumPy broadcasting.
    """

    def __init__(self, length, d, matchings):
        self.length = operator.index(length)
        self.d = float(d)
        if self.length < 1 or not np.isfinite(self.d) or self.d <= 0:
            raise ValueError("expected positive length and finite positive scale")

        groups = []
        for matching in matchings:
            edges = np.asarray(matching)
            if edges.shape == (0,):
                edges = np.empty((0, 2), dtype=int)
            if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
                raise ValueError("a matching must contain pairs of integer site indices")
            if np.any(edges < 0) or np.any(edges >= self.length):
                raise ValueError("site index outside the trace")
            if len(np.unique(edges)) != edges.size:
                raise ValueError("edges within a matching must have distinct endpoints")
            groups.append([tuple(sorted(map(int, edge))) for edge in edges])
        if not groups:
            raise ValueError("provide at least one matching (it may be empty)")

        distinct = sorted({edge for group in groups for edge in group})
        edge_index = {edge: i for i, edge in enumerate(distinct)}
        self.edges = np.asarray(distinct, dtype=int).reshape(-1, 2)
        self.edges.setflags(write=False)
        self._groups = [np.asarray([edge_index[e] for e in group], dtype=int)
                        for group in groups]

    def features(self, coords):
        coords = np.asarray(coords, dtype=float)
        if coords.shape[-2:] != (self.length, 3) or not np.isfinite(coords).all():
            raise ValueError("expected finite (..., length, 3) coordinates")
        left, right = self.edges.T
        with np.errstate(over="ignore"):
            lengths = np.hypot.reduce(coords[..., left, :] - coords[..., right, :], axis=-1)
        if not np.isfinite(lengths).all():
            raise ValueError("segment length exceeds the float64 range")
        return lengths

    def _lengths(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape[-1:] != (len(self.edges),):
            raise ValueError("features must end with this geometry's edge axis")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("segment lengths must be finite and nonnegative")
        return values

    def _from_gaps(self, gaps):
        with np.errstate(over="ignore"):
            scaled = np.minimum(gaps / self.d, np.finfo(float).max)
        # Compute sqrt(w) directly on the equal-split branch: squaring a
        # tiny but representable gap first could silently erase the distance.
        small = scaled <= 2 / np.sqrt(3)
        roots = np.empty_like(scaled)
        roots[small] = scaled[small] * (np.sqrt(2) / np.hypot(2, scaled[small]))
        roots[~small] = np.sqrt(two_point_penalty(scaled[~small]))
        best = np.zeros(gaps.shape[:-1])
        for indices in self._groups:
            if indices.size:
                norm = np.hypot.reduce(roots[..., indices], axis=-1)
                best = np.maximum(best, norm)
        return best / np.sqrt(self.length)

    def distance(self, a, b):
        """Maximum matching pseudometric rho on cached segment lengths."""
        return self._from_gaps(np.abs(self._lengths(a) - self._lengths(b)))

    def box_lower_bound(self, query, low, high):
        """Lower bound on rho to every member of a coordinatewise feature box."""
        query, low, high = map(self._lengths, (query, low, high))
        if np.any(low > high):
            raise ValueError("each lower box endpoint must be at most its upper endpoint")
        gap = np.maximum(0, np.maximum(low - query, query - high))
        return self._from_gaps(gap)
