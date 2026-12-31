"""Incremental fixed-correspondence screening using nested boxes and covering balls.

This benchmark takes float64 bounds. Its mathematical certificates assume exact
arithmetic. Features must come from the same fixed vertex-disjoint matchings
and poses must all be in one coordinate frame, using a common distance scale.
"""
from dataclasses import dataclass
from operator import index

import numpy as np

from benchmarks.online_index import upper


@dataclass(eq=False)
class Node:
    low: np.ndarray
    high: np.ndarray
    center: int
    radius: float
    count: int
    # Leaf entries are model IDs. Internal entries are child nodes.
    entries: list
    leaf: bool


def frame_distance(x, y, d):
    """Fixed-pose distance sqrt(mean(z/(1+z))), z = squared separation / d²."""
    delta = (x - y) / d
    z = np.einsum("...ij,...ij->...i", delta, delta)
    return np.sqrt((z / (1 + z)).mean(axis=-1))


class Hierarchy:
    """All modes share the same topology. A fixed fanout keeps leaf depths equal.

    The caller owns the arrays and fills each row before querying or inserting
    it. An inserted row must remain unchanged. Query returns leaf candidate IDs,
    bulk-accepted IDs, number of bulk rejects, and number of tested nodes.
    """
    fanout = 8

    def __init__(self, capacity, features, poses, d, tau, mode):
        self.capacity = index(capacity)
        if self.capacity < 2 or mode not in ("box", "metric", "hybrid"):
            raise ValueError("need capacity >= 2 and box, metric, or hybrid mode")
        if not np.isfinite(d) or d <= 0 or not 0 <= tau <= 1:
            raise ValueError("need a finite positive scale and cutoff in [0, 1]")
        if (features.ndim != 3 or poses.ndim != 3 or poses.shape[2] != 3
                or len(features) != len(poses) or poses.shape[1] < 2
                or min(features.shape[1:]) < 1 or 2 * features.shape[2] > poses.shape[1]):
            raise ValueError("incompatible features (N,K,E) and poses (N,L,3)")
        self.features = features
        self.poses = poses
        self.length = poses.shape[1]
        self.d = float(d)
        self.tau = float(tau)
        self.threshold_distance = np.sqrt(1 - self.tau)
        self.box_test = mode != "metric"
        self.metric_test = mode != "box"
        self.root = None
        self.present = np.zeros(len(features), dtype=bool)

    @staticmethod
    def _ids(node):
        if node.leaf:
            yield from node.entries
        else:
            for child in node.entries:
                yield from Hierarchy._ids(child)

    def _node(self, entries, leaf):
        if leaf:
            points = self.features[entries]
            low, high = points.min(axis=0), points.max(axis=0)
            members = entries
        else:
            low = np.minimum.reduce([child.low for child in entries])
            high = np.maximum.reduce([child.high for child in entries])
            members = [i for child in entries for i in self._ids(child)]
        center = members[0]
        radius = 0.
        if self.metric_test:
            # A real model near the feature-box midpoint supplies the center.
            midpoint = low + (high - low) / 2
            nearest = np.abs(self.features[members] - midpoint).sum(axis=(1, 2)).argmin()
            center = members[nearest]
            radius = float(frame_distance(self.poses[members], self.poses[center], self.d).max())
        return Node(low, high, center, radius, len(members), entries, leaf)

    def _insert(self, node, i):
        value = self.features[i]
        np.minimum(node.low, value, out=node.low)
        np.maximum(node.high, value, out=node.high)
        if self.metric_test:
            distance = frame_distance(self.poses[i], self.poses[node.center], self.d)
            node.radius = max(node.radius, float(distance))
        node.count += 1
        if node.leaf:
            node.entries.append(i)
            if len(node.entries) <= self.capacity:
                return
            keys = self.features[node.entries]
        else:
            child = min(node.entries, key=lambda c: (
                np.maximum(np.maximum(c.low - value, value - c.high), 0).sum(), c.count))
            split = self._insert(child, i)
            if split is None:
                return
            slot = node.entries.index(child)
            node.entries[slot:slot+1] = split
            if len(node.entries) <= self.fanout:
                return
            keys = np.stack([c.low + (c.high - c.low) / 2 for c in node.entries])
        axis = np.ptp(keys, axis=0).argmax()
        order = np.argsort(keys.reshape(len(keys), -1)[:, axis], kind="stable")
        middle = len(order) // 2
        return [self._node([node.entries[k] for k in part], node.leaf)
                for part in (order[:middle], order[middle:])]

    def insert(self, i):
        i = index(i)
        if not 0 <= i < len(self.present) or self.present[i]:
            raise ValueError("expected a new model ID inside the pool")
        if not np.isfinite(self.features[i]).all() or not np.isfinite(self.poses[i]).all():
            raise ValueError("expected finite features and poses")
        if self.root is None:
            self.root = self._node([i], True)
        else:
            split = self._insert(self.root, i)
            if split is not None:
                self.root = self._node(split, False)
        self.present[i] = True

    def check_invariants(self):
        """Exhaustively verify the current index, outside timed runs."""
        def check(node):
            if node.leaf:
                ids = list(node.entries)
                assert 1 <= len(ids) <= self.capacity
                depth = 0
            else:
                assert 2 <= len(node.entries) <= self.fanout
                children = [check(child) for child in node.entries]
                assert len({depth for _, depth in children}) == 1
                ids = [i for members, _ in children for i in members]
                depth = children[0][1] + 1
            assert node.count == len(ids)
            assert node.center in ids
            np.testing.assert_array_equal(node.low, self.features[ids].min(axis=0))
            np.testing.assert_array_equal(node.high, self.features[ids].max(axis=0))
            if self.metric_test:
                radii = frame_distance(self.poses[ids], self.poses[node.center], self.d)
                assert np.all(radii <= node.radius)
            return ids, depth

        members = [] if self.root is None else check(self.root)[0]
        np.testing.assert_array_equal(sorted(members), np.flatnonzero(self.present))

    def query(self, i):
        i = index(i)
        if not 0 <= i < len(self.present):
            raise ValueError("query ID outside the pool")
        value, pose = self.features[i], self.poses[i]
        candidates, accepted = [], []
        rejected = visited = 0
        level = [] if self.root is None else [self.root]
        while level:
            visited += len(level)
            if self.box_test:
                low = np.stack([n.low for n in level])
                high = np.stack([n.high for n in level])
                gap = np.maximum(np.maximum(low - value, value - high), 0)
                keep = upper(gap, self.d, self.length) >= self.tau
                rejected += sum(n.count for n, kept in zip(level, keep) if not kept)
                level = [n for n, kept in zip(level, keep) if kept]
            if self.metric_test and level:
                centers = [n.center for n in level]
                radii = np.array([n.radius for n in level])
                # rho <= D <= fixed-frame distance. Triangle inequalities extend
                # both representative bounds to every descendant of the node.
                proxy_upper = upper(np.abs(self.features[centers] - value), self.d, self.length)
                far = np.sqrt(1 - proxy_upper) - radii > self.threshold_distance
                near = frame_distance(self.poses[centers], pose, self.d) + radii <= self.threshold_distance
                remaining = []
                for node, skip, take in zip(level, far, near):
                    if skip:
                        rejected += node.count
                    elif take:
                        accepted.extend(self._ids(node))
                    else:
                        remaining.append(node)
                level = remaining
            children = []
            for node in level:
                if node.leaf:
                    candidates.extend(node.entries)
                else:
                    children.extend(node.entries)
            level = children
        return (np.asarray(candidates, dtype=np.intp), np.asarray(accepted, dtype=np.intp),
                rejected, visited)
