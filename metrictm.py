"""Float64 reference for fixed correspondence. Poses act on row vectors."""
import numpy as np


def coordinates(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError('expected a nonempty finite (L,3) array')
    return x


def residuals(x, y):
    x, y = coordinates(x), coordinates(y)
    if x.shape != y.shape:
        raise ValueError('fixed correspondence requires equal lengths')
    return x - y


def squared_scaled(x, y, d0):
    if not np.isfinite(d0) or d0 <= 0:
        raise ValueError('d0 must be positive and finite')
    return np.sum((residuals(x, y) / d0)**2, axis=1)


def score(x, y, d0):
    return np.mean(1 / (1 + squared_scaled(x, y, d0)))


def fit(x, y, weights=None):
    residuals(x, y)
    cx, cy = (np.average(z, axis=0, weights=weights) for z in (x, y))
    a, b = x - cx, y - cy
    u, _, vt = np.linalg.svd((a if weights is None else a * weights[:, None]).T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return a @ (u @ vt) + cy


def refine(x, y, d0, pose, iterations=10):
    best = score(pose, y, d0)
    for _ in range(iterations):
        weights = (1 + squared_scaled(pose, y, d0))**-2
        pose = fit(x, y, weights)
        candidate = score(pose, y, d0)
        improvement = candidate - best
        best = max(best, candidate)
        if improvement <= 1e-10:
            break
    return best


def two_point_penalty(s):
    s = np.asarray(s, dtype=float)
    if np.any(s < 0) or not np.isfinite(s).all():
        raise ValueError('scaled distance differences must be finite and nonnegative')
    small = s <= 2 / np.sqrt(3)
    w = np.empty_like(s)
    a = s[small]**2
    w[small] = 2*a / (4+a)
    # Use reciprocal s to avoid overflow for distant pairs.
    q = 1 / s[~small]
    p = 2*q*q / (1 + 2*q*q + np.hypot(1, 2*q))
    w[~small] = (1-2*p) / (1-p)
    return w


def matching_features(x, matchings):
    return np.linalg.norm(x[matchings[:,:,0]] - x[matchings[:,:,1]], axis=-1)


def matching_upper(a, b, length, d0):
    # Each feature row must represent a vertex-disjoint matching of the same sites.
    return 1 - np.max(two_point_penalty(abs(a-b)/d0).sum(axis=1)) / length


def pivot_bounds(x, y):
    """Rows (lower,upper) bound the optimal score to each common pivot."""
    for v in (x, y):
        if v.ndim != 2 or v.shape[1] != 2 or not len(v) or not np.isfinite(v).all():
            raise ValueError('invalid pivot intervals')
        if np.any((v < 0) | (v > 1)) or np.any(v[:,0] > v[:,1]):
            raise ValueError('invalid pivot interval endpoints')
    if x.shape != y.shape:
        raise ValueError('pivot sets differ')
    bx, ax = np.sqrt(1-x).T
    by, ay = np.sqrt(1-y).T
    low = max(0, np.max(ax-by), np.max(ay-bx))
    high = min(1, np.min(bx+by))
    return 1-high**2, 1-low**2
