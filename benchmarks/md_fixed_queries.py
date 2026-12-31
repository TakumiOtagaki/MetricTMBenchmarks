"""Compare held-out queries against nested prefixes of a structure pool."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.hierarchical_index import Hierarchy
from benchmarks.online_index import IntervalGroups, upper
from benchmarks.test_split import SEED, fit, refinement, rna_scale, sites


def encode(coords, anchor, edges):
    length = coords.shape[1]
    poses = fit(coords, anchor[None], np.ones((1, length, 1)))
    features = np.linalg.norm(coords[:, edges[:, :, 0]] - coords[:, edges[:, :, 1]], axis=-1)
    return poses, features


def measure(mode, index, poses, features, qp, qf, n, d, tau, open_ids=None, prefix_rows=None):
    latency, found, deferred = [], [], []
    screened = 0
    for j, (pose, value) in enumerate(zip(qp, qf)):
        start = perf_counter()
        if mode == 'scan':
            bound = sites(poses[:n], pose, d).mean(axis=1)
            accept = np.flatnonzero(bound >= tau)
            other = np.flatnonzero(bound < tau)
            screened += n
        else:
            if mode == 'box':
                # Query feature rows start immediately after the maximum database.
                keep, bulk_accept, rejected, _ = index.query(len(poses) - len(qp) + j)
                assert not len(bulk_accept) and len(keep)+rejected == n
            else:
                keep = index.candidates(value, d, poses.shape[1], tau)
            screened += len(keep)
            bound = sites(poses[keep], pose, d).mean(axis=1)
            accept = keep[bound >= tau]
            other = keep[bound < tau]
        high = upper(abs(features[other] - value), d, poses.shape[1])
        found.append(np.sort(accept))
        deferred.append(np.sort(other[high >= tau]))
        latency.append(perf_counter()-start)
    # Verification and digest serialization are outside the timed retrieval.
    if prefix_rows is not None:
        elapsed = np.cumsum(latency)
        for count in sorted({*range(8, len(qp)+1, 8), 1, len(qp)}):
            prefix_rows.append((count, elapsed[count-1]))
    if open_ids is not None:
        open_ids.extend(deferred)
    digest = hashlib.sha256()
    for a, b in zip(found, deferred):
        for ids in (a, b):
            digest.update(np.asarray([len(ids)], dtype='<i8').tobytes())
            digest.update(ids.astype('<i8', copy=False).tobytes())
    return dict(query_s=sum(latency), p50_ms=1000*np.median(latency),
                p95_ms=1000*np.percentile(latency, 95), accepted=sum(map(len, found)),
                unresolved=sum(map(len, deferred)), direct_pairs=screened, sha256=digest.hexdigest())


def fit_report(path, db, queries, open_ids, d, tau, hits=None):
    """Attempt an explicit pose for each deferred pair, outside retrieval timings."""
    counts = dict(deferred=0, kabsch_accepts=0, additional_reweighted_accepts=0)
    weights = np.ones((1, db.shape[1], 1))
    for j, (query, ids) in enumerate(zip(queries, open_ids)):
        counts['deferred'] += len(ids)
        for start in range(0, len(ids), 256):
            x = db[ids[start:start+256]]
            y = np.broadcast_to(query, x.shape)
            initial = sites(fit(x, y, weights), y, d)
            bad = initial.mean(axis=1) < tau
            counts['kabsch_accepts'] += int(np.count_nonzero(~bad))
            block_ids = ids[start:start+256]
            if hits is not None:
                hits.extend((int(i), j, tau, 'kabsch') for i in block_ids[~bad])
            if np.any(bad):
                refined = refinement(x[bad], y[bad], d, initial[bad])
                crossed = refined >= tau
                counts['additional_reweighted_accepts'] += int(np.count_nonzero(crossed))
                if hits is not None:
                    hits.extend((int(i), j, tau, 'reweighted') for i in block_ids[bad][crossed])
    counts['still_unresolved'] = (counts['deferred'] - counts['kabsch_accepts']
                                  - counts['additional_reweighted_accepts'])
    if path is not None:
        with path.open('w') as out:
            writer = csv.DictWriter(out, counts, lineterminator='\n')
            writer.writeheader()
            writer.writerow(counts)
    return counts


def experiment(source, destination, queries=64, repeats=3, tau=.8, split='random',
               final_only=False, molecule=None, fit_output=None, prefix_output=None):
    with np.load(source) as archive:
        recorded = str(archive['molecule']) if 'molecule' in archive else None
        if molecule is None:
            molecule = recorded
        if molecule not in ('protein', 'rna') or (recorded and recorded != molecule):
            raise ValueError('Specify the molecule type of this coordinate pool')
        raw = np.asarray(archive['coords'], dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != 3 or not np.isfinite(raw).all():
        raise ValueError('Expected finite, residue-matched coordinates of shape (N, L, 3)')
    if not 1 <= queries < len(raw) or repeats < 1 or not 0 <= tau <= 1:
        raise ValueError('Need a nonempty database and query set, repeats >= 1 and cutoff in [0, 1]')
    length = raw.shape[1]
    d = (rna_scale(length) if molecule == "rna"
         else max(.5, 1.24*np.cbrt(length-15)-1.8))
    cap = 8
    order = np.random.default_rng(SEED).permutation(len(raw))
    if split == "last-block":
        queries_xyz = raw[-queries:]
        db = raw[np.random.default_rng(SEED).permutation(len(raw)-queries)]
    else:
        queries_xyz, db = raw[order[:queries]], raw[order[queries:]]
    sizes = [len(db)] if final_only else [1000, 3000, 10000, len(db)]
    if sizes != sorted(set(sizes)):
        raise ValueError('Insufficient database for this scaling experiment')
    rng = np.random.default_rng(SEED)
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2) for _ in range(8)])
    poses = np.empty((len(raw), length, 3))
    features = np.empty((len(raw), *edges.shape[:2]))
    start = perf_counter()
    qp, qf = encode(queries_xyz, db[0], edges)
    poses[-queries:], features[-queries:] = qp, qf
    query_preparation = perf_counter()-start
    start = perf_counter()
    groups = IntervalGroups(cap, features)
    group_setup = perf_counter()-start
    start = perf_counter()
    tree = Hierarchy(cap, features, poses, d, tau, 'box')
    tree_setup = perf_counter()-start
    indexes = dict(scan=None, flat=groups, box=tree)
    build = dict(scan=0.0, flat=group_setup, box=tree_setup)
    db_encode_s, old = 0., 0
    open_ids, prefixes = [], []
    with destination.open('w') as out:
        writer = None
        for n in sizes:
            t = perf_counter()
            poses[old:n], features[old:n] = encode(db[old:n], db[0], edges)
            db_encode_s += perf_counter()-t
            for name, index in indexes.items():
                if index is not None:
                    t = perf_counter()
                    for i in range(old, n):
                        index.insert(i)
                    build[name] += perf_counter()-t
            expected = None
            for rep in range(repeats):
                methods = list(indexes)
                for name in methods[rep%3:]+methods[:rep%3]:
                    collect = fit_output and n == len(db) and name == 'scan' and rep == 0
                    prefix_rows = [] if prefix_output else None
                    result = measure(name, indexes[name], poses, features, qp, qf, n, d, tau,
                                     open_ids if collect else None, prefix_rows)
                    if prefix_rows:
                        prefixes.extend((n, name, rep, count, elapsed, build[name])
                                        for count, elapsed in prefix_rows)
                    if expected is None:
                        expected = result['sha256']
                    if expected != result['sha256']:
                        raise AssertionError('Different held-out query results')
                    row = dict(n=n, queries=queries, length=length, tau=tau, seed=SEED,
                               split=split, molecule=molecule, d=d, capacity=cap, mode=name,
                               rep=rep, db_encoding_s=db_encode_s,
                               index_build_s=build[name], query_encoding_s=query_preparation, **result)
                    if writer is None:
                        writer = csv.DictWriter(out, row, lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
            old = n
    if prefix_output:
        with prefix_output.open('w') as out:
            writer = csv.writer(out, lineterminator='\n')
            writer.writerow(('n', 'mode', 'rep', 'queries', 'cumulative_query_s', 'index_build_s'))
            writer.writerows(prefixes)
    if fit_output:
        if len(open_ids) != len(queries_xyz):
            raise ValueError('Missing held-out queries for refinement')
        fit_report(fit_output, db, queries_xyz, open_ids, d, tau)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--queries', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--tau', type=float, default=.8)
    parser.add_argument('--split', choices=['random', 'last-block'], default='random')
    parser.add_argument('--final-only', action='store_true')
    parser.add_argument('--molecule', choices=['rna', 'protein'])
    parser.add_argument('--fit-output', type=Path)
    parser.add_argument('--prefix-output', type=Path)
    args = parser.parse_args()
    experiment(args.source, args.destination, args.queries, args.repeats,
               args.tau, args.split, args.final_only, args.molecule, args.fit_output, args.prefix_output)
