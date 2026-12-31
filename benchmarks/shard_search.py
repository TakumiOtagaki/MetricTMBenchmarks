"""Streaming threshold counts with immutable, median-split trees merged on insertion.

Numba is optional for the rest of the repository. This module compares a fused
scan and indexed variants with the same float64 pair kernels. All coordinates
given to the index are feasible poses in one common frame, in angstroms.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit


@njit(cache=True)
def penalty(s):
    if s <= 2/np.sqrt(3.):
        return 2*s*s/(4+s*s)
    q = 1/s
    return (3-np.sqrt(1+4*q*q))/2


@njit(cache=True)
def pair_label(p, f, q, v, inv_d, tau):
    length = len(q)
    score = 0.
    for i in range(length):
        dx = (p[i,0]-q[i,0])*inv_d
        dy = (p[i,1]-q[i,1])*inv_d
        dz = (p[i,2]-q[i,2])*inv_d
        score += 1/(1+dx*dx+dy*dy+dz*dz)
    if score >= length*tau:
        return 1
    limit = length*(1-tau)
    for k in range(len(f)):
        loss = 0.
        for e in range(f.shape[1]):
            loss += penalty(abs(f[k,e]-v[k,e])*inv_d)
            if loss > limit:
                return 0
    return 2


@njit(cache=True)
def box_reject(q, lo, hi, inv_d, limit):
    for k in range(len(q)):
        loss = 0.
        for e in range(q.shape[1]):
            gap = max(0., lo[k,e]-q[k,e], q[k,e]-hi[k,e])
            loss += penalty(gap*inv_d)
            if loss > limit:
                return True
    return False


@njit(cache=True)
def accept_node(q, center, spread, radius, inv_d, tau, metric, profile):
    # The distance radius and per-site spread may have different maximizers.
    # Evaluate both from the same residual vector when both are enabled.
    loss = 0.
    lower = 0.
    for i in range(len(q)):
        dx = (q[i,0]-center[i,0])*inv_d
        dy = (q[i,1]-center[i,1])*inv_d
        dz = (q[i,2]-center[i,2])*inv_d
        z = dx*dx+dy*dy+dz*dz
        if metric:
            loss += z/(1+z)
        if profile:
            t = np.sqrt(z) + spread[i]*inv_d
            lower += 1/(1+t*t)
    if metric and np.sqrt(loss/len(q)) + radius < np.sqrt(1-tau)-1e-12:
        return 1
    if profile and lower/len(q) > tau+1e-12:
        return 2
    return 0


@njit(cache=True)
def accumulate_ids(ids, poses, features, q, v, inv_d, tau, tags, stats, sums, labels):
    # stats: accepted, unresolved, individual tests, node visits,
    # bulk box rejects, bulk metric accepts, bulk profile accepts.
    stats[2] += len(ids)
    for model in ids:
        state = pair_label(poses[model],features[model],q,v,inv_d,tau)
        if state:
            stats[state-1] += 1
            sums[state-1] ^= tags[model]
        if len(labels):
            labels[model] = state


@njit(cache=True)
def visit(order, start, stop, left, right, aggregate, low, high, centers, spread, radii,
          poses, features, q, v, inv_d, tau, tags, box, metric, profile, leaves_only,
          stats, sums, labels):
    stack = [0]
    while stack:
        node = stack.pop()
        leaf = left[node] < 0
        if leaf or not leaves_only:
            stats[3] += 1
            size = stop[node]-start[node]
            if box and box_reject(v,low[node],high[node],inv_d,len(q)*(1-tau)+1e-12*len(q)):
                stats[4] += size
                continue
            if metric or profile:
                rule = accept_node(q,centers[node],spread[node],radii[node],inv_d,tau,metric,profile)
                if rule:
                    stats[0] += size
                    stats[4+rule] += size
                    sums[0] ^= aggregate[node]
                    if len(labels):
                        for j in range(start[node],stop[node]):
                            labels[order[j]]=1
                    continue
        if leaf:
            accumulate_ids(order[start[node]:stop[node]],poses,features,q,v,inv_d,tau,tags,
                           stats,sums,labels)
        else:
            stack.append(right[node])
            stack.append(left[node])


@dataclass
class Shard:
    order: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    left: np.ndarray
    right: np.ndarray
    aggregate: np.ndarray
    low: np.ndarray
    high: np.ndarray
    centers: np.ndarray
    spread: np.ndarray
    radii: np.ndarray

    def nbytes(self):
        return sum(value.nbytes for value in vars(self).values())


def build_shard(ids, features, poses, tags, d, capacity, need_center, box):
    order = ids.copy()
    # Merged shards and leaf sizes are powers of two.
    nodes = 2*(len(ids)//capacity)-1
    extent = (nodes,*features.shape[1:]) if box else (0,0,0)
    shape = (nodes,*poses.shape[1:]) if need_center else (0,0,0)
    shard = Shard(order,np.empty(nodes,int),np.empty(nodes,int),
                  np.full(nodes,-1,int),np.full(nodes,-1,int),np.empty(nodes,np.uint64),
                  np.empty(extent),np.empty(extent),np.empty(shape),
                  np.empty(shape[:2]),np.empty(nodes))
    def build(node, first, end):
        members = order[first:end]
        f = features[members]
        low, high = f.min(axis=0), f.max(axis=0)
        shard.start[node],shard.stop[node] = first,end
        shard.aggregate[node] = np.bitwise_xor.reduce(tags[members])
        if box:
            shard.low[node],shard.high[node] = low,high
        if need_center:
            p = poses[members]
            center = p.mean(axis=0)
            z = ((p-center)**2).sum(axis=2)
            shard.centers[node] = center
            shard.spread[node] = np.sqrt(z.max(axis=0))
            shard.radii[node] = np.sqrt((z/(d*d+z)).mean(axis=1).max())
        if len(members) > capacity:
            axis = (high - low).argmax()
            cut = len(members)//2
            position = np.argpartition(f.reshape(len(members),-1)[:,axis],cut)
            order[first:end] = members[position]
            a,b = 2*node+1,2*node+2
            shard.left[node],shard.right[node] = a,b
            build(a,first,first+cut)
            build(b,first+cut,end)
    build(0,0,len(ids))
    return shard


class ShardIndex:
    """Read-only subtrees plus a short unindexed tail; caller inserts in ID order."""
    MODES = ('scan','box','flat-box','metric','profile','box-metric','box-profile','hybrid')

    def __init__(self,features,poses,d,tau,mode,capacity=16,buffer=128):
        if mode not in self.MODES or capacity<1 or buffer<capacity or any(
                x & (x-1) for x in (capacity,buffer)):
            raise ValueError('choose a supported mode and power-of-two leaf and buffer sizes')
        if not np.isfinite(d) or d<=0 or not 0<=tau<=1:
            raise ValueError('invalid score scale or cutoff')
        self.features,self.poses = features,poses
        self.d,self.tau = d,tau
        self.mode,self.capacity,self.buffer = mode,capacity,buffer
        self.shards = []
        self.n=0
        self.box = mode in ('box','flat-box','box-metric','box-profile','hybrid')
        self.metric = mode in ('metric','box-metric','hybrid')
        self.profile = mode in ('profile','box-profile','hybrid')
        self.tags=np.random.default_rng(251).bit_generator.random_raw(len(poses))
        self.ids=np.arange(len(poses))

    def insert(self,model):
        if model!=self.n or self.n>=len(self.poses):
            raise ValueError('insert the next consecutive model ID')
        self.n+=1
        if self.mode=='scan' or self.n%self.buffer:
            return
        size=self.buffer
        while self.shards and len(self.shards[-1].order)==size:
            self.shards.pop()
            size*=2
        self.shards.append(build_shard(self.ids[self.n-size:self.n],self.features,self.poses,
                                       self.tags,self.d,self.capacity,self.metric or self.profile,self.box))

    def query(self,pose,feature,return_labels=False):
        stats=np.zeros(7,dtype=np.int64)
        sums=np.zeros(2,dtype=np.uint64)
        labels=np.zeros(self.n if return_labels else 0,dtype=np.uint8)
        for s in self.shards:
            visit(s.order,s.start,s.stop,s.left,s.right,s.aggregate,s.low,s.high,s.centers,s.spread,
                  s.radii,self.poses,self.features,pose,feature,1/self.d,self.tau,self.tags,self.box,
                  self.metric,self.profile,self.mode=='flat-box',stats,sums,labels)
        start = 0 if self.mode=='scan' else self.n - self.n%self.buffer
        accumulate_ids(self.ids[start:self.n],self.poses,self.features,pose,feature,1/self.d,
                       self.tau,self.tags,stats,sums,labels)
        return stats,sums,labels
