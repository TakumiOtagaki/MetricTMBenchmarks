"""Choose between a compiled scan and a maintained box index from earlier timings."""
from time import perf_counter

import numpy as np

from benchmarks.shard_search import ShardIndex


class AdaptiveChoice:
    def __init__(self, features, poses, d, tau, capacity, buffer, first=512, window=64):
        if first<window or window<2:
            raise ValueError("a probe window needs at least two arrivals and must fit between checkpoints")
        self.scan=ShardIndex(features,poses,d,tau,'scan',capacity,buffer)
        self.box=ShardIndex(features,poses,d,tau,'box',capacity,buffer)
        self.scan.tags=self.box.tags
        self.scan.ids=self.box.ids
        self.tags,self.ids=self.box.tags,self.box.ids
        self.shards=self.box.shards
        self.active='scan'
        self.boundary=first
        self.window=window
        self.scan_seconds=self.box_seconds=0.
        self.events=[]
        self.primary_box_queries=0
        self.probe_queries=0

    def insert(self, model):
        # Keep the same box tree even when queries currently use a scan. This
        # lets subsequent checkpoints reconsider with the full current prefix.
        self.box.insert(model)
        self.scan.insert(model)

    def query(self,pose,feature,return_labels=False):
        n=self.scan.n
        self.primary_box_queries+=self.active=='box'
        if not self.boundary<=n<self.boundary+self.window:
            active=self.scan if self.active=='scan' else self.box
            return active.query(pose,feature,return_labels)
        self.probe_queries+=1
        if (n-self.boundary)%2==0:
            start=perf_counter()
            scan=self.scan.query(pose,feature,return_labels)
            mid=perf_counter()
            box=self.box.query(pose,feature,return_labels)
            end=perf_counter()
            self.scan_seconds+=mid-start
            self.box_seconds+=end-mid
        else:
            start=perf_counter()
            box=self.box.query(pose,feature,return_labels)
            mid=perf_counter()
            scan=self.scan.query(pose,feature,return_labels)
            end=perf_counter()
            self.box_seconds+=mid-start
            self.scan_seconds+=end-mid
        if (not np.array_equal(scan[0][:2],box[0][:2]) or not np.array_equal(scan[1],box[1])
                or not np.array_equal(scan[2],box[2])):
            raise ArithmeticError('probe decisions disagree')
        result=scan if self.active=='scan' else box
        if n+1==self.boundary+self.window:
            if self.box_seconds*1.05<self.scan_seconds:
                self.active='box'
            elif self.scan_seconds*1.05<self.box_seconds:
                self.active='scan'
            self.events.append((self.boundary, self.scan_seconds, self.box_seconds, self.active))
            self.boundary*=2
            self.scan_seconds=self.box_seconds=0.
        return result
