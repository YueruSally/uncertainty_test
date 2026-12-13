import numpy as np
import hashlib,json,math,itertools,statistics
from statistics import mean,stdev
from collections import defaultdict
from pathlib import Path

def require(value,message):
    if not value: raise ValueError(message)

def equal_mean(rows, key):
    if not rows or any(r[key] is None for r in rows): return None
    groups = defaultdict(lambda:defaultdict(list))
    for r in rows: groups[r['configuration']][r['instance']].append(r[key])
    return mean(mean(mean(v) for v in instances.values()) for instances in groups.values())

def bootstrap(np, rows, key, seed):
    """Configurations fixed; resample instances, then their paired seeds."""
    if any(r[key] is None for r in rows): return [None,None]
    rng=np.random.default_rng(seed); estimates=np.zeros(50000)
    configs=sorted({r['configuration'] for r in rows})
    for cfg in configs:
        part=[r for r in rows if r['configuration']==cfg]
        instances=sorted({r['instance'] for r in part})
        values=np.asarray([[r[key] for r in sorted(part,key=lambda x:x['seed']) if r['instance']==i] for i in instances])
        n,k=values.shape
        ii=rng.integers(0,n,size=(50000,n))
        ss=rng.integers(0,k,size=(50000,n,k))
        estimates+=values[ii[:,:,None],ss].mean(axis=(1,2))/len(configs)
    return np.quantile(estimates,[.025,.975]).tolist()
