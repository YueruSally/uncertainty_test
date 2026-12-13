import numpy as np
import hashlib,json,math,itertools,statistics
from statistics import mean,stdev
from collections import defaultdict
from pathlib import Path

def require(value,message):
    if not value: raise ValueError(message)

def bootstrap(np,a,seed):
    a=np.asarray(a);require(a.shape==(2,3),'Expected 2 instances x 3 paired seeds')
    rng=np.random.default_rng(seed);ii=rng.integers(2,size=(50000,2));ss=rng.integers(3,size=(50000,2,3))
    draws=a[ii[:,:,None],ss].mean((1,2));return float(a.mean()),*map(float,np.quantile(draws,[.025,.975]))
