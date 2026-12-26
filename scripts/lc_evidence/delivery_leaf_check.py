"""Small independent check and scoped fast path for #515 only.

Use the original block for dynamic equations, the original equation system
for every line search, and the original independent complete saved-tree scan.
"""
import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import process_time
from types import SimpleNamespace

import numpy as np

from . import delivery_arrival as a, delivery_leaf_fast as fast, live_tree
from .record import fingerprints, require, private_directory, write_json

FILES = list(dict.fromkeys([*fast.FILES,*a.FILES,Path(__file__).resolve()]))


def leaf_block(t,x,v):
    local = SimpleNamespace(ns=t.ns,nu=t.nu,residual=partial(fast.leaf,t))
    return live_tree.Tree.block(local,x,v,None)


def same(given,expected):
    for y,z in zip(given,expected,strict=True):
        require(y.dtype==z.dtype and y.shape==z.shape and np.isfinite(y).all() and
                y.tobytes()==z.tobytes(),'Mismatch on scaled leaf update or derivative')


@contextmanager
def accelerated(t):
    require('block' not in vars(t) and type(t).block is live_tree.Tree.block,
            'Only intact canonical tree methods')
    baseline = t.block
    counts = dict(blocks=0,checked=0,parents=0)
    def choose(x,v,child):
        if child is not None:
            counts['parents'] += 1
            return baseline(x,v,child)
        response = leaf_block(t,x,v)
        if counts['blocks']%128==0 or len(x)<84:
            same(response,baseline(x,v,None))
            counts['checked'] += 1
        counts['blocks'] += 1
        return response
    try:
        t.block = choose
        yield counts
    finally:
        del t.block
        require(t.block==baseline,'Restore full residual before audit')


def comparison(study,ix,mode,dest):
    """Check every leaf on an unmodified full five-step equilibrium control."""
    t,v = a.b.construct(study,'A',ix,mode,5)
    t.s = t.center.copy()
    x = a.b.states(t,v)
    n = len(v[-1])
    require(n==32768,'Entire original tree')
    cpu = [0.,0.]
    peak = 0.
    for index,i in enumerate(range(0,n,84)):
        z = slice(i,i+84)
        args = x[-1][z],v[-1][z]
        results = [None,None]
        for j in ((0,1) if index%2==0 else (1,0)):
            start = process_time()
            results[j] = leaf_block(t,*args) if j else t.block(*args,None)
            cpu[j] += process_time()-start
        same(*results)
        peak = max(peak,float(np.abs(results[1][0]).max()))
    evidence = dict(ix=ix,mode=mode,sha256_lf=fingerprints(FILES),origin=t.origin,leaves=n,
                    original_seconds=cpu[0],fast_seconds=cpu[1],identical=True,peak=peak)
    write_json(private_directory(dest)/'audit.json',evidence)
    print(ix,mode,n,cpu,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for p in ('study','dest'):
        cli.add_argument('--'+p,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    comparison(**vars(cli.parse_args()))
