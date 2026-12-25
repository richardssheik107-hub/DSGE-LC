"""Cache exact pairs of identical control coordinates only. Price, ledger and audits remain branchwise."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

import numpy as np

from . import sc_tail as t
from .record import require

FILES = [*t.FILES,Path(__file__).resolve()]


def memoize(f):
    evaluate = f.evaluate
    def cached(z,only_price=False):
        if len(z)%2==0 and np.array_equal(z[::2],z[1::2]):
            return np.repeat(evaluate(z[::2],only_price),2,axis=0)
        return evaluate(z,only_price)
    f.evaluate = cached
    return f


def frozen(supply,out,l):
    m,f,info = t.frozen(supply,out,l)
    return m,memoize(f),info


def driver(supply=None):
    e = t.driver(supply)
    e.jp = SimpleNamespace(PLAN=e.jp.PLAN,load=lambda b,o,r,s,l:frozen(supply,r,l))
    e.FILES = FILES
    return e


def unpack(out,l,d):
    return FunctionType(t.unpack.__code__,dict(t.unpack.__globals__,driver=driver))(out,l,d)


def check(supply,out,l):
    m,f,_ = t.frozen(supply,out,l)
    z = np.tile(m.base,(16,1))
    z[:,:4] += m.eps*m.p.shock_scales
    r = t.rule.evaluate(m,f,z)
    v = t.rule.evaluate(m,memoize(f),z)
    peak = 0.
    for a,b in zip(r[2],v[2],strict=True):
        peak = max(peak,max(abs(a['raw'][k]-b['raw'][k]) for k in a['raw']))
    require(peak<1.e-12 and np.max(abs(r[1]-v[1]))<1.e-12,'Evaluation parity')
    print(l,'checked',peak,flush=True)


common = FunctionType(t.common.__code__,dict(t.common.__globals__,frozen=frozen))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('supply','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case',choices=t.LABELS,required=True)
    p.add_argument('--step',choices=['check','common',*t.DESIGNS],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.step=='check':
        check(a.supply,a.out,a.case)
    elif a.step=='common':
        common(a.supply,a.out,a.case,a.resume)
    else:
        driver(a.supply).run(None,None,a.out,4,a.case,a.step,a.resume)
