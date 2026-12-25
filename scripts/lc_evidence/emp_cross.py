"""Complete missing matched 240-month runs without changing any fitted rule."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import emp_proposals as long, emp_refine as high
from .record import ROOT, read, require

ep = high.ep
DOC = ROOT/'references/lc_evidence_emp_cross_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*long.FILES,*high.FILES,DOC,Path(__file__).resolve()]))


def driver(root,expanded,variant):
    d = ep.driver()
    label = 'mix' if variant=='mix' else 'rock'
    def frozen(b,o,r,s,l):
        require(s==4 and label==l and variant in ('mix','rock','expanded'),'Variant label')
        return high.frozen(root,expanded,l) if variant=='expanded' else ep.frozen(root,l)
    d.location = lambda out,s,l,k:out/variant/'histories'/l/k
    d.jp = SimpleNamespace(PLAN=d.jp.PLAN,load=frozen)
    d.DESIGNS = PLAN['designs']
    d.FILES = FILES
    d.PLAN = dict(d.PLAN,designs=d.DESIGNS,scope=PLAN,variant=variant)
    require(d.PLAN['limit']==PLAN['limits']['raw'] and
            d.PLAN['settlement']==PLAN['limits']['cash'],'Same gates')
    for k,v in d.DESIGNS.items():
        require(v==long.TESTS[k],'Paired design')
        np.testing.assert_array_equal(d.tape(k),long.driver(root).tape(k))
    return d


def unpack(root,expanded,out,variant,design):
    require(variant in PLAN['run'][design],'Only missing entries')
    label = 'mix' if variant=='mix' else 'rock'
    x = ep.sp.jc.unpack
    d = driver(root,expanded,variant)
    paths = SimpleNamespace(PLAN=ep.sp.jc.paths.PLAN,ja=d.ja)
    scope = dict(x.__globals__,paths=paths,ratio=SimpleNamespace(driver=lambda:d))
    return FunctionType(x.__code__,scope)(out,4,label,design,'emp_cross')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','expanded','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--variant',choices=['rock','mix','expanded'],required=True)
    p.add_argument('--design',choices=PLAN['designs'],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    require(a.variant in PLAN['run'][a.design],'Already measured')
    label = 'mix' if a.variant=='mix' else 'rock'
    driver(a.root,a.expanded,a.variant).run(None,None,a.out,4,label,a.design,a.resume)
    print(unpack(a.root,a.expanded,a.out,a.variant,a.design)[0],flush=True)
