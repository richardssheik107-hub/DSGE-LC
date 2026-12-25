"""New locked tapes, first 240 months and 120-month extension without restarts."""
import argparse
from pathlib import Path
from types import SimpleNamespace, FunctionType

import numpy as np

from . import sc_rule as rule
from .record import ROOT,read,require

sp = rule.sp
DOC = ROOT/'references/lc_evidence_sc_fresh_20261225.json'
PLAN = read(DOC)
FILES = [*rule.FILES,DOC,Path(__file__).resolve()]
SEED = PLAN['seed']
LABELS = dict.fromkeys(PLAN['cases'],0.)


def location(root,s,label,design):
    require(s==4 and label in LABELS and design=='extended','Fresh history')
    return root/label/design


def driver(label,night=None,supply=None):
    if label=='separate':
        e = sp.driver(night/'交互A',night/'资产存量A') if night is not None else sp.driver()
    else:
        e = rule.driver()
        e.jp = SimpleNamespace(PLAN=e.jp.PLAN,load=lambda b,o,d,s,l:rule.frozen(supply,l))
    require(SEED not in [a[2] for a in e.DESIGNS.values()] and SEED!=rule.rp.jp.PLAN['seed'],'New seed')
    e.DESIGNS = {'extended':[PLAN['paths'],PLAN['months'],SEED]}
    e.FILES,e.location = FILES,location
    e.ja = SimpleNamespace(LABELS=LABELS)
    e.PLAN = dict(e.PLAN,designs=e.DESIGNS,scope=PLAN['design'],starts=PLAN['starts'],
                  fresh=PLAN,labels=[label],alternatives={label:0.},factors=[4])
    require(e.PLAN['limit']==PLAN['raw'] and e.PLAN['settlement']==PLAN['cash'],'Thresholds')
    seed = np.random.default_rng(SEED)
    np.testing.assert_array_equal(e.tape('extended'),np.c_[np.tile(np.arange(16),2),seed.integers(16,size=(32,359))])
    return e


def unpack(root,label):
    x = sp.jc.unpack
    paths = SimpleNamespace(PLAN=sp.jc.paths.PLAN,ja=SimpleNamespace(LABELS=LABELS))
    reader = FunctionType(x.__code__,dict(x.__globals__,paths=paths,ratio=SimpleNamespace(driver=lambda:driver(label))))
    return reader(root,4,label,'extended','extended')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','night','supply','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case',choices=LABELS,required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    driver(a.case,a.night,a.supply).run(a.base,a.old,a.out,4,a.case,'extended',a.resume)
