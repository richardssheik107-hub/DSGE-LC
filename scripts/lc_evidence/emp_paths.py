"""Apply one pre-registered projection and the 16-branch audit to the pilot and its control."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import emp_anchor as anchor, sc_rule as rule
from .record import require

sp,rp = rule.sp,rule.rp
FILES = list(dict.fromkeys([*anchor.FILES,*rule.FILES,Path(__file__).resolve()]))
PLAN = dict(anchor=anchor.PLAN, projection={k:rule.PLAN[k] for k in
            ('series','augmented','training_order','scale','order','rows','columns')})
TEST = anchor.PLAN['tests']
CASES = ('control',*anchor.NAMES)


def fitted_series(root, label):
    e,m,sha = anchor.series(root,label)
    return e,m,rp.ft.make_rule(e,m),sha


def train(root,label):
    # Keep the exact 6,144-point design, including the pre-specified inventory
    # excursions. Give it only this candidate's newly solved coefficient series.
    scope = dict(rule.train.__globals__, series=fitted_series, PLAN=PLAN, FILES=FILES)
    FunctionType(rule.train.__code__,scope)(root,label)


def frozen(root,label):
    if label=='control':
        study = root.parent.parent
        night = study/'改期与市场_20261225'
        return sp.frozen(study,study/'库存与交货核验_20261224/G6A',
                         night/'交互A',night/'资产存量A','separate')
    scope = dict(rp.load.__globals__,series=lambda b,o,r,s,l:fitted_series(r,l),
                 location=lambda r,s,l:r/'rules'/l,PLAN=PLAN,FILES=FILES)
    return FunctionType(rp.load.__code__,scope)(None,None,root,4,label)


def location(root,s,label,design):
    require(s==4 and label in CASES and design=='paired','Empirical case')
    return root/'histories'/label/design


def driver():
    e = sp.driver()
    e.jp = SimpleNamespace(PLAN=e.jp.PLAN,load=lambda b,o,r,s,l:frozen(r,l))
    e.ja = SimpleNamespace(LABELS=dict.fromkeys(CASES,0.))
    require(TEST['seed'] not in [a[2] for a in e.DESIGNS.values()], 'New seed')
    e.DESIGNS = {'paired':[TEST['paths'],TEST['months'],TEST['seed']]}
    e.PLAN = dict(e.PLAN,designs=e.DESIGNS,scope='Empirical shares, anchor near the interior',
                  labels=list(CASES),alternatives=e.ja.LABELS,starts=TEST['starts'],factors=[4],
                  solver=PLAN,training=PLAN)
    e.FILES,e.location = FILES,location
    require(e.PLAN['limit']==TEST['raw'] and e.PLAN['settlement']==TEST['settlement'],
            'Tolerance')
    rng = np.random.default_rng(TEST['seed'])
    np.testing.assert_array_equal(e.tape('paired'),
                                  np.c_[np.arange(16),rng.integers(16,size=(16,119))])
    return e


def unpack(root,label):
    x = sp.jc.unpack
    paths = SimpleNamespace(PLAN=sp.jc.paths.PLAN,ja=driver().ja)
    reader = FunctionType(x.__code__,dict(x.__globals__,paths=paths,ratio=SimpleNamespace(driver=driver)))
    return reader(root,4,label,'paired','empirical')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--case',choices=CASES,required=True)
    p.add_argument('--step',choices=['train','check'],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.step=='train':
        require(a.case!='control' and not a.resume,'Only new solutions need a new training set')
        train(a.root,a.case)
    else:
        driver().run(None,None,a.root,4,a.case,'paired',a.resume)
        print(unpack(a.root,a.case)[0],flush=True)

