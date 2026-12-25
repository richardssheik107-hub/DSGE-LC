"""Full paired rerun of expanded R6 policies. Never inherit earlier pass flags."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import candidate_paths as cp, joint_comparison as jc
from .record import read,require,digest

ws = cp.ws
rp = ws.rp
FILES = list(dict.fromkeys([*cp.FILES,cp.OUT,*jc.FILES,Path(__file__).resolve()]))
PLAN = dict(jc.ratio.PLAN,labels=cp.PLAN['labels'],s=4,designs=['first','long'],
            solver='285 training, 287 control, fixed projection at both dates, unchanged synthetic kernel',
            scope='Full rerun of 256 histories for the three changed rules. All failures retained.')
TRADE = [k+'_'+r for k in ['q','toll','a','own','rate'] for r in ('sc','mica','salt')]
INPUTS = [k+'_'+r for k in ['arrivals','use','pressure','reserve','opening','reserve_level']
          for r in ('sc','mica')]


def frozen(base,old,root,bank,l):
    c = next(c for c in ws.validate(read(ws.OUT))['cases'] if c['label']==l)
    file = bank/l/'rule.npz'
    _,m,f,sha = rp.series(base,old,root,4,l)
    require(c['file']==digest(file) and c['policy']==sha and rp.ft.tables(f)==c['ratio']
            and np.array_equal(m.prob,np.full(16,1./16)),'Expanded rule')
    with np.load(file,allow_pickle=False) as z:
        P,beta = z['proj'],z['beta']
    P.setflags(write=False)
    beta.setflags(write=False)

    class Frozen(type(f)):
        def __init__(self):
            self.__dict__.update(vars(f))

        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            a = rp.gp.basis(z[:,:-1]@P)
            if only_price:
                v += a@beta[:,4:5]
            else:
                v[:,:m.npositive] += a@beta
            return v
    return m,Frozen(),dict(policy=sha,correction=c['file'],sample=c['prior'])


def location(folder,s,label,design):
    require(s==4 and label in PLAN['labels'] and design in PLAN['designs'],'Case')
    return folder/label/design


def driver(root=None,bank=None):
    engine = jc.ratio.driver()
    engine.PLAN,engine.FILES,engine.location = PLAN,FILES,location
    engine.KEYS = list(dict.fromkeys([*engine.KEYS,*TRADE,*INPUTS,'raw_cost','raw_raise']))
    engine.jp = SimpleNamespace(PLAN=engine.jp.PLAN,load=lambda b,o,d,s,l:frozen(b,o,root,bank,l))
    return engine


def unpack(folder,l,d):
    from types import FunctionType
    reader = FunctionType(jc.unpack.__code__,dict(jc.unpack.__globals__,ratio=SimpleNamespace(driver=driver)))
    return reader(folder,4,l,d,'expanded')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','bank','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--label',choices=PLAN['labels'],required=True)
    p.add_argument('--design',choices=PLAN['designs'],required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    driver(a.root,a.bank).run(a.base,a.old,a.out,4,a.label,a.design,a.resume)
