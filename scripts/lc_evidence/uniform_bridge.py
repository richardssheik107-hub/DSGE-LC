"""Matched full projection with a single deterministic quadratic base before the R6 exit."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import opening_link as ol
from .record import require

rf,lm,lr = ol.rf,ol.lm,ol.lr
FILES = [*ol.FILES,Path(__file__).resolve()]
PLAN = dict(rf.PLAN,groups=[*ol.PLAN['groups'],'hold3','hold4'],depth=ol.DEPTH,
            seeds={'hold3':202612250011,'hold4':202612250012},
            scope='Same training states, projection sizes, terminal predictor, linked opening and '
                  'depth as sections 261/263. Use the quadratic dated base through 19. '
                  'No sparse stationary base from 10 through 19. Refit all dates and resolve opening.')


def tapes(key):
    if key in PLAN['seeds']:
        return np.random.default_rng(PLAN['seeds'][key]).integers(16,size=(16,120))
    return ol.tapes(key)


def bind(fn):
    return FunctionType(fn.__code__,dict(fn.__globals__,PLAN=PLAN,FILES=FILES,tapes=tapes),
                        fn.__name__,fn.__defaults__,fn.__closure__)


class Uniform(rf.Refit):
    fit = bind(rf.Refit.fit)
    restore = bind(rf.Refit.restore)
    decide = bind(lr.Policy.decide)

    def __init__(self,base,root,old,trial):
        super().__init__(base,root,old,trial)
        for t in range(3,20):
            b,M,_,_,_ = self.rules[t]
            require((M is None)==(t<10),'Previous representation')
            self.rules[t] = (b,None,None,None,None)

    def install(self,t,rule):
        require(rule[1] is None,'Dated quadratic base only')
        super().install(t,rule)
        if t==3:
            r,v = self.rules[t][0][:2]
            a = rf.cn.residual(self.m,np.tile(r,(26,1)).astype(complex),
                               v+1.e-20j*np.eye(26),self.rules[4]).imag.T/1.e-20
            self.inv[t] = np.linalg.inv(a)


audit = bind(lm.audit)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','root','old','trial','parent','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=PLAN['groups'])
    p.add_argument('--src',type=Path)
    a = p.parse_args()
    policy = Uniform(a.base,a.root,a.old,a.trial)
    policy.parent = a.parent
    if a.group:
        audit(policy,a.root,a.src,a.out,a.group)
    else:
        policy.fit(a.base,a.root,a.parent,a.out)
