"""Close the first free projection date with a fixed conditional step for every state."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import refit_bridge as rf
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

lm,lr,cn = rf.lm,rf.lr,rf.cn
FILES = [*rf.FILES,Path(__file__).resolve()]
DEPTH = list(rf.PLAN['depth'])
DEPTH[3] = 1
PLAN = dict(parent=rf.PLAN,depth=DEPTH,groups=[*rf.PLAN['groups'],'hold1','hold2'],
            seeds={'hold1':202612250009,'hold2':202612250010},
            method='Apply the same one-step conditional operator at t=3 to every state. '
                   'No change to any fitted coefficients or t>=4 decisions. Re-solve opening.')


def tapes(key):
    if key in PLAN['seeds']:
        return np.random.default_rng(PLAN['seeds'][key]).integers(16,size=(16,120))
    return rf.tapes(key)


def states(p,layers):
    x = p.x0.copy()
    for stage,v in zip(lm.br.jc.case('baseline',3),layers,strict=True):
        x = cn.ot.parent.next_x(p.m,x,cn.ot.operating(p.m,x,v,*stage))
    require(x.shape==(512,27),'All economic histories through t=2')
    return x


def diagnostic(p,x):
    v = cn.apply(p.m,x,p.rules[3])
    w = p.predict(3,x,1)[0]
    data = {}
    for key,u in (('direct',v),('step',w)):
        err = cn.chunks(p.m,x,u,p.rules[4],False)
        data[key] = dict(peak=float(abs(err).max()),over=int((abs(err).max(1)>1.e-8).sum()))
    data['change'] = float(abs(w-v).max())
    return data


class Linked(rf.Refit):
    decide = FunctionType(lr.Policy.decide.__code__,dict(vars(lr),PLAN=PLAN),
                          argdefs=lr.Policy.decide.__defaults__)

    def initialize(self,root):
        previous = super().restore(root,self.refitted)
        r,v = self.rules[3][0][:2]
        A = cn.residual(self.m,np.tile(r,(26,1)).astype(complex),v+1.e-20j*np.eye(26),
                        self.rules[4]).imag.T/1.e-20
        self.inv[3] = np.linalg.inv(A)
        require([t for t in range(20) if PLAN['depth'][t]!=rf.PLAN['depth'][t]]==[3]
                and PLAN['depth'][4]==0,'Only the opening handoff')
        return previous

    def freeze(self,base,root,out):
        private_directory(out)
        previous = self.initialize(root)
        x = states(self,previous)
        warm = states(self,np.split(self.warm,[1,9]))
        test = dict(training_start=diagnostic(self,warm),old_start=diagnostic(self,x),
                    max_state_step=float(abs(warm-x).max()))
        print(test,flush=True)
        layers,norm = self.opening(base)
        require(max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9,'Opening')
        test['new_start'] = diagnostic(self,states(self,np.split(layers,[1,9])))
        path = out/'layers.npy'
        with path.open('xb') as stream:
            np.save(stream,layers,allow_pickle=False)
        write_json(out/'fit.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                   source=digest(self.refitted/'fit.json'),lineage=self.origin,opening=norm,
                   archive=digest(path),probe=test))
        print(test['new_start'],norm,flush=True)

    def restore(self,root,src):
        v = read(src/'fit.json')
        check_hashes(v,FILES)
        require(v['source']==digest(self.refitted/'fit.json') and v['plan']==PLAN and
                v['archive']==digest(src/'layers.npy') and v['lineage']==self.origin,'Opening archive')
        self.initialize(root)
        return np.split(np.load(src/'layers.npy',allow_pickle=False),[1,9])


audit = FunctionType(lm.audit.__code__,dict(vars(lm),tapes=tapes,PLAN=PLAN,FILES=FILES))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','root','old','trial','parent','refitted','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=PLAN['groups'])
    p.add_argument('--src',type=Path)
    a = p.parse_args()
    policy = Linked(a.base,a.root,a.old,a.trial)
    policy.parent,policy.refitted = a.parent,a.refitted
    if a.group:
        audit(policy,a.root,a.src,a.out,a.group)
    else:
        policy.freeze(a.base,a.root,a.out)
