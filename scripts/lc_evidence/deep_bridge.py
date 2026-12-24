"""Prespecified fourth look-ahead layer in every high-inventory path. No statewise switch."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import ratio_bridge as rb
from .record import (check_hashes,digest,fingerprints,private_directory,read,require,write_json)

lm = rb.lm
FILES = [*rb.FILES,Path(__file__).resolve()]
PLAN = dict(parent=rb.PLAN,groups=[*rb.PLAN['groups'],'new1','new2'],
            seeds={'new1':202612250005,'new2':202612250006},
            depth=[min(max(0,t-4),4,20-t) for t in range(20)],
            fit='Keep all predictors including exit and recheck the unchanged opening. '
                'Increase maximum from three to four at all eligible dates (8..16).')


def tapes(key):
    if key in PLAN['seeds']:
        return np.random.default_rng(PLAN['seeds'][key]).integers(16,size=(16,120))
    return rb.tapes(key)


class Deep(rb.High):
    decide = FunctionType(lm.lr.Policy.decide.__code__,dict(vars(lm.lr),PLAN=PLAN),
                          argdefs=lm.lr.Policy.decide.__defaults__)

    def freeze(self,base,root,source,out):
        private_directory(out)
        layers = super().restore(root,source)
        old = lm.lr.PLAN['depth']
        require([i for i,j in enumerate(PLAN['depth']) if j!=old[i]]==list(range(8,17)),'Whole date rule')
        x,norm = self.opening(base)
        np.testing.assert_array_equal(x,np.vstack(layers))
        require(max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9,'Opening tree')
        write_json(out/'fit.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                   source=digest(source/'fit.json'),lineage=self.origin,opening=norm,
                   archive=digest(source/'bridge.npz')))
        print(norm)

    def restore(self,root,src):
        v = read(src/'fit.json')
        check_hashes(v,FILES)
        require(v['plan']==PLAN and v['source']==digest(self.parent/'fit.json') and
                v['lineage']==self.origin and v['archive']==digest(self.parent/'bridge.npz'),'Frozen depth')
        return super().restore(root,self.parent)


audit = FunctionType(lm.audit.__code__,dict(vars(lm),tapes=tapes,PLAN=PLAN,FILES=FILES))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','root','old','trial','parent','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=PLAN['groups'])
    p.add_argument('--src',type=Path)
    a = p.parse_args()
    policy = Deep(a.base,a.root,a.old,a.trial)
    policy.parent = a.parent
    if a.group:
        audit(policy,a.root,a.src,a.out,a.group)
    else:
        policy.freeze(a.base,a.root,a.parent,a.out)
