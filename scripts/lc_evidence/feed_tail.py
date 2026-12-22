"""Section 150. Stress the frozen ore rules and their coefficient-equivalent ratio form."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import feed_audit as a, wealth_tail as wt
from .record import digest, fingerprints, finish, private_directory, require

FILES = list(dict.fromkeys([*a.FILES,Path(wt.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(original=a.driver(6).PLAN,periods=96,flip=34,paths=16,fresh=120,seed=202612231506,
            outcomes=['constant','turn','fresh'],checkpoints=[0,34,68],powers=[1,3,5],owners=[8,9,10],
            domain='All initial signs fixed or reversed together after 34 months. Independent iid paths '
                   'form a third group. T6 uses Section 145 for its inherited tapes. R6 replays all of them.')


def make_rule(eng,m):
    """Use an isolated copy of section 104's quotient evaluator for these dimensions."""
    base = a.prior.pa.qp.frozen_class(eng)
    rat = base.__init__.__globals__
    require(rat['INDEX']==m.dim-1 and list(rat['OWNERS'])==PLAN['owners'] and
            list(rat['POWERS'])==PLAN['powers'] and len(m.real)==6 and len(m.hedges)==5,'R6 dimensions')
    class Rule(base):
        def __init__(self):
            super().__init__(m,False)
            self.tables,self.meta = self.pack()
            self.price_only = self.tables[0][[4,*PLAN['owners']]]
            for tab in [*self.tables,self.price_only]:
                tab.setflags(write=False)

        def pack(self):
            js = eng.js
            check = odd = 0.
            tables = []
            for k in (0,2,4,6):
                rows = []
                for stack in (m.real,m.hedges):
                    n = len(stack)-k
                    if n<0:
                        rows.extend(np.zeros((len(stack[0]),1)))
                        continue
                    D = rat['denominator'](m,n,k)
                    inv = D**(-1)
                    for i in range(len(stack[0])):
                        u = rat['coefficient'](stack,i,n,k)
                        b = u*D
                        check = max(check,float(np.max(abs((b*inv-u).v))))
                        rows.append(rat['pack'](b,6-k))
                tables.append(np.array(rows))
            for stack in (m.real,m.hedges):
                for degree,mat in enumerate(stack,1):
                    mask = (js.indices(degree)==m.dim-1).sum(axis=1)%2==1
                    odd = max(odd,float(np.max(abs(mat[:,mask]))))
            require(check<1.e-13 and odd<1.e-13,'Expansion')
            return tables,dict(coefficient_gap=check,odd=odd)

        def evaluate(self,z,only_price=False):
            obj = self.price_only if only_price else self.tables[0]
            det = eng.eval_matrix(z,obj,6)
            levels = 1.+(det[:,1:] if only_price else det[:,PLAN['owners']])
            require(np.min(levels)>0.,'Nonpositive denominator')
            den = levels.prod(axis=1,keepdims=True)
            idx = slice(4,5) if only_price else slice(None)
            values = det[:,:1].copy() if only_price else det
            for k,power in enumerate(PLAN['powers'],1):
                mat = self.tables[k][idx]
                add = eng.eval_matrix(z,mat,6-2*k) if k<3 else mat.T
                values += add/den**power
            return values
    return Rule()


def tables(rule):
    h = hashlib.sha256()
    for v in getattr(rule,'tables',[rule.m.prepared]):
        require(not v.flags.writeable,'Table mutability')
        h.update(np.array(v.shape,dtype='<i8').tobytes())
        h.update(np.asarray(v,dtype='<f8').tobytes())
    return h.hexdigest()


def tapes():
    z = np.repeat(np.arange(16)[:,None],PLAN['periods'],axis=1)
    yield 'constant',z
    change = z.copy()
    change[:,PLAN['flip']:] = 15-change[:,PLAN['flip']:]
    yield 'turn',change
    yield 'fresh',np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['paths'],PLAN['fresh']))


def source(root,key,which):
    m,wrapper,sha = a.load_policy(key,root/key/'order6.npz',6)
    require(np.array_equal(m.eps[15-np.arange(16)],-m.eps),'Sign reversal')
    require(which in ('T6','R6'),'Evaluation')
    rule = wrapper(m,False) if which=='T6' else make_rule(a.fj.engine(key),m)
    return m,rule,sha


def run(root,key,which,out):
    private_directory(out)
    m,f,sha = source(root,key,which)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),key=key,rule=which,policy=sha,
             tables=tables(f),check=f.meta,groups={},direct={})
    print(key,which,sha,v['check'],flush=True)
    mod = a.driver(6)
    dates = (list(mod.tapes()) if which=='R6' else [])+list(tapes())
    log,signs = [],[]
    for tag,tape in dates:
        samples,probes = [],[]
        engine = mod.au.replay()
        group = engine.follow(m,f,'anchor' if tag=='matched' else tag,1.,tape,samples,probes)
        if tag in PLAN['outcomes']:
            for t in [*PLAN['checkpoints'],tape.shape[1]-1]:
                points = [r for r in samples if r['path']==0 and r['t']==t and not r['error']]
                if not points:
                    continue
                x = np.array(json.loads(points[0]['state']))[None]
                extra = []
                try:
                    value = a.two_step(m,x,f,extra)[0]
                    probes.append(dict(t=t,branches=256,absolute=float(abs(value)),**extra[0]))
                except ValueError as exc:
                    probes.append(dict(t=t,branches=256,error=str(exc)))
        for r in samples:
            r['tag'] = tag
            r['raw'] = json.dumps(r['raw'],allow_nan=False)
            for k in ('forecast','basis','premium'):
                r.setdefault(k,None)
        v['groups'][tag] = group
        v['direct'][tag] = probes
        print(key,which,tag,group['passed'],tape.size,group['peak'],group['first'],flush=True)
        log.extend(samples)
        signs.extend(dict(tag=tag,path=i,signs=json.dumps(s.tolist())) for i,s in enumerate(tape))
    require(digest(root/key/'order6.npz')==sha and tables(f)==v['tables'],'Mutation')
    return finish(out,v,{'rows.csv':log,'tapes.csv':signs})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--key',choices=a.fj.CASES,required=True)
    p.add_argument('--rule',choices=['T6','R6'],required=True)
    p.add_argument('--out',type=Path,required=True)
    q = p.parse_args()
    run(q.root,q.key,q.rule,q.out)
