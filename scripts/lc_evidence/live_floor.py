"""Joint unpledged stock and six line complementarity conditions on finite trees."""
import argparse
from pathlib import Path
import numpy as np

from . import live_continuation as path
from .record import ROOT,read,require,private_directory,write_json,digest,fingerprints

DOC = ROOT/'references/lc_evidence_live_floor_20261225.json'
FILES = [*path.FILES,Path(__file__).resolve(),DOC]
P = read(DOC)
T = P['tolerances']


class Floor(path.Continuation):
    def __init__(self,*args):
        super().__init__(*args)
        self.place = 3+list(self.fixed).index(17)
        require(abs(self.m.positive_anchor[17]-self.m.qref-self.m.c0.inventory)<1e-12,
                'Reserve control offset')

    def equations(self,x,z,future,scaled):
        value = super().equations(x,z,future,scaled)
        e = value[:,19]
        q = z['inv']/self.m.qref
        normalized = e if scaled else e/self.m.pref
        value[:,19] = np.where(q.real<normalized.real,q if scaled else z['inv'],e)
        return value

    def residual(self,x,v,child=None,scaled=True):
        e = super().residual(x,v,child,scaled)
        if child is None:
            a = self.m.positive_anchor[17]*np.exp(v[:,17])/self.m.qref-1.
            y = e[:,self.place]
            e[:,self.place] = np.where(a.real<y.real,a,y)
        return e


def opportunity(t,x,v,j,k,length,z):
    m = t.m
    sl = slice(k,k+length)
    if j==len(v)-1:
        cash = x[j][sl].copy()
        cash[:,12:14] += (cash[:,14:16]-t.h[:2])*(z['spot']-cash[:,16])[:,None]
        return v[j][sl,17]-t.start(cash)[:,17]
    tag = slice(8*k,8*(k+length))
    child = t.allocation(x[j+1][tag],v[j+1][tag])
    marginal = (m.p.inventory_survival*(child['spot']+(1-m.share)*child['U'])+
                m.kI*(child['inv']-x[j+1][tag,18]))
    sdf = m.p.beta*(child['consumption'][:,1].reshape(length,8)/z['consumption'][:,1,None])**(-m.p.gamma[1])
    price = z['spot']-m.share*z['U']+m.p.storage_linear+m.p.storage_quadratic*z['inv']
    derivative = price+m.kI*(z['inv']-x[j][sl,18])-(marginal.reshape(length,8)*sdf).mean(1)
    f = {key:w.reshape(length,8,*w.shape[1:]) for key,w in child.items()}
    reported = m.conditions(x[j][sl],z,f,False,t.prob).reshape(length,m.nu)[:,19]
    np.testing.assert_allclose(derivative,reported,rtol=0,atol=1e-11)
    return derivative


def review(t,x,v):
    outcome = []
    for j,u in enumerate(v):
        low,acc,settle,first = np.inf,0.,0.,None
        amin,bmin,dual,err,zero,positive = np.inf,np.inf,0.,0.,0,0
        failures = 0
        for k in range(0,len(u),320):
            a = slice(k,k+320)
            X,V = x[j][a],u[a]
            z = t.allocation(X,V)
            data = path.audit.detail(t,X,z)
            other = {name:w for name,w in data['margins'].items() if name!='inv'}
            require('inv' in data['margins'],'Scope')
            floor = np.minimum.reduce(list(other.values()))
            g = opportunity(t,x,v,j,k,len(X),z)
            I = z['inv']
            e = np.maximum(abs(I*g),abs(np.minimum(I,g)))
            require(np.isfinite(e).all() and np.isfinite(floor).all(),'Stock complementarity')
            zero += int((abs(I)<=T['raw']).sum())
            positive += int((g>T['raw']).sum())
            amin = min(amin,float(I.min()))
            bmin = min(bmin,float(g.min()))
            dual = max(dual,float(g.max()))
            err = max(err,float(e.max()))
            acc = max(acc,float(data['acc'].max()))
            low = min(low,float(floor.min()))
            settle = max(settle,float(data['settle'].max()))
            bad = (data['acc']>T['raw'])|(floor<=0)|(data['settle']>T['settlement'])|(e>T['raw'])
            failures += int(bad.sum())
            if first is None and bad.any():
                i = int(np.flatnonzero(bad)[0])
                first = dict(row=k+i,inv=float(I[i]),gap=float(g[i]),
                             floor={k:float(y[i]) for k,y in other.items() if y[i]<=0},
                             abs_error=float(data['acc'][i]))
        outcome.append(dict(level=j,count=len(u),terminal=j==len(v)-1,minimum=low,acc=acc,
                       settlement=settle,bad=failures,first=first,stock_min=amin,dual_min=bmin,
                       dual_max=dual,stock_error=err,zero=zero,positive_dual=positive))
    return outcome


def solve_stage(t,folder,depth,hint,strategy):
    private_directory(folder)
    row = dict(case=t.id,depth=depth,closure=t.closure,policy=t.artifact,sha256_lf=fingerprints(FILES),
               strategy=strategy,lam=t.lam,passed=False,solved=False)
    v = None
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(depth,hint)
            counts = path.root.levels(t,x,v)
            detail = review(t,x,v)
            original = t.errors(x,v)
        file = folder/'solution.npz'
        with file.open('xb') as f:
            np.savez_compressed(f,**{k+str(j):u for k,a in [('x',x),('v',v)] for j,u in enumerate(a)})
        numeric = max(*original['raw'],max(a['gap'] for a in counts),
                      max(a['stock_error'] for a in detail))<=T['raw'] and max(original['score'])<=T['normalized']
        row.update(active=counts,levels=detail,errors=original,artifact=digest(file),solved=numeric,
                   passed=bool(numeric and all(a['bad']==0 for a in detail)))
    except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as e:
        row.update(error=type(e).__name__,detail=str(e))
    row.update(trace=t.trace)
    write_json(folder/'audit.json',row)
    print('Saved',t.id,t.closure,depth,strategy,t.lam,row['solved'],row['passed'],
          [a['zero'] for a in row.get('levels',[])],row.get('detail','')[:150],flush=True)
    return row,v


def continue_stage(t,parent,depth):
    prev = last = None
    h = path.P['start']
    x0,x1 = 0.,0.
    index = 0
    while x1<1.:
        a = t.lam = min(1.,x1+h)
        guess = last if prev is None else [u+(a-x1)/(x1-x0)*(u-v)
                                          for u,v in zip(last,prev,strict=True)]
        row,v = solve_stage(t,parent/f't{index:03}',depth,guess,'continuation')
        if not row['solved']:
            h = (a-x1)*.5
            if h<path.P['smallest']:
                return row,None
        else:
            x0,x1,prev,last = x1,a,last,v
            h = min(path.P['largest'],h*(2 if len(t.trace)-1<=5 else 1))
        index += 1
    return row,last


def job(run,local,parts,base,out,id,closure,last,continuation,resume):
    t = Floor(run,local,parts,id,closure)
    tag = Path(f'c{id:03}')/closure
    v = None
    for d in range(1,last+1):
        sub = out/tag/f'd{d}'
        direct = sub/'direct'
        earlier = base/tag/f'd{d}'
        if resume and (direct/'audit.json').is_file():
            row = read(direct/'audit.json')
            require(row['sha256_lf']==fingerprints(FILES) and
                    (row['case'],row['closure'],row['depth'])==(id,closure,d),'Resume plan')
            if row['solved']:
                require(digest(direct/'solution.npz')==row['artifact'],'Resume witness')
                with np.load(direct/'solution.npz',allow_pickle=False) as f:
                    v = [f['v'+str(j)] for j in range(d+1)]
        else:
            hint = v
            rule = 'grow'
            if (earlier/'audit.json').exists():
                r,candidate = path.root.load(t,earlier,d)
                if r['solved']:
                    hint = candidate
                    rule = 'capacity'
            t.lam = 1.
            row,v = solve_stage(t,direct,d,hint,rule)
        if not row['solved'] and continuation:
            row,v = continue_stage(t,sub,d)
        if not row['passed'] or row['lam']!=1.:
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['run','local','base','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--id',type=int,nargs='+',choices=P['cases'],required=True)
    p.add_argument('--closure',choices=P['boundary'],required=True)
    p.add_argument('--last',type=int,choices=P['depths'],default=5)
    p.add_argument('--continuation',action='store_true')
    p.add_argument('--resume',action='store_true')
    args = vars(p.parse_args())
    for i in args.pop('id'):
        job(id=i,**args)
