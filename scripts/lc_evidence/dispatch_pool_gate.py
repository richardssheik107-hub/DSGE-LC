"""#800. Does pooling eligible receipts help before any new equilibrium solve?"""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_pool_resources as direct, dispatch_pool_order as contract,
               dispatch_commit_prices as earlier)
from .record import ROOT,read,require,fingerprints,digest


check = earlier.check
ces = check.ces
old = check.old
REG = ROOT/'references/lc_evidence_dispatch_pool_gate_20261229.json'
FILES = list(dict.fromkeys([*direct.FILES,*contract.FILES,*earlier.FILES,
                earlier.PUBLIC,REG,Path(__file__).resolve()]))
FOLDER = 'pool800'
T = ces.T
EPS = check.TOL


def signature():
    require(read(REG)['precision']==dict(raw=T,physical=EPS,log=.01,identity=1.e-10,bisection=44),
            'Original residuals and resource inversion')
    return old.canonical(fingerprints(FILES))


def transform(p,s,c,L):
    """Reuse #793 in total quantities G. The fee is charged only above G=L+star."""
    a = s+c
    require(s==p['s'] and min(s,c)>0. and p['n']+a<1. and (L>0.).all(),
            'Joint diminishing returns and positive pickups')
    k = p['resource']-c*np.log(L)+s*np.log(s/a)+c*np.log(c/a)
    return dict(p,s=a,resource=k,star=p['star']+L,flex=p['flex']+L)


def inverse(p,L):
    """Favorable zero-quantity inequality, then a bracketing positive root."""
    def surplus(f):
        return ces.net(p,f+L,p['lo'],p['hi'])+T
    corner = surplus(np.zeros(72))
    lo = np.zeros_like(L)
    hi = np.maximum(.01,p['flex']-L)
    for _ in range(28):
        bad = surplus(hi)<0.
        if not bad.any():
            break
        hi[bad] *= 2.
    require((surplus(hi)>=0.).all(),'Upper endpoint supports labor')
    for _ in range(44):
        mid = .5*(hi+lo)
        bad = surplus(mid)<0.
        lo = np.where(bad,mid,lo)
        hi = np.where(bad,hi,mid)
    # A zero close enough to the threshold stays eligible. Round down one
    # additional width on positive roots, never up to an artificial purchase.
    must = corner< -1.e-10
    low = np.where(must,np.maximum(0.,2.*lo-hi),0.)
    require((surplus(low)[must]<0.).all() and (surplus(hi)>=0.).all()
            and np.max(hi-lo)<=EPS,'Conservative lower bracket')
    return low,must,hi-lo


def ordered(r,z,first,second):
    p = ces.parameters(r,first,second)
    L = np.r_[r['picked1'],r['picked2'].ravel()]
    for name in ('picked','P','flex','Q'):
        for level in ('1','2'):
            require(np.max(abs(r[name+level]-z[name+level]))<1.e-10,'Common #789 / #793 units')
    new = transform(p,r['alpha_s'],r['alpha_c'],L)
    Y,W,N = ces.totals(new,new['flex'])
    cw = W/(N+p['Q']/p['al'])
    peak = 0.
    for s in range(8):
        idx = [s,*range(8+s*8,16+s*8)]
        x = direct.resources(r,s,p['Q'][idx],p['flex'][idx],p['P'][idx])
        for a,k in ((Y,'output'),(W,'wage'),(cw,'worker'),
                    (p['P']+p['k']*np.maximum(p['flex']-p['star'],0.),'V')):
            peak = max(peak,float(np.max(abs(a[idx]-x[k]))))
    require(peak<1.e-10,'Independent level reconstruction')
    floor,pos,width = inverse(new,L)
    order = contract.bounds(z,pos[:8],pos[8:].reshape(8,8),floor[:8],floor[8:].reshape(8,8))
    balance = ces.net(new,new['flex'],p['Q'],p['Q'])
    # Include both the linked and the #793 consumption pressure diagnostics.
    misses = (balance<p['pressure']-T).sum(axis=1)
    require(pos.sum()+order['available_zero']==72,'Identical corner support')
    return floor,dict(order=order,peak=peak,width=float(width.max()),
                       required=int(pos.sum()),misses=misses.tolist(),
                       extra=int(np.sum(floor>p['flex']+EPS)))


def run(lab,edition):
    folder = lab/FOLDER
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Local archive')
    folder.mkdir(exist_ok=True)
    target = folder/(edition+'.json')
    require(not target.exists() and not target.with_suffix('.npz').exists(),'Preserve both tapes')
    key = signature()
    earlier.verify(read(earlier.PUBLIC))
    inputs = old.sources(lab,edition)
    supply = dict(check.floor.resource.load(lab,edition))
    e = np.eye(15)[-1]
    records,proofs,info = {},[],{}
    for d,(raw,panel,box,quotes,truth,known) in inputs.items():
        for i in range(len(raw['Q'])):
            z,r = old.item(raw,i),old.item(supply[d],i)
            first,second = [old.item(panel[k],i) for k in ('first','second')]
            low,info[f'{d}_{i}'] = ordered(r,z,first,second)
            for s in range(8):
                eq = old.pair.system(first,second,box,'installed',True,s)
                for t in range(8):
                    if known[i,s,t]<=0:
                        continue
                    tau = low[[s,8+8*s+t],None]/z['Q']*e-check.flows(first,second,s,t)
                    bands = old.cap.box_rows(old.item(quotes,8*i+s),truth,t)
                    system = np.vstack((eq(t),bands,tau))
                    ok,w,stat = old.solver.solve(system,edition)
                    # If infeasible, subtract the worst effect of any residual
                    # stationarity over the known physical decision rectangle.
                    margin = None
                    if not ok:
                        margin = float(w@system[:,-1]-1.e3*np.linalg.norm(w@system[:,:-1],1)
                                       -EPS*np.sum(abs(w))-1.e-10)
                        require(margin>0.,'Stable separation with room for roundoff')
                    proofs.append(w)
                    records[f'{d}_{i}_{s}_{t}'] = dict(ok=ok,stat=stat,margin=margin)
        print(edition,d,len(info),len(records),flush=True)
    require(signature()==key and len(records)==6343 and len(info)==216,'Every parent and pair')
    np.savez(target.with_suffix('.npz'),ends=np.cumsum([len(w) for w in proofs]),values=np.concatenate(proofs))
    old.store(target,dict(source=key,id=800,edition=edition,records=records,info=info,
                       proof=digest(target.with_suffix('.npz'))))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    run(**vars(cli.parse_args()))
