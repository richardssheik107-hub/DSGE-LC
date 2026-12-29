"""#795. Vary the observed price paths before imposing any intertemporal margins."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_commit_stress as prev
from .record import ROOT,read,require,digest,fingerprints


old = prev.old
floor = prev.job
ces = floor.ces
REG = ROOT/'references/lc_evidence_dispatch_commit_reprice_20261229.json'
FILES = [*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve()]
FOLDER = 'prices795'
PRICE = ('frozen','actual_upper')
CHECK = ('first','second','both')
TOL = 1.e-9


def signature():
    require(read(REG)['tolerance']==dict(gate=ces.T,lp=TOL,band=.01),'Unchanged thresholds')
    return old.canonical(fingerprints(FILES))


def economic(p,spot):
    """Invert the relaxed final resource inequality at each of the two price limits."""
    z = dict(p,P=spot)
    def diff(f):
        return ces.net(z,f,z['lo'],z['hi'])+ces.T
    upper = np.broadcast_to(z['flex'],spot.shape).copy()
    lower = np.zeros_like(upper)
    for _ in range(30):
        fail = diff(upper)<0.
        if not fail.any():
            break
        upper[fail] *= 2.
    require((diff(upper)>=0.).all(),'Invert the monetary bound, no ceiling on receipts')
    for _ in range(40):
        x = .5*(upper+lower)
        bad = diff(x)<0.
        upper = np.where(bad,upper,x)
        lower = np.where(bad,x,lower)
    require((diff(lower)<0.).all() and (diff(upper)>=0.).all()
            and np.min(lower)>0. and np.max(upper-lower)<=1.e-9,
            'Optimistic crossing bracket')
    # An extra bracket width on the conservative side avoids counting
    # equality-roundoff as an exclusion at a changing market price.
    low = 2.*lower-upper
    require(np.min(low)>0. and np.max(diff(low))<0.,'Strictly negative net')
    return low,float(np.max(upper-lower))


def prices(p,P,truth):
    lo,hi,_,_ = old.cap.market._log_band(truth)
    require(np.all(hi>=lo) and P>0.,'Actual sign intervals')
    ratio = P*np.exp(np.cumsum(hi[:,0]))
    return np.vstack((p['P'],np.repeat(ratio,[8,64])))


def flows(first,second,s,t):
    """Realized receipts in parent output units, from the stock equations."""
    e = np.eye(15)
    x = e[5]-e[1]+(first['flex'][s]-first['q'][s])*e[-1]
    y = e[6+t]+.99*e[1]-e[2]+(second['flex'][s,t]-second['q'][s,t])*e[-1]
    return np.stack((x,y))


def solve(rows,threshold,edition):
    blocks,answers,proof = [],[],[]
    for k in range(2):
        tau = threshold[k]
        data = []
        for t in range(3):
            if t==2 and not all(answers[-2:]):
                answers.append(False)
                data.append(dict(accept=False,subset=True))
                continue
            if t==2 and all(answers[-2:]):
                prior = [v for v in proof[-2:] if len(v)==15 and (tau@v).max()<=TOL]
                if prior:
                    answers.append(True)
                    data.append(dict(accept=True,shared=True))
                    continue
            a = np.vstack((rows,tau if t==2 else tau[t]))
            accepted,w,stat = old.solver.solve(a,edition)
            data.append(dict(accept=accepted,stats=stat))
            answers.append(accepted)
            proof.append(w)
        blocks.append(data)
    return blocks,proof


def run(lab,edition,lane):
    at = perf_counter()
    folder = lab/FOLDER
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Signed private releases')
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f'{edition}{lane}.json'
    require(not path.exists() and not path.with_suffix('.npz').exists(),'New price reassessment')
    prev.verify(read(prev.PUBLIC))
    source = signature()
    evidence = old.sources(lab,edition)
    supply = dict(floor.resource.load(lab,edition))
    records,proofs,cert = {},[],{}
    scale = np.eye(15)[-1]
    for d,(raw,panel,box,quotes,truth,known) in evidence.items():
        r = []
        for i in range(lane,len(raw['P']),8):
            z = old.item(supply[d],i)
            first,second = [old.item(panel[k],i) for k in ('first','second')]
            p = ces.parameters(z,first,second)
            upper = prices(p,raw['P'][i],truth)
            low,width = economic(p,upper)
            den = raw['Q'][i]
            require(abs(den-z['parent_Q'])<1.e-10 and (low[0]<=p['flex']).all() and
                    np.min((low[0]-low[1])*(upper[1]-upper[0]))>=-1.e-12,
                    'Labor test at D; more revenue can only help')
            cert[f'{d}_{i}'] = width
            for s in range(8):
                eq = old.pair.system(first,second,box,'installed',True,s)
                for t in range(8):
                    base = eq(t)
                    index = (s,8+s*8+t)
                    tau = low[:,index,None]/den*scale-flows(first,second,s,t)
                    blocks = []
                    for mode in range(2):
                        if mode and not known[i,s,t]>0:
                            blocks.append(None)
                            continue
                        rows = base if not mode else np.vstack((base,
                             old.cap.box_rows(old.item(quotes,8*i+s),truth,t)))
                        block,weights = solve(rows,tau,edition)
                        blocks.append(block)
                        proofs.extend(weights)
                    r.append(dict(id=[i,s,t],blocks=blocks))
        records[d] = r
        print(edition,lane,d,len(proofs),round(perf_counter()-at,2),flush=True)
    require(source==signature(),'Stable price screen')
    np.savez(path.with_suffix('.npz'),ends=np.cumsum([len(w) for w in proofs]),
             values=np.concatenate(proofs))
    old.store(path,dict(id=795,source=source,edition=edition,lane=lane,width=cert,records=records,
                        proof=digest(path.with_suffix('.npz'))))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument('--edition',choices=('A','B'),required=True)
    parser.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(parser.parse_args()))
