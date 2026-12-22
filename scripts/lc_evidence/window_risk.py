"""Paired finite histories under equipment laws with identical column variances."""
import argparse
from pathlib import Path

import numpy as np

from . import queued_availability_path as qp
from .record import VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, require, write_json

am,jd = qp.am,qp.am.jd
SPEC = VERIFY/'lc_evidence_window_risk_scope_20261223.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_window_risk_20261223.json'
FILES = list(dict.fromkeys([*am.FILES,am.OUT,Path(qp.__file__).resolve(),SPEC,Path(__file__).resolve()]))
LENGTHS = [hi-lo for lo,hi in PLAN['times']]
EVENTS = ['quantity','relative','both','both_and_pq','four_signs_both','both_and_four_signs']
DATES = ['short','extended','stacked']
LAW = PLAN['laws']


def check_plan():
    require(qp.pr.pq.KEYS==PLAN['policies'] and qp.FAMILIES==PLAN['families']
            and LENGTHS==[11,15] and len(am.SHOCKS)==51 and
            list(jd.PLAN['calendar'].values())==PLAN['times'] and
            jd.PLAN['sources']==PLAN['sources'],'Scope')
    require(LAW==['native','balanced','rare'] and PLAN['rare_denominator']==256
            and PLAN['sample_sizes']==[8192,32768,32768] and len(set(PLAN['seeds']))==3
            and not set(PLAN['seeds']).intersection(jd.PLAN['pcg64']),'Independent tapes')
    for k in qp.am.study.SCENARIOS:
        require(sum(1 for x in qp.am.study.SCENARIOS if x[0]==k[0])==16,'Technology counts')


def exposure(g):
    """Uncentered observations from dates 53:68. Avoid wrapping negative ages."""
    require(g.shape==(69,13,51) and np.isfinite(g).all(),'News grid')
    a = np.full((69,51,7,15),0.)
    for k in range(15):
        t = k+53
        p = g[t::-1].transpose(0,2,1)
        def change(j):
            z = p[:,:,j].copy()
            z[:-1] -= p[1:,:,j]
            return z
        a[:t+1,:,0,k] = change(0)
        a[:t+1,:,1,k] = change(1)
        a[:t+1,:,2,k] = change(2)
        a[:t+1,:,3,k] = p[:,:,4]-p[:,:,0]
        a[:t+2,:,4,k] = g[t+1::-1,0]
        a[:t+1,:,4,k] -= p[:,:,0]
        a[:t,:,5,k] = change(0)[1:]
        a[:t+1,:,6,k] = change(11)-change(10)
    return a


def geometry(g,a):
    """Independent contraction against 135, and the implied population-of-histories comparison."""
    ratios = dict(native=[],equipment=[])
    error = 0.
    for span,n in zip(PLAN['times'],LENGTHS,strict=True):
        z = a[:,:,:,:n]-a[:,:,:,:n].mean(3,keepdims=True)
        gram = np.einsum('acjt,ackt->cjk',z,z)/(n-1)
        y = np.stack([gram[:,i,j] for i,j in [(j,j) for j in range(7)]+jd.PAIRS],1)
        error = max(error,float(abs(am.moments(g,span)-y).max()))
        for k,factor in [('native',0.),('equipment',1/16)]:
            d = y[:3].sum(0)+factor*y[3:].sum(0)
            ratios[k].append(np.sqrt(d[[1,6]]/d[0]))
    close(error,0.,1.e-12)
    return dict(error=error,ratios={k:(a/b).tolist() for k,(a,b) in ratios.items()})


def tape(seed,n,chunk):
    """Match primitive draws across rules and across laws, keeping native innovations independent."""
    demand,plant = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    for start in range(0,n,chunk):
        size = min(chunk,n-start)
        x = demand.integers(2,size=(size,69,3),dtype=np.int8)
        y = plant.integers(256,size=(size,69,48),dtype=np.uint8)
        yield x*2-1,y


def equipment(y):
    """Mean zero, variance 1/16 for both laws. Rare events raise the loss of usable capacity."""
    r = PLAN['rare_denominator']
    # Cast before subtracting. One byte is used for both contrasts, with no coupling over time.
    return ((y<128).astype(float)-.5)*.5, ((y==0).astype(float)*r-1.)/(4*np.sqrt(r-1.))


def simulation(a,seed,n):
    w = [np.ascontiguousarray(a[:,s].reshape(-1,105)) for s in [slice(None,3),slice(3,None)]]
    output = {k:[] for k in LAW}
    for x,y in tape(seed,n,PLAN['chunk']):
        original = x.reshape(len(x),-1)@w[0]
        eq = equipment(y)
        for i,k in enumerate(LAW):
            v = original if not i else original+eq[i-1].reshape(len(y),-1)@w[1]
            paths = v.reshape(-1,7,15)
            output[k].append(np.stack([jd.features(paths[:,:,:t]) for t in LENGTHS],axis=1))
    return {k:np.concatenate(rows) for k,rows in output.items()}


def joint(a):
    """The two scale comparisons and all signs come from a single history."""
    require(a.ndim==3 and a.shape[1:]==(2,12) and np.isfinite(a).all(),'Paired windows')
    dif = a[:,0,[8,10]]-a[:,1,[8,10]]
    pq = np.all(a[:,:,0]>0,axis=1)
    four = pq & np.all((a[:,:,1]<0)&(a[:,:,2]>0)&(a[:,:,2]>a[:,:,3]),axis=1)
    return np.exp(dif),pq,four


def frequency(values,threshold):
    ratio,pq,four = joint(values)
    q,r = (ratio>=threshold).T
    return [int(v.sum()) for v in (q,r,q&r,q&r&pq,four,q&r&four)]


def tail(train,samples,target):
    mu,sd = train.mean(0),train.std(0,ddof=1)
    require(sd.min()>0.,'Feature scale')
    z = (train-mu)/sd
    cov = (z.T@z)/(len(z)-1)
    obs = (target-mu)/sd
    result = []
    for ridge in PLAN['ridges']:
        m = np.linalg.inv((1.-ridge)*cov+ridge*np.eye(len(sd)))
        ds = jd.square(obs,m)
        counts = [int((jd.square((r-mu)/sd,m)>=ds).sum()) for r in samples]
        result.append(dict(distance=float(ds),counts=counts))
    return result


def compare(simulations,targets):
    market = np.array([[targets[k][s] for k in DATES[:2]] for s in PLAN['sources']])
    threshold = joint(market)[0]
    require(np.allclose(threshold[0],threshold[1],rtol=1.e-12),'Same route target')
    report = {}
    for law in LAW:
        train,*ref = [x[law] for x in simulations]
        v = report[law] = dict(
            bands=[np.quantile(joint(v)[0],PLAN['levels'],axis=0).tolist() for v in ref],
            events=[frequency(v,threshold[0]) for v in ref],scores={})
        for i,s in enumerate(PLAN['sources']):
            v['scores'][s] = {}
            for j,d in enumerate(DATES):
                def select(x):
                    return x[:,j] if j!=2 else x.reshape(len(x),24)
                v['scores'][s][d] = tail(select(train),[select(x) for x in ref],select(market)[i])
    return report


def rows(report):
    for key,design in report['cases'].items():
        for law,v in design['laws'].items():
            for source,d in v['scores'].items():
                for date,items in d.items():
                    for ridge,r in zip(PLAN['ridges'],items,strict=True):
                        yield dict(policy=key,law=law,source=source,window=date,ridge=ridge,
                                   distance=r['distance'],first=r['counts'][0],second=r['counts'][1])


def validate(report):
    check_plan()
    check_hashes(report,FILES)
    target = read(jd.OUT)['targets']
    obs = np.array([[target[k][s] for k in DATES[:2]] for s in PLAN['sources']])
    require(report['plan']==PLAN and report['threshold']==joint(obs)[0][0].tolist() and
            list(report['cases'])==[k+'_'+f for k in PLAN['policies'] for f in PLAN['families']],
            'Frozen scope')
    n = PLAN['sample_sizes'][1]
    for item in report['cases'].values():
        require(list(item['laws'])==LAW and item['expectation']['error']<1.e-12
                and np.min(list(item['expectation']['ratios'].values()))>0.,'Coverage')
        for y in item['laws'].values():
            require(list(y['scores'])==PLAN['sources'] and len(y['events'])==2,'Both sources')
            b = np.array(y['bands'])
            require(b.shape==(2,3,2) and b.min()>0. and np.all(np.diff(b,axis=1)>=0.),'Bands')
            for q,r,both,pq,four,hit in y['events']:
                require(0<=hit<=pq<=both<=min(q,r)<=max(q,r)<=n and hit<=four<=n,'Nested events')
            for s in y['scores'].values():
                require(list(s)==DATES,'No window removed')
                for items in s.values():
                    require(len(items)==len(PLAN['ridges']),'No ridge removed')
                    for d in items:
                        require(np.isfinite(d['distance']) and d['distance']>=0. and
                                len(d['counts'])==2 and 0<=min(d['counts'])<=max(d['counts'])<=n,'Ranks')
    return report


def run(out,columns):
    private_directory(out)
    check_plan()
    target = jd.validate(read(jd.OUT))['targets']
    obs = np.array([[target[k][s] for k in DATES[:2]] for s in PLAN['sources']])
    report = dict(plan=PLAN,sha256_lf=fingerprints(FILES),threshold=joint(obs)[0][0].tolist(),cases={})
    for key in PLAN['policies']:
        for family in PLAN['families']:
            g = qp.Tangent(key,family).responses(key)
            if columns is not None:
                with np.load(columns,allow_pickle=False) as z:
                    close(float(abs(g-z[key+family]).max()),0.,1.e-11)
            a = exposure(g)
            stats = geometry(g,a)
            sim = [simulation(a,seed,n) for seed,n in zip(PLAN['seeds'],PLAN['sample_sizes'],strict=True)]
            name = key+'_'+family
            report['cases'][name] = dict(expectation=stats,laws=compare(sim,target))
            print(name,flush=True)
    return finish(out,validate(report),{'ranks.csv':list(rows(report))})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('out','columns'):
        cli.add_argument('--'+arg,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.out is None:
        require(args.columns is None and not args.publish,'Output required')
        validate(read(OUT))
    else:
        v = run(args.out,args.columns)
        if args.publish:
            write_json(OUT,v)
