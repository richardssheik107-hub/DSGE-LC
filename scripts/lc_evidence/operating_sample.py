"""Finite-sample joint comparisons and moment checks without matching endpoint variances."""
import argparse
from pathlib import Path
import numpy as np

from . import operating_moments as joint
from .record import (VERIFY,check_hashes,read,require,private_directory,write_json,
                     fingerprints,finish,close,digest)

sr,lo,pi = joint.sr,joint.lo,joint.pi
OUT = VERIFY/'lc_evidence_operating_sample_20261220.json'
FILES = [*joint.FILES,joint.OUT,Path(__file__).resolve()]
LABELS = ['now','lag','price','plan','lag_miss','pq','strength','four','five','K','B','five_K','five_B']
PLAN = dict(seed=202612205402,paths=32768,months=69,block=512,kernel=16,
            masks=['all','june','both'],endpoints=['drop_lag_variance','drop_both_variances'],
            note='Same signs for all designs, 28-month time series or the stated event omissions. '
                 'Two sided descriptive ranges on survey-implied bases from 32 changes. '
                 'Counts of historical-size events, not a joint confidence set or a selection rule.')


def tape():
    rng = np.random.default_rng(PLAN['seed'])
    return rng.integers(16,size=(PLAN['paths'],69),dtype=np.int8)


def filters(raw,q,pairs):
    x,l,y,F = raw
    # Leave actual date indices unchanged when excluding a release.
    H = np.stack([x,l,y,y-F]).reshape(-1,63*3)
    K = np.stack([q,pairs[0][1],pairs[1][1]])
    K -= K.mean(axis=1,keepdims=True)
    return np.vstack([np.pad(H,((0,0),(0,18))),K.reshape(-1,69*3)])


def scores(values,mask,t):
    # mask removes matched outcomes only, not shocks or endpoints in other series.
    v = values[:,:,mask]
    v -= v.mean(2,keepdims=True)
    G = v@v.transpose(0,2,1)
    x,l,q,_ = np.sqrt(G.diagonal(axis1=1,axis2=2)).T
    require(min(min(x),min(l),min(q))>0,'Zero price/output scale')
    a,b = G[:,0,2]/(x*q),G[:,1,2]/(l*q)
    p,r = x/q,(G[:,0,2]-G[:,0,3])/(x*q)
    d = G[:,1,3]/(q*q)
    now,lag,price,plan,miss = (a>=t['cq']/t['p'], b>=t['cl']/t['l'],
            p>=t['p'],r>=t['cf']/t['p'],d>=t['lag_miss'])
    pq = now & lag
    strong = pq & price
    four = strong & plan
    return [now,lag,price,plan,miss,pq,strong,four,four & miss],d


def sample(H,eps,windows,box):
    batches = {s:[] for s in windows}
    tails = {s:[] for s in windows}
    for z in np.split(eps,len(eps)//PLAN['block']):
        out = z@H.T
        plan = out[:,:112].reshape(-1,4,28)
        qty,k,b = np.linalg.norm(out[:,112:].reshape(-1,3,32),axis=2).T
        require(min(qty)>0,'Constant production')
        K = (k>=box['lo']*qty)&(k<=box['hi']*qty)
        B = (b>=box['lo']*qty)&(b<=box['hi']*qty)
        for label,(mask,t) in windows.items():
            passed,d = scores(plan,mask,t)
            test = np.array([*passed,K,B,passed[-1]&K,passed[-1]&B])
            batches[label].append(test.sum(1))
            tails[label].append(d)
    return {s:(np.sum(batches[s],0),np.quantile(np.concatenate(tails[s]),[.5,.975,.999,1]))
            for s in windows}


def relax(values):
    out = {}
    for label,sel in zip(PLAN['endpoints'],([0,1,3],[1,3]),strict=True):
        d = {}
        for k,ix in [('price',sel),('plus_plan',sel+[4,5]),
                     ('plus_scales',sel+[4,5,6,7]),
                     ('plus_utilization',sel+[4,5,6,7,8,9,10,11])]:
            eq = sum(i<=7 for i in ix)
            block = values[:,ix]
            r = joint.cuts(block,eq)
            joint.verify(r,block,eq)
            d[k] = r
        out[label] = d
    return out


def summary(rows):
    v = {k:[r[k] for r in rows] for k in LABELS}
    return dict(counts={k:[int(min(u)),float(np.median(u)),int(max(u))] for k,u in v.items()},
                nonzero={k:int(np.count_nonzero(u)) for k,u in v.items()},
                largest_tail=max(r['p999'] for r in rows),above_p999=int(sum(
                r['p999']>=r['target'] for r in rows)))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==PLAN['masks'] and
            v['designs']==288 and v['n']==PLAN['paths']*288,'Design')
    for z in v['windows'].values():
        require(list(z['counts'])==LABELS and list(z['relax'])==PLAN['endpoints'],'Scope')
        for k,u in z['counts'].items():
            require(0<=u[0]<=u[1]<=u[2]<=PLAN['paths'] and 0<=z['nonzero'][k]<=288 and
                    bool(z['nonzero'][k])==bool(u[2]),'Counts')
        for u in z['relax'].values():
            require(len(u)==4 and all(-1.e-9<=w['upper']-w['lower']<=joint.PLAN['tolerance']
                    for w in u.values()),'Duality')
    return v


def run(base,source,out):
    private_directory(out)
    v = joint.validate(read(joint.OUT))
    box = read(lo.OUT)['market']['samples']['latest_aggregate_monthly']['implied']
    sig = fingerprints(FILES)
    windows = {s:joint.observations(base,joint.PLAN['windows'][s]) for s in PLAN['masks']}
    signs = tape()
    with (out/'tape.npy').open('xb') as f:
        np.save(f,signs,allow_pickle=False)
    codes = sr.Starts(next(sr.designs())).eps
    require(np.unique(codes,axis=0).shape==(16,4) and (abs(codes)==1).all(),'Kernel')
    eps = codes[signs,:3].reshape(len(signs),-1)
    items = []
    refs = {s:[] for s in windows}
    bounds = read(lo.OUT)['market']['samples']['latest_aggregate_monthly']
    for i,r,raw,q,pairs in joint.loads(source):
        z = sample(filters(raw,q,pairs),eps,windows,box)
        for k,(mask,t) in windows.items():
            counts,Q = z[k]
            require(t==v['windows'][k]['empirical'],'Target')
            ref,_ = joint.matrices(raw,q,pairs,mask,t,bounds)
            refs[k].append(ref)
            vals = {name:int(n) for name,n in zip(LABELS,counts,strict=True)}
            require(vals['five']<=min(vals['lag_miss'],vals['four']) and
                    max(vals['five_B'],vals['five_K'])<=vals['five'],'Nested counts')
            items.append(dict(id=i,window=k,**vals,median=Q[0],p975=Q[1],p999=Q[2],
                              maximum=Q[3],target=t['lag_miss']))
        if i%24==23:
            print('simulations',i+1,flush=True)
    stats = {s:dict(**summary([r for r in items if r['window']==s]),relax=relax(np.array(refs[s])))
             for s in windows}
    rec = validate(dict(sha256_lf=sig,plan=PLAN,windows=stats,designs=len(items)//3,
                        n=PLAN['paths']*len(items)//3,tape=digest(out/'tape.npy')))
    return finish(out,rec,{'counts.csv':items})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','source','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.source,a.out)
    if a.publish:
        write_json(OUT,validate(v))
