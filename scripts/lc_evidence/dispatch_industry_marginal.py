"""#861. Separate plan location and inventory distribution in archived D scores."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from . import dispatch_forecast_release as old, dispatch_industry_basis as basis
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_marginal_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,REG,Path(basis.__file__).resolve(),
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_marginal.py']))
ARMS = ('D','plan','stock','paired','ann','ann_stock','archive','centred')
KEYS = ('energy','scaled','crps_P','crps_Q','crps_I','crps_B','prob_build','brier_build')
TOL = 1.e-11


def signature():
    require(read(REG)['id']==861,'Registration')
    return basis.canonical(fingerprints(FILES))


def couple(x,history):
    """One-dimensional quantile transport. Split every tied source atom symmetrically."""
    n,m = len(x),len(history)
    require(x.shape==(n,4) and history.shape==(m,) and n*m>0
            and np.isfinite(x).all() and np.isfinite(history).all(),'Finite nonempty panel')
    values = np.sort(history-history.mean())+x[:,2].mean()
    _,inverse,count = np.unique(x[:,2],return_inverse=True,return_counts=True)
    stop = (np.cumsum(count)*m)[inverse]
    start = stop-count[inverse]*m
    tgt = np.arange(m)*n
    atoms = np.maximum(0,np.minimum(stop[:,None],tgt+n)-np.maximum(start[:,None],tgt))
    w = atoms/(n*m*count[inverse,None])
    require(abs(w.sum(0)-1/m).max()<TOL and abs(w.sum(1)-1/n).max()<TOL,
            'Transport preserves both marginals and all tied rows')
    a,b = np.nonzero(w)
    y = x[a].copy()
    y[:,2] = values[b]
    weight = w[a,b]
    require(abs(weight@y-x.mean(0)).max()<TOL,'No location leakage')
    return y,weight


def weighted(a,w,y,scale):
    n = len(w)
    require(n and a.shape==(n,4) and np.all(w>0) and abs(w.sum()-1)<TOL
            and np.all(scale>0),'Proper probability measure')
    def score(v):
        half = sum(float(w[i:i+128]@(cdist(v[i:i+128],v)@w)) for i in range(0,n,128))*.5
        return float(np.linalg.norm(v,axis=1)@w-half)
    diff = a-y
    es,scaled = score(diff),score(diff/scale)
    crps = []
    for col in diff.T:
        ix = np.argsort(col)
        p = w[ix]
        half = (p*(2*np.cumsum(p)-1-p))@col[ix]
        crps.append(float(w@abs(col)-half))
    prob = float(w@(a[:,2]>0))
    return dict(zip(KEYS,(es,scaled,*crps,prob,float((prob-(y[2]>0))**2)),strict=True))


def one(d,i,used,scale):
    x,y = d['branches'][i],d['actual'][i]
    errors = (d['actual']-d['w'])[used]
    loc = float(d['plan'][i]-d['model_plan'][i])
    ann = float(d['plan'][i]-x[:,1].mean())
    rotated,w = couple(x,errors[:,2])
    out = {}
    for name in ARMS:
        if name in ('archive','centred'):
            vals = (d['w'][i]+errors if name=='archive'
                    else x.mean(0)+(errors-errors.mean(0)))
            weight = np.full(len(vals),1/len(vals))
        else:
            if name in ('stock','paired','ann_stock'):
                vals,weight = rotated.copy(),w
            else:
                vals,weight = x.copy(),np.full(len(x),1/len(x))
            if name in ('plan','paired'):
                vals[:,1] += loc
            if name in ('ann','ann_stock'):
                vals[:,1] += ann
        out[name] = weighted(vals,weight,y,scale)
    for name in ('D','archive'):
        vals = x if name=='D' else d['w'][i]+errors
        ref = old.scores.metrics(vals,y,scale)
        require(max(abs(out[name][v]-ref[v]) for v in ('energy','scaled'))<TOL,
                'Rebuild original probabilities')
    for left,right,j in [('D','stock','Q'),('plan','paired','Q'),('D','plan','I'),
                         ('stock','paired','I'),('stock','centred','I'),('ann','ann_stock','Q')]:
        require(abs(out[left]['crps_'+j]-out[right]['crps_'+j])<TOL,
                'Unaltered marginal score')
    clock = d['clock'][d['dates'][i]]
    return dict(index=i,n=len(errors),training=np.flatnonzero(used).tolist(),
                before_score=clock['plan_public'] is not None and clock['plan_public']<clock['score_day'],
                before_month=clock['plan_public'] is not None and clock['plan_public']<clock['month_start'],
                scores=out)


def changes(a,b):
    v = a-b
    leave = (v.sum()-v)/(len(v)-1)
    return dict(average=float(v.mean()),wins=int((v< -TOL).sum()),
                omit=[float(leave.min()),float(leave.max())],survives=bool(leave.max()< -TOL))


def summary(entries):
    def col(k,arm):
        return np.array([x['scores'][arm][k] for x in entries])
    values = {arm:{k:float(col(k,arm).mean()) for k in KEYS} for arm in ARMS}
    compare = {}
    for arm,own in (('plan','crps_Q'),('ann','crps_Q'),('stock','crps_I'),('paired','crps_Q')):
        compare[arm] = {k:changes(col(k,arm),col(k,'D')) for k in ('energy','scaled',own)}
    interactions = {}
    for k in ('energy','scaled'):
        interactions[k] = float(np.mean(col(k,'paired')-col(k,'stock')-col(k,'plan')+col(k,'D')))
    return dict(n=len(entries),histories=sum(x['n'] for x in entries),single=sum(x['n']==1 for x in entries),
                before_score=sum(x['before_score'] for x in entries),
                before_month=sum(x['before_month'] for x in entries),mean=values,contrasts=compare,
                interactions=interactions)


def evaluate(d):
    masks = old.scores.masks(d)
    scale = d['actual'][:8].std(0)
    later = list(range(8,22))
    common = [i for i in later if masks['strict'][i].any()]
    require(len(common)==7,'Strictly documented four-outcome histories')
    groups = {}
    for name,which,ids in [('fixed','fixed8',later),('same','fixed8',common),('dated','strict',common)]:
        groups[name] = [one(d,i,masks[which][i],scale) for i in ids]
    return groups


def compute(lab):
    stamp = signature()
    old.verify(read(old.PUBLIC))
    batch = []
    for ed in 'AB':
        d = old.src.load(lab.parent.parent,ed)
        baseline = read(lab/'forecast733'/f'{ed}.json')
        require(d['sha256']==baseline['seals'] and baseline['summary']==read(old.PUBLIC),'Original score archive')
        rows = evaluate(d)
        result = {k:summary(v) for k,v in rows.items()}
        path = lab/'夜间_20261229'/'核心核价'/f'marginal{ed}.json'
        basis.seal(path,rows)
        body = dict(id=861,code=stamp,private=digest(path),results=result)
        basis.seal(path.with_name(f'marginal_summary{ed}.json'),body)
        batch.append(body)
    require(batch[0]==batch[1] and signature()==stamp,'A/B match')
    return batch[0]


def verify(body):
    old.verify(read(old.PUBLIC))
    r = body['results']
    require(body['id']==861 and body['code']==signature() and len(bytes.fromhex(body['private']))==32
            and [r[k]['n'] for k in ('fixed','same','dated')]==[14,7,7]
            and [r[k]['histories'] for k in ('fixed','same','dated')]==[112,56,21],'Frozen archive sizes')
    for g in r.values():
        require(0<=g['before_month']<=g['before_score']<=g['n']
                and set(g['mean'])==set(ARMS),'Dated disclosures')
        for arm,cases in g['contrasts'].items():
            for k,detail in cases.items():
                gap = g['mean'][arm][k]-g['mean']['D'][k]
                require(abs(gap-detail['average'])<TOL and 0<=detail['wins']<=g['n']
                        and detail['omit'][0]-TOL<=gap<=detail['omit'][1]+TOL
                        and detail['survives']==(detail['omit'][1]< -TOL),'Same scores')
    for arm in ('D','plan','ann'):
        require(r['same']['mean'][arm]==r['dated']['mean'][arm],'Identical scored months')
    return {k:{u:round(v['energy'],6) for u,v in g['mean'].items()} for k,g in r.items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Need both archives')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
