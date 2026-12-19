"""Window-to-window sign changes under prespecified linear arrival scenarios."""
import argparse
from pathlib import Path

import numpy as np

from . import lead_test_measure as m
from .record import (VERIFY,read,close,check_hashes,digest,fingerprints,finish,private_directory,require)

s=m.bank
SCOPE=s.PLAN['simulation']
FILES=[*m.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_lead_test_paths_20261219.json'
N=len(SCOPE['seeds'])*SCOPE['per_seed']


def planned(case):
    return all(case[k] in SCOPE[name] for k,name in [
        ('s','supply'),('r','rho'),('a','scales'),('schedule','schedules')])


def draw():
    return np.concatenate([np.random.default_rng(seed).integers(
        0,2,(SCOPE['per_seed'],s.T,4))*2.-1 for seed in SCOPE['seeds']])


def metrics(x):
    """Same mean and n-1 denominator for own-lag and both cross-products."""
    dp=np.diff(x,axis=1)
    centered=dp-dp.mean(axis=1,keepdims=True)
    norm=np.sqrt(np.sum(centered**2,axis=1,keepdims=True))
    require(np.min(norm)>0,'Undefined sampled contrast')
    p,q=(centered/norm).transpose(2,0,1)
    def dot(a,b):
        return np.sum(a*b,axis=1)
    return np.column_stack([dot(p,q),dot(p[:,:-1],p[:,1:]),dot(q[:,:-1],q[:,1:]),
                            dot(p[:,:-1],q[:,1:]),dot(q[:,:-1],p[:,1:])])


def temporal(x):
    return (x[:,3]>x[:,4]) & (x.min(axis=1)>0)


def flags(pair,targets):
    before,after=pair
    corr=(before[:,0]<0)&(after[:,0]>0)
    wide=(before[:,0]<=targets[0]['shape'][2])&(after[:,0]>=targets[1]['shape'][2])
    timely=temporal(after)
    return dict(early_negative=before[:,0]<0,late_positive=after[:,0]>0,
        late_at_least=after[:,0]>=targets[1]['shape'][2],
        lead_ahead=after[:,3]>after[:,4],timely=timely,switch=corr,wide=wide,wide_timing=wide&timely)


def run_case(h,tapes):
    H=m.stacked(h[:,:,:2]).transpose(0,3,1,2).reshape(2*s.T,4*s.T)
    ans=[]
    for e in np.split(tapes,N//SCOPE['block']):
        y=(e.reshape(len(e),-1)@H.T).reshape(len(e),s.T,2)
        ans.append(np.stack([metrics(y[:,lo:hi]) for lo,hi in s.PLAN['dates']]))
    result=np.concatenate(ans,axis=1)
    # Direct scalar convolution on the first path in each seed checks order and timing.
    peak=0.
    for j in range(0,N,SCOPE['per_seed']):
        path=np.array([np.sum(h[:t+1,:,:2]*tapes[j,t::-1,:,None],axis=(0,1)) for t in range(s.T)])
        for k,(lo,hi) in enumerate(s.PLAN['dates']):
            z=m.shape(m.vector(*np.diff(path[lo:hi],axis=0).T))[2:]
            peak=max(peak,float(np.max(abs(result[k,j]-z))))
    require(peak<1e-10 and np.isfinite(result).all(),'Direct time-domain cross-check')
    return result,peak


def run(base,folder,out):
    sig=fingerprints(FILES)
    targets,_=m.empirical(base)
    tapes=draw()
    require(N%SCOPE['block']==0 and tapes.shape==(N,s.T,4) and np.all(abs(tapes)==1),'Simulation')
    audit={}
    stats=[]
    groups=[]
    errors=[]
    did=[]
    for item,h in s.archived(folder):
        case=item['case']
        if not planned(case):
            continue
        if not item['ok']:
            errors.append(item)
            continue
        x,gap=run_case(h,tapes)
        tag=case['tag']
        audit[tag]=x
        events=flags(x,targets)
        for j,seed in enumerate(SCOPE['seeds']):
            index=slice(j*SCOPE['per_seed'],(j+1)*SCOPE['per_seed'])
            groups.append(dict(tag=tag,seed=seed,n=SCOPE['per_seed'],
                               **{k:int(v[index].sum()) for k,v in events.items()}))
        quant=np.quantile(x[:,:,0],[.025,.5,.975],axis=1)
        stats.append(dict(**case,n=N,direct=gap,early=quant[:,0].tolist(),late=quant[:,1].tolist(),
                          **{k:int(v.sum()) for k,v in events.items()}))
    for case in stats:
        tag=case['tag']
        anchor=tag.split('_'+case['schedule'])[0]+'_current'
        if tag==anchor or anchor not in audit:
            continue
        x,y=flags(audit[tag],targets),flags(audit[anchor],targets)
        for key in ('late_at_least','timely','wide','wide_timing'):
            diff=x[key].astype(float)-y[key]
            did.append(dict(tag=tag,anchor=anchor,measure=key,gain=float(diff.mean()),
                     mc_se=float(diff.std(ddof=1)/np.sqrt(N)),up=int(sum(diff>0)),down=int(sum(diff<0))))
    directory=private_directory(out)
    with (directory/'metrics.npz').open('xb') as f:
        np.savez_compressed(f,tapes=tapes.astype(np.int8),**audit)
    r=dict(sha256_lf=sig,summary=dict(index=digest(folder/'index.json'),config=SCOPE,
        metrics=digest(directory/'metrics.npz'),stats=stats,failures=errors,targets=targets))
    validate(r)
    return finish(directory,r,{'by_seed.csv':groups,'paired.csv':did,'counts.csv':stats})


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    require(z['config']==SCOPE and len(z['stats'])+len(z['failures'])==36,'Panel')
    expected={c['tag'] for c in s.cases() if planned(c)}
    found={x['tag'] for x in z['stats']} | {x['case']['tag'] for x in z['failures']}
    require(found==expected,'Missing comparison')
    for a in z['stats']:
        require(a['n']==N and 0<=a['wide_timing']<=a['wide']<=a['switch']<=a['late_positive']<=N
                and a['wide_timing']<=a['timely']<=a['lead_ahead']<=N
                and a['wide']<=a['late_at_least']<=a['late_positive']
                and a['switch']<=a['early_negative']<=N and a['direct']<1e-10,
                'Joint event counts')
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('base','bank','out'):
        cli.add_argument('--'+flag,type=Path)
    x=cli.parse_args()
    require(bool(x.base)==bool(x.bank)==bool(x.out),'All three paths required')
    r=run(x.base,x.bank,x.out) if x.base else read(OUT)
    z=validate(r)
    if x.base and OUT.exists():
        require(read(OUT)==r,'Different result, retain for review')
    print(len(z['stats']),len(z['failures']))
