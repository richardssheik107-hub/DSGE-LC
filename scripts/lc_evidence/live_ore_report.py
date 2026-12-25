"""Independent real-cost ledger, full branch replay and market scores. No parameter fit."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import live_ore_event as model,live_ore_ledger as ledger
from .record import (VERIFY,require,digest,fingerprints,check_hashes,read,write_json,
                     mapped,private_directory,finish)

check = model.baseline.review
T,P = model.T,model.P
OUT = VERIFY/model.DOC.name
FILES = list(dict.fromkeys([*model.FILES,*ledger.FILES,Path(__file__).resolve()]))
KEYS = ['P','Q','I','F1_P','sc','mica','salt','sc_other','sc_mica']


def target(study,version):
    panel = model.baseline.news.replay.data.panel(study)
    data = mapped(model.series.source(study,version,'emp_routes','routes.csv'),'month')
    q = np.array([[float(data[r['month']][k+'_t']) for k in model.cap.ROUTES] for r in panel])
    np.testing.assert_allclose(q.sum(1),[r['q'] for r in panel],atol=1.e-10,rtol=0)
    direct = model.baseline.news.replay.observed(panel,'spot','close')
    return np.column_stack([direct,np.diff(np.log(q),axis=0)[2:],
                np.diff(np.log(q[:,0]/q[:,1:].sum(1)))[2:],np.diff(np.log(q[:,0]/q[:,1]))[2:]])


def features(z,b):
    flow = [float(np.log(z[k][0]/b[k][0])) for k in ['spot','q','physical']]
    routes = [float(np.log(z['q_'+k][0]/b['q_'+k][0])) for k in model.cap.ROUTES]
    other = lambda a:a['q_mica'][0]+a['q_salt'][0]
    return np.array([*flow,np.log(z['forward'][0]/z['spot'][0]),*routes,
                      routes[0]-np.log(other(z)/other(b)),routes[0]-routes[1]])


def root(t,s,u):
    z = t.allocation(s,u)
    x = s[:,:27]
    w = np.column_stack((s[:,27:],np.zeros(len(s))))
    b = ledger.detail(t.original,x,z,w)
    support = {k:y for k,y in b['margins'].items() if k not in ('inv','urgency')}
    room = float(np.minimum.reduce(list(support.values())).min())
    ctx = t.original if t.mode=='near' else SimpleNamespace(m=t.m,extra=False,volume=np.inf)
    e,c,wlt,_ = check.risk.cash(ctx,x,z)
    e.update(ledger=check.peak(b['acc']),urgent=check.peak(
            np.maximum(check.urgency(t.m,x,z),0.)-z['hurry'],t.m.u*z['hurry']-z['U']),
            natural_cost=check.peak(w[:,:2]@t.m.feed0),mult=check.peak(z['mult']-u[:,-6:]*t.m.c0.spot))
    if t.mode=='near':
        e['volume'] = check.peak(np.maximum(abs(z['h'])-t.volume,0.))
    return z,e,dict(strict=room,collateral=float(c.min()),wealth=float(wlt.min()))


def verify(t,prior,f,index,j,name,k,signal):
    r = read(f/'audit.json')
    check_hashes(r,model.FILES)
    a = ([1.,*P['alphas']])[k]
    require((index,j,name,a,t.origin,t.artifact)==tuple(r[p] for p in
             ['index','date','design','alpha','base','policy']),'Scenario metadata')
    rec = dict(archive=digest(f/'audit.json'),solution=r.get('artifact'),step=k,
               numeric=r['numeric'],accepted=False)
    if not rec['solution']:
        require(not r['numeric'] and r['problem'],'Incomplete archive')
        return dict(**rec,error=r['problem']),None
    require(digest(f/'solution.npz')==r['artifact'],'Solution fingerprint')
    with np.load(f/'solution.npz',allow_pickle=False) as ar:
        x,v = [[ar[f'{l}{i}'] for i in range(len(prior))] for l in ('x','v')]
    t.s = model.initial(t,name,signal,a)
    m = t.m
    data = signal['lag' if name.endswith('_lag') else 'same']
    s = t.center.copy()
    s[1] = a*data['composite']
    if name.startswith('plan_'):
        s[17] *= np.exp(a*np.log(signal['plan']))
    error = dict(initial=check.peak(x[0][0,:27]-s))
    extras = x[0][0,27:]
    if 'tilt' in name:
        level = m.p.m_bar*np.exp(s[1])+extras
        require(min(level)>0 and abs(np.log(level[0]/level[1])-a*(data['sc']-data['mica']))<=1.e-11,
                'Relative cost shock')
    else:
        require(not extras.any(),'Unexpected input tilt')
    require(check.peak(x[0][0]-t.s)<=T['transition'] and not any(u[:,27:].any() for u in x[1:]),
            'Temporary wedge')
    fresh = t.errors(x,v)
    require(fresh==r['errors'] and (fresh['limit']<=T['raw'])==r['numeric'],'Equilibrium status')
    low = {}
    d = len(v)-1
    z0,e,l = root(t,x[0],v[0])
    check.combine(error,e)
    check.combine(low,l,True)
    for i,(s0,u) in enumerate(zip(x,v,strict=True)):
        require(s0.shape==(8**i,29) and u.shape==(8**i,t.nu),'Actual history count')
        for h in range(0,len(u),80 if i<d else 768):
            stop = min(len(u),h+(80 if i<d else 768))
            s,b = s0[h:stop,:27],u[h:stop]
            if i==0:
                z = z0
            else:
                z,e,l,*_ = check.controls(t.original,s,b)
                check.combine(error,e)
                check.combine(low,l,True)
            if i<d:
                sl = slice(8*h,8*stop)
                e,l = check.parent(t.original,s,z,x[i+1][sl,:27],v[i+1][sl],i+1==d)
                check.combine(error,e)
                check.combine(low,l,True)
            else:
                check.combine(error,check.leaf(t.original,s,b,z))
    valid = all(y<=check.threshold(k) for k,y in error.items()) and min(low.values())>0.
    passed = bool(valid and r['numeric'])
    rec.update(limit=fresh['limit'],maximum=max(error.values()),minimum=min(low.values()),
               settlement=error['settlement'],branches=16*(8**d-1)//7,accepted=passed,
               violations=[k for k,p in error.items() if p>check.threshold(k)],
               bad=[k for k,p in low.items() if p<=0])
    return rec,features(z0,t.original.allocation(t.center[None],prior[0])) if passed and a==1. else None

def score(y,p):
    scale = (y*y).sum(0)
    require(len(y)==14 and scale.min()>0 and np.isfinite(p).all(),'Complete comparison')
    val = ((y-p)**2).sum(0)/scale
    return dict(ratio=np.sqrt(val).tolist(),joint=float(np.sqrt(val[:4].mean())),
                output=float(np.sqrt(val[4:7].mean())),agree=((y*p)>0).sum(0).tolist())


def group(study,archive,index,pair,version,dest):
    private_directory(dest)
    y = target(study,version)
    t,prior = model.build(study,index,version)
    data = model.signals(study,version)
    result,est,detail = [],[],[]
    for name in P['designs'][pair*2:pair*2+2]:
        records,forecasts = [],[]
        for j,s in enumerate(data):
            folder = archive/f'c{index}'/name/f'm{j:02}'
            trials = []
            for k in range(len(P['alphas'])+1):
                rec,p = verify(t,prior,folder/f's{k}',index,j,name,k,s)
                trials.append(rec)
                if (k==0 and rec['numeric']) or (k>0 and not rec['numeric']):
                    break
            records.append(trials)
            if p is not None:
                forecasts.append(p)
            detail.append(dict(date=model.TIMES[j],design=name,solved=int(p is not None),
                               **dict(zip(KEYS,p if p is not None else ['']*len(KEYS),strict=True))))
        complete = len(forecasts)==len(y)
        z = np.array(forecasts)
        est.append(z)
        result.append(dict(name=name,records=records,n=len(z),complete=complete,
                           score=score(y,z) if complete else None))
    both = None
    if all(r['complete'] for r in result):
        a,b = est
        better = (y-a)**2-(y-b)**2
        both = dict(wins=(better>1.e-13).sum(0).tolist(),
                    improvement=(better.sum(0)/(y*y).sum(0)).tolist(),
                    peak_response=abs(b-a).max(0).tolist())
    return finish(dest,dict(sha256_lf=fingerprints(FILES),index=index,pair=pair,results=result,
                  comparison=both,seed=t.origin),{'scores.csv':detail})


def validate(obj):
    check_hashes(obj,FILES)
    full = [[i,j] for i in range(4) for j in range(3)]
    actual = [[r['index'],r['pair']] for r in obj['runs']]
    require(actual and actual==[a for a in full if a in actual] and
            obj['missing']==[a for a in full if a not in actual],'All scheduled contrasts')
    for a in obj['runs']:
        d = P['cases'][a['index']][0]
        i = 2*a['pair']
        require([b['name'] for b in a['results']]==P['designs'][i:i+2] and
                all(b['complete'] for b in a['results'])==(a['comparison'] is not None),'Matched')
        for b in a['results']:
            require(len(b['records'])==14 and (b['n']==14)==b['complete']==(b['score'] is not None),
                    'All dates or no score')
            accepted = 0
            for w in b['records']:
                require(w and [v['step'] for v in w]==list(range(len(w))) and
                        (len(w)==1 or not w[0]['numeric']),'Documented bridge')
                accepted += int(w[-1]['accepted'] and len(w) in (1,5))
                for step in w:
                    if step['accepted']:
                        require(step['limit']<=T['raw'] and step['settlement']<=T['settlement'] and
                                step['minimum']>0 and not step['violations'] and not step['bad']
                                and step['branches']==16*(8**d-1)//7,'Admissible histories')
            require(accepted==b['n'],'Solved target count')
    return obj


def join(dest):
    cases,missing = [],[]
    for index in range(4):
        for pair in range(3):
            f = dest/f'c{index}_{pair}'/'audit.json'
            if f.is_file():
                r = read(f)
                check_hashes(r,FILES)
                cases.append({k:v for k,v in r.items() if k!='sha256_lf'})
            else:
                missing.append([index,pair])
    return validate(dict(sha256_lf=fingerprints(FILES),keys=KEYS,runs=cases,missing=missing))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--index',type=int,choices=range(4))
    p.add_argument('--pair',type=int,choices=range(3),nargs='+',default=[0,1,2])
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.index is not None:
        for j in a.pair:
            r = group(a.study,a.archive,a.index,j,a.version,a.dest/f'c{a.index}_{j}')
            print('Audit',a.index,j,[b['n'] for b in r['results']],flush=True)
    else:
        obj = join(a.dest)
        write_json(a.dest/'audit.json',obj)
        if a.public:
            write_json(OUT,obj)
