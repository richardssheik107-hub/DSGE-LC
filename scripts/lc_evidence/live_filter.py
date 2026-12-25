"""Chronological real-signal experiment. Forecast all siblings before using current observations."""
import argparse
from pathlib import Path
from collections import Counter

import numpy as np

from . import live_carry_signal as history
from .record import (ROOT,VERIFY,read,require,private_directory,fingerprints,check_hashes,
                     write_json,finish,months,digest)

DOC = ROOT/'references/lc_evidence_live_filter_20261225.json'
P = read(DOC)
src = history.src
OUT = VERIFY/DOC.name
FILES = [*history.FILES,DOC,Path(__file__).resolve()]
LABELS = ['lag2','lag1','same','last2','last1','mean2','mean1']


def systematic(keys,weights,n,offset):
    require(len(keys)==len(weights)>0 and len(set(keys))==len(keys) and
            sorted(keys)==keys and 0<=offset<1 and 0<min(weights) and
            abs(float(weights.sum())-1.)<1.e-11,'Sorted probability cells')
    edge = np.cumsum(weights)
    edge[-1] = 1.
    ix = np.searchsorted(edge,(np.arange(n)+offset)/n,side='right')
    selected = Counter(keys[i] for i in ix)
    require(sum(selected.values())==n,'No particle loss')
    return dict(sorted(selected.items()))


def conditional(prior,increments,observation,sd,show_demand):
    d = ((increments-observation)/sd)**2
    if not show_demand:
        d[:,0] = 0.
    logw = np.log(prior)-.5*d.sum(1)
    p = np.exp(logw-max(logw))
    require(min(p)>0.,'No zero conditional histories')
    return p/p.sum()


def branch(t,state,v):
    z = [t.allocation(x,b) for x,b in zip(t.state(v[:3]),v[:3],strict=True)]
    a,b,c = map(history.actual,z)
    x = t.m.successors(state[None],z[0])[0]
    # Every physical state has two collateral signs. Conditional prices
    # and feasibility were re-evaluated with all 16 at the certified tree.
    first = history.objective(a,b)
    second = history.objective(np.repeat(b,8,axis=0),c).reshape(8,8,5)
    delta = x[1::2,:2]-state[:2]*np.array([.8,.75])
    require(first.shape==(8,5) and c.shape==(64,4),'No projection as observation')
    np.testing.assert_allclose(delta,x[::2,:2]-state[:2]*np.array([.8,.75]),rtol=0.,atol=1.e-11)
    return first,second.mean(1),delta


def propagate(t,cloud,count,n):
    keys,priors,first,second,increments = [],[],[],[],[]
    for key,size in sorted(count.items()):
        t.s,v,_ = cloud[key]
        a,b,d = branch(t,t.s,v)
        priors.extend([size/(8*n)]*8)
        keys.extend(key+str(i) for i in range(8))
        first.extend(a)
        second.extend(b)
        increments.extend(d)
    w,a,b,delta = map(np.asarray,(priors,first,second,increments))
    require(np.all(w>0) and abs(float(w.sum())-1.)<1.e-12,'Full prior')
    return keys,w,a,b,delta


def route(t,base,cloud,selected,known,new,index,solve,book):
    children,failed = {},[]
    for path in selected:
        t.s,v,key = cloud[path[:-1]]
        stored = (known/path/'subtree'/'audit.json').exists()
        folder = known if stored else new
        old = book.get(path)
        u,records = src.step(t,v,base,int(path[-1]),folder,index,path,key,solve and not stored)
        entry = dict(frozen=stored,records=records)
        require(old is None or old==entry,'Prefix witness')
        book[path] = entry
        if u is None:
            failed.append(path)
        else:
            children[path] = (t.s.copy(),u,records[-1]['artifact'])
    return children,failed


def benchmark(y,lag):
    require(len(y)==16 and lag in [1,2],'Two historical comparisons')
    # y[0] is June 2024, y[2] the first evaluation month in August.
    last = np.stack([y[i-lag] for i in range(2,16)])
    mean = np.stack([y[:i-lag+1].mean(0) for i in range(2,16)])
    return last,mean


def market(panel,spot='spot',quote='close'):
    x,p,q = [[r[k] for r in panel] for k in [spot,'q','U']]
    log = lambda k:np.log([z[k] for z in panel])
    y = np.column_stack([np.diff(np.log(x)-log('cpi')),np.diff(np.log(p)),np.diff(np.log(q)),
                          (log(quote+'1')-np.log(x))[1:]])
    np.testing.assert_allclose(y[2:],history.ev.old.observed(panel,spot,quote),atol=1.e-12,rtol=0.)
    return y


def summary(panel,data):
    labels = [market(panel,*a) for a in history.SPOTS]
    outputs,forecasts = {},[]
    for j,y in enumerate(labels):
        a = {k:np.stack([data[k,i] for i in range(3,17)])[:,:4] for k in LABELS[:3]}
        for h in (1,2):
            a['last'+str(h)],a['mean'+str(h)] = benchmark(y,h)
        for name in LABELS:
            pred = a[name]
            actual = y[2:]
            loss,den = (pred-actual)**2,actual**2
            score = history.ev.old.metrics(actual,pred)
            if not j:
                holdout = (loss.sum(0)-loss)/(den.sum(0)-den)
                outputs[name] = dict(**score,relative=np.sqrt(loss.sum(0)/den.sum(0)).tolist(),
                    better=int((holdout.mean(1)<1.).sum()),by_series=(holdout<1.).sum(0).tolist(),
                    cov=float(np.cov(pred[:,:2].T)[0,1]),other=[])
                forecasts.extend(dict(method=name,target=i+3,**dict(zip(
                         ['spot','q','inventory','basis'],p,strict=True))) for i,p in enumerate(pred))
            else:
                outputs[name]['other'].append(score['joint'])
    return outputs,forecasts

def one(t,base,panel,sd,known,new,index,trial,solve,book):
    n,seed = P['designs'][trial]
    offsets = np.random.default_rng(seed).random(15)
    count = {'':n}
    cloud = {'':(t.center.copy(),base,t.origin)}
    data,detail,epochs = {},[],[]
    failure = None
    for k in range(16):
        keys,prior,a,b,delta = propagate(t,cloud,count,n)
        if k>=2:
            data['lag1',k+1] = prior@a
        if 1<=k<=14:
            data['lag2',k+2] = prior@b
        # Both prior-information predictions were stored before reading
        # any signal for month k+1. Scores never enter state selection.
        r = panel[k+1]
        observation = np.array([r['material_622'],r['composite']])
        post = conditional(prior,delta,observation,sd,k>=2)
        if k>=2:
            data['same',k+1] = post@a
        # No resampling is requested after the final set of observations.
        line = dict(step=k+1,parents=len(count),ess=float(1./(post@post)),
                    selected=None,rejected=None,lost=None)
        epochs.append(line)
        if k==15:
            break
        selected = systematic(keys,post,n,offsets[k])
        cloud,failed = route(t,base,cloud,selected,known,new,index,solve,book)
        line.update(selected=len(selected),rejected=len(failed),lost=sum(selected[a] for a in failed))
        detail.extend(dict(step=k+1,path=s,particles=m,failed=int(s in failed)) for s,m in selected.items())
        print('Filter',index,trial,k+1,len(selected),len(failed),flush=True)
        if failed:
            failure = k+1
            break
        count = selected
    info = dict(trial=trial,size=n,seed=seed,decision_months=len(epochs),
                failure=failure,complete=failure is None,prefix=len(data))
    info['diagnostics'] = dict(minimum=min(a['parents'] for a in epochs[1:] or epochs),
                       average=float(np.mean([a['parents'] for a in epochs[1:] or epochs])),
                       ess_min=min(a['ess'] for a in epochs),ess_mean=float(np.mean([a['ess'] for a in epochs])))
    predictions = []
    if not failure:
        info['scores'],predictions = summary(panel,data)
    else:
        info['missing_children'] = epochs[-1]['rejected']
        info['lost_particles'] = epochs[-1]['lost']
        predictions = [dict(method=k,target=i,**dict(zip(
             ['spot','q','inventory','basis'],v[:4],strict=True))) for (k,i),v in sorted(data.items())]
    return info,detail,epochs,predictions


def experiment(study,archive,dest,index,version,solve):
    private_directory(dest)
    t,base,_,_ = src.build(study,index,version)
    panel = history.ev.old.data.panel(study)
    require([r['month'] for r in panel[3:]]==months(*P['dates']),'Calendar')
    sd = history.ev.inputs(study)[1]
    prior = history.archive.validate(read(history.archive.OUT))['cases'][index]
    require(prior['origin']==t.origin,'Previously validated anchor')
    known = study/'实据校核_20261225'/'联合约束A'/f'c{index}'
    new = archive/f'c{index}'
    book,panels = {},[]
    tables = {s:[] for s in ('prefix.csv','filter.csv','forecast.csv')}
    for j in range(len(P['designs'])):
        r,*extra = one(t,base,panel,sd,known,new,index,j,solve,book)
        panels.append(r)
        for key,seq in zip(tables,extra,strict=True):
            tables[key].extend(dict(trial=j,**x) for x in seq)
    calls = [a for r in book.values() for a in r['records']]
    stats = history.archive.stats.summary(calls)
    stats.update(unique=len(book),preexisting=sum(r['frozen'] for r in book.values()))
    result = dict(index=index,sha256_lf=fingerprints(FILES),panels=panels,computations=stats,origin=t.origin)
    return finish(dest,result,tables)


def validate(obj):
    check_hashes(obj,FILES)
    require([c['index'] for c in obj['cases']]==P['cases'],'Both trading designs')
    for c in obj['cases']:
        r = c['computations']
        require(r['tries']>=r['unique']>=r['solved']>=0 and 0<=r['preexisting']<=r['unique']
                and r['checked']==1168*(r['tries']-r['exceptions']),'All histories counted')
        for j,(a,plan) in enumerate(zip(c['panels'],P['designs'],strict=True)):
            require([a['size'],a['seed']]==plan and a['trial']==j and
                    a['complete']==(a['failure'] is None)==('scores' in a),'Frozen panel')
            if not a['complete']:
                require(1<=a['failure']==a['decision_months']<=15 and
                        1<=a['missing_children']<=a['lost_particles']<=a['size'],'Failure recorded')
                continue
            require(a['decision_months']==16 and a['prefix']==42 and set(a['scores'])==set(LABELS),
                    'Every lag and calendar')
            for s in a['scores'].values():
                require(abs(s['joint']-np.sqrt(np.mean(np.square(s['relative']))))<1.e-11 and
                        len(s['other'])==3 and 0<=s['better']<=14,'Joint error definition')
    return obj


def join(dest):
    cases = []
    for i in P['cases']:
        data = read(dest/f'c{i}'/'audit.json')
        check_hashes(data,FILES)
        cases.append({k:v for k,v in data.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,choices=P['cases'])
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--public',action='store_true')
    p.add_argument('--solve',action='store_true')
    a = p.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT),'Restricted archive')
    if a.index is not None:
        experiment(a.study,a.archive,a.dest/f'c{a.index}',a.index,a.version,a.solve)
    else:
        b = join(a.dest)
        write_json(a.dest/'audit.json',b)
        if a.public:
            write_json(OUT,b)
