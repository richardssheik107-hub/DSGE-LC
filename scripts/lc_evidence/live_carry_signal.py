"""Replay all child decisions before and after replanning on the same monthly histories."""
import argparse
from pathlib import Path

import numpy as np

from . import live_combined_report as archive
from .record import (ROOT,VERIFY,read,require,fingerprints,finish,private_directory,
                     write_json,check_hashes,months)

src = archive.run
ev = src.base.ev
DOC = ROOT/'references/lc_evidence_live_carry_signal_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*archive.FILES,archive.OUT,DOC,Path(__file__).resolve()]))
SIGNALS = P['weights']
SPOTS = [('spot','close'),('spot','settle'),('wind','close'),('wind','settle')]


def normalized(y,delta,sd):
    require(delta.shape==(16,2) and np.asarray(y).shape==(2,) and min(sd)>0.,'Two standardized shocks')
    error = ((delta-y)/sd)**2
    values = []
    for label in SIGNALS[:4]:
        w = ev.old.kernel(error[None,:,0],error[None,:,1],label,1.)[0]
        use = dict(prior=[0.,0.],cost=[0.,1.],demand=[1.,0.],both=[1.,1.])[label]
        score = -.5*error@use
        p = np.exp(score-score.max())
        np.testing.assert_allclose(w,p/p.sum(),atol=1.e-14,rtol=0.)
        values.append(w)
    return np.stack(values)


def actual(s):
    return np.column_stack([s[k] for k in ['spot','q','physical','forward']])


def objective(now,future):
    require(np.min(now)>0. and np.min(future)>0.,'Positive levels')
    return np.column_stack([np.log(future[:,:3]/now[:,:3]),np.log(future[:,3]/future[:,0]),
                            future[:,2]/future[:,1]])


def children(t,v,branch,y,sd):
    state = t.s[None]
    z = t.allocation(state,v[0])
    x = t.m.successors(state,z)[0]
    np.testing.assert_allclose(x[1::2],t.move(state,z)[0],rtol=0.,atol=1.e-11)
    f = t.allocation(x,np.repeat(v[1],2,axis=0))
    forecasts = objective(actual(z),actual(f))
    delta = x[:,:2]-state[:,:2]*np.array([.8,.75])
    np.testing.assert_allclose(delta[::2],delta[1::2],rtol=0.,atol=1.e-11)
    np.testing.assert_allclose(forecasts[::2],forecasts[1::2],rtol=0.,atol=1.e-11)
    w = normalized(y,delta,sd)
    np.testing.assert_allclose(w@forecasts,(2*w[:,1::2])@forecasts[1::2],atol=1.e-11,rtol=0.)
    selected = forecasts[2*branch+1]
    return actual(z),x[2*branch+1],np.vstack([w@forecasts,selected]),1./((w[-1]@w[-1])*2.)


def collect(study,index,folder,version,certificate):
    t,base,draws,info = src.build(study,index,version)
    require(t.origin==certificate['origin'] and certificate['signals']==info and
            list(draws)==P['roles'],'Frozen panels')
    panel = ev.old.data.panel(study)
    require([z['month'] for z in panel[3:]]==months(*P['dates']),'14 comparison dates')
    signals = np.array([[a['material_622'],a['composite']] for a in panel[3:]])
    sd = ev.inputs(study)[1]
    records,table = [],[]
    for group,(name,tapes) in zip(certificate['scenarios'],draws.items(),strict=True):
        require(name==group['role'],'Panel order')
        values,neff = [],[]
        for i,(tape,row) in enumerate(zip(tapes,group['records'],strict=True)):
            t.s = t.center.copy()
            v,key,chain = base,t.origin,''
            rows,ess = [],[]
            for k,j in enumerate(tape):
                if k>=2:
                    now,future,alt,weight = children(t,v,j,signals[k-2],sd)
                chain += str(j)
                v,attempts = src.step(t,v,base,j,folder,index,chain,key,False)
                require((v is None)==(row['first_failure']==k+1),'First failure')
                if k>=2:
                    np.testing.assert_allclose(t.s,future,rtol=0.,atol=1.e-11)
                    if v is not None:
                        revised = objective(now,actual(t.allocation(t.s[None],v[0])))
                        alt = np.vstack([alt,revised])
                    rows.append(alt)
                    ess.append(weight)
                    for r,a in enumerate(alt):
                        table.append(dict(panel=name,i=i,k=k+1,mode=SIGNALS[r],
                                          **dict(zip(('price','q','u','basis','cover'),a,strict=True))))
                if v is None:
                    break
                key = attempts[-1]['artifact']
            require(len(rows)==max(0,min(row['steps'],15)-1),'No date dropped')
            values.append(rows)
            neff.append(ess)
        usable = all(len(r)==14 for r in values)
        c = dict(name=name,parents=[len(r) for r in values],admitted=usable,complete=group['complete'])
        if usable:
            m = 6 if c['complete'] else 5
            b = np.array([[a[:m] for a in seq] for seq in values])
            require(b.shape==(len(tapes),14,m,5) and np.isfinite(b).all(),'Matched matrix')
            c['effective'] = [float(np.min(neff)),float(np.mean(neff)),float(np.max(neff))]
            c['full'] = compare(b,panel)
            if len(b)>2:
                c['half'] = compare(b[:len(b)//2],panel)
            if c['complete']:
                prior = group['score']
                current = c['full']['scores']['replanned']
                np.testing.assert_allclose([current['joint'],*current['rmse']],
                                           [prior['joint'],*prior['rmse']],rtol=0.,atol=1.e-11)
        records.append(c)
    return records,table

def gains(y,b):
    require(b.shape[0]==len(y)==14 and y.shape[1]==4,'Score dates')
    loss = ((y[:,None]-b[:,:,:4])**2)
    den = y*y
    ratios = loss.sum(0)/den.sum(0)
    r,d,c,u = ratios[:4]
    # Positive numbers are reductions in squared relative error.
    demand = .5*((r-d)+(c-u))
    cost = .5*((r-c)+(d-u))
    np.testing.assert_allclose(demand+cost,r-u,rtol=0.,atol=1.e-11)
    drop = (loss.sum(0)-loss)/(den.sum(0)-den)[:,None,:]
    change = drop[:,0]-drop[:,3]
    return dict(demand=demand.tolist(),cost=cost.tolist(),combined=(r-u).tolist(),
                omit_better=(change>0).sum(0).tolist(),joint_omit=int((change.mean(1)>0).sum()),
                better=(loss[:,0]>loss[:,3]).sum(0).tolist())


def compare(history,panel):
    v = history.mean(0)
    targets = [ev.old.observed(panel,*k) for k in SPOTS]
    p = {key:v[:,i] for i,key in enumerate(SIGNALS[:v.shape[1]])}
    cover = np.array([a['U']/a['q'] for a in panel[3:]])
    scores = {}
    for name,value in p.items():
        z = archive.stats.score(targets[0],cover,value)
        z['alternatives'] = [ev.old.metrics(y,value[:,:4])['joint'] for y in targets[1:]]
        z['covariance'] = float(np.cov(value[:,:2].T)[0,1])
        scores[name] = z
    out = dict(scores=scores,gains=gains(targets[0],v),market_cov=float(np.cov(targets[0][:,:2].T)[0,1]))
    if 'replanned' in p:
        delta = history[:,:,5]-history[:,:,4]
        out['revision'] = dict(maximum=np.max(abs(delta),axis=(0,1)).tolist(),
                               rms=np.sqrt((delta**2).mean((0,1))).tolist(),
                               mean_rms=np.sqrt((delta.mean(0)**2).mean(0)).tolist())
    return out


def validate(obj):
    check_hashes(obj,FILES)
    require([r['index'] for r in obj['cases']]==src.P['cases'],'Both regimes')
    for case in obj['cases']:
        require([c['name'] for c in case['groups']]==P['roles'],'All panels')
        for c in case['groups']:
            n = 2 if c['name']=='modal' else src.base.P['draws']
            require(len(c['parents'])==n and max(c['parents'])<=14 and
                    (min(c['parents'])==14)==c['admitted']==('full' in c) and
                    ('half' in c)==(c['admitted'] and n>2),'Complete parents')
            for size in ['full','half']:
                if size not in c:
                    continue
                a = c[size]
                expected = SIGNALS[:6 if c['complete'] else 5]
                require(set(a['scores'])==set(expected) and ('revision' in a)==c['complete'],
                        'Comparable alternatives')
                x = a['gains']
                np.testing.assert_allclose(np.array(x['cost'])+x['demand'],x['combined'],rtol=0.,atol=1.e-11)
                p = a['scores']
                require(abs(p['prior']['joint']**2-p['both']['joint']**2-np.mean(x['combined']))<=1.e-11,
                        'Mean square identity')
    return obj


def run(study,archive_path,dest,version):
    r = archive.validate(read(archive.OUT))
    cases = []
    private_directory(dest)
    for group in r['cases']:
        index = group['index']
        data,table = collect(study,index,archive_path/f'c{index}',version,group)
        cases.append(dict(index=index,groups=data))
        finish(private_directory(dest/f'c{index}'),dict(index=index,groups=data),{'predictions.csv':table})
        print(index,[c['admitted'] for c in data],flush=True)
    return validate(dict(sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    obj = run(args.study,args.archive,args.dest,args.version)
    write_json(args.dest/'audit.json',obj)
    if args.public:
        write_json(OUT,obj)
