"""Pair 14+10 schedule windows across the physical and public inventory clocks."""
import argparse
from pathlib import Path

import numpy as np

from . import market_candidates as mc, available_stocks as av, internal_plans as ip
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,
                     read,require,write_json)

rj,jc = mc.rj,mc.jc
DOC = ROOT/'references/lc_evidence_schedule_calendar_20261225.json'
OUT = VERIFY/'lc_evidence_schedule_calendar_20261225.json'
FILES = list(dict.fromkeys([*mc.FILES,*ip.FILES,*av.FILES,av.OUT,DOC,Path(__file__).resolve()]))
CLOCKS = ['prior','stamp']
PANELS = ['early','primary']
VERSIONS = ['planned','expectation']
WEIGHTS,STARTS = mc.PLAN['weights'],mc.PLAN['starts']
PLAN = dict(protocol=read(DOC),clocks=CLOCKS,panels=PANELS,versions=VERSIONS,
            columns=['prior_early','prior_late','prior_error_early','prior_error_late',
                     'stamp_early','stamp_late','stamp_error_early','stamp_error_late'],
            starts=STARTS,weights=WEIGHTS)


def reference():
    records = av.validate(read(av.OUT))['windows']
    out = {}
    for c in CLOCKS:
        data = [records[g][c] for g in PANELS]
        ages = [x for a in data for x in a['ages']]
        require([len(x['ages']) for x in data]==[14,10] and min(ages)>=1 and max(ages)<=3,'Vintages')
        early,late = [a['scores']['raw']['full']['plan_change'] for a in data]
        out[c] = dict(ages=ages,early=early,late=late,drop=late-early)
    return out


def sample(z,d,obs):
    # All the inputs for both clocks must be accounted for, including any pre-window growth.
    times = np.concatenate([np.full(len(z['q']),t) for t in STARTS[d]])
    paths = np.tile(np.arange(len(z['q'])),len(STARTS[d]))
    outcomes = times[:,None]+np.arange(2,26)
    def pick(k,dates):
        require(dates.min()>=0 and dates.max()<z[k].shape[1],'Complete calendar')
        return z[k][paths[:,None],dates]
    dates = times[:,None]+np.arange(26)
    q = pick('q',dates)
    p = pick('planned',dates)
    require(min(q.min(),p.min())>0.,'Positive levels')
    np.testing.assert_allclose(pick('state',dates)[:,1:,17],p[:,:-1],atol=1.e-13,rtol=0.)
    flags = (~pick('passed',dates)).any(1)
    stamp = {}
    for c in CLOCKS:
        t = outcomes-np.asarray(obs[c]['ages'])
        flags |= (~pick('passed',t)|~pick('passed',t-1)).any(1)
        stamp[c] = t
    for w in WEIGHTS:
        def stock(t):
            return (1.-w)*pick('inv',t)+w*pick('physical',t)
        growth = {}
        for c,t in stamp.items():
            a,b = stock(t),stock(t-1)
            require(min(a.min(),b.min())>0.,'Positive stocks')
            growth[c] = a/b-1.
        for name,A in zip(VERSIONS,[p,p+pick('expected_miss',dates)],strict=True):
            require(A.min()>0.,'Positive target')
            scores = []
            for c in CLOCKS:
                u = ip.metrics(growth[c][:,:14],q[:,:16],A[:,:16],None)
                v = ip.metrics(growth[c][:,14:],q[:,14:],A[:,14:],None)
                scores.extend([u[:,3],v[:,3],u[:,5],v[:,5]])
            yield w,name,np.stack(scores,axis=1),flags,times,paths


def report(x,flags,obs):
    require(np.isfinite(x).all() and x.shape==(len(flags),8),'Scores')
    res = dict(n=len(flags),flagged=int(flags.sum()))
    events = []
    shifts = []
    for c,M in zip(CLOCKS,np.split(x,2,axis=1),strict=True):
        a,b,e,f = M.T
        fall = b-a
        flip = (a>0)&(b<0)
        large = fall<=obs[c]['drop']
        same = (e<0)&(f<0)
        masks = np.column_stack([flip,large,flip&large,same,flip&large&same])
        events.append(masks)
        shifts.append(fall)
        res[c] = dict(mean=M.mean(0).tolist(),mean_change=float(fall.mean()),
                      counts=masks.sum(0).tolist(),bad=masks[flags].sum(0).tolist())
    joint = events[0]&events[1]
    res['both'] = dict(counts=joint.sum(0).tolist(),bad=joint[flags].sum(0).tolist())
    res['clock_effect'] = float(np.mean(shifts[1]-shifts[0]))
    res['smaller_abs'] = int((abs(shifts[1])<abs(shifts[0])).sum())
    return res


def assemble(root,obs):
    joint = rj.validate(read(rj.OUT))
    reports,rows = [],[]
    for key,case in zip(rj.CASES,joint['cases'],strict=True):
        rule,s,label,d = key
        info,z,bad = jc.unpack(root,s,label,d,rule)
        require(info['archive']==case['archive'] and len(bad)==case['failures'],'Frozen paths')
        for w,version,x,flags,times,paths in sample(z,d,obs):
            tag = dict(s=s,label=label,design=d,weight=w,version=version)
            reports.append(dict(**tag,stats=report(x,flags,obs)))
            for row,t,path,flag in zip(x,times,paths,flags,strict=True):
                rows.append(dict(**tag,start=int(t),path=int(path),flagged=bool(flag),
                                 **dict(zip(PLAN['columns'],row.tolist(),strict=True))))
    return reports,rows


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['observed']==reference(),'Calendar')
    tags = [(s,l,d,w,b) for _,s,l,d in rj.CASES for w in WEIGHTS for b in VERSIONS]
    require(len(v['reports'])==len(tags),'Complete records')
    for rec,tag in zip(v['reports'],tags,strict=True):
        require(tuple(rec[k] for k in ('s','label','design','weight','version'))==tag,'Order')
        r = rec['stats']
        n = 64 if tag[2]=='first' else 288
        require(r['n']==n and 0<=r['flagged']<=n and 0<=r['smaller_abs']<=n,'Window coverage')
        for c in CLOCKS+['both']:
            a,b,h,k,m = r[c]['counts']
            require(0<=m<=h<=min(a,b)<=max(a,b)<=n and m<=k<=n,'Nested events')
            for j,u in enumerate(r[c]['bad']):
                require(0<=u<=min(r['flagged'],r[c]['counts'][j]),'Flag inclusion')
        for c in CLOCKS:
            require(all(0<=a<=b for a,b in zip(r['both']['counts'],r[c]['counts'],strict=True)),
                    'Joint events')
    return v


def run(root,out):
    private_directory(out)
    obs = reference()
    reports,rows = assemble(root,obs)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),observed=obs,reports=reports))
    return finish(out,v,{'windows.csv':rows})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.root,a.out)
    for r in v['reports']:
        if r['weight']==.5:
            z = r['stats']
            print(r['s'],r['label'],r['design'],r['version'],*[z[c]['counts'] for c in CLOCKS+['both']])
    if a.publish:
        write_json(OUT,v)
