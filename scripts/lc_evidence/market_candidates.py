"""Apply the same observed 21-change envelope to the six policies and retain the following four."""
import argparse
from pathlib import Path

import numpy as np

from . import ratio_joint as rj, simple_contrast as sc, recent_four as recent
from .record import (VERIFY,check_hashes,fingerprints,finish,private_directory,read,require,write_json)

jc,rm = rj.jc,sc.ms.rm
OUT = VERIFY/'lc_evidence_market_candidates_20261225.json'
FILES = list(dict.fromkeys([*rj.FILES,rj.OUT,*sc.FILES,sc.OUT,*recent.FILES,recent.OUT,
                            Path(__file__).resolve()]))
PLAN = dict(early=rm.PLAN['labels'],follow=recent.PLAN['labels'],baseline=.5,weights=[.5,0.,1.],
            starts=dict(first=[20,42,64,86],long=list(range(20,197,22))),
            description='Separate 21 changes and four subsequent changes, no pooling across the boundary. '
                        'All paired paths retained, also count windows with a numerical flag. '
                        'Original four correlations, four dispersion measures and post-hoc linear score. '
                        'The following four changes are descriptive only. Windows may overlap.')


def windows(z,d,w):
    def slices(a):
        return np.concatenate([a[:,t:t+26] for t in PLAN['starts'][d]])
    pack = {k:slices(z[k]) for k in jc.st.COLS}
    # The boundary level is shared. The change immediately following it is counted only in the second panel.
    prior = jc.st.mj.model({k:v[:,:22] for k,v in pack.items()},w)
    post = jc.st.mj.model({k:v[:,21:] for k,v in pack.items()},w)
    flags = ~slices(z['passed'])
    values = []
    j = np.arange(20)
    for i,(a,b) in enumerate(zip(prior,post,strict=True)):
        c = sc.ms.moments(a[:,None,:,None],j,j+1)[:,0,0]
        require(c[0]>0.,'Return variation')
        values.append(np.r_[rm.statistics(a),recent.score(b),sc.W@c/c[0],c[0],
                            flags[i,:22].any(),flags[i,21:].any()])
    return np.stack(values)


def summarize(x,target,limit,new):
    marks = x[:,:11]
    ok = (marks>=target['low'])&(marks<=target['high'])
    first = ok[:,:4].all(1)
    flags = x[:,-2:].astype(bool)
    partial = ok[:,2]
    sign = np.sign(x[:,11:18])==np.sign(new['primary'])
    return dict(n=len(x),low=marks.min(0).tolist(),high=marks.max(0).tolist(),
                median=np.median(marks,0).tolist(),inside=ok.sum(0).tolist(),
                joint=int(first.sum()),joint_bad=int((first&flags[:,0]).sum()),
                bad=flags.sum(0).tolist(),dispersion=int(ok[:,7:].all(1).sum()),
                other_three=int(ok[:,[0,1,3]].all(1).sum()),stock_pair=int((partial&ok[:,3]).sum()),
                price_pair=int(ok[:,:2].all(1).sum()),below=int((x[:,18]<=limit).sum()),
                ratio=float(np.average(x[:,18],weights=x[:,19])),
                follow_median=np.median(x[:,11:18],0).tolist(),follow_sign=sign.sum(0).tolist())


def assemble(root):
    joint = rj.validate(read(rj.OUT))
    measured = rm.validate(read(rm.OUT))['market']['relaxed']
    recent_values = recent.validate(read(recent.OUT))['summary']['followup']
    limit = sc.validate(read(sc.OUT))['scores']['envelope'][1]
    reports,rows = [],[]
    columns = PLAN['early']+['post_'+k for k in PLAN['follow']]+['score','variance','flag','post_flag']
    paired = {}
    for key,case in zip(rj.CASES,joint['cases'],strict=True):
        rule,s,l,d = key
        info,z,_ = jc.unpack(root,s,l,d,rule)
        require(info['archive']==case['archive'],'Identical history')
        for w in PLAN['weights']:
            X = windows(z,d,w)
            stats = summarize(X,measured,limit,recent_values)
            if l=='separate':
                paired[s,d,w] = X
            delta = X[:,:11]-paired[s,d,w][:,:11]
            stats.update(delta_mean=delta.mean(0).tolist(),delta_positive=(delta>0).sum(0).tolist())
            tag = dict(s=s,label=l,design=d,weight=w)
            reports.append(dict(**tag,stats=stats))
            for j,row in enumerate(X):
                i,path = divmod(j,info['paths'])
                rows.append(dict(**tag,start=PLAN['starts'][d][i],path=path,
                                 **dict(zip(columns,row.tolist(),strict=True))))
    return reports,rows


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['reports'])==36,'All stock and policy combinations')
    for r,(key,w) in zip(v['reports'],[(k,w) for k in rj.CASES for w in PLAN['weights']],strict=True):
        s,l,d = key[1:]
        a = r['stats']
        require((r['s'],r['label'],r['design'],r['weight'])==(s,l,d,w),'Paired rows')
        n = 64 if d=='first' else 288
        require(a['n']==n and 0<=a['joint_bad']<=a['joint']<=min(a['inside'][:4])
                and a['joint']<=min(a['other_three'],a['stock_pair'],a['price_pair']) and
                max(a['bad']+a['inside']+a['follow_sign']+[a['below']])<=n,'Complete coverage')
        require(l!='separate' or not any(a['delta_mean']),'Matched controls')
    return v


def run(root,out):
    private_directory(out)
    reports,rows = assemble(root)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),reports=reports))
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
            print(r['s'],r['label'],r['design'],z['inside'],z['joint'],z['bad'])
    if a.publish:
        write_json(OUT,v)
