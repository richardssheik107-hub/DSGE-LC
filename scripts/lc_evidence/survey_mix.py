"""Bound cross-survey correlations over all fixed shares of two advance vintages."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_comparison as jc, survey_clock as sc
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

FILES = list(dict.fromkeys([*jc.FILES,*sc.FILES,jc.certificate('ratio'),sc.OUT,Path(__file__).resolve()]))
PLAN = dict(arms=['first','fresh','reference'],factors=['0','1'],
            comparison='Each survey can separately include any fixed fraction of new and earlier advance goods.',
            measures=['concurrent','reversal','accumulated'],epsilon=1.e-10,
            vintages=[.75,.25],advance=.25,survival=.99,levels=16)
OUT = VERIFY/'lc_evidence_survey_mix_20261225.json'


def contrast(key,n=16):
    e = np.eye(n)
    D = np.diff(e,axis=0)
    if key=='reversal':
        D = np.diff(D,axis=0)
    elif key=='accumulated':
        D = D[1:]+D[:-1]
    else:
        require(key=='concurrent','Contrast')
    return D-D.mean(0)


def diameter(levels,key):
    """Four columns are log-normalized corners. All levels are strictly positive."""
    require(levels.shape==(16,4) and levels.min()>0,'Stocks')
    L = np.log(levels/levels.mean(0))
    A = contrast(key)
    V = A@L
    scale = np.linalg.norm(V,axis=0)
    require(min(scale)>1.e-11,'Constant corner')
    unit = V/scale
    pair = unit.T@unit
    a,b = np.unravel_index(pair.argmin(),pair.shape)
    cap = np.clip(pair[a,b],-1.,1.)
    # The normalized mixture is a convex combination of normalized columns.
    # The log Jensen gap each month is between 0 and squared log range/8.
    width = np.ptp(L,axis=1)**2/8.
    error = np.linalg.norm(np.maximum(np.maximum(A,0)@width,np.maximum(-A,0)@width))
    # Every convex combination has norm at least its projection on a common unit vector.
    axis = unit.sum(1)
    size = np.linalg.norm(axis)
    low = max(0.,float(np.min(axis@V)/size)) if size>1.e-11 else 0.
    if low>error and cap>=0.:
        angle = np.arccos(cap)+2*np.arcsin(error/low)
        bound = np.cos(min(np.pi,angle))-PLAN['epsilon']
    else:
        bound = -1.
    return dict(bound=max(-1.,float(bound)),corner=float(cap),a=int(a),b=int(b),
                norm=low,error=float(error))


def corners(z,i,t):
    r = slice(t,t+16)
    I = z['inv'][i,r]
    new = .25*.75*z['c'][i,r]/.99
    earlier = .25*.25*z['state'][i,r,5]/.99
    result = np.column_stack((I,I+new,I+earlier,I+new+earlier))
    np.testing.assert_allclose(result[:,3],z['physical'][i,r],rtol=0.,atol=1.e-12)
    return result


def summarize(entries,target):
    bound = np.array([r['bound'] for r in entries])
    corner = np.array([r['corner'] for r in entries])
    require(np.all(bound<=corner+1.e-13),'Bound order')
    excluded = bound>target+PLAN['epsilon']
    attained = corner<target-PLAN['epsilon']
    return dict(n=len(entries),failed=sum(r['bad'] for r in entries),positive=int((bound>0).sum()),
                target=float(target),excluded=int(excluded.sum()),witness=int(attained.sum()),
                unresolved=int((~excluded&~attained).sum()),
                lower=[float(u) for u in (bound.min(),np.median(bound),bound.max())],
                corner=[float(u) for u in (corner.min(),np.median(corner),corner.max())])


def study(base,old,root,dest):
    private_directory(dest)
    target = sc.validate(read(sc.OUT))['filters']
    previous = jc.validate(read(jc.certificate('ratio')),jc.groups('ratio'))
    rows,archives = [],[]
    for key,cert in zip(PLAN['arms'],previous['cases'],strict=True):
        r,z,_ = jc.unpack(root,4,'separate',key,'ratio')
        jc.provenance(base,old,root,r)
        require(dict(r,market=cert['market'])==cert,'Cases must match')
        archives.append(r['archive'])
        for t in jc.ratio.PLAN['starts'][key]:
            for i in range(r['paths']):
                levels = corners(z,i,t)
                for kind in PLAN['measures']:
                    v = diameter(levels,kind)
                    rows.append(dict(group=key,t=t,path=i,kind=kind,
                                     bad=bool((~z['passed'][i,t:t+16]).any()),**v))
    summaries = {}
    for kind in PLAN['measures']:
        items = [r for r in rows if r['kind']==kind]
        summaries[kind] = {g:summarize([r for r in items if g=='all' or r['group']==g],target[kind][1])
                           for g in ['all',*PLAN['arms']]}
    return finish(dest,dict(plan=PLAN,sha256_lf=fingerprints(FILES),sources=archives,results=summaries),
                  {'bounds.csv':rows})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and
            v['sources']==[c['archive'] for c in read(jc.certificate('ratio'))['cases']],'Input')
    for k in PLAN['measures']:
        by = v['results'][k]
        for key in ['all',*PLAN['arms']]:
            s = by[key]
            require(s['n']==(240 if key=='all' else 80) and
                    s['n']==s['excluded']+s['witness']+s['unresolved'] and
                    s['target']==read(sc.OUT)['filters'][k][1] and s['failed']==0,'Cases')
        for field in ('positive','excluded','witness','unresolved'):
            require(by['all'][field]==sum(by[g][field] for g in PLAN['arms']),'No exclusions')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('base','old','root','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    result = validate(study(a.base,a.old,a.root,a.out))
    for k,v in result['results'].items():
        print(k,v['all'])
    if a.publish:
        write_json(OUT,result)
