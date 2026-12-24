"""Track original and ratio policies on matched innovations, including differences on failures."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_comparison as jc
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json)

st,ext = jc.st,jc.paths.ext
FILES = [*jc.FILES,st.OUT,ext.OUT,Path(__file__).resolve()]
PLAN = dict(horizons={'short':['first','reference'],'long':['long']},
            fields=['spot','q','inv','physical','forward','c','j','planned'],
            metrics=jc.CRITERIA,method='Compare all levels and windows including failed histories',
            rule='Projected polynomials versus projected ratios, same transition shocks and stocks at entry')
OUT = VERIFY/'lc_evidence_ratio_pairs_20261225.json'


def source(base,old,root,key,rule):
    if key=='reference' and rule=='ordinary':
        archive = old.parent/'延长对照A'/'4'
        v = st.validate(read(st.OUT))
        expected = next(c['high'] for c in v['cases'] if c['high']['factor']==4)
        stat,z,valid,_ = ext.check_panel(archive,4,expected)
        saved = next(c for c in ext.validate(read(ext.OUT))['cases'] if c['factor']==4)
        require(stat=={k:r for k,r in saved.items() if k!='comparison'},'Original history')
        z.update(passed=valid,sign=ext.tape())
        return dict(archive=stat['source'],policy=stat['policy'],correction=stat['correction']),z
    v,z,_ = jc.unpack(root,4,'separate',key,rule)
    jc.provenance(base,old,root,v)
    return {k:v[k] for k in ('archive','policy','correction')},z


def distances(z,key):
    profiles,flags = ext.windows(z,z['passed'],jc.ratio.PLAN['starts'][key])
    return np.column_stack((profiles['full'][:,[0,1,6]],profiles['lag'][:,3])),flags


def pair(base,old,root,key):
    a,z = source(base,old,root,key,'ordinary')
    b,y = source(base,old,root,key,'ratio')
    require(a['policy']==b['policy'] and a['correction']!=b['correction'],'Only the numerical rule changes')
    np.testing.assert_array_equal(z['sign'],y['sign'])
    if 'state' in z:
        np.testing.assert_array_equal(z['state'][:,0],y['state'][:,0])
    A,fa = distances(z,key)
    B,fb = distances(y,key)
    i,j = z['passed'],y['passed']
    require(np.isfinite(A).all() and np.isfinite(B).all(),'Unusable comparison')
    v = dict(key=key,ordinary=a,ratio=b,n=i.size,failed=[int((~t).sum()) for t in (i,j)],
             histories=[int(t.all(1).sum()) for t in (i,j)],repaired=int((~i&j).sum()),
             new=int((i&~j).sum()),window_count=len(fa),flagged=[int(t.sum()) for t in (fa,fb)],
             peak=[float(t['peak'].max()) for t in (z,y)],
             median=[np.median(t,axis=0).tolist() for t in (A,B)],max_window=abs(B-A).max(0).tolist(),
             max_level=[float(abs(y[k]-z[k]).max()) for k in PLAN['fields']])
    rows = [dict(key=key,i=n,ordinary_bad=bool(fa[n]),ratio_bad=bool(fb[n]),
                 **{k:float(B[n,t]-A[n,t]) for t,k in enumerate(PLAN['metrics'])}) for n in range(len(A))]
    return v,rows


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['key'] for r in v['cases']]==PLAN['horizons'][v['horizon']],'Order')
    for r in v['cases']:
        n,T,_ = jc.ratio.DESIGNS[r['key']]
        a,b = r['failed']
        require(r['n']==n*T and r['window_count']==n*len(jc.ratio.PLAN['starts'][r['key']])
                and r['ordinary']['policy']==r['ratio']['policy']
                and r['ordinary']['correction']!=r['ratio']['correction']
                and a-r['repaired']==b-r['new']>=0 and 0<=r['repaired']<=a and 0<=r['new']<=b,'Pairs')
        for i in range(2):
            require(0<=r['histories'][i]<=n and
                    (r['failed'][i]==0)==(r['histories'][i]==n) and
                    0<=r['flagged'][i]<=r['window_count'],'Denominators')
        require(np.max(abs(np.subtract(*r['median']))-r['max_window'])<=1.e-13,'Window differences')
    return v


def certificate(horizon):
    return OUT if horizon=='short' else OUT.with_name(OUT.name.replace('pairs','pairs_long'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','old','root','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--horizon',choices=PLAN['horizons'],required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    private_directory(a.out)
    cases,rows = [],[]
    for key in PLAN['horizons'][a.horizon]:
        c,r = pair(a.base,a.old,a.root,key)
        print(key,c['failed'],c['histories'],c['max_window'],flush=True)
        cases.append(c)
        rows.extend(r)
    rec = validate(finish(a.out,dict(sha256_lf=fingerprints(FILES),plan=PLAN,horizon=a.horizon,cases=cases),
                          {'window_differences.csv':rows}))
    if a.publish:
        write_json(certificate(a.horizon),rec)
