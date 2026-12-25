"""Paired market comparisons under production weights fixed before the comparison."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_paths as ep,emp_screen as scr,sc_market as sm
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_emp_paired_20261225.json'
FILES = list(dict.fromkeys([*ep.FILES,*scr.FILES,*sm.FILES,sm.OUT,Path(__file__).resolve()]))
TEST = ep.TEST
INDEX = [2,3,4,5,8,9,10,11]
PART = [0,1,2,3,7,8,9,10]
VIEWS = {'prior':22,'extended':26}


def panels(root,key):
    n = VIEWS[key]
    data = scr.cal.source(root,'clocks')
    for rank in range(1,(14 if n==22 else 10)+1):
        sub = [v for v in data if int(v['rank'])==rank][:n]
        require(len(sub)==n,'All dates')
        spot,q,i,cpi,f,g = np.log(scr.cal.positive([[v[k] for k in
                        ('spot','q','mysteel','cpi','close','settle')] for v in sub])).T
        for quote,z in [('close',f),('settle',g)]:
            yield (rank,quote),np.column_stack((np.diff(spot-cpi),np.diff(q),np.diff(i),(z-spot)[1:]))


def excludes(n):
    x = np.arange(n-1)
    return [x]+[x[(x!=j)&(x+1!=j)] for j in range(n)]


def market(root,key):
    real = scr.stats(scr.historic(root,key))[0]
    ix = excludes(VIEWS[key])
    data = dict(panels(root,key))
    g = np.array([[sm.t.rm.statistics(x,i) for i in ix] for x in data.values()])
    base = list(data).index((10,'close'))
    np.testing.assert_allclose(g[base,0,PART],real[INDEX],atol=1.e-12,rtol=0)
    if key=='prior':
        rec,file = sm.verify(root.parent/'供给扩张_20261225/市场窗口A','expanded','separate')
        with np.load(file,allow_pickle=False) as z:
            original = z['primary_monthly']
        np.testing.assert_allclose(g[base,0],original[rec['origin'],0],atol=1.e-12,rtol=0)
        # May list the close and settlement columns in a different order.
        match = np.max(abs(original[:,None]-g[None]),axis=(2,3))
        require(np.max(match.min(0))<=1.e-12 and np.max(match.min(1))<=1.e-12,'Reconcile 299')
    return real,g


def paths(z,key):
    fields = ['q_sc','q_mica','q_salt','q','spot','forward','inv','physical']
    sc,mica,salt,q,p,f,i,g = [z[k] for k in fields]
    np.testing.assert_allclose(sc+mica+salt,q,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(i+z['earmarked']+z['client'],g,atol=1.e-12,rtol=0)
    levels = np.stack((sc,mica,salt,mica+salt,q,p,f,i,.5*(i+g),g),axis=-1)
    require(levels.min()>0 and np.isfinite(levels).all(),'Positive logged observations')
    n = VIEWS[key]
    starts = TEST['starts']
    logs = np.log(np.concatenate([levels[:,j:j+n] for j in starts]))
    flags = np.concatenate([~z['passed'][:,j:j+n].astype(bool).all(1) for j in starts])
    require(logs.shape==(64,n,10) and flags.shape==(64,),'Window coverage')
    return logs,flags


def metrics(x,k):
    vals = scr.stats(x,k)
    s = []
    for r in x:
        d = np.diff(r,axis=0)
        panel = np.column_stack((d[:,5],d[:,4],d[:,7+k],r[1:,6]-r[1:,5]))
        s.append(sm.t.rm.statistics(panel))
    np.testing.assert_allclose(np.array(s)[:,PART],vals[:,INDEX],atol=1.e-11,rtol=0)
    return vals


def compare(g,x,bad):
    ranges = g[:,:,PART]
    lo,hi = ranges.min((0,1)),ranges.max((0,1))
    v = x[:,INDEX]
    ok = (v>=lo)&(v<=hi)
    c,w = ok[:,:4].all(1),ok[:,4:].all(1)
    ratio = np.max(lo[4:]/v[:,4:],axis=1)/np.min(hi[4:]/v[:,4:],axis=1)
    # Same weights must reproduce all four correlations. If a coordinate
    # is outside even the rectangular range, membership is impossible.
    lp = [{'i':int(i),**sm.t.mo.support(ranges[:,:,:4],v[i,:4])} for i in np.flatnonzero(c)]
    return dict(n=len(x),bad=int(bad.sum()),minimum=x.min(0).tolist(),maximum=x.max(0).tolist(),
                median=np.median(x,axis=0).tolist(),in_box=ok.sum(0).tolist(),
                all_correlations=int(c.sum()),all_scales=int(w.sum()),all_eight=int((c&w).sum()),
                shared_scale=int((ratio<=1.).sum()),best_scale_gap=float(ratio.min()),
                convex=sum(int(r['distance']<=sm.t.mo.EPS) for r in lp),lp=lp)


def check_path(root,label):
    r,z,fail = ep.unpack(root,label)
    require(r['points']==TEST['paths']*TEST['months'] and r['paths']==TEST['paths'] and
            r['complete']==TEST['paths'] and len(fail)==r['failures'],'Path recording')
    np.testing.assert_array_equal(z['sign'],ep.driver().tape('paired'))
    if label!='control':
        require(r['policy']==digest(root/'series'/label/'order6.npz'),'New G6')
    return r,z,fail


def audit(root,folder):
    scr.cal.validate(read(scr.cal.OUT))
    observations = {k:market(root,k) for k in VIEWS}
    ref = {k:dict(measured=r.tolist(),shape=list(g.shape),low=g.min((0,1))[PART].tolist(),
                  high=g.max((0,1))[PART].tolist()) for k,(r,g) in observations.items()}
    records,summary,detail,paired,stash = [],[],[],[],{}
    for label in ep.CASES:
        r,z,fail = check_path(folder,label)
        print(label,r['peak'],r['floor'],r['failures'],flush=True)
        records.append(r)
        for key in VIEWS:
            x,bad = paths(z,key)
            g = observations[key][1]
            for ix,w in enumerate(TEST['inventory']):
                vals = metrics(x,ix)
                meta = dict(label=label,view=key,weight=w)
                summary.append(dict(meta,**compare(g,vals,bad)))
                if w==.5:
                    for other in (['control'] if label=='mix' else ['control','mix'] if label=='rock' else []):
                        dif = vals-stash[other,key]
                        paired.append(dict(meta,vs=other,median=np.median(dif,axis=0).tolist(),
                                           positive=(dif>0).sum(0).tolist()))
                    stash[label,key] = vals
                for j,row in enumerate(vals):
                    detail.append(dict(meta,t=TEST['starts'][j//16],path=j%16,bad=int(bad[j]),
                                       **dict(zip(scr.COLS,row,strict=True))))
    info = dict(sha256_lf=fingerprints(FILES),design=ep.PLAN,observations=ref,paths=records,
                comparison=summary,paired=paired,columns=list(scr.COLS),index=INDEX,
                numerical=all(r['failures']==0 for r in records),structural_estimation=False)
    return info,{'matched.csv':detail}


def validate(v):
    check_hashes(v,FILES)
    require(v['design']==ep.PLAN and not v['structural_estimation']
            and v['columns']==list(scr.COLS) and v['index']==INDEX
            and len(v['paired'])==6 and len(v['comparison'])==18,'Frozen comparison')
    require([r['label'] for r in v['paths']]==list(ep.CASES) and
            len(set(r['policy'] for r in v['paths']))==3,'Solutions')
    for r in v['paths']:
        require(r['points']==1920 and r['complete']==r['paths']==16 and
                (r['failures']>0 or (r['peak']<=TEST['raw'] and r['floor']>0 and
                 r['settlement']<=TEST['settlement'])),'Original criteria')
    require(v['numerical']==all(r['failures']==0 for r in v['paths']),'Failures')
    for k,n in VIEWS.items():
        require(v['observations'][k]['shape']==[28 if n==22 else 20,n+1,11],'Market')
    for c in v['comparison']:
        require(c['n']==64 and 0<=c['bad']<=64 and
                0<=c['convex']<=c['all_correlations']==len(c['lp'])<=64 and
                0<=c['all_eight']<=min(c['all_correlations'],c['all_scales'])<=64
                and np.isfinite(c['median']).all() and np.all(np.array(c['minimum'])<=c['median'])
                and np.all(np.array(c['maximum'])>=c['median']),'Window support')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    info,tables = audit(args.root,args.folder)
    validate(finish(private_directory(args.out),info,tables))
    if args.publish:
        write_json(OUT,info)
    else:
        require(info==read(OUT),'Reproduction')
