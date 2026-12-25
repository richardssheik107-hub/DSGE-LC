"""Apply the actual report calendar to inherited inventory histories, keeping the same policy."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_market as market, sc_market as sm
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, months,
                     private_directory, read, require, rows, write_csv, write_json)

DOC = ROOT/'references/lc_evidence_emp_market_replay_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = [DOC, market.OUT, sm.OUT, Path(sm.__file__).resolve(), Path(sm.t.__file__).resolve(),
         Path(__file__).resolve()]
WEIGHTS = PLAN['weights']
VIEWS = PLAN['views']
RANKS = PLAN['ranks']
PRIMARY = PLAN['primary']-1
ANCHOR = list(sm.CONFIG).index(('expanded','separate'))


def mapping(table):
    """Positions in an inherited block starting two months before the first level."""
    dates = months('2024-03','2026-02')
    require([row['month'] for row in table] == dates[2:], 'Prior block')
    t = np.arange(3,len(dates))
    start = np.array([dates.index(r['open_month']) for r in table[1:]])
    latest = np.array([dates.index(r['pre_day_month']) for r in table])
    require(np.all(start>=1) and np.all(start<=latest[1:]) and np.all(latest[1:]<t)
            and np.all(np.diff(latest)>=0), 'No future inventory')
    left = np.stack((t-1, t-2, start-1, latest[1:]-1, latest[:-1]))
    right = np.stack((t, t-1, start, latest[1:], latest[1:]))
    require(left.min()>=0 and np.all(right>=left) and right.max()==23, 'No negative indexing')
    return np.stack((left,right))


def observations(folder):
    rec = market.validate(read(market.OUT))
    require(read(folder/'audit.json') == rec, 'Matched empirical archive')
    tables = {k:rows(folder/k,h) for k,h in rec['local_sha256'].items()}
    history = [r for r in tables['clocks.csv'] if r['block']=='prior']
    allrows = [r for k in ('moments.csv','omissions.csv') for r in tables[k] if r['block']=='prior']
    maps = []
    bounds = np.empty((RANKS,len(VIEWS),2))
    for i in range(RANKS):
        cohort = [r for r in history if int(r['rank'])==i+1]
        maps.append(mapping(cohort))
        for j,field in enumerate(VIEWS):
            x = [float(r['expost']) for r in allrows if int(r['rank'])==i+1 and r['stock']==field]
            require(len(x)==46, 'Both quotes, original and drop 22')
            bounds[i,j] = [min(x),max(x)]
    return np.stack(maps,axis=1),bounds


def inherited(base,group,label,cert):
    day = base/'供给扩张_20261225'
    meta,f = sm.verify(day/'市场窗口A',group,label)
    require(meta['sha']==next(r['source'] for r in cert['results']
                              if r['group']==group and r['label']==label), 'Section 299 source')
    pieces = []
    for d in sm.PLAN['designs']:
        info,z,m = sm.t.frozen(base/'改期与市场_20261225/交互A',day/'整程A',day/'重解A',
                               group,label,d)
        require(all(info[k]==h for k,h in meta['inputs'][d].items()) and m.tau==.5, 'Same rule')
        for t in sm.t.mc.PLAN['starts'][d]:
            require(t>=2 and z['passed'].shape[1]>=t+22,'History coverage')
            # Never evaluate a replacement decision or mix states from two paths.
            a = np.stack([z[k][:,t-2:t+22] for k in
                          ('spot','q','forward','inv','physical','passed')],axis=1)
            pieces.append(a)
    prices,output,future,inv,physical,valid = np.concatenate(pieces).transpose(1,0,2)
    require(inv.shape==(352,24) and min(x.min() for x in (prices,output,future,inv,physical))>0.,
            'Levels and supporting dates')
    bad = ~(valid.astype(bool).all(1))
    with np.load(f,allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['flags'],~valid[:,2:].astype(bool).all(1))
        baseline = np.stack([archive['primary_monthly_'+str(w)][:,2] for w in WEIGHTS])
    stock = np.stack([inv+w*(physical-inv) for w in WEIGHTS])
    return prices[:,2:],output[:,2:],future[:,2:],stock,bad,baseline


def replay(prices,output,future,stock,maps):
    """Residualize once per path. The same monthly P, Q, F apply to every mask."""
    x = np.diff(np.log(prices),axis=1)
    y = np.diff(np.log(output),axis=1)
    spread = np.log(future[:,1:]/prices[:,1:])
    Z = np.stack([np.ones_like(x),x,y],axis=-1)
    require((np.linalg.matrix_rank(Z)==3).all(), 'Control rank')
    U = np.linalg.qr(Z,mode='reduced')[0]
    projection = np.eye(21)-U@U.transpose(0,2,1)
    b = (projection@spread[...,None])
    require(np.linalg.norm(b,axis=1).min()>1.e-12, 'Spread residual')
    b = b/np.linalg.norm(b,axis=1,keepdims=True)
    left,right = maps
    results = []
    for level in stock:
        log = np.log(level)
        changes = log[:,right]-log[:,left]
        residual = changes.reshape(len(x),-1,21)@projection
        lengths = np.linalg.norm(residual,axis=-1)
        require(lengths.min()>1.e-12,'Inventory residual')
        result = (residual@b)[...,0]/lengths
        results.append(result.reshape(len(x),RANKS,len(VIEWS)))
    return np.stack(results)


def evaluate(v,bad,limits):
    """v has dimensions policy, inventory definition, window, rank, view."""
    require(v.shape==(12,3,352,14,5) and bad.shape==(12,352) and limits.shape==(14,5,2)
            and np.isfinite(v).all() and np.abs(v).max()<=1.+1.e-12, 'All maps')
    hit = (v>=limits[:,:,0])&(v<=limits[:,:,1])
    details,overview = [],[]
    for g,(group,label) in enumerate(sm.CONFIG):
        for w,weight in enumerate(WEIGHTS):
            for i in range(RANKS):
                joint = hit[g,w,:,i,:].all(1)
                for j,field in enumerate(VIEWS):
                    x = v[g,w,:,i,j]
                    details.append(dict(group=group,label=label,weight=weight,rank=i+1,view=field,
                                        lo=limits[i,j,0],hi=limits[i,j,1],minimum=x.min(),
                                        median=np.median(x),maximum=x.max(),negative=(x<0).sum(),
                                        inside=hit[g,w,:,i,j].sum(),joint=joint.sum(),
                                        failed=bad[g].sum(),joint_failed=(joint&bad[g]).sum()))
    for w,weight in enumerate(WEIGHTS):
        a = hit[:,w]
        all5 = a.all(-1)
        timing = a[:,:,:,1:].all(-1)
        overview.append(dict(weight=weight,
            main_minimum=v[:,w,:,PRIMARY,:].min((0,1)).tolist(),
            main_maximum=v[:,w,:,PRIMARY,:].max((0,1)).tolist(),
            main_med=np.median(v[ANCHOR,w,:,PRIMARY,:],axis=0).tolist(),
            main_inside=a[:,:,PRIMARY,:].sum((0,1)).tolist(),
            ranks_inside=a.sum((0,1)).tolist(),ranks_joint=all5.sum((0,1)).tolist(),
            ranks_without_current=timing.sum((0,1)).tolist(),
            any_joint=int(all5.any(-1).sum()), any_joint_failed=int((all5.any(-1)&bad).sum())))
    return overview,details


def validate(rec):
    check_hashes(rec,FILES)
    parent = market.validate(read(market.OUT))
    original = sm.validate(read(sm.OUT))
    require(rec['design']==PLAN and VIEWS==market.FIELDS and WEIGHTS==sm.PLAN['stock']
            and rec['shape']==[12,3,352,14,5] and rec['policies']==[list(k) for k in sm.CONFIG]
            and len(rec['links'])==len(sm.CONFIG) and len(rec['bad'])==12
            and sum(rec['bad'])>=original['counts']['primary_monthly']['0.5']['bad']
            and rec['market']==parent['local_sha256'] and
            all(len(rec['local_sha256'][k])==64 for k in ('replay.npz','comparisons.csv')), 'Scope')
    for (g,l), h in zip(sm.CONFIG,rec['links'],strict=True):
        require(h==next(r['source'] for r in original['results']
                        if r['group']==g and r['label']==l), 'Parents')
    limits = np.asarray(rec['limits'])
    require(limits.shape==(14,5,2) and np.all(limits[:,:,0]<=limits[:,:,1]) and
            np.abs(limits).max()<=1., 'Rank-specific ranges')
    for j,k in enumerate(VIEWS):
        bound = parent['profile']['prior'][k]['expost']['omit']
        require(limits[:,j,0].min()<=bound[0] and limits[:,j,1].max()>=bound[1], 'Bounds')
    for weight,r in zip(WEIGHTS,rec['summary'],strict=True):
        a = np.array(r['ranks_inside'])
        b = np.array(r['ranks_joint'])
        c = np.array(r['ranks_without_current'])
        require(r['weight']==weight and a.shape==(14,5) and b.shape==c.shape==(14,)
                and (a<=4224).all() and (a.min(1)>=b).all() and (b>=0).all() and
                (b<=c).all() and (c<=a[:,1:].min(1)).all() and
                a[PRIMARY].tolist()==r['main_inside'] and
                np.all(np.asarray(r['main_minimum'])<=r['main_med']) and
                np.all(np.asarray(r['main_maximum'])>=r['main_med']) and
                0<=r['any_joint_failed']<=r['any_joint']<=4224 and
                b.max()<=r['any_joint']<=b.sum(), 'Comparison counts')
    return rec


def run(base,folder,out):
    private_directory(out)
    cert = sm.validate(read(sm.OUT))
    maps,limits = observations(folder)
    values,failed,links = [],[],[]
    for group,label in sm.CONFIG:
        p,q,f,balances,bad,original = inherited(base,group,label,cert)
        x = replay(p,q,f,balances,maps)
        np.testing.assert_allclose(x[:,:,:,0],np.repeat(original[:,:,None],RANKS,axis=2),
                                   rtol=0.,atol=1.e-11)
        values.append(x)
        failed.append(bad)
        links.append(next(r['source'] for r in cert['results']
                          if r['group']==group and r['label']==label))
    a,b = np.stack(values),np.stack(failed)
    summary,detail = evaluate(a,b,limits)
    archive = out/'replay.npz'
    with archive.open('xb') as h:
        np.savez_compressed(h,correlation=a,failed=b,calendar=maps,limits=limits)
    info = dict(design=PLAN,sha256_lf=fingerprints(FILES),shape=list(a.shape),
                policies=[list(k) for k in sm.CONFIG],links=links,
                market=read(market.OUT)['local_sha256'],bad=b.sum(1).tolist(),summary=summary,
                limits=limits.tolist())
    # The archive and CSV are generated in the same fresh directory.
    write_csv(out/'comparisons.csv',detail)
    info['local_sha256'] = {k:digest(out/k) for k in ('replay.npz','comparisons.csv')}
    validate(info)
    write_json(out/'audit.json',info)
    return info


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('base','folder','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    rec = run(args.base,args.folder,args.out)
    print(rec['shape'],rec['bad'])
    for row in rec['summary']:
        print(row['weight'],row['main_med'],row['main_inside'],row['ranks_joint'],
              row['ranks_without_current'])
    if args.publish:
        write_json(OUT,rec)
