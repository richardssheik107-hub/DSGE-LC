"""#642. Calendar timing of price and output, separate from same-tree shock contrasts."""
from pathlib import Path
import argparse
import numpy as np
from scipy.stats import rankdata
from . import dispatch_release as prior
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_price_timing_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_price_timing_20261228.json'
FILES = [*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]
pool = prior.pool
src = pool.hull.src
EPS = read(REG)['threshold']
LAGS = ('previous_price','same_price','next_price')


def code():
    table = fingerprints(FILES)
    return dict(files=len(table),sha256_lf=prior.hash_object(table))


def sign(x):
    return 1 if x>EPS else -1 if x< -EPS else 0


def triplets(dates):
    m = np.array(dates,dtype='datetime64[M]').astype(int)
    require(len(m)>=6 and np.all(np.diff(m)>0),'Strict calendar order')
    centers = np.flatnonzero(m[2:]-m[:-2]==2)+1
    return centers[:,None]+np.arange(-1,2)


def corr(x,y):
    require(len(x)==len(y)>=3 and np.isfinite([x,y]).all(),'Finite paired changes')
    a,b = x-x.mean(), y-y.mean()
    n = np.linalg.norm(a)*np.linalg.norm(b)
    require(n>0.,'Positive variation in the common window')
    return float((a@b)/n)


def deleted(x,y,windows):
    def census(masks):
        vals = [corr(x[keep],y[keep]) for keep in masks]
        return dict(counts=[sum(sign(a)==s for a in vals) for s in (-1,0,1)],
                    low=min(vals),high=max(vals))
    rows = np.arange(len(x))
    centers = census(rows!=k for k in rows)
    calendar = census(~np.any(windows==k,axis=1) for k in np.unique(windows))
    return dict(pearson=corr(x,y),spearman=corr(rankdata(x),rankdata(y)),
                centers=centers,calendar=calendar)


def compare(a,windows):
    require(a.shape==(22,4) and np.isfinite(a).all() and windows.shape==(18,3),
            'Complete panel and adjacent three-month support')
    table = {}
    for p,q,i,b in a:
        labels = {-1:'down',0:'flat',1:'up'}
        target = table.setdefault(labels[sign(p)]+'_'+labels[sign(q)],
                                  dict(n=0,stock=[0]*3,basis=[0]*3))
        target['n']+=1
        target['stock'][1+sign(i)]+=1
        target['basis'][1+sign(b)]+=1
    out = dict(full=deleted(a[:,0],a[:,1],np.arange(len(a))[:,None]),groups=table)
    for j,k in enumerate(LAGS):
        out[k] = deleted(a[windows[:,j],0],a[windows[:,1],1],windows)
    return out


def project(base,root):
    stamp = code()
    prior.verify(read(prior.PUBLIC))
    summary = read(root/'pool625.json')
    require(summary['id']==625 and summary['sha256_lf']==fingerprints(pool.FILES),
            'Registered market summary')
    dates = list(pool.DATES)
    windows = triplets(dates)
    panels = [src.old.score.seq.market.panel(base.parent,ed) for ed in ('A','B')]
    results = {}
    for scope in pool.SCOPES:
        a,b = [src.market.observed(panel,dates,scope) for panel in panels]
        np.testing.assert_array_equal(a,b)
        results[scope] = compare(a,windows)
    for rule in pool.RULES:
        path = root/'hull617'/(rule+'.json')
        score = root/'score608'/'both'/(rule+'.json')
        require(summary['sources'][rule]==digest(path) and read(path)['seals']['both']==digest(score),
                'Same signed market scores')
        row = read(score)
        require(row['sha256_lf']==fingerprints(src.FILES) and row['rule']==rule and
                row['id']==608 and row['arm']=='both','Matched completed runs')
        for arm,z in [('identity',row['references']['571']),('both',row['means'])]:
            require(set(z)==set(dates),'No substitution for missing months')
            results[arm+'_'+rule] = compare(np.asarray([z[d] for d in dates]),windows)
    require(stamp==code(),'Stable code')
    return dict(id=642,source=stamp,months=len(dates),windows=len(windows),series=results)


def verify(report):
    require(EPS==1.e-10 and report['source']==code() and report['id']==642 and report['months']==22
            and report['windows']==18 and set(report['series'])==set(pool.SCOPES)|
            {arm+'_'+rule for rule in pool.RULES for arm in ('identity','both')},
            'Same real and model scopes')
    for row in report['series'].values():
        require(sum(x['n'] for x in row['groups'].values())==22 and
                all(sum(x['stock'])==sum(x['basis'])==x['n']>0 and
                    len(x['stock'])==len(x['basis'])==3 and min(x['stock']+x['basis'])>=0
                    for x in row['groups'].values()),'Within-sign directions')
        for k in ('full',*LAGS):
            u = row[k]
            require(max(abs(u['pearson']),abs(u['spearman']))<=1.+1.e-12,'Correlation range')
            for label,n in [('centers',22 if k=='full' else 18),('calendar',22)]:
                q = u[label]
                require(-1.-1.e-12<=q['low']<=q['high']<=1.+1.e-12 and
                        len(q['counts'])==3 and sum(q['counts'])==n and min(q['counts'])>=0 and
                        q['counts'][1+sign(q['low'])]>0 and q['counts'][1+sign(q['high'])]>0,
                        'Delete a center or all windows sharing a calendar date')
    return prior.hash_object(report)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(bool(a.base)==bool(a.private),'Both private archives together')
    data = project(a.base,a.private) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    body = read(PUBLIC)
    if data is not None:
        require(data==body,'Independent reconstruction of calendar moments')
    print('Verified private calendars' if data else 'Portable checks',verify(body))
