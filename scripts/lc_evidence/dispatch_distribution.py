"""#644. Target transition distributions, with equal mass across dates despite unequal histories."""
from pathlib import Path
import argparse
import numpy as np
from . import (dispatch_demand_clock as clock, dispatch_distribution_score as score,
               dispatch_distribution_inputs as inputs, dispatch_distribution_stock as stock)
from .record import ROOT, read, digest, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_distribution_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_distribution_20261228.json'
FILES = list(dict.fromkeys([*clock.FILES,clock.PUBLIC,*score.FILES,*inputs.FILES,*stock.FILES,
                            REG,Path(__file__).resolve()]))
EPS = read(REG)['threshold']
market = clock.timing.src
pool = clock.timing.pool


def source():
    files = fingerprints(FILES)
    return dict(files=len(files),sha256_lf=clock.timing.prior.hash_object(files))


def covariance(x):
    require(x.ndim==2 and x.shape[1]==4 and len(x)>1 and np.isfinite(x).all(),'Four finite fields')
    a = x-x.mean(0)
    return a.T@a/len(a)


def corr(c):
    scale = np.diag(c)
    require(c.shape==(4,4) and np.isfinite(c).all() and scale.min()>0., 'Positive variances')
    return float(c[0,1]/np.sqrt(scale[0]*scale[1]))


def moments(samples):
    means = np.stack([x.mean(0) for x in samples])
    between = covariance(means)
    within = np.mean([covariance(x) for x in samples],axis=0)
    mixed = within+between
    independent = between+(1.-1./len(samples))*within
    second = np.mean([x.T@x/len(x) for x in samples],axis=0)
    np.testing.assert_allclose(second-np.outer(means.mean(0),means.mean(0)),mixed,atol=1.e-12,rtol=0.)
    return {name:dict(cov=value.tolist(),rho=corr(value))
            for name,value in [('between',between),('within',within),
                               ('mixed',mixed),('independent',independent)]}


def crosscheck(data,means,ref):
    require(len(data)==22 and all(x.shape in ((64,4),(512,4)) for x in data),'Native target depth')
    cells = []
    for day,x in zip(pool.DATES,data,strict=True):
        j = market.market.opening(day)[1]-1
        require(j in (1,2) and len(x)==8**(1+j),'All signed addresses for this target')
        cells.append(x.reshape(2,4,8**(j-1),2,4,4).mean((1,2,4)))
    cells = np.stack(cells)
    np.testing.assert_allclose(cells.mean((1,2)),means,atol=1.e-11,rtol=0.)
    reduced = clock.separate(cells)
    for k in ('within','combined','terms'):
        np.testing.assert_allclose(reduced[k],ref['signs'][k],atol=1.e-12,rtol=0.)
    for k in ('opening','target','interaction'):
        detail = reduced[k]
        np.testing.assert_allclose(detail['mean'],ref['signs'][k]['mean'],atol=1.e-12,rtol=0.)
        require(all(detail[f]==ref['signs'][k][f] for f in detail if f!='mean'),
                'Same four cells and original contrast signs')


def project(base,root):
    stamp = source()
    prior = read(clock.PUBLIC)
    clock.verify(prior)
    scores = read(root/'pool625.json')
    require(scores['sha256_lf']==fingerprints(pool.FILES),'Same score archive')
    panels = [market.old.score.seq.market.panel(base.parent,edition) for edition in ('A','B')]
    observed,truth = {},{}
    for scope in pool.SCOPES:
        a,b = [market.market.observed(p,pool.DATES,scope) for p in panels]
        np.testing.assert_array_equal(a,b)
        observed[scope] = a
        matrix = covariance(a)
        truth[scope] = dict(cov=matrix.tolist(),rho=corr(matrix))
    results = {}
    for rule in pool.RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(scores['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Matched full means')
        row = read(g)
        arms = inputs.recover(base,root,rule)
        for arm in clock.ARMS:
            key = arm+'_'+rule
            ref = row['means'] if arm=='both' else row['references']['571']
            samples = arms[arm]
            means = [ref[d] for d in pool.DATES]
            crosscheck(samples,means,prior['series'][key])
            ledger = stock.check(samples,observed['steel'])
            require(stock.check(samples,observed['primary'])==ledger,'Single stock measure')
            results[key] = dict(moments=moments(samples),inventory=ledger,
                                scores={k:score.score(samples,v) for k,v in observed.items()})
        print(rule,'full support verified',flush=True)
    require(stamp==source(),'Same programs')
    return dict(id=644,source=stamp,observed=truth,series=results)


def validate_matrix(record):
    c = np.array(record['cov'])
    require(np.allclose(c,c.T,atol=1.e-14,rtol=0.) and np.linalg.eigvalsh(c).min()>=-1.e-12 and
            abs(corr(c)-record['rho'])<=1.e-12,'Covariance matrix and corresponding correlation')
    return c


def verify(body):
    prior = read(clock.timing.PUBLIC)
    require(EPS==1.e-10 and body['id']==644 and body['source']==source() and
            set(body['observed'])==set(pool.SCOPES) and
            set(body['series'])==set(prior['series'])-set(pool.SCOPES),'All market scopes')
    for key,observed in body['observed'].items():
        validate_matrix(observed)
        require(abs(prior['series'][key]['full']['pearson']-observed['rho'])<1.e-10,'Actual correlation')
    for key,row in body['series'].items():
        m = {k:validate_matrix(v) for k,v in row['moments'].items()}
        for k,h in [('independent',21./22.),('mixed',1.)]:
            np.testing.assert_allclose(m[k],m['between']+h*m['within'],atol=1.e-12,rtol=0.)
        require(abs(prior['series'][key]['full']['pearson']-corr(m['between']))<1.e-10,
                'Original mean correlation')
        a = row['inventory']
        require(a['observed']==[10,1,11] and len(a['expected'])==len(a['possible'])==3
                and abs(sum(a['expected'])-22)<1.e-10 and
                all(0<=v<=u<=22 for v,u in zip(a['expected'],a['possible'],strict=True))
                and 0<=a['upper']<=min(1.,a['expected'][2]/11.)+1.e-12
                and a['omitted'] in range(11),'Stock classification and upper bound')
        require(set(row['scores'])==set(pool.SCOPES),'Both production measures')
        for z in row['scores'].values():
            require(set(z)=={'distribution','mean','zero','beats_mean','beats_zero'} and
                    all(len(q)==5 and np.isfinite(q).all() and min(q)>=0. for q in z.values())
                    and all(type(n) is int and 0<=n<=22 for f in ('beats_mean','beats_zero') for n in z[f]),
                    'One joint and four marginal scores')
    return clock.timing.prior.hash_object(body)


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
        require(data==body,'Full distribution reproduction')
    print('Verified target distributions' if data else 'Portable checks',verify(body))
