"""Three conditional alternatives from independent risk portfolios, sixth orders and projected rules."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_repeat as sr, sc_rule as rule
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

FILES = list(dict.fromkeys([*sr.FILES,*rule.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_sc_solution_20261225.json'
PLAN = dict(series=rule.PLAN,designs=sr.PLAN['designs'],limits=sr.PLAN['thresholds'],
            observables=['q','q_sc','own_sc','a_sc','arrivals_sc','reserve_level_sc','spot','inv','forward'],
            unit='within-history monthly standard deviations of log changes, ddof=1, then equal-path mean. '
                 'Compare each design to the identically trained expanded separate rule on the same tape. '
                 'Resource ledger and original raw tests cover every point before any market comparison.')


def fitted(supply,l):
    rec = read(supply/'rules'/l/'metadata.json')
    check_hashes(rec,rule.FILES)
    report,prev = [],None
    for i in range(2,7):
        path = supply/'series'/l/f'order{i}.npz'
        coeff = read(path.with_suffix('.json'))
        check_hashes(coeff,rule.ss.FILES)
        require(coeff['case']==rule.ss.spec(l) and coeff['order']==i and digest(path)==coeff['policy_sha256']
                and [u['degree'] for u in coeff['history']]==list(range(2,i+1)),'Order')
        if prev:
            require(coeff['history'][:-1]==prev['history'],'Complete chain')
        prev = coeff
        report.append(coeff['policy_sha256'])
    m,f,info = rule.frozen(supply,l)
    require(rec==info and info['policy']==report[-1],'Rule ancestry')
    file = supply/'rules'/l/'training.npz'
    with np.load(file,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['tape'],rule.fp.tapes())
        X,U = z['states'],z['added']
        require(X.shape==(6144,27) and U.shape==(512,27),'Synthetic rows')
        for i,a in enumerate((X[51*64:52*64],rule.ws.spread(X[-64:],m.base))):
            np.testing.assert_array_equal(U[256*i:256*(i+1)],rule.ws.aug.moves(m,a)[1:].reshape(-1,27))
        require(z['now'].shape==(6144,23) and z['after'].shape==(6144,8,23)
                and z['errors'].shape==(6144,26) and np.isfinite(z['errors']).all(),'Projection')
    with np.load(file.with_name('rule.npz'),allow_pickle=False) as z:
        require(z['beta'].shape==(442,24) and np.isfinite(z['beta']).all(),'Coefficients')
    fixed = dict(case=l,orders=report,training=info['sample'],correction=info['correction'],
                 shares=m.shares.tolist(),loads=m.slopes.tolist(),rush=[m.ore*m.kR,m.kR],
                 holdings=m.base[m.hslice].tolist(),coefficients=prev['history'])
    return m,f,fixed


def variation(z):
    vals = []
    for k in PLAN['observables']:
        require(z[k].min()>0,'Level positive')
        vals.append(np.diff(np.log(z[k]),axis=1).std(1,ddof=1))
    return np.column_stack(vals)


def run(folder,supply,out):
    private_directory(out)
    cases,all_paths,detail,flags = [],[],[],[]
    for l in rule.ss.CASES:
        m,f,c = fitted(supply,l)
        for d in PLAN['designs']:
            h,z,fail = rule.unpack(supply,l,d)
            old,u,_ = sr.sp.unpack(folder,'separate',d)
            h['balance'] = sr.inputs(m,z)
            sr.check_stats(h)
            np.testing.assert_array_equal(z['sign'],u['sign'])
            require(h['training']==c['training'] and h['policy']==c['orders'][-1]
                    and h['correction']==c['correction'],'Reopen')
            # Replay every first sign with the saved rule after a fresh load.
            x = np.tile(m.base,(h['paths'],1))
            x[:,:4] += m.eps[z['sign'][:,0]]*m.p.shock_scales
            np.testing.assert_array_equal(x,z['state'][:,0])
            zero,y,checks = rule.evaluate(m,f,x)
            for k in PLAN['observables']:
                np.testing.assert_allclose(z[k][:,0],zero[k],atol=1.e-13,rtol=0.)
            np.testing.assert_allclose(z['state'][:,1],y[np.arange(len(y)),z['sign'][:,1]],rtol=0.,atol=1.e-13)
            np.testing.assert_allclose([v['peak'] for v in checks],z['peak'][:,0],rtol=0.,atol=1.e-13)
            a,b = variation(z),variation(u)
            for i,(row,control) in enumerate(zip(a,b,strict=True)):
                detail.append(dict(case=l,design=d,path=i,**dict(zip(PLAN['observables'],row,strict=True)),
                                   **{'base_'+k:v for k,v in zip(PLAN['observables'],control,strict=True)}))
            h.update(reference=old['archive'],sd=a.mean(0).tolist(),reference_sd=b.mean(0).tolist(),
                     sd_ratio=(a.mean(0)/b.mean(0)).tolist(),less=(a<b).sum(0).tolist())
            all_paths.append(h)
            flags.extend(fail)
            print(l,d,h['peak'],h['failures'],flush=True)
        cases.append(c)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases,paths=all_paths))
    tables = {'paired.csv':detail}
    if flags:
        tables['failures.csv'] = flags
    return finish(out,v,tables)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['case'] for r in v['cases']]==list(rule.ss.CASES) and
            len({r['correction'] for r in v['cases']})==3 and
            len({p for r in v['cases'] for p in r['orders']})==15,'Independent orders')
    for r in v['cases']:
        a,b = rule.ss.CASES[r['case']]
        require(len(r['orders'])==5 and [x['degree'] for x in r['coefficients']]==list(range(2,7))
                and r['rush'][0]==b*r['rush'][1] and r['loads'][0]==a*r['loads'][1]
                and r['loads'][1]==r['loads'][2],'Technology')
    require([(r['label'],r['design']) for r in v['paths']]==
            [(k,d) for k in rule.ss.CASES for d in PLAN['designs']],'Histories')
    for h in v['paths']:
        sr.check_stats(h)
        c = next(u for u in v['cases'] if u['case']==h['label'])
        require(h['policy']==c['orders'][-1] and h['correction']==c['correction'] and
                h['training']==c['training'] and h['link']==0 and h['s']==4
                and len(h['less'])==len(PLAN['observables']) and min(h['less'])>=0
                and max(h['less'])<=h['paths'],'Pairing')
        np.testing.assert_allclose(np.multiply(h['sd_ratio'],h['reference_sd']),h['sd'],atol=1.e-14,rtol=0.)
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','supply','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.folder,a.supply,a.out)
    if a.publish:
        write_json(OUT,v)
