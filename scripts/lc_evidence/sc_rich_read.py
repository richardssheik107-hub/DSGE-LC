"""Independent support and economic checks for the enriched numerical rule."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_rich as rich, sc_mix as mix
from .record import VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json

ext = mix.ext
sm = ext.sm
OUT = VERIFY/'lc_evidence_sc_rich_read_20261225.json'
PLAN = rich.PLAN
FILES = list(dict.fromkeys([*rich.FILES,*mix.FILES,mix.OUT,Path(__file__).resolve()]))


def fitted(base,old,night,folder):
    m,f,c = rich.frozen(base,old,night,folder,False)
    paths,checks,ref = rich.sources(night)
    require(checks==c['prior'] and ref['file']!=c['correction'] and ref['policy']==c['policy'],'Numerical change')
    with np.load(folder/'training.npz',allow_pickle=False) as z,np.load(folder/'rule.npz',allow_pickle=False) as a:
        i = 0
        for j,file in enumerate(paths):
            with np.load(file,allow_pickle=False) as t:
                if j==0:
                    np.testing.assert_array_equal(t['tape'],rich.rp.fp.tapes())
                    np.testing.assert_array_equal(rich.pair.t.spread(t['states'],m.base),z['added'])
                else:
                    np.testing.assert_array_equal(t['proj'],a['proj'])
                n = PLAN['rows'][j]
                for k in ('now','after','errors'):
                    np.testing.assert_array_equal(z[k][i:i+n],t[k][-n:])
            i += n
        require(z['now'].shape==(6656,23) and a['beta'].shape==(646,24),'Basis')
        # Verify a complete batch of new synthetic inputs with the original series.
        e,_,r,_ = rich.rp.series(base,old,night/'交互A',4,rich.LABEL)
        raw = rich.rp.fp.draw(m,r,z['added'][:32],e.KEEP)[1:]
        for k,x in zip(('now','after','errors'),raw,strict=True):
            np.testing.assert_allclose(z[k][i:i+32],x,atol=1.e-13,rtol=0.)
    return m,f,c


def histories(base,old,night,folder,extended,market):
    ref = ext.validate(read(ext.OUT))['cases'][0]
    o,w,fail = rich.fresh.unpack(extended,rich.LABEL)
    require(o['archive']==ref['archive'],'Original rollout')
    m,f,c = fitted(base,old,night,folder)
    records,errors,changed,table = [],[],[],[]
    meta,file = sm.verify(market,'expanded',rich.LABEL)
    require(meta['inputs']['long']['correction']==ref['correction']==c['prior'][2],'Original projection')
    for d in rich.TAPES:
        h,z,bad = rich.unpack(folder,d)
        require(h['training']==c['sample'] and h['correction']==c['correction'],'Same rule')
        if d=='replay':
            np.testing.assert_array_equal(w['sign'],z['sign'])
            np.testing.assert_array_equal(w['state'][:,0],z['state'][:,0])
            for p,j in np.argwhere(~w['passed']|~z['passed']):
                changed.append(dict(path=p,time=j,prior=w['peak'][p,j],after=z['peak'][p,j],
                                    old_ok=w['passed'][p,j],new_ok=z['passed'][p,j]))
            h['gained'] = int((~w['passed']&z['passed']).sum())
            h['lost'] = int((w['passed']&~z['passed']).sum())
            h['max_rel'] = {k:float(abs(z[k]/w[k]-1.).max()) for k in ext.sol.PLAN['observables']}
        errors.extend(bad)
        h['balance'] = ext.sr.inputs(m,z)
        h['blocks'] = ext.numerical(z)
        # Recheck with no repeated-input cache. Checkpoints fixed, all paths.
        gaps = []
        for j in [0,119,239,359]:
            a,y,r = ext.sr.sp.jc.paths.audit.evaluate(m,f,z['state'][:,j])
            for k in ext.sol.PLAN['observables']:
                gaps.append(float(abs(a[k]-z[k][:,j]).max()))
            gaps.append(float(abs(np.array([u['peak'] for u in r])-z['peak'][:,j]).max()))
        h['parity'] = max(gaps)
        x,flags,_,_ = ext.samples(z,m,ext.PLAN['starts'])
        v,b = mix.windows(z,m,ext.PLAN['starts'])
        np.testing.assert_array_equal(b,flags)
        with np.load(file,allow_pickle=False) as data:
            h['market'] = {k:ext.compare(data[k],x[(*k.split('_'),.5)],b)
                           for k in read(sm.OUT)['targets']}
        h['dispersion'] = mix.ranges(v['other'])
        for i,r in enumerate(v['other']):
            table.append(dict(design=d,path=i%h['paths'],start=ext.PLAN['starts'][i//h['paths']],
                              flagged=b[i],**dict(zip(mix.PLAN['columns'],r,strict=True))))
        records.append(h)
        print(d,h['failures'],h['peak'],flush=True)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),reference=o['archive'],cases=records,
             rule={k:c[k] for k in ('policy','prior','correction','sample','metrics')})
    tables = {'dispersions.csv':table}
    if changed:
        tables['contrast.csv'] = changed
    if errors:
        tables['failures.csv'] = errors
    return validate(v),tables


def validate(v):
    check_hashes(v,FILES)
    r = v['rule']
    pub = read(ext.OUT)['cases'][0]
    require(v['plan']==PLAN and v['reference']==pub['archive'] and r['prior'][2]==pub['correction']
            and r['policy']==pub['policy'] and r['metrics']['width']==646
            and [h['design'] for h in v['cases']]==list(rich.TAPES),'Design')
    for h in v['cases']:
        n,T,_ = rich.TAPES[h['design']]
        ext.sr.limits(h,'failures')
        require(h['paths']==n and h['points']==n*T and h['balance']<1.e-12 and h['parity']<1.e-12
                and all(h[k]==r[k] for k in ('policy','correction')) and h['training']==r['sample']
                and sum(u['failures'] for u in h['blocks'])==h['failures']
                and h['complete']==h['blocks'][-1]['cumulative'] and h['peak']==max(u['peak'] for u in h['blocks'])
                and len(h['market'])==6,'All points')
        if h['design']=='replay':
            require(h['failures']==pub['failures']-h['gained']+h['lost'] and 0<=h['gained']<=pub['failures']
                    and 0<=h['lost']<=h['failures'],'All changes')
        for u in h['market'].values():
            require(0<=u['bad_hull']<=u['hull']<=u['box']<=u['n']==12*n and
                    0<=u['volume']<=min(u['singles'][7:]),'Joint bounds')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','night','folder','extended','market','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    private_directory(a.out)
    v,tables = histories(a.base,a.old,a.night,a.folder,a.extended,a.market)
    finish(a.out,v,tables)
    if a.publish:
        write_json(OUT,v)
