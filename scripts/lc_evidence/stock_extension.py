"""Independent, stratified starts and a longer horizon for each frozen rule."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_selection as st
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

rep = st.rep
FILES = [*st.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_stock_extension_20261224.json'
PLAN = dict(seed=202612241648,first=list(range(16)),months=120,
            windows={'early':[20,36],'late':[60,76,92]},replay=rep.PLAN,
            protocol='Fresh follow-up after primary design. All 16 first innovations, equal weights, '
                     'independent future signs paired across the three designs. Anchor start only.')


def tape():
    require(PLAN['seed'] not in [rep.PLAN['validation_seed'],rep.proj.fp.PLAN['seed'],
                               *rep.proj.fp.PLAN['reserved']],'Independent series')
    s = np.random.default_rng(PLAN['seed']).integers(16,size=(16,PLAN['months']-1))
    return np.column_stack((PLAN['first'],s))


def simulate(base,root,s,dest):
    private_directory(dest)
    signs = tape()
    panel, residuals = [],[]
    with st.fit.design(s):
        m,f,meta = st.proj.load(base,root,s,6)
        x = np.tile(m.base,(16,1))
        x[:,:4] += m.eps[signs[:,0]]*m.p.shock_scales
        for t in range(PLAN['months']):
            v,y,checks = rep.evaluate(m,f,x)
            for i,status in enumerate(checks):
                residuals.append(dict(t=t,path=i,**status.pop('raw')))
                panel.append(dict(t=t,path=i,sign=int(signs[i,t]),
                                  state=json.dumps(x[i].tolist(),allow_nan=False),
                                  **{name:float(v[name][i]) for name in rep.FIELDS},
                                  valid=rep.passes(status),**status))
            if t+1<PLAN['months']:
                x = y[np.arange(16),signs[:,t+1]]
            if (t+1)%24==0:
                print(s,t+1,sum(not r['valid'] for r in panel),max(r['peak'] for r in panel),flush=True)
        link = st.a.link_error(m,panel,signs)
    src,folder = st.proj.paths(base,root,s,6)
    require(len(panel)==1920 and meta['policy']==digest(src) and
            meta['correction']==digest(folder/'rule.npz'),'All paths and rules')
    report = dict(sha256_lf=fingerprints(FILES),plan=PLAN,factor=s,policy=meta['policy'],
                  projection=meta['correction'],sample=meta['sample'],max_link=link)
    return finish(dest,report,{'paths.csv':panel,'equations.csv':residuals})


def check_panel(folder,s,reference):
    summary = read(folder/'audit.json')
    check_hashes(summary,FILES)
    require(summary['plan']==PLAN and summary['factor']==s==reference['factor'] and
            all(summary[k]==reference[k] for k in ('sample','policy','projection')), 'Rule or training set')
    rows1,rows2 = [rows(folder/k,summary['local_sha256'][k]) for k in ('paths.csv','equations.csv')]
    require(len(rows1)==len(rows2)==1920, 'Missing state')
    signs = tape()
    for j,(r,eq) in enumerate(zip(rows1,rows2,strict=True)):
        t,i = divmod(j,16)
        require((t,i,signs[i,t])==(int(r['t']),int(r['path']),int(r['sign'])) and
                (t,i)==(int(eq.pop('t')),int(eq.pop('path'))), 'Timing')
        values = np.array([float(v) for v in eq.values()])
        require(len(values)==reference['equations'] and np.isfinite(values).all() and
                max(abs(values))==float(r['peak'])==abs(float(eq[r['binding']])) and
                str(rep.passes({k:float(r[k]) for k in ('peak','settlement','floor')}))==r['valid'],
                'Reported and recomputed residuals')
    z = {k:np.array([float(r[k]) for r in rows1]).reshape(120,16).T
         for k in (*rep.FIELDS,'floor','peak','settlement')}
    x = np.array([json.loads(r['state']) for r in rows1]).reshape(120,16,27).transpose(1,0,2)
    require(np.isfinite(x).all() and np.isfinite(list(z.values())).all(),'Finite levels')
    _,err = st.flows(x,z)
    failed = [r for r in rows1 if r['valid']=='False']
    valid = np.array([r['valid']=='True' for r in rows1]).reshape(120,16).T
    labels = {}
    for k,a,b in [('early',0,60),('late',60,120),('full',0,120)]:
        u = valid[:,a:b]
        issues = [r for r in failed if a<=int(r['t'])<b]
        labels[k] = dict(paths=int(u.all(1).sum()),failures=len(issues),
                         first_month=int(issues[0]['t'])+1 if issues else None,
                         peak=float(z['peak'][:,a:b].max()),margin=float(z['floor'][:,a:b].min()),
                         settlement=float(z['settlement'][:,a:b].max()))
    check = dict(factor=s,source=digest(folder/'audit.json'),policy=summary['policy'],
                 correction=summary['projection'],max_link=summary['max_link'],flow=err,periods=labels,
                 passed=bool(summary['max_link']<=rep.PLAN['limit'] and valid.all()))
    return check, z, valid,failed


def windows(z,valid,starts):
    levels,flags = [],[]
    for start in starts:
        v = {k:z[k][:,start:start+16] for k in st.COLS}
        levels.append(st.mj.model(v,.5))
        flags.append(~valid[:,start:start+16].all(1))
    return st.profiles(np.vstack(levels)),np.concatenate(flags)


def between(m,obs):
    return (m>=obs.min(0))&(m<=obs.max(0))


def distance(m,obs):
    return np.maximum(0.,np.maximum(obs.min(0)-m,m-obs.max(0)))


def compare(z,valid,group,obs,baseline):
    starts = PLAN['windows'][group]
    w,bad = windows(z,valid,starts)
    u = w['full']
    agree = between(u,obs['full'])
    gain = distance(baseline,obs['full'])-distance(u,obs['full'])
    a = np.column_stack([u[:,0],u[:,1],u[:,6],w['lag'][:,3]])
    cover = np.column_stack([agree[:,0],agree[:,1],agree[:,6],between(w['lag'],obs['lag'])[:,3]])
    rows1 = [dict(t=starts[j//16],path=j%16,failed=bool(bad[j]),q_lag=w['lag'][j,3],
                  **dict(zip(st.mj.METRICS,val))) for j,val in enumerate(u)]
    return dict(n=len(u),direct_failures=int(bad.sum()),medians=np.median(a,axis=0).tolist(),
                inside=cover.sum(0).tolist(),joint=int(cover.all(1).sum()),
                all_seven=int(agree[:,:7].all(1).sum()),all_eleven=int(agree.all(1).sum()),
                closer=(gain>1.e-10).sum(0).tolist(),farther=(gain< -1.e-10).sum(0).tolist()),rows1

def validate(report):
    check_hashes(report,FILES)
    require(report['plan']==PLAN and len(report['cases'])==3 and not report['estimation'],'Extension plan')
    for s,v in zip(st.fit.FACTORS,report['cases'],strict=True):
        require(v['factor']==s and v['flow']<1.e-12 and v['max_link']>=0,'Design')
        f = v['periods']['full']
        require(f['failures']==sum(v['periods'][g]['failures'] for g in PLAN['windows'])
                and f['paths']<=min(v['periods'][g]['paths'] for g in PLAN['windows'])
                and v['passed']==(f['paths']==16 and v['max_link']<=rep.PLAN['limit']), 'Acceptance')
        for g in PLAN['windows']:
            m = v['comparison'][g]
            require(m['n']==16*len(PLAN['windows'][g]) and
                    0<=m['joint']<=min(m['inside']) and 0<=m['all_eleven']<=m['all_seven']<=m['n']
                    and max(np.array(m['closer'])+m['farther'])<=m['n'], 'Paired windows')
    return report


def run(base,work,out,previous):
    private_directory(out)
    previous_data = st.validate(read(previous))
    obs = st.profiles(st.mj.observations(base,base/'夜间推进_20261223')[0][:,:15])
    results,details,bad = [],[],[]
    reference = {}
    for s,record in zip(st.fit.FACTORS,previous_data['cases'],strict=True):
        check,z,valid,failed = check_panel(work/str(s),s,record['high'])
        bad.extend(dict(factor=s,**r) for r in failed)
        check['comparison'] = {}
        for group,starts in PLAN['windows'].items():
            if s==4:
                reference[group] = windows(z,valid,starts)[0]['full']
            stats,panel = compare(z,valid,group,obs,reference[group])
            check['comparison'][group] = stats
            details.extend(dict(s=s,group=group,**r) for r in panel)
        results.append(check)
    rec = dict(sha256_lf=fingerprints(FILES),plan=PLAN,selection=digest(previous,True),cases=results,
               columns=['pq','pi','partial_ib_pq','q_lag'],paired=st.mj.METRICS,estimation=False)
    tables = {'comparisons.csv':details}
    if bad:
        tables['failures.csv'] = bad
    return finish(out,validate(rec),tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','root','work'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--upstream',type=Path,default=st.OUT)
    cli.add_argument('--factor',type=int,choices=st.fit.FACTORS)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.factor is not None:
        require(args.out is None and not args.publish,'Archive panel only')
        simulate(args.base,args.root,args.factor,args.work/str(args.factor))
    else:
        require(args.out is not None,'Output directory')
        report = run(args.base,args.work,args.out,args.upstream)
        if args.publish:
            require(report['selection']==digest(st.OUT,True),'Selection checksum')
            write_json(OUT,report)
