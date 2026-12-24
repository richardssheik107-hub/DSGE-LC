"""Rebuild the new simulations, exposure diagnostics and comparable market summaries."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_paths as paths, ratio_paths as ratio
from .record import (check_hashes, digest, fingerprints, finish, private_directory, read,
                     require, write_json, VERIFY)

st = paths.ext.st
FILES = list(dict.fromkeys([*paths.FILES,*ratio.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_joint_comparison_20261225.json'
CRITERIA = ['pq','pi','partial_ib_pq','lag_qi']
PARTS = ['plan','unanticipated','expected_inventory','discount','raw_gap']
PLAN = dict(primary='first',windows=paths.PLAN['starts'],stock=.5,criteria=CRITERIA,
            parts=PARTS,labels=paths.ja.LABELS,
            unit='original conditions; monthly growth in logs for market and common previous Q for plan',
            scope='All windows reported including those with a flagged date. Never use survivors only.')


def unpack(root,s,label,design,rule):
    engine = paths if rule=='ordinary' else ratio.driver()
    folder = engine.location(root,s,label,design)
    rec = read(folder/'audit.json')
    meta = rec['meta']
    check_hashes(meta,engine.FILES)
    require(meta['plan']==engine.PLAN and (meta['s'],meta['label'],meta['design'])==(s,label,design),
            'Unexpected validation')
    tape = engine.tape(design)
    n,T = tape.shape
    blocks,peaks,details = [],[],[]
    step = paths.PLAN['chunk']
    require(len(rec['blocks'])*step==T,'Blocks')
    link = None
    for j,u in enumerate(rec['blocks']):
        file = folder/f't{step*j}.npz'
        sig = read(file.with_suffix('.json'))
        require(u['sha']==digest(file) and u['time']==j*step and sig==dict(u,input=meta),'Audit block')
        with np.load(file,allow_pickle=False) as data:
            raw = data['raw']
            require(raw.shape==(step,n,len(data['labels'])) and np.isfinite(raw).all(),'Every equation')
            p = abs(raw).max(2)
            np.testing.assert_array_equal(p,data['peak'])
            flags = (p<=paths.PLAN['limit'])&(data['floor']>0)&(data['settlement']<=paths.PLAN['settlement'])
            require(np.array_equal(flags,data['passed']) and int((~flags).sum())==u['failures'] and
                    p.max()==u['peak'],'Raw flags')
            if link is not None:
                np.testing.assert_array_equal(link,data['state'][0])
            link = data['last']
            keep = {k:data[k] for k in data.files if k not in ('raw','labels','last')}
            for t,i in np.argwhere(~flags):
                details.append(dict(rule=rule,s=s,label=label,design=design,path=int(i),t=int(j*step+t),
                                    peak=float(p[t,i]),binding=str(data['labels'][abs(raw[t,i]).argmax()]),
                                    floor=float(data['floor'][t,i]),shock=int(data['sign'][t,i])))
            peaks.append(abs(raw[:,:,np.flatnonzero(np.isin(data['labels'],
                ['plan_foc','reduced_crosscheck','plan_new_check','stock_interior','mean_decomposition']))]).max())
            blocks.append(keep)
    z = {k:np.concatenate([r[k] for r in blocks]).swapaxes(0,1) for k in blocks[0]}
    require(all(np.isfinite(x).all() for x in z.values()),'Finite')
    np.testing.assert_array_equal(z['sign'],tape)
    x = z['state']
    st.flows(x,z)
    k,h,L = meta['k'],meta['kI'],meta['interaction']
    require(np.isclose(L,paths.ja.LABELS[label]*np.sqrt(k*h),rtol=0.,atol=1.e-13),'Cost')
    surprise = z['q']-x[:,:,17]
    change = z['inv']-x[:,:,18]
    np.testing.assert_allclose(z['adjust_deriv'],h*change+L*surprise,atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(x[:,1:,17],z['planned'][:,:-1],atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(x[:,1:,4],z['q'][:,:-1],atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(x[:,1:,14:16],z['h'][:,:-1,:2],atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(z['premium']+z['forward'],z['forecast'],atol=1.e-13,rtol=0.)
    bad = ~z['passed']
    stats = dict(rule=rule,s=s,label=label,design=design,archive=digest(folder/'audit.json'),
                 policy=meta['policy'],correction=meta['correction'],training=meta['training_rows'],
                 ratio=meta.get('ratio'),k=k,h=h,link=L,points=int(n*T),paths=n,
                 complete=int((~bad.any(1)).sum()),failures=int(bad.sum()),
                 first=min((r['t'] for r in details),default=None),peak=float(z['peak'].max()),
                 plan_check=float(max(peaks)),floor=float(z['floor'].min()),
                 settlement=float(z['settlement'].max()),through60=int(z['passed'][:,:60].all(1).sum()))
    require(len(details)==stats['failures'],'No exclusions')
    return stats,z,details


def centered(x):
    return x-x.mean(1,keepdims=True)


def summaries(z,stats,observed):
    """Produce market and plan diagnostics with separately normalized data definitions."""
    q,u,x = z['q'],z['planned'],z['state']
    S = .5*(z['inv']+z['physical'])
    lam = stats['link']/stats['k']
    current = stats['design']
    starts = ratio.PLAN['starts'][current]
    def window(w):
        return np.concatenate([w[:,t:t+16] for t in starts])
    series = st.mj.model({k:window(z[k]) for k in st.COLS},.5)
    prof = st.profiles(series)
    fail = (~window(z['passed'])).any(1)
    full,lag = prof['full'],prof['lag']
    g = st.summarize(full,observed['full'])
    joint = np.column_stack([paths.ext.between(full,observed['full'])[:,[0,1,6]],
                             paths.ext.between(lag,observed['lag'])[:,3]])
    def earlier(w):
        return window(w)[:,1:-1]
    stock = centered(earlier(S)/window(S)[:,:-2]-1.)
    growth = window(q)[:,2:]/earlier(q)-1.
    miss = (window(q)[:,2:]-earlier(u))/earlier(q)
    inventory = -lam*earlier(z['expected_stock'])/earlier(q)
    discount = -earlier(z['discount_term'])/earlier(q)
    predictable = earlier(z['expected_miss'])/earlier(q)
    error = predictable-inventory-discount
    parts = np.stack([growth-miss,miss-predictable,inventory,discount,error],axis=2)
    den = np.linalg.norm(stock,axis=1)*np.linalg.norm(centered(growth),axis=1)
    require(den.min()>1.e-14,'Degenerate plan or stock')
    scores = np.einsum('nt,ntj->nj',stock,parts)/den[:,None]
    np.testing.assert_allclose(scores.sum(1),(stock*growth).sum(1)/den,atol=1.e-12,rtol=0.)
    total = scores[:,1:].sum(1)
    g.update(count=len(fail),bad=int(fail.sum()),criteria=int(joint.all(1).sum()),
             criteria_with_bad=int((joint.all(1)&fail).sum()),lag_qi=float(np.median(lag[:,3])),
             miss_mean=float(total.mean()),miss_median=float(np.median(total)),
             miss_decomposition=scores.mean(0).tolist(),raw_score_gap=float(abs(scores[:,-1]).max()),
             miss_sd=float(total.std()),expected_error=float(abs(error).max()))
    return g,np.column_stack([full,lag[:,3],total,*scores.T,fail])


def provenance(base,old,root,rec):
    s,label = rec['s'],rec['label']
    if label=='separate':
        policy,folder = paths.jp.sp.paths(base,old,s,6)
    else:
        policy,folder = paths.jp.outputs(root,s,label)
    if rec['rule']=='ratio':
        folder = ratio.rp.location(root,s,label)
    record = read(folder/'metadata.json')
    require(record['sample']==rec['training'] and record['policy']==rec['policy']==digest(policy) and
            digest(folder/'rule.npz')==record['correction']==rec['correction'],'Rule input mismatch')
    rec['metadata'] = digest(folder/'metadata.json',True)
    if rec['rule']=='ratio':
        check_hashes(record,ratio.rp.FILES)
        require(len(record['ratio'])==64 and record['s']==s and record['label']==label,
                'Ratio representation')
        rec['ratio'] = record['ratio']
    if (folder/'training.npz').is_file():
        require(digest(folder/'training.npz')==record['sample'],'Training archive')


def compare(base,old,root,config,dest,registered=FILES):
    private_directory(dest)
    obs = st.profiles(st.mj.observations(base,base/'夜间推进_20261223')[0][:,:15])
    blocks,reports,failed = [],[],[]
    unique = set()
    for rule,s,label,design in config:
        key = (rule,s,label,design)
        require(key not in unique,'Duplicate design')
        unique.add(key)
        r,z,bad = unpack(root,s,label,design,rule)
        provenance(base,old,root,r)
        g,m = summaries(z,r,obs)
        reports.append(dict(**r,market=g))
        failed.extend(bad)
        for i,row in enumerate(m):
            j,path = divmod(i,r['paths'])
            values = dict(zip(st.mj.METRICS+['lag_qi','miss',*PARTS,'flagged'],row.tolist(),strict=True))
            blocks.append(dict(rule=rule,s=s,label=label,design=design,
                               start=ratio.PLAN['starts'][design][j],path=path,**values))
    tables = {'changes.csv':blocks}
    if failed:
        tables['failures.csv'] = failed
    return finish(dest,dict(sha256_lf=fingerprints(registered),plan=PLAN,cases=reports,
                             observed={k:[v.min(0).tolist(),v.max(0).tolist()] for k,v in obs.items()}),
                  tables)


def validate(v,designs,files=FILES):
    check_hashes(v,files)
    require(v['plan']==PLAN and [(u['rule'],u['s'],u['label'],u['design']) for u in v['cases']]==designs,
            'Experimental design')
    for r in v['cases']:
        g = r['market']
        n,T,_ = ratio.DESIGNS[r['design']]
        require(r['points']==n*T and r['paths']==n and
                0<=r['complete']<=r['through60']<=n and 0<=r['failures']<=r['points'] and
                (r['failures']==0)==(r['first'] is None)==(r['complete']==n)==
                (r['peak']<=1.e-8 and r['settlement']<=1.e-12 and r['floor']>0.),'Numerical coverage')
        require(g['count']==len(ratio.PLAN['starts'][r['design']])*n and
                0<=g['criteria_with_bad']<=g['bad']<=g['count'] and
                g['criteria_with_bad']<=g['criteria']<=g['count'] and
                abs(sum(g['miss_decomposition'][1:])-g['miss_mean'])<1.e-12 and
                len(g['median'])==len(st.mj.METRICS),'Pair coverage')
        require(abs(r['link']-np.sqrt(r['k']*r['h'])*paths.ja.LABELS[r['label']])<1.e-13 and
                all(len(r[k])==64 for k in ('archive','correction','training','policy')),'Design parameters')
    return v


def groups(name):
    if name=='ratio':
        return [('ratio',4,'separate',k) for k in ['first','fresh','reference']]
    return [('ordinary',s,l,name) for s in paths.ja.FACTORS for l in ('separate','plus','minus')]


def certificate(name):
    return OUT.with_name(OUT.name.replace('comparison','comparison_'+name))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','old','root','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--group',required=True,choices=['first','long','ratio'])
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    study = groups(a.group)
    rep = validate(compare(a.base,a.old,a.root,study,a.out),study)
    if a.publish:
        write_json(certificate(a.group),rep)
    for u in rep['cases']:
        g = u['market']
        print(u['s'],u['label'],u['design'],u['peak'],u['failures'],g['criteria'],
              g['lag_qi'],g['miss_mean'],flush=True)
