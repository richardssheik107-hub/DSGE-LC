"""One-period reset of reported prior free-stock changes along frozen long histories."""
import argparse
from pathlib import Path

import numpy as np

from . import inherited_inventory as ii, ratio_joint as rj
from .record import (ROOT,VERIFY,digest,read,require,check_hashes,fingerprints,private_directory,
                     write_json,finish)

DOC = ROOT/'references/lc_evidence_inventory_reset_20261225.json'
OUT = VERIFY/'lc_evidence_inventory_reset_20261225.json'
PLAN = read(DOC)
FILES = list(dict.fromkeys([*ii.FILES,*rj.FILES,rj.OUT,DOC,Path(__file__).resolve()]))
pb,jc = ii.pb,rj.jc
FIELDS = ['q','spot','forward','inv','physical','planned','expectation','ds','basis','premium']
EPS = PLAN['limits']['classification']


def states(z,p,q):
    t = np.asarray(PLAN['times'])
    x = z['state'][:,t]
    np.testing.assert_allclose(x[...,18],z['inv'][:,t-1],rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(x[...,17],z['planned'][:,t-1],rtol=0.,atol=1.e-13)
    y = x.copy()
    y[...,18] = z['inv'][:,t-2]
    change = p*(y[...,18]-x[...,18])
    financed = y.copy()
    financed[...,12] -= change
    financed[...,13] += change
    arms = [y,financed]+[ii.move(x,q,p,PLAN['small'],0,v) for v in (-1,1)]
    require(min(u[...,18].min() for u in arms)>0,'Positive opening')
    return np.stack(arms)


def calculate(base,old,root,folder,s,label):
    v = rj.validate(read(rj.OUT))
    r = v['cases'][rj.CASES.index(('ratio',s,label,'long'))]
    path = pb.folder(folder,s,label)
    private_directory(path)
    rec,z,_ = jc.unpack(root,s,label,'long','ratio')
    m,f,info = pb.rp.load(base,old,root,s,label)
    require(r['archive']==rec['archive'] and r['correction']==info['correction'] and
            r['ratio']==info['ratio'] and np.array_equal(m.prob,np.full(16,1/16)),'Policy')
    p,q = float(m.c0.spot),float(m.c0.q)
    x = states(z,p,q)
    columns,rows = None,[]
    for i,a in enumerate(x):
        names,item = ii.evaluate(m,f,a.reshape(-1,16,27))
        if columns is None:
            columns = names
        require(columns==names,'Stable residuals')
        rows.append({k:b.reshape(32,10,*b.shape[2:]) for k,b in item.items()})
        print(s,label,i,int(ii.flags(item).sum()),float(item['peak'].max()),flush=True)
    data = {k:np.stack([u[k] for u in rows]) for k in rows[0]}
    require(all(np.isfinite(v).all() for v in data.values()),'Finite')
    dest = path/'responses.npz'
    with dest.open('xb') as file:
        np.savez_compressed(file,state=x,columns=columns,**data)
    write_json(path/'audit.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,archive=r['archive'],
                                      s=s,label=label,p=p,q=q,data=digest(dest)))


def decompose(stock,actual,lagged,reset):
    y = np.log(actual/lagged)
    other = np.log(reset/lagged)
    carry = np.log(actual/reset)
    np.testing.assert_allclose(y,other+carry,atol=1.e-13,rtol=0.)
    x = stock-stock.mean()
    den = x.std()*y.std((0,1))
    require(den.min()>1.e-14,'Nondegenerate')
    cols = np.stack([(x[...,None]*v).mean((0,1))/den for v in [y,other,carry]])
    np.testing.assert_allclose(cols[0],cols[1]+cols[2],atol=1.e-12,rtol=0.)
    return cols.tolist()


def summarize(z,data,q):
    t = np.array(PLAN['times'])
    prior = np.stack([z[k][:,t-1] for k in FIELDS[:3]],axis=-1)
    real = np.stack([z[k][:,t] for k in FIELDS[:3]],axis=-1)
    alt = np.stack([data[k] for k in FIELDS[:3]],axis=-1)
    diff = z['inv'][:,t-1]-z['inv'][:,t-2]
    flags = ii.flags(data)
    ok = z['passed'][:,t]&z['passed'][:,t-1]&z['passed'][:,t-2]
    report = []
    for i,name in enumerate(PLAN['arms'][:2]):
        scores = []
        for w in [0.,.5]:
            S = (1.-w)*z['inv']+w*z['physical']
            scores.append(decompose(np.log(S[:,t-1]/S[:,t-2]),real,prior,alt[i]))
        dq = real[...,0]-alt[i,...,0]
        active = (abs(diff)>EPS)&(abs(dq)>EPS)
        report.append(dict(arm=name,scores=scores,opposite=int(((dq*diff<0)&active).sum()),
                           same=int(((dq*diff>0)&active).sum()),flat=int((~active).sum()),
                           flagged=int((flags[i]|~ok).sum())))
    slopes = np.stack([(data[k][3]-data[k][2])/(2.*PLAN['small']*q) for k in FIELDS],axis=-1)
    np.testing.assert_allclose(slopes[...,0]+.99,slopes[...,4]+slopes[...,7],atol=1.e-9,rtol=0.)
    return dict(reset=report,baseline=int((~ok).sum()),local_flags=int((flags[2]|flags[3]|~ok).sum()),
                mean=slopes.mean((0,1)).tolist(),low=slopes.min((0,1)).tolist(),
                high=slopes.max((0,1)).tolist(),negative=(slopes< -EPS).sum((0,1)).tolist(),
                positive=(slopes>EPS).sum((0,1)).tolist(),
                max_movement=float(abs(diff).max()/q),mean_movement=float(abs(diff).mean()/q))


def inspect(root,folder,r):
    s,l = r['s'],r['label']
    path = pb.folder(folder,s,l)
    meta = read(path/'audit.json')
    check_hashes(meta,FILES)
    rec,z,_ = jc.unpack(root,s,l,'long','ratio')
    file = path/'responses.npz'
    require(meta['archive']==rec['archive']==r['archive'] and meta['plan']==PLAN and
            (s,l)==(meta['s'],meta['label']) and meta['data']==digest(file),'Source')
    with np.load(file,allow_pickle=False) as a:
        np.testing.assert_array_equal(states(z,meta['p'],meta['q']),a['state'])
        data = {k:a[k] for k in FIELDS+['peak','floor','settlement']}
        np.testing.assert_array_equal(abs(a['raw']).max(-1),data['peak'])
        bad = ii.flags(data)
        require(bad.shape==(4,32,10),'All histories')
        issues = []
        if bad.any():
            raw = a['raw']
            for i,j,k in np.argwhere(bad):
                issues.append(dict(s=s,label=l,arm=PLAN['arms'][i],path=int(j),t=PLAN['times'][k],
                                   binding=str(a['columns'][abs(raw[i,j,k]).argmax()]),
                                   peak=data['peak'][i,j,k],cash=data['settlement'][i,j,k],
                                   floor=data['floor'][i,j,k]))
    return dict(audit=meta,failed=bad.sum((1,2)).tolist(),peak=data['peak'].max((1,2)).tolist(),
                cash=data['settlement'].max((1,2)).tolist(),floor=data['floor'].min((1,2)).tolist(),
                summary=summarize(z,data,meta['q'])),issues


def validate(v):
    check_hashes(v,FILES)
    orig = rj.validate(read(rj.OUT))['cases'][6:]
    require(v['plan']==PLAN and v['columns']==FIELDS and len(v['cases'])==6,'Design')
    for u,r in zip(v['cases'],orig,strict=True):
        meta = u['audit']
        check_hashes(meta,FILES)
        require(meta['archive']==r['archive'] and (meta['s'],meta['label'])==(r['s'],r['label']),
                'Long panel')
        x = u['summary']
        require(len(u['failed'])==4 and all(0<=i<=320 for i in u['failed']) and
                max(u['failed'][2:])<=x['local_flags']<=320,'Coverage')
        for i,g in enumerate(x['reset']):
            require(g['opposite']+g['same']+g['flat']==320 and g['arm']==PLAN['arms'][i] and
                    u['failed'][i]<=g['flagged']<=320,'Pair census')
            for total,net,stock in g['scores']:
                np.testing.assert_allclose(total,np.add(net,stock),rtol=0.,atol=1.e-12)
    return v


def run(root,folder,out):
    private_directory(out)
    v = rj.validate(read(rj.OUT))
    cases,bad = [],[]
    for r in v['cases'][6:]:
        result,issues = inspect(root,folder,r)
        cases.append(result)
        bad += issues
        print(r['s'],r['label'],result['failed'],result['summary']['mean'][:3])
    record = dict(plan=PLAN,columns=FIELDS,sha256_lf=fingerprints(FILES),cases=cases)
    return finish(out,validate(record),{'issues.csv':bad} if bad else {})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','old','root','folder','out'):
        p.add_argument('--'+name,type=Path,required=name in ('root','folder'))
    p.add_argument('--s',type=int)
    p.add_argument('--label')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.s is not None:
        calculate(a.base,a.old,a.root,a.folder,a.s,a.label)
    else:
        v = run(a.root,a.folder,a.out)
        if a.publish:
            write_json(OUT,v)
