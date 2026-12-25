"""Admissible repricing ranges on the full first layer of the frozen policy."""
import argparse
from pathlib import Path
import numpy as np

from . import live_branches as b,live_curve as market,emp_paired as paired
from .record import (VERIFY,fingerprints,finish,private_directory,read,require,rows,
                     check_hashes,write_json,digest)

OUT = VERIFY/'lc_evidence_live_bounds_20261225.json'
FILES = list(dict.fromkeys([*b.FILES,*market.FILES,market.OUT,Path(__file__).resolve()]))
METHODS = ['all','priced','I','D','F']
NAMES = ['slope','fixed','rolling']


def bounds(p,f,price,tol):
    """Extrema of E_w f on a simplex intersected with |E_w p-price|<=tol.

    Each extreme point is an allowed original atom or an edge intersection
    on either plane. Equal p pairs need no divisions or interpolations.
    """
    require(p.shape==f.shape==price.shape+(p.shape[-1],) and tol>=0,'Bounds dimensions')
    mask = abs(p-price[...,None])<=tol
    low = np.min(np.where(mask,f,np.inf),axis=-1)
    high = np.max(np.where(mask,f,-np.inf),axis=-1)
    i,j = np.triu_indices(p.shape[-1],1)
    x,y = p[...,i],p[...,j]
    for v in [-tol,tol]:
        target = (price+v)[...,None]
        allowed = (np.minimum(x,y)<=target)&(np.maximum(x,y)>=target)&(x!=y)
        a = np.divide(target-x,y-x,out=np.zeros_like(x,dtype=float),where=allowed)
        both = (1-a)*f[...,i]+a*f[...,j]
        low = np.minimum(low,np.min(np.where(allowed,both,np.inf),axis=-1))
        high = np.maximum(high,np.max(np.where(allowed,both,-np.inf),axis=-1))
    return low,high


def envelope(p,f,c,g,price):
    require(min(p.min(),f.min(),c.min(),price.min())>0 and c.shape==p.shape+(4,),'Positive pricing inputs')
    # beta, equiprobability and current marginal utility cancel in each normalized kernel.
    w = c[...,1:]**(-g[1:])
    w /= w.sum(-2,keepdims=True)
    repriced = (p[...,None]*w).sum(-2)
    shadow = (f[...,None]*w).sum(-2)
    low,high = bounds(p,f,price,b.TOL['raw'])
    least,most = f.min(-1),f.max(-1)
    feasible = low<=high
    require(np.all(least[feasible]<=low[feasible]+1e-13) and
            np.all(most[feasible]>=high[feasible]-1e-13),'Nested prices')
    a = np.concatenate([np.stack((least,low),-1),shadow],axis=-1)
    d = np.concatenate([np.stack((most,high),-1),shadow],axis=-1)
    invalid = ~feasible
    a[...,1][invalid] = d[...,1][invalid] = np.nan
    slope = np.stack([a,d],-1)/price[...,None,None]
    fixed = np.stack([least[...,None]/d,most[...,None]/a],-1)
    rolling = np.broadcast_to(slope[...,0:1,:],slope.shape)
    r = np.log(np.stack([slope,fixed,rolling],-2))
    e = abs(repriced-price[...,None])
    miss = np.maximum(shadow-d[...,1:2],a[...,1:2]-shadow)
    require(np.all(miss[(e<=b.TOL['raw'])&feasible[...,None]]<=1e-12),'SDF within priced hull')
    return r,e,np.ptp(shadow,axis=-1),invalid


def replay(path,meta,z,t):
    row = b.verified(path,t,meta)
    with np.load(path/f't{t}.npz',allow_pickle=False) as file:
        r = dict(file)
    require(r['raw'].shape==(12,16,16,560) and r['parent_raw'].shape==(12,16,560),'Dimensions')
    ok = (r['peak']<=b.TOL['raw'])&(r['floor']>0)&(r['settlement']<=b.TOL['settlement'])
    np.testing.assert_array_equal(r['peak'],abs(r['raw']).max(-1))
    np.testing.assert_array_equal(r['passed'],ok)
    require(row['bad']==(~ok).sum() and row['floor']==r['floor'].min() and
            row['settlement']==r['settlement'].max() and row['peak']==r['peak'].max() and
            row['replay']<=b.TOL['match'],'Child audit')
    count = min(12,z['state'].shape[1]-1-t)
    index = np.arange(count)[:,None],np.arange(16)[None,:],z['sign'][:,t+1:t+count+1].T.astype(int)
    for key in ['state','spot','forward','consumption','inv','physical','q','passed']:
        np.testing.assert_allclose(r[key][index],z[key][:,t+1:t+count+1].swapaxes(0,1),
                                   atol=b.TOL['match'],rtol=0)
    p = z['forward'][:,t:t+12].T
    result = envelope(r['spot'],r['forward'],r['consumption'],r['gamma'],p)
    return row,r,result


def extent(values):
    out = np.stack([np.min(values[...,0],axis=0),np.max(values[...,1],axis=0)],-1)
    return {m:{k:[float(x) if np.isfinite(x) else None for x in pair]
               for k,pair in zip(NAMES,array,strict=True)} for m,array in zip(METHODS,out,strict=True)}


def relations(z,values):
    temp,rows_out = {},[]
    for length in paired.VIEWS.values():
        for i in range(16):
            for start in paired.TEST['starts']:
                ix = i,slice(start,start+length)
                p,q,f = [np.log(z[k][ix]) for k in ('spot','q','forward')]
                controls = np.column_stack((np.diff(p),np.diff(q)))
                for l in [0,.5,1]:
                    stock = (1-l)*z['inv'][ix]+l*z['physical'][ix]
                    for j,m in enumerate(METHODS[2:],2):
                        slope = values[i,start:start+length,j,0,0]
                        basis = f-p
                        v = np.stack([np.diff(np.log(stock)),basis[1:],slope[1:],
                                      (basis-slope)[1:]],axis=1)
                        a = market.covariances(v,controls)[:3]
                        rows_out.append(dict(n=length,i=i,start=start,load=l,agent=m,b=a[0],s=a[1],k=a[2]))
                        temp.setdefault((length,l,m),[]).append(a)
    summary = [dict(n=n,load=l,agent=m,count=len(arr),median=np.median(arr,0).tolist(),
                    opposite=int(np.sum((np.array(arr)[:,0]<0)&(np.array(arr)[:,1]>0))))
               for (n,l,m),arr in temp.items()]
    return rows_out,summary


def collect(run,folder,case):
    rec,z = b.history(run,case)
    meta = b.provenance(rec,case)
    blocks = []
    elements = []
    errs,spans,full = [],[],[]
    failed = []
    invalid = 0
    for start in range(0,z['state'].shape[1],12):
        row,r,(v,e,g,bad) = replay(folder/case,meta,z,start)
        invalid += int(bad.sum())
        blocks.append({k:x for k,x in row.items() if k!='input'})
        elements.append(v)
        errs.append(e)
        spans.append(g)
        for t,i,j in np.argwhere(~r['passed']):
            failed.append(dict(case=case,block=start,t=int(start+t),i=int(i),j=int(j)))
        for t,i in np.ndindex(12,16):
            detail = dict(case=case,t=start+t,i=i,invalid=bad[t,i],passed=bool(r['passed'][t,i].all()))
            for j,method in enumerate(METHODS):
                for k,key in enumerate(NAMES):
                    detail[f'{method}_{key}_lo'],detail[f'{method}_{key}_hi'] = v[t,i,j,k]
            full.append(detail)
    values = np.concatenate(elements).swapaxes(0,1)
    e = np.concatenate(errs)
    arr = values.reshape(-1,len(METHODS),len(NAMES),2)
    windows,brief = relations(z,values)
    info = dict(case=case,policy=meta['policy'],projection=meta['projection'],archive=meta['archive'],
                parents=len(arr),failed_parent=int((~z['passed'].astype(bool)).sum()),
                peak_parent=float(z['peak'].max()),children=16*len(arr),leaves=256*len(arr),
                peak=max(i['peak'] for i in blocks),minimum=min(i['floor'] for i in blocks),
                replay=max(i['replay'] for i in blocks),settlement=max(i['settlement'] for i in blocks),
                failed=len(failed),empty=invalid,kernel_error=e.max((0,1)).tolist(),
                unpaid=int((e>b.TOL['raw']).sum()),spread=float(np.max(spans)),
                ranges=extent(arr),relation=brief)
    return info,arr,blocks,full,failed,[dict(x,case=case) for x in windows]


def compare(values,rng):
    lo,hi = rng
    if lo is None or hi is None:
        return dict(below=None,above=None,gap=None)
    return dict(below=int((values<lo).sum()),above=int((values>hi).sum()),
                gap=float(max(0.,(float(np.ptp(values))-(hi-lo))/2)))


def compare_quotes(directory,ranges):
    pub = market.validate(read(market.OUT))
    tape = rows(directory/'matched.csv',pub['local_sha256']['matched.csv'])
    detail = []
    for rank in range(1,11):
        for quote in ('close','settle'):
            data = [x for x in tape if int(x['rank'])==rank and x['quote']==quote]
            require(len(data)==30 and all(x['real'] for x in data[:25]) and
                    all(not x['real'] for x in data[25:]),'Contract sequence')
            for n,adjust in [(21,True),(25,True),(21,False),(25,False),(30,False)]:
                a = np.array([[float(x['slope']),float(x['real' if adjust else 'fixed'])] for x in data[:n]])
                for k,y in zip(NAMES,[a[:,0],a[:,1],a.sum(1)],strict=True):
                    for method in METHODS:
                        detail.append(dict(rank=rank,quote=quote,n=n,real=adjust,key=k,method=method,
                                      **compare(y,ranges[method][k])))
    return detail


def run_all(run,folder,quotes,dest):
    private_directory(dest)
    entries,paths,issues,samples,stats = [],[],[],[],[]
    for case in b.PLAN['versions']:
        rec,vals,blocks,detail,failed,windows = collect(run,folder,case)
        entries.append(rec)
        stats.append(vals)
        paths.extend(detail)
        issues.extend(failed)
        samples.extend(windows)
        write_json(dest/(case+'.json'),blocks)
        print(case,rec['parents'],rec['failed'],rec['unpaid'],flush=True)
    combined = extent(np.concatenate(stats))
    tests = compare_quotes(quotes,combined)
    summary = []
    for k in NAMES:
        for n,adjust in [(21,True),(25,True),(30,False)]:
            group = [x for x in tests if x['method']=='all' and x['key']==k and x['n']==n and x['real']==adjust]
            gap = [x['gap'] for x in group]
            bad = [x['above']+x['below'] for x in group]
            summary.append(dict(key=k,n=n,real=adjust,minimum=min(bad),maximum=max(bad),
                                gap=[min(gap),max(gap)]))
    info = dict(sha256_lf=fingerprints(FILES),plan=b.PLAN,cases=entries,combined=combined,
                ranks=summary,tenth=[x for x in tests if x['rank']==10 and x['method'] in ('all','priced')],
                failures=len(issues),estimation=False)
    tables = {'paths.csv':paths,'comparisons.csv':tests,'windows.csv':samples}
    if issues:
        tables['failures.csv'] = issues
    return finish(dest,info,tables)


def validate(r):
    check_hashes(r,FILES)
    require(r['plan']==b.PLAN and not r['estimation'] and len(r['tenth'])==60 and
            len(r['ranks'])==9 and r['failures']==sum(i['failed'] for i in r['cases']),'Configuration')
    require([x['case'] for x in r['cases']]==list(b.PLAN['versions']),'History inventory')
    for x in r['cases']:
        n,t,_ = b.PLAN['versions'][x['case']]
        require(x['parents']==n*t and x['children']==n*t*16 and x['leaves']==n*t*256,'Counts')
        require(x['replay']<=b.TOL['match'] and 0<=x['failed']<=x['children'],'Replay')
        for k in NAMES:
            for m in METHODS:
                lo,hi = r['combined'][m][k]
                if lo is None:
                    require(m=='priced' and sum(i['empty'] for i in r['cases'])>0,'Empty hull')
                else:
                    a,d = x['ranges'][m][k]
                    require(lo<=a<=d<=hi and lo==min(y['ranges'][m][k][0] for y in r['cases'])
                            and hi==max(y['ranges'][m][k][1] for y in r['cases']),'Nested sets')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['run','folder','quotes','dest']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    result = validate(run_all(args.run,args.folder,args.quotes,args.dest))
    if args.public:
        write_json(OUT,result)
