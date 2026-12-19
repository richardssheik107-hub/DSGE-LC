"""Same calendar contrasts for the full observed sample and the balanced B paths."""
import argparse
from pathlib import Path

import numpy as np

from . import early_check as market, transition_split as split
from .record import (HERE, VERIFY, check_hashes, close, digest, finish, fingerprints, months,
                     private_directory, read, require, write_json)

SPEC = HERE / 'calendar_split_scope.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*market.FILES,market.OUT,*split.FILES,split.OUT]))
OUT = VERIFY/'lc_evidence_calendar_split_20261220.json'
K = PLAN['cut']
DATES = months(PLAN['start'],PLAN['end'])
CUTS = tuple(range(K-PLAN['radius'],K+PLAN['radius']+1))


def gram(x):
    return np.einsum('...ti,...tj->...ij',x,x)


def corr(m):
    den = np.sqrt(m[...,0,0]*m[...,1,1])
    require(np.isfinite(m).all() and np.min(den)>0,'Both columns must vary')
    return m[...,0,1]/den


def contrast(x,labels):
    """Input is a panel of paired changes. Columns are real price and output."""
    labels = np.asarray(labels)
    require(x.shape[-2:]==(len(labels),2) and labels.ndim==1 and np.isfinite(x).all(),'Data')
    z = x-x.mean(axis=-2,keepdims=True)
    y = np.empty_like(z)
    check = np.zeros_like(gram(z))
    for key in np.unique(labels):
        mask = labels==key
        u = z[...,mask,:]
        n = int(mask.sum())
        require(n>=2,'No singleton months')
        y[...,mask,:] = u-u.mean(axis=-2,keepdims=True)
        i,j = np.triu_indices(n,1)
        check += gram(u[...,i,:]-u[...,j,:])/n
    total,within,between = gram(z),gram(y),gram(z-y)
    require(np.allclose(total,within+between,rtol=1e-12,atol=1e-15)
            and np.allclose(check,within,rtol=1e-12,atol=1e-15),'Month decomposition')
    norm = np.sqrt(total[...,0,0]*total[...,1,1])
    return dict(raw=corr(total),residual=corr(within),inside=within[...,0,1]/norm,
                across=between[...,0,1]/norm,p_share=within[...,0,0]/total[...,0,0],
                q_share=within[...,1,1]/total[...,1,1])


def window(logs,lo,hi):
    require(logs.shape[-2:]==(69,2) and 0<=lo<hi<=69,'Monthly columns')
    tags = np.asarray([int(v[-2:]) for v in DATES[lo+1:hi]])
    require(len(np.unique(tags))==12,'Calendar')
    return np.diff(logs[...,lo:hi,:],axis=-2),tags


def observed(logs):
    require(logs.shape==(69,2),'One historical path')
    main,omit = [],[]
    for k in CUTS:
        for label,lo,hi in [('early',0,k),('late',k,69)]:
            x,g = window(logs,lo,hi)
            data = {key:float(v) for key,v in contrast(x,g).items()}
            main.append(dict(cut=k,window=label,n=len(x),**data))
            if k==K:
                for m in range(1,13):
                    keep = g!=m
                    row = contrast(x[keep],g[keep])
                    omit.append(dict(window=label,omit=m,n=int(keep.sum()),
                                     raw=float(row['raw']),residual=float(row['residual'])))
    return dict(rows=main,omitted=omit)


def compare(logs,observations):
    require(logs.shape==(7,3072,69,2),'Unabridged B panel')
    result = []
    for k in CUTS:
        first,second = [contrast(*window(logs,i,j)) for i,j in [(0,k),(k,69)]]
        target = next(r['residual'] for r in observations if r['cut']==k and r['window']=='late')
        for arm in range(7):
            a,b = first['residual'][arm],second['residual'][arm]
            result.append(dict(cut=k,arm=arm,early=float(np.median(first['raw'][arm])),
                               late=float(np.median(second['raw'][arm])),
                               first=float(np.median(a)),second=float(np.median(b)),
                               positive=int((b>0).sum()),reached=int((b>=target).sum()),
                               largest=float(b.max()),minimum=float(b.min())))
    return result


def validate(rec):
    check_hashes(rec,FILES)
    ref = split.validate(read(split.OUT))
    prior = read(market.OUT)
    require(rec['signature']==ref['signature'] and rec['policy']==ref['policy'] and
            rec['stress_failed']==ref['stress_failed'] and rec['paths']==21504,'B panel')
    for mode in ('monthly','daily'):
        z = rec[mode]
        require([(r['cut'],r['window']) for r in z['rows']]==[(k,w) for k in CUTS for w in ('early','late')]
                and [(r['window'],r['omit']) for r in z['omitted']]==[(w,m) for w in ('early','late')
                  for m in range(1,13)],'Historical design')
        for r in z['rows']:
            k,w = r['cut'],r['window']
            n = k-1 if w=='early' else 68-k
            require(r['n']==n and 0<r['p_share']<=1+1e-12 and 0<r['q_share']<=1+1e-12,'Support')
            close(r['raw'],r['inside']+r['across'],1e-12)
            close(r['inside'],r['residual']*np.sqrt(r['p_share']*r['q_share']),1e-12)
            if k==K:
                close(r['raw'],prior['results'][mode]['route'][w]['same'],1e-11)
        for r in z['omitted']:
            lo,hi = (0,K) if r['window']=='early' else (K,69)
            require(r['n']==sum(int(v[-2:])!=r['omit'] for v in DATES[lo+1:hi]),'Omitted group')
        require(all(abs(v[t])<=1+1e-12 for v in z['rows']+z['omitted'] for t in ('raw','residual')),'Range')
    require([(v['cut'],v['arm']) for v in rec['results']]==[(k,i) for k in CUTS for i in range(7)],
            'Matched arms')
    for r in rec['results']:
        target = next(v['residual'] for v in rec['monthly']['rows']
                      if v['cut']==r['cut'] and v['window']=='late')
        require(-1<=r['minimum']<=r['second']<=r['largest']<=1 and abs(r['first'])<=1
                and 0<=r['positive']<=3072 and 0<=r['reached']<=3072
                and (r['largest']>=target)==(r['reached']>0)
                and (r['largest']>0)==(r['positive']>0),'Scale and counts')
        if r['cut']==K:
            for key in ('early','late'):
                close(r[key],ref['joint'][r['arm']][key],1e-12)
    return rec


def run(base,folder,out):
    sig = fingerprints(FILES)
    ref = split.validate(read(split.OUT))
    require(DATES==market.DATES and len(DATES)==69 and K==34 and len(CUTS)==13,'Base calendar')
    logs,_ = market.inputs(base)
    daily = logs.copy()
    daily[:,1] -= np.log(market.prior.DAYS)
    obs = observed(logs)
    src = folder/'index.json'
    require(digest(src)==ref['signature'] and all(x['random'] for x in read(split.suffix.OUT)['main']),
            'Entire random panel')
    idx = read(src)
    check_hashes(idx,split.path.FILES)
    x = split.histories(folder,idx)
    results = compare(np.log(x.reshape(7,3072,69,2)),obs['rows'])
    rec = validate(dict(sha256_lf=sig,signature=ref['signature'],policy=ref['policy'],paths=21504,
                        stress_failed=ref['stress_failed'],monthly=obs,daily=observed(daily),results=results))
    tables = {t+'.csv':[dict(mode=m,**v) for m in ('monthly','daily') for v in rec[m][t]]
              for t in ('rows','omitted')}
    return finish(private_directory(out),rec,dict(**tables,**{'simulations.csv':results}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','folder','out'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--publish',action='store_true')
    opts = vars(parser.parse_args())
    publish = opts.pop('publish')
    if any(opts.values()):
        require(all(opts.values()),'Full inputs required')
        rec = run(**opts)
        if publish:
            write_json(OUT,rec)
    else:
        require(not publish,'Full run required')
        rec = validate(read(OUT))
    print(rec['paths'],len(rec['results']),sum(r['reached'] for r in rec['results'] if r['cut']==K))
