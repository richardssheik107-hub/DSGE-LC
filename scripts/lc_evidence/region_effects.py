"""Paired mechanism experiments. Each suffix, not each of its 16 arms, is one MC unit."""
import argparse
from collections import defaultdict
from itertools import combinations,islice
from pathlib import Path

import numpy as np

from . import region_states as st
from .record import (VERIFY,check_hashes,digest,finish,fingerprints,private_directory,read,require)

au=st.au
rp=au.rp
M=rp.PLAN['mechanism']
H=st.PLAN
FIELDS=rp.VALUES
LABELS=tuple(M['responses'])
TERMS=[q for n in range(5) for q in combinations(range(4),n)]
NAMES=['+'.join(LABELS[j] for j in item) or 'base' for item in TERMS]
FILES=[*st.FILES,au.OUT,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_region_effects_20261219.json'
HOUT=VERIFY/'lc_evidence_region_states_20261219.json'
INDEX={key:i for i,key in enumerate(FIELDS)}
SHOWN=('P','F','Q','I','C','J_choice','K_e','premium','basis','expected_spot','flexible',
       'H_I','H_D','H_F','omega','m','pJ','required','variance','committed')


class Batch:
    """Merge centered second moments, retaining resolution even for tiny responses."""
    def __init__(self):
        self.n=0
        self.mu=None
        self.s=None

    def push(self,a):
        u=np.mean(a,axis=0)
        s=np.sum((a-u)**2,axis=0)
        if not self.n:
            self.mu=u
            self.s=s
        else:
            shift=u-self.mu
            self.s+=s+shift**2*(self.n*len(a)/(self.n+len(a)))
            self.mu+=shift*(len(a)/(self.n+len(a)))
        self.n+=len(a)

    def se(self):
        require(self.n>1,'Independent suffix count')
        return np.sqrt(self.s/(self.n*(self.n-1)))


def walsh(signs):
    require(signs.shape==(16,4) and np.all(abs(signs)==1),'Two-point distribution')
    w=np.column_stack([np.prod(signs[:,item],axis=1) for item in TERMS])
    require(np.array_equal(w.T@w,16*np.eye(16)),'Incomplete basis')
    return w


def transform(y,w):
    g,arms,t,k=y.shape
    require(arms==16 and np.isfinite(y).all(),'Complete simulated paths')
    u=y.mean(axis=1,keepdims=True)
    residual=(y-u).reshape(g,arms,-1)
    v=(w.T@residual/16).reshape(g,arms,t,k)
    v[:,0]=u[:,0]
    reconstructed=(w@v.reshape(g,arms,-1)).reshape(y.shape)
    var=np.mean((y-u)**2,axis=1)
    error=float(np.max(abs(y-reconstructed)))
    parseval=float(np.max(abs(np.sum(v[:,1:]**2,axis=1)-var)))
    require(error<2e-13 and parseval<2e-14,'Orthogonal reconstruction')
    gap=0.
    for j in range(4):
        plus=y[:,w[:,j+1]>0].mean(axis=1)
        minus=y[:,w[:,j+1]<0].mean(axis=1)
        gap=max(gap,float(np.max(abs(v[:,j+1]-(plus-minus)/2))))
    require(gap<2e-14,'Conditional mean')
    return v,dict(reconstruction=error,variance_sum=parseval,conditional=gap)


def links(v,m):
    def s(k):
        return v[:,1:,:,INDEX[k]]
    r=m.p.ramp_weights
    decay=1-m.p.depreciation
    j=s('J_choice')
    u=np.zeros_like(j)
    for h in range(m.p.construction_lag,u.shape[-1]):
        age=h-m.p.construction_lag
        weights=[r[i] if i<len(r) else 1. for i in range(age+1)]
        u[:,:,h]=j[:,:,age::-1]@(decay**np.arange(age+1)*weights)
    gap=max(float(np.max(abs(s('committed')[:,:,1:]-s('C')[:,:,:-1]))),
            float(np.max(abs(s('committed')[:,:,0]))),float(np.max(abs(u-s('K_e')))),
            float(np.max(abs(s('F')+s('premium')-s('expected_spot')))),
            float(np.max(abs(s('P')+s('basis')-s('F')))))
    require(gap<2e-13,'Timing or pricing identity')
    return gap


def read_history(folder,index,k,g,seed,seq):
    # State runs use a separate worker module, with its own immutable source digest.
    tag=f'{k}_{g:04d}'
    loc=folder/tag
    rec=read(loc/'audit.json')
    spec=dict(tag=tag,kind=k,group=g,seed=seed,weights=index['weights'],code=digest(Path(st.__file__)))
    require(rec==index['parts'][tag] and rec['spec']==spec and
            rec['history']==digest(loc/'history.npz') and rec['bad']==digest(loc/'failures.json'),
            'History file signature '+tag)
    with np.load(loc/'history.npz',allow_pickle=False) as f:
        a=f['data']
        worst=f['worst']
        require(np.array_equal(f['seq'],seq) and tuple(f['fields'])==rp.FIELDS
                and f['archive'].size==0 and len(worst)==len(a),'History shape')
    failures=read(loc/'failures.json')
    require(rec['stats']==rp.describe(a) and rec['planned']==len(a)==seq.size and
            rec['paths']==len(seq) and len(failures)==rec['stats']['failed'],'History record')
    return a,worst,failures


def score(m,folder,index,k,g,seed,seq,origin):
    tag=f'{k}_{g:04d}'
    a,d,f=(au.read_part(folder,index,k,g,seed,seq,[]) if origin is None else
           read_history(folder,index,k,g,seed,seq))
    require(not au.table(a)['domain'].any(),'Incomplete path retained in private archive')
    err=au.timeline(m,a,seq,origin)
    algebra,pgap=au.checks(m,a)
    r=au.score(a,np.arange(len(a)),d,tag)
    cases=[]
    for i,entry in zip(np.flatnonzero(au.table(a)['accepted']==0),f,strict=True):
        require(len(entry['errors'])==431 and entry['h']==int(a[i,1]),'Failure record')
        cases.append(au.scalar(m,a,i,tag,'failure'))
    y=a[:,[rp.FIELDS.index(k) for k in FIELDS]].reshape(len(seq)//16,16,seq.shape[1],len(FIELDS))
    v,checks=transform(y,walsh(m.eps))
    checks.update(links=err,algebra=algebra,premium_cov_gap=pgap,filter=links(v,m))
    return v,dict(job=tag,**r),checks,cases


def comparison(v):
    # Joint moves integrate the remaining two contemporaneous signs.
    return np.stack([v[:,1]+v[:,2]+v[:,5],v[:,1]-v[:,2]-v[:,5],v[:,5]],axis=1)


def result_lines(moment,labels,group,grid=None,fields=None):
    se=moment.se()
    n=moment.n
    terms,horizon,width=moment.mu.shape
    require(terms==len(TERMS) and width==len(FIELDS),'Axes must be term, month, variable')
    months=range(horizon) if grid is None else tuple(grid)
    require(len(set(months))==len(months) and all(0<=h<horizon for h in months),'Calendar')
    for j,l in enumerate(labels):
        for h in months:
            for k in fields or FIELDS:
                f=INDEX[k]
                response=moment.mu[j+1,h,f]
                avg=moment.mu[0,h,f]
                err=se[j+1,h,f]
                yield dict(origin=group,shock=l,n=n,h=h,variable=k,base=avg,plus=avg+response,
                           minus=avg-response,response=response,se=err,lo_mc=response-1.96*err,
                           hi_mc=response+1.96*err)


def factorial_lines(means):
    x=means.mu
    se=means.se()
    energy=means.s[1:]/means.n+x[1:]**2
    total=energy.sum(axis=0)
    for j,key in enumerate(NAMES[1:]):
        for h in range(x.shape[1]):
            for name,f in INDEX.items():
                den=total[h,f]
                yield dict(term=key,order=len(TERMS[j+1]),h=h,variable=name,
                    coefficient=x[j+1,h,f],se=se[j+1,h,f],mean_squared=energy[j,h,f],
                    initial_variance=den,share=energy[j,h,f]/den if den>0 else None)


def diagnostic_lines(s,labels,grid,fields):
    for key,x in s.items():
        se=x.se()
        for j,name in enumerate(labels):
            for h in grid:
                for var in fields:
                    f=INDEX[var]
                    yield dict(comparison=key,shock=name,n=x.n,h=h,variable=var,
                               value=x.mu[j,h,f],se=se[j,h,f])


def aggregate(m,folder,index,scores,checks,fail):
    info=au.summaries(scores)
    total=au.totals(info)
    probes=[]
    for key,r in info.items():
        tag,i=r['at'][:2]
        with np.load(folder/tag/'history.npz',allow_pickle=False) as f:
            probes.append(au.scalar(m,f['data'],i,tag,key))
    peak={k:max(x[k] for x in checks) for k in checks[0]}
    require(max(v for k,v in peak.items() if k!='premium_cov_gap')<1e-12 and
            len(fail)==total['failed'],'Algebra')
    return dict(totals=total,groups=info,passed=total['failed']==0,errors=peak,
        weights=index['weights'],start=index['t0'],end=index['t1'],index=digest(folder/'index.json'),
        decimal_max=max(r['decimal_gap'] for r in probes+fail)),probes+fail


def initial_summary(avg):
    selected=[]
    for r in result_lines(avg,LABELS,'anchor',[0,1,2,3,5,11,23,35,47,59,68],SHOWN):
        if r['h']==0 or (r['h'] in (3,11,35,68) and r['variable'] in
                         ('P','F','Q','K_e','J_choice','C','premium')):
            selected.append({k:r[k] for k in ['shock','h','variable','response','se']})
    return selected


def monitor(groups):
    out=[]
    for j in range(4):
        for k in ('P','F','Q','J_choice','K_e','C','premium'):
            f=INDEX[k]
            v=groups[-1].mu[j+1,:,f]
            h=int(np.argmax(abs(v)))
            peak=abs(v[h])
            values=[]
            for g in groups:
                delta=np.max(abs(g.mu[j+1,:,f]-v))
                values.append(dict(n=g.n,absolute=float(delta),relative=float(delta/peak) if peak>0 else None))
            out.append(dict(shock=LABELS[j],variable=k,peak_h=h,peak=v[h],end=v[-1],
                            max_se=float(max(groups[-1].se()[j+1,:,f])),progress=values))
    return out


def anchor(base,root,out):
    import copy
    sig=fingerprints(FILES)
    prior=au.validate(read(au.OUT))
    m,info,index=au.header(base,root,rp.FB)
    require(index['weights']==prior['policy'] and len(index['parts'])==256,'Uniform policy')
    folder=root/rp.FB
    avg=Batch()
    combos=Batch()
    forecast=Batch()
    scores=defaultdict(list)
    checks,fail,grids=[],[],[]
    for k,g,seed,seq in rp.paired():
        v,r,errs,bad=score(m,folder,index,k,g,seed,seq,None)
        avg.push(v)
        combos.push(comparison(v))
        # A tower-property check across suffixes. Realizations and expectations remain separate.
        forecast.push(v[:,1:5,1:,INDEX['P']]-v[:,1:5,:-1,INDEX['expected_spot']])
        if avg.n in M['groups']:
            grids.append(copy.deepcopy(avg))
        scores[k].append(r)
        checks.append(errs)
        fail.extend(bad)
    require(avg.mu.shape[1]==rp.T,'Main horizon')
    report,probe=aggregate(m,folder,index,scores,checks,fail)
    combo=list(diagnostic_lines({'impact':combos},['omega+m','omega-m','interaction'],
                                  range(rp.T),FIELDS))
    gap=forecast.se()
    extra=[dict(shock=LABELS[j],h=h,value=v,se=gap[j,h])
           for j in range(4) for h,v in enumerate(forecast.mu[j])]
    report.update(n=avg.n,design=M,prior=prior['accepted'],initial=initial_summary(avg),
                  counts=[n.n for n in grids],changes=monitor(grids),
                  joint=[r for r in combo if r['variable'] in ['P','Q','C','J_choice'] and r['h']==0],
                  max_tower_error=float(np.max(abs(forecast.mu))),max_tower_se=float(gap.max()))
    rec=dict(summary=report,sha256_lf=sig)
    validate(rec)
    return finish(private_directory(out),rec,{
        'response.csv':result_lines(avg,LABELS,'anchor'),'factorial.csv':factorial_lines(avg),
        'batches.csv':(r for x in grids for r in result_lines(x,LABELS,'anchor',M['selected_h'])),
        'combination.csv':combo,'expectations.csv':extra,'blocks.csv':scores['impact'],'scalar.csv':probe})

def histories(base,root,out):
    sig=fingerprints(FILES)
    prior=validate(read(OUT))
    m,info,idx=au.header(base,root,rp.HB)
    _,_,matched=au.header(base,root,rp.FB)
    folder=root/st.DEST
    index=read(folder/'index.json')
    check_hashes(index,st.FILES)
    require(index['prefixes']==st.prefixes(m,root,idx) and index['weights']==prior['weights'] and
            prior['index']==digest(root/rp.FB/'index.json') and len(index['parts'])==80 and
            H==index['plan'],'Identical prefixes and controls')
    anchor=Batch()
    groups={f'state{i}':Batch() for i in range(4)}
    diagnostics={k:Batch() for k in [*groups,'prior_demand','prior_cost','prior_interaction']}
    scores=defaultdict(list)
    checks,fail=[],[]
    for k,g,seed,seq in islice(rp.paired(),H['blocks']):
        a,_,_=au.read_part(root/rp.FB,matched,k,g,seed,seq,[])
        y=a[:,[rp.FIELDS.index(j) for j in FIELDS]].reshape(len(seq)//16,16,rp.T,len(FIELDS))
        ref,_=transform(y[:,:,:H['H']],walsh(m.eps))
        anchor.push(ref)
        contrasts=[]
        for j,group in enumerate(groups):
            start=np.array(index['prefixes'][j]['state'])
            v,r,err,bad=score(m,folder,index,group,g,seed,seq[:,:H['H']],start)
            groups[group].push(v)
            delta=v[:,1:5]-ref[:,1:5]
            diagnostics[group].push(delta)
            contrasts.append(delta)
            scores[group].append(r)
            checks.append(err)
            fail.extend(bad)
        d,e,f,h=contrasts
        diagnostics['prior_demand'].push((f+h-d-e)*.5)
        diagnostics['prior_cost'].push((e+h-d-f)*.5)
        diagnostics['prior_interaction'].push(h-f-e+d)
    require(all(x.mu.shape[1]==H['H'] for x in [anchor,*groups.values()]),'History horizon')
    report,probes=aggregate(m,folder,index,scores,checks,fail)
    rows=list(diagnostic_lines(diagnostics,LABELS,range(H['H']),FIELDS))
    selected=[r for r in rows if r['comparison'].startswith('prior_') and r['h'] in (0,3,11)
              and r['variable'] in ('P','Q','J_choice','K_e','C','premium')]
    report.update(prior=bool(prior['passed'] and prior['prior']),design=H,n=anchor.n,
                  prefixes=[p['signs'] for p in index['prefixes']],changes=selected,
                  anchor_index=prior['index'])
    rec=dict(summary=report,sha256_lf=sig,main_hash=digest(OUT,True))
    validate(rec,True)
    return finish(private_directory(out),rec,{
        'response.csv':(r for key,x in {'anchor':anchor,**groups}.items() for r in result_lines(x,LABELS,key)),
        'differences.csv':rows,'blocks.csv':(r for key in scores for r in scores[key]),
        'prefixes.csv':index['prefixes'],'scalar.csv':probes})


def validate(rec,history=False):
    check_hashes(rec,FILES)
    z=rec['summary']
    v=au.validate(read(au.OUT))
    t=z['totals']
    require(t==au.totals(z['groups']) and z['weights']==v['policy'] and z['passed']==(t['failed']==0)
            and z['decimal_max']<2e-14 and t['n']==(430080 if history else 2260992),'Coverage')
    if z['passed']:
        require(t['peak']<=rp.PLAN['raw'] and t['settlement']<=rp.PLAN['settlement'] and
                t['min_slack']>0 and t['variance']>0 and t['inventory']==0,'Original conditions')
    if history:
        require(z['design']==H and z['prefixes']==H['states'] and z['n']==160 and
                rec['main_hash']==digest(OUT,True) and z['anchor_index']==read(OUT)['summary']['index'],
                'History controls')
    else:
        require(z['design']==M and z['counts']==M['groups'] and z['n']==2048 and
                z['prior']==v['accepted'],'Baseline')
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['base','root','out']:
        p.add_argument('--'+key,type=Path)
    p.add_argument('--history',action='store_true')
    x=p.parse_args()
    require(bool(x.base)==bool(x.root)==bool(x.out),'Use all directories')
    fn=histories if x.history else anchor
    report=fn(x.base,x.root,x.out) if x.base else read(HOUT if x.history else OUT)
    print(validate(report,x.history)['totals'])
