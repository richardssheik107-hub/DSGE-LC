"""A common initial-history moment inequality and a finite-sample countercheck."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from . import lead_test_bounds as b, lead_test_clock as c, lead_test_paths as sim
from .record import (HERE,VERIFY,check_hashes,close,digest,finish,fingerprints,private_directory,
                     read,require,rows)

m=b.m
s=m.bank
SPEC=HERE/'lead_test_windows_scope.json'
PLAN=read(SPEC)
FILES=list(dict.fromkeys([*b.FILES,b.OUT,*sim.FILES,sim.OUT,*c.FILES,c.OUT,SPEC,Path(__file__).resolve()]))
OUT=VERIFY/'lc_evidence_lead_test_windows_20261219.json'


def distance(A,B,k):
    """Dual lower bound for matching both empirical covariance matrices.

    For each sign quadrant, a copositivity check certifies the optimal direction.
    The infinity norm is on the six distinct moments, standardized by each
    window's measured marginal standard deviations. k=(n1-1)/(n2-1).
    """
    d,e=np.sqrt(np.diag(A)),np.sqrt(np.diag(B))
    G=k*np.outer(d,d)+np.outer(e,e)
    D=k*A-B
    tests=[]
    den=np.array([G[0,0],2*G[0,1],G[1,1]])
    u,v,w=den
    for sign in (-1.,1.):
        num=np.array([D[0,0],2*sign*D[0,1],D[1,1]])
        a,f,g=num
        candidates=np.roots([a*v-f*u,2*(a*w-g*u),f*w-g*v])
        for x in candidates:
            if abs(x.imag)<1e-10 and x.real>0:
                tests.append((float(np.polyval(num,x.real)/np.polyval(den,x.real)),
                              float(x.real*sign),1.))
    tests.extend([(float(D[0,0]/u),1.,0.),(float(D[1,1]/w),0.,1.)])
    best,px,qx=max(tests)
    result=max(0.,float(best))
    X=result*G
    for sign in [-1.,1.]:
        # Copositive iff a,c>=0 and b>=-sqrt(ac) for [[a,b],[b,c]].
        a,f=np.diag(X-D)
        require(min(a,f)>=-1e-12 and
                X[0,1]-sign*D[0,1]+np.sqrt(max(0.,a*f))>=-1e-10,'Dual envelope')
    h=np.array([px,qx])
    close(best,float(h@D@h/(abs(h)@G@abs(h))),1e-11)
    return dict(min_error=result,quantity_error=float(max(0.,D[1,1]/w)),px=px,qx=qx)


def compare(first,second):
    A,B=[np.cov(u,rowvar=False) for u in (first,second)]
    require(len(first)<=len(second) and min(np.linalg.eigvalsh(A))>0 and min(np.linalg.eigvalsh(B))>0,
            'Covariance domain')
    k=(len(first)-1)/(len(second)-1)
    val,vec=eigh(B,A)
    eig=float(val[0])
    require(np.min(np.linalg.eigvalsh(B-eig*A))>=-1e-10,'Generalized ratio')
    return dict(n1=len(first),n2=len(second),k=k,price_ratio=float(B[0,0]/A[0,0]),
                quantity_ratio=float(B[1,1]/A[1,1]),minimum_ratio=eig,
                quantity_sd_first=float(np.sqrt(A[1,1])),quantity_sd_second=float(np.sqrt(B[1,1])),
                lower_extra_fraction=float(max(0.,1-B[1,1]/(k*A[1,1]))),
                **distance(A,B,k))


def market(base):
    data=list(c.obs(base))
    table=[]
    for price,volume,part in product(['nominal','real'],['national','daily_rate','including_net'],
                                     ['all','head','tail','sum','difference']):
        pair=[]
        for name,groups,dates,cpi,growth,target in data:
            p=c.clocks(groups)['arithmetic']
            x=np.stack([np.diff(p-(cpi if price=='real' else 0)),growth[volume]],axis=1)
            if part=='head':
                x=x[:33]
            elif part=='tail':
                x=x[-33:]
            elif part=='sum':
                x=x[1:]+x[:-1]
            elif part=='difference':
                x=np.diff(x,axis=0)
            pair.append(x)
        table.append(dict(price=price,volume=volume,part=part,**compare(*pair)))
        if part=='all' and price=='real' and volume=='national':
            early,late=pair
    primary=next(x for x in table if x['price']=='real' and x['volume']=='national' and x['part']=='all')
    for label,group in zip(['quantity_sd_first','quantity_sd_second'],data,strict=True):
        close(primary[label],group[-1]['sd'][1],1.e-10)
    years=np.array([g[0].year for g in data[0][2][1:]])
    q=early[:,1]
    y=(q-q.mean())**2
    by_year=[dict(year=int(j),n=int(sum(years==j)),fraction=float(y[years==j].sum()/sum(y)))
             for j in sorted(set(years))]
    overlap=[]
    for h in [3,6,12]:
        overlap.append(dict(rule='trim',width=33-h,i=h,j=0,**compare(early[h:],late[:33-h])))
    for h in range(33):
        keep=np.arange(33)!=h
        overlap.append(dict(rule='paired_omission',width=32,i=h,j=h,
                            **compare(early[keep],late[:33][keep])))
    sub=[]
    for width in [12,18,24]:
        block=[]
        for i,j in product(range(34-width),range(35-width)):
            block.append(dict(rule='window',width=width,i=i,j=j,
                           **compare(early[i:i+width],late[j:j+width])))
        overlap.extend(block)
        ratios=np.array([v['quantity_ratio'] for v in block])
        sub.append(dict(width=width,comparisons=len(block),below=int(np.sum(ratios<1)),
             ratio=np.quantile(ratios,[0,.25,.50,.75,1]).tolist()))
    omitted=[r['quantity_ratio'] for r in overlap if r['rule']=='paired_omission']
    return dict(primary=primary,table=table,by_year=by_year,blocks=sub,
        trim=overlap[:3],paired_omission=[min(omitted),max(omitted)]),overlap


def ss(x):
    z=(x-x.mean(axis=0)).reshape(len(x),-1,2)
    return np.einsum('nki,nkj->ij',z,z)


def inherit(y):
    """Expected centered SS difference equals prehistory SS plus one PSD update."""
    x=np.diff(y[:,:,:,:2],axis=0)
    a=x[:33]
    z=x[34:]
    new=z[:33,34:]
    # Retain every inherited innovation, even ones entering the two windows.
    old=z[:33,:34]
    cover=a[:,:len(new[0])]
    gap=max(float(np.max(abs(new-cover))),float(np.max(abs(a[:,len(new[0]):]))))
    require(gap<1e-11,'Recent innovations aligned')
    inc=(z[-1]-z[:-1].mean(axis=0)).reshape(-1,2)
    delta=ss(z)-ss(a)
    update=33/34*(inc.T@inc)
    prior=ss(old)
    discrepancy=float(np.max(abs(delta-prior-update)))
    eigen=float(np.linalg.eigvalsh(delta)[0])
    require(discrepancy<1e-12 and eigen>-1e-12,'Window dominance')
    base=ss(a)[1,1]
    return dict(error=discrepancy,smallest=eigen,prehistory=float(prior[1,1]/base),
                last=float(update[1,1]/base),ratio=float(ss(z)[1,1]/base*32/33))


def verify_bounds(root,reference):
    tab=rows(root/'certificates.csv',reference['local_sha256']['certificates.csv'])
    require(len(tab)==2496,'Expected LP certificates')
    goals=np.concatenate([t['shape'] for t in reference['summary']['empirical']])
    peak=dict(psd=0.,support=0.,duality=0.,primal=0.,offdiag=0.)
    import json
    for row in tab:
        A,W,D,Y=[np.asarray(json.loads(row[k])) for k in ('forms','covariance','support','moments')]
        g=goals[-len(A):]
        require(len(A)==int(row['n']) and np.linalg.norm(D,1)<=1+1e-9,'Support normalization')
        x=np.trace(A@W,axis1=1,axis2=2)
        peak['primal']=max(peak['primal'],float(max(abs(x-Y))),abs(float(row['upper'])-max(abs(x-g))))
        peak['psd']=max(peak['psd'],-float(np.linalg.eigvalsh(W).min()))
        R=sum(w*m for w,m in zip(D,A,strict=True))
        if row['mode']=='diagonal':
            peak['offdiag']=max(peak['offdiag'],float(np.max(abs(W-np.diag(np.diag(W))))))
            test=max(np.diag(R))
        else:
            test=np.linalg.eigvalsh(R)[-1]
        peak['support']=max(peak['support'],float(test))
        peak['duality']=max(peak['duality'],abs(max(0.,float(D@g))-float(row['lower'])))
    require(max(peak.values())<1e-7,'Primal or dual check failed')
    return peak


def check_samples(y,tapes,previous,target):
    H=y[:,:,:,:2].transpose(0,3,1,2).reshape(2*s.T,4*s.T)
    levels=(tapes.reshape(len(tapes),-1)@H.T).reshape(len(tapes),s.T,2)
    stats=[]
    for j,(lo,hi) in enumerate(s.PLAN['dates']):
        d=np.diff(levels[:,lo:hi],axis=1)
        q=d[:,:,1]
        growth=sim.metrics(levels[:,lo:hi])
        require(np.max(abs(growth-previous[j]))<1.e-10,'Archived paths')
        stats.append(np.var(q,axis=1,ddof=1))
    ratio=stats[1]/stats[0]
    require(np.isfinite(ratio).all(),'Nonfinite ratio')
    small=ratio<=target['quantity_ratio']
    wide=(previous[0,:,0]<=target['early'])&(previous[1,:,0]>=target['late'])
    return dict(n=len(tapes),count=int(small.sum()),both=int(sum(small&wide)),
                plus_timing=int(sum(small&wide&sim.temporal(previous[1]))),
                quantiles=np.quantile(ratio,[.025,.5,.975]).tolist())


def run(base,folder,proof,samples,out):
    sig=fingerprints(FILES)
    baseline=read(b.OUT)
    report=b.validate(baseline)
    prior=sim.validate(read(sim.OUT))
    require(report['index']==prior['index']==digest(folder/'index.json')
            and digest(samples/'metrics.npz')==prior['metrics'],'Archive')
    cal,windows=market(base)
    target=dict(**cal['primary'],early=report['empirical'][0]['shape'][2],
                late=report['empirical'][1]['shape'][2])
    for cert in report['certificates']:
        if cert['n']==14:
            require(cert['lower']>=target['min_error']-1e-6,'Contradiction in bound')
    peak=verify_bounds(proof,baseline)
    seen=[]
    checked=[]
    with np.load(samples/'metrics.npz',allow_pickle=False) as history:
        tapes=history['tapes'].astype(float)
        require(np.array_equal(tapes,sim.draw()),'Random tapes')
        for item,h in s.archived(folder):
            require(item['ok'],'Previous failure')
            case=item['case']
            arr=m.stacked(h)
            checked.append(dict(**case,**inherit(arr)))
            if sim.planned(case):
                data=check_samples(arr,tapes,history[case['tag']],target)
                seen.append(dict(tag=case['tag'],**data))
    ref=dict(sha256_lf=sig,summary=dict(market=cal,certificates=peak,simulation=seen,
        identity=dict(n=len(checked),minimum=min(x['ratio'] for x in checked),
              maximum=max(x['ratio'] for x in checked),smallest=min(x['smallest'] for x in checked),
              max_error=max(x['error'] for x in checked))))
    validate(ref)
    return finish(private_directory(out),ref,{'blocks.csv':windows,'checks.csv':checked,'samples.csv':seen})


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    mart=z['market']
    t=z['identity']
    require(t['n']==624 and t['minimum']>=32/33-1e-10 and t['max_error']<1e-12 and
            t['smallest']>-1e-12 and max(z['certificates'].values())<1e-7,'Checks')
    require(len(z['simulation'])==36 and len(mart['blocks'])==3 and
            len(mart['table'])==30,'Coverage')
    for row in z['simulation']:
        require(0<=row['plus_timing']<=row['both']<=row['count']<=row['n']==sim.N,'Event count')
    for row in mart['table']:
        close(row['quantity_ratio'],(row['quantity_sd_second']/row['quantity_sd_first'])**2)
        close(row['quantity_error'],max(0.,(row['k']-row['quantity_ratio'])/(row['k']+row['quantity_ratio'])))
        require(row['min_error']+1e-11>=row['quantity_error'],'Dual direction')
    close(sum(x['fraction'] for x in mart['by_year']),1.)
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','bank','proof','samples','out'):
        cli.add_argument('--'+k,type=Path)
    x=cli.parse_args()
    inputs=[x.base,x.bank,x.proof,x.samples,x.out]
    require(all(inputs) or not any(inputs),'Use all directories')
    r=run(*inputs) if x.base else read(OUT)
    z=validate(r)
    if x.base and OUT.exists():
        require(read(OUT)==r,'Different result, retain for review')
    print(z['market']['primary'],z['identity'])
