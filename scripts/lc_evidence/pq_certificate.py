"""Independent moment-bound checks and sensitivity of the signed supporting contrasts."""
import argparse
import ast
from itertools import product
from pathlib import Path
import numpy as np

from . import pq_lag as lag
from .record import (HERE,VERIFY,read,rows,check_hashes,fingerprints,require,finish,private_directory,close)

SPEC=HERE/'pq_certificate.json'
OUT=VERIFY/'lc_evidence_pq_certificate_20261219.json'
FILES=[*lag.FILES,lag.OUT,SPEC,Path(__file__).resolve()]


def pair_rows(x,y):
    p=(x-x.mean())/x.std(ddof=1)
    q=(y-y.mean())/y.std(ddof=1)
    z=np.array([p*p,q*q,p*q]).T
    w=.5*(z[:-1]+z[1:])
    w[0]+=.5*z[0]
    w[-1]+=.5*z[-1]
    return np.column_stack([w,p[:-1]*p[1:],q[:-1]*q[1:],p[:-1]*q[1:],q[:-1]*p[1:]])


def proof(z,target):
    def arr(k):
        return np.asarray(ast.literal_eval(z[k]),float)
    n=int(z['n'])
    h=arr('gram')
    own=arr('weights')
    dual=arr('support')
    scale=np.trace(h[1])/3
    require(np.max(abs(own-own.T))<1e-7 and np.linalg.eigvalsh(own).min()>=-1e-6,'PSD weights')
    b=sum(d*g for d,g in zip(dual,h,strict=True))/scale
    if z['mode']=='free':
        violation=np.linalg.eigvalsh(b)[-1]
    elif z['mode']=='independent':
        require(np.max(abs(own-np.diag(np.diag(own))))<1e-9,'Diagonal weights')
        violation=b.diagonal().max()
    else:
        s=np.array([[1,*x] for x in product([-1,1],repeat=2)])
        w=(np.array([np.trace(own)/3]*4)+sum(s[:,i]*s[:,j]*own[i,j]
                     for i,j in [(0,1),(0,2),(1,2)]))/4
        require(min(w)>-1.e-7 and np.max(abs(s.T@np.diag(w)@s-own))<1.e-7,'Sign weights')
        violation=max(a@b@a for a in s)
    upper=max(abs(np.array([np.trace(m@own) for m in h])-target[:n]))
    lower=max(0.,dual@target[:n])
    require(violation<=1e-9 and abs(dual).sum()<=1.+1e-9,'Cone or norm restriction')
    close(upper,float(z['hi']),1e-8)
    close(lower,float(z['lo_bound']),1e-8)
    return dual,upper-lower


def run(base,source,out):
    sig=fingerprints(FILES)
    checked=read(lag.OUT)
    target=np.array(lag.validate(checked)['target'])
    table=rows(source/'certificates.csv',checked['local_sha256']['certificates.csv'])
    grid=[]
    errors=[]
    for r in table:
        dual,err=proof(r,target)
        errors.append(err)
        if r['mode']=='free' and int(r['n'])==7:
            grid.append(dual)
            if int(r['nu'])==2 and float(r['adj'])==.15 and r['lo']=='0':
                j=len(grid)-1
    require(len(grid)==36 and len(errors)==216,'Missing certificates')
    records=lag.g.r.po.sp.sc.panel(base)
    p,q=np.diff(np.log([[float(r['monthly_spot'])/float(r['cpi']),float(r['book_t'])] for r in records]),axis=0).T
    u=pair_rows(p,q)
    require(np.max(abs(u.mean(axis=0)-target))<1.e-11,'Pair accounting')
    v=u@np.array(grid).T
    scores=[]
    n=len(v)
    plan=lag.g.r.PLAN
    for width,seed in zip(plan['blocks'],plan['seeds'],strict=True):
        rand=np.random.default_rng(seed)
        blocks=rand.integers(n,size=(plan['draws'],(n+width-1)//width))
        idx=((blocks[:,:,None]+np.arange(width))%n).reshape(len(blocks),-1)[:,:n]
        measures=u[idx].mean(axis=1)@np.array(grid).T
        for key,c,origin in [('reference',measures[:,j],v.mean(axis=0)[j]),
                              ('minimum',measures.min(axis=1),min(v.mean(axis=0)))]:
            scores.append(dict(width=width,seed=seed,case=key,draws=len(c),original=float(origin),
                         lo=float(np.quantile(c,.025)),hi=float(np.quantile(c,.975)),positive=int(sum(c>0))))
    result=dict(sha256_lf=sig,summary=dict(tests=len(errors),max_gap=max(errors),scores=scores))
    validate(result)
    return finish(private_directory(out),result,{'blocks.csv':scores})


def validate(r):
    check_hashes(r,FILES)
    s=r['summary']
    require(s['tests']==216 and s['max_gap']<=lag.PLAN['tol']+1e-9 and len(s['scores'])==8,'Certificate replay')
    return s


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','source','out'):
        cli.add_argument('--'+k,type=Path)
    a=cli.parse_args()
    require(bool(a.base)==bool(a.source)==bool(a.out),'All three paths')
    print(validate(run(a.base,a.source,a.out) if a.base else read(OUT))['max_gap'])
