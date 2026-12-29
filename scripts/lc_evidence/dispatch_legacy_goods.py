"""#742. Can pre-existing goods-backed flexible orders cover the missing shipments?"""
from pathlib import Path
from warnings import catch_warnings, filterwarnings
import argparse

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import dispatch_backlog_bounds as old
from .record import ROOT, read, write_json, require

REG=ROOT/'references/lc_evidence_dispatch_legacy_goods_20261229.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_legacy_goods_20261229.json'
FILES=[*old.FILES,old.PUBLIC,REG,Path(__file__).resolve()]
A,B,EPS=old.A,old.B,old.EPS
COUNTER=('2024-11','2025-08','2025-10','2026-03')


def signature():
    return old.prior.src.linked.choice.signature(FILES)


def constraints(x,advance,clear):
    """C,u,K then printed relatives p,q1,s0,s1,q2,s2. Joint levels are common."""
    n=len(x['q'])
    c,u,k,p,q1,s0,s1,q2,s2=np.eye(9)[:,None,:]
    v=lambda key,i: p*x[key][:,i:i+1]
    F,G=v('flex',0),v('flex',1)
    rows=[-c,c-A*v('prev_free',0),-k]
    if clear:
        rows.append(k)
    if advance:
        rows.extend([u,-u-G])
    else:
        rows.append(-u)
    amount=v('prev_physical',0)
    for i,(output,change,f,reserve) in enumerate((
            (q1,s1-s0,F+c-u,0. if advance else u),
            (q2,s2-s1,G+(1. if advance else A)*u-k,k))):
        delta=output-v('picked',i)-f-(1.-A)*amount
        amount=amount+delta
        free=amount-v('physical',i)+v('free',i)
        rows.extend((-f,v('batch',i)-output,reserve-free,change-delta-B*output,delta-change-B*output))
    mat=np.stack([np.broadcast_to(v,(n,9)) for v in rows],axis=1)
    require(np.all(mat[:,:,:3]==mat[0,:,:3]),'Common behavioral coefficients')
    return mat[0,:,:3],-mat[:,:,3:]


def eliminate(lhs,rhs):
    """Eliminate the last coordinate. Merge parallel rows by their tightest RHS."""
    a=lhs[:,-1]
    pos,neg=np.flatnonzero(a>1.e-12),np.flatnonzero(a< -1.e-12)
    require(len(pos)>0 and len(neg)>0,'Two-sided bound')
    rows={}
    def add(vec,b):
        key=tuple(np.round(vec,12))
        rows[key]=np.minimum(rows[key],b) if key in rows else b
    for i in np.flatnonzero(abs(a)<=1.e-12):
        add(lhs[i,:-1],rhs[:,i])
    for i in pos:
        for j in neg:
            add(lhs[i,:-1]/a[i]-lhs[j,:-1]/a[j],rhs[:,i]/a[i]-rhs[:,j]/a[j])
    return np.array(list(rows)),np.stack(list(rows.values()),axis=1)


def interval(lhs,rhs):
    mat,b=eliminate(lhs,rhs)
    slope=mat[:,0]
    lo=np.max(b[:,slope<0.]/slope[slope<0.],axis=1)
    hi=np.min(b[:,slope>0.]/slope[slope>0.],axis=1)
    feasible=(lo<=hi+EPS)&np.all(b[:,slope==0.]>=-EPS,axis=1)
    require(np.isfinite(lo+hi).all(),'C bounded')
    return feasible,lo,hi


def rounded(lhs,coef,box,center):
    mid,lo,hi=box
    relaxed=coef@mid + abs(coef)@(hi-mid)
    outer=interval(*eliminate(lhs,relaxed))[0]
    require(np.all(~center|outer),'Relaxation contains every witness')
    success=center.copy()
    bounds=[(0.,None),(None,None),(0.,None),*zip(lo,hi,strict=True)]
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i in np.flatnonzero(outer&~center):
            m=np.column_stack((lhs,-coef[i]))
            sol=linprog(np.zeros(9),A_ub=m,b_ub=np.zeros(len(m)),bounds=bounds,method='highs-ds',
                        options=dict(threads=1,primal_feasibility_tolerance=1.e-10,
                                     dual_feasibility_tolerance=1.e-10))
            if sol.status==2:
                continue
            require(sol.status==0 and np.isfinite(sol.x).all() and max(m@sol.x)<=EPS and
                    np.all(sol.x[3:]>=lo-EPS) and np.all(sol.x[3:]<=hi+EPS),'Joint observation witness')
            success[i]=True
    return success


SUBSETS=np.array([[bool((code>>j)&1) for j in range(8)] for code in range(1,256)])
SIZE=SUBSETS.sum(1)


def sibling_ranges(lhs,rhs):
    """One u for every selected set of eight possible second shocks. Keep C free."""
    n=len(rhs)//8
    rhs=rhs.reshape(n,8,-1)
    # Componentwise intersection before eliminating u forces exactly one decision.
    vals=[]
    for start in range(0,n,32):
        block=rhs[start:start+32]
        joint=np.where(SUBSETS[None,:,:,None],block[:,None,:,:],np.inf).min(axis=2)
        vals.append(interval(lhs,joint.reshape(-1,joint.shape[-1])))
    return [np.concatenate(axis,axis=0).reshape(n,255) for axis in zip(*vals,strict=True)]


def common(groups):
    """Maximum coverage with C chosen before all eight first shocks.

    Each feasible subset projects to a closed interval. A maximum over sums of
    subset cardinalities occurs at a left endpoint. For each prefix, accumulate
    the rightmost endpoint seen at each cardinality.
    """
    ok,low,high=(np.concatenate(v,axis=1) for v in zip(*groups,strict=True))
    size=np.tile(SIZE,len(groups))
    require(len(ok)%8==0,'Eight first shocks per initial state')
    maxima=[]
    for start in range(0,len(ok),8):
        sl=slice(start,start+8)
        endpoints=np.unique(low[sl][ok[sl]])
        if not len(endpoints):
            maxima.append(0)
            continue
        hit=np.zeros(len(endpoints),int)
        for i in range(start,start+8):
            best=np.zeros(len(endpoints),int)
            for count in range(1,9):
                keep=ok[i]&(size==count)
                if not keep.any():
                    continue
                right=np.full(len(endpoints),-np.inf)
                index=np.searchsorted(endpoints,low[i,keep])
                np.maximum.at(right,index,high[i,keep])
                best[np.maximum.accumulate(right)+EPS>=endpoints]=count
            hit+=best
        maxima.append(int(hit.max()))
    return sum(maxima)


def window(x,box):
    prev=x['prev_free'][:,0]
    np.testing.assert_allclose(prev,np.repeat(prev[::64],64),atol=1.e-11,rtol=0.)
    metrics={}
    for clear in (True,False):
        mode='clear' if clear else 'carry'
        ready=[]
        groups=[]
        for advance in (False,True):
            lhs,coef=constraints(x,advance,clear)
            mat,rhs=eliminate(lhs,coef@box[0])
            ok,lo,hi=interval(mat,rhs)
            zero=ok&(lo<=EPS)&(hi>=-EPS)
            reference=old.evaluate(x,(box[0],)*3,advance,mode)[0]
            np.testing.assert_array_equal(zero,reference)
            printed=rounded(lhs,coef,box,ok)
            ready.append((zero,ok,printed))
            groups.append(sibling_ranges(mat,rhs))
            prefix=('either_' if advance else 'late_')+mode
            a,b,c=[np.logical_or.reduce(col) for col in zip(*ready,strict=True)]
            shared=common(groups)
            require(0<=shared<=int(b.sum()) and np.all(a<=b) and np.all(b<=c),
                    'Coverage projection and nested sets')
            metrics[prefix]=dict(no_old=float(a.mean()),envelope=float(b.mean()),
                                 printed=float(c.mean()),shared=shared/len(b))
    return metrics


def pack(seq):
    return dict(n=len(seq),rates={key:{field:float(np.mean([d[key][field] for d in seq]))
                                        for field in seq[0][key]} for key in seq[0]},
                windows={key:{field:sum(d[key][field]>0. for d in seq) for field in seq[0][key]}
                         for key in seq[0]})


def project(folder):
    ref=old.prior
    ref.verify(read(folder/'summary.json'))
    data=list(ref.src.load(folder))
    items,build={},[]
    for i in ref.src.linked.seq.pairs():
        day,r,arms=data[i]
        panel=ref.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        items[day]=window(panel,ref.bounds.box(r,data[i+1][1]))
        print('Window',len(items),flush=True)
        if r[6]>r[4]:
            build.append(items[day])
    body=dict(id=742,source=signature(),all=pack(list(items.values())),build=pack(build),
              counter=pack([items[d] for d in COUNTER]))
    verify(body)
    return body,items


def verify(body):
    spec=read(REG)
    other=read(old.PUBLIC)
    old.verify(other)
    require(set(body)=={'id','source','all','build','counter'} and spec['id']==body['id']==742 and
            body['source']==signature() and spec['survival']==A and spec['band']==B and
            spec['tolerance']==EPS,'Frozen declarations')
    keys={'late_clear','either_clear','late_carry','either_carry'}
    for group,n in (('all',20),('build',9),('counter',4)):
        p=body[group]
        require(set(p)=={'n','rates','windows'} and p['n']==n and
                set(p['rates'])==set(p['windows'])==keys,'Complete group and constraints')
        for k,r in p['rates'].items():
            counts=p['windows'][k]
            require(set(r)==set(counts)=={'no_old','envelope','printed','shared'} and
                    0.<=r['shared']<=r['envelope']<=r['printed']<=1. and 0.<=r['no_old']<=r['envelope']
                    and all(type(counts[i]) is int and 0<=counts[i]<=n and
                            (counts[i]==0)==(r[i]==0.) and r[i]<=counts[i]/n+EPS for i in r),
                    'Physical support and conditional envelope')
            if group!='counter':
                require(abs(other[group]['mean'][k]-r['no_old'])<=EPS,'Reproduce original zero-old bound')
        for lo,hi in [('late_clear','late_carry'),('either_clear','either_carry'),
                      ('late_clear','either_clear'),('late_carry','either_carry')]:
            require(all(p['rates'][lo][f]<=p['rates'][hi][f]+EPS for f in p['rates'][lo]),'Nested permissions')
    return old.prior.src.linked.choice.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.inputs)==bool(a.out) and (not a.publish or a.inputs),'Paired paths')
    if a.inputs:
        require(not a.out.resolve().is_relative_to(ROOT),'Keep data private')
        result,details=project(a.inputs)
        for k,item in [('summary',result),('details',details)]:
            path=a.out/(k+'.json')
            if not path.exists():
                write_json(path,item)
            require(read(path)==item,'Same private replay')
        if a.publish and not PUBLIC.exists():
            write_json(PUBLIC,result)
        if PUBLIC.exists():
            require(result==read(PUBLIC),'Identical release')
        print(verify(result))
    else:
        print(verify(read(PUBLIC)))
