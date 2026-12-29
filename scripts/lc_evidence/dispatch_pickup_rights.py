"""#752. Same-history physical pickup and ownership, original signed D only."""
import argparse
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import dispatch_legacy_goods as base
from .record import ROOT, require, read, write_json


REG=ROOT/'references/lc_evidence_dispatch_pickup_rights_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
ref=base.old.prior
FILES=[*base.FILES,base.PUBLIC,REG,Path(__file__).resolve()]
A,B,EPS=base.A,base.B,base.EPS
R=.09375
COLUMNS=('free','seller_reserve','client_reserve','paid','physical')
CHECKS=('paid_only','old_envelope','mixed_envelope','common','safe_advance')


def signature():
    return ref.src.linked.choice.signature(FILES)


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)


def accounts(x):
    """Recover dated orders from pickup alone, independently of plant stock."""
    a,b=.75-R,.25+A*R
    p=x['picked']
    last=(p[:,1]-a*x['orders'][:,0])/b
    earlier=(p[:,0]-a*last)/b
    contracts=np.column_stack((earlier,last,x['orders']))
    due=.25*contracts[:,:-1]+.75*contracts[:,1:]
    reserve=.25*due/A
    hold=R*contracts[:,:-1]
    free=np.column_stack((x['prev_free'][:,0],x['free']))
    gross=np.column_stack((x['prev_physical'][:,0],x['physical']))
    same(free+reserve+hold,gross)
    same(.75*due[:,:2]+reserve[:,1:],x['batch'])
    same(.5*x['batch'],x['toll'])
    same(p,due[:,:2]+A*hold[:,:2]-hold[:,1:])
    same(gross[:,1:],A*gross[:,:2]+x['q']-p-x['flex'])
    same(free[:,1:],A*free[:,:2]+x['unassigned']-x['flex'])
    require(min(contracts.min(),free.min())>=-EPS and (due[:,:2]-2*hold[:,1:]).min()>0.,
            'Paid first lot cannot exceed current due')
    same(hold[:,1],np.repeat(hold[::64,1],64))
    same(hold[:,2],np.repeat(hold[::8,2],8))
    return np.stack((free,.5*reserve,.5*reserve,hold,gross),axis=2)


def single(x,buckets,center):
    # Work on the original addresses, not eight replicas of each first month.
    _,q,start,end=center
    row={k:v[::8,0] for k,v in x.items()}
    state=buckets[::8]
    change=state[:,1]-state[:,0]
    same(change[:,:4].sum(1),change[:,4])
    out=dict(n=len(row['q']),mean=change.mean(0).tolist(),target=float(end-start))
    for name,output in [('frozen',row['q']),('matched',np.full(len(change),q))]:
        free=state[:,1,0]+output-row['q']
        discrepancy=change[:,4]+output-row['q']-(end-start)/q*output
        usable=(free>=-EPS)&(output>=row['batch']-EPS)
        steady=usable&(abs(discrepancy)<=B*output+EPS)
        paid=usable&(abs(discrepancy)<=B*output+state[:,1,3]+EPS)
        require(np.all(steady<=paid),'Retain original pickups as a possibility')
        out[name]=[float(steady.mean()),float(paid.mean())]
    return out


def constraints(x,buckets,advance,secure=False):
    """Variables C,u,delta1,K,delta2. Hold the physical opening and H0 fixed.

    Add to measured changes only. The paid cohort terms have already cancelled
    in every seller-stock equation. K is a flexible backlog, not a paid lot.
    """
    lhs,coef=base.constraints(x,advance,False)
    n=len(coef)
    mat=np.zeros((len(lhs)+4,5))
    mat[:-4,[0,1,3]]=lhs
    # The final two rows per month are survey-minus-model and its negative.
    mat[[-11,-10,-6,-5],2]=[-1.,1.,1.,-1.]
    mat[[-6,-5],4]=[-1.,1.]
    mat[-4:-2,2]=[1.,-1.]
    mat[-2:,4]=[1.,-1.]
    rhs=np.zeros((n,len(mat),6))
    rhs[:,:-4]=coef
    rhs[:,-4:,0]=np.repeat(buckets[:,1:,3],2,axis=1)
    if advance and secure:
        require(np.array_equal(mat[4],[0,-1,0,0,0]),'Advance cap orientation')
        rhs[:,4,0]=np.repeat(x['flex'][:,1].reshape(-1,8).min(1),8)
    return mat,rhs


def collapse(lhs,b):
    while lhs.shape[1]>2:
        lhs,b=base.eliminate(lhs,b)
    return base.interval(lhs,b)


def common(rhs,mat):
    """Intersect before eliminating the two common first-month decisions."""
    n=len(rhs)//8
    rows=rhs.reshape(n,8,-1)
    parts=[]
    for start in range(0,n,8):
        batch=rows[start:start+8]
        b=np.where(base.SUBSETS[None,:,:,None],batch[:,None,:,:],np.inf).min(axis=2)
        parts.append(collapse(mat,b.reshape(-1,b.shape[-1])))
    return [np.concatenate(v,axis=0).reshape(n,255) for v in zip(*parts,strict=True)]


def rounded(mat,coeff,box,center):
    """Full precision LP only for branches not already decided by an outer test."""
    mid,lo,hi=box
    optimistic=coeff@mid+abs(coeff)@np.maximum(hi-mid,mid-lo)
    outer=collapse(mat,optimistic)[0]
    require(np.all(center<=outer),'Conservative screen')
    good=center.copy()
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i in np.flatnonzero(outer & ~center):
            M=np.column_stack((mat,-coeff[i]))
            answer=linprog(np.zeros(11),A_ub=M,b_ub=np.zeros(len(M)),bounds=[(None,None)]*5+
                           list(zip(lo,hi,strict=True)),method='highs-ds',options=dict(threads=1,
                           primal_feasibility_tolerance=1.e-10,dual_feasibility_tolerance=1.e-10))
            if answer.status==2:
                continue
            require(answer.success and np.max(M@answer.x)<=EPS and np.isfinite(answer.x).all()
                    and (answer.x[5:]>=lo-EPS).all() and (answer.x[5:]<=hi+EPS).all(),
                    'Rounded joint physical witness')
            good[i]=True
    return good


def missing(x,buckets,lo,hi):
    """Lower bound on additional regular business in prior-output units.

    Maximize terminal K before imposing the nonnegativity and title gates.
    For either first-month regime beta in {.99,1}, K is nonincreasing in
    H1 (slope beta-1), H2 (-1) and increasing in the opening legacy lot.
    Calendar volumes have the same favorable corner in both regimes.
    """
    p,q1,s0,s1,q2,s2=hi[0],lo[1],lo[2],hi[3],lo[4],hi[5]
    a=s1-s0+B*q1
    b=s2-s1+B*q2
    l=1.-A
    for beta in (A,1.):
        require(beta>=A and beta*(1.-B)>l*B and
                beta*(a-q1)+l*a+b-q2<0., 'Largest feasible denominator at favorable corner')
    s=x['prev_physical'][:,0]
    h1,h2=buckets[:,1:,3].T
    p1,p2=x['picked'].T
    f1,f2=x['flex'].T
    u=f1+A*x['prev_free'][:,0]+p1+h1+l*s+(a-q1)/p
    k=f2+np.minimum(A*u,u)+p2-A*h1+h2+l*s+(l*a+b-q2)/p
    return float(max(0.,-k.max()))


def window(x,buckets,box,stress):
    n=len(x['q'])
    groups=[]
    envelope=[]
    fixed=[]
    printed=[]
    for advance in (False,True):
        a,b=constraints(x,buckets,advance)
        rhs=b@box[0]
        if not advance:
            # No extra C, u or K. d1 and d2 may still change.
            paid=base.interval(a[:,[2,4]],rhs)[0]
        mat,r=base.eliminate(a,rhs)
        mat,r=base.eliminate(mat,r)
        feasible=collapse(mat,r)[0]
        envelope.append(feasible)
        groups.append(common(r,mat))
        if stress:
            printed.append(rounded(a,b,box,feasible))
        left,coeff=base.constraints(x,advance,False)
        fixed.append(collapse(left,coeff@box[0])[0])
    mat,rhs=constraints(x,buckets,True,True)
    mat,rhs=base.eliminate(mat,rhs@box[0])
    mat,rhs=base.eliminate(mat,rhs)
    total=base.common(groups)
    safe=base.common([groups[0],common(rhs,mat)])
    direct=np.logical_or.reduce(envelope)
    old=np.logical_or.reduce(fixed)
    require(np.all(old<=direct) and np.all(paid<=direct) and 0<=safe<=total<=direct.sum(),
            'Nested hindsight and shared-history sets')
    result=dict(n=n,paid_only=int(paid.sum()),old_envelope=int(old.sum()),
                mixed_envelope=int(direct.sum()),common=int(total),safe_advance=int(safe))
    if stress:
        result['printed']=int(np.logical_or.reduce(printed).sum())
        result['floor']=[missing(x,buckets,box[0],box[0]),missing(x,buckets,box[1],box[2])]
    return result

def singles(seq):
    return dict(n=len(seq),addresses=sum(r['n'] for r in seq),
                means=dict(zip(COLUMNS,np.mean([r['mean'] for r in seq],axis=0).tolist(),strict=True)),
                target=float(np.mean([r['target'] for r in seq])),
                reach={q:dict(rates=np.mean([r[q] for r in seq],axis=0).tolist(),
                              months=np.sum([np.asarray(r[q])>0. for r in seq],axis=0).tolist())
                       for q in ('frozen','matched')})


def aggregate(seq):
    return dict(n=len(seq),paths=sum(r['n'] for r in seq),
                rates={k:float(np.mean([r[k]/r['n'] for r in seq])) for k in CHECKS},
                windows={k:sum(r[k]>0 for r in seq) for k in CHECKS})


def project(folder):
    prior=read(base.PUBLIC)
    base.verify(prior)
    ref.verify(read(folder/'summary.json'))
    data=list(ref.src.load(folder))
    rows,pairs={},{}
    for i,(day,r,arms) in enumerate(data):
        x=ref.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        buckets=accounts(x)
        rows[day]=single(x,buckets,ref.bounds.box(r)[0])
        if i in ref.src.linked.seq.pairs():
            pairs[day]=window(x,buckets,ref.bounds.box(r,data[i+1][1]),day=='2026-03')
            print('Checked',len(pairs),flush=True)
    ups={d:item for d,item in rows.items() if item['target']>0.}
    result=dict(id=752,source=signature(),all=singles(list(rows.values())),rises=singles(list(ups.values())),
                adjacent=aggregate(list(pairs.values())),rising=aggregate([v for k,v in pairs.items() if k in ups]),
                march=pairs['2026-03'])
    verify(result)
    return result,dict(singles=rows,pairs=pairs)


def verify(result):
    prior=read(base.PUBLIC)
    base.verify(prior)
    require(set(result)=={'id','source','all','rises','adjacent','rising','march'} and
            result['id']==read(REG)['id']==752 and signature()==result['source']
            and (A,B,EPS)==(.99,.01,1.e-9),'Original bounds')
    for group,n,count in [('all',22,1856),('rises',11,1152)]:
        z=result[group]
        require(set(z)=={'n','addresses','means','target','reach'} and z['n']==n
                and z['addresses']==count and set(z['means'])==set(COLUMNS) and
                np.isfinite(z['target']) and set(z['reach'])=={'frozen','matched'},'All targets')
        same(sum(z['means'][k] for k in COLUMNS[:4]),z['means']['physical'])
        same(z['means']['client_reserve'],z['means']['seller_reserve'])
        for hit in z['reach'].values():
            require(set(hit)=={'months','rates'} and len(hit['months'])==len(hit['rates'])==2
                    and 0<=hit['months'][0]<=hit['months'][1]<=n and
                    0.<=hit['rates'][0]<=hit['rates'][1]<=1.,'Single-date nesting')
    for key,before,n,paths in [('adjacent','all',20,13824),('rising','build',9,8192)]:
        z=result[key]
        require(set(z)=={'n','paths','rates','windows'} and (z['n'],z['paths'])==(n,paths),'All paired dates')
        for field,limit in [('rates',1.),('windows',n)]:
            v=z[field]
            require(set(v)==set(CHECKS) and 0<=v['safe_advance']<=v['common']<=v['mixed_envelope']<=limit
                    and 0<=v['paid_only']<=v['mixed_envelope'] and 0<=v['old_envelope']<=v['mixed_envelope'],
                    'Common choices and pathwise envelope')
            same(v['old_envelope'],prior[before][field]['either_carry']['envelope'])
    a=result['march']
    require(set(a)==set(CHECKS)|{'n','printed','floor'} and a['n']==4096 and a['old_envelope']==0
            and all(type(v) is int and 0<=v<=4096 for k,v in a.items() if k!='floor')
            and len(a['floor'])==2 and 0<=a['floor'][1]<=a['floor'][0]<np.inf
            and (a['floor'][1]<=EPS or not a['printed'])
            and (a['floor'][0]<=EPS or not a['mixed_envelope'])
            and a['paid_only']<=a['mixed_envelope'] and
            a['safe_advance']<=a['common']<=a['mixed_envelope']<=a['printed'],'Original stress')
    return ref.src.linked.choice.hash_object(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--publish',action='store_true')
    a=parser.parse_args()
    require(bool(a.inputs)==bool(a.out) and (not a.publish or a.inputs),'Private files provided together')
    if a.inputs:
        require(not a.out.resolve().is_relative_to(ROOT),'Private receipts')
        body,details=project(a.inputs)
        for k,item in [('summary',body),('details',details)]:
            path=a.out/(k+'.json')
            if not path.exists():
                write_json(path,item)
            require(read(path)==item,'Frozen replay')
        if a.publish and not PUBLIC.exists():
            write_json(PUBLIC,body)
        if PUBLIC.exists():
            require(body==read(PUBLIC),'Same aggregate')
        print(verify(body))
    else:
        print('Aggregate only',verify(read(PUBLIC)))
