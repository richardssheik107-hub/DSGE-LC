"""#759. Two successive production plans, inventory changes and releases in one tree."""
import argparse
from itertools import product
from pathlib import Path
from warnings import catch_warnings,filterwarnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning

from . import dispatch_pair_inputs as data, dispatch_flow_support as one
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_pair_support_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*data.FILES,*one.FILES,one.PUBLIC,REG,Path(__file__).resolve()]))
CAP=('slots','installed')
DAYS=data.DAYS
TOL=1.e-9
CASES=('active_fixed','active_free','installed_fixed','installed_free')


def signature():
    require(read(REG)['id']==759 and data.A==.99 and one.stock.B==.01,'Unchanged bands')
    return one.canonical(fingerprints(FILES))


def observations(a,levels,d):
    """All observations in units of the printed pre-window output."""
    k=data.CALENDAR.index(d)
    left,right=[a['observed'][a['day']==day] for day in data.CALENDAR[k:k+2]]
    require(all((r==r[:1]).all() for r in (left,right)),'Common observed history')
    m,l,h=one.stock.bounds.box(levels[k],levels[k+1])
    p=levels[k][0]
    for j,r in enumerate((left[0],right[0])):
        require(tuple(r[[0,3,2,5]])==tuple(levels[k+j][:4]),'Shared output levels and precision')
    plan=np.array([left[0,1],right[0,1]])/p
    delta=np.array([left[0,4],right[0,4]])/p
    return np.r_[l,plan-delta],np.r_[h,plan+delta]


def first_range(r,cap,move):
    """Seven other first-date children do not get to revise later production."""
    lower=np.maximum(r['batch'],r['q']-r['free_floor']-(r['flex'] if move else 0.))
    high=r['toll']+r[cap][:,2]+np.minimum(r[cap][:,:2],r['own'][:,:2]+r['ore_floor']).sum(1)
    require((lower<=r['q']+1.e-10).all() and (r['q']<=high+1.e-10).all(),
            'Original physical continuation available')
    def other(x):
        y=r['w']*x
        return y.sum()-y
    return other(lower),other(high)


def system(first,second,box,cap,move,s):
    """Reduced primal for one realized first child and eight possible second draws.

    Variables: inverse survey scaling, stock deviations at the two realizations,
    own mineral output on the realized first child, its total output and eight
    second quantities. The last coordinate is a constant on every row.
    """
    lo,hi=box
    u,v1,v2,x1,x2,q,*tail=np.eye(15)
    y=np.asarray(tail[:-1])
    e=tail[-1]
    minerals=np.array([x1,x2])
    l,h=first_range(first,cap,move)
    f={k:v[s] for k,v in first.items()}
    r={k:v[s] for k,v in second.items()}
    w=f['w']
    lines=[e/hi[0]-u,u-e/lo[0],lo[1]*u-q,q-hi[1]*u,
           lo[6]*u-w*q-h[s]*e,w*q+l[s]*e-hi[6]*u,
           f['batch']*e-q,-v1-f['free']*e]
    salt=q-x1-x2-e*f['toll']
    lines.extend([-salt,salt-e*f[cap][2]])
    for m in range(2):
        lines.extend([-minerals[m],minerals[m]-e*min(f[cap][m],f['own'][m]+f['ore'][m])])
    # An earlier mineral draw uses one unit from every subsequent branch.
    extra=minerals-f['own'][:2,None]*e
    ore=(r['own'][:,:2]+r['ore_floor'])[:,:,None]*e-extra[None,:,:]
    limits=r[cap][:,:2,None]*e
    rhs=(r['toll']+r[cap][:,2])[:,None]*e
    lines.extend((-ore).reshape(-1,15))
    for a,b in product((ore,limits),repeat=2):
        lines.extend(y-rhs-a[:,0]-b[:,1])
    lines.extend(r['batch'][:,None]*e-y)
    h2=r['w']@y
    lines.extend([lo[7]*u-h2,h2-hi[7]*u])
    # After eliminating nonnegative unrestricted shipments (or keeping them
    # fixed), each non-selected second child must protect all its descendants.
    b=.99*v1+y-r['q'][:,None]*e
    b1=q-f['q']*e
    lines.append(v1-b1-e*(f['flex'] if move else 0.))
    if not move:
        lines.append(b1-v1)
    upper=b+e*(r['flex'][:,None] if move else 0.)
    lines.extend(-upper-e*r['free_floor'][:,None])
    D=(f['stock']-f['prev_stock'])*e+v1
    def realize(t):
        g=lines+[lo[4]*u-y[t],y[t]-hi[4]*u,v2-upper[t],-v2-r['free_floor'][t]*e]
        if not move:
            g.append(b[t]-v2)
        E=(r['stock'][t]-r['prev_stock'][t])*e+v2-v1
        # Pairwise interval differences and the endpoint sum are sufficient
        # for three shared inventory levels on this chain.
        for diff,quantity,i,j in ((D,q,2,3),(E,y[t],3,5),(D+E,q+y[t],2,5)):
            g.extend([diff-(hi[j]-lo[i])*u-.01*quantity,
                      (lo[j]-hi[i])*u-diff-.01*quantity])
        return np.array(g)
    return realize


def check(rows):
    """Test feasibility by minimizing the maximum positive row violation.
    A dual lower bound is required for any excluded realization.
    """
    n=rows.shape[1]
    A=rows.copy()
    A[:,-1]=-1.
    rhs=-rows[:,-1]
    cost=np.zeros(n)
    cost[-1]=1.
    r=linprog(cost,A_ub=A,b_ub=rhs,bounds=[(None,None)]*(n-1)+[(0.,None)],
              method='highs-ds',options=dict(threads=1,primal_feasibility_tolerance=1.e-10,
                                             dual_feasibility_tolerance=1.e-10))
    require(r.success and np.isfinite(r.x).all() and np.max(A@r.x-rhs)<=TOL and r.fun>=-TOL,
            'Feasible numerical certificate')
    a=r.ineqlin.marginals
    b=r.lower.marginals
    dual=float(a@rhs)
    require(a.max()<=TOL and b.min()>=-TOL and np.max(abs(b[:-1]))<=TOL
            and np.max(abs(cost-A.T@a-b))<=TOL and abs(dual-r.fun)<=TOL,
            'Stationarity and duality')
    if np.max(A[:,:-1]@r.x[:-1]-rhs)<=TOL:
        return True
    require(dual>TOL,'Numerical ambiguity, cannot reject')
    return False


def one_window(panel,obs):
    n=len(panel['first']['w'])
    result=np.zeros((4,n,8,8),dtype=bool)
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i in range(n):
            a,b=[{k:v[i] for k,v in panel[step].items()} for step in data.STAGES]
            for k,(cap,move) in enumerate(product(CAP,(False,True))):
                for s in range(8):
                    fn=system(a,b,obs,cap,move,s)
                    for j in range(8):
                        result[k,i,s,j]=check(fn(j))
    for i,j in ((0,1),(2,3),(0,2),(1,3)):
        require((result[i]<=result[j]).all(),'Nested pairs')
    return result


def detail(z):
    return dict(paths=z.shape[1]*64,counts=z.sum((1,2,3)).tolist(),
                starts=z.any(3).sum((1,2)).tolist(),complete=z.all(3).sum((1,2)).tolist())


def aggregate(rows):
    return {k:dict(paths=sum(r['counts'][i] for r in rows.values()),
                   months=sum(r['counts'][i]>0 for r in rows.values()),
                   weight=float(np.mean([r['counts'][i]/r['paths'] for r in rows.values()])),
                   missing=[d for d in DAYS if not rows[d]['counts'][i]])
            for i,k in enumerate(CASES)}


def verify(body):
    require(set(body)=={'id','source','cases','rows','totals','private_sha'} and
            body['id']==759 and body['source']==signature() and tuple(body['cases'])==CASES and
            len(body['private_sha'])==64 and set(body['private_sha'])<=set('0123456789abcdef')
            and tuple(body['rows'])==DAYS,'Same ordered history')
    for d,row in body['rows'].items():
        require(set(row)=={'paths','counts','starts','complete'} and
                row['paths']==(4096 if d=='2026-03' else 512),'Entire pair')
        for label in ('counts','starts','complete'):
            a,b,c,e=row[label]
            require(all(type(n) is int for n in row[label]) and
                    0<=a<=min(b,c)<=max(b,c)<=e<=row['paths'],'Source nesting')
        for k,n,r in zip(row['counts'],row['starts'],row['complete'],strict=True):
            require(0<=r<=n<=row['paths']//8 and n+7*r<=k<=7*n+r,
                    'Every realized pair and predecessor counted once')
    require(body['totals']==aggregate(body['rows']),'Recompute all rates')
    return one.canonical(body)


def run(lab,edition,publish):
    code=signature()
    folder=lab/'pair759'
    require(folder.resolve()==lab.resolve()/'pair759' and not folder.resolve().is_relative_to(ROOT),
            'Private output')
    folder.mkdir(exist_ok=True)
    a=one.get_panel(lab,edition)
    levels=[v for _,v,_ in one.stock.src.load(lab/'absorption726')]
    body={}
    masks={}
    for day,panel in data.load(lab,edition):
        obs=observations(a,levels,day)
        z=one_window(panel,obs)
        masks[day]=z.tolist()
        body[day]=detail(z)
        print('Verified',day,z.size,flush=True)
    summary=dict(id=759,source=code,cases=list(CASES),rows=body,totals=aggregate(body),
                 private_sha=one.canonical(masks))
    seal=verify(summary)
    for name,item in [('masks',masks),('summary',summary)]:
        file=folder/f'{name}{edition}.json'
        if not file.exists():
            write_json(file,item)
        require(read(file)==item,'Exact local equality')
        if edition=='B':
            require(item==read(folder/f'{name}A.json'),'Same input archives and all paths')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,summary)
    if PUBLIC.exists():
        require(read(PUBLIC)==summary,'Same aggregate')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.lab)==bool(a.edition) and (not a.publish or a.edition=='B'),'Complete input')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
