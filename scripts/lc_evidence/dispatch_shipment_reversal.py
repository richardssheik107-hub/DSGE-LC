"""#767. Necessary next-month dispatch when the previous open cannot match as printed."""
import argparse
from itertools import product
from pathlib import Path
from warnings import catch_warnings,filterwarnings
import numpy as np
from scipy.optimize import OptimizeWarning
from . import dispatch_parent_stock as parent
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_shipment_reversal_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*parent.FILES,parent.PUBLIC,REG,Path(__file__).resolve()]))
canonical=parent.canonical
DAYS=parent.DAYS
KEYS=('fixed_return','fixed_clear','fixed_path','flex_return','flex_clear','flex_path')
TOL=1.e-9
SLOPES=np.array(list(product((0.,1.),repeat=9)))


def signature():
    require(read(REG)['id']==767 and TOL==parent.scale.fin.TOL,'Original LP tolerance')
    return canonical(fingerprints(FILES))


def planes(z):
    """Concave carry gap at v_D. Each positive part supplies two upper planes."""
    weight=z['w']
    a,d,k,u,mu=(z[f] for f in ('a','share','k','u','mass'))
    basis=np.eye(10)
    x,f,c=basis[0],basis[1:9],basis[-1]
    total=a*x+((z['Q2']-z['batch2'])[:,None]*c-f)
    current=d*(z['Q']-z['reserve'])*c-d*x-(1.-d)*a*z['free0']*c
    urgent=d*(f+(z['batch2']-z['reserve2'])[:,None]*c)-a*x
    cost=(z['P']+z['storage_linear']-k*z['free0']-mu*a*z['value'])*c
    cost+=(z['storage_quadratic']+k)*x-mu*k*(weight@total-x)
    terms=u*np.vstack((d*current,mu*a*(1.-d)*weight[:,None]*urgent))
    return cost-SLOPES@terms


def requirements(z,lo,hi,more,mode):
    """x is the end-of-parent stock. Corresponding physical receipt means use 1/8."""
    e=np.eye(10)
    x,f,c=e[0],e[1:9],e[-1]
    a=z['a']
    delta=x-z['free']*c
    available=a*x+(z['Q2']-z['batch2'])[:,None]*c
    g=np.vstack((lo*c-x,x-hi*c,-f,f-available))
    f_extra=f-z['flex2'][:,None]*c
    way=-1 if more else 1
    if mode=='path':
        return np.vstack((g,way*(f_extra-a*delta)))
    require(mode in ('return','clear'),'Direction of future physical sales')
    target=a*delta if mode=='clear' else 0.
    return np.vstack((g,way*(f_extra.mean(0)-target)))


def extreme(rows,pieces,more):
    """Solve the needed one-sided test, keeping all children in each LP."""
    fin=parent.scale.fin
    if more:
        return min(fin.extrema(rows,r) for r in pieces)
    # Hypograph y <= plane_i for all i. Maximize y.
    matrix=np.vstack((np.insert(rows,-1,0.,axis=1),np.insert(-pieces,-1,1.,axis=1)))
    return -fin.extrema(matrix,-np.eye(matrix.shape[1])[-2])


def solve(z,window):
    lo,hi,cap=parent.observation(z,window)
    left,right=max(0.,lo),min(hi,cap)
    more=bool(z['free']<lo)
    require(left<=right and (more or hi<z['free']) and
            ((not more) or left>z['itol']) and z['a']==.99,'Previously excluded parent')
    vmin,vmax=parent.limits(z)
    require(vmin==0. and vmax==z['F']+z['tol'],'Original short side')
    relaxation=z['a']*z['mass']*((vmax-z['value']) if more else (z['value']-vmin))
    pieces=planes(z)
    point=np.r_[z['free'],z['flex2'],1.]
    require(abs(min(pieces@point)-z['g'])<=1.e-11,'D gradient control')
    gaps=[]
    for mode in ('return','clear','path'):
        constraints=requirements(z,left,right,more,mode)
        # Same signed change in each next shipment restores the old
        # next stock in every state; feasible here in all three modes.
        witness=z['flex2']+z['a']*((left if more else right)-z['free'])
        test=np.r_[left if more else right,witness,1.]
        require(max(constraints@test)<=TOL,'Physical compensation exists')
        value=extreme(constraints,pieces,more)
        gaps.append(float((value if more else -value)-z['gtol']))
    values=np.array(gaps)
    require(np.min(np.diff(values))>=-TOL and relaxation>=-TOL,'Nested sales conditions')
    return dict(direction='reduce' if more else 'raise',gaps=gaps,relaxation=float(relaxation),
                pass_outer=np.r_[values<=TOL,values-relaxation<=TOL].tolist())


def tabulate(entries):
    a=np.zeros((2,7),dtype=int)
    for entry in entries:
        if entry is not None:
            a[int(entry['direction']=='raise')]+=np.r_[1,np.array(entry['pass_outer'],int)]
    return dict(n=len(entries),reduce=a[0].tolist(),increase=a[1].tolist())


def combined(rows,days):
    d={}
    for k in ('reduce','increase'):
        n=np.array([rows[day][k] for day in days])
        d[k]=dict(parents=n.sum(0).tolist(),windows=(n>0).sum(0).tolist())
    return d


def build(rows,seal):
    return dict(id=767,source=signature(),private_sha=seal,names=['relevant',*KEYS],rows=rows,
                all=combined(rows,DAYS),
                excluded=combined(rows,[d for d in DAYS if rows[d]['reduce'][0]+rows[d]['increase'][0]==rows[d]['n']]),
                rising=combined(rows,read(parent.scale.fin.PUBLIC)['accumulation']))


def verify(body):
    record=read(parent.PUBLIC)
    parent.verify(record)
    rows,seal=body['rows'],body['private_sha']
    require(tuple(rows)==DAYS and len(seal)==64 and set(seal)<=set('0123456789abcdef'),'All dates')
    for d,row in rows.items():
        v=record['rows'][d]
        require(row['n']==v['n'] and row['n']==v['counts'][-1] and set(row)=={'n','reduce','increase'},
                'Previously feasible outer interval')
        for name,s in [('reduce','reduce'),('increase','raise_sales')]:
            n,a,b,c,x,y,z=row[name]
            require(n==v[s] and all(type(j) is int for j in row[name]) and
                    0<=c<=b<=a<=n and c<=z<=y<=x<=n and y>=b and x>=a,'Nested counts')
    require(body==build(rows,seal),'Same inputs and summaries')
    return canonical(body)


def run(lab,edition,publish):
    folder=lab/'reversal767'
    require(folder.resolve()==lab.resolve()/'reversal767' and not folder.resolve().is_relative_to(ROOT),
            'Private only')
    folder.mkdir(exist_ok=True)
    prev=read(parent.PUBLIC)
    parent.verify(prev)
    prior=read(lab/'parent765'/f'details{edition}.json')
    interval=read(lab/'scale762'/f'details{edition}.json')
    require(canonical(prior)==prev['private_sha'] and
            canonical(interval)==read(parent.scale.PUBLIC)['private_sha'],'Parent evidence')
    rows={}
    private={}
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for d,r in parent.src.load(lab,edition):
            if d not in DAYS:
                continue
            w=interval[d]['interval']
            result=[]
            for j,old in enumerate(prior[d]):
                z={k:v[j] for k,v in r.items()}
                require(parent.node(z,w)==old,'Current parent and original ledger')
                result.append(None if old['hits'][0] else solve(z,w))
            rows[d]=tabulate(result)
            private[d]=result
            print(edition,d,rows[d]['reduce'],rows[d]['increase'],flush=True)
    body=build(rows,canonical(private))
    code=verify(body)
    for f,item in [('summary',body),('details',private)]:
        path=folder/f'{f}{edition}.json'
        if not path.exists():
            write_json(path,item)
        require(read(path)==item,'Exact receipt')
        if edition=='B':
            require(read(folder/f'{f}A.json')==item,'Signed pairs')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Same publication')
    print(code)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B'),
            'Both private inputs or a portable check')
    if args.lab:
        run(**vars(args))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
