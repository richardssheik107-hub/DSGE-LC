"""#769. Static demand and resource screens on required earlier shipments."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from . import dispatch_buyer_inputs as src, dispatch_parent_stock as previous
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_receiving_budget_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*src.FILES,*previous.FILES,previous.PUBLIC,REG,Path(__file__).resolve()]))
canonical=previous.canonical
DAYS=previous.DAYS
TOL=1.e-8
KEYS=('buyer','worker','output','material','resource','combined')
READBACK=('nw','output','yb','pb','y0','p0','nd','consumption_W','next_bond_W','wage','capacity')


def signature():
    require(read(REG)['id']==769 and TOL==1.e-8,'Resource screen')
    return canonical(fingerprints(FILES))


def market(z,f):
    """One wage clears the final-good price index for a specified positive shipment."""
    require(f>0. and 0.<z['omega']<1. and z['epsilon']>1. and z['chi']==z['eta']==z['gamma_W']==1.
            and z['P']>0. and z['flex_k']>=0. and z['picked']>0.
            and 0.<z['alpha_s']<1.-z['alpha_n']<1.,'Monotone CES allocation')
    ell=z['alpha_n']
    U=src.urgency(z,f)
    bill=src.price_terms(z,f,U)
    revenue=f*bill['flex_price']/z['alpha_s']
    coefficient=(1.-ell)*np.log(revenue)-np.log(z['A'])-ell*np.log(ell)
    coefficient-=z['alpha_s']*np.log(f)+z['alpha_c']*np.log(z['picked'])
    omega=z['omega']
    power=1.-z['epsilon']
    def index(t):
        return np.logaddexp(np.log1p(-omega)+power*(t-np.log(z['a0'])),
                            np.log(omega)+power*(coefficient+ell*t))
    wage=np.exp(brentq(index,-80.,80.,xtol=1.e-14))
    point=src.static_at(z,f,wage=wage)
    cw=wage/point['nw']
    next_w=(z['old_bond_W']+wage*point['nw']-cw)/z['bond']
    capacity=src.capacity_at(z,f,U)
    require(abs(point['ces'])<1.e-11 and
            np.isclose(point['output'],revenue+point['p0']*point['y0'],rtol=1.e-11,atol=1.e-11),
            'Index and final goods')
    return dict(point,U=U,wage=wage,consumption_W=cw,next_bond_W=next_w,capacity=capacity)


def cost(z,I,U,f):
    """Only changes of real costs not already on the unchanged decision path."""
    return (z['storage_linear']*I+.5*z['storage_quadratic']*I*I+.5*z['k_stock']*(I-z['free0'])**2
            +.5*U**2/z['u']+.5*z['flex_k']*max(0.,f-z['flex_star'])**2)


def evaluate(z,f):
    m=market(z,f)
    I=z['free']+z['flex']-f
    prior=cost(z,z['free'],z['U'],z['flex'])
    expense=cost(z,I,m['U'],f)
    loose=m['output']-m['consumption_W']
    net=loose-z['material']*z['Q']
    baseline=z['output']-z['consumption_W']-sum(z['owner_consumption'])
    room=loose-baseline+prior-expense
    worker=m['next_bond_W']-z['debt_floor_W']
    return np.array([m['capacity'],worker,loose,net,room]),m


def check_upper(z,f,m):
    """All five individual margins attain their maximum at the upper endpoint."""
    dx=z['storage_linear']+z['storage_quadratic']*(z['free']+z['flex']-f)
    dx+=z['k_stock']*(z['free']+z['flex']-f-z['free0'])
    slope=-dx+z['share']*m['U']+z['flex_k']*max(0.,f-z['flex_star'])
    require(z['Q']/z['al']*m['nw']<1. and z['k_stock']>=0. and z['storage_quadratic']>=0.
            and z['u']>0. and z['q_advance']>=0. and z['share']>0. and z['bond']>0.
            and z['P']/z['alpha_s']>slope and z['material']>0.,'Worker and resource monotonicity')
    return float(z['P']/z['alpha_s']-slope)


def solve(z,opening,bounds,prior):
    require(previous.node(opening,bounds)==prior,'Parent evidence')
    lo,hi,cap=previous.observation(opening,bounds)
    fmin=cap-min(cap,hi)
    fmax=cap-max(0.,lo)
    require(0.<=fmin<=fmax and fmax>0.,'Positive receiving interval')
    original,base=evaluate(z,z['flex'])
    require(min(original)>-TOL and max(abs(base[k]-z[k]) for k in READBACK)<1.e-9 and
            abs(original[-1]-sum(z['owner_consumption']))<1.e-10,
            'D static and resource control')
    margins,m=evaluate(z,fmax)
    safety=check_upper(z,fmax,m)
    hits=(margins>=-TOL).tolist()
    hits.append(all(hits))
    require(hits[-1] or not prior['hits'][0],'Keep every original witness')
    closest=z['flex']-prior['required']*z['Q']
    require(fmin-1.e-10<=closest<=fmax+1.e-10 and closest>0.,'Nearest admissible ledger')
    _,best=evaluate(z,closest)
    movement={k:float(np.log(best[k]/z[k])) for k in ('wage','output','yb','consumption_W')}
    return dict(original=prior['hits'][0],direction=int(np.sign(prior['required'])),
                margins=margins.tolist(),flags=hits,change=movement,slope=safety)


def tabulate(entries):
    a=np.array([r['flags'] for r in entries])
    k=np.array([r['direction'] for r in entries])
    return dict(n=len(k),counts=a.sum(0).tolist(),reduce=a[k>0].sum(0).tolist(),
                increase=a[k<0].sum(0).tolist())


def summary(rows,days):
    a=np.array([rows[d]['counts'] for d in days])
    n=np.array([rows[d]['n'] for d in days])
    return dict(total=len(days),parents=int(n.sum()),windows=(a>0).sum(0).tolist(),
                counts=a.sum(0).tolist(),mass=(a/n[:,None]).mean(0).tolist(),
                reduce=np.sum([rows[d]['reduce'] for d in days],axis=0).tolist(),
                increase=np.sum([rows[d]['increase'] for d in days],axis=0).tolist())


def build(rows,seal):
    focus=read(previous.scale.fin.PUBLIC)['accumulation']
    control=read(previous.PUBLIC)
    failed=[d for d in DAYS if control['rows'][d]['counts'][0]==0]
    return dict(id=769,source=signature(),names=list(KEYS),private_sha=seal,rows=rows,
                all=summary(rows,DAYS),rising=summary(rows,focus),excluded=summary(rows,failed))


def verify(body):
    prev=read(previous.PUBLIC)
    previous.verify(prev)
    rows,seal=body['rows'],body['private_sha']
    require(tuple(rows)==DAYS and len(seal)==64 and set(seal)<=set('0123456789abcdef'),'Dates')
    for d,r in rows.items():
        ref=prev['rows'][d]
        require(set(r)=={'n','counts','reduce','increase'} and ref['n']==r['n'],'Complete sample')
        for k,n in [('counts',r['n']),('reduce',ref['reduce']),('increase',ref['raise_sales'])]:
            a,b,c,v,y,j=r[k]
            require(all(type(num) is int and 0<=num<=n for num in r[k])
                    and c>=v>=y and j<=min(a,b,c,v,y),'Physical and financial necessary conditions')
        require(all(a==b+c+ref['counts'][0] for a,b,c in zip(
            r['counts'],r['reduce'],r['increase'],strict=True)),'Original controls')
    require(body==build(rows,seal),'Public signature and summary')
    return canonical(body)


def run(lab,edition,publish):
    folder=lab/'budget769'
    require(folder.resolve()==lab.resolve()/'budget769' and not folder.resolve().is_relative_to(ROOT),
            'Private output')
    folder.mkdir(exist_ok=True)
    before=read(previous.PUBLIC)
    previous.verify(before)
    prior=read(lab/'parent765'/f'details{edition}.json')
    opening=read(lab/'scale762'/f'details{edition}.json')
    require(canonical(prior)==before['private_sha'] and
            canonical(opening)==read(previous.scale.PUBLIC)['private_sha'],'Signed open and parent')
    rows={}
    private={}
    for (d,panel),(date,parent) in zip(src.load(lab,edition),previous.src.load(lab,edition),strict=True):
        require(date==d,'Same signed D')
        if d not in DAYS:
            continue
        for key in ('Q','batch','P','F','picked','flex','free','free0','reserve','U'):
            np.testing.assert_allclose(panel[key],parent[key],atol=1.e-11,rtol=1.e-11)
        def row(data,i):
            return {k:v[i] for k,v in data.items()}
        details=[solve(row(panel,i),row(parent,i),opening[d]['interval'],item)
                 for i,item in enumerate(prior[d])]
        private[d]=details
        rows[d]=tabulate(details)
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
