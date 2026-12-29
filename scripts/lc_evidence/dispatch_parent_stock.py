"""#765. Can the decision before the observation form its required plant stock?"""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_opening_inputs as src, dispatch_opening_scale as scale
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_parent_stock_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*src.FILES,*scale.FILES,scale.PUBLIC,REG,Path(__file__).resolve()]))
canonical=scale.canonical
DAYS=scale.DAYS
NAMES=('original','root_round','root_fixed_ratio','physical','price_band','fixed_price')
ROUND=1.e-11


def signature():
    require(read(REG)['id']==765 and len(DAYS)==20,'Opening feasibility registration')
    return canonical(fingerprints(FILES))


def limits(z):
    """Producer's conditional value interval. Prices may vary, future SDFs may not."""
    eps=z['tol']
    h,L=z['position'],z['volume']
    lo=max(0.,z['F']-eps) if h+L>eps else 0.
    hi=z['F']+eps if L-h>eps else np.inf
    require(eps==1.e-8 and lo<=z['value']+ROUND and z['value']<=hi+ROUND
            and abs(z['interval'])<=eps and z['value']>0.,'Original hedge inequality')
    return lo,hi


def gradient(z,x,f,v):
    """Use x as the inherited quantity of all eight children without changing held goods."""
    a,d,u,k=z['a'],z['share'],z['u'],z['k']
    inherited=z['free0']
    current=u*max(d*(z['Q']-z['reserve']-x)-(1.-d)*a*inherited,0.)
    future=u*np.maximum(d*(f+z['batch2']-z['reserve2'])-a*x,0.)
    levels=a*x+z['Q2']-z['batch2']-f
    here=z['P']+z['storage_linear']+z['storage_quadratic']*x+k*(x-inherited)-d*current
    there=a*v+z['w']@(a*(1.-d)*future+k*(levels-x))
    return here-z['mass']*there


def feasible(z,xlo,xhi,bounds):
    """Existence under two necessary gradient inequalities.

    For x>itol, gmin(x)<=gtol and gmax(x)>=-gtol. On [0,itol] only
    the latter is required. Both envelopes increase with x. At any
    fixed x the possible gradients fill the interval continuously.
    """
    a=z['a']
    low,high=bounds
    require(0<=xlo<=xhi and 0.<=low<=high and a==.99 and
            (z['Q2']>=z['batch2']-ROUND).all() and z['k']>a*(1.-z['share'])*z['share']*z['u']
            and z['storage_quadratic']>=0. and 0.<z['share']<1. and z['u']>=0.
            and z['mass']>0. and min(z['w'])>0.,'Monotone envelopes')
    def least(i):
        return gradient(z,i,0.,high)
    def greatest(i):
        return gradient(z,i,a*i+z['Q2']-z['batch2'],low)
    tiny=z['itol']
    cost=z['gtol']
    if xlo<=tiny and greatest(min(xhi,tiny))>=-cost-ROUND:
        return True
    # The feasible x interval is connected. If the two inequalities
    # hold at opposite ends they overlap, since least<=greatest.
    if xhi<=tiny:
        return False
    return bool(least(max(tiny,xlo))<=cost+ROUND and greatest(xhi)>=-cost-ROUND)


def observation(z,window):
    a,b=window
    Q=z['Q']
    R=z['held']+z['reserve']
    cap=z['a']*z['free0']+Q-z['batch']
    require(abs(cap-z['free']-z['flex'])<=1.e-10 and abs(z['free']+R-z['S'])<=1.e-10 and
            abs(gradient(z,z['free'],z['flex2'],z['value'])-z['g'])<=1.e-10 and
            abs(z['gtol']-z['tol']*min(1.,z['pref']))<=1.e-15 and
            abs(z['itol']-z['tol']*min(1.,z['qref']))<=1.e-15 and
            abs(z['w'].sum()-1.)<=ROUND and 0.<a<=b and Q>0.,'Same inventory and Euler ledger')
    lo=Q*a-R
    hi=Q*b-R
    return lo,hi,cap


def rounding(z,window,tag):
    """One permissible early cover change before any descendants are known."""
    a,b=window
    q=z['root_stock']/z['cover']
    unit=q*z['a']**z['lag']
    lower=z[tag+'_lo']-z['cover']
    upper=z[tag+'_hi']-z['cover']
    require(z['lag'] in (1,2) and q>0. and lower<=ROUND and upper>=-ROUND,'Survey opening scale')
    lower=max(lower,-z['root_free_floor']/q)
    return bool(z['S']+unit*lower<=b*z['Q']+ROUND and z['S']+unit*upper>=a*z['Q']-ROUND)


def node(z,window):
    lo,hi,cap=observation(z,window)
    original=bool(lo<=z['free']<=hi)
    left,right=max(lo,0.),min(hi,cap)
    pricing=limits(z)
    fixed=(z['value'],z['value'])
    need=float((max(lo-z['free'],0.)-max(z['free']-hi,0.))/z['Q'])
    entry=[original,rounding(z,window,'cover_raw'),rounding(z,window,'cover')]
    if left>right:
        require(left-right>ROUND,'No ambiguous physical edge')
        entry.extend((False,False,False))
    else:
        entry.extend((True,feasible(z,left,right,pricing),feasible(z,left,right,fixed)))
    require(entry[0]<=entry[2]<=entry[1] and entry[0]<=entry[5]<=entry[4]<=entry[3]
            and (need==0.)==original,'Base control and nested outer bounds')
    return dict(hits=entry,required=need)


def tabulate(records):
    verdict=np.array([r['hits'] for r in records])
    change=np.array([r['required'] for r in records])
    return dict(n=len(change),counts=verdict.sum(0).tolist(),reduce=int((change>0.).sum()),
                raise_sales=int((change<0.).sum()),minimum_change=float(np.min(abs(change))))


def group(rows,days):
    n=np.array([rows[d]['n'] for d in days])
    a=np.array([rows[d]['counts'] for d in days])
    return dict(total=len(days),parents=int(sum(n)),windows=(a>0).sum(0).tolist(),
                counts=a.sum(0).tolist(),mass=(a/n[:,None]).mean(0).tolist())


def build(rows,seal):
    focus=read(scale.fin.PUBLIC)['accumulation']
    failed=[d for d in DAYS if not rows[d]['counts'][0]]
    return dict(id=765,source=signature(),names=list(NAMES),private_sha=seal,rows=rows,
                all=group(rows,DAYS),rising=group(rows,focus),failed=group(rows,failed))


def verify(body):
    prior=read(scale.PUBLIC)
    scale.verify(prior)
    rows,seal=body['rows'],body['private_sha']
    require(tuple(rows)==DAYS and len(seal)==64 and set(seal)<=set('0123456789abcdef'),'All windows')
    for d,r in rows.items():
        y=prior['rows'][d]
        a,b,c,h,k,z=r['counts']
        n=r['n']
        require(set(r)=={'n','counts','reduce','raise_sales','minimum_change'} and
                n==src.size(d) and all(type(v) is int for v in r['counts']) and
                0<=a<=c<=b<=n and a<=z<=k<=h<=n and 64*a==y['inside'] and
                64*r['reduce']==y['below'] and 64*r['raise_sales']==y['above'] and
                0.<=r['minimum_change']<np.inf and (r['minimum_change']==0.)==bool(a),
                'Nested conditions and original leads')
    require(body==build(rows,seal),'Aggregate and signed sources')
    return canonical(body)


def run(lab,edition,publish):
    folder=lab/'parent765'
    require(folder.resolve()==lab.resolve()/'parent765' and not folder.resolve().is_relative_to(ROOT),
            'Private only')
    folder.mkdir(exist_ok=True)
    audit=read(scale.PUBLIC)
    scale.verify(audit)
    inputs=read(lab/'scale762'/f'details{edition}.json')
    require(canonical(inputs)==audit['private_sha'],'Signed projections')
    rows={}
    details={}
    for day,panel in src.load(lab,edition):
        if day not in DAYS:
            continue
        window=inputs[day]
        np.testing.assert_allclose(panel['S']/panel['Q'],window['ratios'],rtol=1.e-11,atol=1.e-11)
        records=[node({k:v[i] for k,v in panel.items()},window['interval']) for i in range(src.size(day))]
        require(window['labels']==[-int(np.sign(r['required'])) for r in records],'Unchanged address order')
        details[day]=records
        rows[day]=tabulate(records)
    body=build(rows,canonical(details))
    seal=verify(body)
    for label,item in [('details',details),('summary',body)]:
        local=folder/f'{label}{edition}.json'
        if not local.exists():
            write_json(local,item)
        require(read(local)==item,'Immutable archive')
        if edition=='B':
            require(read(folder/f'{label}A.json')==item,'Double read')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Public record')
    print(seal)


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
