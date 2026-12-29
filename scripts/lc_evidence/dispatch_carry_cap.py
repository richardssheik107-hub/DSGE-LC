"""#761. Intersect paired physical support with a producer carry and futures inequality."""
import argparse
from itertools import product
from pathlib import Path
from warnings import catch_warnings,filterwarnings
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from . import (dispatch_pair_support as pair, dispatch_carry_cap_inputs as source,
               dispatch_capacity_joint as market)
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_carry_cap_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*source.FILES,*pair.FILES,pair.PUBLIC,*market.FILES,REG,Path(__file__).resolve()]))
TOL=1.e-9
STAGES=('physical_log','carry','retain_mean')
DAYS=pair.DAYS
CAL=pair.data.CALENDAR
canonical=pair.one.canonical


def signature():
    require(read(REG)['id']==761 and market.BAND==.01 and market.EPS==1.e-10,'Original acceptance bands')
    return canonical(fingerprints(FILES))


def extrema(rows,target):
    """Primal and dual witness for a lower bound of an affine plane."""
    r=linprog(target[:-1],A_ub=rows[:,:-1],b_ub=-rows[:,-1],bounds=(None,None),method='highs-ds',
              options=dict(threads=1,primal_feasibility_tolerance=1.e-10,
                           dual_feasibility_tolerance=1.e-10))
    require(r.success and np.isfinite(r.x).all() and
            np.max(rows[:,:-1]@r.x+rows[:,-1])<=TOL,'Feasible minimization')
    multipliers=r.ineqlin.marginals
    dual=target[-1]-multipliers@rows[:,-1]
    actual=target[-1]+target[:-1]@r.x
    require(multipliers.max()<=TOL and np.isfinite(actual+dual)
            and np.max(np.abs(target[:-1]-rows[:,:-1].T@multipliers))<=TOL
            and abs(actual-dual)<=TOL,'Minimum certified')
    return float(min(actual,dual))


def box_rows(z,truth,t):
    """Closure of original log magnitude and direction gates in both months."""
    lo,hi,_,_=market._log_band(truth)
    lower,upper=np.exp(lo),np.exp(hi)
    e=np.eye(15)
    prior=e[-1]
    Q1,Q2=e[5],e[6+t]
    S0=prior*z['S0']/z['Q0']
    S1=prior*z['S']/z['Q0']+e[1]
    S2=prior*z['S2'][t]/z['Q0']+e[2]
    terms=[]
    for j,r,old,new in ((0,1,prior,Q1),(0,2,S0,S1),(1,1,Q1,Q2),(1,2,S1,S2)):
        terms.extend([lower[j,r]*old-new,new-upper[j,r]*old])
    return np.array(terms)


def supports(z,truth,t):
    """Min of affine planes = exact gap with unobserved flexible sales set to zero.

    The second family also relaxes the urgency payoff using its Lipschitz
    slope. It bounds weighted shipments; it need not use the same minimizer.
    """
    lo,hi,_,_=market._log_band(truth[0])
    e=np.eye(15)
    c=e[-1]
    scale=z['Q0']
    I=z['free']*c+scale*e[1]
    a,d,u,k,mu=z['a'],z['share'],z['u'],z['k'],z['mass']
    r=k-a*(1.-d)*d*u
    w=z['w']
    require(z['volume']-z['position']>z['tol']==1.e-8 and r>0. and
            abs(z['interval'])<=z['tol'] and z['wedge']<=z['tol'] and
            abs(z['gtol']-z['tol']*min(1.,z['pref']))<1.e-15 and
            abs(z['itol']-z['tol']*min(1.,z['qref']))<1.e-15,
            'Producer upper valuation and stock tolerance')
    price=min((1-a*mu*np.exp(hi[3]))*z['P0']*np.exp(p) for p in (lo[0],hi[0]))
    production=w@e[6:14]*scale
    base=(price+z['storage_linear']-k*z['free0']-a*mu*z['tol']-z['gtol'])*c
    base+=(z['storage_quadratic']+k+mu*k*(1.-a))*I
    base-=mu*k*(production-(w@z['batch2'])*c)
    here=u*(d*(scale*e[5]-z['reserve']*c-I)-(1.-d)*a*z['free0']*c)
    fresh=z['batch2']-z['reserve2']
    require(min(fresh)>0. and np.ptp(fresh)<1.e-11,'One due batch for the eight descendants')
    # max(fresh) keeps the relaxation conservative at machine roundoff.
    zero=u*(d*max(fresh)*c-a*I)
    f=(z['flex2'][t]-z['Q2'][t])*c+scale*(a*e[1]+e[6+t]-e[2])
    zt=zero+u*d*f
    prob=w[t]
    all_zero=[base-b*d*here-mu*a*(1.-d)*l*zero for b,l in product((0,1),repeat=2)]
    actual=[base-b*d*here+mu*k*prob*f
            -mu*a*(1.-d)*((1.-prob)*l*zero+prob*j*zt)
            for b,l,j in product((0,1),repeat=3)]
    # One actual p, inventory, and production vector must satisfy both
    # upper bounds. Common feasibility is checked below, not inferred
    # merely because two different minima have the right sign.
    return dict(near=I-z['itol']*c,zero=all_zero,one=actual,slope=mu*r,
                original=w@z['flex2'],unit=scale)


def screen(rows,planes):
    """Statuses: 0 physical gap, 1 carry gap, 2 weighted sales gap, 3 not excluded."""
    output=dict(code=0,near=False,cut=None)
    if not pair.check(rows):
        return output
    output['code']=3
    # At the zero-stock face the upper inequality need not hold.
    if extrema(rows,planes['near'])<=TOL:
        output['near']=True
        return output
    e=np.eye(15)[-1]
    prior=planes['original']
    scale=planes['unit']
    r=planes['slope']
    low=min(extrema(rows,line) for line in planes['zero'])
    if low>TOL:
        output['code']=1
        return output
    upper=(TOL-low)/r
    # Rely on shared-decision support. Maxima have the same hinge signs
    # at any feasible point, so the original and mean bound can be
    # compared via compatible choices of hinges (not independent minima).
    possible=False
    keep=False
    for i,plane in enumerate(planes['one']):
        bound=planes['zero'][i//2]
        if extrema(rows,plane)<=TOL:
            possible=True
            if upper+TOL>=prior and pair.check(np.vstack([rows,plane,bound+r*prior*e])):
                keep=True
                break
    output['code']=3 if keep else (2 if possible else 1)
    if possible:
        output['cut']=float(max(0.,prior-upper)/scale)
    return output


def aligned(z,first,second):
    """Independent units and address recovery on the archived equilibrium."""
    def close(a,b):
        np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-10)
    a,d,u=z['a'],z['share'],z['u']
    close(np.full(len(a),.99),a)
    close(z['Q']+a*z['S0']-z['picked']-z['flex'],z['S'])
    close(z['S'],z['free']+z['held']+z['reserve'])
    close(u*np.maximum(d*(z['Q']-z['reserve']-z['free'])-(1.-d)*a*z['free0'],0.),z['U'])
    close(z['free2'],a[:,None]*z['free'][:,None]+z['Q2']-z['batch2']-z['flex2'])
    close(u[:,None]*np.maximum(d[:,None]*(z['flex2']+z['batch2']-z['reserve2'])
                               -(a*z['free'])[:,None],0.),z['U2'])
    for A,k in [('Q','q'),('S','stock'),('S0','prev_stock'),('free','free'),('flex','flex')]:
        close(z[A]/z['Q0'],first[k].ravel())
    for A,k in [('Q2','q'),('S2','stock'),('free2','free'),('batch2','batch'),('flex2','flex')]:
        close(z[A]/z['Q0'][:,None],second[k].reshape(-1,8))
    close(z['w'],second['w'].reshape(-1,8))
    close(z['mass'],z['M'].mean(1))
    close(z['w'],z['M']/z['M'].sum(1)[:,None])


def trial(panel,box,financial,truth):
    first,second=panel['first'],panel['second']
    aligned(financial,first,second)
    paths=[]
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i in range(len(first['w'])):
            left,right=[{k:v[i] for k,v in r.items()} for r in (first,second)]
            for j in range(8):
                z={k:v[8*i+j] for k,v in financial.items()}
                formula=pair.system(left,right,box,'installed',True,j)
                for t in range(8):
                    rows=np.vstack([formula(t),box_rows(z,truth,t)])
                    paths.append(screen(rows,supports(z,truth,t)))
    return paths

def summarize(rows,targets):
    summary={}
    for day,v in rows.items():
        status=np.array([r['code'] for r in v])
        cuts=[r['cut'] for r in v if r['cut'] is not None]
        summary[day]=dict(n=len(v),counts=[int((status>=s).sum()) for s in (1,2,3)],
                          near=sum(r['near'] for r in v),minimum_cut=min(cuts,default=None))
    up=[d for d,t in zip(CAL,targets,strict=True) if t[2]>market.EPS]
    require(len(up)==11 and [d for d in up if d not in DAYS]==['2025-03','2026-06'],
            'Two right-censored accumulation starts')
    return summary,[d for d in up if d in DAYS]


def combine(summary,days):
    rows=[summary[d] for d in days]
    n=np.array([r['n'] for r in rows])
    a=np.array([r['counts'] for r in rows])
    return dict(months=(a>0).sum(0).tolist(),paths=a.sum(0).tolist(),
                mass=(a/n[:,None]).mean(0).tolist(),near=sum(r['near'] for r in rows))


def verify(body):
    require(set(body)=={'id','source','private_sha','rows','accumulation','all','rising','stages'}
            and body['id']==761 and body['source']==signature() and tuple(body['stages'])==STAGES and
            len(body['private_sha'])==64 and set(body['private_sha'])<=set('0123456789abcdef')
            and tuple(body['rows'])==DAYS and len(body['accumulation'])==9 and
            body['accumulation']==sorted(set(body['accumulation'])) and set(body['accumulation'])<=set(DAYS),
            'Full calendar, source and focus')
    for d,r in body['rows'].items():
        n=4096 if d=='2026-03' else 512
        a,b,c=r['counts']
        require(set(r)=={'n','counts','near','minimum_cut'} and r['n']==n
                and all(type(x) is int for x in (a,b,c,r['near'])) and n>=a>=b>=c>=r['near']>=0,
                'Nested gates')
        require((r['minimum_cut'] is None)==(b==r['near']) and
                (r['minimum_cut'] is None or 0<=r['minimum_cut']<np.inf),'No invented reduction')
    require(body['all']==combine(body['rows'],DAYS)
            and body['rising']==combine(body['rows'],body['accumulation']),'Counts and equal-month shares')
    return canonical(body)


def run(study,lab,edition,publish):
    code=signature()
    previous=read(pair.PUBLIC)
    pair.verify(previous)
    require(previous['totals']['installed_free']['paths']==13824,'Original generous physical bound')
    folder=lab/'carry761'
    require(folder.resolve()==lab.resolve()/'carry761' and not folder.resolve().is_relative_to(ROOT),
            'Private output directory')
    folder.mkdir(exist_ok=True)
    prices=pair.data.prior.prior.forecast.load(study,edition)
    a=pair.one.get_panel(lab,edition)
    levels=[v for _,v,_ in pair.one.stock.src.load(lab/'absorption726')]
    targets=prices['actual']
    require(tuple(prices['dates'])==CAL and targets.shape==(22,4),'Same 22 targets')
    data=dict(source.load(lab,edition))
    require(tuple(data)==CAL,'All producer inputs')
    rows={}
    for d,panel in pair.data.load(lab,edition):
        i=CAL.index(d)
        z=data[d]
        pair.data.close(np.log(np.column_stack((z['P']/z['P0'],z['Q']/z['Q0'],
                                                z['S']/z['S0'],z['F']/z['P']))),
                        prices['branches'][i][:,:4])
        result=trial(panel,pair.observations(a,levels,d),z,targets[i:i+2])
        rows[d]=result
        print('Tested',d,len(result),flush=True)
    summary,focus=summarize(rows,targets)
    body=dict(id=761,source=code,private_sha=canonical(rows),rows=summary,
              stages=list(STAGES),accumulation=focus,all=combine(summary,DAYS),rising=combine(summary,focus))
    seal=verify(body)
    for name,item in [('details',rows),('summary',body)]:
        file=folder/f'{name}{edition}.json'
        if not file.exists():
            write_json(file,item)
        require(read(file)==item,'Identical local audit')
        if edition=='B':
            require(item==read(folder/f'{name}A.json'),'Both signed panels')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Identical aggregate')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.study)==bool(a.lab)==bool(a.edition) and (not a.publish or a.edition=='B'),
            'Paired private inputs or a portable check')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
