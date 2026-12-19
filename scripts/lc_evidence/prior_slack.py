"""40a. Prior trader collateral and owner-specific futures-residual bounds.

The proof never uses an E22 equality. A separate optional command combines
this necessary condition with the sealed sibling results, and can independently
reprice their original decimal decisions with rational weights.
"""
import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

from model.dsge.parameters import Parameters
from model.dsge.shocks import kernel
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, fingerprints,
                     read, require, write_json)

SCOPE = HERE/'prior_slack_scope.json'
OUT = VERIFY/'lc_evidence_prior_slack_20261220.json'
ANCHOR = VERIFY/'lc_evidence_pre_state_20261220.json'
PLANT = VERIFY/'lc_evidence_pre_wealth_20261220.json'
GRID = HERE/'origin_stock_scope.json'
FILES = [Path(__file__).resolve(),SCOPE,ANCHOR,PLANT,GRID,
         ROOT/'docs/06_equation_chain.md',
         *(ROOT/'model/dsge'/f'{s}.py' for s in (
             'parameters','state','shocks','economy','residuals'))]
PLAN = read(SCOPE)
NAMES = tuple(PLAN['owners'])
QFILES = {'prior':('前期报价',5),'edge':('临界报价',4)}


def r(x):
    return Fraction(str(x))


TAU = r(PLAN['tau'])
BETA = r(.99)


def setup():
    p = Parameters().validate()
    require((p.gamma,p.beta,p.labor_weight,p.labor_elasticity_power,p.debt_floors)==
            ((1.,2.,2.,2.),.99,1.,1.,(-.5,)*3),'Consumption and labor')
    require((p.a0,p.ab,p.al,p.epsilon,p.fixed_factor,p.labor_share,p.alpha_s,p.alpha_c)==
            (1.5,1.8,5.,1.5,1.,.60,.15,.10),'Production and price index')
    require((p.alpha_q,p.nu_q,p.adjustment_q,p.depreciation,p.ramp_weights)==
            (.80,2.,.15,.03,(.45,.8)),'Load and capacity')
    require((p.omega_bar,p.m_bar,p.collateral_bar,p.shock_persistence,p.shock_scales)==
            (.35,.2,.2,(.80,.75,.70,.8),(.01,)*4),'Original risk law')
    law = kernel(p)
    signs = list(product((-1,1),repeat=4))
    require([tuple(e) for prob,e in law if prob==1/16]==signs and len(law)==16,
            'Kernel and order')
    require(TAU==r('1e-8') and PLAN['cases']==[4,5] and NAMES==('I','D','F_before_margin'),
            'Cases and tolerance')
    old = read(ANCHOR)['summary']
    record = read(PLANT)
    # Input provenance only: no previously derived exclusion result enters here.
    for path in (ANCHOR,GRID):
        require(record['sha256_lf'][path.relative_to(ROOT).as_posix()]==digest(path,True),
                'Archived input mismatch')
    state = record['summary']
    require(old['policy']==state['policy'] and old['signature']==state['index'],'Policy identity')
    return old['anchor'],state['coordinates'],state['policy']


def sign_groups():
    """Index i denotes a possible realized innovation, not a posterior event."""
    signs = list(product((-1,1),repeat=4))
    groups = {}
    for i,realized in enumerate(signs):
        groups[i] = [tuple(a-b for a,b in zip(e,realized,strict=True)) for e in signs]
        require(len(set(groups[i]))==16 and groups[i][i]==(0,)*4,'Conditional signs')
    require(len(set().union(*groups.values()))==81,'Distinct sibling coordinates')
    return groups


def certify(anchor,z):
    """Exact margins at the worst endpoints, allowing the raw tolerance in each
    indicated auxiliary condition. The held-fixed current choices are not perturbed.
    """
    t = TAU
    result = {}
    def gt(k,a,b=0):
        d = a-b
        require(isinstance(d,Fraction) and d>0,k)
        result[k] = float(d)
    require(z['z']==[0.]*4 and z['inventory']==0 and z['positions']==anchor['old_positions']
            and z['K']==anchor['K'],'Coordinates')
    h = list(map(r,z['positions']))
    b = list(map(r,z['bonds']))
    require(sum(b)==0 and abs(sum(h))<r('1e-14') and b[0]==r(anchor['W'])
            and b[2]==r(anchor['D']),'Asset reconstruction')
    gt('short_sign',-h[2]-t)
    gt('short_size',r(.041),abs(h[2])+t)
    gt('creditor',b[3]-t,r(.19999))
    gt('worker_face',-b[0]-t)
    gt('debt_slack',min(b[:3])+r(.5)-t,r(.39))
    gt('debt_product_error',4*t,t+t/r(.39))
    # Observing z_t=0 in one sign realization directly bounds z_(t-1).
    gt('lag_exogenous',r(.015),(r(.01)+t)/r(.70))
    bound = r(1)/(1-r(.015))
    odds = r(.35)/r(.65)
    gt('omega_previous',r(.362)/r(.638),odds*bound)
    gt('input_previous',r(.21),r(.20)*bound)
    gt('margin_previous',r(.211),r(.20)*bound)
    # K(-1) = M(-1)+.80 R2(-1)+.45 R1(-1), both ramp queues nonnegative.
    km = (r(.8)*(r(z['mature'])-t)+r(.45)*(r(z['late'])-t))/r(.97)
    gt('previous_capacity',km,r(.553))
    grid = read(GRID)['grid']
    cases = []
    for j in PLAN['cases']:
        ratio,delivery = grid[j]
        require(delivery==1 and [j,ratio] in ([4,2.3],[5,2.5]),'Origin ratios')
        actual = r(ratio)*r(anchor['Q'])
        gt('output_low_'+str(j),actual-t,r(.50))
        gt('output_high_'+str(j),r(.546),actual+t)
        gt('spare_capacity_'+str(j),km-actual-t,r(.007))
        cases.append(dict(index=j,multiple=ratio,output=float(actual),minimum_spare=float(km-actual-t)))
    # E37 index is priced in levels: (sum of inverse square roots)^(-2).
    gt('worker_wage',r(1.5)*r(.638)**2*(1-t)-t,r(.61))
    gt('worker_previous',r(.61)*(r(.61)-t),r(.4)*(r(.4)+r(.5)+2*t))
    gt('wage_upper_square',(r(.25)+t)**2)
    # A second, exact-current derivation of the family condition a<=1.87.
    # It uses neither forward pricing nor the E39 infinite-horizon argument.
    require(0<anchor['K'] and 0<anchor['C'] and abs(z['K']-z['mature']-.45*z['early']-
            .80*z['late'])<1e-14,'Current physical balances')
    gt('current_K',r(.686),r(anchor['K']))
    gt('current_C',r(.087285),r(anchor['C']))
    ex = r(1)/(1-r(.02))
    gt('omega_low',odds/ex,r(.338)/r(.662))
    gt('omega_high',r(.362)/r(.638),odds*ex)
    gt('w0_low',r(1.5)*r(.638)**2,r(.61))
    gt('w0_high',r(.658),r(1.5)*r(.662)**2)
    v,x = r(.93),r(.60)
    gt('current_v',r(1),v*(r(.686)/5+v))
    gt('current_x',(v*r(.61)*x**6/(1+x))**8,
       (r(1.8)*r(.362)**2)**20*(r(.60)/r(.61))**12*r(.087285)**2*r(.686)**3)
    gt('current_w',r(1.70),r(.658)*(1+x)**2)
    require(1-r(.4)*x/(1+x)==r(.85),'Share endpoint; actual x strictly smaller')
    gt('current_c',r(1.85)**2*r(.85),r(1.70)**2)
    gt('inverse_scale',r(1.87)*BETA,r(1.85))
    # With a=1/(beta E(1/cW)) <=1.87, q >= .40/a - 4*t > .21.
    gt('minimum_bond_price',r(.40)/r(1.87)-4*t,r(.21))
    dt = r(.15)*r(.546)
    const = ((r(1.87)*4*t+r(.25)+2*t)/5+r(.21)+r(.8)+dt*(1+4*t)
             +t/r(.007)+t/r(.5)+t)
    slope = r(1.87)/5+dt
    gt('production_upper_intercept',r(1.142),const)
    gt('production_upper_slope',r(.456),slope)
    gt('relative_price',r(5.90),r(1.142)/r(.21)+r(.456))
    gt('collateral_lower',r(.19999)-r(.211)*r(.041)*r(5.90),r(.148))
    gt('trader_discount_error',r(8),1+1/r(.148))
    gt('trader_wedge_error',r(9),r(.211)*r(5.90)/r(.148))
    return dict(minimum_K=float(km),cases=cases,aux_tol=float(t),minimum_q=.21,
                maximum_a=1.87,maximum_P_over_q=5.9,minimum_slack_over_q=.148,
                minimum_slack=float(r(.21)*r(.148)),margins=result)


def certificate():
    anchor,st,policy = setup()
    family = sign_groups()
    return dict(scope=PLAN,sha256_lf=fingerprints(FILES),policy=policy,
                family_count=len(family),coordinates=len(set().union(*family.values())),
                inherited_price=anchor['F'],proof=certify(anchor,st))


def validate(rec):
    check_hashes(rec,FILES)
    require(rec==certificate(),'Mismatch in independent collateral certificate')
    return rec


def owner_bounds(q0,gaps,allowance=0):
    """Per-owner absolute E22 lower bounds, given the auxiliary tolerances.

    q0=.40*beta*mean(1/cW_t) and gaps are calculated from the fixed current
    decisions, including the specified inherited quote. No unknown old owner
    consumption occurs in the normalized quote. The tolerance also covers one
    transition error in the previous quote passed to those decisions.
    """
    a = r(allowance)
    base = r(q0)-a
    require(a>=0 and base*r(1.87)>=r(.40) and set(gaps)==set(NAMES),
            'Observed family does not meet the discount condition or owner set')
    out = {}
    for j,key in enumerate(NAMES):
        possible = max(r(0),abs(r(gaps[key]))-a-TAU)
        discount = base-(8 if j<2 else 12)*TAU
        wedge = 0 if j<2 else 9*TAU
        out[key] = max(r(0),discount*possible-wedge)
    return out


def signed_price(decisions,quote):
    """Use decimal decision records, not a reported mean or a common owner SDF."""
    require(len(decisions)==16,'One full family required')
    p = [r(z['spot']) for z in decisions]
    y = [tuple(r(v) for v in z['consumption']) for z in decisions]
    require(min(p)>0 and all(len(v)==4 and min(v)>0 for v in y),'Positive family')
    q0 = BETA*r(.4)*sum(1/v[0] for v in y)/16
    gaps = {}
    for j,key in enumerate(NAMES,1):
        weight = [1/v[j]**2 for v in y]
        gaps[key] = sum(w*(z-r(quote)) for z,w in zip(p,weight,strict=True))/sum(weight)
    return q0,gaps


def local_roots(lab,file,case,table):
    """Reconstruct current coordinates independently from sealed audit files only."""
    folder = lab/file/'原式'
    ledger = read(folder/'index.json')
    require(digest(folder/'index.json')==table['audit'] and ledger['solves']==table['solves']
            and ledger['policy']==table['policy'],'Local ledger')
    roots = {}
    h,z,_ = setup()
    multiple = read(GRID)['grid'][case][0]
    for item in table['audits']:
        name = f"node_{item['index']:02d}.json"
        path = folder/name
        require(digest(path)==ledger['files'][name],'Changed decision archive')
        node = read(path)
        require(node['index']==item['index'] and node['passed']==item['passed'],'Root status')
        if not node['passed']:
            continue
        for k in (-2,0,2):
            row = node['roots'][str(k)]['at_root']
            st = row['state']
            state = tuple(round(v*100) for v in st['z'])
            require(row['passed'] and state not in roots and state[3]==k and
                    all(u in (-2,0,2) and abs(u/100-v)<1e-15 for u,v in zip(state,st['z'],strict=True)),
                    'Unique economic and collateral state')
            require(st['bonds']==z['bonds'] and st['old_positions']==z['positions'] and
                    st['old_forward']==h['F'] and st['inventory_prev']==0 and st['commitment_prev']==h['C']
                    and st['q_prev']==h['Q']*multiple and
                    st['mature']==z['mature'] and st['ramp']==[z['early'],z['late']],
                    'Earlier decision and queue')
            require(row['choice']['q']>=0,'Nonnegative production')
            roots[state] = row['choice']
    return roots


def connect(tag,rec,lab=None):
    """Optional verification once a quote experiment has been sealed."""
    from . import prior_quote_report as prices
    file,case = QFILES[tag]
    path = VERIFY/f'lc_evidence_{tag}_quote_20261220.json'
    z = prices.validate(read(path))
    require(z['case']==case and z['policy']==rec['policy'],'Policy / experiment')
    roots = local_roots(lab,file,case,z) if lab else None
    groups = sign_groups()
    completed,missing = [],[]
    for row in z['families']:
        i = row['family']
        if roots is not None:
            require(row['missing']==sum(k not in roots for k in groups[i]),'Family coverage')
        if row['missing']:
            missing.append(i)
            continue
        require(row['quote']==rec['inherited_price'],'Quote must not be reset')
        shown = {k:row['gap_'+k] for k in NAMES}
        bounds = owner_bounds(row['q_lower'],shown,'1e-12')
        if roots is not None:
            q0,gaps = signed_price([roots[k] for k in groups[i]],row['quote'])
            exact = owner_bounds(q0,gaps)
            close(float(q0),row['q_lower'],1e-12)
            for k in NAMES:
                close(float(gaps[k]),shown[k],1e-12)
                require(exact[k]>=bounds[k],'Printed bound is not conservative')
        completed.append((i,bounds))
    require(len(completed)+len(missing)==16,'All possible families')
    return dict(tag=tag,sha256=digest(path),independent_weights=roots is not None,
                complete=len(completed),missing=missing,excluded_by_owner={
                    k:sum(b[k]>TAU for _,b in completed) for k in NAMES},
                minimum_raw_bound={k:float(min(b[k] for _,b in completed)) if completed else None
                                   for k in NAMES})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--quotes',choices=list(QFILES),nargs='+')
    cli.add_argument('--lab',type=Path)
    args = cli.parse_args()
    require(not args.lab or args.quotes,'--lab requires --quotes')
    if args.publish:
        write_json(OUT,certificate())
    result = validate(read(OUT))
    print('Prior production bounds',result['proof']['cases'])
    print('Verified prior collateral slack >',result['proof']['minimum_slack'])
    for experiment in args.quotes or ():
        print(connect(experiment,result,args.lab))
