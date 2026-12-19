"""Conditional predecessor output limits, with exact certificates for the original model."""
import argparse
from pathlib import Path

import numpy as np

from model.dsge.parameters import Parameters
from model.dsge.state import effective_capacity
from . import pre_state as prev
from .record import (HERE, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require)

au, rp, ec = prev.au, prev.rp, prev.ec
r = ec.rat
SCOPE = HERE/'pre_capacity_scope.json'
PLAN = read(SCOPE)
FILES = [*prev.FILES,prev.OUT,SCOPE,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_pre_capacity_20261220.json'


def price8(omega, w0, c, d, x):
    """E03, E04, E34 and CES price index. Raise to the eighth power for exact arithmetic."""
    return (r(.15)**8 * (r(1.8)*omega**2)**20 * (r(.6)/w0)**12
            * c**2 * (1+x)**16 / (x**40*d**5))


def conditions():
    p = Parameters().validate()
    ec.certify()  # In particular, omega in [.338,.362], w0 in [.61,.658], m>.19.
    require((p.construction_lag,p.ramp_weights,p.depreciation,p.inventory_survival,p.adjustment_q,
             p.storage_linear,p.alpha_q,p.nu_q,p.adjustment_c,p.gamma[0],p.debt_floors[0])==
            (3,(.45,.80),.03,.99,.15,.02,.8,2.,.15,1.,-.5),'Derive anew if the economy changes')
    require(PLAN['cuts']==dict(sibling_x=.535,parent_x=.51,F_min=.555,K_now=.69,K_previous=.69,
            K_two_back=.71),'Certificate assumptions')
    # For the stationary inherited plant fix a conservative rectangle around the actual
    # levels. Derive upper bounds on inherited effective capacity two dates backwards.
    dep = 1-r(p.depreciation)
    M = r(.65954)
    late = r(.02040)
    prior = (M+r(.45)*late)/dep
    earlier = M/dep**2
    require(prior<r(.69) and earlier<r(.71),'Unobserved older queues')
    return dict(previous_ceiling=float(prior),earlier_ceiling=float(earlier),
                mature_cap=float(M),late_cap=float(late))


def certify(spec):
    U,c,q0,floor,v = map(r,spec)
    require(0<q0<r(.69)<=U and r(.09)<c<min(q0,U) and floor>0 and v>0,'Conditional bounds')
    margins = {}
    def positive(key,x):
        require(x>0, key)
        margins[key] = float(x)
    # (1) A first upward crossing in C cannot be optimal.
    d = U-c
    x = r(PLAN['cuts']['sibling_x'])
    theta = x/(1+x)
    positive('flexible_weight',1-2*d/(3*c))
    positive('high_x_labor',1-(U/5+(1-r(.4)*theta)*v)*v)
    positive('high_x_price',r(.15)*r(.61)*x*(1+x)*v/d-floor)
    positive('low_x_price_ratio',price8(r(.338),r(.658),c,d,x)/floor**8-1)
    # For every successor C_new <= future K + alpha*I <= U + (D-d_actual).
    # The resulting upper bound for marginal procurement payoff is affine.
    for lab,t in [('zero',r(0)),('full',d)]:
        positive('negative_procurement_'+lab, floor*(1-2*t/(3*c))-r(.15)*(2*d-t))
    # (2) With commitment <= c and zero closing inventory, high production implies
    # flexible uptake at least q0-c. Test wages on both sides of a fixed x cutoff.
    z = r(PLAN['cuts']['parent_x'])
    gap = q0-c
    a = r(.15)*(r(.69)-q0)/(r(.99)*r(.555))
    base = r(.19)+r(.8)*(q0/r(.69))**2+r(.15)*(q0-r(.71))
    def lower(w):
        return (w/5+base-r(.02)*a)/(1+a)
    wage1 = r(.61)*(1+z)**2
    wage2 = r(.658)*(1+z)**2
    P8 = price8(r(.362),r(.61),c,gap,z)
    positive('supply_floor',lower(wage1))
    positive('high_x_separation',1-P8/lower(wage1)**8)
    coef = r(.15)*z/(1+r(.60)*z)/gap
    for lab,w in [('min',r(.61)),('max',wage2)]:
        # The labor-derived upper bound minus the production floor is convex.
        # At each endpoint move the root to one side and square only after a sign test.
        h = lower(w)/coef+w*q0/5-r(.25)
        positive('root_sign_'+lab,h)
        positive('low_x_separation_'+lab,h*h-r(.25)**2-w*w)
    dep = r(.97)
    lag = 2
    while r(.65954)/dep**lag<=U:
        lag += 1
    require(lag>2 and r(.65954)/dep**(lag-1)<=U,'Lag support')
    return dict(U=float(U),C_cap=float(c),Q_limit=float(q0),price_floor=float(floor),
                v_floor=float(v),margins=margins,lag=lag,earliest_date=lag+4,
                high_x_supply_min=float(lower(wage1)),high_x_demand_max=float(P8)**(1/8),
                low_x_supply_at_max_w=float(lower(wage2)),
                low_x_demand_at_max_w=float(coef)*(0.25+(.25**2+float(wage2)**2)**.5-float(wage2*q0)/5))


def implication(predecessor):
    envelope = conditions()
    h = predecessor['anchor']
    require(h['K']<=.69 and h['W']<=0 and h['F']>=.555 and h['C']<.09 and
            .21820<=h['Q']<=.21821,'Anchor support')
    result = []
    for spec in PLAN['certificate']:
        item = certify(spec)
        q = r(item['Q_limit'])
        ids = []
        for i,(v,_) in enumerate(prev.PLAN['ratios']):
            if r(v)*r(.21820)>=q:
                ids.append(i)
            else:
                require(r(v)*r(.21821)<q,'Ambiguous classification under rounding')
        item.update(excluded_ids=ids,relative=item['Q_limit']/h['Q'])
        result.append(item)
    return envelope,result

def observed(a,tapes,p,kind,block):
    """Check accounting in input histories. Never use a sample maximum as a theorem."""
    z = au.table(a)
    rows,t = tapes.shape
    def column(k):
        return z[k].reshape(rows,t)
    def top(v):
        return np.max(v,axis=1)
    require(np.array_equal(column('draw'),tapes) and not np.any(column('I'))
            and np.all(column('accepted')==1) and t>1,'Complete timelines, zero inventory')
    # Each trajectory starts at Iprev=0. Thus A on these trajectories equals K.
    P,Q,C,K,F = [column(k) for k in ('P','Q','C','K_e','F')]
    d,previous = column('flexible'), column('state5')
    omega = column('omega')
    T = P*d
    theta = T/(.15*column('output'))
    require(np.all((theta>0)&(theta<1)),'CES shares')
    x = theta/(1-theta)
    w0 = 1.5*(1-omega)**2
    w = w0*(1+x)**2
    v = column('output')/w
    N = Q/5+(1-.4*theta)*v
    calc = .15*(1.8*omega**2*(.60/w0)**.60*previous**.1)**2.5*x**(-5)*(1+x)**2*d**(-.625)
    wage = top(abs(w[:,:-1]/N[:,:-1]-w[:,:-1]*N[:,:-1]-column('state11')[:,:-1]
                   +column('bond_price')[:,:-1]*column('state11')[:,1:]))
    # Use the actual date-specific coefficients in the E09-E22-E24 lower bound.
    cost = w/5+column('m')+.80*(Q/K)**2+.15*(Q-column('state4'))
    scale = .15*np.maximum(K[:,1:]-Q[:,:-1],0)/(.99*F[:,:-1])
    floor = (cost[:,:-1]-.02*scale)/(1+scale)
    slack = np.min(P[:,:-1]-floor,axis=1)
    price = top(abs(calc-P))
    require(max(max(price),max(wage),-min(slack))<rp.PLAN['raw'],'Direct archived algebra')
    return [dict(kind=kind,block=block,path=j,n=t,A_peak=float(K[j].max()),
                 C_peak=float(C[j].max()),Q_peak=float(Q[j].max()),
                 price_error=float(price[j]),wage_error=float(wage[j]),supply_slack=float(slack[j]))
            for j in range(rows)]


def aggregate(items):
    require(items,'No trajectories')
    return dict(n=len(items),visits=sum(x['n'] for x in items),
                maxima={k:max(x[k] for x in items) for k in
                        ('A_peak','C_peak','Q_peak','price_error','wage_error')},
                supply_slack=min(x['supply_slack'] for x in items),
                above=[sum(x['A_peak']>u[0] for x in items) for u in PLAN['certificate']])


def validate(rec):
    check_hashes(rec,FILES)
    src = prev.validate(read(prev.OUT))
    envelope,result = implication(src)
    z = rec['summary']
    require(rec['scope']==PLAN and z['policy']==src['policy'] and z['signature']==src['signature']
            and envelope==z['plant'] and result==z['conditions'], 'Analytic results and source identity')
    coverage = z['paths']
    groups = z['groups']
    known = au.validate(read(au.OUT))
    require({k:v['n'] for k,v in groups.items()}==known['paths']
            and coverage['visits']==src['visits']['paths']['n']
            and coverage['n']==sum(t['n'] for t in groups.values())
            and coverage['visits']==sum(t['visits'] for t in groups.values()), 'Path coverage')
    require(coverage['above']==[sum(v['above'][j] for v in groups.values()) for j in range(len(result))]
            and max(coverage['maxima']['price_error'],coverage['maxima']['wage_error'],
                    -coverage['supply_slack'])<rp.PLAN['raw'],'Archived verification')
    for k,v in coverage['maxima'].items():
        require(v==max(row['maxima'][k] for row in groups.values()),'Group totals')
    require(0<z['mature']<=envelope['mature_cap'] and 0<z['late']<=envelope['late_cap']
            and z['stationary_error']<prev.TOL,'Plant bounds')
    return z


def run(base,root,out):
    sig = fingerprints(FILES)
    src = prev.validate(read(prev.OUT))
    envelope,result = implication(src)
    m,info,idx = au.header(base,root,rp.HB)
    s = m.unpack_state(m.base)
    p = m.p
    require(info['weights']==src['policy'] and digest(root/rp.HB/'index.json')==src['signature']
            and prev.header(m)==src['anchor'] and effective_capacity(s,p)==src['anchor']['K'],
            'Policy, archive and current plant')
    dep = 1-p.depreciation
    stationary_error = float(max(abs(s.mature-dep*(s.mature+s.ramp[-1])),
                  abs(s.ramp[1]-dep*s.ramp[0]),abs(s.ramp[0]-s.construction[0]),
                  abs(s.construction[0]-s.construction[1]),abs(s.construction[1]-m.c0.investment)))
    table = []
    for k,g,seed,tapes in rp.benchmark():
        a,_,fail = au.read_part(root/rp.HB,idx,k,g,seed,tapes,[])
        data = a[au.table(a)['branch']==-1]
        require(not fail and au.timeline(m,data,tapes)<prev.TOL,'Original path alignment')
        table.extend(observed(data,tapes,p,k,g))
    groups = {k:aggregate([v for v in table if v['kind']==k]) for k in sorted({v['kind'] for v in table})}
    summary = dict(policy=src['policy'],signature=src['signature'],plant=envelope,
                 mature=float(s.mature),late=float(s.ramp[-1]),stationary_error=stationary_error,
                 conditions=result,paths=aggregate(table),groups=groups)
    rec = dict(summary=summary,sha256_lf=sig,scope=PLAN)
    validate(rec)
    return finish(private_directory(out),rec,{'timelines.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','out'):
        cli.add_argument('--'+key,type=Path)
    args = vars(cli.parse_args())
    require(all(args.values()) or not any(args.values()),'Full inputs or none')
    z = validate(run(**args) if args['base'] else read(OUT))
    print(z['paths'])
    print([(v['U'], v['Q_limit'], v['lag'], v['excluded_ids']) for v in z['conditions']])
