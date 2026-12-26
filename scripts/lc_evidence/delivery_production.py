"""#500. Necessary predecessor restrictions from production, independent of financial screens."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_reverse as rev
from .record import finish, fingerprints, private_directory, read, require, ROOT

DOC = ROOT/'references/lc_evidence_delivery_production_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*rev.FILES, *[ROOT/k for k in P['sources']], DOC, Path(__file__).resolve()]))
EPS, STATE = P['tolerance'], P['state_tolerance']
ROUTES = ('sc','mica','salt')


def screen(gaps):
    """All supplied margins are strictly positive or conservative tests of weak bounds."""
    require(np.isfinite(list(gaps.values())).all(),'Finite production margins')
    key = min(gaps,key=gaps.get)
    if gaps[key] < -EPS:
        return 'contradicted',key
    if gaps[key] <= EPS:
        return 'ambiguous','near_'+key
    return 'compatible','necessary_only'


def window(lower_open, lower_cap, upper_open, upper_cap):
    lo,hi = max(lower_open,lower_cap),min(upper_open,upper_cap)
    # Ties inherit the strict constraint. A closed singleton is not a rejection.
    return dict(toll_lower=float(lo),toll_upper=float(hi),
                toll_lower_closed=bool(lower_cap>lower_open),
                toll_upper_closed=bool(upper_cap<upper_open))


def dispatch_bounds(m,a,B,rho):
    """Invert own-route clearing at the smallest common increment allowed by old feed."""
    slots = a*m.other
    r0 = m.c0.q/m.A
    R = 1.+rho/m.kR
    low = np.r_[np.maximum(0.,m.feed0*(R-1.-B)/slots[:2]),0.]
    pressure = np.r_[rho,0.]
    h = max(pressure+m.slopes*(low-r0))
    floor = float(slots@np.minimum(m.usable,r0+(h-pressure)/m.slopes))
    return R,low,h,floor


def interval(m,state,rho,old_order):
    p = m.p
    Q,a,B = state[4],state[20:23],state[25:27]
    R,low,h,floor = dispatch_bounds(m,a,B,rho)
    d = 1.-p.depreciation
    w1,w2 = p.ramp_weights
    ceiling = (state[6]+w1*state[10])/d
    E = m.e*state[19]/p.inventory_survival
    lower_cap = Q-m.usable*(a@m.other)
    upper_cap = m.usable*m.ded*min(a)
    upper_open = min(m.tau*Q,Q-floor)
    bounds = window(m.tau*E,lower_cap,upper_open,upper_cap)
    history = window(m.tau*(E+(1.-m.e)*(1.-m.late)*old_order),lower_cap,upper_open,upper_cap)
    margins = dict(receipts=min(R),closing_feed=min(1.+B),rate_room=m.usable-max(low),
                   productive_ceiling=ceiling-max(a),toll_width=bounds['toll_upper']-bounds['toll_lower'])
    status,reason = screen(margins)
    margins['toll_width'] = history['toll_upper']-history['toll_lower']
    hstatus,hreason = screen(margins)
    return dict(status=status,reason=reason,history_status=hstatus,history_reason=hreason,
                history_lower=history['toll_lower'],history_lower_closed=history['toll_lower_closed'],
                **bounds,capacity_ceiling=float(ceiling),capacity_floor=float(ceiling-(1.-w2)*state[6]/d),
                arrival_sc=float(R[0]),arrival_mica=float(R[1]),own_floor=floor,
                h_floor=float(h),rate_room=float(m.usable-max(low)))


def independent(t,x,u,reverse_result=None):
    """Complete ordered root pairs only. The investment equation identifies producer SDF mass."""
    m,p=t.m,t.m.p
    z,y,_,weights,_,cost=rev.roots(t,x,u)
    state=x[0]
    require(len(p.ramp_weights)==2 and 0<p.depreciation<1 and
            0<p.ramp_weights[0]<=p.ramp_weights[1]<=1 and 0<m.e<1 and
            min(m.kR,m.kB,m.A,m.c0.q,m.usable,m.chi,m.cscale,m.ded,min(m.slopes),
                min(m.other),min(m.mix),min(m.feed0))>0.,'Positive production technology')
    rev.check(m.expo,1.,STATE,'Same marginal material exposure')
    rev.check(m.other+m.ded*m.mix,m.shares,STATE,'Dedicated slots')
    rev.check(m.mix.sum(),1.,STATE,'Toll routing')
    rev.check(m.feed0,m.other[:2]*m.c0.q,STATE,'Months of steady own use')
    rev.check(z['raw_rho'],m.kR*u[:,22:24],STATE,'Receipt controls')
    rev.check(z['raw_loss'],0.,STATE,'No external feed event')
    result = dict.fromkeys(('status','reason','history_status','history_reason','history_lower',
        'history_lower_closed','toll_lower','toll_upper','toll_lower_closed','toll_upper_closed',
        'capacity_ceiling','capacity_floor','arrival_sc','arrival_mica','own_floor','h_floor',
        'rate_room','discount','pressure_sc','pressure_mica','future_sc','future_mica',
        'future_salt','anchor_error','equal_feed_gap','equal_feed_status','anchor_status'))
    result.update(equal_feed_status='ineligible',anchor_status='ineligible')
    old = (state[19]-(1.-m.late)*state[5])/m.late
    w=weights[:,0]
    value=w@y[:,13]
    marginal=cost[1]+p.chi_j*state[8]+p.congestion*(state[9]+state[7])+m.change*(state[8]-state[7])
    status,reason=screen(dict(positive_history=min(*state[4:11],state[19],*state[20:23],old),
                              project_cost=marginal,project_value=value))
    if status!='compatible':
        return dict(result,status=status,reason=reason,history_status=status,history_reason=reason)
    D=marginal/value
    # This is a mass, even if a binding producer debt constraint prevents pricing a bond.
    if reverse_result is not None and reverse_result['bond_price'] is not None:
        require(reverse_result['producer_debt']=='interior','Point bond inversion requires interior producer')
        rev.check(D,reverse_result['bond_price'],STATE,'Consistent producer mass')
    rho=D*(w@(m.kR*u[:,22:24]))-m.kB*state[25:27]
    Kplus=state[6]+state[9:11]@p.ramp_weights
    G=D*(w@(m.chi*(y[:,19:22]-state[20:23])/Kplus))
    require(np.isfinite(np.r_[D,rho,G]).all(),'Finite producer moments')
    result.update(interval(m,state,rho,old),discount=float(D),pressure_sc=float(rho[0]),
                  pressure_mica=float(rho[1]),**{'future_'+k:float(v) for k,v in zip(ROUTES,G,strict=True)})
    # If opening feed stocks match, common slopes and equal hours force equal pressure.
    if (state[20]==state[21] and state[25]==state[26] and m.slopes[0]==m.slopes[1]):
        gap=float((rho[0]-rho[1])/m.kR)
        result.update(equal_feed_gap=gap,equal_feed_status='contradicted' if abs(gap)>EPS else 'compatible')
    idx=[4,5,6,7,8,9,10,19,20,21,22,25,26]
    if np.array_equal(state[idx],t.center[idx]) and not state[25:27].any():
        # At the production anchor, the unconstrained own rates equal r0 and old hours equal a.
        r0=m.c0.q/m.A
        mu=p.alpha_q*r0**m.b
        require(r0<m.usable and np.allclose(state[20:23],m.A,rtol=0.,atol=STATE),'Slack reference rates')
        rev.check(m.cscale*(m.A/Kplus)**(m.eta-1),mu*r0*m.b/(1.+m.b),STATE,'Reference activation')
        rev.check(m.ded,m.tau*state[19]*(1.-m.e+m.e/p.inventory_survival)/state[4],STATE,'Reference toll')
        gap=float(max(np.max(abs(rho)),np.max(abs(G))))
        result.update(anchor_error=gap,anchor_status='contradicted' if gap>EPS else 'compatible')
    return result


def recover(m,state,result,T,Y,psi):
    """Conditional replay given toll flow, old second ramp and toll rents. Strict total own slack."""
    p=m.p
    a=state[20:23]
    slots=m.other*a
    d=1.-p.depreciation
    K=result['capacity_ceiling']-(1.-p.ramp_weights[1])*Y
    rho=np.array([result['pressure_sc'],result['pressure_mica'],0.])
    G=np.array([result['future_'+k] for k in ROUTES])
    r0=m.c0.q/m.A
    demand=state[4]-T
    lower,upper=result['h_floor'],max(rho+m.slopes*(m.usable-r0))
    require(K>max(a) and result['own_floor']<demand<m.usable*slots.sum(),'Interior replay support')
    def rate(h):
        return np.minimum(m.usable,r0+(h-rho)/m.slopes)
    for _ in range(60):
        h=(lower+upper)/2.
        if slots@rate(h)<demand:
            lower=h
        else:
            upper=h
    h=(lower+upper)/2.
    own=rate(h)
    lam=np.maximum(0.,h-rho-m.slopes*(m.usable-r0))
    R=np.array([result['arrival_sc'],result['arrival_mica']])
    B=state[25:27]-R+slots[:2]*own[:2]/m.feed0
    mu=p.alpha_q*r0**m.b
    def entry(z,s):
        return -mu*r0*m.b/(1.+m.b)+.5*s*(r0**2-z**2)
    benefit=m.other*(entry(own,m.slopes)-m.usable*lam)
    benefit+=m.ded*m.mix*(entry(T/(a*m.ded),mu*m.b/r0)-m.usable*psi)
    previous=a+K/m.chi*(benefit/m.shares+m.cscale*(a/K)**(m.eta-1)-G)
    earlier_ceiling=(state[6]/d-(1.-p.ramp_weights[0])*Y)/d
    return R,B,K,previous,lam,slots*own,earlier_ceiling


def positive(t,x,u,current,choice):
    r=rev.positive(t,x,u,current,choice)
    result=independent(t,x,u,r)
    require(result['status']==result['history_status']=='compatible','Known feasible production parent')
    z=t.allocation(current,choice)
    T,Y=z['toll'][0],current[0,10]
    R,B,K,A,lam,own,earlier=recover(t.m,x[0],result,T,Y,z['mult'][0,3:])
    require(result['history_lower']-EPS<=T<=result['toll_upper']+EPS and
            result['capacity_floor']-EPS<=K<=result['capacity_ceiling']+EPS and
            min(A)>0. and max(A)<earlier+EPS,'Known parent inside all outer bounds')
    tons=np.array([z['q_'+k][0]-z['toll_'+k][0] for k in ROUTES])
    errors=np.r_[R-z['raw_buy'][0],B-current[0,25:27],K-z['capacity'][0],A-current[0,20:23],
                 lam-z['mult'][0,:3],own-tons]
    err=float(max(abs(errors)))
    require(err<=EPS,'Replay purchased quantities, feed, productive capacity, prior hours and dispatch')
    return dict(result,replay_error=err,lower_gap=float(T-result['history_lower']),
                upper_gap=float(result['toll_upper']-T),binding=bool(np.min(z['space'])<=EPS))


def controls(study,version,ix,mode,cert):
    engine=rev.original.s
    t=engine.system(study,ix,mode,version)
    folder=engine.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
    receipt,states,choices=engine.read_solution(t,folder,5)
    case=next(c for c in cert['cases'] if (c['ix'],c['mode'],c['depth'])==(ix,mode,5))
    require(case['passed'] and receipt['artifact']==case['artifact'],'Certified #441 tree')
    rows=[]
    for layer in (0,1):
        for node in range(8**layer):
            current,choice=states[layer][[node]],choices[layer][[node]]
            descendants=slice(8*node,8*(node+1))
            z=t.allocation(current,choice)
            signed=rev.original.verify.timed.transition(t,current,z)[0]
            rev.check(signed[1::2],states[layer+1][descendants],STATE,'Saved #441 descendants')
            rev.check(signed,t.m.successors(current,z)[0],STATE,'Both collateral signs')
            u=np.repeat(choices[layer+1][descendants],2,axis=0)
            rows.append(dict(ix=ix,mode=mode,layer=layer,node=node,**positive(t,signed,u,current,choice)))
    return rows


def run(study,version,dest):
    cert=rev.original.validate(read(rev.original.s.OUT))
    rows=[row for ix,mode in rev.parent.r.keys() for row in controls(study,version,ix,mode,cert)]
    require(len(rows)==36,'Four reference trees and nine dynamic parents each')
    summary=dict(n=len(rows),status=dict(Counter(row['status'] for row in rows)),
                 history_status=dict(Counter(row['history_status'] for row in rows)),
                 binding_parents=sum(row['binding'] for row in rows),
                 min_lower_gap=min(row['lower_gap'] for row in rows),
                 min_upper_gap=min(row['upper_gap'] for row in rows),
                 max_error=max(row['replay_error'] for row in rows))
    record=dict(id=P['id'],controls=summary,sha256_lf=fingerprints(FILES))
    return finish(private_directory(dest),record,{'controls.csv':rows})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--version',required=True,choices=['A','B'])
    cli.add_argument('--dest',required=True,type=Path)
    print('Positive controls',run(**vars(cli.parse_args()))['controls'])
