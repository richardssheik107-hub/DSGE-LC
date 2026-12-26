"""#502. Necessary worker and final-resource bounds at the unobserved parent."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_reverse as rev
from .record import ROOT, fingerprints, finish, private_directory, read, require

DOC = ROOT/'references/lc_evidence_delivery_budget_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*rev.FILES, *[ROOT/f for f in P['sources']], DOC, Path(__file__).resolve()]))
EPS, STATE = rev.EPS, rev.STATE
FIELDS = ('status','reason','reverse_status','worker_debt','worker_face','bond_price',
          'cost_floor','q_low','q_high','worker_ceiling','producer_floor','downstream_floor',
          'payroll_ceiling','other_ceiling','other_floor','cash_margin')


def costs_proved(m):
    """Cell costs exclude the common material change, which is paid once on Q."""
    p = m.p
    if not (min(m.A,m.c0.q,m.b,m.eta,p.alpha_q,p.al)>0. and 0.<m.e<1. and
            np.all(np.asarray(m.expo)==1.) and min(m.other)>0. and min(m.mix)>0. and
            min(m.cscale,m.chi,m.kR,m.kB,m.kI,m.k,m.u,m.xi,m.change,p.chi_j,p.congestion,
                p.adjustment_c,p.adjustment_q,p.storage_linear,p.storage_quadratic)>=0.):
        return False
    rate = m.c0.q/m.A
    mu = p.alpha_q*rate**m.b
    slopes = np.r_[m.slopes,mu*m.b/rate]
    # Completing the square gives mu*rate/(1+b) - mu**2/(2*slope).
    return bool(mu>0. and np.isfinite(slopes).all() and
                np.all(2.*rate*slopes >= (1.+m.b)*mu))


def cost_floor(m, state, r):
    p = m.p
    j, first, last = r['start'], r['queue_first'], r['queue_last']
    build = j*(r['pj_minus']+.5*p.chi_j*j+p.congestion*(first+last))
    build += .5*m.change*(j-last)**2
    order = .5*p.adjustment_c*(r['order']-r['old_order'])**2
    stock = r['free_stock']
    storage = p.storage_linear*(stock+m.e*r['due']/p.inventory_survival)
    storage += .5*p.storage_quadratic*stock**2
    return float(r['material_minus']*state[4]+build+order+storage)


def screen(p, cons, face, q, project_value, cost):
    """E33 and E35 imply a ceiling even when the worker debt floor binds."""
    share = p.labor_share
    gamma = np.asarray(p.gamma[:3])
    require(0.<share<1. and p.beta>0. and min(gamma)>0. and cons.shape==(16,3) and
            np.isfinite(cons).all() and np.all(cons>0.) and min(q,project_value)>0. and
            cost>=0. and np.isfinite([face,q,project_value,cost]).all(), 'Budget domain')
    # E16 and I's E35 bound q. Allow one further E35 residual for each owner.
    radius = EPS/project_value + EPS
    lo, hi = max(0.,q-radius), q+radius
    lower = max(0.,lo-EPS)
    moment = p.beta*np.mean(cons**(-gamma),axis=0)
    require(np.isfinite(moment).all() and min(moment)>0., 'Positive utility moments')
    worker, producer, downstream = (np.array([hi+EPS,lower,lower])/moment)**(1./gamma)
    # A negative face makes the lower bond price the favorable endpoint.
    funds = max(lo*face,hi*face)-p.debt_floors[0]
    available = (1.-share)*worker+funds
    required = producer+downstream+cost
    margin = available-share*required
    values = dict(q_low=lo,q_high=hi,worker_ceiling=worker,producer_floor=producer,
                  downstream_floor=downstream,payroll_ceiling=worker+funds,
                  other_ceiling=available/share,other_floor=required,cash_margin=margin)
    require(np.isfinite(list(values.values())).all(),'Finite resource limits')
    if margin < -EPS:
        status, reason = 'contradicted','insufficient_worker_budget'
    elif margin <= EPS:
        status, reason = 'ambiguous','near_worker_budget'
    else:
        status, reason = 'compatible','necessary_only'
    return dict({k:float(v) for k,v in values.items()},status=status,reason=reason)


def independent(t, x, u, reverse_result=None):
    """Keep #494 failures distinct from additional cash restrictions."""
    r = rev.reconstruct(t,x,u)
    if reverse_result is not None:
        require(all(reverse_result[k]==r[k] for k in rev.FIELDS),'Stale #494 result')
    out = dict.fromkeys(FIELDS)
    out['reverse_status'] = r['status']
    if r['status']!='compatible':
        return dict(out,status=r['status'],reason='reverse_'+r['reason'])
    m,p = t.m,t.m.p
    state = x[0]
    face = float(state[11])
    debt = rev.debt_branch(face,p.debt_floors[0])
    out.update(worker_debt=debt,worker_face=face,bond_price=r['bond_price'])
    if debt=='below_floor':
        return dict(out,status='contradicted',reason='worker_debt_below_floor')
    if min(state[4],*state[20:23])<=EPS or min(state[7],state[9],state[18])<0.:
        return dict(out,status='ambiguous',reason='near_physical_boundary')
    if not costs_proved(m):
        return dict(out,status='ineligible',reason='unsupported_cost_curvature')
    require(r['producer_debt']==r['downstream_debt']=='interior','I and D Euler equalities')
    cost = cost_floor(m,state,r)
    cons = m.positive_anchor[7:10]*np.exp(u[:,7:10])
    out.update(screen(p,cons,face,r['bond_price'],r['project_value'],cost),cost_floor=cost)
    return out


def positive(t, x, u, current, choice):
    """Audit the inequality chain with an actual parent before using it as a screen."""
    r = rev.positive(t,x,u,current,choice)
    result = independent(t,x,u,r)
    require(result['status']=='compatible','Known feasible #441 parent')
    p = t.m.p
    z = t.allocation(current,choice)
    cw,ci,cd,cf = z['consumption'][0]
    payroll = float(z['w'][0]*z['nw'][0])
    output = float(z['output'][0])
    nonworker = output-cw
    errors = [payroll+current[0,11]-cw-z['bond_price'][0]*x[0,11],
              payroll-z['w'][0]*x[0,4]/p.al-p.labor_share*output
              -(1.-p.labor_share)*z['p0'][0]*z['y0'][0]]
    slack = [current[0,11]-p.debt_floors[0], result['worker_ceiling']-cw,
             ci-result['producer_floor'],cd-result['downstream_floor'],
             nonworker-ci-cd-cf-result['cost_floor'],result['payroll_ceiling']-payroll,
             result['other_ceiling']-nonworker,nonworker-result['other_floor']]
    error = float(max(np.max(np.abs(errors)), -min(slack)))
    require(error<=EPS and min(cw,ci,cd,cf)>0.,'Labor income and real uses at known parent')
    return dict(result,replay_error=error)


def controls(study, version, ix, mode, cert, scan=False):
    engine = rev.original.s
    t = engine.system(study,ix,mode,version)
    folder = engine.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
    receipt, states, choices = engine.read_solution(t,folder,5)
    case = next(c for c in cert['cases'] if (c['ix'],c['mode'],c['depth'])==(ix,mode,5))
    require(case['passed'] and receipt['artifact']==case['artifact'],'Certified #441 tree')
    rows = []
    # The optional false-exclusion scan keeps only dynamic parent/child pairs.
    # Depth five has a terminal policy on layer five.
    for layer in range(4 if scan else 2):
        for node in range(8**layer):
            current, choice = states[layer][[node]], choices[layer][[node]]
            descendants = slice(8*node,8*(node+1))
            z = t.allocation(current,choice)
            signed = rev.original.verify.timed.transition(t,current,z)[0]
            rev.check(signed[1::2],states[layer+1][descendants],STATE,'Saved #441 descendants')
            rev.check(signed,t.m.successors(current,z)[0],STATE,'Both collateral signs')
            u = np.repeat(choices[layer+1][descendants],2,axis=0)
            trial = positive(t,signed,u,current,choice)
            rows.append(dict(ix=ix,mode=mode,layer=layer,node=node,**trial))
    return rows


def run(study, version, dest=None, scan=False):
    cert = rev.original.validate(read(rev.original.s.OUT))
    rows = [row for ix,mode in rev.parent.r.keys() for row in controls(study,version,ix,mode,cert,scan)]
    require(len(rows)==(2340 if scan else 36),'Complete dynamic #441 parent coverage')
    summary = dict(n=len(rows),status=dict(Counter(row['status'] for row in rows)),
                   max_error=max(row['replay_error'] for row in rows))
    record = dict(id=P['id'],controls=summary,sha256_lf=fingerprints(FILES))
    return finish(private_directory(dest),record,{'controls.csv':rows}) if dest else record


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--version',required=True,choices=['A','B'])
    cli.add_argument('--dest',type=Path)
    cli.add_argument('--scan',action='store_true',help='Check every parent with dynamic children')
    print('Positive controls',run(**vars(cli.parse_args()))['controls'])
