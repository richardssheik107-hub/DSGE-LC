"""#505. Recover the previous worker bond face at each #504 market candidate."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_prior_resource as resource
from .record import ROOT, finish, fingerprints, private_directory, read, require

rev = resource.rev
DOC = ROOT/'references/lc_evidence_delivery_wealth_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*resource.FILES,*[ROOT/f for f in P['sources']],DOC,Path(__file__).resolve()]))
EPS,STATE = P['tolerance'],P['state_tolerance']
OPEN = ('negative_open','positive_open','initial')
HISTORY = ('negative','positive')
MARKET = ('wage','output','sales','spot')


def bound(gap):
    require(np.isfinite(gap),'Finite worker bond margin')
    if gap < -EPS:
        return 'contradicted'
    return 'ambiguous' if gap<=EPS else 'compatible'


def intersection(statuses):
    if 'contradicted' in statuses:
        return 'contradicted'
    return 'compatible' if all(s=='compatible' for s in statuses) else 'ambiguous'


def union(statuses):
    """No missing, ambiguous or ineligible market can supply a new exclusion."""
    if all(s=='ineligible' for s in statuses):
        return 'ineligible'
    return resource.union(statuses)


def face(p,Q,bond,price,cw,market,history):
    """Worker labor earnings only. q multiplies the new bond purchase."""
    result = dict(face_status='ineligible',clearing_status='ineligible',
                  ceiling_status='ineligible',old_face=None,payroll=None,expenditure=None,
                  floor_gap=None,ceiling_gap=None,payroll_error=None)
    if not all(k in market for k in MARKET):
        require(not any(k in market for k in MARKET),'Incomplete #504 market candidate')
        return result
    w,Y,S,spot = [market[k] for k in MARKET]
    require(np.isfinite([Q,bond,price,cw,w,Y,S,spot]).all() and
            min(Q,price,cw,w,Y,S,spot)>0.,'Finite positive worker budget inputs')
    revenue = spot*S/p.alpha_s
    wage_bill = w*Q/p.al+Y-(1.-p.labor_share)*revenue
    total = cw+price*bond
    opening = total-wage_bill
    payroll = w*(w/(p.labor_weight*cw**p.gamma[0]))**(1./p.labor_elasticity_power)
    error = abs(payroll-wage_bill)
    if not np.isfinite(error) or error>EPS:
        return dict(result,face_status='ambiguous',
                    clearing_status='ambiguous' if history else 'ineligible',
                    payroll_error=float(error) if np.isfinite(error) else None)
    floor_w,floor_i,floor_d = p.debt_floors
    low = opening-floor_w
    result.update(old_face=float(opening),payroll=float(wage_bill),expenditure=float(total),
                  payroll_error=float(error),floor_gap=float(low),face_status=bound(low))
    if history:
        high = -floor_i-floor_d-opening
        result.update(ceiling_gap=float(high),ceiling_status=bound(high),
                      clearing_status=intersection([bound(low),bound(high)]))
    return result


def joint(market,row,history):
    """The branch must satisfy both resource and wealth restrictions at the same wage."""
    prior = market['status']
    if prior=='contradicted':
        return 'contradicted','resource_excluded'
    if row['face_status']=='ineligible':
        return 'ambiguous','missing_candidate'
    if row['old_face'] is None:
        return 'ambiguous','payroll_precision'
    if row['face_status']=='contradicted':
        return 'contradicted','worker_below_floor'
    if history and row['ceiling_status']=='contradicted':
        return 'contradicted','worker_above_ceiling'
    if prior!='compatible':
        return 'ambiguous','resource_unresolved'
    if row['face_status']=='ambiguous':
        return 'ambiguous','near_worker_floor'
    if history and row['ceiling_status']=='ambiguous':
        return 'ambiguous','near_worker_ceiling'
    return 'compatible','necessary_only'


def combine(branches,keys):
    status = union([branches[k]['status'] for k in keys])
    reasons = {branches[k]['reason'] for k in keys}
    return status,next(iter(reasons)) if len(reasons)==1 else 'alternative_news'


def independent(t,x,u,resource_result=None):
    """Pass a #504 result optionally; stale, unordered or incomplete inputs are rejected."""
    source = resource.independent(t,x,u)
    if resource_result is not None:
        require(source==resource_result,'Stale #504 resource result')
    values = source['branches']
    if not values:
        return dict(status=source['status'],reason='resource_prerequisite',
                    history_status=source['history_status'],history_reason='resource_prerequisite',
                    resource_status=source['status'],resource_history_status=source['history_status'],
                    face_status='ineligible',clearing_status='ineligible',branches={})
    require(set(values)==set(OPEN+HISTORY),'All #504 branches')
    p = t.m.p
    price = rev.reconstruct(t,x,u)['bond_price']
    # Independent log-domain CRRA calculation from worker consumption in the 16 successor states.
    log_c = np.log(t.m.positive_anchor[7])+u[:,7]
    log_moment = np.logaddexp.reduce(-p.gamma[0]*log_c)-np.log(16.)
    cw = np.exp((np.log(price/p.beta)-log_moment)/p.gamma[0])
    rev.check(cw,source['consumption'][0],STATE,'Worker Euler and timing')
    branches = {}
    for name,market in values.items():
        history = name in HISTORY
        row = face(p,x[0,4],x[0,11],price,cw,market,history)
        status,reason = joint(market,row,history)
        branches[name] = dict(row,status=status,reason=reason,resource_status=market['status'])
    status,why = combine(branches,OPEN)
    hist,detail = combine(branches,HISTORY)
    return dict(status=status,reason=why,history_status=hist,history_reason=detail,
                resource_status=source['status'],resource_history_status=source['history_status'],
                face_status=union([branches[k]['face_status'] for k in OPEN]),
                clearing_status=union([branches[k]['clearing_status'] for k in HISTORY]),
                price=float(price),worker_consumption=float(cw),branches=branches)


def positive(t,x,u,current,choice):
    m,p = t.m,t.m.p
    z = t.allocation(current,choice)
    result = independent(t,x,u)
    old = current[0]
    sign = (old[0]-old[23])/(m.now*m.primitive[0])
    name = next(k for k,i in resource.SIGNS if abs(i-sign)<=STATE)
    v = result['branches'][name]
    require(result['status']==v['status']=='compatible','Known worker balance and market')
    observed = rev.direct.independent(m,current,choice)
    wage = z['w'][0]
    payroll = wage*(z['q'][0]/p.al+z['nd'][0]+z['y0'][0]/p.a0)
    cost = observed['cons'][0,0]+observed['bp'][0]*observed['balances'][0,0]
    errors = [result['price']-observed['bp'][0],result['worker_consumption']-observed['cons'][0,0],
              v['old_face']-old[11],v['payroll']-payroll,v['expenditure']-cost,
              v['payroll_error'],cost-old[11]-payroll,v['floor_gap']-(old[11]-p.debt_floors[0])]
    if name!='initial':
        open_case = result['branches'][name+'_open']
        require(open_case['status']=='compatible' and v['clearing_status']=='compatible',
                'Both signed predecessor variants')
        errors.extend(open_case[k]-v[k] for k in ('old_face','payroll','expenditure','floor_gap'))
        financial = -old[11:14].sum()
        corporate = old[12:14]-p.debt_floors[1:3]
        require(financial>=-EPS and min(corporate)>=-EPS,'Previous faces before futures settlement')
        errors.append(v['ceiling_gap']-financial-corporate.sum())
    maximum = float(max(abs(np.array(errors))))
    require(maximum<=EPS,'Known worker face and earlier clearing decomposition')
    return dict(branch=name,max_error=maximum,**v)


def controls(study,version,ix,mode,cert):
    engine = rev.original.s
    t = engine.system(study,ix,mode,version)
    folder = engine.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
    receipt,states,choices = engine.read_solution(t,folder,5)
    case = next(c for c in cert['cases'] if (c['ix'],c['mode'],c['depth'])==(ix,mode,5))
    require(case['passed'] and receipt['artifact']==case['artifact'],'Certified #441 tree')
    rows = []
    for layer in (0,1):
        for node in range(8**layer):
            current,choice = states[layer][[node]],choices[layer][[node]]
            descendants = slice(8*node,8*(node+1))
            z = t.allocation(current,choice)
            signed = rev.original.verify.timed.transition(t,current,z)[0]
            rev.check(signed[1::2],states[layer+1][descendants],STATE,'Saved #441 descendants')
            rev.check(signed,t.m.successors(current,z)[0],STATE,'Both collateral signs')
            u = np.repeat(choices[layer+1][descendants],2,axis=0)
            rows.append(dict(ix=ix,mode=mode,layer=layer,node=node,**positive(t,signed,u,current,choice)))
    return rows


def run(study,version,dest):
    cert = rev.original.validate(read(rev.original.s.OUT))
    rows = [row for ix,mode in rev.parent.r.keys() for row in controls(study,version,ix,mode,cert)]
    histories = [row for row in rows if row['branch']!='initial']
    require(len(rows)==36 and len(histories)==32,'All known initial and dynamic predecessors')
    summary = dict(n=len(rows),branches=dict(Counter(row['branch'] for row in rows)),
                   face_status=dict(Counter(row['face_status'] for row in rows)),
                   clearing_status=dict(Counter(row['clearing_status'] for row in histories)),
                   min_floor_gap=min(row['floor_gap'] for row in rows),
                   min_ceiling_gap=min(row['ceiling_gap'] for row in histories),
                   max_error=max(row['max_error'] for row in rows))
    record = dict(id=P['id'],controls=summary,sha256_lf=fingerprints(FILES))
    return finish(private_directory(dest),record,{'controls.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--version',required=True,choices=['A','B'])
    cli.add_argument('--dest',required=True,type=Path)
    print('Positive controls',run(**vars(cli.parse_args()))['controls'])
