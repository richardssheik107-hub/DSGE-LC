"""#496. Project the predecessor's free-stock and price restrictions onto collateral."""
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import delivery_reverse as rev
from .record import ROOT, fingerprints, finish, private_directory, read, require

DOC = ROOT/'references/lc_evidence_delivery_collateral_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*rev.FILES, *[ROOT/f for f in P['sources']], DOC, Path(__file__).resolve()]))
EPS, STATE = rev.EPS, rev.STATE
PRICE = ('stock_lower','stock_lower_closed','stock_upper','spot_inf','spot_inf_closed',
         'spot_sup','spot_sup_closed')
SCREEN = (*PRICE,'slack_sup','status','reason')
FIELDS = ('reverse_status','stock_branch','z3_minus','kappa_minus','bond_F','position_F',
          'collateral_cap','physical_floor','unassigned_upper',*SCREEN,
          *('physical_'+f for f in SCREEN))


def envelope(raw, nmax, curvature, available, share, survival, rush, corner, floor=None):
    """Exact endpoint logic for the supplied numeric inputs, including flat pieces.

    available = Q-I-R. Optional floor imposes J > floor. None means no
    additional physical restrictions. H is open in both inventory regimes.
    """
    L, N, k, A, d, a, u = (Fraction(float(v)) for v in
                           (raw,nmax,curvature,available,share,survival,rush))
    require(k>0 and N>0 and a>0 and 0<d<1 and u>=0, 'Price projection domain')
    lo, hi = max(0,L) if not corner else 0, L+N/k
    closed = corner or L<0
    if floor is not None and Fraction(float(floor))>=lo:
        lo, closed = Fraction(float(floor)), False
    if hi<=lo:
        return None
    switch = d*A/((1-d)*a)
    points = sorted({lo,hi,*(j for j in (L,switch) if lo<j<hi)})
    # Midpoints only test attainability on a flat piece. They add no extrema.
    samples = points+[(b+c)/2 for b,c in zip(points,points[1:])]
    low, high = [], []
    for j in samples:
        fee = d*u*max(0,d*A-(1-d)*a*j)
        price = max(0,k*(j-L))+fee
        included = (lo<j or closed) and j<hi and j>L
        low.append((price,included))
        high.append((N+fee,False) if corner else (price,included))
    lower = min(v for v,_ in low)
    upper = max(v for v,_ in high)
    return dict(stock_lower=float(lo),stock_lower_closed=closed,stock_upper=float(hi),
                spot_inf=float(lower),spot_inf_closed=(lower,True) in low,
                spot_sup=float(upper),spot_sup_closed=(upper,True) in high)


def screen(bounds, assets, rate):
    """Strict intersection in collateral units, well-defined even at h_F=0."""
    require(rate>=0 and np.isfinite([assets,rate]).all(), 'Finite collateral inputs')
    slack = float(assets-rate*bounds['spot_inf'])
    require(np.isfinite(slack),'Finite supremum of collateral slack')
    if slack < -EPS:
        status, reason = 'contradicted','no_positive_collateral_slack'
    elif slack <= EPS:
        status, reason = 'ambiguous','near_collateral_boundary'
    else:
        status, reason = 'compatible','necessary_only'
    return dict(bounds,slack_sup=slack,status=status,reason=reason)


def independent(t, x, u, reverse_result=None):
    """Check #494 inputs. Main fields use E24 and collateral, physical_* adds shipment tests."""
    r = rev.reconstruct(t,x,u)
    if reverse_result is not None:
        require(all(reverse_result[f]==r[f] for f in rev.FIELDS),'Stale #494 result')
    out = dict.fromkeys(FIELDS)
    out.update(reverse_status=r['status'],stock_branch=r['stock_branch'])
    if r['status']!='compatible':
        for prefix in ('','physical_'):
            out[prefix+'status'] = r['status']
            out[prefix+'reason'] = 'reverse_'+r['reason']
        return out

    m,p = t.m,t.m.p
    rho, sigma = p.shock_persistence[3], p.shock_scales[3]
    require(rho!=0 and sigma>0 and p.collateral_bar>0 and 0<m.e<1, 'Recoverable collateral law')
    lag = (x[:,3]-sigma*rev.SIGNS[:,3])/rho
    rev.check(lag,lag[0],STATE,'Same predecessor collateral shock for every sign')
    kappa = float(p.collateral_bar*np.exp(lag[0]))
    require(np.isfinite(kappa) and kappa>0,'Positive predecessor collateral requirement')
    state = x[0]
    face, position = -float(state[11:14].sum()), -float(state[14:16].sum())
    q = r['bond_price']
    assets, rate = q*face, kappa*abs(position)
    require(rate>0 or position==0,'Collateral product underflow')
    out.update(z3_minus=float(lag[0]),kappa_minus=kappa,bond_F=face,position_F=position,
               collateral_cap=None if position==0 else assets/rate)

    I, a, d, k = r['free_stock'], p.inventory_survival, m.share, m.kI
    corner = r['stock_branch']=='corner'
    available = float(state[4]-m.e*state[19]/a-I)
    raw = I+(p.storage_linear+p.storage_quadratic*I-q*r['stock_return'])/k
    args = (raw,r['net_spot_upper'],k,available,d,a,m.u,corner)
    bounds = envelope(*args)
    require(bounds is not None and bounds['stock_lower_closed']==r['stock_lower_closed'],
            'Same inventory regime as #494')
    for name in ('stock_lower','stock_upper'):
        rev.check(bounds[name],r[name],STATE,'Same inventory interval as #494')
    out.update(screen(bounds,assets,rate))

    fresh = (1.-m.e)*(1.-m.late)*r['old_order']
    unassigned = available+I-fresh
    floor = (max(fresh,m.tau*fresh/(1.-d))-available)/a
    out.update(physical_floor=float(floor),unassigned_upper=float(unassigned))
    gap = min(unassigned,bounds['stock_upper']-floor)
    if gap < -EPS:
        extra = dict(status='contradicted',reason='empty_shipment_window')
    elif gap <= EPS:
        extra = dict(status='ambiguous',reason='near_shipment_boundary')
    else:
        extra = screen(envelope(*args,floor=floor),assets,rate)
    out.update({'physical_'+key:value for key,value in extra.items()})
    return out


def positive(t, x, u, current, choice):
    """Compare the projected bounds and reconstructed signs with a known dynamic parent."""
    r = rev.positive(t,x,u,current,choice)
    result = independent(t,x,u,r)
    require(result['status']==result['physical_status']=='compatible','Known feasible #441 parent')
    z = rev.direct.independent(t.m,current,choice)
    m,p = t.m,t.m.p
    before, spot = current[0,18], z['spot'][0]
    signed = m.share*(x[0,4]-x[0,18]-m.e*x[0,19]/p.inventory_survival)
    signed -= (1.-m.share)*p.inventory_survival*before
    kappa = p.collateral_bar*np.exp(current[0,3])
    margin = r['bond_price']*result['bond_F']-kappa*abs(result['position_F'])*spot
    errors = [result['z3_minus']-current[0,3], result['kappa_minus']-kappa,
              result['position_F']-z['h'][0,2],result['bond_F']-z['balances'][0,3],
              signed-z['margins']['urgency'][0],m.u*max(0.,signed)-z['price'][0],
              margin-z['margin'][0]]
    if result['stock_branch']=='interior':
        net = m.kI*(before-r['stock_raw_lower'])
        errors.append(net+m.share*m.u*max(0.,signed)-spot)
    err = float(np.max(np.abs(errors)))
    require(err<=EPS and margin>0.,'Direct collateral, quantity, urgency and price replay')
    for prefix in ('','physical_'):
        require(result[prefix+'stock_lower']-EPS<=before<=result[prefix+'stock_upper']+EPS and
                result[prefix+'spot_inf']-EPS<=spot<=result[prefix+'spot_sup']+EPS and
                margin<=result[prefix+'slack_sup']+EPS,'Known parent lies within necessary bounds')
    return dict(result,replay_error=err)


def controls(study, version, ix, mode, cert):
    engine = rev.original.s
    t = engine.system(study,ix,mode,version)
    folder = engine.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
    receipt, states, choices = engine.read_solution(t,folder,5)
    case = next(c for c in cert['cases'] if (c['ix'],c['mode'],c['depth'])==(ix,mode,5))
    require(case['passed'] and receipt['artifact']==case['artifact'],'Certified #441 tree')
    rows = []
    for layer in (0,1):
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


def run(study,version,dest):
    cert = rev.original.validate(read(rev.original.s.OUT))
    rows = [row for ix,mode in rev.parent.r.keys() for row in controls(study,version,ix,mode,cert)]
    require(len(rows)==36,'Four reference trees and nine dynamic parents each')
    summary = dict(n=len(rows),status=dict(Counter(row['status'] for row in rows)),
                   physical_status=dict(Counter(row['physical_status'] for row in rows)),
                   stock_branches=dict(Counter(row['stock_branch'] for row in rows)),
                   nonzero_collateral_shocks=sum(abs(row['z3_minus'])>STATE for row in rows),
                   max_error=max(row['replay_error'] for row in rows))
    record = dict(id=P['id'],controls=summary,sha256_lf=fingerprints(FILES))
    return finish(private_directory(dest),record,{'controls.csv':rows})


if __name__=='__main__':
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--version',required=True,choices=['A','B'])
    cli.add_argument('--dest',required=True,type=Path)
    print('Positive controls',run(**vars(cli.parse_args()))['controls'])
