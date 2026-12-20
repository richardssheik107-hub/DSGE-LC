"""Delivery-cohort transport bounds for rolling orders. No order or inventory estimates."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import custody_matching as acc, reserved_risk as rr
from .record import (VERIFY,close,require,check_hashes,read,write_json,fingerprints,
                     private_directory,finish)

OUT = VERIFY/'lc_evidence_rolling_shipments_20261220.json'
FILES = list(dict.fromkeys([*acc.FILES,acc.OUT,*rr.FILES,rr.OUT,Path(__file__).resolve()]))
PLAN = dict(horizons=[1,2,3,6],fees=[1.,.25],survival=[.99,1.],caps=['zero','R26'],
            shipment=[0.,.25,.5,.75,1.],tolerance=1e-7,
            note='Volume-only relaxation. All stocks in reporting scope, no net outside flows. '
                 'Any batch assignment at production, no cancellation once held, no double counting '
                 'of overlapping forecasts. Future shipments outside the observed period unconstrained.')


def free_cap():
    a = rr.grid.validate(read(rr.grid.OUT))['cases'][26]
    require(a['id']==26 and a['design']==rr.guard.choose(),'R26')
    return a['support']['upper']['free']/a['support']['lower']['q']


def mapping(n,H,a):
    # Columns identify one physical batch from production i to delivery i+h.
    month = np.arange(n)[:,None]
    made = np.repeat(np.arange(n),H)
    lag = np.tile(np.arange(1,H+1),n)
    due = made+lag
    start = (month==made).astype(float)
    stock = ((month>=made)&(month<due))*a**np.maximum(0,month-made)
    paid = (month==due)*a**lag
    require(np.max(abs(a*stock[:-1]+start[1:]-paid[1:]-stock[1:]))<1.e-12,
            'Production and release')
    return start,stock,paid


def lower(q,s,H,a,cap):
    """Calendar bound. All surviving assigned goods must leave by the last eligible month."""
    outflow = q[1:]+a*s[:-1]-s[1:]
    width = len(q)-H
    require(width>=1 and min(outflow)>0,'Calendar')
    space = sum(outflow[j:j+width]/a**(j+1) for j in range(H))
    ratio = np.maximum(0.,s[:width]-cap*q[:width])/space
    j = int(np.argmax(ratio))
    return float(ratio[j]),j


def build(q,s,H,a,rush,goal,preset):
    """Minimize peak earlier-made share of observed deliveries or peak free inventory / Q."""
    n = len(q)
    start,stock,paid = mapping(n,H,a)
    S = np.column_stack((stock,np.zeros(n)))
    C = np.column_stack((start,np.zeros(n)))
    R = np.column_stack((paid,np.zeros(n)))
    unit = np.eye(1,n*H+1,k=n*H)[0]
    output = q[1:]+a*s[:-1]-s[1:]
    require(min(output)>0,'Nonpositive implied shipments')
    matrices = [C,S,R[1:],rush*R[1:]-a*S[:-1]]
    rhs = [q,s,output,rush*output-a*s[:-1]]
    # Unassigned stock at t-1 meets up to rush of non-reserved outflow at t.
    # With rush=1 it must turn over within one month.
    if goal=='delivery':
        matrices.extend([-S,R[1:]-np.outer(output,unit)])
        rhs.extend([preset*q-s,np.zeros(n-1)])
    else:
        require(goal=='free','Objective')
        matrices.extend([-S-np.outer(q,unit),R[1:]])
        rhs.extend([-s,preset*output])
    return np.vstack(matrices),np.concatenate(rhs),unit


def certify(A,b):
    # Infeasibility proof for A x <= b, x >= 0.
    scale = np.ones((1,len(A)))
    res = linprog(b,A_ub=-A.T,b_ub=np.zeros(A.shape[1]),A_eq=scale,b_eq=[1.],method='highs-ipm',
                  options=dict(dual_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
    require(res.success and res.fun<-1.e-8,'No infeasibility certificate')
    gap = max(-min(res.x),-min(A.T@res.x),abs(sum(res.x)-1))
    require(gap<1.e-8,'Infeasible certificate')
    return dict(status='infeasible',value=None,proof=float(res.fun),gap=float(gap))


def audit(q,s,H,a,rush,y):
    """Independent release calendar with explicit vintages instead of a constraint matrix."""
    n = len(q)
    ship = np.zeros(n+H)
    old = np.zeros(n)
    for i,z in enumerate(y):
        for d,start in enumerate(z,1):
            left = float(start)
            for t in range(i,i+d):
                if t<n:
                    old[t] += left
                left *= a
            ship[i+d] += left
    fr = s-old
    sale = q[1:]+a*s[:-1]-s[1:]
    other = sale-ship[1:n]
    new = y.sum(1)
    identity = q[1:]-new[1:]+a*fr[:-1]-fr[1:]-other
    checks = [min(q-new),min(fr),min(other),min(rush*other-a*fr[:-1]),min(y.ravel())]
    require(min(checks)>-1.e-7 and max(abs(identity))<1e-7,'Flow')
    return dict(peak=float(max(ship[1:n]/sale)),free=float(max(fr/q)),
                manufactured=float(max(new/q)),error=float(max(abs(identity)))),fr,ship[:n]


def solve(q,s,H,a,rush,goal,preset):
    scale = q.mean()
    q,s = q/scale,s/scale
    A,b,c = build(q,s,H,a,rush,goal,preset)
    result = linprog(c,A_ub=A,b_ub=b,method='highs',
                     options=dict(dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9))
    if not result.success:
        return certify(A,b),None
    x,price = result.x,result.ineqlin.marginals
    primal = max(0,max(A@x-b),-min(x))
    dual = max(0,max(price),max(A.T@price-c),abs(price@b-x@c))
    require(max(primal,dual)<PLAN['tolerance'],'LP certificate')
    y = x[:-1].reshape(len(q),H)
    metrics,fr,ship = audit(q,s,H,a,rush,y)
    main,alt = ('peak','free') if goal=='delivery' else ('free','peak')
    close(metrics[main],result.fun,PLAN['tolerance'])
    require(metrics[alt]<=preset+PLAN['tolerance'],'Preset')
    return dict(status='optimal',value=float(result.fun),proof=float(primal),gap=float(dual),
                **metrics),(y*scale,fr*scale,ship*scale)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['cap']==free_cap() and
            list(v['data'])==acc.PLAN['calendars'],'Design')
    for label,t in v['data'].items():
        require(len(t)==len(PLAN['survival'])*len(PLAN['fees'])*len(PLAN['horizons']),'Cases')
        for z in t:
            require(len(z['delivery'])==2 and len(z['free'])==len(PLAN['shipment']),'Goals')
            for dest,entries in (('delivery',z['delivery']),('free',z['free'])):
                old = np.inf
                for item in entries:
                    require(item['gap']<PLAN['tolerance'],'Certificate gap')
                    if item['status']=='infeasible':
                        require(item['value'] is None and item['proof']<0 and old==np.inf,'Feasibility')
                        continue
                    val = item['value']
                    require(item['status']=='optimal' and item['proof']<PLAN['tolerance'] and
                            -1.e-7<=val<=old+1.e-7 and item['error']<PLAN['tolerance'],'Optimum')
                    if dest=='delivery':
                        require(item['bound']<=val+1.e-7 and val<=1.0000001,'Calendar bound')
                    old = val
    return v


def run(base,records,out):
    private_directory(out)
    sig = fingerprints(FILES)
    cap = free_cap()
    data,witnesses = {},[]
    for label,dates,q,rnd,s in acc.panels(base,records):
        items = []
        # Upper admissible output weakly relaxes every constraint (including the demand denominator).
        # This uses one common output sequence, not independent month-specific optimization.
        top = q+rnd
        for a in PLAN['survival']:
            for rush in PLAN['fees']:
                for H in PLAN['horizons']:
                    z = dict(survival=a,ceiling=rush,horizon=H,delivery=[],free=[])
                    for goal,options in [('delivery',[0.,cap]),('free',PLAN['shipment'])]:
                        for preset in options:
                            result,w = solve(top,s,H,a,rush,goal,preset)
                            if goal=='delivery':
                                bound,j = lower(top,s,H,a,preset)
                                result.update(bound=bound,month=dates[j])
                            z[goal].append(dict(preset=preset,**result))
                            if w is not None:
                                y,fr,ship = w
                                for i,month in enumerate(dates):
                                    witnesses.append(dict(panel=label,survival=a,ceiling=rush,horizon=H,
                                        goal=goal,preset=preset,month=month,production=top[i],inventory=s[i],
                                        free=fr[i],release=ship[i] if i else None,
                                        **{f'forward_{j+1}':float(y[i,j]) if j<H else None for j in range(6)}))
                    items.append(z)
        data[label] = items
    v = validate(dict(sha256_lf=sig,plan=PLAN,cap=cap,data=data))
    return finish(out,v,{'flows.csv':witnesses})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','records','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.records,a.out)
    if a.publish:
        write_json(OUT,v)
