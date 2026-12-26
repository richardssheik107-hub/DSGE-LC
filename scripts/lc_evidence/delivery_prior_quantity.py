"""#513. Adjacent physical ratios at one predecessor. No archive reads or state stitching."""
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import delivery_prior_resource as resource
from .record import ROOT, read, require

rev = resource.rev
DOC = ROOT/'references/lc_evidence_delivery_prior_quantity_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*resource.FILES,*[ROOT/f for f in P['sources']],DOC,Path(__file__).resolve()]))
EPS,STATE = P['tolerance'],P['state_tolerance']
OPEN = ('negative_open','positive_open','initial')
HISTORY = ('negative','positive')
STAGES = ('','quantity_','plan_')


def month_number(value):
    require(isinstance(value,str) and len(value)==7 and value[4]=='-' and
            value[:4].isdigit() and value[5:].isdigit() and 1<=int(value[5:])<=12,
            'Reference months must be YYYY-MM')
    return 12*int(value[:4])+int(value[5:])


def interval(value,stock=False):
    """Ratios all have the SAME current reported production denominator."""
    if value is None:
        return None
    a = np.asarray(value,dtype=float)
    if a.ndim==0:
        a = np.repeat(a,2)
    require(a.shape==(2,) and np.isfinite(a).all() and a[1]>=a[0] and
            (a[0]>=0. if stock else a[0]>0.),'Ordered finite physical ratio')
    return float(a[0]),float(a[1])


def match(value,bounds):
    if bounds is None:
        return 'missing',None
    gap = max(0.,bounds[0]-value,value-bounds[1])
    return ('compatible' if gap<=STATE else 'contradicted' if gap>EPS else 'ambiguous'),float(gap)


def joint(*checks):
    """Conjoin within a single branch. Do not reuse a candidate at another sign."""
    for status in ('missing','ineligible','contradicted','ambiguous','compatible'):
        for outcome,reason in checks:
            if outcome==status:
                return status,reason
    raise ValueError('No condition to check')


def alternatives(checks):
    statuses = {s for s,_ in checks}
    if len(statuses)==1:
        status = next(iter(statuses))
    else:
        status = 'compatible' if 'compatible' in statuses else 'ambiguous'
    reasons = {r for _,r in checks}
    return status,next(iter(reasons)) if len(reasons)==1 else 'alternative_candidates'


def physical(Q,J,L,e,survival,stock):
    """Before survival, all old promised lots are still held in the factory."""
    ratio = (J+e*L/survival)/Q
    status,error = match(ratio,stock)
    return dict(stock_only_status=status,model_stock_ratio=float(ratio),stock_distance=error)


def ramp_cells(c,v):
    """Carry #504's upper old hours and activation-cost bounds together, cell by cell."""
    m,pr = c.m,c.pr
    h,psi = v['increment'],v['aggregate_toll_rent']
    own = c.rates(h)
    toll = v['toll']/(c.a*m.ded)
    lam = np.maximum(0.,h-c.rho-m.slopes*(m.usable-c.r0))
    def entry(x,s):
        return -c.mu*c.r0*m.b/(1.+m.b)+.5*s*(c.r0**2-x**2)
    base = (m.other*(entry(own,m.slopes)-m.usable*lam)+m.ded*m.mix*entry(toll,c.st))/m.shares
    base -= np.array([pr['future_'+k] for k in resource.production.ROUTES])
    rent = (m.usable-toll<=EPS)*m.usable*m.ded*psi/m.shares
    grid = np.linspace(max(pr['capacity_floor'],max(c.a)),pr['capacity_ceiling'],
                       resource.P['subintervals']+1)
    lo,hi = grid[:-1,None],grid[1:,None]
    slope_lo = m.cscale*(c.a/hi)**(m.eta-1.)
    slope_hi = m.cscale*(c.a/lo)**(m.eta-1.)
    left,right = base-rent+slope_lo,base+slope_hi
    small = np.maximum(0.,np.maximum(left,-right))
    large = np.maximum(abs(left),abs(right))
    lower = (c.a*slope_lo/m.eta+lo*small**2/(2.*m.chi))@m.shares
    upper = (c.a*slope_hi/m.eta+hi*large**2/(2.*m.chi))@m.shares
    old_upper = c.a+np.maximum(lo*right,hi*right)/m.chi
    rev.check([min(lower),max(upper),m.usable*max(old_upper@m.shares)],
              resource.ramp_bounds(c,v,h,own,psi),STATE,'Same #504 ramp envelope')
    return lower,upper,old_upper


def earlier_limits(m,hours):
    """Qold <= O+D, since T0 cannot be reassigned away from the smallest toll line."""
    own = m.usable*(hours@m.other)
    toll = m.usable*m.ded*hours.min(axis=1)
    total = m.usable*(hours@m.shares)
    require(np.all(own+toll<=total+STATE),'Dedicated capacity bound within aggregate')
    return own,toll,total


def quantity(m,Q,v,cells,output,plan,history):
    """Project E23 and the #504 budget over delta, conditional on one opening and sign."""
    aq,k,forcing = m.p.adjustment_q,m.k,v['forcing']
    require(Q>0 and min(aq,k)>0 and output is not None,'Current Q and old production interval')
    lower,upper,hours = cells
    dlo,dhi = Q*(1.-output[1]),Q*(1.-output[0])
    implied = [1.+(aq*delta-forcing)/(k*Q) for delta in (dlo,dhi)]
    diagnostics = dict(implied_plan_ratio=[float(x) for x in implied])
    uncertain = False
    if plan is not None:
        # Translate the observed plan into a constraint on this very same delta.
        distance = max(0.,plan[0]-implied[1],implied[0]-plan[1])
        diagnostics['plan_distance'] = float(distance)
        if distance>EPS:
            return dict(diagnostics,status='contradicted',reason='plan_ratio')
        if distance>STATE:
            return dict(diagnostics,status='ambiguous',reason='near_plan_ratio')
        dlo = max(dlo,(forcing+k*Q*(plan[0]-1.))/aq)
        dhi = min(dhi,(forcing+k*Q*(plan[1]-1.))/aq)
        # The input boxes agree within STATE in ratio units. Retain an outer
        # enclosure of both touching endpoints if roundoff reversed them.
        if dhi<dlo:
            dlo,dhi = dhi,dlo
            uncertain = dhi-dlo>EPS
    low = np.full(len(lower),(forcing-k*Q)/aq)
    high = np.full(len(lower),Q)
    margins = {}
    if history:
        O,D,total = earlier_limits(m,hours)
        early = m.e*v['due']/m.p.inventory_survival
        # T0 > tau*early, T0 <= D, T0 < tau*Qold and T0 >= Qold-O.
        margins.update(old_activity=hours.min(axis=1),earlier_toll=D-m.tau*early)
        low = np.maximum(low,Q-np.minimum(O+D,O/(1.-m.tau)))
        high = np.minimum(high,Q-early)
        diagnostics.update(aggregate_upper=float(max(total)),dedicated_upper=float(max(O+D)))
    margins.update(old_domain=high-low,old_output_upper=dhi-low,old_output_lower=high-dlo)
    left,right = np.maximum(dlo,low),np.minimum(dhi,high)
    # For a near-boundary miss retain both endpoints. A domain failure well
    # outside tolerance is already decisive independently of its cost.
    left,right = np.minimum(left,right),np.maximum(left,right)
    def bill(delta):
        return .5*(aq*delta**2+(forcing-aq*delta)**2/k)
    best = np.minimum(right,np.maximum(left,forcing/(aq+k)))
    min_cost = lower+bill(best)
    max_cost = upper+np.maximum(bill(left),bill(right))
    margins.update(resource_shortfall=v['available']-min_cost,
                   resource_surplus=max_cost-v['available'])
    names = list(margins)
    by_test = np.stack(list(margins.values()))
    require(np.isfinite(by_test).all(),'Finite interval margins')
    # Each column describes one ramp interval. A different interval cannot
    # supply another condition in the same candidate.
    best_margin = float(max(by_test.min(axis=0)))
    diagnostics.update(best_margin=best_margin,remaining_cells=int((by_test.min(axis=0)>=-EPS).sum()))
    if best_margin < -EPS:
        excluded = [names[i] for i,a in enumerate(by_test) if max(a)<-EPS]
        reason = excluded[0] if excluded else 'no_common_ramp'
        return dict(diagnostics,status='contradicted',reason=reason)
    if best_margin<=EPS or uncertain:
        return dict(diagnostics,status='ambiguous',reason='near_quantity_boundary')
    return dict(diagnostics,status='compatible',reason='necessary_only')


DIMENSIONS = ('previous_stock','previous_output','plan')


def support(vertices,dimensions):
    """Read caller-certified vertices conditional on the fixed H_m/Y_m anchor."""
    dims = tuple(dimensions)
    require(dims==tuple(k for k in DIMENSIONS if k in dims),'Known ordered observation dimensions')
    if vertices is None or not len(vertices) or not dims:
        return None
    cloud = np.asarray(vertices,dtype=float)
    require(cloud.ndim==2 and cloud.shape[1]==len(dims) and np.isfinite(cloud).all(),
            'Finite anchored vertices for every observed coordinate')
    box = {k:interval([min(col),max(col)],k=='previous_stock')
           for k,col in zip(dims,cloud.T,strict=True)}
    points = tuple(tuple(Fraction(float(x)) for x in row) for row in cloud)
    return dims,points,tuple(box.get(k) for k in DIMENSIONS)


def slab(points,target,width):
    """Project conv(points) intersect a first-coordinate slab onto other coordinates.

    True cut vertices arise on edges. Testing all segments also keeps some
    redundant interior points, which does not enlarge the convex hull.
    """
    low,high = target-width,target+width
    keep = {p[1:] for p in points if low<=p[0]<=high}
    for cut in {low,high}:
        left = [p for p in points if p[0]<cut]
        right = [p for p in points if p[0]>cut]
        for a in left:
            for b in right:
                t = (cut-a[0])/(b[0]-a[0])
                keep.add(tuple(x+t*(y-x) for x,y in zip(a[1:],b[1:],strict=True)))
    return keep


def section(cloud,stock,Q,forcing,aq,k,with_plan,tolerance=0.):
    """Output ratio projection in the joint section. Never fit numerator and denominator separately."""
    dims,points,_ = cloud
    require(dims[:2]==DIMENSIONS[:2] and (not with_plan or dims==DIMENSIONS),
            'Joint stock, production and optional plan coordinates')
    width = Fraction(float(tolerance))
    scale = Fraction(float(aq))/Fraction(float(k))
    target = 1+scale-Fraction(float(forcing))/(Fraction(float(k))*Fraction(float(Q)))
    rows = {(p[0],p[2]+scale*p[1] if with_plan else Fraction(0),p[1]) for p in points}
    def cut(rows,value):
        if not rows:
            return set()
        coords = {p[0] for p in rows}
        if len(coords)==1 and abs(next(iter(coords))-value)<=STATE:
            value = next(iter(coords))
        return slab(rows,value,width)
    first = cut(rows,Fraction(float(stock)))
    final = cut(first,target) if with_plan else first
    if not final:
        return None
    projected = [row[-1] for row in final]
    return float(min(projected)),float(max(projected))


def sliced_quantity(c,v,cells,history,cloud,stock,with_plan):
    args = (cloud,stock,c.Q,v['forcing'],c.p.adjustment_q,c.m.k,with_plan)
    exact = section(*args)
    wide = section(*args,tolerance=EPS)
    if wide is None:
        return dict(status='contradicted',reason='empty_joint_section')
    if exact is None:
        return dict(status='ambiguous',reason='near_joint_section')
    result = quantity(c.m,c.Q,v,cells,exact,None,history)
    result['joint_output_ratio'] = exact
    if result['status']=='contradicted':
        wrapper = quantity(c.m,c.Q,v,cells,wide,None,history)
        if wrapper['status']!='contradicted':
            result.update(status='ambiguous',reason='near_joint_boundary')
    return result


def branch(c,v,history,box,cloud=None):
    """Standalone measurements plus nested tests for one #504 alternative."""
    stock,output,plan = box
    prior = v['status']
    out = dict(resource_status=prior,stock_only_status='ineligible')
    ready = 'prior_stock' in v
    if ready:
        out.update(physical(c.Q,v['prior_stock'],v['due'],c.m.e,c.p.inventory_survival,stock))
    if prior=='contradicted':
        first = prior,'resource_excluded'
    elif not ready:
        first = 'ambiguous','resource_unresolved'
    else:
        first = joint((prior,'necessary_only' if prior=='compatible' else 'resource_unresolved'),
                      (out['stock_only_status'],'stock_ratio'))
    if stock is None:
        first = 'missing','missing_stock'
    out.update(status=first[0],reason=first[1])
    cells = ramp_cells(c,v) if ready and stock is not None and output is not None else None
    previous = first
    for prefix,reported in [('quantity_',None),('plan_',plan)]:
        stage = previous
        if output is None:
            stage = 'missing','missing_output'
        elif prefix=='plan_' and reported is None:
            stage = 'missing','missing_plan'
        elif cells is not None:
            detail = (quantity(c.m,c.Q,v,cells,output,reported,history) if cloud is None else
                      sliced_quantity(c,v,cells,history,cloud,out['model_stock_ratio'],reported is not None))
            out[prefix+'only'] = detail
            stage = joint(previous,(detail['status'],detail['reason']))
        out[prefix+'status'],out[prefix+'reason'] = stage
        previous = stage
    return out


def evaluate(curve,source,adjacent,box,cloud=None,unresolved=False):
    values = source['branches']
    out = dict(adjacent=adjacent,resource_status=source['status'],
               resource_history_status=source['history_status'],branches={})
    if values and adjacent:
        require(set(values)==set(OPEN+HISTORY),'All five #504 alternatives')
        for key,v in values.items():
            if unresolved:
                row = dict(resource_status=v['status'],stock_only_status='ambiguous')
                for j,stage in enumerate(STAGES):
                    absent = any(b is None for b in box[:j+1])
                    row[stage+'status'] = 'missing' if absent else 'ambiguous'
                    row[stage+'reason'] = 'missing_observation' if absent else 'unverified_anchor'
            else:
                row = branch(curve,v,key in HISTORY,box,cloud)
            out['branches'][key] = row
    for prefix,keys in [('',OPEN),('history_',HISTORY)]:
        for stage in STAGES:
            if not adjacent:
                status,reason = 'missing','nonadjacent_months'
            elif not values:
                status,reason = source[prefix+'status'],'resource_prerequisite'
            else:
                status,reason = alternatives([(out['branches'][k][stage+'status'],
                                               out['branches'][k][stage+'reason']) for k in keys])
            out[prefix+stage+'status'],out[prefix+stage+'reason'] = status,reason
    return out


def independent(t,x,u,resource_result=None,*,month,previous_month=None,
                stock_ratio=None,output_ratio=None,plan_ratio=None,
                dimensions=(),anchored_vertices=None,opening_ratio=None):
    """Ratios H[m-1], Y[m-1], and forecast for m, all divided by Y[m].

    Primary test requires vertices already conditioned on H[m]/Y[m]=opening_ratio.
    The three scalar or interval inputs supply the relaxed diagnostic only.
    """
    current = month_number(month)
    adjacent = previous_month is not None and current-month_number(previous_month)==1
    box = interval(stock_ratio,True),interval(output_ratio),interval(plan_ratio)
    source = resource.independent(t,x,u)
    if resource_result is not None:
        require(source==resource_result,'Stale #504 result')
    curve = None
    if source['branches'] and adjacent:
        r = rev.reconstruct(t,x,u)
        pr = resource.production.independent(t,x,u,r)
        curve = resource.Curve(t.m,x[0],r,pr)
    cloud = support(anchored_vertices,dimensions)
    observed = ((x[0,18]+t.m.e*x[0,19]/t.m.p.inventory_survival)/x[0,4]
                if x[0,4]>0. else None)
    anchored = (adjacent and observed is not None and cloud is not None and opening_ratio is not None and
                abs(float(opening_ratio)-observed)<=STATE)
    if cloud is not None:
        box = tuple(a if a is not None else b for a,b in zip(box,cloud[2],strict=True))
    out = evaluate(curve,source,adjacent,cloud[2] if anchored else box,cloud,not anchored)
    out['anchor_verified'] = bool(anchored)
    out['relaxed'] = evaluate(curve,source,adjacent,box)
    return out


def evaluate_row(t,x,u,resource_result,month,row,variant):
    """Consume one certified delivery_previous_survey.panel()['months'][month] record."""
    from . import delivery_previous_survey as survey
    anchor = row['anchor']
    cover = anchor['cover']
    bounds = row['intervals'][variant]
    vertices = row.get('anchored_vertices',{}).get(variant)
    denominator = row.get('anchor_denominator',{}).get(variant)
    if (not denominator or len(denominator)!=2 or not 0.<denominator[0]<=anchor['output']['value']<=denominator[1]
            or anchor['stock']['value']/anchor['output']['value']!=cover or 'observed' not in row):
        vertices = None
    else:
        # Never let an uncut or stale denominator box certify the fixed opening.
        observed = row['observed']
        earlier = [SimpleNamespace(**observed[key]) if key in observed else None for key in DIMENSIONS]
        geometry = survey.ratio_boxes(SimpleNamespace(**anchor['stock']),SimpleNamespace(**anchor['output']),
                                      earlier,cover)
        if (row['dimensions']!=geometry['dimensions'] or
                denominator!=geometry['anchor_denominator'][variant] or
                vertices!=geometry['anchored_vertices'][variant]):
            vertices = None
    return independent(t,x,u,resource_result,month=month,previous_month=row['previous_month'],
                       stock_ratio=bounds.get('previous_stock'),output_ratio=bounds.get('previous_output'),
                       plan_ratio=bounds.get('plan'),dimensions=row['dimensions'],
                       anchored_vertices=vertices,opening_ratio=cover)
