"""Can two surveys describe successive stock exits under a common delay law?

No forecast or fitted DSGE parameter. Monthly ceilings are conditional on the
survey boundary, the cut-off date and the calendar interpretation of weekly data.
"""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import plant_coverage as pc
from .record import (VERIFY, check_hashes, close, fingerprints, finish, intake, mapped,
                     months, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_pickup_bridge_20261223.json'
FILES = [*pc.FILES, pc.OUT, Path(__file__).resolve()]
PLAN = dict(window=['2024-05', '2025-09'], renamed='2025-02',
            clocks=['last', 'nearest', 'envelope', 'crossing', 'calendar'],
            survival=[1., .99], tolerance=1.e-7, weekly_relaxation=[.02, .05],
            units='Both stock/output ratios expressed in SMM monthly output units. '
                  'Discrepancies divided by average reported SMM monthly output.',
            hypothesis='Ordered exits from one hypothetical flow with no other transfers. '
                       'The earlier stock excludes the waiting batch. Arbitrary nonnegative '
                       'coverage on the late reading. Initial queue can drain freely. '
                       'No assignment of title or common scope to the original surveys.')


def load(base):
    prior = pc.validate(read(pc.OUT))
    panel = rows(base/'排产时点_20261220/库存口径/正式/monthly.csv',
                 prior['local_sha256']['monthly.csv'])
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    stocks = mapped(intake(home, 'lc_inventory.csv'), 'date')
    volume = mapped(intake(home, 'weekly_production.csv'), 'date')
    context = mapped(intake(home, 'monthly_context.csv'), 'month')
    seq = months(*PLAN['window'])
    require([r['month'] for r in panel] == seq == pc.SPAN, 'Survey scope')
    for r in panel:
        m = r['month']
        panel_dates = sorted(x for x in stocks if x[:7] == m)
        require(r['book_date'] == panel_dates[-1] == context[m]['inventory_on'], 'Date')
        values = [float(stocks[t]['smelter_t']) for t in panel_dates]
        for key, value in [('low', min(values)), ('high', max(values)), ('book', values[-1]),
                           ('book_volume', float(context[m]['lc_output_t']))]:
            close(float(r[key]), value)
        y, q, h = [float(r[k]) for k in ('text', 'volume', 'half')]
        close((y-.5)/(q+h), float(r['m_low']))
        close((y+.5)/(q-h), float(r['m_high']))
    return panel, {date.fromisoformat(t):float(v['smelter_t']) for t,v in stocks.items()}, {
        date.fromisoformat(t):float(v['total_t']) for t,v in volume.items()}


def end(m):
    y, t = map(int, m.split('-'))
    return date(y, t, monthrange(y, t)[1])


def readings(panel, stocks, volume):
    """Crossing is deliberately wider than enforcing the whole survey calendar."""
    y = {k:[] for k in PLAN['clocks'][:-1]}
    stats = dict(at_end=0, straddle=0, other=0, nearest_after=0)
    for r in panel:
        t = end(r['month'])
        u = date.fromisoformat(r['book_date'])
        near = min(stocks, key=lambda day:(abs(day-t), day))
        stats['nearest_after'] += int(near > t)
        lo, hi = stocks[u]-.5, stocks[u]+.5
        y['last'].append([lo, hi])
        y['nearest'].append([stocks[near]-.5, stocks[near]+.5])
        y['envelope'].append([float(r['low'])-.5, float(r['high'])+.5])
        v = min((day for day in stocks if day > t), default=None)
        if u == t:
            stats['at_end'] += 1
        elif v in volume and u in volume and v-u == timedelta(days=7):
            stats['straddle'] += 1
            lo = max(0., stocks[v]-.5-(volume[v]+.5))
            hi += volume[v]+.5
        else:
            # No imputation. At most this month's entire production could be added.
            stats['other'] += 1
            lo = 0.
            hi += float(r['book_volume'])+.5
        require(0 <= lo <= hi, 'Crossing week')
        y['crossing'].append([lo, hi])
    center = np.array([float(r['book_volume']) for r in panel])
    q = center[:,None]+np.array([-.5,.5])
    m = np.array([[float(r['m_low']), float(r['m_high'])] for r in panel])*q
    actual = center*np.array([float(r['text'])/float(r['volume']) for r in panel])
    return q,m,actual,{k:np.asarray(v) for k,v in y.items()},stats


def calendar(panel, stocks, volumes, tolerance=0., exact=False, return_nodes=False):
    """Return joint end-stock constraints A v <= b, selector E, observations and scale.

    v holds nonnegative production in disjoint intervals, then stock at the
    interval endpoints. Any nonnegative outflow is allowed between two dates.
    """
    points = [end(r['month']) for r in panel]
    start = date.fromisoformat(panel[0]['month']+'-01')-timedelta(days=1)
    span = timedelta(days=7)
    visits = {t:s for t,s in stocks.items() if start < t <= points[-1]}
    # Consecutive output reports must be exactly 7 days apart; holiday gaps stay gaps.
    days = sorted(volumes)
    weekly = {u:volumes[u] for l,u in zip(days,days[1:]) if start <= l and
              u <= points[-1] and u-l == span}
    nodes = sorted(set([start,*points,*visits,*weekly]) | {u-span for u in weekly})
    n = len(nodes)
    basis = np.eye(2*n-1)
    flows, balances = basis[:n-1], basis[n-1:]
    scale = float(np.mean([float(r['book_volume']) for r in panel]))
    A,b = list(balances[1:]-balances[:-1]-flows), [0.]*(n-1)

    def add(v, level, half):
        A.extend([v,-v])
        b.extend([(level+half)/scale,(-level+half)/scale])

    for t,s in visits.items():
        add(balances[nodes.index(t)],s,.5)
    for r,l,u in zip(panel,[start]+points[:-1],points,strict=True):
        add(flows[nodes.index(l):nodes.index(u)].sum(0),float(r['book_volume']),0. if exact else .5)
    for u,v in weekly.items():
        add(flows[nodes.index(u-span):nodes.index(u)].sum(0),v,.5+tolerance*v)
    E = balances[[nodes.index(t) for t in points]]
    return np.vstack(A),np.asarray(b),E,nodes if return_nodes else dict(weeks=len(weekly),visits=len(visits),knots=n)


def solve(cost, A, b, E=None, d=None):
    """Minimize cost over nonnegative coordinates; check the primal and dual independently."""
    ans = linprog(cost,A_ub=A,b_ub=b,A_eq=E,b_eq=d,method='highs',
                  options={'primal_feasibility_tolerance':1.e-9, 'dual_feasibility_tolerance':1.e-9})
    require(ans.success, 'LP: '+ans.message)
    x,y = ans.x,ans.ineqlin.marginals
    dual = b@y
    gradient = A.T@y-cost
    errors = [0.,-min(x),max(A@x-b),max(y)]
    if E is not None:
        u = ans.eqlin.marginals
        gradient += E.T@u
        dual += d@u
        errors.append(max(abs(E@x-d)))
    errors.extend([max(gradient),abs(cost@x-dual),abs(cost@x-ans.fun)])
    gap = float(max(errors))
    require(np.isfinite(x).all() and gap < PLAN['tolerance'],'Primal or dual certificate')
    return x,gap


def calendar_intervals(cal,scale):
    a,b,E,_ = cal
    values = np.empty((len(E),2))
    residual = 0.
    for t,row in enumerate(E):
        for j,sign in enumerate([1.,-1.]):
            x,gap = solve(sign*row,a,b)
            values[t,j] = (row@x)*scale
            residual = max(residual,gap)
    return values,residual


def lag_columns(q,narrow,survival,H):
    """Fixed delays. At time zero no transfer from the observed window has occurred."""
    require(q.shape == narrow.shape and len(q) > 1 and 0 < survival <= 1 and H >= 0,
            'Flow design')
    grid = np.zeros((len(q), H+1))
    grid[:,0] = narrow
    for i in range(1,H+1):
        grid[0,i] = narrow[0]
        grid[1:,i] = q[1:]+survival*grid[:-1,i-1]
    return grid


def delayed(q, narrow, late, a, horizon, fixed=False, omit=(), cal=None, minimize_initial=False,
            regimes=None):
    """Optimistic lower bound; one coverage multiplier for the delayed reading.

    Perspective transform of the whole weekly calendar. All stocks and flows
    in this block are multiplied by k. Calendar endpoints are never spliced.
    """
    n = len(q)
    H = n if horizon is None else horizon
    require(0 <= H <= n, 'Horizon')
    scale = q.mean()
    q,narrow,late = [s/scale for s in (q,narrow,late)]
    dim = 0 if cal is None else cal[0].shape[1]
    reg = np.zeros(n,dtype=int) if regimes is None else np.asarray(regimes)
    require(len(reg)==n and reg.min()==0 and (regimes is None or (cal is None and not fixed)),
            'Regime changes only on independent boxes')
    U = np.eye(H+1+n+2+dim+reg.max())
    p,x = U[:H+1],U[H+1:H+1+n]
    ks,e = U[H+n+1:H+n+2+reg.max()],U[H+n+2+reg.max()]
    k = ks[0]
    left,right = [lag_columns(q[:,i],narrow[:,i],a,H)@p+x for i in range(2)]
    A = [x[1:]-a*x[:-1],x[H:]]
    if cal is None:
        low,high = [late[:,i,None]*ks[reg] for i in range(2)]
    else:
        rows0,rhs,T,_ = cal
        A.append(np.pad(rows0,((0,0),(len(U)-dim,0)))-rhs[:,None]*k)
        low = high = np.pad(T,((0,0),(len(U)-dim,0)))
    mask = ~np.isin(np.arange(n),omit)
    A.extend([(left-high-e)[mask],(low-right-e)[mask]])
    if minimize_initial:
        A.append(e[None])
    A = np.vstack(A)
    E = np.stack([p.sum(0),k]) if fixed else p.sum(0)[None]
    z,gap = solve(x[0] if minimize_initial else e,A,np.zeros(len(A)),E,np.ones(len(E)))
    require((ks@z).min()>0,'Null scale')
    return float(max(0.,(x[0] if minimize_initial else e)@z)),gap,float(k@z)


def varying(q, narrow, late, a, metric='step', fixed=False, cal=None, cash=None):
    """One-month pickup with a different fraction for each month's cohort."""
    n = len(q)
    scale = q.mean()
    q,narrow,late = [s/scale for s in (q,narrow,late)]
    if cash is not None:
        q = np.repeat(q.mean(1,keepdims=True),2,axis=1)
        narrow = np.repeat(cash[:,None]/scale,2,axis=1)
    dim = 0 if cal is None else cal[0].shape[1]
    U = np.eye(n+1+dim)
    h = U[:n-1]
    k,e = U[n-1:n+1]
    if metric=='step':
        dif = h[1:]-h[:-1]
    else:
        require(metric=='range','Metric')
        dif = (h[:,None]-h[None]).reshape(-1,len(U))
    # h is a share between zero and one. The endpoints increase with q and both narrow levels.
    A = [dif-e,-dif-e]
    if cal is None:
        low,high = [late[:,i,None]*k for i in range(2)]
    else:
        rows0,rhs,T,_ = cal
        A.append(np.pad(rows0,((0,0),(len(U)-dim,0)))-rhs[:,None]*k)
        low = high = np.pad(T,((0,0),(len(U)-dim,0)))
    b = [np.zeros(sum(len(t) for t in A))]
    change = q[1:]+a*narrow[:-1]-narrow[1:]
    require(change.min() > 0,'Early exit')
    A.extend([h,low[1:]-change[:,1,None]*h,-high[1:]+change[:,0,None]*h,-high[:1]])
    b.extend([np.ones(n-1),narrow[1:,1],-narrow[1:,0],-narrow[0:1,0]])
    E = k[None] if fixed else None
    z,gap = solve(e,np.vstack(A),np.concatenate(b),E,np.ones(1) if fixed else None)
    require(k@z>0,'Null coverage')
    result = dict(value=float(max(e@z,0.)),residual=gap)
    if cash is not None:
        # This is a constructive example. An initial waiting balance is unrestricted.
        early = change[:,0]
        frac = h@z
        y = np.r_[max(narrow[0,0],low[0]@z), narrow[1:,0]+frac*early]
        require(max((low@z-y).max(),(y-high@z).max()) < PLAN['tolerance'],'Witness intervals')
        wait = y-narrow[:,0]
        late_flow = q[1:,0]+a*y[:-1]-y[1:]
        err = max(abs(wait[1:]-frac*early).max(),
                  abs(late_flow-(1-frac)*early-a*wait[:-1]).max())
        require(err < PLAN['tolerance'] and min(wait.min(),late_flow.min()) > -PLAN['tolerance'],
                'One-month pickup balance')
        result.update(residual=max(gap,float(err)),lag=frac,stock=y,wait=wait,early=early,pickup=late_flow)
        if cal is not None:
            result.update(calendar=z[-dim:]/(k@z))
    return result



def peak(cal, points, q, narrow, a, H, focus=None):
    """Least required peak production, allowing a freely chosen common scale.

    Divide all queue weights by k instead of multiplying the survey calendar by k.
    The scale of observations is unchanged here. Focus is an ex-post diagnostic.
    """
    A,b,T,nodes = cal
    n = len(q)
    scale = q.mean()
    q,narrow = q/scale,narrow/scale
    dim = A.shape[1]
    B = np.eye(H+1+n+1+dim)
    p,x = B[:H+1],B[H+1:H+1+n]
    limit = B[H+1+n]
    zz = B[-dim:]
    flows = zz[:len(nodes)-1]
    daily = np.array([(r-l).days/monthrange(r.year,r.month)[1]*points[r.strftime('%Y-%m')]
                      for l,r in zip(nodes,nodes[1:])])/scale
    cap = flows-daily[:,None]*limit
    if focus is not None:
        j = nodes.index(focus)
        require(j>0 and nodes[j-1] == focus-timedelta(days=1),'Isolated day')
        cap = cap[j-1:j]
    L,R = [lag_columns(q[:,i],narrow[:,i],a,H)@p+x for i in range(2)]
    C = np.vstack([A@zz,x[1:]-a*x[:-1],x[H:],L-T@zz,T@zz-R,cap])
    z,gap = solve(limit,C,np.r_[b,np.zeros(len(C)-len(A))])
    require(p.sum(0)@z>0,'No finite scale')
    return float(limit@z),gap



def replay(panel, nodes, witness):
    """At k=a=1 construct a physical ledger from the one-month example.

    Earlier exit is transfer of title. Pick up last month's waiting batch first,
    then hand over new sales at once. Designate this month's waiting batch at close.
    """
    n = len(nodes)
    vols,stock = np.split(witness['calendar'],[n-1])
    out = []
    checks = []
    for i,r in enumerate(panel[1:],start=1):
        l,u = [nodes.index(end(t['month'])) for t in (panel[i-1],r)]
        wait = witness['wait'][i-1]
        earlier = stock[l]-wait
        transfers,exits = 0.,0.
        for j in range(l+1,u+1):
            q = vols[j-1]
            pickup = stock[j-1]+q-stock[j]
            old = min(wait,pickup)
            new = pickup-old
            wait -= old
            if j == u:
                checks.append(abs(wait))
                wait = witness['wait'][i]
                new += wait
            transfers += new
            exits += pickup
            earlier += q-new
            checks.extend([abs(stock[j]-earlier-wait), -wait, -old, -new, -pickup, -earlier])
            out.append(dict(start_excluded=nodes[j-1],end_included=nodes[j],output=q,
                            title=new,pickup=pickup,previous_pickup=old,waiting=wait,
                            narrow=earlier,late=stock[j]))
        checks.extend([abs(transfers-witness['early'][i-1]),abs(exits-witness['pickup'][i-1]),
                       abs(stock[u]-witness['stock'][i])])
    require(max(checks)<PLAN['tolerance'],'Submonthly witness')
    return out,float(max(checks))



def days(cal, months0, q, narrow, lo, hi, free=False, peak_rate=False):
    """Daily cumulative pickup bounds. Set hi=None to drop the maximum wait."""
    from scipy.sparse import eye, vstack, coo_matrix
    A,b,_,nodes = cal
    d = lo if hi is None else hi
    require(0<=lo<=d and (not peak_rate or (lo==0 and not free and hi is not None)),
            'Waiting interval')
    scale = q.mean()
    T = (nodes[-1]-nodes[0]).days
    D = eye(3*T+4+d,format='csr')
    z = D[:T]
    stock = D[T:2*T+1+d]
    early = D[2*T+1+d:-2]
    k,err = D[-2],D[-1]
    # Complete pending deliveries with zero new production outside the observation window.
    if d:
        z = vstack([z]+[err*0.]*d,format='csr')
    periods = np.array([(t-nodes[0]).days for t in nodes])

    def interval_sum(i,j):
        rr = np.repeat(np.arange(len(i)),j-i)
        cc = np.concatenate([np.arange(left,right) for left,right in zip(i,j)])
        return coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(i),T+d)).tocsr()

    mapping = vstack([interval_sum(periods[:-1],periods[1:])@z,stock[periods]])
    day = np.arange(T+1)

    def available(h):
        return stock[day+h]-interval_sum(day,day+h)@z

    month_ends = np.array([(t-nodes[0]).days for t in months0])
    fit = early[month_ends]
    slack = err*0. if peak_rate else err
    delta = vstack([slack]*len(months0))
    margin = vstack([slack]*(T+1))
    take = stock[:-1]+z-stock[1:]
    rows0 = [coo_matrix(A)@mapping,-take,early[1:]-early[:-1]-z[:T],early-available(lo)-margin,
             fit-delta-coo_matrix(narrow[:,1,None]/scale)@k,
             -fit-delta+coo_matrix(narrow[:,0,None]/scale)@k]
    if hi is not None:
        rows0.append(available(d)-early-margin)
    if peak_rate:
        lengths = np.diff(np.r_[0,month_ends])
        rates = np.repeat(q.mean(1)/lengths,lengths)/scale
        cap = coo_matrix(rates[:,None])@err
        rows0.extend([z[:T]-cap,take[:T]-cap])
    C = vstack(rows0,format='csr')
    rhs = np.r_[b,np.zeros(C.shape[0]-len(b))]
    x,gap = solve(err.toarray()[0],C,rhs,None if free else k,np.ones(1) if not free else None)
    if peak_rate:
        # FIFO. Old sales must fit within all future pickup windows, including the last one.
        wait = (stock[:T+1]-early)@x
        pickups = np.r_[0.,np.cumsum(take@x)]
        gap = max(gap,float(-min(wait)),float(max(wait-pickups[d:d+T+1]+pickups[:T+1])))
        require(gap<PLAN['tolerance'],'Daily FIFO')
    return float(x[-1]),gap


def evaluate(panel,stocks,volume):
    q,m,c,s,counts = readings(panel,stocks,volume)
    cal = calendar(panel,stocks,volume)
    s['calendar'],err = calendar_intervals(cal,q.mean())
    errors = [err]
    points = {r['month']:float(r['book_volume']) for r in panel}
    day = date(2025,4,30)
    require(day-max(d for d in volume if d<day)==timedelta(days=6),'Holiday gap')
    shifted = calendar(panel,{t-timedelta(days=1):v for t,v in stocks.items()},volume,return_nodes=True)
    exact = calendar(panel,stocks,volume,exact=True,return_nodes=True)
    windows = {}
    for cutoff in ('2024-09',PLAN['renamed']):
        part = [r for r in panel if r['month']>=cutoff]
        windows[cutoff] = (*readings(part,stocks,volume)[:2],calendar(part,stocks,volume))

    def dist(*args,**kw):
        value,gap,_ = delayed(*args,**kw)
        errors.append(gap)
        return value

    def mobility(*args,**kw):
        v = varying(*args,**kw)
        errors.append(v['residual'])
        return v['value']

    def daily(*args):
        value,gap = peak(*args)
        errors.append(gap)
        return value

    calendar_days = []
    for cutoff,tol,shift in [(PLAN['window'][0],0.,0), (PLAN['window'][0],.05,0),
                             (PLAN['window'][0],0.,1), ('2024-09',0.,0),(PLAN['renamed'],0.,0)]:
        part = [r for r in panel if r['month']>=cutoff]
        qt,mt = readings(part,stocks,volume)[:2]
        study = shifted if shift else calendar(part,stocks,volume,tolerance=tol,return_nodes=True)
        stamps = [end(r['month']) for r in part]

        def bounds(lo,hi,free=False,rate=False):
            value,gap = days(study,stamps,qt,mt,lo,hi,free,rate)
            errors.append(gap)
            return value

        calendar_days.append(dict(start=cutoff,weekly=tol,days_earlier=shift,
                                  at_most_13=bounds(0,13),at_most_13_free=bounds(0,13,True),
                                  at_least_4=bounds(4,None),at_least_14_free=bounds(14,None,True),
                                  peak_14_21_31=[bounds(0,h,rate=True) for h in (14,21,31)]
                                  if not calendar_days else []))
    scenarios = []
    for a in PLAN['survival']:
        clocks = {}
        for name,y in s.items():
            joint = cal if name=='calendar' else None
            clocks[name] = dict(
                max_delay_0_to_8=[dist(q,m,y,a,H,cal=joint) for H in range(9)],
                no_cap=dist(q,m,y,a,None,cal=joint),
                no_rescale=dist(q,m,y,a,None,True,cal=joint),
                reverse_no_cap=dist(q,y,m,a,None),
                step=mobility(q,m,y,a,cal=joint),
                spread=mobility(q,m,y,a,'range',cal=joint),
                step_no_rescale=mobility(q,m,y,a,fixed=True,cal=joint))
        variants = []
        for tol in PLAN['weekly_relaxation']:
            soft = calendar(panel,stocks,volume,tolerance=tol)
            variants.append(dict(relative=tol,lower=[dist(q,m,s['calendar'],a,h,cal=soft)
                                                      for h in (1,3,6)]))
        omit = []
        for h in (1,3,6):
            gaps = [dist(q,m,s['calendar'],a,h,omit=[j],cal=cal) for j in range(len(m))]
            omit.append(dict(h=h,best=min(gaps),worst=max(gaps),
                             minima=[r['month'] for r,g in zip(panel,gaps) if g-min(gaps)<1.e-9]))
        shorter = []
        for label,(qt,mt,ct) in windows.items():
            shorter.append(dict(start=label,n=len(qt),
                                lower=[dist(qt,mt,mt,a,h,cal=ct) for h in (1,2,3,None)]))
        shift = [dict(h=h,lower=dist(q,m,s['calendar'],a,h,cal=shifted),
                      peak=daily(shifted,points,q,m,a,h),
                      april30=daily(shifted,points,q,m,a,h,day)) for h in (1,2,3)]
        q0,m0 = [np.column_stack([w,w]) for w in (q.mean(1),c)]
        cuts = [r['month'] for r in panel[1:] if r['announced_change']=='True']
        breaks = []
        for cut in ([PLAN['renamed']],cuts):
            reg = [sum(x<=mo for x in cut) for mo in points]
            breaks.append(dict(at=cut,lower=[dist(q,m,s['calendar'],a,h,regimes=reg)
                                               for h in (0,1,2,3,None)]))
        initial = dist(q,m,s['calendar'],a,None,cal=cal,minimize_initial=True)
        scenarios.append(dict(survival=a,clocks=clocks,weekly=variants,omit=omit,windows=shorter,
                              earlier_stamp=shift,free_breaks=breaks,min_initial=initial,
                              centers_6_7_8=[dist(q0,m0,m0,a,h,cal=exact) for h in (6,7,8)]))
    details = []
    examples = []
    for name,model in [('last',None),('calendar',exact)]:
        y0 = np.repeat(s[name].mean(1,keepdims=True),2,axis=1)
        witness = varying(q,m,y0,1.,fixed=True,cal=model,cash=c)
        errors.append(witness['residual'])
        examples.append(dict(clock=name,step=witness['value']))
        for i,r in enumerate(panel):
            details.append(dict(month=r['month'],clock=name,stock=witness['stock'][i],
                                wait=witness['wait'][i],**{k:witness[k][i-1] if i else ''
                                for k in ('early','pickup','lag')}))
        if model is not None:
            ledger,worst = replay(panel,model[-1],witness)
            errors.append(worst)
    result = dict(sha256_lf=fingerprints(FILES),plan=PLAN,day_bounds=calendar_days,alignment=counts,calendar=cal[-1],
                  april30_included_bound=(volume[day]+.5)*30/points['2025-04'],
                  scenarios=scenarios,examples=examples,checks=len(errors),max_error=max(errors),
                  ledger_intervals=len(ledger))
    return result,{'examples.csv':details,'ledger.csv':ledger}



def validate(v):
    check_hashes(v, FILES)
    pc.validate(read(pc.OUT))
    require(v['plan']==PLAN and v['alignment']==dict(at_end=3,straddle=11,other=3,nearest_after=5)
            and v['calendar']==dict(weeks=67,visits=71,knots=87)
            and v['checks']==353 and 0<=v['max_error']<PLAN['tolerance']
            and v['ledger_intervals']==80, 'Calendar or certificates')
    require([s['survival'] for s in v['scenarios']]==PLAN['survival'],'Loss assumptions')
    eps = PLAN['tolerance']

    def nested(series,n):
        require(len(series)==n and all(np.isfinite(z) and z>=0 for z in series) and
                all(r<=l+eps for l,r in zip(series,series[1:])), 'Nested constraints')

    windows = [(PLAN['window'][0],0.,0),(PLAN['window'][0],.05,0),
               (PLAN['window'][0],0.,1),('2024-09',0.,0),(PLAN['renamed'],0.,0)]
    for i,(case,spec) in enumerate(zip(v['day_bounds'],windows,strict=True)):
        require((case['start'],case['weekly'],case['days_earlier'])==spec,'Daily timing')
        nested([case['at_most_13'],case['at_most_13_free']],2)
        require(0<=case['at_least_4']<1 and 0<=case['at_least_14_free']<1,'Daily restrictions')
        nested(case['peak_14_21_31'],3 if i==0 else 0)
    for scenario in v['scenarios']:
        clocks = scenario['clocks']
        require(list(clocks)==PLAN['clocks'],'Stock dates')
        for c in clocks.values():
            nested(c['max_delay_0_to_8']+[c['no_cap']],10)
            nested([c['no_rescale'],c['no_cap']],2)
            nested([1.,c['spread'],c['step']],3)
            nested([1.,c['step_no_rescale'],c['step']],3)
            require(0<=c['reverse_no_cap']<1,'Reverse')
        main = clocks['calendar']
        values = main['max_delay_0_to_8']
        require(main['no_cap']<eps and 0<scenario['min_initial']<1,'Initial queue')
        nested(scenario['centers_6_7_8'],3)
        require(all(x+eps>=y for x,y in zip(scenario['centers_6_7_8'],values[6:])),
                'Reported centers')
        upper = [values[h] for h in (1,3,6)]
        for r,tol in zip(scenario['weekly'],PLAN['weekly_relaxation'],strict=True):
            nested(r['lower'],3)
            require(r['relative']==tol and all(y<=x+eps for x,y in zip(upper,r['lower'])),
                    'Weekly relaxation')
            upper = r['lower']
        for r,h in zip(scenario['omit'],[1,3,6],strict=True):
            nested([values[h],r['worst'],r['best']],3)
            require(r['h']==h and r['minima'] and set(r['minima']).issubset(pc.SPAN),'Holdout')
        for r,m in zip(scenario['windows'],['2024-09',PLAN['renamed']],strict=True):
            require(r['start']==m and r['n']==len(months(m,pc.SPAN[-1])),'Subwindow')
            nested(r['lower'],4)
        upper = [*values[:4],main['no_cap']]
        for r,cut in zip(scenario['free_breaks'],[['2025-02'],['2024-11','2025-02']],strict=True):
            nested(r['lower'],5)
            require(r['at']==cut and all(y<=x+eps for x,y in zip(upper,r['lower'])),
                    'Coverage relaxation')
            upper = r['lower']
        require(0<v['april30_included_bound']<30,'Irregular output')
        for r,h in zip(scenario['earlier_stamp'],[1,2,3],strict=True):
            require(r['h']==h and 0<=r['lower']<eps and 0<=r['april30']<=r['peak']+eps,
                    'Earlier stock stamps')
    for r,key in zip(v['examples'],['last','calendar'],strict=True):
        require(r['clock']==key,'Constructive example')
        nested([1.,r['step'],v['scenarios'][0]['clocks'][key]['step_no_rescale']],3)
    if 'local_sha256' in v:
        require(set(v['local_sha256'])=={'ledger.csv','examples.csv'} and
                all(len(x)==64 and int(x,16)>0 for x in v['local_sha256'].values()),'Private ledger')
    return v


def run(base, out):
    folder = private_directory(out)
    record,tables = evaluate(*load(base))
    return finish(folder,validate(record),tables)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.base or args.out:
        require(args.base and args.out,'Both paths required')
        result = run(args.base,args.out)
        if args.publish:
            write_json(OUT,result)
        elif OUT.exists():
            require(result==validate(read(OUT)),'Full rerun differs from stored audit')
    else:
        require(not args.publish,'Recompute to publish')
        result = validate(read(OUT))
    print(result['checks'],result['max_error'],result['examples'])
    for item in result['scenarios']:
        print(item['survival'],item['clocks']['calendar'])
