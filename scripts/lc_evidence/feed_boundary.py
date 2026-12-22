"""Finite, fully announced own-ore shortfalls with a local terminal closure.

Each dated boundary problem is deterministic. Explicitly check the nonlinear
unscaled rows, including all forward conditions, before comparing responses.
No unannounced future innovations or stochastic simulation enter this module.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import feed_access as feed
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_feed_boundary_20261223.json'
FILES = list(dict.fromkeys([*feed.FILES,Path(feed.__file__).resolve(),Path(__file__).resolve()]))
KEYS = ['same_all_peak_4','214_buffer_peak_4']
ROUTES = ['sc','mica','salt']
LOSSES = [.01,.05]
HORIZONS = [68,100]
SCENARIOS = list(product(ROUTES[:2],[0,1],[1,3],LOSSES))
OBS = ['spot','forward','q','planned','c','j','capacity','inv','earmarked','client','physical',
       'own','toll','q_sc','q_mica','q_salt','a_sc','a_mica','a_salt','fee','w','ds']
ORE = ['buy','stock','shadow','use']
COLUMNS = OBS+['basis']+[k+'_'+r for k in ORE for r in ROUTES[:2]]
ORIGINAL = ['raw','state','terminal','production','allocation','cost','activity','history','capacity',
            'deliveries','contracts','ore_account','ore_condition','downstream','cash',
            'resources','accounts','asset']
SLACK = ['financial','cells','contract','receipt','free','stock','physical_start']
REPORTED = ['spot','basis','q','q_sc','q_mica','q_salt','inv','physical','planned','c',
            'buy_sc','buy_mica','stock_sc','stock_mica','use_sc','use_mica']
BALANCE = ['divert','draw','use_cut','start','depletion','total','other','toll']
AREAS = [12,24,36]
SALES = ['flexible','ordered','inventory','decay','price_area','quantity_loss','check']
# The long horizon is a separate boundary problem. Compare dates 0 to 35,
# including the notice, first loss, last loss and first restored month.
LIMIT = dict(raw=1.e-8,settlement=1.e-12,solver=5.e-11,linear=1.e-8,
             tail=1.e-7,months=36,chord=30,newton=8,halvings=12)
PLAN = dict(cases=KEYS,family='joint',carry=[False,True],routes=ROUTES[:2],
            lead=[0,1],duration=[1,3],loss=LOSSES,horizons=HORIZONS,limit=LIMIT,
            observations=COLUMNS,reported=REPORTED,balance=BALANCE,tests=ORIGINAL,slack=SLACK,
            supplementary=dict(months=AREAS,extra=SALES,rule='Post-inspection cumulative '
                               'accounts from notice, all dated pairs, descriptive only.'),
            stages=['notice','first','last','restored'],
            scope='Announced deficits as a fraction of normal own volume. Anchor initial state. '
                  'Terminal controls from the local graph, excluded from dated Euler residuals. '
                  'Holdings fixed at the selected zero-risk limit. No positive-risk policy.')
EPS = 1.e-23


def peak(*v):
    return float(max(np.max(np.abs(x)) for x in v))


def floor(*v):
    return float(min(np.min(x) for x in v))


def forcing(route,lead,duration,loss,horizon):
    require((route,lead,duration,loss) in SCENARIOS and horizon in HORIZONS,
            'Declared scenario only')
    d = np.zeros((horizon+1,2))
    d[lead:lead+duration,ROUTES.index(route)] = loss
    return d


def tangent(s,d):
    """Reverse offsets, then compare all dates to a direct block factorization."""
    ns,j = s.m.ns,s.J
    future = j['fxp']+j['fyp']@s.G
    A = j['fy']+future@j['ty']
    off = -np.linalg.solve(A,np.column_stack([j['fd']+future@j['td'],j['fdp'],j['fyp']]))
    v = np.zeros((len(d),s.width))
    x,y = v[:,:ns],v[:,ns:]
    b = np.zeros_like(y)
    for h in reversed(range(len(d)-1)):
        b[h] = off@np.r_[d[h],d[h+1],b[h+1]]
    for h in range(len(d)):
        y[h] = s.G@x[h]+b[h]
        if h+1<len(d):
            x[h+1] = j['tx']@x[h]+j['ty']@y[h]+j['td']@d[h]
    exact = s.stacked(d)
    test = s.residual(1j*EPS*v,1j*EPS*d).imag/EPS
    return v,dict(block=peak(v-exact),direction=peak(test))


def jacobian(s,v,d):
    """Recompute the exact sparse boundary Jacobian at a finite path.

    Nearest-date dependence allows three-color complex differentiation.
    This fallback changes numerical iteration only. The same residuals,
    closure, forcing and acceptance limits apply throughout.
    """
    n,w = v.shape
    block = np.zeros((n,3,w,w))
    rows = np.arange(n)
    for color in range(3):
        dates = rows[color::3]
        for col in range(w):
            trial = v.astype(complex)
            trial[dates,col] += 1j*EPS
            deriv = s.residual(trial,d).imag/EPS
            block[rows,(color-rows+1)%3,:,col] = deriv
    # block[t,k] has column date t+k-1, k=0,1,2.
    ok = (rows[:,None]+np.arange(3)-1)
    mask = (ok>=0)&(ok<n)
    indptr = np.r_[0,np.cumsum(mask.sum(1))]
    B = sparse.bsr_matrix((block[mask],ok[mask],indptr),shape=(n*w,n*w))
    return splu(B.tocsc())


def solve(s,d):
    """Save the last iterate and stopping trace on failure as well as success."""
    require((d[-1]==0.).all() and d.shape==(len(d),2),'Terminal loss must be zero')
    v = np.zeros((len(d),s.width))
    base = s.factor(len(d)-1)
    trace = []
    mode = 'chord'
    newton = 0
    for it in range(LIMIT['chord']+LIMIT['newton']+1):
        f = s.residual(v,d)
        norm = peak(f)
        require(np.isfinite(norm),'Nonfinite finite-path equations')
        trace.append(float(norm))
        if norm<LIMIT['solver']:
            return v,dict(status='solved',method=mode,trace=trace)
        if newton==LIMIT['newton']:
            break
        if it>=LIMIT['chord']:
            mode = 'newton'
        lu = base if mode=='chord' else jacobian(s,v,d)
        newton += int(mode=='newton')
        dv = lu.solve(f.ravel()).reshape(v.shape)
        for i in range(LIMIT['halvings']+1):
            trial = v-dv*2.**(-i)
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                nxt = s.residual(trial,d)
            if np.isfinite(nxt).all() and peak(nxt)<norm:
                v = trial
                break
        else:
            if mode=='newton':
                break
            mode = 'newton'
    return v,dict(status='stalled',method=mode,trace=trace)


def capital(m,x,z,rent,wi):
    """Date the two construction and two ramp stages, investment and envelopes."""
    p = m.p
    dep = 1.-p.depreciation
    J = z['j']
    risk = z['shadow']
    k = x[:,6]+x[:,9:11]@p.ramp_weights
    change = m.change*(J-x[:,8])
    price = p.pj_bar*np.exp(x[:,2])
    load = p.congestion*x[:,7:9].sum(1)
    spending = (price+load+.5*p.chi_j*J)*J+.5*change*(J-x[:,8])
    future = risk[1:]*wi[:,None]
    current = risk[:-1]
    equations = peak((price+load+p.chi_j*J+change)[:-1]-future[:,2],
        current[:,0]-rent[:-1]-dep*future[:,0],
        current[:,1]+p.congestion*J[:-1]-future[:,3],
        current[:,2]+p.congestion*J[:-1]-change[:-1]-future[:,1],
        current[:,3]-p.ramp_weights[0]*rent[:-1]-dep*future[:,4],
        current[:,4]-p.ramp_weights[1]*rent[:-1]-dep*future[:,0])
    history = peak(k-z['capacity'],x[1:,6]-dep*(x[:-1,6]+x[:-1,10]),
                   x[1:,7]-x[:-1,8],x[1:,8]-J[:-1],x[1:,9]-x[:-1,7],
                   x[1:,10]-dep*x[:-1,9],z['dJ']-change,z['cj']-spending)
    return spending,history,equations


def deliveries(m,x,z,fee_delta,wi,wd):
    """Free, earmarked and customer tons; purchased input, orders and advance payment."""
    p = m.p
    P,Q,I,C = (z[k] for k in ['spot','q','inv','c'])
    L = x[:,19]
    soon = (1-m.late)*C+m.late*x[:,5]
    prior = p.inventory_survival*x[:,18]
    normal,early = (1-m.e)*L,m.e*soon/p.inventory_survival
    batches = normal+early
    T = m.tau*batches
    used = normal+z['ds']
    hurry = m.share*used-prior
    urgency = m.u*hurry
    delta = m.xi*(T-m.theta*Q)
    material = .5*p.m_bar*np.exp(x[:,1])
    unit = P+delta+fee_delta-material
    net = P-m.share*urgency
    # Producer receives sales, ordinary and prepaid deliveries, plus the
    # explicitly reimbursed share of toll ore. Customer pays reserved storage.
    flow = P*z['ds']+(P*(1-m.tau)+unit*m.tau)*normal
    flow += (net*(1-m.tau)+(unit-m.share*urgency)*m.tau)*early+material*T
    storage = p.storage_linear*(I+early)+.5*p.storage_quadratic*I**2+.5*m.kI*(I-x[:,18])**2
    flex = .5*(m.u*hurry**2+m.xi*(T-m.theta*Q)**2+m.k*(Q-x[:,17])**2)
    ordering = .5*p.adjustment_c*(C-x[:,5])**2
    match = peak(T-z['toll'],Q-T-z['own'],z['hurry']-hurry,z['U']-urgency,
                 z['physical_delivery']-L-z['ds'],z['batch_new']-batches,
                 z['committed_own']-(1-m.tau)*batches,Q-batches-z['unassigned'],
                 z['inv']+early-z['physical'],Q+prior+m.e*L-z['physical']-L-z['ds'],
                 z['earmarked']-(1-m.tau)*early,z['client']-m.tau*early,
                 x[1:,18]-I[:-1],x[1:,19]-soon[:-1],x[1:,5]-C[:-1],x[1:,4]-Q[:-1],
                 x[1:,17]-z['planned'][:-1],L-z['due'],soon-z['due_next'],unit-z['fee'],
                 z['ac']-ordering,z['extra']-flex,z['charge']-delta-fee_delta)
    slack = floor(I,early,T,L,z['ds'],Q-batches,hurry,(1-m.share)*used-m.tau*normal,
                  net,unit-m.share*urgency,z['client'],z['earmarked'],z['planned'],C)
    marginal = p.alpha_c*z['pb']*z['yb']/L-(1-m.e)*(P+m.tau*(delta+fee_delta))
    pre = m.e/p.inventory_survival*(net+m.tau*(delta+fee_delta)+m.charge_store)
    due = z['shadow_due']
    adjust = m.kI*(I-x[:,18])
    foc = peak(z['planned'][:-1]-Q[1:],
               net[:-1]+p.storage_linear+p.storage_quadratic*I[:-1]+adjust[:-1]
               -wi*(p.inventory_survival*(net[1:]+urgency[1:])+adjust[1:]),
               due[:-1]+pre[:-1]-wd*marginal[1:],
               p.adjustment_c*(C-x[:,5])[:-1]-(1-m.late)*due[:-1]
               -wd*(m.late*due[1:]+p.adjustment_c*(C[1:]-C[:-1])))
    return dict(cash=flow,store=storage,client=p.storage_linear*early,extra=flex,order=ordering,
                match=match,slack=slack,foc=foc,delta=delta,net=net)


def minerals(m,x,z,d,v,own,wi):
    """Cash cost and ore balance in levels, priced from independent controls."""
    unit = m.c0.spot
    base = (m.shares-m.ded*m.mix)[:2]*m.c0.q
    rho = unit*v[:,-2:]
    buy = z['raw_buy']
    flow = own[:,:2]/base
    start,end = z['raw_start'],z['raw_end']
    rebalance = buy-1.+d
    if m.storage:
        balance = peak(start-x[:,25:27],start[1:]-end[:-1],start[0],
                       start+buy-flow-end,rebalance*unit-rho)
        euler = peak(rho[:-1]+unit*end[:-1]-wi[:,None]*rho[1:])
        reserve = floor(1.+start,1.+end)
    else:
        balance = peak(start,end,buy-flow)
        euler = peak(unit*rebalance[:-1]-rho[:-1])
        reserve = None
    # Input access is purchased at the margin, while base material is
    # charged on use. Do not add rho times use as a second payment.
    expense = .5*unit*((rebalance**2+end**2)@base)
    check = peak(balance,z['raw_rho']-rho,z['raw_use']-flow,z['raw_loss']-d,
                 z['raw_cost']-expense,m.feed0-base,m.kR-unit,m.kB-unit)
    return dict(cost=expense,account=check,euler=euler,reserve=reserve,receipt=floor(buy),
                pressure=np.column_stack([rho,np.zeros(len(rho))]))


def cells(m,x,z,d,v,wi):
    """Six actual tonnages give both marginal values and the total resource bill."""
    p = m.p
    def col(k):
        return np.column_stack([z[k+'_'+r] for r in ROUTES])
    a,amount,toll = col('a'),col('q'),col('toll')
    K = x[:,6]+x[:,9:11]@p.ramp_weights
    active = a*m.shares
    installed = K[:,None]*m.shares
    consigned = m.ded*m.mix*a
    direct = active-consigned
    own = amount-toll
    ore = minerals(m,x,z,d,v,own,wi)
    r = m.c0.q/m.A
    center = p.alpha_q*r**m.b
    dm = p.m_bar*np.expm1(x[:,1:2])

    def segment(volume,hours,slope,exposure):
        intensity = volume/hours
        gap = intensity-r
        mc = center+gap*slope+dm*exposure
        cost = hours*(center*r/(1+m.b)+gap*(center+.5*slope*gap))+volume*dm*exposure
        return cost,mc,cost-mc*volume

    own_cash,own_mc,own_gain = segment(own,direct,m.slopes,m.expo)
    toll_cash,service,toll_gain = segment(toll,consigned,m.b*center/r,1.)
    mc = own_mc+ore['pressure']
    # Reconstruct the common unwedged marginal cost from the aggregate
    # output requirement, without calling the dispatch optimizer.
    common = ((own-r*direct+direct*dm*m.expo/m.slopes).sum(1)/
              (direct/m.slopes).sum(1))
    old_rate = r+(common[:,None]-dm*m.expo)/m.slopes
    extra = .5*(direct*m.slopes*(own/direct-old_rate)**2).sum(1)
    shift = mc[:,2]-center-common
    changing = active-m.shares*x[:,20:23]
    effort = installed*m.cscale*(active/installed)**m.eta/m.eta
    switch = .5*m.chi*changing**2/installed
    rent = ((m.eta-1)*effort+switch).sum(1)/K
    # Hours FOC holds own output fixed. The marginal ore price cancels
    # from the derivative of the within-cell processing expenditure.
    change = m.chi*changing/installed
    entry = (own_gain+toll_gain+m.eta*effort)/active+change
    fee = service@m.mix-mc[:,2]
    line = (own_cash+toll_cash+effort+switch).sum(1)+ore['cost']
    expense = p.m_bar*z['q']+line+.5*p.adjustment_q*(z['q']-x[:,4])**2
    ref = p.alpha_q*(z['q']/K)**p.nu_q
    ledger = peak(z['cq']-expense,z['line_expense']-line+dm[:,0]*z['q'],
                  z['delta_MC']-mc[:,2]+dm[:,0]+ref,
                  z['delta_rent']-rent+p.nu_q/(1+p.nu_q)*ref*z['q']/K,
                  col('change')-change,col('entry')-entry,z['seg_fee']-fee,
                  z['raw_dispatch']-extra,z['raw_raise']-shift,z['raw_rate']-own/direct)
    allocation = peak(z['q']-amount.sum(1),z['own']-own.sum(1),toll-m.mix*z['toll'][:,None],
                      z['active']-active.sum(1),x[1:,20:23]-a[:-1],
                      mc-mc[:,2:3],col('feed')-m.usable*active)
    slack = floor(own,toll,active,installed-active,K-z['q'],p.m_bar+dm*m.expo,
                  m.usable*direct-own,m.usable*consigned-toll)
    return dict(ore=ore,cost=expense,ledger=ledger,allocation=allocation,
                hours=peak(active/installed),intensity=peak(own/direct,toll/consigned)/m.usable,
                activity=peak(entry[:-1]-wi[:,None]*change[1:]),
                slack=slack,fee=fee,rent=rent,mc=mc[:,2])


def finance(s,x,z,cost,goods,spending,sdf):
    """Check positions, all three futures FOCs, solvency and the four budgets."""
    m = s.m
    p = m.p
    Q,P,F,W = (z[k] for k in ['q','spot','forward','w'])
    prior = np.column_stack([x[:,11:14],-x[:,11:14].sum(1)])
    holdings = np.column_stack([x[:,14:16],-x[:,14:16].sum(1)])
    settlement = holdings*(P-x[:,16])[:,None]
    bonds = z['next_bonds']
    disc = z['bond_price']
    service = z['consumption']+disc[:,None]*bonds-prior
    service[:,1:] -= settlement
    service[:,0] -= W*z['nw']
    service[:,1] += W*Q/p.al+cost+spending+goods['store']-goods['client']+goods['extra']-goods['cash']
    service[:,2] += W*z['nd']+goods['cash']+goods['client']+goods['order']-z['pb']*z['yb']
    resources = z['output']-z['consumption'].sum(1)-cost-spending
    resources -= goods['store']+goods['extra']+goods['order']
    encumbered = p.collateral_bar*np.exp(x[:,3])*P*abs(z['h'][:,2])
    equity = disc*bonds[:,3]
    funding = dict(credit=floor(prior[:,:3]-p.debt_floors,bonds[:,:3]-p.debt_floors),
                   collateral=floor(equity-encumbered),wealth=floor(prior[:,3]+settlement[:,2]),
                   use=peak(encumbered/equity) if floor(equity)>0. else None,
                   variation=peak(settlement),exposure=peak(z['h'])/float(m.c0.q),
                   producer_transfer=float(settlement[0,0]),later=peak(settlement[1:]))
    slack = floor(funding['credit'],funding['collateral'],funding['wealth'],z['consumption'],disc)
    return dict(cash=peak(service[:-1]),resources=peak(resources[:-1]),
                settlement=peak(z['h']-s.hedge,holdings-s.hedge,settlement.sum(1),
                                z['h'].sum(1),bonds.sum(1),x[1:,16]-F[:-1]),
                accounts=peak(x[1:,11:14]-bonds[:-1,:3]),
                asset=peak(disc[:-1,None]-sdf,sdf[:,1:]*(P[1:]-F[:-1])[:,None],P[1:]-F[:-1]),
                margin=slack,funding=funding)


def downstream(m,x,z):
    p = m.p
    wage = z['w']
    demand = p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*z['ds']**p.alpha_s*x[:,19]**p.alpha_c
    share = 1./(1.+(1.-p.omega_bar)/p.omega_bar*np.exp(-x[:,0]))
    income = z['pb']*demand
    ces = (1.-share)*z['p0']**(1.-p.epsilon)+share*z['pb']**(1.-p.epsilon)
    labor = p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
    return peak(demand-z['yb'],income*p.alpha_s-z['spot']*z['ds'],wage*z['nd']-income*p.labor_share,
                z['p0']*p.a0-wage,z['y0']-z['n0']*p.a0,z['yb']-share*z['pb']**(-p.epsilon)*z['output'],
                z['y0']-(1.-share)*z['p0']**(-p.epsilon)*z['output'],
                z['nw']-z['n0']-z['nd']-z['q']/p.al,ces[:-1]-1.,(labor-wage)[:-1])


def audit(s,d,v):
    """Nonterminal FOCs and resource feasibility. No imposed stationarity of wealth."""
    m = s.m
    p = m.p
    x,z = s.decode(v,d)
    sdf = p.beta*(z['consumption'][1:]/z['consumption'][:-1])**(-np.array(p.gamma))
    wi,wd = sdf[:,1],sdf[:,2]
    a = cells(m,x,z,d,v,wi)
    b = deliveries(m,x,z,a['fee'],wi,wd)
    j,history,capacity = capital(m,x,z,a['rent'],wi)
    f = finance(s,x,z,a['cost'],b,j,sdf)
    mcost = b['net']+m.theta*b['delta']-z['w']/p.al-p.m_bar-a['mc']-m.k*(z['q']-x[:,17])
    production = mcost[:-1]-p.adjustment_q*((z['q']-x[:,4])[:-1]-wi*np.diff(z['q']))
    ore = a['ore']
    raw = s.conditions(x,z,scaled=False)
    check = dict(raw=peak(raw),state=peak(x[0]-s.center,x[:,0:4],x[:,23:25],
                                        v[1:,:m.ns]-s.transition(x,z)[:-1]),
                 terminal=peak(v[-1,m.ns:]-s.G@v[-1,:m.ns]),production=peak(production),
                 allocation=a['allocation'],cost=a['ledger'],activity=a['activity'],
                 history=history,capacity=capacity,deliveries=b['match'],contracts=b['foc'],
                 ore_account=ore['account'],ore_condition=ore['euler'],downstream=downstream(m,x,z),
                 cash=f['cash'],resources=f['resources'],accounts=f['accounts'],asset=f['asset'])
    bounds = dict(financial=f['margin'],cells=a['slack'],contract=b['slack'],receipt=ore['receipt'],
                  free=floor(z['inv']),stock=floor(z['physical']),physical_start=floor(x[:,6:11]))
    if m.storage:
        bounds['ore'] = ore['reserve']
    return x,z,dict(error=check,settlement=f['settlement'],funding=f['funding'],slack=bounds,hours=a['hours'],
                    intensity=a['intensity'])


def view(s,z):
    """Level changes scaled at the anchor. Ore stocks are already in months."""
    base = s.anchor
    levels = np.column_stack([z[k]/base[k]-1. for k in OBS])
    return np.column_stack([levels,(z['forward']-z['spot'])/s.m.c0.spot,
                            z['raw_buy']-1.,z['raw_end'],z['raw_rho']/s.m.c0.spot,z['raw_use']-1.])


def account(s,z,scenario,months=None):
    """Conservation during disruption or from notice. Positive draw is depletion."""
    route,lead,duration,loss = scenario
    lead,end = (lead,lead+duration) if months is None else (0,months)
    j = ROUTES.index(route)
    scale = duration*loss
    dates = slice(lead,end)
    def delta(k):
        return float(np.sum(z[k][dates]-s.anchor[k]))
    before = float(z['raw_start'][lead,j])
    after = float(z['raw_end'][end-1,j])
    tons = scale*s.m.feed0[j]
    own_other = sum(delta('q_'+k)-delta('toll_'+k) for k in ROUTES if k!=route)
    return dict(divert=float(np.sum(z['raw_buy'][dates,j]-1.+z['raw_loss'][dates,j])/scale),
                draw=float((before-after)/scale),
                use_cut=float(np.sum(1.-z['raw_use'][dates,j])/scale),
                start=before/scale,depletion=-after/scale,total=-delta('q')/tons,
                other=float(own_other/tons),toll=float(delta('toll')/tons))


def cumulative(s,z,scenario,n):
    """Two exact decompositions of output losses. No extrapolated tail."""
    route,lead,length,loss = scenario
    a = account(s,z,scenario,n)
    j = ROUTES.index(route)
    unit = s.m.feed0[j]*loss*length
    baseline = s.anchor
    def below(k):
        return float(np.sum(baseline[k]-z[k][:n]))
    # Q + survival * old free stock = flexible use + batches + end free stock.
    free = baseline['inv'][0]-z['inv'][:n]
    inventory = float(free[-1]/unit)
    decay = float((1.-s.m.p.inventory_survival)*free[:-1].sum()/unit)
    # Sum current pricing of access across dates. Under the carry rule
    # reserve deviations satisfy a separate discounted stock Euler equation.
    p = z['raw_rho'][:,j]/s.m.c0.spot
    identity = abs(a['divert']-float(p[:n].sum()/(loss*length)))
    if s.m.storage:
        w = z['bond_price']
        dual = -p[0]+w[n-1]*p[n]+np.sum((w[:n-1]-1.)*p[1:n])
        identity = max(identity,float(abs(dual-z['raw_end'][:n,j].sum())))
    return dict(**a,flexible=below('ds')/unit,ordered=below('batch_new')/unit,
                inventory=inventory,decay=decay,price_area=-below('spot')/s.m.c0.spot,
                quantity_loss=below('q')/s.m.c0.q,check=float(identity))


def area_error(a):
    residual = a['total']-sum(a[k] for k in SALES[:4])
    return max(imbalance(a),abs(residual),abs(a['check']))


def imbalance(a):
    return max(abs(1.-a['divert']-a['draw']-a['use_cut']),
               abs(a['draw']-a['start']-a['depletion']),
               abs(a['use_cut']-a['total']-a['other']-a['toll']))


def status(case):
    q = case['audit']
    reason = []
    if case['solve']['status']!='solved' or case['solve']['trace'][-1]>=LIMIT['solver']:
        reason.append('iterations')
    if max(case['linear'].values())>=LIMIT['linear']:
        reason.append('tangent')
    reason.extend(k for k,v in q['error'].items() if v>=LIMIT['raw'])
    if max(q['settlement'],q['funding']['later'])>=LIMIT['settlement']:
        reason.append('settlement')
    reason.extend('slack_'+k for k,v in q['slack'].items() if v<=0.)
    if max(q['hours'],q['intensity'])>=1.:
        reason.append('capacity')
    if imbalance(case['account'])>=LIMIT['raw']:
        reason.append('balance')
    for n,a in case['areas'].items():
        if area_error(a)>=LIMIT['raw']:
            reason.append('ledger_'+n)
    return reason


def estimate(s,scenario,horizon,archive=None):
    d = forcing(*scenario,horizon)
    if archive is None:
        v,steps = solve(s,d)
    else:
        v,steps = archive
    x,z,a = audit(s,d,v)
    finite = view(s,z)
    predicted,linear = tangent(s,d)
    _,aux = s.decode(1j*EPS*predicted,1j*EPS*d)
    reference,y = s.linear(d)
    linear.update(controls=peak(predicted-reference),observations=peak(feed.observables(aux).imag/EPS-y))
    first = view(s,aux).imag/EPS
    route,lead,length,loss = scenario
    stages = [0,lead,lead+length-1,lead+length]
    cols = [COLUMNS.index(k) for k in REPORTED]
    errors = np.max(abs(finite-first),axis=0)
    case = dict(solve=steps,linear=linear,audit=a,account=account(s,z,scenario),
                areas={str(n):cumulative(s,z,scenario,n) for n in AREAS},
                finite=finite[stages][:,cols].tolist(),slope=(first[stages][:,cols]/loss).tolist(),
                distance=errors.tolist(),secant=(errors/loss).tolist())
    case['failures'] = status(case)
    require(np.isfinite(finite).all() and np.isfinite(first).all(),'Nonfinite path data')
    close(peak(s.residual(v,d)),steps['trace'][-1],1.e-12)
    # Keep each path's decisions, flows, condition residuals and any failed case.
    payload = dict(v=v,d=d,x=x,finite=finite,tangent=first,raw=s.conditions(x,z,False),
                   normalized=s.residual(v,d),bonds=z['next_bonds'],consumption=z['consumption'],
                   control=predicted,rho=z['raw_rho'],buy=z['raw_buy'],use=z['raw_use'],
                   beginning=z['raw_start'],ending=z['raw_end'])
    return case,payload


def pair(s,scenario,prefix,cache,prior=None):
    scenarios = {}
    finite,first = [],[]
    failures = []
    for h in HORIZONS:
        name = prefix+'_'+str(h)+'_'
        prior_run = None if prior is None else (cache[name+'v'],prior['paths'][str(h)]['solve'])
        record,data = estimate(s,scenario,h,prior_run)
        scenarios[str(h)] = record
        failures.extend([str(h)+'/'+k for k in record['failures']])
        if prior is None:
            cache.update({name+k:t for k,t in data.items()})
        else:
            for k,t in data.items():
                require(np.array_equal(cache[name+k],t),'Saved path differs from audit '+name+k)
        finite.append(data['finite'])
        first.append(data['tangent'])
    diff = finite[0]-finite[1][:len(finite[0])]
    check = dict(impact=peak(diff[:12]),front=peak(diff[:LIMIT['months']]),full=peak(diff),
                 by_series=np.max(abs(diff[:LIMIT['months']]),axis=0).tolist(),
                 tangent=peak(first[0]-first[1][:len(first[0])]))
    if check['front']>=LIMIT['tail']:
        failures.append('early_terminal_effect')
    if check['tangent']>=LIMIT['linear']:
        failures.append('linear_terminal_effect')
    return dict(scenario=list(scenario),paths=scenarios,closure=check,failures=failures)


def title(key,storage):
    return key+('_reserve' if storage else '_flow')


def check_case(record,storage,loss):
    audit = record['audit']
    steps = record['solve']
    require(steps['status'] in ['solved','stalled'] and steps['method'] in ['chord','newton']
            and 1<=len(steps['trace'])<=LIMIT['chord']+LIMIT['newton']+1 and
            np.isfinite(steps['trace']).all() and min(steps['trace'])>=0. and
            (np.diff(steps['trace'])<0.).all(),'Iteration record')
    require(list(audit['error'])==ORIGINAL and list(audit['slack'])==SLACK+(['ore'] if storage else [])
            and list(record['linear'])==['block','direction','controls','observations']
            and list(record['account'])==BALANCE,'Ledger coverage')
    for key in ['finite','slope']:
        a = np.array(record[key])
        require(a.shape==(4,len(REPORTED)) and np.isfinite(a).all(),'Reported responses')
    bounds = np.array(record['distance'])
    require(bounds.shape==(len(COLUMNS),) and min(bounds)>=0.,'Finite difference')
    close(peak(np.array(record['secant'])*loss-bounds),0.,1.e-13)
    rows = np.array(record['finite'])-loss*np.array(record['slope'])
    require(np.isfinite(bounds).all() and np.max(abs(rows)-bounds[[COLUMNS.index(k) for k in REPORTED]])
            <1.e-12,'Pointwise response check')
    require(min(audit['error'].values())>=0. and min(record['linear'].values())>=0. and
            audit['settlement']>=0. and record['failures']==status(record),'Pass/fail state')
    f = audit['funding']
    require(list(f)==['credit','collateral','wealth','use','variation','exposure','producer_transfer','later'] and
            min(f['credit'],f['collateral'],f['wealth'])>=audit['slack']['financial'] and
            ((f['use'] is None or f['use']>=1.)==(f['collateral']<=0.)),'Funding slacks')
    require(list(record['areas'])==list(map(str,AREAS)) and
            all(list(a)==BALANCE+SALES for a in record['areas'].values()),'Cumulative windows')
    if not storage:
        a = record['account']
        require(a['draw']==a['start']==a['depletion']==0.,'No ore in flow rule')
    return record['failures']


def contrast(v):
    """Compare solved policies on the same relative deficit. Use signed areas."""
    rows = []
    for key in KEYS:
        flow,stock = [v['models'][title(key,r)]['pairs'] for r in [False,True]]
        for i,scenario in enumerate(SCENARIOS):
            for h in map(str,HORIZONS):
                f,g = [a[i]['paths'][h] for a in (flow,stock)]
                ok = not (flow[i]['failures'] or stock[i]['failures'])
                for n in map(str,AREAS):
                    x,y = f['areas'][n],g['areas'][n]
                    def gap(k):
                        return float(y[k]-x[k])
                    def ratio(k):
                        return float(y[k]/x[k]) if abs(x[k])>LIMIT['tail'] else None
                    def initial(k):
                        pos = REPORTED.index(k)
                        a,b = f['finite'][1][pos],g['finite'][1][pos]
                        return float(b/a) if abs(a)>LIMIT['tail'] else None
                    r,l,w,d = scenario
                    rows.append(dict(design=key,ore=r,lead=l,duration=w,loss=d,horizon=h,
                                     valid=ok,months=n,first_price_ratio=initial('spot'),
                                     first_output_ratio=initial('q'),
                                     price_ratio=ratio('price_area'),output_ratio=ratio('quantity_loss'),
                                     **{'gap_'+k:gap(k) for k in [*BALANCE,*SALES[:-1]]}))
    return rows


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['models'])==[title(k,r) for k,r in product(KEYS,[False,True])]
            and len(bytes.fromhex(v['archive_sha256']))==32,'Design')
    failures = []
    for key,storage in product(KEYS,[False,True]):
        label = title(key,storage)
        info = v['models'][label]
        quality = info['quality']
        require(info['states']==25+2*storage and info['controls']==24 and
                quality['linear']<1.e-8 and quality['hedge']<1.e-7 and quality['neutral']==3 and
                quality['slack']>0. and quality['radius']<1.00002 and
                len(info['hedge'])==3 and abs(sum(info['hedge']))<1.e-12 and
                len(info['volumes'])==2 and min(info['volumes'])>0. and
                min(info['q0'],info['p0'],info['producer_consumption'])>0.,'Model check')
        require([tuple(p['scenario']) for p in info['pairs']]==SCENARIOS,'No skipped cases')
        for i,study in enumerate(info['pairs']):
            bad = []
            route,lead,duration,loss = study['scenario']
            scale = duration*loss*info['volumes'][ROUTES.index(route)]/info['q0']
            require(list(study['paths'])==list(map(str,HORIZONS)),'Both horizons')
            for h,z in study['paths'].items():
                bad.extend([h+'/'+k for k in check_case(z,storage,SCENARIOS[i][3])])
                initial = info['p0']*z['finite'][0][REPORTED.index('spot')]*info['hedge'][0]
                close(initial,z['audit']['funding']['producer_transfer'],1.e-11)
                for stats in z['areas'].values():
                    close(stats['total']*scale,stats['quantity_loss'],1.e-12)
            c = study['closure']
            require(0.<=c['impact']<=c['front']<=c['full'] and len(c['by_series'])==len(COLUMNS)
                    and c['tangent']>=0.,'Terminal chronology')
            close(c['front'],max(c['by_series']),1.e-13)
            short,long = [np.array(study['paths'][str(h)]['finite']) for h in HORIZONS]
            require(peak(short-long)<=c['impact']+1.e-12,'Short end points')
            if c['front']>=LIMIT['tail']:
                bad.append('early_terminal_effect')
            if c['tangent']>=LIMIT['linear']:
                bad.append('linear_terminal_effect')
            require(bad==study['failures'],'Boundary status')
            if bad:
                failures.append([label,i,bad])
    require(v['failed']==failures,'Failure list')
    if 'local_sha256' in v:
        require(list(v['local_sha256'])==['flows.csv','errors.csv','events.csv','cumulative.csv',
                                          'comparison.csv'] and
                all(len(bytes.fromhex(k))==32 for k in v['local_sha256'].values()),'Trace hashes')
    return v


def tables(v):
    flows,errors,events,areas = [],[],[],[]
    for label,g in v['models'].items():
        for case in g['pairs']:
            r,l,u,w = case['scenario']
            for h,p in case['paths'].items():
                names = dict(model=label,route=r,lead=l,duration=u,loss=w,horizon=h,
                             passed=not case['failures'])
                flows.append(dict(**names,**p['account']))
                for n,a in p['areas'].items():
                    areas.append(dict(**names,months=n,**a))
                for k,err,miss,dev in zip(COLUMNS,p['distance'],p['secant'],
                                          case['closure']['by_series'],strict=True):
                    errors.append(dict(**names,series=k,error=err,secant=miss,front=dev))
                for a,b,c in zip(PLAN['stages'],p['finite'],p['slope'],strict=True):
                    for k,val,linear in zip(REPORTED,b,c,strict=True):
                        events.append(dict(**names,date=a,series=k,finite=val,slope=linear))
    return {'flows.csv':flows,'errors.csv':errors,'events.csv':events,'cumulative.csv':areas,
            'comparison.csv':contrast(v)}


def run(out):
    out = private_directory(out)
    cache = {}
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),models={},failed=[])
    for k,b in product(KEYS,[False,True]):
        s = feed.Access(k,PLAN['family'],b)
        label = title(k,b)
        cases = v['models'][label] = dict(quality=s.quality,hedge=s.hedge.tolist(),states=s.m.ns,
                                         controls=s.m.npositive,volumes=s.m.feed0.tolist(),
                                         q0=float(s.m.c0.q),p0=float(s.m.c0.spot),
                                         producer_consumption=float(s.m.c0.consumption[1]),pairs=[])
        for i,c in enumerate(SCENARIOS):
            r = pair(s,c,label+str(i),cache)
            cases['pairs'].append(r)
            if r['failures']:
                v['failed'].append([label,i,r['failures']])
        print(label,len(cases['pairs']),len(v['failed']),flush=True)
    with (out/'paths.npz').open('xb') as f:
        np.savez(f,**cache)
    v['archive_sha256'] = digest(out/'paths.npz')
    return finish(out,validate(v),tables(v))


def verify(v,folder):
    require(read(folder/'audit.json')==v and v['archive_sha256']==digest(folder/'paths.npz'),
            'Full local paths required')
    for name,sha in v['local_sha256'].items():
        require(digest(folder/name)==sha,'Local table digest')
    with np.load(folder/'paths.npz',allow_pickle=False) as cache:
        for k,b in product(KEYS,[False,True]):
            s = feed.Access(k,PLAN['family'],b)
            name = title(k,b)
            case = v['models'][name]
            close(peak(s.hedge-np.array(case['hedge'])),0.,1.e-12)
            for i,entry in enumerate(case['pairs']):
                raw = pair(s,SCENARIOS[i],name+str(i),cache,entry)
                require(raw==entry,'Archive replay differs')


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--out',type=Path)
    cmd.add_argument('--archive',type=Path)
    cmd.add_argument('--publish',action='store_true')
    args = cmd.parse_args()
    if args.out is None:
        require(not args.publish,'Fresh directory required')
        result = validate(read(OUT))
        if args.archive:
            verify(result,args.archive)
    else:
        require(not args.archive,'Supply one destination')
        result = run(args.out)
        if args.publish:
            write_json(OUT,result)
    print(len(result['models'])*len(SCENARIOS),'pairs checked,',len(result['failed']),'failed')
