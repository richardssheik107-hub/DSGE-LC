"""Cross-check the frozen operating policy with independent directional polynomials and cash flows."""
import argparse
from functools import lru_cache
from itertools import chain, combinations_with_replacement, product
from math import comb
import os
from pathlib import Path
import time

import numpy as np

from . import operating_audit as au
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_json)

jets = au.jets
OUT = VERIFY/'lc_evidence_operating_crosscheck_20261220.json'
FILES = [*au.FILES,Path(__file__).resolve()]
CASE = dict(advance=.25,schedule='current',norm='energy',scale=1,elasticity=.75,
            lag=0,friction=4,project=1,known=[],ratio=1.)
PLAN = dict(index=114,case=CASE,primary='R7',orders=['linear','T5','T7','R7'],
            kernel=16,times=[12,34,68],stress=[1,7,9,15],seed=202612205303,
            directional=['impact_0','impact_15','sign_1_34','sign_7_34','sign_9_34',
                         'sign_15_34','random_34','sign_1_68','sign_7_68','sign_9_68',
                         'sign_15_68','random_68'],future_index=6,
            limit=1e-8,settlement=1e-12,agreement=1e-11,
            note='Checks on the same post-innovation states of the primary rule. '
                 'First impact signs and fixed history checkpoints, no parameter fitting. '
                 'Original unscaled conditions. Uncompressed sixteen successors, no shock omission.')
SIGNS = np.array(list(product((-1.,1.),repeat=4)))
KEEP = [0,1,2,4,5,6,7,8,9,10,11,12,13,17,18,19,20]


def memory_guard():
    # Do not start another matrix evaluation when Windows commit headroom is low.
    if os.name=='nt':
        import ctypes
        block = (ctypes.c_ulonglong*8)()
        for _ in range(360):
            block[0] = ctypes.sizeof(block)
            require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(block)), 'Memory query')
            if block[4]>=5*1024**3//2:
                return
            time.sleep(10)
        raise RuntimeError('Insufficient virtual memory for another matrix evaluation')


def peak(*values):
    return float(max(np.max(np.abs(x)) for x in values))


def base_coords(m,x,linear=False):
    # From physical units, including the inherited fixed part of futures settlement.
    z = (x-m.base)/m.widths
    k = x[6]+x[9:11]@m.p.ramp_weights
    z[6] = (k-m.k0)/m.widths[6]
    if not linear:
        z[6] *= m.k0/k
    z[12:14] -= m.base[14:16]*(x[16]-m.base[16])/m.widths[12:14]
    return np.r_[z[KEEP],1.]


@lru_cache(None)
def addresses(d):
    # No jet address tables, risk homogenization, radix keys or prepared matrices.
    tuples = combinations_with_replacement(range(18),d)
    keys = np.fromiter(chain.from_iterable(tuples),np.uint8,
                       count=d*comb(17+d,d)).reshape(-1,d)
    risk = np.count_nonzero(keys==17,axis=1).astype(np.uint8)
    return keys,risk


def ray(m,z):
    """Coefficient array along the ray (t*x_1,...,t*x_17,1), split by risk exponent."""
    n = len(m.real)
    a = np.zeros((22,n+1,n+1))
    for d in range(1,n+1):
        keys,exponent = addresses(d)
        monomial = np.prod(z[keys],axis=1)
        for k in range(0,d+1,2):
            weights = monomial*(exponent==k)
            a[:20,k,d-k] = m.real[d-1]@weights
            if d<=len(m.hedges):
                a[20:,k,d-k] = m.hedges[d-1]@weights
    return a


def reduce_ray(a,rational):
    """Independent univariate convolution, truncating hedges one degree earlier."""
    result = a[:,0].sum(axis=1)
    if not rational:
        return a.sum(axis=(1,2))
    require(a.shape==(22,8,8), 'Declared R7 order')
    det = np.ones(1)
    for j in (8,9,10):
        c = a[j,0].copy()
        c[0] += 1
        require(c.sum()>0,'Denominator')
        det = np.convolve(det,c)
    for k in (2,4,6):
        power = np.ones(1)
        for _ in range(k-1):
            power = np.convolve(power,det)
        for i in range(22):
            length = (8 if i<20 else 7)-k
            result[i] += np.convolve(power,a[i,k])[:length].sum()/power.sum()
    return result


def direct_rule(m,x,tag):
    """Single point. Three substitutions, identical count on every non-linearized branch."""
    z = base_coords(m,x,tag=='linear')
    if tag=='linear':
        y = m.positive_anchor*np.exp(m.real[0]@z)
        hedge = m.base[14:16]
    else:
        memory_guard()
        start = z[11:13].copy()
        for iteration in range(4):
            a = reduce_ray(ray(m,z),tag=='R7')
            y = m.positive_anchor*(1+a[:20])
            if iteration<3:
                z[11:13] = start+(x[14:16]-m.base[14:16])*(y[4]-x[16])/m.widths[12:14]
        hedge = m.base[14:16]+a[20:]
    return np.r_[y,hedge,-sum(hedge)]


def control_vector(m,z,i):
    return np.r_[z['q'][i],z['j'][i],z['c'][i],z['w'][i],z['spot'][i],z['forward'][i],
                 z['bond_price'][i],z['consumption'][i],z['shadow'][i],z['planned'][i],
                 z['inv'][i]+m.qref,z['shadow_due'][i]+m.pref,z['active'][i],z['h'][i]]


def wrapper(m,tag):
    if tag=='linear':
        def tangent(x):
            a = np.stack([direct_rule(m,row,'linear') for row in x])
            return m.recover(x,a[:,:20],a[:,20:])
        return tangent
    memory_guard()
    policy = au.rat.Frozen(m,tag=='R7')
    def small(x):
        # Evaluate every physical successor, including collateral variants.
        pieces = []
        for i in range(0,len(x),4):
            if len(m.real)>5:
                memory_guard()
            row = x[i:i+4]
            levels,positions,err = policy.adjusted(row)
            z = m.recover(row,levels,positions)
            z['settlement_error'] = abs(err).max(axis=1)
            pieces.append(z)
        return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    return small


def load_checked(root,d):
    memory_guard()
    path = root/'产线政策'/f'order{d}.npz'
    meta = read(path.with_suffix('.json'))
    require(meta['order']==d and meta['case']==CASE==jets.CASE and
            list(jets.KEEP)==KEEP and [z['degree'] for z in meta['history']]==list(range(2,d+1)),
            'Wrong case or checkpoint')
    m = jets.load(path)
    require(np.array_equal(m.eps,SIGNS) and np.array_equal(m.prob,np.full(16,1/16)),
            'Finite kernel')
    return m,meta['policy_sha256']


def derivatives(m,months):
    """Complex directional derivatives of all 21 measured outcomes along the frozen tangent."""
    step = 1.e-23
    dx = np.zeros((4,m.ns))
    dx[:,:4] = np.diag(m.p.shock_scales)
    trajectories = []
    tangent = wrapper(m,'linear')
    for _ in range(months):
        x = m.base+1j*step*dx
        z = tangent(x)
        K,A,Q = z['capacity'],z['active'],z['q']
        observables = [np.log(z[k]) for k in
            ('spot','q','c','due','planned','toll','own','physical')]
        observables.extend([z['inv'],z['hurry'],.75*(z['ds']+.75*z['due'])-.375*z['due'],
                            Q-z['earmarked']-z['toll'],K-Q,z['ds'],z['fee']-.25*z['U'],
                            np.log(K),np.log(A/K),np.log(Q/A),A-Q,K-A,z['j']])
        trajectories.append(np.array(observables).imag/step)
        dx = m.successors(x,z).imag.mean(axis=1)/step
    return np.stack(trajectories)


def case_link(m,root):
    """Match the 69-month first-order impulse response with case 114."""
    d = root/'建设安排'
    record = read(d/'start.json')
    check_hashes(record,jets.sr.FILES)
    row = read(d/'case114.json')
    load = d/'load114.npy'
    require(row['case']==CASE==list(jets.sr.designs())[PLAN['index']] and
            row['pulse']==digest(load),'Tangent provenance')
    expected = np.load(load,allow_pickle=False)
    require(expected.shape==(69,21,4),'Stored responses')
    observed = derivatives(m,69)
    gap = peak(observed-expected)
    close(np.sum((observed[0,0]*m.c0.spot)**2),row['test']['variance'],1.e-13)
    require(gap<PLAN['agreement'],'Impulse mismatch')
    return dict(gap=gap,checkpoint=digest(d/'case114.json'),pulse=row['pulse'],
                original_peak=row['raw']['peak'],variance=row['test']['variance'])


def allocation(q,old,d,L,cprev,c,I,a):
    """Two feasible lot assignments, holding output, costs, cash flows and end stocks fixed."""
    # Here d is flexible sales.  The current branch uses all survived free goods first.
    own_due = .375*L
    held_order = .0625*cprev/a
    signed = .1875*c/a
    pre = held_order+signed
    toll = .5*(.75*L+pre)
    first = .25*(d+.75*L)
    need = first-old
    left = np.maximum(0.,old-d)
    right = np.minimum(own_due,old)
    error = peak(q+old-toll-.5*pre-own_due-d-I,pre-.25*(.75*c+.25*cprev)/a)
    floor = float(np.min([need,right-left,own_due+d-first]))
    for x in (left,right):
        # Old x serves the current own-account commitment.  The remaining old goods
        # go to flexible sales.  Allocate the rush shortage first to flexible new lots.
        due,flex = own_due-x,d-(old-x)
        fast_flex = np.minimum(need,flex)
        fast_due = need-fast_flex
        regular_flex = flex-fast_flex
        regular_due = due-fast_due
        floor = min(floor,float(np.min([x,old-x,fast_flex,fast_due,regular_flex,regular_due])))
        error = max(error,peak(q-toll-.5*pre-due-flex-I,
                   fast_due+fast_flex+old-first,
                   x+fast_due+regular_due-own_due,old-x+fast_flex+regular_flex-d,
                   q-(.75*L+held_order-x)-signed-flex-I))
    low,high = .75*L+held_order-right,.75*L+held_order-left
    columns = dict(assigned_min=left,assigned_max=right,available=old,
                   prior_low=low,prior_high=high,new=signed,flexible=d,stock=I,
                   prior_min=low/q,prior_max=high/q,width=(high-low)/q,
                   own_min=(own_due-right+.5*pre)/q,own_max=(own_due-left+.5*pre)/q,
                   toll=toll/q,new_share=signed/q,
                   flexible_min=(d-old+left)/q,flexible_max=(d-old+right)/q,free_share=I/q)
    return columns,error,floor


def response(rows):
    """Contrast paired impact signs. Nothing is inferred about the cause of production."""
    key = {r['name']:r for r in rows}
    diff = []
    for i in range(8):
        plus,minus = (key[f'impact_{j}'] for j in (8+i,i))
        require(np.array_equal(plus['state'][1:],minus['state'][1:]),'Unpaired signs')
        u,v = plus['lots'],minus['lots']
        q = plus['choices'][0]-minus['choices'][0]
        p = plus['choices'][4]-minus['choices'][4]
        new = u['new']-v['new']
        flex = u['flexible']-v['flexible']
        store = u['stock']-v['stock']
        close(q,new+flex+store,1.e-12)
        low = new+u['prior_low']-v['prior_high']
        high = new+u['prior_high']-v['prior_low']
        # At these initial states all old free goods can go to either buyer.
        for d in (u,v):
            close(d['assigned_min'],0.,1.e-13)
            close(d['assigned_max'],d['available'],1.e-13)
        close(u['available'],v['available'],1.e-13)
        close(u['prior_high'],v['prior_high'],1.e-13)
        diff.append([q,p,new,flex,store,low,high,new/u['available']])
    f = np.array(diff)
    return dict(pairs=len(f),straddling=int(np.sum((f[:,5]<0)&(f[:,6]>0))),
                switch_range=[float(min(f[:,7])),float(max(f[:,7]))],
                mean=dict(zip(['Q','P','new','flexible','stock','order_lo','order_hi','switch'],
                              f.mean(0).tolist(),strict=True)))


def accounts(m,x,z):
    """Rebuild material flows, real uses and inherited settlements from primitive decisions."""
    p = m.p
    require(p.nu_q==2 and m.share==.25 and m.e==.25 and m.late==.25 and m.tau==.5
            and p.construction_lag==3 and m.r==2 and not m.delayed, 'Design constants')
    q,j,c,w,P,F,b,A,I = [z[k] for k in
         ('q','j','c','w','spot','forward','bond_price','active','inv')]
    loss = p.inventory_survival
    L = x[:,19]
    L1 = .75*c+.25*x[:,5]
    E = .25*L1/loss
    release = .75*L
    T = .5*(release+E)
    V = q+loss*x[:,18]-I
    ds = V-release-E
    hurry = .25*(V-E)-loss*x[:,18]
    penalty = m.pref/m.qref
    U = .08*penalty/.25*np.maximum(0.,hurry)
    shift = T-m.theta*q
    fee_gap = penalty*shift
    material = p.m_bar*np.exp(x[:,1])
    pj = p.pj_bar*np.exp(x[:,2])
    K = x[:,6]+x[:,9:11]@p.ramp_weights
    H = p.alpha_q*8/9
    chi = 4*H*12*(m.c0.q/m.k0)**1.5
    run = (q/A)**8
    switch = chi*(A-x[:,20])/K
    G = p.alpha_q*q*run/9+H*A*(A/K)**3/4+.5*switch*(A-x[:,20])
    rent = .75*H*(A/K)**4+.5*switch*(A-x[:,20])/K
    entry = H*((A/K)**3-(q/A)**9)+switch
    dj = p.pj_bar/m.c0.investment*(j-x[:,8])
    prod = material*q+G+p.adjustment_q*(q-x[:,4])**2/2
    start = j*(pj+p.chi_j*j/2+p.congestion*x[:,7:9].sum(1))+dj*(j-x[:,8])/2
    store = p.storage_linear*I+p.storage_quadratic*I**2/2
    flex = (penalty*(q-x[:,17])**2+U*np.maximum(0.,hurry)+fee_gap*shift)/2
    procurement = p.adjustment_c*(c-x[:,5])**2/2
    # Sum ordinary, reserved and service invoices, then split the materials bill.
    fee = P-material/2+fee_gap
    invoice = P*(ds+release/2)+(P-.25*U)*E/2+fee*release/2+(fee-.25*U)*E/2
    rb = P*ds/p.alpha_s
    nd = p.labor_share*rb/w
    yb = p.ab*p.fixed_factor**p.phi*ds**p.alpha_s*L**p.alpha_c*nd**p.labor_share
    pb,p0 = rb/yb,w/p.a0
    omega = 1/(1+(1/p.omega_bar-1)*np.exp(-x[:,0]))
    Y = yb*pb**p.epsilon/omega
    y0 = Y*(1-omega)*p0**(-p.epsilon)
    nw = nd+y0/p.a0+q/p.al
    income = np.column_stack((w*nw,invoice-w*q/p.al-prod+material*T/2-start-store-flex,
                  rb-w*nd-invoice-material*T/2-p.storage_linear*E-procurement,0*q))
    previous = np.column_stack((x[:,14:16],-x[:,14:16].sum(1)))
    income[:,1:] += (P-x[:,16])[:,None]*previous
    bonds = np.column_stack((x[:,11:14],-x[:,11:14].sum(1)))
    budgets = z['consumption']+b[:,None]*z['next_bonds']-income-bonds
    resource = Y-z['consumption'].sum(1)-prod-start-store-flex-p.storage_linear*E-procurement
    checks = dict(capacity=K,cq=prod,cj=start,extra=flex,inv=I,physical=I+E,toll=T,own=q-T,
                  due=L,due_next=L1,earmarked=E/2,client=E/2,charge=fee_gap,fee=fee,
                  ds=ds,delivered=V,nw=nw,nd=nd,output=Y,pb=pb,U=U,activation=entry,
                  dJ=dj,changing=switch,line_expense=G,ac=procurement,storage=store)
    error = peak(*(z[k]-value for k,value in checks.items()),
                 q+loss*x[:,18]+.25*L-ds-L-I-E,loss*(z['client']+z['earmarked'])-.25*L1,
                 z['h'].sum(1),z['next_bonds'].sum(1),budgets.sum(1)+resource+p0*y0+rb-Y)
    # Inequalities are checked on every actual branch (collateral is not compressed here).
    floors = np.array(p.debt_floors)
    margins = dict(active=float(np.min([q,A-q,K-A,j])),
        load=float(min(A-q)),spare=float(min(K-A)),investment=float(min(j)),
        old_plan=float(min(x[:,17])),free=float(min(I)),earmarked=float(min(E/2)),
        client=float(min(E/2)),unallocated=float(min(q-T-E/2)),
        flexible=float(min(ds)),due=float(min(L)),production=float(min(q)),
        urgent=float(min(hurry)),service_price=float(min(fee-.25*U)),
        physical=float(np.min([I,ds,hurry,q-T-E/2,.75*(V-E)-.5*release,T,E,L,L1,c,
                               fee-.25*U,P-.25*U,z['planned']])),
        assets=float(np.min([x[:,11:14]-floors,z['next_bonds'][:,:3]-floors])),
        collateral=float(np.min(b*z['next_bonds'][:,3]-p.collateral_bar*np.exp(x[:,3])*P*abs(z['h'][:,2]))),
        wealth=float(np.min(bonds[:,3]+previous[:,2]*(P-x[:,16]))),
        consumption=float(np.min(z['consumption'])))
    lots,assignment_gap,assignment_floor = allocation(q,loss*x[:,18],ds,L,x[:,5],c,I,loss)
    error = max(error,assignment_gap,max(0.,-assignment_floor))
    return dict(budget=budgets,resource=resource,error=error,rent=rent,entry=entry,lots=lots,
                switch=switch,dj=dj,pj=pj,material=material,run=run,margins=margins,nw=nw,
                mc=p.alpha_q*run,market=P-.25*U,charge=fee_gap,U=U,cost=penalty,
                surplus=p.alpha_c*rb/L-.75*(P+.5*fee_gap),
                advance=.25/loss*(P-.25*U+.5*fee_gap+p.storage_linear),
                price=((1-omega)*p0**(1-p.epsilon)+omega*pb**(1-p.epsilon))**(1/(1-p.epsilon))-1,
                profit=p0*y0+rb-Y)


def successors(m,x,z):
    """Explicit levels, no moments: contracts, investment/ramp, maturity and previous activation."""
    p = m.p
    y = np.repeat(x,16,axis=0)
    y[:,:4] = x[:,:4]*p.shock_persistence+SIGNS*p.shock_scales
    dep = 1-p.depreciation
    y[:,4:11] = [z['q'][0],z['c'][0],dep*(x[0,6]+x[0,10]),
                 x[0,8],z['j'][0],x[0,7],dep*x[0,9]]
    y[:,11:14] = z['next_bonds'][0,:3]
    y[:,14:16] = z['h'][0,:2]
    y[:,16:] = [z['forward'][0],z['planned'][0],z['inv'][0],
                .75*z['c'][0]+.25*x[0,5],z['active'][0]]
    return y


def conditions(m,x,z,f,a,b):
    """Scalar, independently weighted stationarity and accounting checks."""
    p = m.p
    sdf = p.beta*(z['consumption'][0]/f['consumption'])**p.gamma
    mu = sdf.mean(axis=0)
    def E(t,j=1):
        return np.mean(sdf[:,j]*t)
    P,F,q,j,c = [z[k][0] for k in ('spot','forward','q','j','c')]
    w = z['shadow'][0]
    tail = f['shadow'].T
    r = {}
    r['E09.production_foc'] = (a['market'][0]+m.theta*a['charge'][0]-z['w'][0]/p.al
             -a['material'][0]-a['mc'][0]-a['cost']*(q-x[0,17])
             +p.adjustment_q*(E(f['q']-q)-(q-x[0,4])))
    r['activation'] = a['entry'][0]-E(b['switch'])
    r['investment_interior'] = (a['pj'][0]+p.chi_j*j+p.congestion*x[0,7:9].sum()
                                 +a['dj'][0]-E(tail[2]))
    r['E16.investment.complementarity'] = j*r['investment_interior']
    dep = 1-p.depreciation
    r['E14.mature_envelope'] = w[0]-a['rent'][0]-dep*E(tail[0])
    for i in range(2):
        r[f'E14.ramp_envelope_{i}'] = (w[3+i]-p.ramp_weights[i]*a['rent'][0]
                                       -dep*E(tail[4 if i==0 else 0]))
        r[f'E15.construction_envelope_{i}'] = (w[1+i]+p.congestion*j
                                            -i*a['dj'][0]-E(tail[3 if i==0 else 1]))
    r['E23.procurement_foc'] = (p.adjustment_c*(c-x[0,5])-.75*z['shadow_due'][0]
                               -E(.25*f['shadow_due']+p.adjustment_c*(f['c']-c),2))
    r['due_shadow'] = z['shadow_due'][0]+a['advance'][0]-E(b['surplus'],2)
    r['plan_foc'] = E(z['planned'][0]-f['q'])
    r['stock_interior'] = (a['market'][0]+p.storage_linear+p.storage_quadratic*z['inv'][0]
                        -p.inventory_survival*E(f['spot']+.75*b['U']))
    r['E34.labor_supply'] = z['w'][0]-p.labor_weight*a['nw'][0]**p.labor_elasticity_power*z['consumption'][0,0]**p.gamma[0]
    r['E37.CES_price_index'] = a['price'][0]
    r['E37.zero_profit_redundant_audit'] = a['profit'][0]
    r['E38.final_resources_redundant_audit'] = a['resource'][0]
    for i,owner in enumerate('WIDF'):
        r['E33.budget_'+owner] = a['budget'][0,i]
        k = f'E35.bond_euler_WID[{i}]' if i<3 else 'E35.bond_euler_F'
        r[k] = z['bond_price'][0]-mu[i]
    innovation = f['spot']-f['spot'].mean()
    premium = float(f['spot'].mean()-F)
    implied = -((sdf-mu)*innovation[:,None]).mean(0)[1:]/mu[1:]
    for i,name in enumerate(('I','D','F_subgradient'),1):
        r['E22.futures_'+name] = E(f['spot']-F,i)
    r['E27.premium_decomposition_redundant_audit'] = premium-implied[-1]
    risk = dict(premium=premium,basis=float(F-P),variance=float(innovation@innovation/16),
                discrepancy=peak(implied-premium),h=z['h'][0].tolist(),implied=implied.tolist())
    return {k:float(v) for k,v in r.items()},risk


def fixed(m,rule):
    """Root signs and predetermined histories. Keep violations; no sorting on errors."""
    rng = np.random.default_rng(PLAN['seed'])
    tapes = {f'sign_{k}':[k]*69 for k in PLAN['stress']}
    tapes['random'] = rng.integers(16,size=69).tolist()
    init = np.repeat(m.base[None],16,axis=0)
    init[:,:4] += SIGNS*m.p.shock_scales
    states = {f'impact_{i}':x[None].copy() for i,x in enumerate(init)}
    x = init[[u[0] for u in tapes.values()]]
    # These five paths generate common evaluation points, not a path-wide residual gate.
    for t in range(69):
        if t in PLAN['times']:
            states.update({key+'_'+str(t):x[i:i+1].copy() for i,key in enumerate(tapes)})
        if t<68:
            z = rule(x)
            nxt = m.successors(x,z)
            x = nxt[np.arange(len(x)),[u[t+1] for u in tapes.values()]]
    return states,tapes


def audit_point(m,tag,rule,name,x):
    z = rule(x)
    y = m.successors(x,z)[0]
    f = rule(y)
    a,b = accounts(m,x,z),accounts(m,y,f)
    values,risk = conditions(m,x,z,f,a,b)
    identity = max(a['error'],b['error'],peak(y-successors(m,x,z)))
    margins = {k:min(v,b['margins'][k]) for k,v in a['margins'].items()}
    bound = min(margins.values())
    settlement = peak(z.get('settlement_error',0),f.get('settlement_error',0))
    def reuse(u):
        require(np.array_equal(y,u),'Successors')
        return f
    error = ''
    try:
        report = next(au.audit(m,x,reuse,z))
        differences = [v-report['raw'][k] for k,v in values.items()]
        agreement = peak(differences)
        original = report['peak']
        binding = report['binding']
        bound = min(bound,report['floor'])
    except ValueError as exc:
        if bound>0:
            raise
        error,agreement,original,binding = str(exc),None,None,'domain'
    require(max(identity,agreement or 0.)<PLAN['agreement'],'Cash flow or condition discrepancy')
    dual = None
    if name in PLAN['directional']:
        i = PLAN['future_index']
        dual = peak(direct_rule(m,x[0],tag)-control_vector(m,z,0),
                    direct_rule(m,y[i],tag)-control_vector(m,f,i))
        require(dual<PLAN['agreement'],'Direct monomial mismatch')
    # Match the raw vector in start_rigidity. Some of these rows use transformed units.
    coarse = None
    if tag=='linear' and name.startswith('impact_'):
        future = {k:v[None] for k,v in f.items()}
        r = m.conditions(x,z,future,False)
        r[10:13] = [values['E22.futures_'+k] for k in ('I','D','F_subgradient')]
        coarse = peak(r)
    direct_peak = peak(list(values.values()))
    okay = (not error and bound>0 and settlement<=PLAN['settlement']
            and max(original,direct_peak)<=PLAN['limit'])
    interval = {k:[float(fn(fn(a['lots'][k]),fn(b['lots'][k]))) for fn in (min,max)]
                for k in a['lots']}
    return dict(rule=tag,name=name,passed=bool(okay),error=error,primary=original,
                lots={k:float(v[0]) for k,v in a['lots'].items()},interval=interval,
                binding=binding,independent=direct_peak,raw=values,agreement=agreement,ray=dual,
                ledger=identity,floor=float(bound),margins=margins,settlement=settlement,
                tangent_impact=coarse,risk=risk,state=x[0].tolist(),choices=control_vector(m,z,0).tolist())


def summarize(rows):
    cols = [v['raw'] for v in rows]
    require(all(d.keys()==cols[0].keys() for d in cols),'Equation names')
    risks = [r['risk'] for r in rows]
    direct = [v['ray'] for v in rows if v['ray'] is not None]
    initial = [v for v in rows if v['name'].startswith('impact_')]
    lots = {k:[min(v['interval'][k][0] for v in rows),max(v['interval'][k][1] for v in rows)]
            for k in rows[0]['interval']}
    return dict(n=len(rows),passed=sum(v['passed'] for v in rows),impact_passed=sum(v['passed'] for v in initial),
        allocation=lots,paired_impact=response(initial),
        failures=[v['name'] for v in rows if not v['passed']],
        domains=[v['name'] for v in rows if v['error']],
        peak=max((v['primary'] or 0.) for v in rows),
        impact_peak=max((v['primary'] or 0.) for v in initial),
        direct_count=2*len(direct),ray=max(direct),ledger=max(v['ledger'] for v in rows),
        agreement=max((v['agreement'] or 0.) for v in rows),floor=min(v['floor'] for v in rows),
        margins={k:min(v['margins'][k] for v in rows) for k in rows[0]['margins']},
        settlement=max(v['settlement'] for v in rows),
        columns={k:max(abs(v[k]) for v in cols) for k in cols[0]},
        variance=[min(z['variance'] for z in risks),max(z['variance'] for z in risks)],
        premium=[min(z['premium'] for z in risks),max(z['premium'] for z in risks)],
        risk_gap=max(z['discrepancy'] for z in risks))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==PLAN['orders'] and
            list(v['policies'])==['5','7'] and v['prefix'] and
            len(v['policies']['7'])==64 and v['link']['gap']<PLAN['agreement'],'Source identity')
    close(v['tangent_impact'],v['link']['original_peak'],1e-12)
    for tag,s in v['results'].items():
        require(s['n']==16+(len(PLAN['stress'])+1)*len(PLAN['times'])==
                s['passed']+len(s['failures']) and set(s['domains'])<=set(s['failures']),
                'State accounting')
        require(s['direct_count']==len(PLAN['directional'])*2 and
                max(s['ray'],s['ledger'],s['agreement'])<PLAN['agreement'] and
                s['variance'][0]>0,'Audit identities')
        a = s['paired_impact']
        require(a['pairs']==8 and 0<=a['straddling']<=8,'Impact signs')
        y = a['mean']
        close(y['Q'],y['new']+y['flexible']+y['stock'],1.e-12)
        close(y['new'],.5*(y['order_lo']+y['order_hi']),1.e-12)
        close(y['switch']*(y['order_hi']-y['order_lo']),2*y['new'],1.e-12)
        require(y['order_lo']<=y['new']<=y['order_hi'] and
                s['allocation']['width'][0]>0,'Allocation interval')
        if not s['failures']:
            require(s['floor']>0 and max(s['peak'],*s['columns'].values())<=PLAN['limit']
                    and s['settlement']<=PLAN['settlement'],'False acceptance')
        require((tag!='linear' or s['impact_passed']==0) and
                s['impact_passed']==16-sum(k.startswith('impact_') for k in s['failures']),
                'Impact accounting')
    return v


def run(root,out,pilot=False):
    out = private_directory(out)
    sig = fingerprints(FILES)
    m5,h5 = load_checked(root,5)
    policies = {'5':h5}
    link = case_link(m5,root)
    m = m5
    tags = PLAN['orders'][:2] if pilot else PLAN['orders']
    common = None
    if not pilot:
        m,h7 = load_checked(root,7)
        policies['7'] = h7
        common = all(np.array_equal(a,b) for a,b in zip([m.base,m.widths,*m.real[:5],*m.hedges[:4]],
                      [m5.base,m5.widths,*m5.real,*m5.hedges],strict=True))
        require(common,'Checkpoints not nested')
    main = wrapper(m,tags[-1])
    points,tapes = fixed(m,main)
    details,results = [],{}
    for tag in tags:
        backend = m5 if tag in ('T5','linear') else m
        fn = main if tag==tags[-1] else wrapper(backend,tag)
        rows = [audit_point(backend,tag,fn,k,x) for k,x in points.items()]
        stats = summarize(rows)
        print(tag,stats['passed'],stats['peak'],stats['ray'],stats['agreement'],flush=True)
        results[tag] = stats
        if tag=='linear':
            first = max(r['tangent_impact'] or 0. for r in rows)
            close(first,link['original_peak'],1e-12)
        details.extend(rows)
    require(sig==fingerprints(FILES),'Version changed')
    record = dict(plan=PLAN,sha256_lf=sig,policies=policies,prefix=common,
                  link=link,tangent_impact=first,results=results)
    if not pilot:
        validate(record)
    else:
        record['pilot_only'] = True
    write_json(out/'details.json',dict(tapes=tapes,rows=details))
    record['details_sha256'] = digest(out/'details.json')
    write_json(out/'audit.json',record)
    return record


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--pilot',action='store_true')
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    require(not a.pilot or not a.publish,'No pilot publication')
    report = run(a.root,a.out,a.pilot)
    if a.publish:
        write_json(OUT,validate(report))
