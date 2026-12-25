"""Independent real-arithmetic checks on 37 empirical local rules (no complex-step factory)."""
import argparse
from copy import copy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_supply as es
from scripts.lc_evidence.record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,
                                        months,private_directory,read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_emp_supply_audit_20261225.json'
FILES = [Path(__file__).resolve(),es.DOC,Path(es.__file__).resolve(),Path(es.anchor.__file__).resolve()]
SCREEN = VERIFY/'lc_evidence_emp_screen_20261225.json'
STEP = .002
ROUTES = ('sc','mica','salt')
FAMILIES = dict(common=[],slots=[0,1],arrivals=[2,3],both=[0,1,2,3])
CASES = [('common',0.,0.)]+list(product(('slots','arrivals','both'),(0,.5,.8),(.005,.01,.02,.04)))
RULES = dict(step=STEP,secondary=STEP/2,derivative=1.e-8,portfolio=1.e-7,book=1.e-10,level=1.e-8,
             scope='Centered five-point real differences on normalized states and all signed directions. '
                   'Full-size branch budgets and conditional errors are diagnostics of a log-linear rule. '
                   'No nonlinear correction, calibration, or fitted portfolio slope.')


def maximum(*args):
    return float(max(np.abs(a).max() for a in args))


def drift(values,step=STEP):
    """Rowwise symmetric Richardson extrapolation, four batches in stencil order."""
    p,n,u,v = np.split(values,4)
    return (8*(u-v)-(p-n))/(6*step)


def stencil(directions,step=STEP):
    return np.vstack([a*directions for a in (step,-step,.5*step,-.5*step)])


def physical(m,x,z,d):
    """Rebuild the six-cell allocation, input stocks and four cash accounts as in section 296."""
    p = m.p
    Q,C,P,T,I,J = [z[k] for k in ('q','c','spot','toll','inv','j')]
    K = x[:,6]+x[:,9:11]@p.ramp_weights
    hours = np.column_stack([z['a_'+k] for k in ROUTES])
    route = np.column_stack([z['q_'+k] for k in ROUTES])
    duty = m.tau*m.c0.commitment*(1-m.e+m.e/p.inventory_survival)/m.c0.q
    idle = m.mix*duty
    own = m.shares-idle
    w = np.column_stack([1+d[:,:2],np.ones(len(x))])*own
    cap = hours*w
    reserved = hours*idle
    toll = T[:,None]*m.mix
    production = route-toll
    materials = p.m_bar*np.exp(x[:,1])
    dm = materials-p.m_bar
    previous = x[:,19]
    due = (1-m.late)*C+m.late*x[:,5]
    early = m.e*due/p.inventory_survival
    fresh = (1-m.e)*previous
    kept = x[:,18]*p.inventory_survival
    delivered = Q+kept-I
    rush = m.share*(delivered-early)-kept
    service = m.u*np.maximum(0.,rush)
    over = T-m.theta*Q

    factor = own[:2]*m.c0.q
    use = production[:,:2]/factor
    stock = x[:,25:27]+z['raw_buy']-use
    increment = z['raw_buy']-1.-d[:,2:]
    fee = .5*((m.kR*increment**2+m.kB*stock**2)@factor)
    pressure = np.column_stack((increment*m.kR,np.zeros(len(x))))
    start = m.c0.q/m.A
    mu = p.alpha_q*start**m.b
    def cost(volume,capacity,curve,weight):
        gap = volume/capacity-start
        marginal = mu+gap*curve+dm[:,None]*weight
        bill = capacity*(mu*start/(1+m.b)+mu*gap+.5*curve*gap**2)+volume*dm[:,None]*weight
        return marginal,bill,(bill-marginal*volume)/capacity
    unit,bill,slot = cost(production,cap,m.slopes,m.expo)
    mc,pay,rental = cost(toll,reserved,mu*m.b/start,1.)
    common = unit[:,2]
    charge = mc@m.mix-common+m.xi*over
    delta = hours-x[:,20:23]
    op = m.cscale*K[:,None]*(hours/K[:,None])**m.eta/m.eta
    adj = .5*m.chi*delta**2/K[:,None]
    entry = (slot*w+idle*rental)/m.shares + m.eta*op/hours + m.chi*delta/K[:,None]
    line = (bill+pay).sum(1)+(op+adj)@m.shares+fee-dm*Q
    cq = materials*Q+line+.5*p.adjustment_q*(Q-x[:,4])**2
    cj = J*(p.pj_bar*np.exp(x[:,2])+.5*p.chi_j*J+p.congestion*x[:,7:9].sum(1))+.5*m.change*(J-x[:,8])**2
    ac = .5*p.adjustment_c*(C-x[:,5])**2
    storage = p.storage_linear*I+.5*p.storage_quadratic*I**2+.5*m.kI*(I-x[:,18])**2
    custody = p.storage_linear*early
    extra = .5*(m.k*(Q-x[:,17])**2+m.xi*over**2+m.u*np.maximum(rush,0.)**2)
    transfer = P*(z['ds']+fresh+early)+charge*T-m.share*service*early
    b = np.column_stack([x[:,11:14],-x[:,11:14].sum(1)])
    pos = np.column_stack([x[:,14:16],-x[:,14:16].sum(1)])
    settle = pos*(P-x[:,16])[:,None]
    cash = z['consumption'] + z['next_bonds']*z['bond_price'][:,None] - b
    cash[:,0] -= z['nw']*z['w']
    cash[:,1] += z['w']*Q/p.al+cq+cj+storage+extra-transfer-settle[:,0]
    cash[:,2] += z['w']*z['nd']+transfer+custody+ac-z['pb']*z['yb']-settle[:,1]
    cash[:,3] -= settle[:,2]
    resource = z['output']-z['consumption'].sum(1)-cq-cj-ac-storage-extra-custody
    # Off the equilibrium manifold the residual owner can be out of balance.
    # Keep that residual visible and independently reconcile its accounting identity.
    book = np.column_stack([cash,z['next_bonds'].sum(1),settle.sum(1),resource])
    structure = np.column_stack([K-z['capacity'],route.sum(1)-Q,T-m.tau*(fresh+early),
                z['earmarked']-(1-m.tau)*early,z['client']-m.tau*early,z['physical']-I-early,
                delivered-early-fresh-z['ds'],z['due_next']-due,z['raw_end']-stock,
                z['raw_start']-x[:,25:27],z['raw_use']-use,z['raw_rho']-pressure[:,:2],
                z['raw_cost']-fee,unit+pressure-common[:,None],z['line_expense']-line,
                z['charge']-charge,z['cq']-cq,z['cj']-cj,z['U']-service,z['extra']-extra,
                z['storage']+z['adjustment']-storage,z['ac']-ac,
                z['raw_bond_sum']*z['bond_price']+cash.sum(1),cash[:,:3],
                np.column_stack([z['toll_'+k] for k in ROUTES])-toll,
                np.column_stack([z['entry_'+k] for k in ROUTES])-entry,
                np.column_stack([z['feed_'+k] for k in ROUTES])-m.usable*(cap+reserved)])
    guard = np.column_stack([rush,fresh,early,T,I,z['ds'],J,C,z['planned'],1.+stock,1.+x[:,25:27],
                z['raw_buy'],production,toll,m.usable*cap-production,m.usable*reserved-toll,
                K[:,None]-hours,z['consumption'],z['next_bonds'][:,:3]-p.debt_floors,
                z['next_bonds'][:,3]*z['bond_price']-z['collateral']*P*abs(z['h'][:,2]),
                P-m.share*service,(1-m.share)*(delivered-early)-m.tau*fresh,
                P-.5*materials+charge-m.share*service,Q-early-fresh,
                p.m_bar+dm[:,None]*m.expo])
    return structure,book,guard.min(1)


def direct_transition(m,x,z,rho):
    commissioned = (1-m.p.depreciation)
    first = x[:,:4]*m.p.shock_persistence
    surprise = (x[:,0]-x[:,23])/.25
    first[:,0] += .5*surprise + x[:,24]
    return np.column_stack([first,z['q'],z['c'],commissioned*(x[:,6]+x[:,10]),x[:,8],z['j'],
            x[:,7],commissioned*x[:,9],z['next_bonds'][:,:3],z['h'][:,:2],z['forward'],
            z['planned'],z['inv'],z['due_next'],*[z['a_'+k] for k in ROUTES],first[:,0],
            .25*surprise,z['raw_end'],rho*x[:,27:]])


def measure(m,z):
    outputs = np.column_stack([z['q_'+key] for key in ROUTES])
    return np.log(np.column_stack([outputs,outputs[:,1:].sum(1),outputs.sum(1),z['spot'],
                  z['forward'],z['inv'],z['inv']+z['earmarked'],z['physical'],z['planned'],
                  z['c'],outputs/(z['capacity'][:,None]*m.shares),z['raw_buy']]))


def real_rows(m,center,scale,active,rule,direction):
    # Original real production module. Group only identical slot coefficients.
    x = center+direction*scale
    y = m.positive_anchor*np.exp(direction@rule['G'].T)
    d = np.zeros((len(x),4))
    d[:,active] = x[:,27:]
    h = np.tile(rule['h'],(len(x),1))
    blocks = []
    indices = []
    for pair in np.unique(d[:,:2],axis=0):
        idx = np.flatnonzero((d[:,:2]==pair).all(1))
        u = object.__new__(type(m))
        u.__dict__.update(vars(m))
        u.base_model = copy(m.base_model)
        u.base_model.other = (m.shares-m.mix*m.ded)*np.r_[1.+pair,1.]
        z = u.recover(x[idx,:27],y[idx],h[idx],loss=-d[idx,2:])
        for j,k in enumerate(ROUTES[:2]):
            z['feed_'+k] = m.usable*(u.base_model.other[j]+m.mix[j]*m.ded)*z['a_'+k]
        blocks.append(z)
        indices.extend(idx)
    order = np.argsort(indices)
    z = {k:np.concatenate([b[k] for b in blocks])[order] for k in blocks[0]}
    return x,z,d


def raw(m,x,z,later):
    f = {k:v[:,None] for k,v in later.items()}
    return m.conditions(x[:,:27],z,f,False,np.ones(1)).reshape(len(x),26)


def inspect_one(folder,index,step=STEP):
    info,rule = es.load(folder,index)
    family,rho,sigma = CASES[index]
    active = FAMILIES[family]
    m = es.anchor.Empirical(es.anchor.spec('mix'))
    k = len(active)
    T,W,h,G = (rule[key] for key in ('T','W','h','G'))
    signs = np.asarray(list(product([-1.,1.],repeat=4+k)))
    nominal = np.zeros_like(W)
    nominal[:4,:4] = np.diag(m.p.shock_scales)
    nominal[27:,4:] = sigma*np.eye(k)
    center = np.r_[m.center,np.zeros(k)]
    center[14:16] = h[:2]
    scale = np.r_[m.scale,np.full(k,.01)]
    ns,n = len(center),len(signs)
    eig = abs(np.linalg.eigvals(T))
    require(ns==T.shape[0] and n==info['branches'] and (abs(eig-1.)<2.e-7).sum()==3 and
            max(eig)<1.+2.e-7 and abs(h.sum())<1.e-12 and info['portfolio_success'] and
            list(info['case'])==list(CASES[index]),'Leading allocation and roots')
    np.testing.assert_array_equal(h,info['holdings'])
    np.testing.assert_array_equal(signs,rule['signs'])
    np.testing.assert_allclose(W*scale[:,None],nominal,atol=1.e-14,rtol=0.)
    decode = lambda directions:real_rows(m,center,scale,active,rule,directions)
    x,z,d = decode(np.zeros((1,ns)))
    structure,cash,margin = physical(m,x,z,d)
    normal = raw(m,x,z,z)
    mean = direct_transition(m,x,z,rho)
    actual = m.successors(x[:,:27],z)[0]
    joint = np.column_stack([np.repeat(actual,2**k,axis=0),sigma*signs[:,4:]])
    rays = signs@W.T
    branches = maximum((joint-center)/scale-rays)
    anchor = maximum(normal,structure,cash,(mean-center)/scale)
    require(anchor<es.PLAN['center_gate'] and branches<es.PLAN['branches_gate'] and
            margin[0]>0.,'Zero-risk anchor and every successor')
    # Real derivatives, both along states and separately along the full sign cube.
    directions = np.vstack([np.eye(ns),rays])
    fd = lambda arr:drift(arr,step)
    deviations = stencil(directions,step)
    a,b,shift = decode(deviations)
    plus,f,_ = decode(deviations@T.T)
    delta,ledgers,slack = physical(m,a,b,shift)
    controls = raw(m,a,b,f)
    transition = (direct_transition(m,a,b,rho)-plus)/scale
    response = fd(measure(m,b))
    errors = response-directions@rule['M'].T
    prices = m.p.beta*(f['consumption'][:,1:]/b['consumption'][:,1:])**(-np.asarray(m.p.gamma[1:]))
    price_foc = prices*(f['spot']-b['forward'])[:,None]
    derivative = maximum(fd(controls),fd(transition),fd(ledgers),errors,fd(price_foc))
    identity = maximum(delta)
    require(slack.min()>0. and derivative<RULES['derivative'] and identity<RULES['book'],
            f'Directional derivative or ledger {derivative} {identity}')
    # Risk selection by explicit sign average, without the diagonal covariance shortcut.
    dP = fd(b['spot'])[ns:]
    dc = fd(np.log(b['consumption']))[ns:]
    sdf = -np.asarray(m.p.gamma)*dc
    cov = (sdf.T@dP)/n
    variance = float(dP@dP/n)
    spread = maximum(cov[2:]-cov[1])/(m.risk_scale**2*m.c0.spot)
    margin0 = m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(h[2])
    require(spread<RULES['portfolio'] and 0<margin0 and variance>0 and
            abs(margin0-info['margin'])<1.e-12 and abs(variance-info['variance'])<1.e-10,
            f'Covariance pricing or collateral {spread}')
    # No re-solve at full loading: test whether a tangent can be used as a nonlinear policy.
    state,branch,signal = decode((joint-center)/scale)
    delta,bb,floor = physical(m,state,branch,signal)
    full = m.conditions(x[:,:27],z,{key:v[None] for key,v in branch.items()},False,np.full(n,1./n))
    def price_rows(z1):
        sdf = m.p.beta*(z1['consumption'][:,1:]/z['consumption'][:,1:])**(-np.asarray(m.p.gamma[1:]))
        return np.mean(sdf*(z1['spot']-z['forward'])[:,None],axis=0)
    def scaled_peak(scale_factor):
        # Sensitivity of an approximation error only. Never used to replace the loaded solution.
        _,v,_ = decode(scale_factor*rays)
        a = m.conditions(x[:,:27],z,{key:r[None] for key,r in v.items()},False,np.full(n,1./n))
        return maximum(a,price_rows(v))
    cash_error = abs(bb[:,:4]).max(1)
    budget_error = abs(bb).max(1)
    identity = max(identity,maximum(delta))
    require(identity<RULES['book'] and np.isfinite(full).all() and np.isfinite(bb).all(),
            'Accounting identity in real branch')
    full = np.r_[full,price_rows(branch)]
    rows_ = [dict(index=index,branch=i,signs=''.join('+' if a>0 else '-' for a in s),
                  floor=floor[i],budget=cash_error[i],resource=abs(bb[i,-1]),
                  identity=max(abs(delta[i])),price_derivative=dP[i],
                  **{name:amount for name,amount in zip('WIDF',sdf[i]*dP[i],strict=True)})
             for i,s in enumerate(signs)]
    return dict(index=index,case=list(CASES[index]),artifact=info['artifact'],branches=n,
                anchor=anchor,support=branches,book=identity,linear=derivative,
                equations=maximum(fd(controls),fd(price_foc)),transition=maximum(fd(transition)),
                cash_derivative=maximum(fd(ledgers)),observation=maximum(errors),portfolio=float(spread),
                margin=float(margin0),variance=variance,root=float(eig.max()),
                conditional=maximum(full),half=scaled_peak(.5),quarter=scaled_peak(.25),
                binding=int(np.argmax(abs(full))),cash_level=maximum(cash_error),resource=maximum(bb[:,-1]),
                nonpositive=int((floor<=0.).sum()),floor=float(floor.min()),
                over=int((budget_error>RULES['level']).sum())),rows_,full


def features(G,T,W,levels=16,burn=20):
    """Covariance recursion for the finite demeaned sum. No simulated or stationary distribution."""
    r = np.stack([G[0]-G[3],G[1]-G[2],G[4]])
    cov = np.zeros_like(T)
    span = levels-1
    scatter = np.zeros_like(T)
    for t in range(1,burn+levels+1):
        cross = T@cov
        nxt = cross@T.T+W@W.T
        if t==burn+1:
            first = nxt
        if t>burn+1:
            scatter += nxt+cov-cross-cross.T
        cov = nxt
    edge = np.linalg.matrix_power(T,span)@first
    correction = cov+first-edge-edge.T
    variance = np.diag(r@(scatter-correction/span)@r.T)/(span-1)
    require(min(variance)>0.,'Positive finite-horizon variance')
    return np.sqrt(variance[:2]/variance[2])


def training():
    table = rows(ROOT/'data/recovered/core_monthly_panel_2020-01_2025-09.csv',
                 es.anchor.PLAN['source_sha256'])
    use = [v for v in table if '2023-01'<=v['month']<='2024-04']
    require([v['month'] for v in use]==months('2023-01','2024-04'),'Pre-window only')
    q = np.array([[float(v['lc_output_'+key+'_t']) for key in
                   ('spodumene','lepidolite','brine')] for v in use])
    ratios = np.column_stack([q[:,0]/q[:,1:].sum(1),q[:,1]/q[:,2],q.sum(1)])
    sd = np.diff(np.log(ratios),axis=0).std(0,ddof=1)
    return sd[:2]/sd[2]


def validate(audit):
    check_hashes(audit,FILES)
    screen = read(SCREEN)
    require(screen['plan']==es.PLAN and audit['rules']==RULES and
            audit['cases']==len(CASES)==37 and audit['branches']==4624,'Coverage')
    total = 0
    for i,(v,source) in enumerate(zip(audit['reports'],screen['records'],strict=True)):
        n = 2**(4+len(FAMILIES[CASES[i][0]]))
        total += n
        require(v['index']==i and v['case']==list(CASES[i])==source['case'] and
                v['artifact']==source['artifact'] and v['branches']==n and
                min(v['margin'],v['variance'])>0. and abs(v['root']-1.)<2.e-7 and
                max(v['anchor'],v['support'],v['book'])<RULES['book'] and
                max(v['linear'],v['secondary_linear'])<RULES['derivative'] and
                max(v['portfolio'],v['secondary_portfolio'])<RULES['portfolio'] and
                v['linear']==max(v[k] for k in ('cash_derivative','observation','transition','equations'))
                and 0<=v['nonpositive']<=n and 0<=v['over']<=n and 0<=v['binding']<29
                and min(v['conditional'],v['half'],v['quarter'])>=0.,'Per-candidate coverage')
        np.testing.assert_allclose(v['moments'],screen['targets']['16'][i],rtol=0.,atol=1.e-11)
    require(total==audit['branches'] and len(audit['reports'])==37 and
            audit['chosen']==screen['chosen']==int(np.argmin(audit['loss'])) and
            all(len(audit['local_sha256'][k])==64 for k in ('branches.csv','conditions.csv')),'Source')
    np.testing.assert_allclose(audit['loss'],screen['scores'],rtol=0.,atol=1.e-10)
    return audit


def run(folder,out):
    private_directory(out)
    screen = read(SCREEN)
    measured = training()
    np.testing.assert_allclose(measured,screen['training'],atol=1.e-12,rtol=0.)
    reports,branch_rows,conditions,loss = [],[],[],[]
    for i in range(37):
        info,rules = es.load(folder,i)
        require({k:v for k,v in info.items() if k!='sha256_lf'}==screen['records'][i],
                'Same stored local decision')
        r,table,values = inspect_one(folder,i)
        other,_,_ = inspect_one(folder,i,STEP/2)
        target = features(rules['M'],rules['T'],rules['W'])
        loss.append(float(np.log(measured/target)@np.log(measured/target)))
        reports.append(dict(**r,moments=target.tolist(),secondary_linear=other['linear'],
                            secondary_portfolio=other['portfolio']))
        branch_rows.extend(table)
        conditions.append(dict(index=i,**{'r'+str(k):x for k,x in enumerate(values)}))
    audit = dict(rules=RULES,sha256_lf=fingerprints(FILES),reports=reports,cases=len(reports),
                 branches=len(branch_rows),loss=loss,chosen=int(np.argmin(loss)))
    return validate(finish(out,audit,{'branches.csv':branch_rows,'conditions.csv':conditions}))


class RealAudit(unittest.TestCase):
    def test_stencil(self):
        rays = np.array([[1.,-1.],[2.,3.]])
        a = stencil(rays)
        np.testing.assert_allclose(drift(a+2*a**2+3*a**3),rays,atol=1.e-12,rtol=0.)

    def test_demeaned_variances(self):
        # With independent signs and no persistence all three expected sample variances
        # have the same common demeaning factor. No stationarity calculation is needed.
        M = np.zeros((5,3))
        M[0,0],M[1,1],M[4,2] = 2.,3.,4.
        np.testing.assert_allclose(features(M,np.zeros((3,3)),np.eye(3)),[.5,.75],
                                   atol=1.e-14,rtol=0.)

    def test_all_cases(self):
        z = validate(read(OUT))
        self.assertEqual(z['chosen'],21)
        self.assertEqual(sum(r['branches'] for r in z['reports']),4624)
        self.assertTrue(all(r['conditional']>RULES['level'] for r in z['reports']))

    def test_baseline_physical(self):
        m = es.anchor.Empirical(es.anchor.spec('mix'))
        x = m.center[None]
        v = m.recover(x,m.positive_anchor[None],np.zeros((1,3)))
        delta,b,slacks = physical(m,x,v,np.zeros((1,4)))
        self.assertLess(maximum(delta,b),RULES['book'])
        self.assertGreater(slacks.min(),0.)
        v['raw_end'][0,1] += 1.e-5
        self.assertGreater(maximum(physical(m,x,v,np.zeros((1,4)))[0]),1.e-6)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        p = argparse.ArgumentParser()
        p.add_argument('--local',nargs=2,type=Path,required=True)
        p.add_argument('--publish',action='store_true')
        args = p.parse_args()
        record = run(*args.local)
        print(record['cases'],record['branches'],record['chosen'])
        if args.publish:
            write_json(OUT,record)
        else:
            require(record==read(OUT),'Reproducible audit')
    else:
        unittest.main()
