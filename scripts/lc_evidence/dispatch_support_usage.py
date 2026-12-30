"""#987. Time-consistent downstream input requirements on #984's physical histories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import (dispatch_support_activity as act, dispatch_buyer_test as cathode,
               dispatch_industry_stock_history as history)
from .record import ROOT, VERIFY, digest, read, fingerprints, write_json, require

REG = ROOT/'references/lc_evidence_dispatch_support_usage_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*act.FILES,act.PUBLIC,*cathode.FILES,cathode.PUBLIC,*history.FILES,
                            VERIFY/history.REG.name,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_usage.py']))
EPS,E,SEAL = act.EPS,act.E,act.SEAL
wt,prev,feb,ref = act.wt,act.prev,act.feb,act.ref
A = prev.lp.A
DATES = ('2026-01',*prev.MONTHS)
MAPS = dict(C=('C',0.), Cwide=('C',2.), D=('D',0.), Dwide=('D',5.))
BUDGET = ('gross','material')


def signature():
    r = read(REG)
    require(r['id']==987 and r['groups']==prev.ELIGIBLE and tuple(r['months'])==DATES and
            r['survival']==A==.99 and r['threshold']==EPS and r['identity']==E,
            'Earlier use, not another purchase')
    act.verify(read(act.PUBLIC))
    return SEAL(fingerprints(FILES))


def sources(lab):
    c = cathode.stocks(lab.parent.parent,cathode.registration())['2026-05-23']
    C = [c[d] for d in DATES]
    tables = [history.load(lab,ed)[0] for ed in ('A','B')]
    require(tables[0]==tables[1], 'Same independently joined survey')
    series = tables[0]['series'][history.VERSIONS[0]]
    D = [series[d]['downstream_t'] for d in DATES]
    common = set.intersection(*[{p['sha256'] for p in series[d]['prints']
                                 if p['cover']=='2026-06-21' and 12 in p['pages']} for d in DATES])
    require(len(common)==1, 'Four observations from one publication')
    return dict(C=np.array(C,dtype=float),D=np.array(D,dtype=float))


def bounds(values,width):
    require(len(values)==4 and min(values)>width>=0., 'Four positive measured levels')
    return (np.asarray(values)[:,None]+np.array([-width,width]))/values[0]


def paths(lab,ed):
    book = ref.book(lab,ed)
    require(ref.canonical([book[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Signed D')
    base,root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    result = {d:[] for d in feb.TREE}
    par = read(feb.demand.buyer.PUBLIC)['parameters']
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d not in result:
            continue
        require(j==feb.TREE.index(d)+1 and len(result[d])==k and key['sign']==2*k+1 and
                ref.canonical(seal)==book[d,k]['inputs']['seal'], 'All cohort addresses')
        with ref.control.model.installed(t,'both'):
            m = t.m
            p = m.p
            require(feb.demand.buyer.parameters(m)==par and
                    (p.al,p.labor_weight,p.labor_elasticity_power,p.gamma[0],p.m_bar)==(5.,1.,1.,1.,.2),
                    'Signed labor terms')
            layers = []
            for h in range(1,4):
                y = t.allocation(x[h],v[h])
                part = np.column_stack([y['omega'],p.m_bar*np.exp(x[h][:,1]),
                                        y['spot'],y['q'],y['ds'],y['picked']])
                require(part.shape==(8**h,6) and np.all(part>0.) and np.all(part[:,0]<1.),
                        'Positive actual layers')
                layers.append(np.repeat(part,8**(3-h),axis=0))
            result[d].append(np.stack(layers,axis=1))
    return {k:np.vstack(v) for k,v in result.items()}


def remaining(use,pi,x,q,omega,par,check=False):
    """Resources left after workers. pi uses actual receipts and is held fixed here."""
    require(min(use,pi,x,q,omega,1.-omega)>0., 'Positive receipts, inputs and wage block')
    sales = pi*use/.15
    unit = par['ab']*par['H']**par['phi']
    coef = sales**.4/(unit*.6**.6*use**.15*x**.1)
    a,b = (1.-omega)*np.sqrt(par['a0']),omega/np.sqrt(coef)
    w = brentq(lambda z:a/np.sqrt(z)+b*z**(-.3)-1., 1.e-5,1.e4,xtol=1.e-14)
    pb = coef*w**.6
    output = sales*np.sqrt(pb)/omega
    labor = (output-.4*sales)/w+q/5.
    value = output-w/labor
    if check:
        w2,eps = act.wage(a,b)
        n = sales*.6/w
        yb = unit*n**.6*use**.15*x**.1
        y0 = (1.-omega)/omega*yb*(pb/(w/par['a0']))**1.5
        err = max(eps,abs(w-w2),abs(output-y0*w/par['a0']-pb*yb),
                  abs(labor-n-y0/par['a0']-q/5.),abs(sales-pb*yb),abs(pi*use-.15*pb*yb))
        require(err<E,'Independent wage and original inputs')
    return value


def floors(fhi,xlo,pmax,qlo,qhi,omega,material,par):
    pi = wt.effective(pmax,fhi,par)
    require(min(fhi,xlo,pmax,qlo,material)>0. and qhi>=qlo, 'Outward physical corner')
    s = []
    for charge in (0.,material*qlo):
        def slack(use):
            return remaining(use,pi,xlo,qhi,omega,par)-charge
        d = brentq(slack,fhi/2048.,16.*fhi,xtol=2.e-14)
        gap = remaining(d,pi,xlo,qhi,omega,par,True)-charge
        require(abs(gap)<E and slack(d-EPS)<0.<slack(d+EPS), 'Monotone worker root')
        s.append(d-EPS)
    require(s[1]>=s[0]>0., 'Ordered minimum inputs')
    return np.asarray(s)


def matrix(entry,price,observed,levels,band,par):
    """Volume rows are measured in units of the same January production."""
    Q = price[0]
    qlo,qhi = np.cumprod(band[:,:,0],axis=0).T*Q+np.array([-EPS,EPS])[:,None]
    pmax = price[1]*np.exp(np.cumsum(observed+feb.demand.B))+EPS
    fmax = levels[5:11:2,1]*Q+EPS
    xmin = levels[6:11:2,0]*Q-EPS
    require(np.all(levels[5:11:2,0]*Q>EPS), 'Interior flexible receipts on every admissible account')
    d = np.stack([floors(fmax[i],xmin[i],pmax[i],qlo[i],qhi[i],*entry[i,:2],par)
                  for i in range(3)],axis=1)
    return d/Q,fmax/Q

def scale_interval(gaps,H,n):
    """Eliminate J_1,...,J_n. Keep all subintervals, including those crossing a shared end."""
    require(1<=n<=3 and np.all(H[:,1]>=H[:,0]) and np.all(H>0.), 'Monthly inventory bands')
    lo,hi = 0.,np.inf
    for i in range(n):
        total = 0.
        for j in range(i+1,n+1):
            total = A*total+gaps[j-1]
            delta = A**(j-i)*H[i,1]-H[j,0]
            if delta>0.:
                lo = max(lo,total/delta)
            elif delta<0.:
                hi = min(hi,total/delta)
            elif total>0.:
                return 1.,-1.
    return float(lo),float(hi)


def joint(v,band,H,n,need,opening_cap):
    """Enforce one set of month-end levels on one physical ledger, including the tail."""
    M,r,cap = prev.full(v,band)
    require(n in (2,3) and M.shape[1]==30 and np.isfinite(opening_cap), 'March bounds the scale')
    M = np.pad(M, ((0,0),(0,n+2)))
    e = np.eye(32+n)
    theta,stocks = e[30],e[31:]
    F,k = prev.volume_terms(v)
    gross = np.pad(F[5:5+2*n:2],((0,0),(0,n+2)))
    require(np.all(k[5:5+2*n:2]==0.), 'Level receipts')
    constraints = np.vstack((M, stocks-H[:n+1,1,None]*theta,
                             H[:n+1,0,None]*theta-stocks,-gross-A*stocks[:-1]+stocks[1:]))
    rhs = np.r_[r,np.zeros(2*(n+1)),-need[:n]]
    # The independent maximum receipts imply a finite upper bound on the scale.
    return constraints,rhs,max(cap,1.+max(0.,opening_cap)*max(1.,H.max()))


def verify_solution(v,band,H,n,need,hi,proof):
    M,r,cap = joint(v,band,H,n,need,hi)
    obj = np.zeros(M.shape[1])
    if proof[0]==-1:
        _,_,error = prev.validate(proof,M,r,cap,obj,v,band)
        return False,error
    z = proof[1:1+len(obj)]
    require(proof[0]==1. and proof[len(obj)+1]==0.,'Positive solution')
    _,_,e = prev.signed(M,r,obj,cap,z,proof[len(obj)+2:])
    error = max(e, prev.lp.physical(v,band,'open',z[:30]), float(np.max(abs(z[9:15]))))
    theta,J = z[30],z[31:]
    F,k = prev.volume_terms(v)
    f = (F@z[:30]+k)[5:5+2*n:2]
    require(error<=EPS and np.all(J>=theta*H[:n+1,0]-EPS) and
            np.all(J<=theta*H[:n+1,1]+EPS) and np.all(f+A*J[:-1]-J[1:]>=need[:n]-EPS),
            'One history with no new business')
    return True,error


def ledger(v,band,H,need,fhi,saved):
    gaps = need-fhi
    lo,hi = scale_interval(gaps,H,1)
    require(0.<lo<np.inf and np.isposinf(hi) and A*H[0,1]>H[1,0], 'February draw')
    # With no upper bound on the scale, February alone cannot rule out the required draw.
    tests = [dict(marginal=True,joint=True,lower=lo,upper=None,error=0.,proof=None)]
    for n in (2,3):
        lower,upper = scale_interval(gaps,H,n)
        require(np.isfinite(upper) and lower>=lo-EPS,'Positive March restocking')
        trial = dict(marginal=lower<=upper+EPS, joint=False, lower=lower,upper=upper,
                     error=0.,proof=None)
        if trial['marginal'] and tests[-1]['joint']:
            M,r,cap = joint(v,band,H,n,need,upper)
            if saved is None:
                proof = prev.prove(M,r,cap,np.zeros(M.shape[1]))
            else:
                proof = np.asarray(saved[n-1]['proof'])
            yes,error = verify_solution(v,band,H,n,need,upper,proof)
            trial.update(joint=yes,error=float(error),proof=proof.tolist())
        tests.append(trial)
    return tests


def summaries(outcomes):
    results = {}
    for a in BUDGET:
        items = [row[a] for row in outcomes]
        group = dict(minimum_draw=float(min(z['draw'][0] for z in items)),
                     min_monthly=np.min([z['draw'] for z in items],axis=0).tolist(),
                     sign=[sum(x['draw'][i]>EPS for x in items) for i in range(3)], maps={})
        for k in MAPS:
            rows = [z[k] for z in items]
            group['maps'][k] = dict(
                marginal=[sum(x[i]['marginal'] for x in rows) for i in range(3)],
                joint=[sum(x[i]['joint'] for x in rows) for i in range(3)],
                lower=min(x[0]['lower'] for x in rows),
                closest=min(x[1]['lower']-x[1]['upper'] for x in rows),
                fits=sum(z['proof'] is not None for x in rows for z in x),
                error=max(z['error'] for x in rows for z in x))
        results[a] = group
    return results


def compute(lab,publish):
    code = signature()
    root = prev.home(lab)
    path = root.parent/'usage987.json'
    prior = read(path) if path.is_file() else None
    require(prior is not None or publish, 'Existing per-address receipts or first run')
    require(SEAL([digest(root/'prices.npz')]+[digest(root/(t+'_'+k+'.npz')) for t,k in prev.GROUPS])
            ==read(prev.PUBLIC)['private'], 'Signed price and physical projections')
    with np.load(root/'prices.npz',allow_pickle=False) as f:
        prices = dict(f.items())
    observation = sources(lab)
    stock = {k:bounds(observation[key],w) for k,(key,w) in MAPS.items()}
    orig = paths(lab,'A')
    require(feb.route.hash_inputs(orig)==feb.route.hash_inputs(paths(lab,'B')), 'Both original archives')
    bank,ids = prev.proof_inputs(lab)
    par = read(feb.demand.buyer.PUBLIC)['parameters']
    results = {}
    private = dict(levels={k:v.tolist() for k,v in observation.items()})
    for t,k in prev.GROUPS:
        label = t+'_'+k
        dated,idx,v,band = orig[t],ids[label],bank[t],bank[k]
        prices_t = prices[t]
        feb.book.eq(dated[:,:,2],prices_t[:,2:5])
        feb.book.eq(dated[:,:,3:6],v[:,:,[0,4,3]]*prices_t[:,0,None,None])
        with np.load(root/(label+'.npz'),allow_pickle=False) as file:
            require(np.array_equal(file['address'],idx), 'No lost addresses')
            levels = file['levels']
        rows = []
        for j,i in enumerate(idx):
            d,fhi = matrix(dated[i],prices_t[i],prices['spot'],levels[j],band,par)
            row = dict(index=int(i),inputs=d.tolist(),maximum=fhi.tolist())
            for a,need in zip(BUDGET,d,strict=True):
                row[a] = dict(draw=(need-fhi).tolist())
                for key,H in stock.items():
                    saved = prior[label][j][a][key] if prior is not None else None
                    row[a][key] = ledger(v[i],band,H,need,fhi,saved)
            rows.append(row)
        private[label] = rows
        results[label] = summaries(rows)
    if prior is None:
        write_json(path,private)
    require(private==read(path) and code==signature(),'Replayed every physical screen')
    public = dict(id=987,code=code,results=results,private=SEAL(private))
    return dict(public,sha=SEAL(public))


def verify(r):
    require(r['id']==987 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'], 'Input receipts')
    for (t,k),n in zip(prev.GROUPS,prev.ELIGIBLE,strict=True):
        u = r['results'][t+'_'+k]
        for a in BUDGET:
            z = u[a]
            require(z['sign'][0]==n and z['min_monthly'][0]==z['minimum_draw']>EPS and
                    all(0<=m<=n for m in z['sign']) and len(z['min_monthly'])==3,
                    'No free February supply')
            for key in MAPS:
                m = z['maps'][key]
                require(m['lower']>0. and m['error']<=EPS and 0<=m['fits']<=2*n,
                        'Inventory mapping')
                for test in ('joint','marginal'):
                    seq = m[test]
                    require(n==seq[0]>=seq[1]>=seq[2]>=0, 'No reinstatement after failure')
                    if key.endswith('wide'):
                        require(min(np.subtract(seq,z['maps'][key[0]][test]))>=0, 'Wider band')
                require(min(np.subtract(m['marginal'],m['joint']))>=0,'Shared accounts')
        for key in MAPS:
            require(min(np.subtract(u['gross']['maps'][key]['joint'],
                                    u['material']['maps'][key]['joint']))>=0,'Ordered tests')
    return [z['material']['maps']['Cwide']['joint'] for z in r['results'].values()]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Full private evidence')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Original checks')
