"""#989. Convex minimum-cost bound on the no-loss buyer sensitivity in #988."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import dispatch_support_coverage as cap
from .record import ROOT, VERIFY, require, read, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_expenses_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*cap.FILES,cap.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_expenses.py']))
EPS,E,SEAL,use = cap.EPS,cap.E,cap.SEAL,cap.use
prev = use.prev
LABEL = '2026-03_display'
CASES = ('D','Dwide')
RULES = ('same_output','operations','storage')


def signature():
    a = read(REG)
    require(a['id']==989 and tuple(a['tests'])==RULES and a['eligible']==64 and
            a['threshold']==EPS and a['identity']==E,'Only lossless survivors')
    cap.verify(read(cap.PUBLIC))
    return SEAL(fingerprints(FILES))


def load_terms(lab,ed):
    ref,feb = use.ref,use.feb
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Frozen controls')
    base,root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    terms = []
    par = read(feb.demand.buyer.PUBLIC)['parameters']
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d!='2026-03':
            continue
        require(j==2 and len(terms)==8*k and key['sign']==2*k+1 and
                ref.canonical(seal)==signed[d,k]['inputs']['seal'],'D March cohort')
        with ref.control.model.installed(t,'both'):
            m = t.m
            p = m.p
            r = m.c0.q/m.A
            mu = p.alpha_q*r**m.b
            require(feb.demand.buyer.parameters(m)==par and
                    (p.m_bar,p.al,p.labor_weight,p.labor_elasticity_power,p.gamma[0],
                     p.storage_linear,p.storage_quadratic,m.tau,m.loss)==(.2,5.,1.,1.,1.,.02,.05,.5,.99)
                    and min(m.chi,m.cscale,m.usable,m.xi,m.k,m.ded,m.factor,mu,r)>0.
                    and min(m.eta,m.b)>1. and abs(sum(m.shares)-1.)<E and
                    min(m.other)>0. and min(m.mix)>0. and abs(sum(m.mix)-1.)<E and
                    max(abs(m.other+m.ded*m.mix-m.shares))<E and
                    max(abs(m.slopes-mu*m.b/r))<E, 'Six cells with same reference slopes')
            y = t.allocation(x[1],v[1])
            for i,s in enumerate(x[1]):
                K = s[6]+s[9:11]@p.ramp_weights
                a0 = m.shares@s[20:23]
                vals = dict(K=K,old=a0,mu=mu,r=r,b=m.b,chi=m.chi,c=m.cscale,eta=m.eta,
                            adj=p.adjustment_q,k=m.k,xi=m.xi,rho=m.theta,u=m.usable,ded=m.ded,
                            m=p.m_bar*np.exp(s[1]),q0=s[4],plan=s[17],free=s[18],tau=m.tau,
                            omega=y['omega'][i],stock=m.factor*m.c0.spot/m.c0.q)
                require(min(K,a0,s[4],s[17])>0 and s[18]>=-EPS, 'Carried physical states')
                terms.append({k:float(v) for k,v in vals.items()})
    require(len(terms)==64,'Every February prefix')
    return terms


def buyer(fhi,dhi,xlo,pmax,omega,p):
    """Maximum use and receipts. The favorable spot multiplies use only in the FOC."""
    pi = use.wt.effective(pmax,fhi,p)
    R = pi*dhi/.15
    unit = p['ab']*p['H']**p['phi']
    coef = R**.4/(unit*.6**.6*dhi**.15*xlo**.1)
    w,err = use.act.wage((1.-omega)*np.sqrt(p['a0']),omega/np.sqrt(coef))
    pb = coef*w**.6
    out = R*np.sqrt(pb)/omega
    n0 = (out-.4*R)/w
    rev = use.remaining(dhi,pi,xlo,1.,omega,p,True)
    require(err<E and abs(out-w/(n0+.2)-rev)<E,'Independent buyer block')
    return np.array([out,w,n0])


def plant(q,a,z):
    """Jensen bound and derivatives, common unit costs exclude raw materials."""
    r,b,mu,K = z['r'],z['b'],z['mu'],z['K']
    gap = q/a-r
    phi = mu*(r/(1.+b)+gap+.5*b/r*gap**2)
    mc = mu*(1.+b/r*gap)
    value = a*phi+z['c']*K*(a/K)**z['eta']/z['eta']+.5*z['chi']*(a-z['old'])**2/K
    da = phi-mc*q/a+z['c']*(a/K)**(z['eta']-1.)+z['chi']*(a-z['old'])/K
    dq = mc
    for weight,u,v in ((z['adj'],1.,z['q0']),(z['k'],1.,z['plan']),(z['xi'],z['rho'],z['toll'])):
        value += .5*weight*(u*q-v)**2
        dq += weight*u*(u*q-v)
    return value,dq,da


def certificate(z,market,lo,hi):
    """Minimize a convex relaxation and certify the lower bound with its own tangent."""
    y,w,n0 = market
    u,t = z['u'],z['toll']/z['ded']
    require(0.<lo<hi and min(y,w,n0,t,u)>0., 'Valid market corner')
    def net(q):
        labor = n0+q/5.
        return w/labor+z['m']*q-y,z['m']-w/(5.*labor**2)
    first = float(np.clip(5.*(np.sqrt(w/(5.*z['m']))-n0),lo,hi))
    base = net(first)[0]
    def at(q):
        a = max(q,t)/u
        if plant(q,a,z)[2]<0.:
            upper = max(a,z['old'],z['K'])
            require(plant(q,upper,z)[2]>=0.,'Upper activation bracket')
            a = brentq(lambda x:plant(q,x,z)[2],a,upper,xtol=1.e-14)
        return a
    def obj(q,a):
        cost,dq,da = plant(q,a,z)
        v,g = net(q)
        return v+cost,g+dq,da
    def grad(q):
        a = at(q)
        _,dq,da = obj(q,a)
        return dq+(da/u if q>=t else 0.)
    points = [lo,hi]
    if lo<=t<=hi:
        points.append(t)
    if grad(lo)<0.<grad(hi):
        points.append(brentq(grad,lo,hi,xtol=1.e-14))
    q = min(points,key=lambda x:obj(x,at(x))[0])
    a = at(q)+1.e-13
    value,dq,da = obj(q,a)
    # For any Q in [lo,hi] minimum activation is max(Q,t)/u. A nonnegative
    # tangent slope removes any need to impose an upper activation limit.
    require(da>=0.,'Nonnegative activation gradient')
    endpoints = [lo,hi,float(np.clip(t,lo,hi))]
    lower = value+min(dq*(x-q)+da*(max(x,t)/u-a) for x in endpoints)
    err = max(abs(value-lower),abs(plant(q+1.e-21j,a,z)[0].imag*1.e21+net(q)[1]-dq),
              abs(plant(q,a+1.e-21j,z)[0].imag*1.e21-da))
    require(err<E and lower>=base-E and a>=max(q,t)/u, 'Convex cost and derivative checks')
    return float(base),float(lower),float(err),[float(q),float(a)]


def expense(band,v,levels,p_jan,spot,H,share,z,p):
    q0 = z['q0']
    require(abs(v[5]*q0-z['free'])<E,'Actual inherited free stock')
    qlo,qhi = band[:,0]*q0+np.array([-EPS,EPS])
    slo,shi = band[:,1]*v[2]*q0+np.array([-EPS,EPS])
    wmax,reserve,batch = v[7:10]*[2*q0,q0,q0]
    # Give all reported raw stock to the buyer for the draw, but use only
    # the required minimum fraction for its custody expense.
    fhi = q0*levels[5,1]+EPS
    dhi = fhi+q0*(H[0,1]-H[1,0])+EPS
    xlo = q0*levels[6,0]-EPS
    pmax = p_jan*np.exp(spot+use.feb.demand.B)+EPS
    mkt = buyer(fhi,dhi,xlo,pmax,z['omega'],p)
    base,op,err,point = certificate(dict(z,toll=z['tau']*batch),mkt,qlo,qhi)
    ilow,ihigh = max(0.,slo-wmax-reserve),shi-reserve
    require(0.<=ilow<=ihigh and 0.<share<=1.+EPS,'Inventory domain')
    dist = max(0.,ilow-z['free'],z['free']-ihigh)
    ending = max(0.,q0*H[1,0]*(share-EPS)-EPS)
    seller = .02*max(0.,slo-wmax)+.025*ilow**2+.5*z['stock']*dist**2
    downstream = .02*ending+.025*ending**2
    return dict(shortfall=[base,op,op+seller+downstream],error=err,point=point,
                seller=float(seller),buyer=float(downstream))

def compute(lab,publish):
    code = signature()
    root = use.prev.home(lab)
    coverage,usage = [read(root.parent/name) for name in ('coverage988.json','usage987.json')]
    require(SEAL(coverage)==read(cap.PUBLIC)['private'] and SEAL(usage)==read(use.PUBLIC)['private'],
            'Both previous audits')
    files = [root/'prices.npz']+[root/(t+'_'+k+'.npz') for t,k in prev.GROUPS]
    require(SEAL([digest(f) for f in files])==read(prev.PUBLIC)['private'],'Original material supports')
    data,ids = prev.proof_inputs(lab)
    par = read(use.feb.demand.buyer.PUBLIC)['parameters']
    z = load_terms(lab,'A')
    require(z==load_terms(lab,'B'), 'Same inherited costs')
    with np.load(files[0],allow_pickle=False) as f:
        prices = f['2026-03']
        spot = f['spot'][0]
    with np.load(root/(LABEL+'.npz'),allow_pickle=False) as f:
        idx,levels = f['address'],f['levels']
    require(np.array_equal(idx,ids[LABEL]), 'All eligible histories')
    q,h = cap.denominator(lab)
    require(coverage['initial']==[q,h], 'Verified denominator')
    summary,details = {},{}
    for k in CASES:
        H = use.bounds(usage['levels']['D'],use.MAPS[k][1])*usage['levels']['D'][0]/(q-h)
        ls = coverage[LABEL]['material_lossless_'+k]
        rows = {}
        for j,row in enumerate(ls):
            if not row['shared']:
                continue
            i = int(idx[j])
            inputs = z[i//64]
            require(abs(inputs['q0']-prices[i,0])<E and usage[LABEL][j]['index']==i,
                    'Actual January scale and shared February node')
            rows[str(i)] = expense(data['display'][0],data['2026-03'][i,0],levels[j],
                                   prices[i,1],spot,H,row['minimum'],inputs,par)
        require(len(rows)==64,'Entire no-loss sensitivity')
        details[k] = rows
        short = np.array([v['shortfall'] for v in rows.values()])
        require(np.all(np.diff(short,axis=1)>=-E),'Monotonic resource bounds')
        summary[k] = dict(n=len(rows),prefix=len({int(i)//64 for i in rows}),
                          error=max(v['error'] for v in rows.values()),
                          min_shortfall=short.min(axis=0).tolist(),
                          max_shortfall=short.max(axis=0).tolist(),
                          excluded=(short>EPS).sum(axis=0).tolist())
    require(details['D'].keys()==details['Dwide'].keys(),'Exactly the same original records')
    path = root.parent/'expenses989.json'
    if publish and not path.exists():
        write_json(path,details)
    require(details==read(path) and signature()==code,'Complete cost comparison')
    out = dict(id=989,code=code,results=summary,private=SEAL(details))
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==989 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Minimized operating costs')
    for k in CASES:
        z = r['results'][k]
        a,b,c = z['excluded']
        require(0<=a<=b<=c<=z['n']==64 and 0<z['prefix']<=64 and z['error']<E,'Complete support')
        for lo,hi,n in zip(z['min_shortfall'],z['max_shortfall'],z['excluded'],strict=True):
            require(lo<=hi and (lo>EPS)==(n==64) and (hi<=EPS)==(n==0),'Outward threshold')
    return [r['results'][k]['excluded'] for k in CASES]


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
