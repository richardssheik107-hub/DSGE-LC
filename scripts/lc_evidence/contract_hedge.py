"""An imperfect one-period hedge. First-order allocations and leading pricing covariances only."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from model.dsge import linear_re as lr
from . import position_capacity as cap, feed_access as fa, contract_target as ct
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_contract_hedge_20261223.json'
FILES = list(dict.fromkeys([*fa.FILES,*cap.FILES,cap.OUT,ct.OUT,Path(lr.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(contracts=ct.PLAN['months'],samples={'short':[5,16],'extended':[5,20],'all':[0,20]},
            nominal=[False,True],quotes=['close10','settle10'],end=['vwap','weighted_spot','delivery_spot'],
            baseline='Real next expiry-day spot versus the front close on day ten, alternate ends deflated at expiry CPI.',
            roles='a, b dimensionless descriptions of centered errors. No innovation identification. '
                  'Keep original four signs plus one independent auxiliary sign in the local payoff experiment.')
UNIT = np.array([[1.,0.],[0.,1.],[-1.,-1.]])
DUAL = np.array([[1.,0.],[1.,1.],[0.,1.],[-1.,0.],[-1.,-1.],[0.,-1.]])
CORNERS = np.array([[1.,0.],[0.,1.],[-1.,1.],[-1.,0.],[0.,-1.],[1.,-1.]])


def geometry(x,y):
    x,y = x-x.mean(),y-y.mean()
    require(min(np.linalg.norm(x),np.linalg.norm(y),np.linalg.norm(y-x))>1.e-14 and len(y)==len(x)>=4,'Dispersion')
    a = x@y/(x@x)
    b = np.linalg.norm(y-a*x)/np.linalg.norm(x)
    gap = np.linalg.norm(y-x)/np.linalg.norm(x)
    close(a*a+b*b,float(y@y/(x@x)),1.e-12)
    close(gap**2,float((a-1)**2+b*b),1.e-12)
    return dict(a=float(a),b=float(b),gap=float(gap),gain=float(a/(a*a+b*b)),
                independent=float(1/(1+gap*gap)),rho=float(np.corrcoef(y-x,x)[0,1]),
                sd=float(x.std(ddof=1)),sd_y=float(y.std(ddof=1)))


def observed(folder):
    t = rows(folder/'contracts.csv',read(ct.OUT)['local_sha256']['contracts.csv'])
    require(len(t)==20 and [r['start'][:7] for r in t[5:]]==cap.PLAN['months'],'Calendar')
    def vec(k):
        x = np.array([float(r[k]) for r in t])
        require(np.all(np.isfinite(x)&(x>0.)),'Realizations')
        return x
    proxy,loo = {},[]
    for sample,(lo,hi) in PLAN['samples'].items():
        for nominal,f,end in product(PLAN['nominal'],PLAN['quotes'],PLAN['end']):
            scale = 1. if nominal else vec('before_cpi')/vec('end_cpi')
            x,y = [((vec(k)*scale-vec(f))/vec('spot10'))[lo:hi] for k in ('expiry_spot',end)]
            key = '/'.join([sample,'nominal' if nominal else 'real',f,end])
            g = proxy[key] = geometry(x,y)
            if not nominal and f=='close10' and end=='vwap':
                for i in range(len(x)):
                    loo.append(dict(sample=sample,omitted=t[lo+i]['contract'],
                                    **geometry(np.delete(x,i),np.delete(y,i))))
                g['omission'] = {k:cap.span([r[k] for r in loo if r['sample']==sample])
                                 for k in ['a','b','gain','rho','independent']}
    return proxy,loo


def robust(shift,T,b):
    """Minimize max(|I|,|D|,|I+D|) for the translated ellipsoid shift+T v, ||v||<=b.

    Intersect a hexagon and a disk in minimum-norm preimage space. Separately
    solve the dual by a one-dimensional concave search on each of six edges.
    """
    from scipy.optimize import minimize_scalar
    require(T.shape[0]==2 and np.linalg.matrix_rank(T)==2 and b>=0.,'Full row rank and radius')
    pinv = np.linalg.pinv(T)
    def closest(level):
        d = pinv@(level*CORNERS-shift).T
        edge = np.roll(d,-1,axis=1)-d
        a = np.clip(-(d*edge).sum(0)/np.maximum((edge*edge).sum(0),1.e-200),0.,1.)
        pts = d+a*edge
        return pts[:,np.argmin((pts*pts).sum(0))]
    def bound(u):
        return u@shift-b*np.linalg.norm(u@T)
    lower = 0.
    for a,c in zip(DUAL,np.roll(DUAL,-1,axis=0),strict=True):
        v = minimize_scalar(lambda x:-bound(a+x*(c-a)),bounds=(0.,1.),method='bounded',
                            options={'xatol':1.e-14})
        lower = max(lower,bound(a),-v.fun)
    high = float(cap.depth(shift))
    if np.linalg.norm(pinv@shift)<=b:
        z = -pinv@shift
    elif b==0.:
        z = np.zeros(T.shape[1])
    else:
        bottom,z = 0.,np.zeros(T.shape[1])
        for _ in range(56):
            mid = (bottom+high)/2
            u = closest(mid)
            if np.linalg.norm(u)<=b:
                high,z = mid,u
            else:
                bottom = mid
    h = shift+T@z
    upper = float(cap.depth(h))
    require(np.linalg.norm(z)<=b+1.e-11 and abs(upper-lower)<2.e-9,'Primal-dual gap')
    peak = float(np.max(UNIT@shift+b*np.linalg.norm(UNIT@T,axis=1)))
    peak = max(peak,float(np.max(-UNIT@shift+b*np.linalg.norm(UNIT@T,axis=1))))
    return z,h,dict(low=float(lower),high=peak,gap=float(abs(upper-lower)))


def coefficients(m):
    s = lr.solve_linear(m)
    pc = lr.portfolio_conditions(m,s)
    L = s['policy'][:,12:14]/m.scale[12:14]
    K = -np.array(m.p.gamma)[1:,None]*pc['consumption_log_innovation_load'][1:]
    beta = -np.array(m.p.gamma)[1:,None]*L[8:11]
    sigma = float(np.sqrt(pc['conditional_spot_variance']))
    e = pc['spot_innovation_load']/sigma
    R = -np.linalg.solve((beta[1:]-beta[0])*sigma,K[1:]-K[0])
    T = R@(np.eye(4)-np.outer(e,e))
    require(abs(L[[0,1,2,4,5,17,19,20,21]]).max()<1.e-9 and
            abs(T@e).max()<1.e-11 and abs(R[:,3]).max()<1.e-10,'Net transfer or collateral')
    return R,T,e,sigma


def verify(m,h,signal,sigma):
    """Independent linear solution with a changed payoff. Enumerate the 32 sign cases.

    Pure settlement transfers are represented by matured bond endowments.
    The auxiliary sign is not inserted into any production equation.
    """
    require(signal.shape==(5,) and abs(signal[3])<1.e-9 and
            np.isfinite(signal).all() and np.isfinite(sigma) and sigma>0. and signal@signal>0.,'Separate margin sign')
    s = lr.solve_linear(m,h)
    load = s['policy']
    signs = np.array(list(product([-1.,1.],repeat=5)))
    state = np.zeros((32,m.ns))
    state[:,:4] = signs[:,:4]*np.asarray(m.p.shock_scales)
    price = (state/m.scale)@load[4]*m.c0.spot
    shock = signs@signal*sigma
    state[:,12:14] += np.outer(shock-price,h)
    y = (state/m.scale)@load.T
    condition = (y[:,8:11]*(-np.array(m.p.gamma)[1:])).T@shock/32
    gap = np.max(abs(condition-condition[0]))/(m.risk_scale**2*m.c0.spot)
    price_error = abs(price-y[:,4]*m.c0.spot).max()
    collateral = m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(h.sum())
    require(gap<1.e-7 and price_error<1.e-11 and collateral>0. and
            s['linear_equation_max_residual']<1.e-8,'Leading portfolio test')
    return dict(cov_gap=float(gap),physical_price=float(price_error),slack=float(collateral),
                linear=float(s['linear_equation_max_residual']),covariance=float(condition[0]))

def compute(key,q,proxy,cap0):
    base,style = key.rsplit('_',1)
    m = fa.Materials(base,'joint',style=='reserve')
    R,T,e,sigma = coefficients(m)
    h0,scale = R@e,m.c0.q
    close(float(abs(h0-q['hedge'][:2]).max()),0.,1.e-9)
    out = dict(R=R.tolist(),projection=T.tolist(),spot_direction=e.tolist(),q=float(scale),
               sd=float(sigma/m.c0.spot),native=float(cap.depth(h0)/scale),
               native_audit=verify(m,h0,np.r_[e,0.],sigma),results={})
    for label in PLAN['samples']:
        g = proxy[label+'/real/close10/vwap']
        a,b,d = g['a'],g['b'],g['gap']
        norm = a*a+b*b
        v,h,limits = robust(a*h0/norm,T/norm,b)
        close(abs(v@e),0.,1.e-10)
        s = np.r_[a*e+v,np.sqrt(max(0.,b*b-v@v))]
        close(s@s,norm,1.e-10)
        close(float(abs(R@s[:4]/norm-h).max()),0.,1.e-9)
        methods = dict(independent=(h0/(1.+d*d),np.r_[e,d]),
                       projected=(h0*a/norm,np.r_[a*e,b]),minimum=(h,s))
        k = out['results'][label] = dict(low=float(limits['low']/scale),high=float(limits['high']/scale),
                                          dual_gap=limits['gap'],methods={})
        for name,(pos,signal) in methods.items():
            need = float(cap.depth(pos)/scale)
            tests = verify(m,pos,signal,sigma)
            k['methods'][name] = dict(need=need,position=(UNIT@pos/scale).tolist(),signal=signal.tolist(),
                                      audit=tests)
            if label=='extended':
                lim = k['methods'][name]
                lim['cover'] = {j:int(sum(c>=need)) for j,c in cap0.items()}
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['proxy'])==36 and len(v['models'])==4,'Design')
    wanted = {'/'.join([k,'nominal' if n else 'real',q,end])
              for k,n,q,end in product(PLAN['samples'],PLAN['nominal'],PLAN['quotes'],PLAN['end'])}
    require(set(v['proxy'])==wanted and set(v['models'])==set(read(cap.ORE)['models']),'All scenarios')
    for g in v['proxy'].values():
        close((g['a']-1.)**2+g['b']**2,g['gap']**2,1.e-11)
        close(g['gain'],g['a']/(g['a']**2+g['b']**2),1.e-11)
        close(g['independent'],1./(1+g['gap']**2),1.e-11)
        require(g['b']>=0. and g['sd']>0. and g['sd_y']>0.,'Sample geometry')
    rates = read(cap.OUT)
    for key,item in v['models'].items():
        R,e = np.array(item['R']),np.array(item['spot_direction'])
        close(e@e,1.,1.e-10)
        close(abs(e[3]),0.,1.e-10)
        close(float(abs(R@(np.eye(4)-np.outer(e,e))-item['projection']).max()),0.,1.e-10)
        close(float(cap.depth(R@e)/item['q']),item['native'],1.e-10)
        close(rates['ore_anchors'][key]['minimum'],item['native'],1.e-8)
        require(set(item['results'])==set(PLAN['samples']),'Window register')
        for label,r in item['results'].items():
            g = v['proxy'][label+'/real/close10/vwap']
            alt = r['methods']
            require(set(alt)=={'minimum','independent','projected'} and
                    0.<=r['dual_gap']<2.e-9 and 0.<=r['low']<=r['high'],'Minimum exposure')
            close(alt['minimum']['need'],r['low'],1.e-8)
            for k in ('projected','minimum'):
                require(r['low']-1.e-8<=alt[k]['need']<=r['high']+1.e-8,'Bounds')
            for k,f in [('independent','independent'),('projected','gain')]:
                close(alt[k]['need'],abs(g[f])*item['native'],1.e-9)
            for method,a in alt.items():
                h,t = np.array(a['position']),np.array(a['signal'])
                require(t.shape==(5,) and h.shape==(3,) and abs(t[3])<1.e-9,'Risk dimensions')
                close(float(h.sum()),0.,1.e-10)
                close(float(cap.depth(h[:2])),a['need'],1.e-10)
                close(float(abs(R@t[:4]/(t@t)-h[:2]*item['q']).max()),0.,1.e-9)
                pair = (1.,g['gap']) if method=='independent' else (g['a'],g['b'])
                close(float(e@t[:4]),pair[0],1.e-10)
                close(float(t@t),pair[0]**2+pair[1]**2,1.e-9)
                if label=='extended':
                    u = a['cover']
                    require(set(u)==set(cap.PLAN['scenarios']) and
                        0<=u['total']<=u['next']<=u['any_one']<=u['strip']<=15 and
                        u['next']<=u['next_high']<=15 and 0<=u['calendar_mean']<=15,'Coverage')
                    for k,c in rates['ceilings'].items():
                        require((a['need']<=c[0])==(u[k]==15) and
                                (a['need']>c[2])==(u[k]==0),'Range of capacities')
                require(a['audit']['cov_gap']<1.e-7 and a['audit']['slack']>0. and
                        a['audit']['linear']<1.e-8 and a['audit']['physical_price']<1.e-11,'Gates')
    return v


def run(folder,positions,out):
    private_directory(out)
    proxy,loo = observed(folder)
    z = cap.validate(read(cap.OUT))
    info = rows(positions/'months.csv',z['local_sha256']['months.csv'])
    cap0 = {k:np.array([float(r[k]) for r in info]) for k in cap.PLAN['scenarios']}
    models = {key:compute(key,q,proxy,cap0) for key,q in read(cap.ORE)['models'].items()}
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,models=models,proxy=proxy)
    return finish(out,validate(v),{'leave_one.csv':loo})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('contracts','positions','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.contracts,a.positions,a.out)
    if a.publish:
        write_json(OUT,v)
