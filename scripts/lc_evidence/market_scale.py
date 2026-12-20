"""Inverse check with full monthly changes and an optional constant trend for each series.

Use continuous bounded coordinates, independently reconstruct the dated linear
responses by convolution and report a feasible amplitude and a dual lower bound.
No publication of inferred shock rows. These are not structural estimates.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import market_ray as ray
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_market_scale_20261220.json'
FILES = [*ray.FILES,ray.OUT,Path(__file__).resolve()]
PLAN = dict(trend=[False,True],types=['unrestricted','physical'],cap=1000.,scale=100.,
            limit=1.e-6,months=64,start=36,match=['P','PQ','PQK'],rules=[0,1],
            note='Minimum maximum absolute innovation in units of the original shock. '
                 'Centering alternative allows one unrestricted monthly drift per series. '
                 'Include all earlier dates. Equal support radius across the three real signs. '
                 'Large extrapolations are diagnostic of local incompatibility only.')


def convolution(load,signals,idx):
    require(load.shape==(69,21,4) and signals.shape==(64,3),'Calendar')
    return np.array([sum(np.convolve(load[:,k,s],signals[:,s])[:64] for s in range(3))
                     for k in idx])


def solve(y,base,prices,box,match,trend,physical,geometry):
    u,links = geometry
    q = links.shape[-1]
    m = len(match)
    # Variables are signed dated shocks / 100, unknown log levels, optional
    # linear drift, and a common positive radius / 100.
    d = m if trend else 0
    n = q+m-1+d+1
    scale = PLAN['scale']
    E = np.zeros((len(prices),n))
    E[:,:q] = np.diff(u[0],axis=0)*scale
    if trend:
        E[:,q+m-1] = 1.
    A = np.zeros((q,n))
    A[:,:q] = np.eye(q)
    A[:,-1] = -1.
    G = [A,A.copy()]
    G[1][:,:q] *= -1.
    rhs = [np.zeros(q),np.zeros(q)]
    for j in range(1,m):
        col = np.zeros((len(prices)+1,n))
        col[:,:q] = u[j]*scale
        col[:,q+j-1] = 1.
        if trend:
            col[:,q+m-1+j] = np.arange(len(col))
        lo,hi = box[(j-1)*2:j*2]
        G.extend([col,-col])
        rhs.extend([hi,-lo])
    if physical:
        part = np.zeros((links.shape[0]*links.shape[1],n))
        part[:,:q] = -links.reshape(-1,q)*scale
        G.append(part)
        rhs.append(np.ones(len(part)))
    G,b = np.vstack(G),np.concatenate(rhs)
    # Conservative finite box for all auxiliaries. Any feasible history
    # with radius <= cap obeys it by the first two observed endpoints.
    level = np.max(abs(np.array(box[:4])))
    obs = np.max(abs(u).sum(axis=-1))*PLAN['cap']
    margin = 2*(level+obs+abs(prices).max())+1.
    upper = np.r_[np.full(q,PLAN['cap']/scale),np.full(m-1+d,margin),PLAN['cap']/scale]
    lower = -upper.copy()
    lower[-1] = 0.
    c = np.zeros(n)
    c[-1] = 1.
    res = linprog(c,A_ub=G,b_ub=b,A_eq=E,b_eq=prices,bounds=np.column_stack([lower,upper]),
                  method='highs',options={'dual_feasibility_tolerance':1.e-9,
                                          'primal_feasibility_tolerance':1.e-9})
    require(res.success,res.message)
    x = res.x
    a = np.minimum(res.ineqlin.marginals,0.)
    r = res.eqlin.marginals
    gradient = c-G.T@a-E.T@r
    dual = float((b@a+prices@r+np.minimum(lower*gradient,upper*gradient).sum())*scale)
    residual = max(float(max(G@x-b)),float(max(abs(E@x-prices))),float(max(x-upper)),float(max(lower-x)))
    shocks = x[:q].reshape(64,3)*scale
    amp = float(x[-1]*scale)
    close(amp,float(abs(shocks).max()),PLAN['limit'])
    require(-PLAN['limit']<=amp-dual<=PLAN['limit'] and residual<PLAN['limit'],'Certified bound')
    t = np.arange(28)
    drift = x[q+m-1:-1] if trend else np.zeros(m)
    states = convolution(y,shocks,[0,1,15,*ray.FIELDS])
    history = states[:m,36:]+drift[:,None]*t
    cross = float(abs(np.diff(history[0])-prices).max())
    for j in range(1,m):
        path = history[j]+x[q+j-1]
        cross = max(cross,float(max(box[2*j-2]-path)),float(max(path-box[2*j-1])))
    margins = states[3:]/base[:,None]+1.
    if physical:
        cross = max(cross,-float(margins.min()))
    require(cross<PLAN['limit'],'Independent convolved levels')
    return dict(upper=amp,lower=dual,lp=residual,replay=cross,
                violated=[name for name,z in zip(ray.NAMES,margins,strict=True) if min(z)<-PLAN['limit']]),x


def validate(v):
    check_hashes(v,FILES)
    old = ray.validate(read(ray.OUT))
    require(v['plan']==PLAN and len(v['cases'])==len(old['cases']),'Grid')
    eps = PLAN['limit']
    for r,z in zip(v['cases'],old['cases'],strict=True):
        require(r['rule']==z['rule'] and r['id']==z['id'] and list(r['fits'])==PLAN['match'],'Pairing')
        last = {}
        for tag,info in r['fits'].items():
            require(list(info)==['raw','drift'],'Specifications')
            for spec,a in info.items():
                require(list(a)==PLAN['types'] and
                        a['unrestricted']['lower']<=a['physical']['upper']+eps,'Relaxation')
                for key,y in a.items():
                    require(0<=y['lower']<PLAN['cap'] and -eps<=y['upper']-y['lower']<=eps
                            and max(y['lp'],y['replay'])<eps,'Dual and primal')
                    require(key!='physical' or not y['violated'],'Physical constraints')
                    require(last.get((spec,key),0)<=y['upper']+eps,'Series nesting')
                    last[spec,key] = y['lower']
                    if spec=='drift':
                        require(y['lower']<=info['raw'][key]['upper']+eps,'Free trend')
            x = z['fit'][tag]['unit']
            a = info['raw']['unrestricted']
            require(a['lower']*x['value']<=1.+eps and a['upper']*x['upper']>=1.-eps,
                    'Independent inverse scale')
    return v


def run(base,e,out):
    private_directory(out)
    old = ray.validate(read(ray.OUT))
    archive = ray.cf.cr.cc.sr.validate(read(ray.cf.cr.cc.sr.OUT))
    src = ray.w.la.inputs(base,e/'产能口径/正式核验')
    box,_ = ray.w.la.ledger(src,ray.PLAN['px'],ray.PLAN['pt'])
    clocks = ray.w.la.price_clocks(base,src)
    cases,local = [],[]
    for point in old['cases']:
        rule,j = point['rule'],point['id']
        row = archive['cases'][j]
        path = e/'建设安排'/f'load{j:03}.npy'
        require(digest(path)==row['pulse'],'Pulse archive')
        y = np.load(path,allow_pickle=False)
        a = ray.anchor(row['case'])
        g = ray.matrices(y,a)
        fits = {}
        for tag in PLAN['match']:
            fits[tag] = {}
            for mode in PLAN['trend']:
                key = 'drift' if mode else 'raw'
                fits[tag][key] = {}
                for kind in PLAN['types']:
                    r,x = solve(y,a,clocks[rule][0],box,tag,mode,kind=='physical',g)
                    fits[tag][key][kind] = r
                    local.append(dict(rule=rule,id=j,series=tag,spec=key,kind=kind,
                                      sol=' '.join(format(t,'.17g') for t in x)))
        cases.append(dict(rule=rule,id=j,fits=fits))
        print(rule,j,[round(fits[k]['drift']['physical']['lower'],3) for k in PLAN['match']],flush=True)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=cases)
    return finish(out,validate(v),{'diagnostic.csv':local})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
