"""How much of a whole dated movement can a local policy reproduce?

Use a larger continuous cube than the actual sign support, including prehistory.
Allow independent unknown level intercepts. Impose physical inequalities only
on the local approximation. Optimistic diagnostics, never a fitted shock series.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import cost_windows as w
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require,write_json)

cf = w.cf
OUT = VERIFY/'lc_evidence_market_ray_20261220.json'
FILES = [*w.FILES,w.OUT,Path(__file__).resolve()]
NAMES = ['free','hurry','flexible','unassigned','headroom','spot_use','fee',
         'line_headroom','inactive','starts']
FIELDS = list(range(8,15))+[18,19,20]
PLAN = dict(steps=64,change=[37,64],fields=FIELDS,slacks=NAMES,rules=[0,1],
            sets={'unit':[1,[]],'loose':[1000,[]],'free':[1000,[0]],
                  'physical':[1000,[0,1,2,3,4,5,6]],'line':[1000,[7,8,9]],
                  'other':[1000,list(range(1,10))],'all':[1000,list(range(10))],
                  'larger':[10000,list(range(10))]},
            cells=[114,115,116,105,117,118,119,129,130,131,143],
            match=['P','PQ','PQK'],tolerance=1.e-6,px=5,pt=.5,
            note='Original 114/115/116 information cases and the eight previously identified '
                 'same-route compatibility cases of 54e. No fitted parameters. Maximize the '
                 'fraction along the empirical ray, bounded by 1. Prices are exact changes in '
                 'the selected convention. Output and capacity use outer bands on log levels. '
                 'At 1000 and 10000 the extrapolation is a geometric diagnostic only.')


def anchor(case):
    m = cf.cr.cc.sr.Starts(case)
    z = m.recover(m.center[None],m.positive_anchor[None],np.zeros((1,3)))
    raw = [z['inv'],z['hurry'],(1-m.share)*(z['ds']+(1-m.e)*z['due'])-m.tau*(1-m.e)*z['due'],
           z['q']-z['earmarked']-z['toll'],z['capacity']-z['q'],z['ds'],
           z['fee']-m.share*z['U'],z['active']-z['q'],z['capacity']-z['active'],z['j']]
    a = np.concatenate(raw)
    require(a.shape==(10,) and min(a)>0,'Interior benchmark')
    return a


def matrices(load,a):
    start,n = PLAN['change']
    require(load.shape==(69,21,4) and np.isfinite(load).all(),'Loadings')
    k = [0,1,15,*FIELDS]
    require(abs(load[:,k,3]).max()<1.e-12,'Collateral neutrality')
    u = np.zeros((len(k),n,n,3))
    for s in range(n):
        u[:,s,:s+1] = load[s::-1,k,:3].transpose(1,0,2)
    u = u.reshape(len(k),n,n*3)
    links = u[3:]/a[:,None,None]
    require(np.all(abs(links).sum(axis=2)<1.),'Sign support must be interior in tracked levels')
    return u[:3,start-1:],links


def program(u,links,prices,box,match):
    # Last variable is lambda. Offsets put quantity and capacity on arbitrary log scales.
    # Center historical bands on their first month to avoid large intercepts.
    columns = u.shape[2]
    n = u.shape[1]
    require(link_shape(links,columns) and len(prices)==n-1 and match in PLAN['match'],'Design')
    extra = 1+len(match)-1
    Eq = np.zeros((n-1,columns+extra))
    Eq[:,:columns] = np.diff(u[0],axis=0)
    Eq[:,-1] = -prices
    left = []
    for i in range(1,len(match)):
        lo,hi = box[(i-1)*2:i*2]
        require(np.all(hi>=lo) and len(lo)==n,'Outer bands')
        ref = (lo[0]+hi[0])/2.
        A = np.zeros((n,columns+extra))
        A[:,:columns] = u[i]
        A[:,columns+i-1] = 1.
        lower,upper = -A,A.copy()
        lower[:,-1] = lo-ref
        upper[:,-1] = -(hi-ref)
        left.extend([lower,upper])
    A = np.vstack(left) if left else np.empty((0,columns+extra))
    return Eq,A


def link_shape(links,n):
    return links.ndim==3 and len(links)==len(FIELDS) and links.shape[-1]==n


def optimize(E,A,links,bound,allowed):
    q = links.shape[-1]
    # Use u = 100 * x for large boxes. Finite redundant intercept ranges
    # follow directly from |u| and the first raw monthly level constraint.
    scale = min(100.,float(bound))
    level = np.max(abs(A[:,:q]).sum(1),initial=0.)*bound+np.max(abs(A[:,-1]),initial=0.)+1.
    n = E.shape[1]
    rows = np.zeros((len(allowed)*links.shape[1],n))
    rows[:,:q] = -links[allowed].reshape(-1,q)
    G = np.vstack((A,rows))
    b = np.r_[np.zeros(len(A)),np.ones(len(rows))]
    M = E.copy()
    M[:,:q] *= scale
    G[:,:q] *= scale
    low = np.r_[-np.ones(q)*bound/scale,-np.ones(n-q-1)*level,0.]
    high = np.r_[np.ones(q)*bound/scale,np.ones(n-q-1)*level,1.]
    c = np.r_[np.zeros(n-1),-1.]
    sol = linprog(c,A_ub=G,b_ub=b,A_eq=M,b_eq=np.zeros(len(E)),
                  bounds=np.column_stack((low,high)),method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    require(sol.success,str(sol.message))
    x = sol.x
    error = max(abs(M@x).max(),(G@x-b).max(initial=0.),(x-high).max(),(low-x).max())
    # A posteriori dual bound: minimize the Lagrangian over the original box,
    # including any finite-precision stationarity errors.
    y = np.minimum(sol.ineqlin.marginals,0.)
    z = sol.eqlin.marginals
    res = c-G.T@y-M.T@z
    upper = -float(b@y+np.minimum(res*low,res*high).sum())
    ratio = float(x[-1])
    require(error<PLAN['tolerance'] and -1.e-7<=upper-ratio<=PLAN['tolerance'],'LP certificate')
    signal = x[:q]*scale
    margin = 1.+links@signal
    binding = {NAMES[i]:int(np.argmin(margin[i])) for i in allowed if margin[i].min()<1.e-6}
    return dict(value=ratio,upper=upper,dual_gap=upper-ratio,error=float(error),
                binding=binding,signal=float(abs(signal).max())),x



def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==len(PLAN['cells'])*len(PLAN['rules']),'Cases')
    eps = PLAN['tolerance']
    for r,(rule,j) in zip(v['cases'],[(k,i) for k in PLAN['rules'] for i in PLAN['cells']],strict=True):
        require(r['rule']==rule and r['id']==j and list(r['fit'])==PLAN['match'],'Order')
        old = {}
        for name,data in r['fit'].items():
            require(list(data)==list(PLAN['sets']),'All geometries')
            for key,a in data.items():
                bound,ids = PLAN['sets'][key]
                require(-eps<=a['value']<=1.+eps and -eps<=a['dual_gap']<=eps and a['error']<eps
                        and 0<=a['signal']<=bound+eps and a['value']<=old.get(key,1.)+eps,
                        'Nested matching or bounds')
                require(set(a['binding'])<={NAMES[i] for i in ids},'Slack')
                close(a['upper']-a['value'],a['dual_gap'],1.e-10)
                old[key] = a['value']
            for k,l in [('unit','all'),('all','larger'),('all','other'),('all','line'),('all','physical'),
                        ('physical','free'),('free','loose'),('other','loose'),('line','loose')]:
                require(data[k]['value']<=data[l]['value']+eps,'Support nesting')
    return v


def run(base,e,out):
    private_directory(out)
    original = cf.cr.cc.sr.validate(read(cf.cr.cc.sr.OUT))
    require(cf.cr.cc.sr.portable(read(e/'建设安排/audit.json'))==original,'Archive')
    src = w.la.inputs(base,e/'产能口径/正式核验')
    box,_ = w.la.ledger(src,PLAN['px'],PLAN['pt'])
    clocks = w.la.price_clocks(base,src)
    cases,table = [],[]
    for rule in PLAN['rules']:
        price = clocks[rule][0]
        for idx in PLAN['cells']:
            parent = original['cases'][idx]
            path = e/'建设安排'/f'load{idx:03}.npy'
            require(digest(path)==parent['pulse'],'Policy')
            load = np.load(path,allow_pickle=False)
            u,links = matrices(load,anchor(parent['case']))
            # Independently check the dated impulses used in 54e.
            ref,_ = cf.cr.p.replay(load,parent['case'],PLAN['change'])
            require(abs(np.diff(u,axis=1)-ref[[0,2,3]].reshape(3,len(price),-1)).max()<1.e-13,
                    'Price output capacity dates')
            result = {}
            for tag in PLAN['match']:
                E,A = program(u,links,price,box,tag)
                fit = {}
                for group,(bound,subset) in PLAN['sets'].items():
                    data,x = optimize(E,A,links,bound,subset)
                    fit[group] = data
                    table.append(dict(rule=rule,id=idx,match=tag,geometry=group,
                                      variables=' '.join(format(v,'.17g') for v in x)))
                result[tag] = fit
            cases.append(dict(rule=rule,id=idx,fit=result))
            print(rule,idx,[round(result[k]['all']['value'],4) for k in PLAN['match']],flush=True)
    meta = dict(plan=PLAN,cases=cases,sha256_lf=fingerprints(FILES))
    return finish(out,validate(meta),{'primal.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
