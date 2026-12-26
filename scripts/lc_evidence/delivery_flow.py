"""#486. Identify restrictions on physical balances, never treat the residual as sales."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import delivery_market as m
from .record import (ROOT, VERIFY, read, require, rows, mapped, fingerprints, check_hashes,
                     private_directory, write_json, finish)

b,e,rep = m.b,m.e,m.rep
DOC = ROOT/'references/lc_evidence_delivery_flow_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*m.FILES,DOC,Path(__file__).resolve()]
EPS = 1.e-8
KINDS = ('production','change','exit','delivery')
ALL = dict(all=b.DATES,early=b.DATES[:13],later=b.DATES[13:],
           without_graph=b.DATES[3:],extension=e.DATES)


def coordinates(current,prev,stock,lag,s):
    require(0.<s<=1. and np.min([current,prev,stock,lag])>0.,'Consistent denominator')
    a = current/prev
    change = (stock-lag)/prev
    delivery = (current+s*lag-stock)/prev
    m.same(a-change,delivery+(1.-s)*lag/prev)
    return np.stack([a,change,a-change,delivery],axis=-1)


def panel(study,v,s):
    market = mapped(rows(study/'真实校准_20261225'/('市场'+v)/'monthly.csv',
                         read(b.level.PIN['emp_market'])['local_sha256']['monthly.csv']),'month')
    plans = mapped(rows(study/'实据校核_20261225'/('排产'+v)/'issues.csv',
                         read(b.level.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    q,stock,_ = e.sources(study,v)
    values = {}
    for d in b.DATES+e.DATES:
        prev = m.PRIOR[d]
        if d in b.DATES:
            a,c = (float(plans[d][k]) for k in ('reported','prior'))
            x,y = (float(market[j]['mysteel']) for j in (d,prev))
            for j,n,i in ((d,a,x),(prev,c,y)):
                if j in stock:
                    m.same(i,float(stock[j]['数量吨']))
                if j in q:
                    m.same(n,float(q[j]['调研产量吨']))
        else:
            a,c = [float(q[j]['调研产量吨']) for j in [d,prev]]
            x,y = [float(stock[j]['数量吨']) for j in [d,prev]]
        values[d] = coordinates(a,c,x,y,s)
    return values


def model(table,s):
    def col(k):
        return np.array([float(i[k]) for i in table])
    a = coordinates(col('c_q'),col('p_q'),col('c_physical'),col('p_physical'),s)
    m.same(a[:,3],col('c_physical_delivery')/col('p_q'),EPS)
    m.same(a[:,3],(col('c_ds')+col('c_due'))/col('p_q'),EPS)
    return a


def hull(z,target):
    """Chebyshev distance: feasible weights and a separating direction, checked directly."""
    y = z-target
    n = len(y)
    require(y.shape==(n,2) and n and np.isfinite(y).all(),'Two-dimensional support')
    # Deduplicate only exact points, keep originals for the envelope test.
    src = np.unique(y,axis=0)
    k = len(src)
    a = np.column_stack((np.vstack([src.T,-src.T]),-np.ones(4)))
    eq = np.r_[np.ones(k),0.][None,:]
    result = linprog(np.r_[np.zeros(k),1.],A_ub=a,b_ub=np.zeros(4),A_eq=eq,b_eq=[1.],
                     method='highs',options={'dual_feasibility_tolerance':1.e-9,
                                             'primal_feasibility_tolerance':1.e-9})
    require(result.success and np.isfinite(result.fun),'Hull solve')
    w = result.x[:-1]
    direction = result.ineqlin.marginals[2:]-result.ineqlin.marginals[:2]
    require(w.min()>=-1.e-10 and abs(w.sum()-1.)<1.e-9 and np.abs(direction).sum()<=1.+1.e-9,
            'Feasible primal and dual')
    w = np.maximum(0.,w)
    w /= w.sum()
    direction /= max(1.,np.abs(direction).sum())
    lo = max(0.,float((y@direction).min()))
    hi = float(np.max(abs(w@src)))
    require(lo<=hi+1.e-12 and hi-lo<=EPS and not lo<=EPS<hi,'Uncertain exclusion')
    return lo,hi,direction


def production_slice(z,y):
    """Among mixtures delivering the actual production ratio, bound the two exits.
    Complementary to freely replacing production and inheriting the measured stock.
    A weighted point is only a necessary test, never a new economic solution.
    """
    if y[0]<z[:,0].min() or y[0]>z[:,0].max():
        return dict(slice_status='unreachable',fixed_exit_gap=None,fixed_delivery_gap=None)
    x = np.unique(z[:,[0,2,3]],axis=0)
    a = np.vstack((np.ones(len(x)),x[:,0]-y[0]))
    bounds = []
    for j in (1,2):
        values = []
        for sign in (1.,-1.):
            c = sign*x[:,j]
            res = linprog(c,A_eq=a,b_eq=[1.,0.],method='highs',
                         options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
            require(res.success and res.x.min()>=-1.e-9 and
                    abs(res.x.sum()-1.)<=1.e-9 and abs(a[1]@res.x)<1.e-9,'Feasible output mixture')
            dual = res.eqlin.marginals[1]
            require(abs(float(np.min(c-dual*a[1]))-res.fun)<EPS,'Conditional support bound')
            values.append(res.fun*sign)
        require(values[0]<=values[1]+EPS,'Ordered interval')
        bounds.append(max(0.,values[0]-y[j+1],y[j+1]-values[1]))
    return dict(slice_status='reachable',fixed_exit_gap=bounds[0],fixed_delivery_gap=bounds[1])


def test(z,y):
    g = np.maximum(0.,np.maximum(z.min(0)-y,y-z.max(0)))
    lo,hi,d = hull(z[:,:2],y[:2])
    m.same(z[:,0]-z[:,1],z[:,2])
    require(hi+1.e-11>=g[:2].max(),'Joint bound dominates marginals')
    cut = production_slice(z,y)
    if cut['slice_status']=='reachable':
        require(cut['fixed_exit_gap']+EPS>=max(g[2],hi) and
                cut['fixed_delivery_gap']+EPS>=g[3],'Conditioning cannot expand the exit ranges')
    return dict(**{k:float(h) for k,h in zip(KINDS,g)},low=lo,high=hi,**cut,
                production_coefficient=d[0],stock_coefficient=d[1])


def account(dates,truth,model):
    if not dates:
        return dict(n=0)
    err = np.array([model[d].mean(0)-truth[d] for d in dates])
    a,u,c,h = err.T
    m.same(a-c,u)
    m.same((a@u)-(c@u),u@u)
    require(u@u>1.e-14,'Nonconstant balance gap')
    return dict(n=len(dates),production_share=round(float(a@u/(u@u)),5),
                exit_share=round(float(-c@u/(u@u)),5),
                error=np.sqrt(np.mean(err**2,axis=0)).round(6).tolist(),
                avg=np.mean(err,axis=0).round(6).tolist())


def pool(win,dates,truth,tables,ledger):
    observations = {}
    for d in dates:
        if not all(d in v for v in tables.values()):
            continue
        z = np.vstack([v[d] for v in tables.values()])
        r = test(z,truth[d])
        observations[d] = r
        ledger.append(dict(pool=win,date=d,branches=len(z),**r))
    result = {}
    for label,scope in ALL.items():
        a = [observations[d] for d in scope if d in observations]
        if not a:
            result[label] = dict(n=0)
            continue
        flags = np.array([[t[k]>EPS for k in [*KINDS,'low']] for t in a])
        valid = [r for r in a if r['slice_status']=='reachable']
        result[label] = dict(n=len(a),can_match=len(valid),
                          fixed_exit=sum(bool(r['fixed_exit_gap']>EPS) for r in valid),
                          fixed_delivery=sum(bool(r['fixed_delivery_gap']>EPS) for r in valid),
                          outside=flags.sum(0).tolist(),
                          strictly_joint=int((~flags[:,:2].any(1)&flags[:,-1]).sum()),
                          high=max(round(t['high'],6) for t in a),
                          lower=np.mean([[t[k] for k in [*KINDS,'low']] for t in a],0).round(6).tolist())
    return result


def validate(r=None):
    if r is None:
        r = read(OUT)
    check_hashes(r,[*FILES,b.OUT,e.OUT,m.OUT])
    ref = m.validate()
    require(r['id']==486 and set(r['pools'])=={'d4','d5','both'}
            and set(r['cases'])==set(ref['book']['tests'])
            and set(r['local_sha256'])=={'bounds.csv','balances.csv'},'All tests')
    for case,z in r['cases'].items():
        require(set(z)==set(ALL),'Periods')
        for w,summary in z.items():
            tag = 'tail' if w=='extension' else 'book'
            n = ref[tag]['roots'][case]['n']
            require(0<=summary['n']<=min(n,len(ALL[w])) and (w not in ('all','extension')
                    or summary['n']==n),'Coverage')
            if summary['n']:
                m.same(summary['production_share']+summary['exit_share'],1.,1.1e-5)
                require(all(abs(x)<=y+1.e-6 for x,y in zip(summary['avg'],summary['error'],strict=True)),
                        'Bounds on errors')
    for label,p in r['pools'].items():
        require(set(p)==set(ALL),'Intervals')
        for w,s in p.items():
            n = s['n']
            require(0<=n<=len(ALL[w]),'Full sample denominator')
            if w in ('all','extension') and label=='both':
                require(n==ref['tail' if w=='extension' else 'book']['paired'],'Joint observations')
            if n:
                a,q,c,h,j = s['outside']
                require(0<=max(s['fixed_exit'],s['fixed_delivery'])<=s['can_match']<=n-a and
                        0<=min(a,q,c,h,j) and max(a,q,c,h,j)<=n and
                        max(a,q)<=j-s['strictly_joint']<=a+q and 0<=s['strictly_joint']<=j
                        and max(s['lower'][:2])<=s['lower'][-1]+1.e-6<=s['high']+2.e-6,
                        'Joint feasibility or accounting')
    return r


def build(study,base,version,dest,depths,public):
    full = depths==b.P['depths']
    require(not public or full,'Both horizons')
    private_directory(dest)
    groups = list(rep.designs(depths))
    t = b.s.system(study,1,'free',version)
    s = float(t.m.p.inventory_survival)
    require(s==t.m.loss and 0.<s<=1.,'Same attrition')
    observed = panel(study,version,s)
    tables,ledger,private = {},[],[]
    for scope,suffix in [('book',''),('tail','后段')]:
        dirs = base/('交付树'+suffix+'A'),base/('交付复核'+suffix+version)
        samples,_ = m.cases(study,version,scope,dirs,groups,full)
        for case,items in samples.items():
            for d,table in items.items():
                z = model(table,s)
                tables.setdefault(case,{})[d] = z
                private.append(dict(case=case,date=d,n=len(z),
                    **{k:float(t1) for k,t1 in zip(KINDS,observed[d])},
                    **{'raw_'+k:float(t1) for k,t1 in zip(KINDS,z.mean(0))}))
    cases = {name:{k:account([d for d in sub if d in t0],observed,t0)
             for k,sub in ALL.items()} for name,t0 in tables.items()}
    pools = {f'd{dep}':{k:v for k,v in tables.items() if f'_d{dep}_' in k} for dep in depths}
    if full:
        pools['both'] = tables
    sets = {k:pool(k,b.DATES+e.DATES,observed,data,ledger) for k,data in pools.items()}
    result = dict(id=486,cases=cases,pools=sets,survival=s,
               sha256_lf=fingerprints([*FILES,b.OUT,e.OUT,m.OUT] if full else FILES))
    finish(dest,result,{'bounds.csv':ledger,'balances.csv':private})
    if full:
        validate(result)
    if public:
        write_json(OUT,result)
    print('balances',len(private),'hulls',len(ledger),[(k,p['all']) for k,p in sets.items()])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--version',choices=['A','B'])
    p.add_argument('--dest',type=Path)
    p.add_argument('--depths',type=int,nargs='+',default=b.P['depths'])
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.study:
        build(**vars(a))
    else:
        require(not a.public,'Provide authorized inputs')
        print(validate()['pools']['both'])
