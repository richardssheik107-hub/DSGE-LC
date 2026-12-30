"""Private downstream deviations on the certified #997 trees, never a market solution."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, hstack, block_diag
from scipy.sparse.linalg import spsolve

from . import dispatch_dual_report as trial
from .record import ROOT, VERIFY, read, require, write_json, fingerprints, digest

REG = ROOT/'references/lc_evidence_dispatch_dual_rights_20261230.json'
PUBLIC = VERIFY/REG.name
RUN = trial.run
FILES = list(dict.fromkeys([*trial.FILES,trial.PUBLIC,REG,Path(__file__).resolve()]))
P = read(REG)
TOL,EPS = 1.e-8,1.e-10
NODES = np.array([1,8,64,512,4096])
D, N = int(NODES[:-1].sum()), int(NODES.sum())


def absolute(x):
    return float(np.max(np.abs(x)))


def receipt(price, fee, threshold, k0, net):
    """Maximize .4*K*(net+f)^.625 minus the flex bill over f>=0. No extrapolation below zero."""
    require(min(fee,threshold)>0. and np.all(price>0.) and np.all(k0>0.),
            'Positive prices, slope, technologies and premium threshold')
    wanted = (.25*k0/price)**(1./.375)
    f = np.maximum(wanted-net,0.)
    excess = f>threshold
    if np.any(excess):
        c,b,w = k0[excess],net[excess],price[excess]
        lo = np.maximum(threshold,-b)
        hi = f[excess].copy()
        for _ in range(58):
            mid = .5*(lo+hi)
            up = .25*c > (w+fee*(mid-threshold))*np.maximum(mid+b,0.)**.375
            lo = np.where(up,mid,lo)
            hi = np.where(up,hi,mid)
        f[excess] = (lo+hi)*.5
    total = f+net
    require((total>0.).all(),'Strictly positive use')
    revenue = k0*total**.625
    value = .25*revenue/total
    # Slope of marginal operating profits in exogenous net receipts.
    k = .375*value/total
    slope = np.where(f==0.,-k,np.where(excess,-k*fee/(k+fee),0.))
    return f,total,revenue,value,slope


def incidence():
    """Each closing choice is inherited by all eight children with its own address."""
    current = eye(N,D,format='csr')
    prior = csr_matrix((np.ones(N-1),(np.arange(1,N),np.arange(N-1)//8)),shape=(N,D))
    return current,prior


def weights(price,discount,c):
    """Construct positive budget multipliers with nonpositive coefficients on new assets."""
    v = discount/c**2
    for j in range(3,-1,-1):
        pos = (8**j-1)//7
        sl = slice(pos,pos+8**j)
        children = v[8*pos+1:8*(pos+8**j)+1].reshape(-1,8).sum(1)
        v[sl] = np.maximum(v[sl], (children/price[sl])*(1.+1.e-14))
    debt = v[:D]*price[:D]-v[1:].reshape(D,8).sum(1)
    require(np.min(debt)>=0. and np.min(v)>0., 'Nonnegative borrowing slack price')
    return v,debt


class Buyer:
    """No aggregate re-clearing. Wages, prices, orders, derivative holdings and leaf bonds fixed."""
    def __init__(self,t,X,V):
        z = [t.allocation(x,v) for x,v in zip(X,V,strict=True)]
        take = lambda k:np.concatenate([r[k] for r in z])
        m,p = t.m,t.m.p
        require((p.labor_share,p.alpha_s,p.alpha_c,p.gamma[2])==(.60,.15,.10,2.)
                and np.array_equal(t.prob,np.full(8,1./8)) and
                tuple(map(len,X))==tuple(NODES) and not X[0][0,27:].any(),
                'Fixed downstream curvature, kernel, zero balances and addresses')
        self.p,self.a = p,m.loss
        self.spot,self.flex,self.k = take('spot'),m.c0.flexible,m.flex_k
        self.w,self.pb,self.bond = take('w'),take('pb'),take('bond_price')
        self.contract,self.f0 = take('picked'),take('ds')
        self.b0 = take('next_bonds')[:,2]
        self.floor = p.debt_floors[2]
        self.current,self.parent = incidence()
        self.A = (self.a*self.parent-self.current).tocsr()
        self.B = (self.parent-diags(self.bond)@self.current).tocsr()
        stock = take('buyer_stock')
        self.total0 = stock.sum(1)
        self.contract_stock = stock[:,1]
        self.use = take('buyer_use')
        R = self.R = self.pb*take('yb')
        self.qref = m.qref
        self.base = (R-self.w*take('nd')-self.spot*self.f0
                     -.5*self.k*np.maximum(0.,self.f0-self.flex)**2-take('buyer_fee'))
        # Independently close the original budget at the reported controls,
        # including old settlement, order adjustment and the uncollected lot.
        states = np.vstack(X)
        fresh = (1.-m.e)*states[:,19]
        early = m.e*((1.-m.late)*take('c')+m.late*states[:,5])/m.loss
        predetermined = (states[:,13]+states[:,15]*(self.spot-states[:,16])
                         -fresh*take('point_price')-early*take('advance_price')
                         -.5*p.adjustment_c*(take('c')-states[:,5])**2
                         -p.storage_linear*m.pickup_r*states[:,5])
        self.c0 = self.base+predetermined-self.bond*self.b0
        self.utility = np.repeat((p.beta/8.)**np.arange(5),NODES)*self.c0[0]**2
        self.check = max(absolute(self.c0-take('consumption')[:,2]),
                         absolute(self.A@self.total0[:D]+self.f0+self.contract-self.use.sum(1)),
                         absolute(self.total0[D:]),absolute(self.parent@self.b0[:D]-np.r_[0.,states[1:,13]]))
        require(self.check<=EPS and (self.c0>0.).all() and np.min(self.b0)>=self.floor,
                'Replayed budget, material and debt history')
        self.product = self.pb*p.ab*p.fixed_factor**p.phi
        self.K = (self.product*(.6/self.w)**.6 * .6**.15 * .4**.10)**2.5
        self.mu0 = R[:,None]*np.array([.15,.10])/self.use
        self.lb = np.r_[np.zeros(D),self.floor-self.b0[:D]]

    def gain(self,c):
        require(np.min(c)>0., 'Positive private consumption')
        return float(self.utility@((c-self.c0)/(self.c0*c)))

    def upper(self,c,mu,movable=True):
        """Weak duality for the entire tree. No fitted utility weights or assumed slackness."""
        p = self.p
        require(mu.shape==(N,2) and min(mu.min(),c.min())>0.,'Two positive marginal products')
        if movable:
            v,eta = weights(self.bond,self.utility,c)
        else:
            v,eta = self.utility/c**2,np.zeros(D)
        # Supremum over consumption less the original utility and marginal budget.
        utility = np.sum((np.sqrt(self.utility/self.c0)-np.sqrt(v*self.c0))**2)
        borrowing = eta@(self.b0[:D]-self.floor)
        # Supremum over labor and uses; f is bought separately at the nonlinear invoice.
        rate = (self.product*(.6/self.w)**.6*(.15/mu[:,0])**.15*(.10/mu[:,1])**.10)**(1./.15)
        prem = np.maximum(mu[:,0]-self.spot,0.)
        sup = .15*rate + self.contract*mu[:,1]+prem*self.flex+.5*prem**2/self.k
        net = self.a*(self.parent.T@(v[:,None]*mu))/v[:D,None]-mu[:D,:]-p.storage_linear
        ware = np.maximum(0.,net.max(1))**2/(2.*p.storage_quadratic)
        bound = utility + borrowing + v@(sup-self.base) + v[:D]@ware
        require(np.isfinite(bound) and bound>=-EPS,'Nonempty feasible reference within bound')
        return float(bound)

    def calculate(self,u,full):
        s,b = u[:D],u[D:]
        end = self.current@s
        f,t,R,value,slope = receipt(self.spot,self.k,self.flex,self.K,self.contract+self.A@s)
        bill = (self.p.storage_linear+.5*self.p.storage_quadratic*end)*end
        profit = .4*R-self.spot*f-.5*self.k*np.maximum(f-self.flex,0.)**2-bill
        c = self.c0+(profit-self.base)+self.B@b
        if not full:
            return None if c.min()<=0. else self.gain(c)
        require(c.min()>0. and np.isfinite(c).all(), 'Feasible pooled consumption')
        y = self.utility/c**2
        J = hstack([diags(value)@self.A-
                    diags(self.p.storage_linear+self.p.storage_quadratic*end)@self.current,self.B],
                   format='csr')
        grad = -np.asarray(J.T@y)
        curvature = (self.A.T@diags(-y*slope)@self.A
                     +diags(y[:D]*self.p.storage_quadratic))
        H = (J.T@diags(2.*y/c)@J+block_diag((curvature,csr_matrix((D,D))))).tocsr()
        return c,value,f,t,R,grad,H

    def audit(self,u,movable):
        p = self.p
        c,mu,f,total,R,g,_ = self.calculate(u,True)
        s,b = u[:D],u[D:]
        margin = self.spot+self.k*np.maximum(0.,f-self.flex)-mu
        labor = .60*R/self.w
        output = self.product*labor**.60*(.60*total)**.15*(.40*total)**.10
        lower = self.gain(c)
        upper = self.upper(c,np.column_stack((mu,mu)),movable)
        y = self.utility/c**2
        gradient = g/np.tile(y[:D],2)
        kkt = np.minimum(u-self.lb,gradient)
        check = max(absolute(kkt[:2*D if movable else D]),absolute(np.minimum(f,margin)),
                    absolute(np.minimum(u-self.lb,0.)),absolute(output-R),
                    absolute(total-f-self.contract-self.A@s),
                    0. if movable else absolute(b))
        require(upper+EPS>=lower and check<=TOL and upper-lower<=EPS, 'Primal, dual and marginal agreement')
        return dict(lower=lower,upper=upper,kkt=check,capacity=float(c.min()),
                    carry=int((s>TOL).sum()),zero_receipts=int((f<=TOL).sum()),
                    debt_floor=int((b+self.b0[:D]<=self.floor+TOL).sum()),
                    peak_to_qref=float(s.max()/self.qref)), (c,mu,f,total)

    def optimize(self,movable,seed=None):
        u = np.r_[np.maximum(self.total0[:D],0.),np.zeros(D)] if seed is None else seed.copy()
        steps = []
        n = 2*D if movable else D
        for i in range(P['maxiter']+1):
            c,mu,f,t,R,g,H = self.calculate(u,True)
            w = np.tile((self.utility/c**2)[:D],2)
            residual = np.minimum(u-self.lb,g/w)[:n]
            err = absolute(residual)
            steps.append(dict(step=i,err=err,gain=self.gain(c)))
            if err<P['internal']:
                break
            require(i<P['maxiter'],'Retain unsuccessful private optimization')
            active = np.arange(2*D)>=n
            active[:n] = (u[:n]-self.lb[:n] <= g[:n]/w[:n])
            dx = np.zeros(2*D)
            bound = np.flatnonzero(active[:n])
            dx[bound] = self.lb[bound]-u[bound]
            free = ~active
            if free.any():
                dx[free] = spsolve(H[free,:][:,free],-(g+H@dx)[free])
            for k in range(P['backtrack']+1):
                a = 2.**(-k)
                trial = np.maximum(self.lb,u+a*dx)
                if not movable:
                    trial[D:] = 0.
                val = self.calculate(trial,False)
                if val is not None and val>=steps[-1]['gain']-1.e-4*(g@(trial-u))-1.e-14:
                    u = trial
                    steps[-1]['step_size'] = a
                    break
            else:
                raise ValueError('No descent')
        body, levels = self.audit(u,movable)
        return u,levels,dict(**body,steps=steps)


def obligations(b):
    """What if each contract delivery requires an equal use with no loss relief?"""
    indices = [np.arange(8**j).repeat(8**(4-j))+(8**j-1)//7 for j in range(5)]
    received = b.contract[np.column_stack(indices)]
    used = b.use[np.column_stack(indices),1]
    end = b.contract_stock[np.column_stack(indices)]
    opening = np.column_stack((np.zeros(len(end)),end[:,:-1]))
    loss = (1.-b.a)*opening
    remaining = np.cumsum(received-used,axis=1)
    need = remaining-end
    compensated = np.cumsum(received-used-loss,axis=1)
    err = max(absolute(need-np.cumsum(loss,axis=1)),absolute(compensated-end),
              absolute(used+end-received-b.a*opening))
    require(err<=EPS and need.min()>=-EPS and remaining.min()>=-EPS,'No mixing of inherited lots')
    return dict(covered=int((need.max(1)<=TOL).sum()),paths=len(need),error=err,
                peak=float((need[:,-1]/received.sum(1)).max()),
                fifo_possible=int((used>=b.a*opening-EPS).all(1).sum()))


def compare(b):
    # Static rights bound: reallocate uses only. Preserve labor, stocks, purchases and bonds.
    total = b.use.sum(1)
    uplift = b.R*((.6*total/b.use[:,0])**.15*(.4*total/b.use[:,1])**.10-1.)
    # Same receipts and balances, but also optimize labor. A second comparison
    # lets spot receipts move node by node, with both debt and total stocks fixed.
    opt_labor = .4*b.K*total**.625-(b.R-.6*b.R)
    labor_only = b.gain(b.c0+opt_labor)
    nonleaf = b.gain(b.c0+np.r_[opt_labor[:D],np.zeros(N-D)])
    old_choice = np.r_[np.maximum(b.total0[:D],0.),np.zeros(D)]
    purchasing = b.calculate(old_choice,False)
    dedicated = b.upper(b.c0,b.mu0)
    static = b.gain(b.c0+uplift)
    same,ss,fixed = b.optimize(False)
    both,bb,full = b.optimize(True,same)
    require(-EPS<=static<=fixed['lower']+EPS and fixed['lower']<=full['lower']+EPS
            and dedicated<=EPS and np.min(uplift)>=-EPS,'Nested individual opportunities at fixed orders')
    even = np.r_[0,np.cumsum(NODES)]
    def split(v):
        return [int(np.sum(v[l:r]>TOL)) for l,r in zip(even[:4],even[1:5],strict=True)]
    require(purchasing is not None and static<=labor_only+EPS and nonleaf<=labor_only+EPS
            and labor_only<=purchasing+EPS and purchasing<=fixed['lower']+EPS,'Nested control sets')
    original = split(b.total0)
    arms = dict(original=original,fixed=split(same),movable=split(both))
    def profiles(v,sol):
        c,mu,f,t = sol
        # Full material and cash residuals recovered with original income and exogenous prices.
        s = b.current@v[:D]
        debt = b.b0+np.r_[v[D:],np.zeros(N-D)]
        n = .6*b.K*t**.625/b.w
        output = b.product*n**.6*(.60*t)**.15*(.40*t)**.10
        gain = (output-b.w*n-b.spot*f-.5*b.k*np.maximum(0.,f-b.flex)**2
                -b.p.storage_linear*s-.5*b.p.storage_quadratic*s**2-b.base)
        cash = b.c0+gain+np.r_[0.,(debt-b.b0)[:D].repeat(8)]-b.bond*(debt-b.b0)
        err = max(absolute(cash-c),absolute(s+t-np.r_[0.,s[:D].repeat(8)]*b.a-f-b.contract),
                  absolute(debt[D:]-b.b0[D:]),absolute(s[D:]),absolute(mu-.25*output/t))
        require(err<=EPS and debt.min()>=b.floor-TOL and f.min()>=0. and s.min()>=0.,
                'Independent feasibility, including those at zero debt or zero spot purchases')
        return np.column_stack((f,t,s,debt,c,mu)),err
    first,e0 = profiles(same,ss)
    second,e1 = profiles(both,bb)
    rows = dict(labor_only=labor_only,dynamic_nodes_only=nonleaf,spot_flexible=purchasing,
                dedicated_upper=dedicated,static_lower=static,fixed=fixed,movable=full,
                incidence=arms,cash=max(b.check,e0,e1),obligations=obligations(b),
                price_taking_gain_per_initial_consumption=full['lower']/float(b.c0[0]))
    return rows,np.column_stack((first,second))


def signed(lab,day,edition,public):
    core,_,_,key,info = RUN.inputs(lab,day,edition)
    loc = RUN.folder(lab,day)
    record = read(loc/'verify.json')
    run,policy = RUN.step.load(loc,info)
    require(record['input']==info and record['source']==RUN.canonical(fingerprints(trial.replay.FILES))
            and run['initial']==digest(loc/'initial.json') and run['achieved']==1.
            and policy[1]==record['policy']==public['status'][day]['policy']
            and record['numerical'] and record['financial'] and record['solve']==digest(loc/'solve.json'),
            'Signed, original, unrevised policy before changing individual opportunities')
    trial.check_signs(record,day)
    with RUN.margin.pre.legacy.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
        t = RUN.model.Dual(core)
        X,V = RUN.step.read_policy(*policy)
        require((X[0][0]==t.s).all() and max(absolute(a-b) for a,b in zip(t.state(V),X,strict=True))<=EPS,
                'Identical independent history')
        b = Buyer(t,X,V)
        row,point = compare(b)
    return RUN.plain(row),point


def signature():
    require(P['id']==998 and P['prior']==997 and P['pair']==0 and tuple(P['samples'])==RUN.DAYS
            and (P['maxiter'],P['backtrack'],P['internal'],P['identity'],P['tolerance'])==
            (32,16,1.e-12,EPS,TOL),'Registered opportunities, endpoints and stops')
    return RUN.canonical(fingerprints(FILES))


def perform(lab,edition):
    where = lab/'下游双库存_20261230'/'opportunity_v3'
    require(where.resolve()==where and not where.is_relative_to(ROOT) and edition in ('A','B'),
            'Private output only')
    where.mkdir(parents=True,exist_ok=True)
    code = signature()
    public = read(trial.PUBLIC)
    trial.verify(public)
    require(RUN.canonical([digest(RUN.folder(lab,d)/'verify.json') for d in RUN.DAYS])==public['private'],
            'All four signed input records')
    items = {}
    for d in RUN.DAYS:
        row,point = signed(lab,d,edition,public)
        local = where/f'{d}_{edition}.npy'
        if not local.exists():
            with local.open('xb') as fp:
                np.save(fp,point,allow_pickle=False)
        require(np.array_equal(np.load(local,allow_pickle=False),point),'Frozen record')
        row['policy'] = digest(local)
        items[d] = row
        print(edition,d,row['incidence'],row['fixed']['lower'],row['movable']['lower'],flush=True)
    out = where/f'{edition}.json'
    candidate = dict(id=998,code=code,cases=items)
    require(code==signature(),'Immutable comparison')
    if not out.exists():
        write_json(out,candidate)
    require(candidate==read(out),'Reproducible decision check')


def read_array(path,sha):
    require(digest(path)==sha,'Original buyer decision array')
    a = np.load(path,allow_pickle=False)
    require(a.shape==(N,12) and a.dtype==np.float64 and np.isfinite(a).all(),
            'Both choices at every history and leaf')
    require(not a[D:,2].any() and not a[D:,8].any() and np.array_equal(a[D:,3],a[D:,9]),
            'Fixed terminal asset and zero terminal inventory')
    return a


def summarize(lab):
    first,second = [read(lab/'下游双库存_20261230'/'opportunity_v3'/f'{e}.json') for e in 'AB']
    require(first==second,'Two input archives and full private arrays match')
    out = dict(id=998,code=first['code'],private=RUN.canonical(first),cases={})
    for d,r in first['cases'].items():
        for e in 'AB':
            read_array(lab/'下游双库存_20261230'/'opportunity_v3'/f'{d}_{e}.npy',r['policy'])
        for tag in ('fixed','movable'):
            r[tag]['iterations'] = len(r[tag].pop('steps'))-1
        out['cases'][d] = r
    return out


def verify(z):
    require(set(z)=={'id','code','private','cases'} and z['code']==signature() and z['id']==998 and tuple(z['cases'])==RUN.DAYS and
            len(bytes.fromhex(z['private']))==32,'Closed pilot and code')
    for d,r in z['cases'].items():
        scalars = ('labor_only','dynamic_nodes_only','spot_flexible','dedicated_upper',
                   'static_lower','cash','price_taking_gain_per_initial_consumption')
        require(set(r)==set(scalars)|{'fixed','movable','incidence','obligations','policy'}
                and all(type(r[k]) in (int,float) and np.isfinite(r[k]) for k in scalars)
                and set(r['incidence'])=={'fixed','original','movable'}
                and all(len(row)==4 and all(type(n) is int and 0<=n<=8**j for j,n in enumerate(row))
                        for row in r['incidence'].values()),'Aggregate fields only')
        x,y = r['fixed'],r['movable']
        require(-EPS<=r['dedicated_upper']<=EPS and 0<=r['cash']<=EPS and
                r['static_lower']<=r['labor_only']+EPS and r['labor_only']<=r['spot_flexible']+EPS
                and r['spot_flexible']<=x['lower']+EPS and
                -EPS<=r['static_lower']<=x['lower']+EPS and x['lower']<=y['lower']+EPS and
                len(bytes.fromhex(r['policy']))==32,'Primal and dual bounds')
        for k,a in (('fixed',x),('movable',y)):
            require(set(a)=={'lower','upper','kkt','capacity','carry','zero_receipts',
                              'debt_floor','peak_to_qref','iterations'} and
                    all(type(v) in (int,float) and np.isfinite(v) for v in a.values()) and
                    0<=a['zero_receipts']<=N and 0<=a['debt_floor']<=D and a['peak_to_qref']>=0.
                    and 0<=a['iterations']<=P['maxiter'] and abs(a['upper']-a['lower'])<=EPS and
                    0<=a['kkt']<=TOL and np.isfinite(a['capacity']) and a['capacity']>0.
                    and -EPS<=a['lower'] and np.isfinite(a['lower']) and 0<=a['carry']==sum(r['incidence'][k])<=D,
                    'Numerical gap closure at original tolerance')
        o = r['obligations']
        require(set(o)=={'covered','paths','error','peak','fifo_possible'} and
                all(type(v) in (int,float) and np.isfinite(v) for v in o.values()) and o['paths']==4096 and 0<=o['covered']<=4096 and 0<=o['fifo_possible']<=4096
                and 0<=o['error']<=EPS and o['peak']>=-EPS,'Loss and timing record')
    return True


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.edition:
        require(a.lab and not a.publish,'Separate computation and receipt')
        perform(a.lab,a.edition)
    else:
        summary = summarize(a.lab) if a.lab else read(PUBLIC)
        verify(summary)
        if a.publish:
            require(a.lab and not PUBLIC.exists(),'Only after two complete independent runs')
            write_json(PUBLIC,summary)
        require(summary==read(PUBLIC),'Unchanged pilot summary')
        print(summary['id'],summary['private'])
