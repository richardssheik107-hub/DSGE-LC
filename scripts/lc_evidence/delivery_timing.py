"""Does extra early delivery risk resolve the price and inventory discrepancy?"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from model.dsge.linear_re import complex_jacobian, solve_linear
from . import operating_jets as oj, market_comparison_chart as chart, stock_comovement as sc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_delivery_timing_20261222.json'
FILES = list(dict.fromkeys([*oj.FILES,*sc.FILES,sc.OUT,oj.sr.OUT,chart.band.OUT,
                              Path(chart.__file__),Path(__file__).resolve()]))
SOURCES = {'independent':(4,1.),'demand':(0,1.),'demand_reverse':(0,-1.),
           'input':(1,1.),'input_reverse':(1,-1.)}
FLOORS = ['free','rush','late_space','independent_output','flexible','fee',
          'intensity_room','line_room','starts','collateral','worker','producer','buyer','fund',
          'debt0','debt1','debt2','due','next_due','plan','commitment','prepaid']
PLAN = dict(parent=oj.CASE,signs=32,months=69,innovations=[.0025,.005,.01,.025,.04],
            persistence=[0.,.5,.8],directions=list(SOURCES),floors=FLOORS,
            note='O114 fixed anchor. Change the early share of non-prebuilt deliveries only. '
            'All signed corners. Expected centered changes, no path or coefficient selection. '
            'Compare price-output and lag on 27 dates and price-stock on 16 dates. '
            'Check unrestricted linear support separately. No fitted parameters.')


def grid():
    yield dict(source='independent',size=0.,rho=0.)
    for source,size,rho in product(PLAN['directions'],PLAN['innovations'],PLAN['persistence']):
        yield dict(source=source,size=size,rho=rho)


class Timing(oj.sr.Starts):
    def __init__(self,source,size,rho):
        super().__init__(dict(oj.CASE))
        require(self.ns==21 and self.interior and self.share==.25 and 0<=rho<1
                and 0<=size<.25*(1-rho),'Domain of early share')
        self.ns += 1
        self.nbasis += 1
        self.center = np.r_[self.center,0.]
        self.scale = np.r_[self.scale,.01]
        self.signs = np.array(list(product([-1.,1.],repeat=5)))
        self.eps = self.signs[:,:4]
        self.prob = np.full(32,1/32)
        self.branch_count = 32
        self.B = np.zeros((22,5))
        self.B[:4,:4] = np.diag(self.p.shock_scales/self.scale[:4])
        self.rho = rho
        i,sign = SOURCES[source]
        self.B[-1,i] = size*sign/self.scale[-1]

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        E = z['earmarked']+z['client']
        d = self.share+x[:,21]
        gap = d*(z['delivered']-E)-self.loss*x[:,18]
        hurry = np.where(gap.real>0,gap,0.)
        U = self.u*hurry
        cost = .5*self.u*(hurry**2-z['hurry']**2)
        bill = (self.share*z['U']-d*U)*E
        z['extra'] += cost
        z['next_bonds'][:,1] += (bill-cost)/z['bond_price']
        z['next_bonds'][:,2] -= bill/z['bond_price']
        z['next_bonds'][:,3] = -z['next_bonds'][:,:3].sum(axis=1)
        z['raw_bond_sum'] -= cost/z['bond_price']
        z.update(hurry=hurry,U=U,early=d)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        v = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        diff = (self.share-a['early'])*a['U']
        prob = self.prob if probabilities is None else probabilities
        w = prob*self.p.beta*(f['consumption'][:,:,1]/a['consumption'][:,None,1])**-self.p.gamma[1]
        future = self.loss*np.sum(w*(f['early']-self.share)*f['U'],axis=1)
        unit = self.pref if scaled else 1.
        v[:,3] += diff/(self.c0.spot if scaled else 1.)
        v[:,19] += (diff+future)/unit
        v[:,20] += self.e/self.loss*diff/unit
        return v.ravel()

    def successors(self,x,z):
        nxt = super().successors(x,z)
        nxt[:,:,21] = self.rho*x[:,21,None]+self.scale[-1]*(self.signs@self.B[-1])
        return nxt


def solve(m):
    def at(h):
        s = solve_linear(m,h)
        r,var = oj.sr.lead.leading(m,dict(H=s['policy'],B=m.B))
        return r,var,s
    ans = root(lambda h:at(h)[0],[-.1,.05],tol=1e-9)
    r,var,s = at(ans.x)
    eig = s['closed_eigenvalues']
    test = dict(success=bool(ans.success),hedge=float(max(abs(r))),variance=var,
                radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2e-7)),
                gap=s['linear_equation_max_residual'],hold=s['holdings'].tolist())
    return s,test


def rules(m,s):
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    def evaluate(dx):
        x = center+dx*m.scale
        y = m.positive_anchor*np.exp(dx@s['policy'].T)
        h = np.broadcast_to(s['holdings'],(len(dx),3))
        return x,m.recover(x,y,h)
    def obs(v):
        x,a = evaluate(v[None])
        fresh = (1-m.e)*a['due']
        late = (1-a['early'])*(a['ds']+fresh)-m.tau*fresh
        margin = a['bond_price']*a['next_bonds'][:,3]-a['collateral']*a['spot']*abs(a['h'][:,2])
        return np.concatenate([np.log(a[k]) for k in ['spot','q','physical','capacity','forward',
                               'inv','c','active']]+[a['inv'],a['hurry'],late,
                               a['q']-a['earmarked']-a['toll'],a['ds'],a['fee']-a['early']*a['U'],
                               a['active']-a['q'],a['capacity']-a['active'],a['j'],margin,
                               a['consumption'][0],a['next_bonds'][0,:3]-m.p.debt_floors,
                               a['due'],a['due_next'],a['planned'],a['c'],a['spot']-a['early']*a['U']])
    def raw(step):
        v = step*m.signs@m.B.T
        x,a = evaluate(v)
        nxt = m.successors(x,a)
        mean = np.einsum('k,bkj->bj',m.prob,nxt)
        move = (mean-center)/m.scale
        require(np.max(abs((nxt-mean[:,None,:])/m.scale-m.signs@m.B.T))<1e-10,'Transition')
        _,f = evaluate((move[:,None,:]+v).reshape(-1,m.ns))
        f = {k:z.reshape(32,32,*z.shape[1:]) for k,z in f.items()}
        r = m.conditions(x,a,f,False).reshape(32,m.nu)
        sdf = m.p.beta*(f['consumption']/a['consumption'][:,None,:])**-np.array(m.p.gamma)
        payoff = f['spot']-a['forward'][:,None]
        r[:,10:13] = np.mean(sdf[:,:,1:]*payoff[:,:,None],axis=1)
        return r
    return obs,raw


def pulses(m,s):
    obs,raw = rules(m,s)
    J = complex_jacobian(obs,np.zeros(m.ns))
    steady = obs(np.zeros(m.ns))
    load = []
    b = m.B
    for _ in range(PLAN['months']):
        load.append(J@b)
        b = s['transition']@b
    a = np.array(load)
    lo = steady[8:]-abs(a[:,8:]).sum(axis=(0,2))
    test = dict(slope=float(abs(raw(.001)-raw(-.001)).max()/.002),
                steady=float(abs(raw(0.)).max()),finite_step=float(abs(raw(1.)).max()),
                price=float(abs(a[:-1,4]-a[1:,0]).max()))
    return a,dict(zip(FLOORS,lo.tolist(),strict=True)),test


def changes(load,start,end,lag=0):
    # Each (innovation month, sign coordinate) is orthogonal in expectation.
    k = np.arange(start,end)[:,None]-lag-np.arange(len(load))
    def expose(j):
        return np.where((j>=0)[:,:,None,None],load[j,:,:],0.)
    v = expose(k)-expose(k-1)
    return (v-v.mean(0)).transpose(2,0,1,3).reshape(v.shape[2],-1)/np.sqrt(len(k)-1)


def score(p,q,third,key):
    a,b,c = map(np.linalg.norm,(p,q,third))
    return dict(sd_p=float(a),sd_q=float(b),pq=float((p@q)/(a*b)),
                **{key:float((third@(q if key=='lag' else p))/(c*(b if key=='lag' else a))),
                   'ratio':float((a if key=='lag' else c)/b)})


def summary(a):
    p,q = changes(a[:,:2],37,64)
    lag = changes(a[:,:1],37,64,1)[0]
    p1,q1,stock = changes(a[:,:3],53,69)
    return dict(route=score(p,q,lag,'lag'),stock=score(p1,q1,stock,'ps'),
                qs=float((q1@stock)/(np.linalg.norm(q1)*np.linalg.norm(stock))),
                autocorr=float((p@lag)/(np.linalg.norm(p)*np.linalg.norm(lag))))


def targets(base,e):
    la = chart.band.scales.ray.w.la
    dates,(p,q),_,_ = chart.market(base,e)
    lag = la.inputs(base,e/'产能口径/正式核验')[-1]
    require(dates==months('2023-02','2025-04') and np.allclose(lag[1:],p[:-1]),'Date')
    def center(x):
        return (x-x.mean())/np.sqrt(len(x)-1)
    route = score(*map(center,(p,q,lag)),'lag')
    result = sc.validate(read(sc.OUT))['results']
    month = {r['month']:r for r in la.o.routes.setup.po.sp.sc.panel(base)}
    stocks = {}
    for k,dates,q,_,s in sc.stock.surveys.panels(base,e/'库存口径/正式'):
        if k=='renamed':
            continue
        name = k.replace('weekly','common')
        require(list(dates[-17:])==months('2024-05','2025-09'),'Inventory dates')
        price = [float(month[t]['monthly_spot'])/float(month[t]['cpi']) for t in dates[-17:]]
        r = score(*map(center,np.diff(np.log([price,q[-17:],s[-17:]]))),'ps')
        for metric in ['pq','ps','ratio']:
            close(r[metric],result[name]['observed'][0]['sd_ratio' if metric=='ratio' else metric])
        r['qs'] = result[name]['observed'][0]['qs']
        stocks[name] = r
    return dict(route=route,stocks=stocks,autocorr=float(np.corrcoef(p,lag)[0,1]))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [z['case'] for z in v['records']]==list(grid()),'Design')
    require(v['parent_error']<1e-10 and len(v['data']['stocks'])==3,'Source')
    for r in v['records']:
        t = r['test']
        require(t['neutral']==3 and t['radius']<1.00002 and t['variance']>0 and
                t['hedge']<1e-7 and max(t[k] for k in ['gap','price','slope','steady'])<1e-8,
                'Local pricing and linear equations')
        close(sum(t['hold']),0.)
        require(list(r['minimum'])==FLOORS and r['eligible']==(min(r['minimum'].values())>0),
                'Support')
        require(len(r['hash'])==64 and t['finite_step']>=0,'Impulse')
        for k in ('route','stock'):
            z = r[k]
            require(max(abs(z['pq']),abs(z['lag' if k=='route' else 'ps']))<=1.
                    and min(z['ratio'],z['sd_p'],z['sd_q'])>0,'Moments')
        close(r['route']['ratio'],r['route']['sd_p']/r['route']['sd_q'])
    return v


def run(base,e,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),data=targets(base,e),records=[])
    old = e/'建设安排/load114.npy'
    require(digest(old)==read(oj.sr.OUT)['cases'][114]['pulse'],'O114')
    write_json(out/'design.json',v)
    table = []
    for i,case in enumerate(grid()):
        m = Timing(**case)
        s,t = solve(m)
        a,lo,test = pulses(m,s)
        if i==0:
            err = a[:,[0,1,2,3,8,6],:4]-np.load(old)[:,[0,1,7,15,8,2]]
            v['parent_error'] = float(max(abs(err).max(),abs(a[:,:,4]).max()))
            require(v['parent_error']<1.e-10,'Parent impulse')
        path = out/f'load{i:02d}.npy'
        np.save(path,a,allow_pickle=False)
        z = dict(case=case,test={**t,**test},eligible=min(lo.values())>0,minimum=lo,
                 hash=digest(path),**summary(a))
        v['records'].append(z)
        table.append(dict(index=i,**case,eligible=z['eligible'],free=lo['free'],**z['route'],
                          stock_ps=z['stock']['ps'],stock_ratio=z['stock']['ratio']))
        if i%10==0:
            print(i,table[-1],flush=True)
    return finish(out,validate(v),{'screen.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    audit = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,audit)
