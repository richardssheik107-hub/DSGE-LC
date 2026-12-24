"""Independent shipment, budget, local pricing and matched-window checks for call-off rights."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import least_squares

from scripts.lc_evidence import call_off_screen as sc
from scripts.lc_evidence.record import digest, read, require


def decision(m,sol,x):
    """Map normalized states straight through the candidate log-control matrix."""
    dx=(x-m.center)/m.scale
    controls=m.positive_anchor*np.exp(dx@sol['policy'].T)
    return m.recover(x,controls,np.tile(sol['holdings'],(len(dx),1)))


def first_nodes(m,sol):
    x=np.tile(m.center,(16,1))
    x[:,:4]+=m.eps*m.p.shock_scales
    z=decision(m,sol,x)
    y=m.successors(x,z)
    f=decision(m,sol,y.reshape(-1,28))
    return x,z,y,f


def derivatives(m,sol):
    """Finite differences of the unscaled system at zero risk in all 28 directions."""
    def errors(v):
        x=m.center+v*m.scale
        z=decision(m,sol,x)
        y=m.successors(x,z).mean(1)
        f={k:a[:,None] for k,a in decision(m,sol,y).items()}
        eq=m.conditions(x,z,f,False,np.ones(1)).reshape(-1,27)
        return eq,(y-m.center)/m.scale
    h=1.e-4
    e1,s1=errors(h*np.eye(28))
    e2,s2=errors(-h*np.eye(28))
    jac=max(abs((e1-e2)/(2*h)).ravel())
    shift=abs((s1-s2).T/(2*h)-sol['transition']).max()
    require(jac<1.e-8 and shift<1.e-7,'Local FOC or transition derivative')
    return float(jac),float(shift)


def date_choice(m,z,f,raw,labels):
    """Perturb actual pickups by -d today, +d tomorrow. Hold prices, other inputs and SDF fixed."""
    target=raw[:,labels.index('date_optimum')]
    np.testing.assert_allclose(target,raw[:,labels.index('raw_26')],atol=1.e-12,rtol=0.)
    if not m.kappa:
        np.testing.assert_allclose(z['reschedule'],0.,atol=1.e-12,rtol=0.)
        return 0.,None
    step=1.e-5
    require(min(z['first_left'].min(),z['last_left'].min(),f['unmade'].min())>step,
            'Interior right required')
    p=m.p
    w=m.prob*p.beta*(f['consumption'][:,2].reshape(16,16)/z['consumption'][:,2:3])**(-p.gamma[2])

    def margin(row,delta):
        units=row['due']+delta
        output=p.ab*p.fixed_factor**p.phi*row['nd']**p.labor_share*row['ds']**p.alpha_s*units**p.alpha_c
        return row['pb']*output-(row['spot']+m.tau*row['charge'])*units

    def payoff(d):
        fee=.5*m.P/(m.C*m.kappa)*(z['reschedule']+d)**2
        return margin(z,-d)-fee+(w*margin(f,d).reshape(16,16)).sum(1)
    plus,center,minus=(payoff(t) for t in (step,0.,-step))
    error=abs((plus-minus)/(2*step)+target).max()
    second=((plus-2*center+minus)/step**2).max()
    require(error<1.e-8 and second<0.,'Timing marginal value or fixed-input curvature')
    return float(error),float(second)


def public(report):
    sc.validate(report)
    for r in report['cases']:
        require(r['first_min']>0 and min(r['bounds'])>0 and r['variance']>0 and
                r['margin']>0 and r['first_failures']==16,'Published first-order limits')
        for q in r['samples']:
            lo,med,hi=np.array([q[k] for k in ('minimum','median','maximum')])
            require(np.isfinite([lo,med,hi]).all() and (lo<=med).all() and (med<=hi).all() and
                    min(q['inside'])>=0 and max(q['inside'])<=q['n'] and min(q['floor'])>0 and
                    q['nonpositive']==0 and 0<=q['all_metrics']<=q['all_corr']<=min(q['inside'][:7]),
                    'Published support, medians or coverage')
    return report


class TestCallOffScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=public(read(sc.OUT))
        cls.m,cls.sol,cls.q=sc.c.solve(4,1.)
        cls.nodes=first_nodes(cls.m,cls.sol)

    def test_fresh_solution_and_timing(self):
        m=self.m
        row=next(c for c in self.report['cases'] if (c['s'],c['kappa'])==(4,1.))
        np.testing.assert_allclose(self.sol['holdings'],row['holdings'],rtol=0.,atol=1.e-8)
        self.assertAlmostEqual(self.q['planned_fraction'],row['planned_fraction'],places=10)
        self.assertLess(self.q['planned_fraction'],0.)
        derivatives(m,self.sol)
        x,z,y,f=self.nodes
        raw,keys,slack=sc.au.evaluate(m,x,z,y,f)
        date_choice(m,z,f,raw,keys)
        np.testing.assert_allclose(abs(raw).max(1),row['first_peaks'],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(slack,row['first_slacks'],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(z['due']+f['due'].reshape(16,16).T,
                                   x[:,19]+x[:,27]+y[:,:,19].T-f['reschedule'].reshape(16,16).T,
                                   atol=1.e-13,rtol=0.)

    def test_inactive_right(self):
        m=self.m
        x,z,y,f=self.nodes
        locked,keys,_=sc.au.evaluate(m,x,z,y,f,active=False)
        target=m.P/m.C*z['reschedule']
        for key in ('date_optimum','raw_26'):
            np.testing.assert_allclose(locked[:,keys.index(key)],target,atol=1.e-13,rtol=0.)
        self.assertGreater(max(abs(target)),1.e-6)
        v=np.tile(m.positive_anchor,(16,1))
        v[:,-1]=1.
        fixed=m.recover(x,v,np.tile(self.sol['holdings'],(16,1)))
        nxt=m.successors(x,fixed)
        child=m.recover(nxt.reshape(-1,28),np.repeat(v,16,axis=0),np.repeat(fixed['h'],16,axis=0))
        check,_,_=sc.au.evaluate(m,x,fixed,nxt,child,active=False)
        np.testing.assert_array_equal(nxt[:,:,27],0.)
        np.testing.assert_allclose(check[:,keys.index('raw_26')],0.,rtol=0.,atol=1.e-14)

    def test_bad_books_and_risk_positions(self):
        for block,name,column,flag in [(2,None,0,'state_law'),(2,None,27,'reverse'),
                                       (1,'h',2,'positions'),(3,'h',2,'positions_next'),
                                       (1,'promised',None,'promised'),(1,'n0',None,'labor'),
                                       (1,'fee_move',None,'expense'),(1,'outstanding',None,'book'),
                                       (3,'unmade',None,'next_unmade')]:
            with self.subTest(name=flag):
                nodes=deepcopy(self.nodes)
                arr=nodes[block] if name is None else nodes[block][name]
                if column is None:
                    arr[0]+=1.e-4
                else:
                    arr[...,column]+=1.e-4
                raw,labels,_=sc.au.evaluate(self.m,*nodes)
                self.assertGreater(abs(raw[:,labels.index(flag)]).max(),9.e-5)

    def test_provenance_and_summary(self):
        for key,value in [('hedge_ok',False),('first_failures',0),('nested',1.),('first_min',-1.)]:
            bad=deepcopy(self.report)
            bad['cases'][0][key]=value
            with self.assertRaises(ValueError):
                public(bad)
        for key,value in [('n',79),('joint',81),('nonpositive',1),('median',[100.]*11)]:
            bad=deepcopy(self.report)
            bad['cases'][0]['samples'][0][key]=value
            with self.assertRaises(ValueError):
                public(bad)
        bad=deepcopy(self.report)
        bad['sha256_lf'].popitem()
        with self.assertRaises(ValueError):
            public(bad)


def series(m,sol,dev):
    """Direct derivatives of quantities in state space, independent of saved slopes."""
    def observe(step):
        z=decision(m,sol,m.center+step*dev*m.scale)
        return np.column_stack([np.log(z['spot']),np.log(z['q']),
                                np.log(z['inv']+.5*(z['earmarked']+z['client'])),
                                np.log(z['forward']),np.log(z['planned']),z['reschedule']/m.C,
                                z['first_left'],z['last_left'],z['inv'],z['hurry'],z['unmade']])
    h=.001
    # Richardson cancellation controls curvature in the two raw-reserve directions.
    return (8*(observe(h)-observe(-h))-observe(2*h)+observe(-2*h))/(12*h)


def window(panel):
    p,q,i,f,plan=panel[:,:5].T
    values=np.column_stack([np.diff(p),np.diff(q),np.diff(i),(f-p)[1:]])
    controls=np.column_stack([np.ones(15),values[:,:2]])
    res=values[:,2:]-controls@np.linalg.lstsq(controls,values[:,2:],rcond=None)[0]
    past=values[:-1,2]
    out=values[1:,1]
    shock=q[2:]-plan[1:-1]
    planned=plan[1:-1]-q[1:-1]
    unit=past.std(ddof=1)*out.std(ddof=1)
    parts=np.cov([past,planned,shock])[0,1:]/unit
    return np.r_[np.corrcoef(values.T)[np.triu_indices(4,1)],np.corrcoef(res.T)[0,1],
                 values.std(0,ddof=1),np.corrcoef(past,out)[0,1],parts]


def check_sample(v,vals,saved,info):
    w=np.array([window(path[t:t+16]) for t in [20,36,60,76,92] for path in vals])
    np.testing.assert_allclose(w,saved,atol=2.e-10,rtol=0.)
    np.testing.assert_allclose(w[:,12:].sum(1),w[:,11],atol=1.e-11,rtol=0.)
    for name,a in [('median',np.median(w[:,:11],axis=0)),('maximum',w[:,:11].max(0)),
                   ('minimum',w[:,:11].min(0)),('floor',vals[:,:,6:].min((0,1))),
                   ('lag_qi',np.median(w[:,11])),('lag_parts_mean',w[:,12:].mean(0)),
                   ('sd_move',vals[:,:,5].std()),('move_range',[vals[:,:,5].min(),vals[:,:,5].max()])]:
        np.testing.assert_allclose(a,info[name],atol=2.e-10,rtol=0.)
    low,high=np.asarray(v['range']['full'])
    lag=np.asarray(v['range']['lag'])[:,3]
    ok=(w[:,:11]>=low)&(w[:,:11]<=high)
    joint=ok[:,:7].all(1)&(w[:,11]>=lag[0])&(w[:,11]<=lag[1])
    require(np.array_equal(ok.sum(0),info['inside']) and ok[:,:7].all(1).sum()==info['all_corr']
            and ok.all(1).sum()==info['all_metrics'] and joint.sum()==info['joint'],'Window counts')


def replay(root,v,r):
    filename=root/r['file']
    require(digest(filename)==r['sha256'],'NPZ hash')
    with np.load(filename,allow_pickle=False) as archive:
        d=dict(archive)
    m=sc.c.CallOff(r['s'],r['kappa'])
    # Recompute the anchor with real differences instead of the solver's
    # complex derivative. Take no active-policy coefficients from this fit.
    trial=least_squares(lambda du:sc.c.station(m,du)[-1],np.zeros(25),jac='3-point',
                        ftol=1.e-13,xtol=1.e-13,gtol=1.e-13)
    x,y,_,err=sc.c.station(m,trial.x)
    require(trial.success and max(abs(err))<1.e-10,'Independent recentering')
    m.center,m.positive_anchor=x,y
    m.center[m.hslice]=r['holdings'][:2]
    sol=dict(transition=d['transition'],policy=d['policy'],holdings=np.asarray(r['holdings']))
    require(sol['transition'].shape==(28,28) and sol['policy'].shape==(25,28),'Full matrices')
    jac,trans=derivatives(m,sol)
    x,z,y,f=first_nodes(m,sol)
    raw,keys,slack=sc.au.evaluate(m,x,z,y,f)
    np.testing.assert_array_equal(keys,d['labels'])
    for val,ref in [(x,d['state']),(y,d['next_state']),(raw,d['raw']),(slack,d['slack']),
                    (abs(raw).max(1),r['first_peaks']),(slack,r['first_slacks'])]:
        np.testing.assert_allclose(val,ref,atol=1.e-10,rtol=0.)
    fee,curvature=date_choice(m,z,f,raw,keys)
    # Direct check of the normalized-SDF covariance equality for I,D,F.
    slopes=sol['policy'][:,:4]*np.array(m.p.shock_scales)/m.scale[:4]
    price=slopes[4]*m.positive_anchor[4]
    cov=(-np.array(m.p.gamma)[:,None]*slopes[7:11])@price
    require(abs(cov[2:]-cov[1]).max()<1.e-11 and abs(price@price-r['variance'])<1.e-13,
            'Risk pricing at new anchor')
    k=decision(m,sol,m.center[None])
    base=[np.log(k['spot'][0]),np.log(k['q'][0]),np.log((k['inv'][0]+k['physical'][0])*.5),
          np.log(k['forward'][0]),np.log(k['planned'][0]),k['reschedule'][0]/m.C,
          k['first_left'][0],k['last_left'][0],k['inv'][0],k['hurry'][0],k['unmade'][0]]
    np.testing.assert_allclose(base,d['base'],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(series(m,sol,np.eye(28)),d['slope'],atol=1.e-8,rtol=0.)
    state=np.eye(28,4)*np.array(m.p.shock_scales)/m.scale[:4]
    for value in d['irf']:
        np.testing.assert_allclose(state.T@d['slope'],value,atol=1.e-12,rtol=0.)
        state=sol['transition']@state
    np.testing.assert_allclose((d['base']-np.abs(d['irf']).sum((0,1)))[6:],r['bounds'],
                               atol=1.e-12,rtol=0.)
    support=np.inf
    peak=0.
    for index,(n,seed) in enumerate(((16,202612241648),(64,202612241719))):
        seq=np.random.default_rng(seed).integers(16,size=(n,119))
        tape=np.column_stack([np.arange(n)%16,seq])
        np.testing.assert_array_equal(tape,d[f'tape{index}'])
        levels=d[f'values{index}']
        require(levels.shape==(n,120,11),'Full sample')
        path=np.zeros((n,121,28))
        for j,col in enumerate(tape.T):
            path[:,j+1]=path[:,j]@sol['transition'].T
            path[:,j+1,:4]+=m.eps[col]*np.array(m.p.shock_scales)/m.scale[:4]
        dev=path[:,1:].reshape(-1,28)
        diff=abs(d['base']+series(m,sol,dev)-levels.reshape(-1,11)).max()
        peak=max(peak,diff)
        x=m.center+dev*m.scale
        current=decision(m,sol,x)
        _,floor,_,_=sc.au.detail(m,x,current)
        support=min(support,float(floor.min()))
        check_sample(v,levels,d[f'windows{index}'],r['samples'][index])
    require(support>0 and peak<1.e-8,'Static feasibility or policy image')
    return jac,trans,fee,curvature,support,peak


def local(root):
    v=public(read(sc.OUT))
    require(v==read(root/'audit.json'),'Local and published records differ')
    cases=[replay(root,v,r) for r in v['cases']]
    jac,trans,fee,curvature,support,peak=zip(*cases,strict=True)
    neg=[a for a in curvature if a is not None]
    require(len(cases)==15 and len(neg)==12,'Five timing rights and three adjustment costs')
    print('15 policies, 240 first nodes, 3840 children, 144000 states and 6000 windows')
    print('max FOC derivative',max(jac),'transition',max(trans),'series',max(peak))
    print('max date derivative error',max(fee),'max curvature',max(neg),'min slack',min(support))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
