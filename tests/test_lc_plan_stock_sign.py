"""238. Re-read the closed archive, test signed covariance and dual radius independently."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import plan_stock_sign as sp
from scripts.lc_evidence.record import close, read, require, rows


def lp(z,y):
    """Primal computation. Allow zero weights only at radius one."""
    n = len(y)
    constraint = z.T*y
    constraint /= np.linalg.norm(constraint,axis=1)[:,None]
    objective = np.r_[np.zeros(n),1.]
    ans = linprog(objective,A_eq=np.column_stack((constraint,np.zeros(2))),b_eq=np.zeros(2),
                  A_ub=np.column_stack((np.vstack([np.eye(n),-np.eye(n)]),-np.ones(2*n))),
                  b_ub=np.r_[np.ones(n),-np.ones(n)],bounds=(0.,None),method='highs')
    require(ans.success,'Primal residual constraints')
    np.testing.assert_allclose(constraint@ans.x[:-1],0.,atol=1.e-8)
    return float(ans.fun)


def direct(X,q,f,s,b):
    U = q-f+b*s
    x = X-X.mean(0)
    fit = x@np.linalg.lstsq(x,U,rcond=None)[0]
    std = np.std(q,ddof=1)
    n = np.std(fit,ddof=1)
    v = np.cov(np.column_stack([x,U]).T)
    return dict(discrepancy=float(n/std),radius=lp(x,U),coefficient=b,
                moments=v[2,:2]/np.sqrt(np.diag(v)[:2])/std,
                minimum_other=float(n/abs(b)/np.std(s,ddof=1)) if b else None)


class TestStockSign(unittest.TestCase):
    def test_dual(self):
        rng = np.random.default_rng(238)
        for n in [5,12,25]:
            z = rng.normal(size=(n,2))
            z -= z.mean(0)
            for y in (z[:,1],rng.normal(size=n),np.ones(n)):
                self.assertAlmostEqual(sp.weight_radius(z,y),lp(z,y),places=8)
            with self.assertRaises(ValueError):
                sp.weight_radius(np.tile(z[:,:1],(1,2)),np.ones(n))

    def test_fixed_units(self):
        p = [dict(month=float(k),tail=float(k*k),actual=2.*k,forecast=3.*k,
                  stock=1.*k,unit='tonnes') for k in range(1,8)]
        result = sp.tonnes_test(p,{'exact':1.})['exact']
        self.assertEqual(result['discrepancy'],0.)
        self.assertEqual(result['radius'],0.)
        for r in p:
            r['unit']='growth'
        with self.assertRaises(ValueError):
            sp.tonnes_test(p,{'plus':1.})

    def test_cross_term(self):
        rng = np.random.default_rng(173)
        a = rng.normal(size=(17,5))
        p = [dict(month=x,tail=z,actual=y,forecast=f,stock=s,unit='tonnes')
             for x,z,y,f,s in a]
        out = sp.tonnes_test(p,sp.CASES)
        for k,b in sp.CASES.items():
            ref = direct(a[:,:2],*a[:,2:].T,b)
            for field,v in ref.items():
                if v is not None:
                    np.testing.assert_allclose(out[k][field],v,rtol=0,atol=1.e-10)

    def test_archive(self):
        cert = sp.validate(read(sp.OUT))
        self.assertEqual(cert['results']['physical']['n'],11)
        self.assertEqual(cert['results']['steel']['n'],14)
        q = deepcopy(cert)
        q['results']['physical']['tonnes']['endpoint']['extended'][1]+=.05
        with self.assertRaises(ValueError):
            sp.validate(q)
        q = deepcopy(cert)
        q['results']['steel']['growth']['tail']['miss']+=.01
        with self.assertRaises(ValueError):
            sp.validate(q)


def local(prior,out,public=True):
    audit = sp.validate(read(out/'audit.json'))
    if public:
        require(read(sp.OUT)==audit,'Different published archive')
    expected_cost = sp.coefficients()
    for k in sp.CASES:
        close(audit['cost']['ratio'][k],expected_cost['ratio'][k],1.e-13)
    seed = rows(prior/'pairs.csv',read(sp.PE)['local_sha256']['pairs.csv'])
    data = {(r['case'],r['month']):r for r in seed}
    require(len(data)==len(seed)==282 and max(t for _,t in data)=='2025-08','Closed source')
    checked = rows(out/'checks.csv',audit['local_sha256']['checks.csv'])
    panel = {(r['source'],r['unit'],r['period']):r for r in checked}
    require(len(checked)==len(panel)==79,'Common support')
    physical = {}
    for src in ('smm','steel'):
        Q,S = 1.,1.
        for t in sp.PERIOD[src]:
            raw,z = data[src,t],data[src+'_tail',t]
            q,f,w,i = [float(raw[k]) for k in ('q','f','prior','current')]
            xt,end = float(z['prior']),float(z['current'])
            expected = {'growth':[q,f,i],'index':[Q*q,Q*f,S*i]}
            if src=='smm' and t in sp.TONNES:
                r = data['no_base',t]
                u,v,s = [float(r[k]) for k in ('q','f','current')]
                expected['tonnes']=[u,v,s]
                opening = s/i
                change = opening-opening/(1+xt)
                close(change,float(panel[src,'tonnes',t]['last_change']),1.e-8)
                physical[t] = [w,xt,u,v,s,change]
            for name,levels in expected.items():
                row = panel[src,name,t]
                vals = [float(row[k]) for k in ('month','tail','actual','forecast','stock','last_smm')]
                np.testing.assert_allclose(vals,[w,xt,*levels,end],atol=1.e-12,rtol=0)
            Q *= 1+q
            S *= 1+i
    for tag,dates in sp.PERIOD.items():
        src = 'smm' if tag=='physical' else tag.split('_')[0]
        units = ['tonnes'] if tag=='physical' else ['growth','index']
        for name in units:
            sub = [panel[src,name,t] for t in dates]
            obj = audit['results'][tag][name]
            def v(k):
                return np.array([float(r[k]) for r in sub])
            for signal in ('month','tail'):
                x,y,f,s = map(v,(signal,'actual','forecast','stock'))
                a = obj[signal]
                close(a['miss_corr'],np.corrcoef(x,y-f)[0,1])
                close(a['carry_corr'],np.corrcoef(x,s)[0,1])
                for var,key in [(y,'actual'),(f,'forecast'),(y-f,'miss')]:
                    close(a[key],np.cov(x,var)[0,1]/np.std(x,ddof=1)/np.std(y,ddof=1))
                if name!='index':
                    for mode,cuts in independent_cuts(dates):
                        miss,stock = np.array([[np.corrcoef(x[j],z[j])[0,1] for z in (y-f,s)]
                                              for j in cuts]).T
                        ref = obj['deletions'][mode][signal]
                        np.testing.assert_allclose(ref['miss'],[min(miss),max(miss)],atol=1.e-10)
                        np.testing.assert_allclose(ref['stock'],[min(stock),max(stock)],atol=1.e-10)
                        require(ref['positive']==sum(miss*stock < -sp.GUARD),'Wrong sign count')
    ph = audit['results']['physical']['tonnes']
    D = np.array(list(physical.values()))
    total = 0
    for key,r in audit['cost']['ratio'].items():
        for k,v in direct(D[:,:2],*D[:,2:5].T,r).items():
            if v is not None:
                np.testing.assert_allclose(ph['joint'][key][k],v,rtol=0,atol=1.e-9)
        for mode,cuts in independent_cuts(list(physical)):
            data = [direct(D[j,:2],*D[j,2:5].T,r) for j in cuts]
            total += len(data)
            for k,band in ph['stress'][mode][key].items():
                series = [t[k] for t in data]
                np.testing.assert_allclose(band,[min(series),max(series)],rtol=0,atol=1.e-9)
    ext = ph['endpoint']
    b = audit['cost']['ratio']['shared']
    x,z,q,f,s,w = D.T
    close(ext['extended_corr'],np.corrcoef(z,s+w)[0,1])
    close(np.cov(z,s+ext['stock_zero']*w)[0,1],0,1.e-9)
    close(np.cov(z,q-f+b*(s+ext['shared_zero']*w))[0,1],0,1.e-9)
    full = direct(D[:,:2],q,f,s+w,b)
    np.testing.assert_allclose(full['moments'],ext['extended'],atol=1.e-12)
    grid = np.linspace(0.,1.,10001)
    V = D[:,:2]-D[:,:2].mean(0)
    U = (q-f+b*s)[:,None]+b*w[:,None]*grid
    gap = np.std(V@np.linalg.lstsq(V,U,rcond=None)[0],axis=0)/np.std(q)
    close(min(gap),ext['lower_discrepancy'],1.e-7)
    print('Rechecked archive, all date exclusions and',total+len(sp.CASES),'primal linear programs')


def independent_cuts(dates):
    periods = np.array(dates,dtype='datetime64[M]').astype(int)
    yield 'pair',[periods!=t for t in periods]
    for label,n in [('month',1),('quarter',3)]:
        yield label,[(periods<t)|(periods>t+n+1) for t in range(periods[0]-2,periods[-1]-n+2)]


if __name__=='__main__':
    if '--local' in sys.argv:
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
