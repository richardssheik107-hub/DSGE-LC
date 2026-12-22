"""Run portable formula checks or independently replay the two local audit tables."""
import copy
import itertools
import math
import statistics as stat
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.lc_evidence import contract_target as c
from scripts.lc_evidence.record import read,require,rows


def replay_private(folder):
    """Rebuild each terminal as a rational and audit correlations without NumPy."""
    folder = Path(folder)
    z = read(folder/'audit.json')
    def saved(k):
        return rows(folder/k,z['local_sha256'][k])
    contracts = saved('contracts.csv')
    days = saved('delivery_days.csv')
    require(len(days)==200 and len(contracts)==20 and len(set(r['contract'] for r in contracts))==20,
            'Sample')
    errors = []
    def check(x,y):
        require(math.isclose(x,y,rel_tol=1.e-11,abs_tol=1.e-8),'Recalculation')
        errors.append(abs(x-y))
    for rec in contracts:
        d = [q for q in days if rec['contract']==q['contract']]
        require(len(d)==10 and len({q['date'] for q in d})==10 and
                rec['start']<rec['update']<min(q['date'] for q in d)
                and max(q['date'] for q in d)==rec['expiry']<rec['delivery'],'Date support')
        def total(name):
            return sum(Fraction(q[name]) for q in d)
        v = total('volume')
        require(v==total('volume_bars') and total('turnover')==total('turnover_bars'),'Bars vs tape')
        avg = total('turnover')/v
        tick = 50 if rec['contract']<='LC2412' else 20
        floor = (avg//tick)*tick
        check(float(rec['vwap']),float(avg))
        check(float(rec['grid']),floor)
        for r in d:
            check(float(r['volume']),float(r['volume_bars']))
            check(float(r['turnover']),float(r['turnover_bars']))
            if Fraction(r['volume'])>0:
                check(float(r['day_vwap']),float(Fraction(r['turnover'])/Fraction(r['volume'])))
            else:
                require(r['day_vwap']==r['close']==r['raw']=='' and Fraction(r['turnover'])==0,'No trade')
        if rec['raw_end']:
            check(float(rec['raw_end']),floor)
            check(float(rec['raw_end']),float(d[-1]['raw']))
            check(float(rec['vwap_with_end']),float(avg))
        else:
            require(rec['last_close']==rec['vwap_with_end']==d[-1]['raw']=='','Missing final trade')
        w = sum(Fraction(q['spot'])*Fraction(q['volume']) for q in d)/v
        check(float(rec['weighted_spot']),float(w))
        check(float(rec['expiry_spot']),float(d[-1]['spot']))
    for key,group in z['results'].items():
        data = [r for r in contracts if r[key]]
        def col(name):
            return [float(q[name]) for q in data]
        y = col(key)
        def rho(a,b,expected):
            leave = [stat.correlation(a[:i]+a[i+1:],b[:i]+b[i+1:]) for i in range(len(a))]
            for x,v in zip((stat.correlation(a,b),min(leave),max(leave)),expected,strict=True):
                check(x,v)
        def growth(a,b):
            return [math.log(x)-math.log(y) for x,y in zip(a,b,strict=True)]
        def cost(p):
            return [abs(x-v) for x,v in zip(p,y,strict=True)]
        def gain(b,a,target):
            diff = [x-y for x,y in zip(cost(b),cost(a),strict=True)]
            leave = [stat.mean(diff[:i]+diff[i+1:]) for i in range(len(diff))]
            check(target['gain'],stat.mean(diff))
            check(target['low'],min(leave))
            check(target['high'],max(leave))
            check(target['wins'],sum(v>1.e-12 for v in diff))
        for price,metrics in group.items():
            check(metrics['n'],len(y))
            for j,clock in [('10','before'),('15','after')]:
                x = metrics[clock]
                p = col('spot'+j)
                f = col(price+j)
                b = growth(f,p)
                rho(b,growth(y,p),x['premium'])
                actual = [math.log(a*r/u/s) for a,r,u,s in
                          zip(y,col('before_cpi'),col('end_cpi'),p,strict=True)]
                rho(b,actual,x['real'])
                check(stat.mean(cost(p)),x['spot'])
                check(stat.mean(cost(f)),x['future'])
                check(math.sqrt(stat.mean(t*t for t in cost(f))),x['rmse'])
                check(sum((u-v)*(t-v)>0 for t,u,v in zip(y,f,p,strict=True)),x['direction'])
                gain(p,f,x['gain'])
            f,u = col(price+'10'),col(price+'15')
            gain(f,u,metrics['updates'])
            gain(col('spot10'),col('spot15'),metrics['spot_updates'])
            rho(growth(u,f),growth(y,col('spot15')),metrics['forecast_change'])
            check(sum((a-b)*(t-b)>0 for t,a,b in zip(y,u,f,strict=True)),metrics['same_direction'])
    return dict(comparisons=len(errors),max_error=max(errors))


class ContractTarget(unittest.TestCase):
    def test_support(self):
        self.assertAlmostEqual(c.terminal([110,200]+[0]*8,[1,4]+[0]*8),62.)
        for amounts,volume in [([1]*9,[1]*9),([0]*10,[0]*10),([1]*10,[0]+[1]*9),
                               ([1]*10,[-1]+[1]*9),([math.inf]*10,[1]*10)]:
            with self.assertRaises(ValueError):
                c.terminal(amounts,volume)

    def test_grid_diagnostics(self):
        self.assertEqual(c.diagnostics(750,2,50),(350,400))
        self.assertEqual(c.diagnostics(749,2,50),(350,350))
        self.assertEqual(c.diagnostics(1599,4,20),(380,400))
        for row in [(60,0,20),(100,1,10),(100.2,1,20)]:
            with self.assertRaises(ValueError):
                c.diagnostics(*row)

    def test_bracket(self):
        f,u,l,h = np.array([[50,55,63],[64,54,60],[40,50,62],[70,52,66]])
        values = [np.mean(abs(x-f)-abs(x-u)) for x in
                  itertools.product(*(range(a,b+1) for a,b in zip(l,h,strict=True)))]
        np.testing.assert_allclose(c.interval_gain(f,u,l,h),[min(values),max(values)])

    def test_additive_projection(self):
        x,y,w = np.array([[1.,4.,5.,6.,2.],[3.,5.,1.,6.,1.],[-1.,2.,5.,0.,1.]])
        p = c.partition(x,y,w,-w)
        self.assertAlmostEqual(p['values'][0],stat.correlation(x,y))
        self.assertAlmostEqual(sum(p['values'][1:]),0.)
        self.assertAlmostEqual(p['low'][1],-p['high'][2])

    def test_units(self):
        y,p,f = np.array([[13.,12.,12.,9.,11.],[11.,9.,12.,10.,10.],[10.,12.,9.,8.,12.]])
        a = c.score(y,p,f,np.ones(5))
        b = c.score(y*20,p*20,f*20,np.ones(5))
        self.assertEqual(a['premium'],a['real'])
        self.assertEqual(a['direction'],3)
        self.assertEqual(a['zero'],1)
        self.assertAlmostEqual(b['gain']['gain'],20*a['gain']['gain'])
        self.assertEqual(a['premium'],b['premium'])

    def test_portable(self):
        q = c.validate(read(c.OUT))
        for row,key in [('coverage','floor'),('rules','rules25'),('alignment','components')]:
            bad = copy.deepcopy(q)
            bad[row][key] = [0,0]
            with self.assertRaises(ValueError):
                c.validate(bad)


if __name__=='__main__':
    unittest.main()
