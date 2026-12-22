"""Portable price support tests. Private raw replay is a separate command."""
import itertools
import unittest
import numpy as np

from scripts.lc_evidence import quote_scale as q, quote_scale_check as verify


class PriceBounds(unittest.TestCase):
    def test_shared_monthly_levels_and_sharp_bounds(self):
        rng = np.random.default_rng(7592)
        for n in range(3,8):
            v = rng.normal(size=n)
            v -= v.mean()
            low = rng.normal(size=n+1)
            high = low+rng.random(n+1)*.4
            limits = [-.13,.07]
            bands,cap = q.intervals(v,[(low,high)],limits)
            values = [np.diff(line)@v for line in itertools.product(*zip(low,high,strict=True))]
            sims = [v@z for z in itertools.product(limits,repeat=n)]
            self.assertAlmostEqual(cap,max(sims))
            self.assertAlmostEqual(-cap,min(sims))
            self.assertAlmostEqual(min(values),bands[0]['left'])
            self.assertAlmostEqual(max(values),bands[0]['right'])
            p = verify.minimum_scale(v,low,high,limits)
            self.assertAlmostEqual(p,bands[0]['scale'])

    def test_signed_covariance_and_zero(self):
        v = np.array([1.,-1.,0.])
        for s in (-1.,1.):
            x = np.array([0.,s,0.,0.])
            values,cap = q.intervals(v,[(x,x),(x-1,x+1)],[-.1,.3])
            self.assertAlmostEqual(cap,.4)
            self.assertAlmostEqual(values[0]['scale'],5.)
            self.assertEqual(values[1]['scale'],0.)

    def test_uniform_drift_does_not_change_scale(self):
        t = np.arange(12)
        v = np.cos(t[1:])
        v -= v.mean()
        y = []
        for k in (0.,.1,-.5):
            x = k*t+np.sin(t)
            y.append(q.intervals(v,[(x,x)],[-.1,.3])[0][0]['scale'])
        np.testing.assert_allclose(y,y[0])

    def test_invalid_intervals(self):
        v = np.array([1.,-1.,0.])
        x = np.ones(4)
        for a,b in [(v+2,[(x,x)]),(v,[(x,x-1)]),(v,[(x,2*x),(x,x)]),
                    (np.zeros(3),[(x,x)]),(v,[(x,x+np.nan)])]:
            with self.assertRaises(ValueError):
                q.intervals(a,b,[-1,1])

    def test_project_on_retained_changes(self):
        y = np.array([0.,1.,-80.,2.,4.,9.])
        ctrl = np.array([2.,7.,13.,4.,2.,1.])
        keep = np.array([1,1,0,1,1,1],dtype=bool)
        v = q.projection(y,[ctrl],keep)
        self.assertAlmostEqual(v.sum(),0.)
        self.assertAlmostEqual(ctrl@v,0.)
        self.assertEqual(v[2],0.)
        y[2] = 0.
        np.testing.assert_array_equal(v,q.projection(y,[ctrl],keep))
        with self.assertRaises(ValueError):
            q.projection(y,[ctrl,ctrl],keep)
        with self.assertRaises(ValueError):
            q.projection(y,[y],keep)

    def test_omissions_keep_endpoints_and_check_lower_bound(self):
        x = np.array([1.,.87,2.,1.6,1.1,1.5])
        y = np.array([.1,1.,-.4,-.3,.1])
        keep = np.array([1,0,1,1,1],dtype=bool)
        limits = [-.03,.04]
        levels = [(x,x),(x-.01,x+.01),(x-.1,x+.1)]
        observed,table = q.comparison(levels,dict(y=y),'y',limits,[],keep)
        q.check(observed,4)
        self.assertEqual(len(table),5)
        p = np.diff(x)[keep]
        self.assertAlmostEqual(observed['corr'],np.corrcoef(p,y[keep])[0,1])
        for path in itertools.product(limits,repeat=4):
            r = np.corrcoef(p-path,y[keep])[0,1]
            self.assertGreaterEqual(abs(r),observed['alignment']-1.e-12)


def fixture():
    keys = q.months('2022-10','2025-05')
    panel,quotes,groups,cpi = {},{},{},{}
    for i,k in enumerate(keys,1):
        cpi[k] = (i,)
        panel[k] = dict(lfp_t=i,ncm_t=1,installed_gwh=2,book_t=3,three=4)
        groups[k] = [k+'-02',k+'-25']
        for j,d in enumerate(groups[k]):
            quotes[d] = dict(P=i+j,industrial=i+2,hydroxide=1,sc6_cny=i**2,mica_cny=i,
                             cny_per_usd=1,sc6_usd=i**2)
    paths = {m:(m,(np.array([i,i]),np.array([2*i,3*i])))
             for i,m in enumerate(q.months(*q.PLAN['paired'])[1:],1)}
    return quotes,panel,cpi,groups,paths


class QuoteCalendars(unittest.TestCase):
    def test_same_contract_two_adjacent_months(self):
        for rule,expected in [('mean',2.5),('last',3.)]:
            keys,levels,y = q.market(fixture(),'paired','nominal',rule)
            np.testing.assert_allclose(y['future'],np.log(expected))
            self.assertEqual(len(keys),18)
            self.assertEqual(len(levels[0][0]),18)

    def test_prior_quarter_prior_month_and_activity_timing(self):
        _,_,y = q.market(fixture(),'core','nominal','mean')
        np.testing.assert_allclose(y['usd_quarter'][:2],0.)
        self.assertAlmostEqual(y['usd_quarter'][2],np.log((16+25+36)/(1+4+9)))
        self.assertAlmostEqual(y['usd_previous'][0],np.log(16/9))
        for tag,start in [('lfp_before',3),('lfp',4),('lfp_after',5)]:
            self.assertAlmostEqual(y[tag][0],np.log((start+1)/start))

    def test_common_deflator_not_applied_to_production(self):
        _,_,y = q.market(fixture(),'paired','real','mean')
        _,_,z = q.market(fixture(),'paired','nominal','mean')
        np.testing.assert_allclose(y['lfp'],z['lfp'])
        np.testing.assert_allclose(y['future']-z['future'],y['industrial']-z['industrial'])

    def test_record_and_tamper(self):
        record = q.validate(q.read(q.OUT))
        row = record['results']['core']['real']['mean']['intercept']['industrial']
        row['share'] += .1
        with self.assertRaises(ValueError):
            q.check(row,27)
        row['observed_sd'] = np.inf
        with self.assertRaises(ValueError):
            q.check(row,27)
