"""Portable #484 forecast and #486 physical-balance tests."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import delivery_flow as flow, delivery_market as market


def branch_rows(n):
    """Two price innovations with a known conditional quantity response."""
    a,h = market.dc.sc.m.P['sensitivity'][0]
    for i,j in product(range(n),range(8)):
        g,b = i*a/3,i*h/3
        innovation = -.25 if j<4 else .25
        p,q,planned = np.exp(b),2.,2.*np.exp(g)
        spot,child_q = p*np.exp(innovation),planned*np.exp(2*innovation)
        yield dict(parent=i,branch=j,p_spot=1.,p_forward=p,p_q=q,p_planned=planned,
                   p_physical=1.,c_spot=spot,c_q=child_q,c_physical=1.5,c_inv=0. if j<4 else .5,
                   c_earmarked=.3,c_client=1.2 if j<4 else .7,c_forward=spot*np.exp(.125))


class MarketProjection(unittest.TestCase):
    def test_single_and_multiple_parent_weights(self):
        obs = dict(prev=0.,g=0.,signal=.25,sigma=.25)
        likelihood = np.array([np.exp(-2.)]*4+[1.]*4)
        for n,expanded in [(1,16),(8,256)]:
            table = list(branch_rows(n))
            scores,diagnostics,bounds = market.project(table,obs)
            p = np.exp(-np.square(np.arange(n)/3))
            p /= p.sum()
            prior = np.repeat(p[:,None],8,axis=1)/8
            weight = prior*likelihood
            weight /= weight.sum()
            surprise = np.array([-.5]*4+[.5]*4)
            expected = float(weight.sum(0)@surprise)
            self.assertAlmostEqual(scores['prior'][1],0.)
            self.assertAlmostEqual(scores['kernel'][1],expected)
            self.assertAlmostEqual(scores['prior'][0],scores['direct'][0])
            self.assertAlmostEqual(scores['kernel'][0],scores['direct'][0])
            np.testing.assert_allclose(scores['kernel'][2:],[np.log(1.5),.125])
            self.assertEqual(diagnostics['n'],n*8)
            self.assertEqual(diagnostics['full_n'],expanded)
            self.assertEqual(diagnostics['full_zero'],expanded//2)
            self.assertAlmostEqual(diagnostics['prior_ess'],1/np.square(prior).sum())
            self.assertAlmostEqual(diagnostics['kernel_full_ess'],(expanded/(n*8))/np.square(weight).sum())
            self.assertAlmostEqual(diagnostics['kernel_coverage'],
                                   float(weight.ravel()@np.array([1.5/r['c_q'] for r in table])))
            self.assertAlmostEqual(bounds['lo'][-1],-.5)
            self.assertAlmostEqual(bounds['hi'][-1],.5)
        with self.assertRaisesRegex(ValueError,'Conditional support'):
            market.project(list(reversed(list(branch_rows(1)))),obs)

    def test_no_price_extension_and_common_successful_dates(self):
        date = market.e.DATES[0]
        obs = dict(steel=.2,g=0.,cover=.75,stock=.1)
        table = list(branch_rows(1))
        r = market.line(date,'steel',obs,table)
        self.assertEqual(tuple(r['pred']),('direct','raw','prior'))
        self.assertEqual(len(r['outside']),3)
        with self.assertRaisesRegex(ValueError,'Market availability'):
            market.line(date,'primary',obs,table)
        with self.assertRaisesRegex(ValueError,'No priced tail'):
            market.line(date,'steel',obs,list(branch_rows(8)))
        mat = dict.fromkeys(market.e.DATES,obs)
        bins = {'full':dict.fromkeys(market.e.DATES,table),
                'partial':dict.fromkeys(market.e.DATES[1:],table)}
        result = market.compare('tail',bins,mat,[])
        self.assertEqual(result['paired'],4)
        a = result['tests']['full']['steel_extension']
        b = result['tests']['partial']['steel_extension']
        self.assertEqual(a['available']['n'],5)
        self.assertEqual(a['intersection'],b['available'])
        self.assertIsNone(b['intersection'])

    def test_loss_denominators_wins_and_linked_deletions(self):
        dates = market.e.DATES[:3]
        obs = {}
        for i,d in enumerate(dates,1):
            y = np.array([i,2*i],dtype=float)
            obs[d] = dict(n=8,free_zero=2,full_n=16,full_zero=4,outside=[0,1,0],
                          stock=1.,high=1.1,low=.9,target=y,raw_cover=.9,prior_coverage=1.,
                          kernel_coverage=1.1,pred=dict(direct=np.zeros(2),raw=y,prior=.5*y,
                                                   kernel=np.array([.99,-.1])*y))
        r = market.score(obs,dates,market.TARGETS[1:3])
        self.assertEqual(r['outside'],[0,3,0])
        self.assertEqual((r['expanded_trials'],r['expanded_zero'],r['monthly_free_zero']),(48,12,.25))
        self.assertEqual(r['fits']['direct']['relative'],[1.,1.])
        self.assertEqual(r['fits']['raw']['joint'],0.)
        self.assertEqual(r['fits']['raw']['mean_coverage_error'],-.1)
        self.assertEqual(r['fits']['prior']['joint'],.5)
        self.assertEqual(r['fits']['prior']['wins'],[3,3])
        self.assertEqual(r['fits']['prior']['jackknife'],[4,4])
        self.assertTrue(r['fits']['prior']['robust'])
        self.assertLess(r['fits']['kernel']['joint'],1.)
        self.assertFalse(r['fits']['kernel']['robust'])
        self.assertNotIn('fits',market.score(obs,dates[:2],market.TARGETS[1:3]))


class PhysicalFlow(unittest.TestCase):
    def test_attrition_and_reported_physical_delivery_identity(self):
        np.testing.assert_allclose(flow.coordinates(12.,10.,6.,5.,.9),[1.2,.1,1.1,1.05])
        row = dict(c_q=12.,p_q=10.,c_physical=6.,p_physical=5.,
                   c_physical_delivery=10.5,c_ds=7.5,c_due=3.)
        np.testing.assert_allclose(flow.model([row],.9)[0],[1.2,.1,1.1,1.05])
        with self.assertRaises(AssertionError):
            flow.model([dict(row,c_due=3.1)],.9)
        with self.assertRaises(ValueError):
            flow.coordinates(12.,0.,6.,5.,.9)

    def test_joint_exclusion_despite_all_marginals_and_fixed_output_slice(self):
        z = np.array([[1.,0.,1.,.9],[3.,0.,3.,2.9],[2.,2.,0.,-.1],[2.,2.,0.,-.1]])
        y = np.array([1.2,1.,.2,.1])
        r = flow.test(z,y)
        self.assertEqual([r[k] for k in flow.KINDS],[0.,0.,0.,0.])
        self.assertAlmostEqual(r['low'],.2)
        self.assertAlmostEqual(r['high'],.2)
        self.assertAlmostEqual(r['fixed_exit_gap'],.6)
        self.assertAlmostEqual(r['fixed_delivery_gap'],.6)
        direction = np.array([r['production_coefficient'],r['stock_coefficient']])
        self.assertAlmostEqual(float(((z[:,:2]-y[:2])@direction).min()),.2)
        r = flow.test(z,np.array([1.5,.5,1.,.9]))
        self.assertAlmostEqual(r['high'],0.)
        self.assertEqual(r['fixed_exit_gap'],0.)
        r = flow.test(z,np.array([.5,.25,.25,.15]))
        self.assertEqual(r['slice_status'],'unreachable')
        self.assertIsNone(r['fixed_exit_gap'])

    def test_error_attribution_preserves_negative_share(self):
        t = {'a':np.array([1.,.5,.5,.4])}
        z = {'a':np.array([[1.4,.7,.7,.6]])}
        r = flow.account(['a'],t,z)
        self.assertEqual(r['production_share'],2.)
        self.assertEqual(r['exit_share'],-1.)
        self.assertEqual(r['avg'],[.4,.2,.2,.2])

    @unittest.skipUnless(market.OUT.is_file() and flow.OUT.is_file(),'#484/#486 public certificates pending')
    def test_published_certificates_when_present(self):
        self.assertEqual(market.validate()['id'],484)
        self.assertEqual(flow.validate()['id'],486)


if __name__=='__main__':
    unittest.main()
