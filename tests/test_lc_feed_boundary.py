"""Recheck aggregate certificates and one finite feedstock path, with fault injection."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import feed_boundary as b
from scripts.lc_evidence.record import read


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = b.validate(read(b.OUT))

    def test_coverage(self):
        pairs = [c for m in self.v['models'].values() for c in m['pairs']]
        self.assertEqual(len(pairs),64)
        self.assertEqual(sum(len(c['paths']) for c in pairs),128)
        self.assertEqual(self.v['failed'],[])
        for c in pairs:
            self.assertLess(c['closure']['front'],b.LIMIT['tail'])
            for h,z in c['paths'].items():
                self.assertLess(z['audit']['error']['raw'],b.LIMIT['raw'])
                self.assertLess(z['audit']['settlement'],b.LIMIT['settlement'])
                self.assertLess(z['audit']['funding']['use'],1.)
                self.assertLess(b.imbalance(z['account']),b.LIMIT['raw'])
                for v in z['areas'].values():
                    self.assertLess(b.area_error(v),b.LIMIT['raw'])

    def test_both_horizons_both_sizes(self):
        joined = b.contrast(self.v)
        self.assertEqual(len(joined),32*2*3)
        for row in joined:
            self.assertTrue(row['valid'])
            self.assertTrue(0.<row['first_price_ratio']<1.)
            self.assertTrue(0.<row['first_output_ratio']<1.)
            sign = 1. if row['lead']==0 else -1.
            for field in ['output_ratio','price_ratio']:
                self.assertGreater(sign*(row[field]-1.),0.)
            self.assertGreater(sign*row['gap_total'],0.)
            self.assertLess(sign*row['gap_divert'],0.)
            self.assertAlmostEqual(row['gap_total'],sum(row['gap_'+j] for j in b.SALES[:4]),places=8)

    def test_initial_transfer_and_rollover(self):
        for m in self.v['models'].values():
            for case in m['pairs']:
                for path in case['paths'].values():
                    a = path['audit']['funding']
                    change = path['finite'][0][b.REPORTED.index('spot')]
                    self.assertAlmostEqual(a['producer_transfer'],m['hedge'][0]*m['p0']*change)
                    self.assertLess(a['later'],1.e-12)
                    self.assertGreater(a['collateral'],0.)
                    self.assertGreater(a['wealth'],0.)

    def test_signed_failures_and_omissions(self):
        label = b.title(b.KEYS[0],True)
        for fault in ['slack','tail','resource','order','funding']:
            v = copy.deepcopy(self.v)
            p = v['models'][label]['pairs'][0]
            a = p['paths']['68']['audit']
            if fault=='slack':
                a['slack']['ore'] = -.1
            if fault=='tail':
                p['closure']['front'] = 1.e-6
            if fault=='resource':
                a['error']['resources'] = 1.e-5
            if fault=='order':
                p['paths']['68']['areas']['12']['ordered'] -= .01
            if fault=='funding':
                a['funding']['use'] = 1.01
            with self.assertRaises(ValueError):
                b.validate(v)
        v = copy.deepcopy(self.v)
        v['models'][label]['pairs'].pop()
        with self.assertRaises(ValueError):
            b.validate(v)

    def test_diversion_is_only_on_affected_dates(self):
        # A one-month lost receipt, made up the next month. The opening
        # forecast only covers one month even if we count a twelve-month area.
        y = np.ones((12,2))
        flow = y.copy()
        flow[1,0] -= .05
        flow[2,0] += .05
        deficit = np.zeros_like(y)
        deficit[1,0] = .05
        reserve = np.cumsum(flow-y,axis=0)
        z = dict(raw_start=np.vstack([np.zeros((1,2)),reserve[:-1]]),raw_end=reserve,
                 raw_use=y,raw_buy=flow,raw_loss=deficit)
        for k in ['q','q_mica','q_salt','toll','toll_mica','toll_salt']:
            z[k] = np.ones(12)
        frame = SimpleNamespace(m=SimpleNamespace(feed0=np.ones(2)),
                                anchor={k:np.ones(1) for k in z})
        event = ('sc',1,1,.05)
        x = b.account(frame,z,event)
        self.assertAlmostEqual(x['draw'],1.)
        self.assertAlmostEqual(x['divert'],0.)
        a = b.account(frame,z,event,12)
        self.assertAlmostEqual(a['divert'],1.)
        self.assertAlmostEqual(a['draw'],0.)
        self.assertLess(b.imbalance(a),1.e-12)


class Path(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = b.feed.Access(b.KEYS[1],'joint',True)
        cls.scenario = ('mica',1,3,.05)
        cls.d = b.forcing(*cls.scenario,68)
        cls.v,cls.result = b.solve(cls.s,cls.d)

    def test_timing_and_full_solution(self):
        s,d,v = self.s,self.d,self.v
        np.testing.assert_array_equal(np.flatnonzero(d[:,1]),[1,2,3])
        self.assertTrue((d[:,0]==0.).all())
        self.assertEqual(self.result['status'],'solved')
        ref = s.boundary(d)[0]
        np.testing.assert_allclose(v,ref,atol=1.e-9,rtol=1.e-9)
        x,z,state = b.audit(s,d,v)
        self.assertLess(max(state['error'].values()),b.LIMIT['raw'])
        self.assertGreater(z['raw_end'][0,1],0.)
        self.assertLess(z['raw_end'][3,1],0.)
        self.assertGreater(z['raw_end'][4,1],z['raw_end'][3,1])
        self.assertLess(b.peak(x[:,23:25]),1.e-12)
        self.assertLess(b.peak(z['h']-s.hedge),1.e-12)
        saved = read(b.OUT)['models'][b.title(b.KEYS[1],True)]
        row = saved['pairs'][b.SCENARIOS.index(self.scenario)]['paths']['68']
        np.testing.assert_allclose(b.view(s,z)[0,[b.COLUMNS.index(t) for t in b.REPORTED]],
                                   row['finite'][0],atol=1.e-11,rtol=1.e-10)

    def test_early_notice_stock_components(self):
        for label,info in read(b.OUT)['models'].items():
            reserve = label.endswith('reserve')
            for case in info['pairs']:
                route,lead,span,loss = case['scenario']
                for study in case['paths'].values():
                    first = dict(zip(b.REPORTED,study['finite'][1],strict=True))
                    self.assertGreater(first['spot'],0.)
                    self.assertLess(first['q'],0.)
                    self.assertLess(first['inv'],0.)
                    self.assertLess(first['physical'],0.)
                    self.assertEqual(first['basis']>0.,span==3)
                    if lead:
                        row = dict(zip(b.REPORTED,study['finite'][0],strict=True))
                        self.assertEqual(row['inv']>0.,not reserve or span==3)
                        self.assertEqual(row['physical']>0.,not reserve and span==3)
                        self.assertEqual(row['stock_'+route]>0.,reserve)

    def test_derivative_at_finite_nonstationary_controls(self):
        s,d,v = self.s,self.d,self.v
        rng = np.random.default_rng(20261223)
        w = rng.normal(size=v.shape)
        J = b.jacobian(s,v,d)
        derivative = s.residual(v+1j*b.EPS*w,d).imag/b.EPS
        np.testing.assert_allclose(J.solve(derivative.ravel()),w.ravel(),rtol=1.e-8,atol=1.e-8)
        linear,_ = b.tangent(s,d)
        plus,minus = [b.solve(s,k*d)[0] for k in [1.e-3,-1.e-3]]
        np.testing.assert_allclose((plus-minus)/.002,linear,rtol=1.e-6,atol=1.e-7)

    def test_independent_cost_and_receipt_ledger(self):
        s,d,v = self.s,self.d,self.v
        x,z = s.decode(v,d)
        p = s.m.p
        wi = p.beta*(z['consumption'][1:,1]/z['consumption'][:-1,1])**(-p.gamma[1])
        original = b.cells(s.m,x,z,d,v,wi)
        self.assertLess(original['ledger'],1.e-10)
        z['raw_end'][2,1] = -1.05
        z['raw_buy'][2,0] += .0001
        z['entry_mica'][1] += .01
        changed = b.cells(s.m,x,z,d,v,wi)
        self.assertLess(changed['ore']['reserve'],0.)
        self.assertGreater(changed['ore']['account'],.1)
        self.assertGreater(changed['ledger'],.009)

    def test_terminal_closure_is_not_an_euler_date(self):
        s,d,v = self.s,self.d,self.v.copy()
        v[-1,-1] += .01
        x,z,a = b.audit(s,d,v)
        self.assertGreater(a['error']['terminal'],.009)
        self.assertEqual(s.conditions(x,z,False).shape,(68,26))
        bad = d.copy()
        bad[-1,0] = .01
        with self.assertRaises(ValueError):
            b.solve(s,bad)


if __name__=='__main__':
    unittest.main()
