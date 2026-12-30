"""Public checks for #997, with no archived policies or licensed observations required."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import (dispatch_dual_model as m, dispatch_dual_book as audit,
                                 dispatch_dual_report as report, dispatch_dual_solve as run)
from scripts.lc_evidence.record import read


def cash_fixture():
    p = SimpleNamespace(storage_linear=.2, storage_quadratic=.1, inventory_survival=.99,
                        al=5., collateral_bar=.1)
    m = SimpleNamespace(p=p, late=.25, e=.25, loss=.99, positive_anchor=np.ones(7), qref=3.)
    tree = SimpleNamespace(core=SimpleNamespace(m=m, volume=1.))
    x, v = np.zeros((1,29)), np.zeros((1,34))
    x[:,16] = 1.
    one = np.ones(1)
    wages, consumption = np.array([2.]), np.array([[.5,.5,.5,1.8]])
    z = {k:one.copy() for k in ('spot','forward','bond_price','w','q','ds','pb','point_price','advance_price')}
    z.update({k:np.zeros(1) for k in ('c','cq','cj','extra','adjustment','storage','dispatch_bill','buyer_fee')})
    z.update(nw=wages, nd=.25*one, ac=.25*one, yb=2.*one, collateral=.1*one,
             consumption=consumption, next_bonds=np.array([[1.5,.3,0.,-1.8]]), h=np.zeros((1,3)))
    return tree,x,v,z


class DualBookTest(unittest.TestCase):
    def test_common_fee_enters_the_buyers_budget_once(self):
        t,x,v,z = cash_fixture()
        self.assertLess(audit._cash(t,x,v,z)['budget'][0],audit.EPS)
        z['buyer_fee'][:] = .01
        self.assertAlmostEqual(audit._cash(t,x,v,z)['budget'][0],.01)
        z['consumption'][0,2] -= .01
        self.assertLess(audit._cash(t,x,v,z)['budget'][0],audit.EPS)

    def test_stock_coordinates_are_checked_per_address(self):
        t,*_ = cash_fixture()
        x, v = np.zeros((2,29)), np.zeros((2,34))
        x[:,27:] = [[.03,.02],[.01,.04]]
        v[:,32:] = [[.1,.2],[.2,.1]]
        stock = t.core.m.qref*v[:,32:]
        total = stock.sum(1)
        z = dict(buyer_open=x[:,27:].copy(), buyer_stock=stock, ds=np.ones(2),picked=np.ones(2),
                 buyer_use=1.+.99*x[:,27:]-stock,buyer_fee=.2*total+.05*total**2)
        np.testing.assert_allclose(audit._carry(t,x,v,z),[0.,0.],atol=1.e-16)
        z['buyer_open'][1,1] += .02
        np.testing.assert_allclose(audit._carry(t,x,v,z),[0.,.02],atol=1.e-16)


class DualStorage(unittest.TestCase):
    def test_fee_uses_total_no_split_discount(self):
        p = SimpleNamespace(storage_linear=.02,storage_quadratic=.05)
        np.testing.assert_allclose(m.hold(p,np.array([[1.,0.],[.5,.5],[0.,1.]])),.045)
        current = np.array([[.3,.8]])
        by = []
        for j in range(2):
            h = np.eye(2)[j]*1.e-20j
            by.append(m.hold(p,current+h).imag.item()/1.e-20)
        np.testing.assert_allclose(by,[.075,.075])

    def test_equal_marginal_products_require_correct_input_mix(self):
        p = SimpleNamespace(alpha_s=.15,alpha_c=.10)
        use = np.array([[.6,.4],[.65,.35],[.5,.5]])
        value = m.exposure(p,np.full(3,2.),use)
        self.assertAlmostEqual(value[0,0],value[0,1])
        self.assertGreater(value[1,1],value[1,0])
        self.assertLess(value[2,1],value[2,0])

    def test_full_native_kernel_same_fee_and_collateral_twins(self):
        d = m.Dual.__new__(m.Dual)
        p = SimpleNamespace(storage_linear=.02, storage_quadratic=.05, beta=.97,gamma=[1.,2.,2.,2.])
        d.m = SimpleNamespace(p=p,prob=np.full(16,1./16.))
        d.prob = np.full(8,1./8.)
        z = dict(buyer_stock=np.array([[.25,.35]]),buyer_value=np.array([[1.,1.5]]),
                 consumption=np.ones((1,4)),spot=np.ones(1))
        f = dict(buyer_value=np.broadcast_to([1.,1.5],(8,2)).copy(),consumption=np.ones((8,4)))
        f['consumption'][0,2] = .5
        f['buyer_value'][0,1] = 2.
        full = {k:v.repeat(2,axis=0) for k,v in f.items()}
        expected = z['buyer_value']+.05-.99*.97*np.array([[11./8.,18.5/8.]])
        np.testing.assert_allclose(d.raw_gap(z,f),expected)
        np.testing.assert_allclose(d.raw_gap(z,full),expected)
        full['buyer_value'][0,1] += .1
        self.assertLess(d.raw_gap(z,full)[0,1],expected[0,1])
        self.assertAlmostEqual(d.raw_gap(z,full)[0,0],expected[0,0])

    def test_old_controls_preserved(self):
        old = np.arange(64.).reshape(2,32)
        extended, = m.extend([old])
        self.assertEqual(extended.shape,(2,34))
        np.testing.assert_array_equal(extended[:,:32],old)
        np.testing.assert_array_equal(extended[:,32:],0.)

    def test_symmetric_prices_are_not_an_invented_second_observation(self):
        x = np.zeros(6)
        self.assertAlmostEqual(report.entry([.05,.0],x,x),.02)
        self.assertAlmostEqual(report.entry([0.,-.08],x,x),.03)
        self.assertAlmostEqual(report.entry([.03,-.05],x,x),.01)

    def test_cannot_pick_disjoint_addresses(self):
        truth = np.ones(6)
        rows = np.ones((8,6))
        rows[:4,4] += .02
        rows[4:,1] -= .02
        out = report.score_one(rows,truth)
        self.assertEqual((out['physical'],out['legs'],out['quantity_plant_legs']),(4,4,0))
        self.assertEqual(out['four'],4)
        self.assertAlmostEqual(out['common'],.00005)
        with self.assertRaises(ValueError):
            report.score_one(rows[1:],truth)

    def test_either_mark_alone_cannot_pass(self):
        base = dict(n=8,energy=2.,mae_center=[1.]*4,common=2.,quantity_plant_legs=0)
        trial = dict(base,common=1.,quantity_plant_legs=1)
        cases = {d:{name:{q:deepcopy(a) for q in ('close','settle')}
                    for name,a in [('original',base),('dual',trial)]} for d in run.PRIMARY}
        self.assertTrue(report.gate(cases)['expand'])
        for d in run.PRIMARY:
            cases[d]['dual']['settle']['quantity_plant_legs'] = 0
        self.assertFalse(report.gate(cases)['expand'])
        cases['2026-01'] = None
        self.assertFalse(report.gate(cases)['available'])

    def test_repeated_sign_cannot_certify_a_pair(self):
        record = dict(branches=9360,sign=1,passed=True,fraction=1.,failed={},bad={},limit=1.e-13)
        with self.assertRaisesRegex(ValueError,'Two different original signs'):
            report.check_signs(dict(checks=[record,record]),'2026-01')

    def test_sealed_no_promotion_and_rejection_of_bad_receipts(self):
        doc = read(report.PUBLIC)
        self.assertTrue(report.verify(doc))
        self.assertFalse(doc['decision']['expand'])
        self.assertEqual(doc['edges'],74880)
        for k in ('source','peak','edges','decision'):
            b = deepcopy(doc)
            b[k] = dict(expand=True) if k=='decision' else 1.
            with self.assertRaises(ValueError):
                report.verify(b)


if __name__=='__main__':
    unittest.main()
