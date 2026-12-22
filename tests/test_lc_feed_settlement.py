"""Deterministic first-date endowment, terminal normalization and account checks."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import feed_settlement as s


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = s.validate(s.read(s.OUT))
        cls.ref = s.input_data()
        cls.rows,cls.ledger,cls.checks = s.traces(cls.v,cls.ref).values()

    def test_coverage_both_closures_and_donor_sizes(self):
        self.assertEqual(len(self.rows),32*2*2*8)
        self.assertEqual(len(self.ledger),32*2*2*2*3)
        self.assertEqual(len(self.checks),768)
        translations = 0
        for key,entry in self.v['designs'].items():
            for i,a in enumerate(entry['pairs']):
                self.assertEqual(a['initial'][0],[0.,0.,0.])
                for j,rule in enumerate(s.RULES):
                    transfer = s.payment(self.ref,key,i,rule)
                    self.assertLess(abs(transfer.sum()),1.e-13)
                    self.assertLess(transfer[0],0.)
                    np.testing.assert_allclose(transfer,a['initial'][j+1],rtol=0.,atol=1.e-14)
                    self.assertLess(max(a['bridge'][rule]),1.e-8)
                    for data in a['periods'].values():
                        for case in data['level'][rule][1:]:
                            self.assertLess(max(case['annuity'][:5]),1.e-8)
                            self.assertGreater(min(case['annuity'][5:]),0.)
                            translations += 1
        self.assertEqual(translations,256)

    def test_common_transfers_and_dated_comparison(self):
        for row in self.rows:
            direction = -1 if row['lead'] or row['field'].endswith('_first') else 1
            for role in ['zero','from_flow','from_reserve','diagonal','original100','rule']:
                self.assertGreater(direction*row[role],1.e-5)
            self.assertAlmostEqual(row['rule']+row['transfer'],row['diagonal'],places=13)
            if row['terminal']=='level':
                self.assertLess(abs(row['transfer']),1.e-10)
            elif row['horizon']=='100':
                self.assertAlmostEqual(row['diagonal'],row['original100'],places=9)
                if row['field']=='loss_12':
                    self.assertLess(abs(row['transfer']/row['original100']),.00035)

    def test_material_and_sales_sides_sum_independently(self):
        for row in self.ledger:
            net = 1.-row['divert']-row['draw']-row['other']-row['toll']
            sales = row['ordered']+row['flexible']+row['inventory']+row['decay']
            self.assertAlmostEqual(net,row['total'],places=8)
            self.assertAlmostEqual(sales,row['total'],places=8)
            if row['rule']=='flow':
                self.assertEqual(row['draw'],0.)

    def test_reject_omissions_misdated_transfers_and_bad_balances(self):
        key = s.b.KEYS[0]
        for fault in ['unbalanced','omitted','tail','slack','channel','map','log','original']:
            with self.subTest(fault=fault):
                a = copy.deepcopy(self.v['designs'][key]['pairs'][0])
                model = a['periods']['100']
                case = model['level']['reserve'][1]
                if fault=='unbalanced':
                    a['initial'][1][2] += .01
                if fault=='omitted':
                    model['level']['flow'].pop()
                if fault=='tail':
                    a['tails']['log'][0] = 1.e-5
                if fault=='slack':
                    case['checks'][s.FIELDS.index('debt')] = 0.
                if fault=='channel':
                    case['channels'][s.PHYSICAL.index('divert')] -= .01
                if fault=='map':
                    case['annuity'][1] = 1.e-4
                if fault=='log':
                    model['log']['flow'][0]['checks'][s.FIELDS.index('log_gap')] = 1.e-5
                if fault=='original':
                    model['log']['reserve'][2]['values'][0] -= .01
                with self.assertRaises(ValueError):
                    s.check_reference(self.ref,key,0,a)


class Boundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rule = s.Rule(s.b.KEYS[1],'reserve')
        cls.base = s.Problem(cls.rule,np.zeros(3),'level')
        cls.d = s.b.forcing('mica',1,3,.05,68)
        cls.v,info = s.b.solve(cls.base,cls.d)
        if info['status']!='solved':
            raise ValueError('Baseline failed')
        cls.w = np.array([-.001,.0002,.0008])

    def test_no_position_initial_bonds_and_rejection(self):
        np.testing.assert_array_equal(self.base.hedge,np.zeros(3))
        with self.assertRaises(ValueError):
            s.Problem(self.rule,np.array([-.001,0.,0.]),'log')
        with self.assertRaises(ValueError):
            s.Problem(self.rule,self.w,'invalid')
        for closure in s.CLOSURES:
            pr = s.Problem(self.rule,self.w,closure)
            delta = pr.residual(self.v,self.d)-s.Problem(self.rule,np.zeros(3),closure).residual(self.v,self.d)
            expectation = np.zeros_like(self.v)
            expectation[0,12:14] = -self.w[:2]/self.rule.m.scale[12:14]
            np.testing.assert_allclose(delta,expectation,rtol=0.,atol=1.e-12)

    def test_annuity_constant_and_variable_discount_curves(self):
        beta = .988
        flat = np.full(30,beta)
        c,a = s.annuity(flat,beta)
        np.testing.assert_allclose(a,1.,atol=1.e-13)
        np.testing.assert_allclose(c,1.-beta,atol=1.e-13)
        p = np.linspace(.93,1.03,35)
        c,a = s.annuity(p,beta)
        np.testing.assert_allclose(p,beta*(c[:-1]/c[1:])**2,atol=1.e-13)
        np.testing.assert_allclose(c[:-1]+p*a[1:],a[:-1],atol=1.e-13)
        self.assertAlmostEqual(c[-1],(1.-beta)*a[-1],places=13)
        self.assertAlmostEqual(a[0],1.)
        with self.assertRaises(ValueError):
            s.annuity(np.array([1.,0.,1.]),beta)

    def test_only_three_terminal_rows_change_same_anchor_derivative(self):
        log = s.Problem(self.rule,np.zeros(3),'log')
        moved = self.v.copy()
        moved[-1,self.base.ids] = [.02,-.03,.01]
        gap = self.base.residual(moved,self.d)-log.residual(moved,self.d)
        target = np.zeros_like(gap)
        target[-1,self.base.ids] = np.expm1(moved[-1,self.base.ids])-moved[-1,self.base.ids]
        np.testing.assert_allclose(gap,target,atol=1.e-14)
        z = 1j*s.b.EPS*moved
        d = np.zeros_like(self.d)
        derivative = (self.base.residual(z,d)-log.residual(z,d)).imag/s.b.EPS
        self.assertLess(s.peak(derivative),1.e-13)
        with self.assertRaises(ValueError):
            s.translate(log,self.v,self.d,self.w)

    def test_different_zero_sum_transfer_has_constructive_witness(self):
        alternative = s.Problem(self.rule,self.w,'level')
        v,info = s.b.solve(alternative,self.d)
        self.assertEqual(info['status'],'solved')
        result = s.witness(self.base,alternative,self.v,v,self.d)
        self.assertLess(max(result[:5]),1.e-8)
        self.assertGreater(min(result[5:]),0.)
        x,z = alternative.decode(v,self.d)
        expected = np.array(self.rule.m.p.anchor_bonds)+np.r_[0.,self.w]
        np.testing.assert_allclose(np.r_[x[0,11:14],-x[0,11:14].sum()],expected,atol=1.e-12)
        _,base = self.base.decode(self.v,self.d)
        self.assertGreater(s.peak(z['consumption']-base['consumption']),1.e-8)
        self.assertLess(s.peak(z['consumption'].sum(1)-base['consumption'].sum(1)),1.e-10)
        self.assertLess(s.peak(s.b.view(alternative,z)-s.b.view(self.base,base)),1.e-9)

    def test_comparison_with_interaction(self):
        # Neither rule nor transfer effect is constant in this toy example.
        y = {rule:[dict(values=[a]) for a in v]
             for rule,v in [('flow',[5.,4.,8.]),('reserve',[6.,7.,13.])]}
        z = s.comparison(y)
        self.assertEqual(z['diagonal'][0],9.)
        self.assertEqual(z['rule'][0],4.)
        self.assertEqual(z['transfer'][0],5.)
        self.assertEqual(z['interaction'][0],2.)


if __name__=='__main__':
    unittest.main()
