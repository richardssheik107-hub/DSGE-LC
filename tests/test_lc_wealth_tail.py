"""Public numerical checks, independent of private policy archives."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import wealth_tail_blend as blend
from scripts.lc_evidence.record import read

wt = blend.wt
runs = blend.runs
review = blend.review


def model():
    # A sparse artificial polynomial with deterministic, risk-two, risk-four,
    # and risk-six terms, including risk-state interactions for both holdings.
    m = SimpleNamespace(dim=18,base=np.zeros(21),widths=np.ones(21),k0=1.,p=None,
                        hslice=slice(14,16),findex=16,positive_anchor=np.ones(20),
                        npositive=20,c0=SimpleNamespace(spot=1.))
    m.real = [np.zeros((20,len(wt.js.indices(i)))) for i in range(1,7)]
    m.hedges = [np.zeros((2,len(wt.js.indices(i)))) for i in range(1,6)]
    m.real[0][8:11,0] = [.1,.2,-.3]
    m.real[1][4,-1] = .8
    m.real[3][4,-1] = -.2
    m.real[5][4,-1] = .7
    m.real[5][4,0] = .01
    m.hedges[1][0,-1] = .9
    m.hedges[3][1,-1] = -.2
    return m


class WealthTests(unittest.TestCase):
    def test_even_power_constant_and_truncation(self):
        m = model()
        f = wt.Rule(m)
        z = np.zeros((3,18))
        z[:,-1] = 1
        z[:,0] = [.1,-.5,1.2]
        known = np.stack([review.reduce_ray(review.cross.ray(m,x)) for x in z])
        np.testing.assert_allclose(f.evaluate(z),known,atol=5.e-14,rtol=0.)
        np.testing.assert_allclose(f.evaluate(z,True)[:,0],known[:,4],atol=5.e-14,rtol=0.)
        self.assertTrue(all(not a.flags.writeable for a in f.tables))
        np.testing.assert_array_equal(f.tables[-1][20:],np.zeros((2,1)))
        self.assertEqual(f.tables[-1][4,0],.7)
        m.real[0][4,-1] = 1.e-3
        with self.assertRaises(ValueError):
            wt.Rule(m)

    def test_centers_leave_primitives_unchanged(self):
        for name in runs.PLAN['names']:
            a,b = blend.centers.reference(name),blend.centers.shifted(name)
            self.assertEqual(a.p,b.p)
            np.testing.assert_allclose(a.s0.bonds,a.p.anchor_bonds)
            np.testing.assert_allclose((b.s0.bonds-a.s0.bonds)*(1-a.p.beta),
                                       b.c0.consumption-a.c0.consumption,atol=1.e-15)
            self.assertAlmostEqual(b.c0.consumption[1]/a.c0.consumption[1],.5)
            self.assertAlmostEqual(a.c0.consumption[0],b.c0.consumption[0])
            self.assertAlmostEqual(a.c0.consumption[3],b.c0.consumption[3])
            self.assertAlmostEqual(a.c0.spot,b.c0.spot)
            self.assertAlmostEqual(a.c0.q,b.c0.q)
            self.assertAlmostEqual(sum(b.s0.bonds),0.)

    def test_smooth_partition_and_tapes(self):
        w = blend.weight(np.array([1.,.5,.375,.25,0.]),1.,0.)
        np.testing.assert_allclose(w,[0.,0.,.5,1.,1.])
        step = .00001
        for x in [.25,.5]:
            self.assertLess(abs(blend.weight(x+step,1.,0.)-
                                blend.weight(x-step,1.,0.)),6.e-9)
        primary = dict(runs.tapes())
        for code,t in runs.dp.tapes():
            np.testing.assert_array_equal(primary[code],t)
        for code,t in runs.dr.tapes():
            new = primary['constant' if code=='matched' else code]
            np.testing.assert_array_equal(new[:,:t.shape[1]],t)
            self.assertTrue((new[:,69:]==t[:,-1:]).all())
        self.assertEqual(primary['fresh'].shape,(16,120))

    def test_old_failures_and_new_range(self):
        v = review.validate(read(review.OUT))
        old = runs.dr.validate(read(runs.dr.OUT))
        for n,s in v['cases'].items():
            self.assertEqual(s['policy'],old['cases'][n]['policy'])
            self.assertFalse(old['cases'][n]['accepted'])
            for tag in ('constant','turn'):
                self.assertEqual(s['windows'][tag]['first69']['failed'],0)
                self.assertEqual(s['windows'][tag]['first69']['count'],1104)
            self.assertGreater(s['windows']['constant']['full']['failed'],0)
            for tag in ('matched','second','fresh'):
                self.assertEqual(s['windows'][tag]['full']['failed'],0)
        bad = copy.deepcopy(v)
        bad['cases']['pool']['windows']['turn']['full']['peak'] = .01
        with self.assertRaises(ValueError):
            review.validate(bad)

    def test_common_settlement_and_separate_charts(self):
        a,b = model(),model()
        for m in (a,b):
            m.p = SimpleNamespace(beta=.99,ramp_weights=[.3,.6])
            m.c0 = SimpleNamespace(spot=1.,consumption=[1.,.002,.05,.1])
            m.base[6] = 1.
            m.base[16] = 1.
            m.base[12] = -.1
            m.real[0][4,11] = .01
        b.base[12] -= .1
        b.base[13] += .1
        b.base[14:16] = [.012,-.008]
        b.real[0][4,11] = .02
        rule = blend.Dual(wt.Rule(a),wt.Rule(b))
        x = np.tile(a.base,(4,1))
        x[:,0] = [.01,-.02,.03,.01]
        x[:,12] -= np.array([.01,.06,.07,.09])
        x[:,14] += .004
        y,h,_ = rule.adjusted(x)
        for i in range(4):
            direct = blend.directional(rule,x[i])
            np.testing.assert_allclose(np.r_[y[i],h[i]],direct,atol=1.e-13,rtol=0.)
        for k,i in [(0,0),(1,3)]:
            levels,hedges,_ = rule.policies[k].adjusted(x[i:i+1])
            np.testing.assert_allclose(levels[0],y[i],atol=1.e-13,rtol=0.)
            np.testing.assert_allclose(hedges[0],h[i],atol=1.e-13,rtol=0.)

    def test_dual_uses_one_rule_and_retains_terminal_failures(self):
        from scripts.lc_evidence import wealth_tail_dual_check as check
        v = check.validate(read(check.OUT))
        self.assertLess(max(i['max_s'] for i in v['prior'].values()),.5)
        tapes = dict(check.dual.tapes())
        primary = tapes['matched']
        np.testing.assert_array_equal(primary,dict(runs.tapes())['constant'])
        late = np.roll(primary,-4,axis=0)
        np.testing.assert_array_equal(tapes['reverse68'][:,:68],late[:,:68])
        np.testing.assert_array_equal(tapes['reverse68'][:,68:],15-late[:,68:])
        np.testing.assert_array_equal(tapes['random60'][:,:60],late[:,:60])
        for tag,c in v['cases'].items():
            self.assertEqual(c['first69']['failed'],0)
            self.assertEqual(c['summary']['count'],16*96)
            self.assertGreater(c['low'],0)
            self.assertEqual(c['zones']['overlap']['failed'],0)
            if tag!='matched':
                self.assertEqual(c['summary']['failed'],0)
        c = v['cases']['matched']
        self.assertEqual(c['summary']['paths'],[4,5])
        self.assertEqual(c['summary']['failed'],2)
        self.assertEqual(c['summary']['first'],95)
        self.assertEqual(c['zones']['second']['e35_failed'],2)
        self.assertGreater(c['zones']['second']['top']['absolute'],check.PLAN['threshold'])
        self.assertEqual(c['zones']['second']['top']['condition'],'E35.bond_euler_WID[1]')
        bad = copy.deepcopy(v)
        bad['prior']['fresh']['max_s'] = .55
        with self.assertRaises(ValueError):
            check.validate(bad)
        bad = copy.deepcopy(v)
        bad['cases']['matched']['summary']['failed'] = 0
        with self.assertRaises(ValueError):
            check.validate(bad)
