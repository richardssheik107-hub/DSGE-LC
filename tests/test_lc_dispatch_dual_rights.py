"""Private-decision tests use artificial observations or the published aggregates only."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_dual_rights as r
from scripts.lc_evidence.record import read


class Opportunities(unittest.TestCase):
    def test_zero_interior_and_premium(self):
        net = np.array([2.,.65,.01,-.3])
        p = np.ones(4)
        f,t,R,m,grad = r.receipt(p,.4,.5,4.*p,net)
        self.assertEqual(f[0],0.)
        self.assertAlmostEqual(f[1],.35)
        self.assertTrue(np.all(f[2:]>.5))
        self.assertTrue(np.all(t>0.))
        self.assertTrue(np.all(grad<=0.))
        np.testing.assert_allclose(np.minimum(f,p+.4*np.maximum(f-.5,0.)-m),0.,atol=1.e-13)
        np.testing.assert_allclose(t,net+f)
        np.testing.assert_allclose(m*t,.25*R)
        h = 1.e-5
        slope = (r.receipt(p,.4,.5,4.*p,net+h)[3]-r.receipt(p,.4,.5,4.*p,net-h)[3])/(2*h)
        np.testing.assert_allclose(grad,slope,atol=1.e-9)

    def test_envelope_at_flat_price_and_kink(self):
        p = np.ones(1)
        f,t,R,m,s = r.receipt(p,.4,.5,4.*p,.5*p)
        self.assertAlmostEqual(float(f[0]),.5)
        self.assertAlmostEqual(float(m[0]),1.)
        self.assertAlmostEqual(float(t[0]),1.)

    def test_borrowing_dual_is_valid_with_negative_raw_gap(self):
        y = np.ones(r.N)
        p = np.full(r.N,.95)
        c = np.ones(r.N)
        v,debt = r.weights(p,y,c)
        self.assertGreater(v[0],y[0])
        self.assertTrue((debt>=0.).all())
        self.assertTrue((v>0.).all())
        np.testing.assert_allclose(v[:r.D]*p[:r.D],v[1:].reshape(-1,8).sum(1)+debt)

    def test_common_inheritance(self):
        now,nxt = r.incidence()
        balances = np.arange(r.D)+1.
        np.testing.assert_array_equal((nxt@balances)[1:],balances.repeat(8))
        np.testing.assert_array_equal((now@balances)[:r.D],balances)
        self.assertEqual((nxt@balances)[0],0.)
        self.assertEqual(np.max(abs((now@balances)[r.D:])),0.)

    def test_approval_cannot_be_assumed_from_an_invoiced_ton(self):
        b = type('Book',(),{})()
        b.a = .99
        b.contract = np.ones(r.N)
        b.contract_stock = np.zeros(r.N)
        b.contract_stock[1:9] = .25
        b.use = np.ones((r.N,2))
        b.use[1:9,1] -= .25
        b.use[9:73,1] += .25*.99
        result = r.obligations(b)
        self.assertEqual(result['covered'],0)
        self.assertEqual(result['fifo_possible'],4096)
        self.assertAlmostEqual(result['peak'],.0025/5.)
        b.use[9,1] += .0025
        with self.assertRaises(ValueError):
            r.obligations(b)

    def test_private_file_required_and_shapes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            p = Path(d)/'sample.npy'
            ok = np.zeros((r.N,12))
            np.save(p,ok)
            h = r.digest(p)
            np.testing.assert_array_equal(r.read_array(p,h),ok)
            for a in [ok[:-1],ok+1.,ok.astype(np.int64),ok+np.nan]:
                np.save(p,a)
                with self.assertRaises(ValueError):
                    r.read_array(p,h)
                with self.assertRaises(ValueError):
                    r.read_array(p,r.digest(p))

    def test_private_fields_block_publication(self):
        for key in (None,'fixed','obligations','incidence'):
            x = read(r.PUBLIC)
            block = x['cases']['2026-03']
            (block[key] if key else block)['private_note'] = 1.
            with self.assertRaises(ValueError):
                r.verify(x)

    def test_invalid_signs(self):
        for k in ('cash','capacity','kkt','error'):
            x = read(r.PUBLIC)
            row = x['cases']['2026-01']
            (row if k=='cash' else row['obligations' if k=='error' else 'fixed'])[k] = -1.
            with self.assertRaises(ValueError):
                r.verify(x)

    def test_no_treatment_promoted(self):
        z = read(r.PUBLIC)
        self.assertTrue(r.verify(z))
        def count(k):
            return sum(sum(q['incidence'][k]) for q in z['cases'].values())
        self.assertEqual((count('original'),count('fixed'),count('movable')),(894,689,4))
        for k in ('cash','dedicated_upper','lower'):
            x = deepcopy(z)
            row = x['cases']['2026-01']
            if k=='lower':
                row['fixed'][k] = 5.
            else:
                row[k] = 1.
            with self.assertRaises(ValueError):
                r.verify(x)


if __name__=='__main__':
    unittest.main()
