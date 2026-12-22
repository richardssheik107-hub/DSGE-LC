"""Small independent checks of the shared feed correction. No private data or policy fitting."""
from contextlib import nullcontext
from itertools import combinations_with_replacement
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.linalg import schur

from scripts.lc_evidence import feed_projection_audit as audit

pr, fp = audit.pr, audit.fp
assert_close = np.testing.assert_allclose


def steady_derivatives(engine, jets):
    """Differentiate all 24 control directions twice, today and at the successor.

    Work in the full physical state. At the anchor, derivative of the rational
    capacity coordinate is one, and a new hedge has zero first-order payoff.
    Shock innovations average to zero before this deterministic linearization.
    """
    m = jets.policy
    x = np.tile(m.base, (48, 1)).astype(complex)
    h = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(1)))
    step = 1.e-24
    now, future = np.split(1j*step*np.eye(48), 2, axis=1)
    today = m.recover(x, m.positive_anchor*(1+now), h)
    later = np.einsum('i,aij->aj', m.prob, m.successors(x, today))
    shift = later - m.base
    shift[:, 6] += shift[:, 9:11]@m.p.ramp_weights
    shift[:, 12:14] -= shift[:, 16, None]*m.base[14:16]
    tangent = (shift/m.widths)[:, engine.KEEP] @ m.real[0][:, :-1].T
    child = m.recover(later, m.positive_anchor*(1+tangent+future), h)
    f = {k: v[:, None] for k, v in child.items()}
    residual = m.conditions(x, today, f, True, np.ones(1)).reshape(48, 26)
    rows = np.delete(residual, [11, 12], axis=1)  # omit only portfolio equations
    return np.split(rows.imag.T/step, 2, axis=1)


class ProjectionCoordinates(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for key in fp.PLAN['cases']:
            engine = fp.a.fj.engine(key)
            jet = engine.Jets()  # linearization only
            m = jet.policy
            engine.prepare(m)
            wrapper = fp.a.prior.pa.qp.frozen_class(engine)
            x = m.base + .002*m.widths*np.random.default_rng(24).normal(size=(4, m.ns))
            cls.cases.append((key, engine, jet, wrapper, x))

    def test_B_D_against_conditions(self):
        np.testing.assert_array_equal(fp.KEEP, np.delete(np.arange(26), [11, 12]))
        self.assertEqual({jet.policy.ns for _, _, jet, _, _ in self.cases}, {25, 27})
        for key, e, jet, _, _ in self.cases:
            with self.subTest(case=key):
                b, d = steady_derivatives(e, jet)
                self.assertEqual(jet.b.shape, (24, 24))
                self.assertEqual(jet.d.shape, (24, 24))
                assert_close(jet.b, b, rtol=0., atol=1.e-10)
                assert_close(jet.d, d, rtol=0., atol=1.e-10)

    def test_three_substitutions_and_branch_reduction(self):
        for key, e, jet, wrapper, x in self.cases:
            with self.subTest(case=key):
                m = jet.policy
                f = wrapper(m, False)
                z = f(x)
                states, current, reduced, residual = fp.draw(m, f, x, e.KEEP)
                keep = np.r_[0:3, 4:14, 17:m.ns]
                np.testing.assert_array_equal(e.KEEP, keep)
                diff = x-m.base
                capacity = x[:, 6] + x[:, 9:11]@m.p.ramp_weights
                diff[:, 6] = m.k0*(capacity-m.k0)/capacity
                diff[:, 12:14] += ((m.base[16]-x[:, 16, None])*m.base[14:16]
                                    + (x[:, 14:16]-m.base[14:16])*(z['spot']-x[:, 16])[:, None])
                assert_close(current, (diff/m.widths)[:, keep], rtol=0., atol=1.e-13)
                self.assertEqual(reduced.shape, (4, 8, len(keep)))
                flat = states.reshape(-1, m.ns)
                nxt = f(flat)
                all16 = fp.coordinates(m, flat, nxt['spot'], keep).reshape(4, 16, -1)
                assert_close(np.repeat(reduced, 2, axis=1), all16, rtol=0., atol=1.e-13)
                np.testing.assert_array_equal(m.eps[::2, :3], m.eps[1::2, :3])
                self.assertTrue(np.all(m.eps[::2, 3] == -m.eps[1::2, 3]))
                assert_close(m.prob, np.full(16, 1/16))
                future = {k: v.reshape(4, 16, *v.shape[1:]) for k, v in nxt.items()}
                assert_close(residual, m.conditions(x, z, future, True).reshape(4, 26), atol=1.e-14)
                # Nonlinear regressors must be averaged after evaluating each successor.
                p = np.eye(len(keep), 16)
                eight = pr.basis(reduced.reshape(-1, len(keep))@p).reshape(4, 8, -1)
                sixteen = pr.basis(all16.reshape(-1, len(keep))@p).reshape(4, 16, -1)
                assert_close(eight.mean(1), sixteen.mean(1), atol=1.e-14)
                self.assertGreater(abs(eight.mean(1)-pr.basis(all16.mean(1)@p)).max(), 1.e-8)

    def test_loaded_rule_reuses_spot_during_settlement(self):
        # Mock the receipt only. Exercise the actual wrapper, wealth iteration and frozen evaluation.
        for key, e, jet, wrapper, x in self.cases:
            with self.subTest(case=key):
                m = jet.policy
                proj = np.eye(len(e.KEEP), 16)
                beta = np.zeros((442, 24))
                beta[0, 4], beta[12, 4], beta[1, 23] = 2.e-5, 3.e-5, 1.e-5
                meta = dict(policy='same', key=key, plan=pr.PLAN, correction='hash')
                with (patch.object(fp.a, 'load_policy', return_value=(m, wrapper, 'same')),
                      patch.object(pr, 'read', return_value=meta),
                      patch.object(pr, 'check_hashes'),
                      patch.object(pr, 'digest', return_value='hash'),
                      patch.object(pr.np, 'load', return_value=nullcontext(dict(proj=proj, beta=beta)))):
                    _, f, _ = pr.load_rule(key, Path('fit'), Path('root'))
                self.assertFalse(proj.flags.writeable or beta.flags.writeable)
                base = wrapper(m, False)
                for batch in (x, m.successors(x, f(x)).reshape(-1, m.ns)):
                    value, h, err = f.adjusted(batch)
                    self.assertLess(abs(err).max(), 1.e-12)
                    inputs = fp.coordinates(m, batch, value[:, 4], e.KEEP)
                    z = np.column_stack([inputs, np.ones(len(batch))])
                    current = base.evaluate(z)
                    change = pr.basis(inputs@proj)@beta
                    assert_close(value/m.positive_anchor-1, current[:, :24]+change, atol=1.e-12)
                    assert_close(f.evaluate(z, True)[:, 0], f.evaluate(z)[:, 4], atol=1.e-14)
                    assert_close(h[:, :2]-m.base[14:16], current[:, 24:], atol=1.e-13)


class ProjectionAlgebra(TestCase):
    def test_tapes_are_disjoint_after_burn(self):
        train = fp.tapes()
        self.assertEqual(train.shape, (64, 96))
        np.testing.assert_array_equal(train[:32] + train[32:], 15)
        self.assertEqual(len(np.unique(train, axis=0)), 64)
        self.assertEqual((train.shape[1]-pr.PLAN['burn'])*train.shape[0], 5632)
        self.assertEqual(set(fp.PLAN['reserved']), {fp.a.PLAN['seed'], fp.a.PLAN['second_seed'], 202612231506})
        self.assertEqual(len(set([fp.PLAN['seed'], pr.PLAN['seed'], *fp.PLAN['reserved']])), 5)
        tests = dict(audit.tapes())
        self.assertEqual({k: a.shape for k, a in tests.items()},
                         dict(impact=(16, 1), matched=(32, 69), second=(8, 69), holdout=(16, 96)))
        # The support necessarily overlaps. Check actual contiguous histories, even
        # after forgetting the fourth (slack collateral) innovation in each draw.
        def subpaths(t):
            w = np.lib.stride_tricks.sliding_window_view(t // 2, 8, axis=1)
            return {tuple(r) for r in w.reshape(-1, 8)}
        sample = subpaths(train)
        for tag in ('matched', 'second', 'holdout'):
            self.assertFalse(sample.intersection(subpaths(tests[tag])))

    def test_directions_and_basis(self):
        rng = np.random.default_rng(312)
        x = rng.normal(size=(150, 23))*np.linspace(.1, 4, 23)
        g = rng.normal(size=(24, 24))
        p = pr.directions(x, g)
        q = x@p
        assert_close(q.T@q/len(x), np.eye(16), atol=1.e-12)
        chosen = x@g[[8, 9, 17, 4], :-1].T
        assert_close(q[:, :4]@(q[:, :4].T@chosen)/len(q), chosen, atol=1.e-11)
        raw = q[:8].copy()
        reference = [np.ones(len(raw))]
        for degree, d in enumerate((16, 12, 9, 6, 4), 1):
            for powers in combinations_with_replacement(range(d), degree):
                reference.append(np.prod(raw[:, powers], axis=1))
        actual = pr.basis(raw)
        self.assertEqual(actual.shape, (8, 442))
        assert_close(actual, np.column_stack(reference), atol=1.e-14)
        np.testing.assert_array_equal(raw, q[:8])

    def test_complex_schur_against_direct_column_lstsq(self):
        rng = np.random.default_rng(112)
        x, y = rng.normal(size=(2, 19, 5))
        b = np.array([[1., .1, .4], [.2, 2., -.2], [.6, .3, 1.1]])
        l = np.array([[.75, .6, .1], [-.15, .75, .4], [0., 0., -.3]])
        d = -b@l
        h, q = schur(-np.linalg.solve(b, d).T, output='complex')
        self.assertGreater(np.max(abs(h.diagonal().imag)), .1)
        for exact in [True, False]:
            coef = rng.normal(size=(5, 3))
            r = -(x@coef)@b.T-(y@coef)@d.T
            if not exact:
                r += rng.normal(size=r.shape)
            actual, metrics = pr.correction(x, y, r, b, d)
            expected = np.empty_like(coef, dtype=complex)
            target = -np.linalg.solve(b, r.T).T@q
            for i in range(3):
                # No SVD preprocessing and no normal equations for this full-rank example.
                rhs = target[:, i] + y@expected[:, :i]@h[:i, i]
                expected[:, i] = np.linalg.lstsq(x-h[i, i]*y, rhs, rcond=None)[0]
            assert_close(actual, (expected@q.conj().T).real, rtol=0., atol=1.e-12)
            gap = r + x@actual@b.T + y@actual@d.T
            self.assertAlmostEqual(metrics['after'], abs(gap).max())
            self.assertAlmostEqual(metrics['rms_out'], np.sqrt((gap*gap).mean()))
            if exact:
                assert_close(actual, coef, atol=1.e-12)
                self.assertLess(metrics['imaginary'], 1.e-11)
            else:
                self.assertGreater(metrics['imaginary'], 1.e-7)

    def test_svd_rank_cut(self):
        x = np.array([[1., 1.], [0., 1.e-10], [0., 0.]])
        result, info = pr.correction(x, x*.2, np.ones((3, 1)), np.eye(1), np.zeros((1, 1)))
        self.assertEqual(info['rank'], 1)
        assert_close(result[:1], result[1:], atol=1.e-12)
        with self.assertRaises(ValueError):
            pr.correction(x*0, x, np.ones((3, 1)), np.eye(1), np.zeros((1, 1)))

    def test_triangular_step_is_not_joint_least_squares(self):
        # The squared loss is a^2+b^2+(1-a)^2. The first column alone chooses a=0.
        x = np.array([[1.], [0.]])
        y = np.array([[0.], [1.]])
        b = np.eye(2)
        d = np.array([[0., 0.], [-1., 0.]])
        r = np.array([[0., 0.], [0., 1.]])
        result, _ = pr.correction(x, y, r, b, d)
        assert_close(result, np.zeros((1, 2)), atol=1.e-14)
        matrix = np.kron(b, x) + np.kron(d, y)
        joint = np.linalg.lstsq(matrix, -r.ravel(order='F'), rcond=None)[0]
        assert_close(joint, [.5, 0.], atol=1.e-14)
