"""Portable checks for operating lines, plan revisions and paired path accounting."""
from itertools import combinations_with_replacement
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import common_operations as core, common_seven as seven
from scripts.lc_evidence import operating_audit as audit, operating_jets as jets
from scripts.lc_evidence import operating_paths as paths, operating_ratios as ratios
from scripts.lc_evidence import revision_paths as rev, revision_policy as rule


def basis(d):
    return np.array(list(combinations_with_replacement(range(18), d)), dtype=int)


def direct(z, stack):
    return sum(np.prod(z[:, basis(d)], axis=2) @ a.T for d, a in enumerate(stack, 1))


class OperatingSeriesTests(unittest.TestCase):
    def test_economic_digits_and_implicit_risk_power(self):
        jets.check_keys(4)
        with self.assertRaises(ValueError):
            jets.digits(9)
        for d in range(1, 5):
            terms = basis(d)
            np.testing.assert_array_equal(jets.js.indices(d), terms)
            parent, last = jets.rolling(d)
            np.testing.assert_array_equal(basis(d-1)[parent], terms[:, :-1])
            np.testing.assert_array_equal(last, terms[:, -1])
        # Include the largest representable exponent without building the degree-eight grid.
        edge = np.array([[0]*8, [16]*8, [17]*8, [0, 3, 3, 16, 17, 17, 17, 17]])
        np.testing.assert_array_equal(jets.key(edge), [8, 8*9**16, 0, 1+2*9**3+9**16])
        a, b = basis(2), basis(1)
        products = np.sort(np.concatenate([np.repeat(a, len(b), axis=0),
                                            np.tile(b, (len(a), 1))], axis=1))
        loc = jets.js.addresses(2, 1)
        np.testing.assert_array_equal(basis(3)[loc.ravel()], products)

    def test_packed_evaluation_and_risk_slices_match_direct_products(self):
        rng = np.random.default_rng(116)
        m = SimpleNamespace(npositive=20, nu=22)
        m.real = [rng.normal(size=(20, len(basis(d)))) for d in (1, 2, 3)]
        m.hedges = [rng.normal(size=(2, len(basis(d)))) for d in (1, 2)]
        jets.prepare(m)
        self.assertFalse(m.prepared.flags.writeable)
        z = rng.uniform(-.4, .4, (5, 18))
        z[:, -1] = 1.
        expected = np.column_stack([direct(z, m.real), direct(z, m.hedges)])
        np.testing.assert_allclose(ratios.evaluate_table(z, m.prepared, 3), expected,
                                   rtol=0, atol=1e-13)
        # Only the dummy coordinate used for packing stays fixed at one.
        raw = z.copy()
        raw[:, -1] = [-1., -.5, 0., .25, 1.]
        for stack in (m.real, m.hedges):
            n = len(stack)
            packed = np.stack([ratios.pack(ratios.coefficient(stack, 1, n-k, k), n)
                               for k in range(n+1)])
            slices = ratios.evaluate_table(z, packed, n)
            actual = np.sum(slices*raw[:, -1:]**np.arange(n+1), axis=1)
            np.testing.assert_allclose(actual, direct(raw, stack)[:, 1], rtol=0, atol=1e-13)
        with self.assertRaisesRegex(ValueError, 'S7'):
            ratios.numerators(m)

    def test_three_settlements_and_collateral_pair_recovery(self):
        # Artificial coefficients on real state coordinates, independent of any weights file.
        m = rule.Revised(rule.CASE)
        m.base = m.center.copy()
        m.base[14:16] = [.03, -.02]
        m.widths = np.ones(21)
        m.dim, m.k0 = 18, m.K
        linear, quadratic = np.zeros((20, 18)), np.zeros((20, len(basis(2))))
        linear[0, [5, 11, 12]] = [1., .5, -.25]
        linear[4, 0] = .3
        quadratic[4, np.all(basis(2) == [0, 11], axis=1)] = 2.
        m.real, m.hedges = [linear, quadratic], [np.eye(2, 18)]
        jets.prepare(m)
        frozen = ratios.Frozen(m, False)
        x = np.tile(m.base, (66, 1))
        x[:, 0] = np.repeat(np.linspace(-.2, .2, 33), 2)
        x[:, 3] = np.tile([-.01, .01], 33)
        x[:, 9] += .02
        x[:, 14:16] += [.3, -.2]
        x[:, 16] += .02
        for paired in (True, False):
            if not paired:
                x[-1, 0] = -.1  # Different real news in just one pair disables reuse.
            out = frozen(x)
            orig = -.02*m.base[14:16]
            transfers = np.tile(orig, (len(x), 1))
            def spot(t):
                return m.c0.spot*(1 + x[:, 0]*(.3+2*t[:, 0]))
            for _ in range(3):
                transfers = orig + (spot(transfers)-x[:, 16])[:, None]*[.3, -.2]
            gap = transfers - orig - (spot(transfers)-x[:, 16])[:, None]*[.3, -.2]
            dk = .02*m.p.ramp_weights[0]
            q = m.positive_anchor[0]*(1+m.K*dk/(m.K+dk)+transfers @ [.5, -.25])
            np.testing.assert_allclose(out['spot'], spot(transfers), atol=1e-14, rtol=0)
            np.testing.assert_allclose(out['q'], q, atol=1e-14, rtol=0)
            np.testing.assert_allclose(out['settlement_error'], abs(gap).max(1), atol=1e-14, rtol=0)
            np.testing.assert_allclose(out['h'].sum(1), 0., atol=1e-15)
            self.assertTrue(np.all(out['collateral'][::2] != out['collateral'][1::2]))


class OperatingDecisionTests(unittest.TestCase):
    def test_revision_only_with_all_real_news_and_original_costs(self):
        self.assertEqual(rule.CASE, list(jets.sr.designs())[116])
        self.assertEqual(jets.CASE, list(jets.sr.designs())[114])
        for override in (dict(known=[]), dict(known=[0, 1]), dict(ratio=2.)):
            with self.assertRaisesRegex(ValueError, '116'):
                rule.Revised(dict(rule.CASE, **override))
        engine = rule.engine()
        self.assertIsNot(engine.js, jets.js)
        self.assertIsNot(engine.sr.Starts, jets.sr.Starts)
        m = engine.sr.Starts(engine.CASE)
        self.assertEqual(m.before_k, jets.sr.Starts(jets.CASE).k)
        self.assertEqual(m.k, .5*m.before_k)
        x, y = np.tile(m.center, (3, 1)), np.tile(m.positive_anchor, (3, 1))
        x[:, 17] += [.01, 0., -.02]
        y[:, 0] += [-.01, .03, .01]
        z = m.recover(x, y, np.zeros((3, 3)))
        np.testing.assert_allclose(z['revision'], .5*(x[:, 17]+y[:, 0]))
        for err in rev.errors(m, x[:, 17], z).values():
            np.testing.assert_allclose(err, 0., atol=1e-15)
        z['revision'] += .004
        bad = rev.errors(m, x[:, 17], z)
        np.testing.assert_allclose(bad['interim_foc'], .008*m.before_k)
        np.testing.assert_allclose(bad['output_marginal'], .004*m.before_k)
        np.testing.assert_allclose(bad['cost_match'], .004**2*m.before_k)

    def test_incremental_cost_derivatives_in_levels(self):
        m = jets.sr.Starts(jets.CASE)
        x = np.tile(m.center, (2, 1))
        x[:, 20] += [.015, -.02]
        z = dict(q=x[:, 4]+[.005, -.006], j=x[:, 8]+[.002, -.003],
                 active=x[:, 20]+[.003, -.004])
        a = audit.cost(m, x, z)
        def derivative(v):
            original = v.copy()
            v[:] = original + 1e-6
            hi = audit.cost(m, x, z)['extra']
            v[:] = original - 1e-6
            lo = audit.cost(m, x, z)['extra']
            v[:] = original
            return (hi-lo)/2e-6
        for var, target in [(z['q'], a['marginal']), (z['j'], a['charge']),
                            (z['active'], a['effort']+a['adjust']), (x[:, 20], -a['adjust']),
                            (x[:, 6], -a['rent']), (x[:, 9], -m.p.ramp_weights[0]*a['rent'])]:
            np.testing.assert_allclose(derivative(var), target, atol=1e-9, rtol=1e-8)


class OperatingPathTests(unittest.TestCase):
    def test_tapes_reject_missing_duplicate_or_shifted_rows(self):
        tape = core.draw()
        self.assertEqual(tape.shape, (32, 69))
        rows = [dict(path=i, t=t, sign=s, q=1+i*69+t) for (i, t), s in np.ndenumerate(tape)]
        np.testing.assert_array_equal(core.fields(rows[::-1])['q'], np.arange(1, 2209).reshape(32, 69))
        for bad in [rows[1:], rows[:-1]+[rows[0]], rows[:-1]+[dict(rows[-1], sign=-1)]]:
            with self.assertRaises(ValueError):
                core.fields(bad)

    def test_clocks_pooled_covariance_and_physical_accounts(self):
        # Different path drifts and scales distinguish pooling from averaging correlations.
        rng = np.random.default_rng(114)
        dq = rng.normal(size=(3, 68))*np.array([.01, .03, .05])[:, None]+.002
        dp = dq*np.array([-2., .5, .7])[:, None] + rng.normal(scale=.005, size=dq.shape)
        def levels(growth):
            return np.exp(np.column_stack([np.zeros(len(growth)), np.cumsum(growth, axis=1)]))
        q = levels(dq)
        planned, revised = q.copy(), q.copy()
        planned[:, :-1] *= np.exp(.25*dq)
        revised[:, 1:] = q[:, :-1]*np.exp(.75*dq)
        z = dict(q=q, spot=levels(dp), capacity=4*levels(.2*dq), active=2*levels(.6*dq),
                 planned=planned, revision=revised, toll=.4*q, inv=.1*q, earmarked=.2*q,
                 client=.3*q, physical=.6*q)
        report, by_path = core.report(z)
        old, proj = {}, rev.projection(z)
        paths.covariance(old, z)
        def centered(v):
            return v-v.mean(axis=1, keepdims=True)
        y = centered(dq[:, 34:62])
        for i, (clock, p) in enumerate([('now', dp[:, 34:62]), ('lag', dp[:, 33:61])]):
            per = [np.corrcoef(a, b)[0, 1] for a, b in zip(p, y, strict=True)]
            np.testing.assert_allclose(by_path[:, i], per, atol=1e-13)
            pooled = np.corrcoef(centered(p).ravel(), y.ravel())[0, 1]
            s = report[clock]
            self.assertEqual(s['positive'], sum(t > 0 for t in per))
            self.assertAlmostEqual(s['total'], pooled)
            self.assertAlmostEqual(old[clock]['parts']['previous'], .25*pooled)
            self.assertAlmostEqual(proj[clock]['revision'], .5*pooled)
            self.assertAlmostEqual(proj[clock]['updated'], s['plan'])
            self.assertAlmostEqual(s['plan'], .75*pooled)
            self.assertAlmostEqual(s['miss'], .25*pooled)
            self.assertAlmostEqual(s['effective'], .2*pooled)
            self.assertAlmostEqual(s['load'], .8*pooled)
        lag = centered(dp[:, 33:61])
        self.assertAlmostEqual(report['lag_residual'], .25*np.sum(lag*y)/np.sum(y*y))
        self.assertAlmostEqual(proj['D'], report['lag_residual'])
        self.assertAlmostEqual(report['inventory']['physical'], .6)
        self.assertAlmostEqual(report['inventory']['inv'], .1)
        del z['revision']
        self.assertAlmostEqual(core.report(z)[0]['now']['plan'], .25*report['now']['total'])
        for key, share in [('capacity', .2), ('running', .4), ('intensity', .4)]:
            self.assertAlmostEqual(old['window']['parts'][key], share*old['window']['total'])

    def test_prior_failures_are_replayed_including_short_last_batch(self):
        # The first row already passed. Replay must cover all 259 failures in original order.
        rows = [dict(tag='stress', t=i, state=f'[{i}]', path=0, peak=2e-8,
                     valid=str(i == 0)) for i in range(260)]
        sizes = []
        def evaluate(m, f, x):
            sizes.append(len(x))
            return None, [dict(raw={}, binding='condition', peak=1e-8 if i != 1 else 2e-8,
                               floor=float(i != 17), settlement=2e-12 if i == 259 else 0.)
                          for i in x[:, 0]]
        mod = SimpleNamespace(evaluate=evaluate)
        with patch.object(seven, 'earlier', return_value=rows):
            result = seven.prior(None, 'R116', None, None, mod)
            self.assertEqual(sizes, [16]*16+[3])
            self.assertEqual([r['t'] for r in result], list(range(1, 260)))
            self.assertEqual([r['t'] for r in result if not r['valid']], [1, 17, 259])
            rows.pop()
            with self.assertRaisesRegex(ValueError, 'Earlier failures'):
                seven.prior(None, 'R116', None, None, mod)


if __name__ == '__main__':
    unittest.main()
