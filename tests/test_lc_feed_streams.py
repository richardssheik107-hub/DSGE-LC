"""Paired sign-stream and covariance accounting checks without private trajectories."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import feed_streams as fs, feed_stream_read as readout

SUBSETS = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
close = np.testing.assert_allclose


def contrasts(x):
    """Repeated two-cell averages/differences, without the Walsh matrix."""
    coefficients = []
    for subset in SUBSETS:
        a = x.reshape(-1, 2, 2, 2, x.shape[-1])
        for i in range(3):
            a = (a[:, 1] + (-1 if i in subset else 1)*a[:, 0]) / 2.
        coefficients.append(a)
    return np.stack(coefficients)


def centre(x):
    return x - x.mean(axis=-1, keepdims=True)


class SignStreams(TestCase):
    def test_physical_signs(self):
        # Decode signs from the model's innovation kernel. Do not reuse XOR masks.
        model = fs.ft.a.fj
        signs = np.asarray([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        np.testing.assert_array_equal(signs, fs.PLAN['order'])
        np.testing.assert_array_equal(signs, fs.SIGNS)
        self.assertEqual(fs.PLAN['groups'], [[0], [1], [2, 3]])
        self.assertEqual(set(fs.RULES), set(model.CASES))
        for key, case in model.CASES.items():
            m = model.model(case)
            self.assertEqual(fs.RULES[key], 'projection' if key.startswith('same_all') else 'T6')
            self.assertEqual(tuple(m.p.shock_names), ('z_omega', 'z_m', 'z_pj', 'z_kappa'))
            self.assertEqual(tuple(m.p.shock_scales), (.0025, .01, .01, .01))
            self.assertEqual((m.now, m.later, m.end, m.tau), (.25, .5, .25, .5))
            np.testing.assert_array_equal(m.prob, np.full(16, 1./16))
            kernel = 2*np.array([list(s) for s in map('{:04b}'.format, range(16))], int)-1
            np.testing.assert_array_equal(m.eps, kernel)
        generated = list(fs.tapes())
        self.assertEqual(fs.PLAN['seeds'], [202612236101, 202612236102])
        self.assertEqual([k for k, _ in generated], [f'{s}_{i}' for s in fs.PLAN['seeds'] for i in (0, 4)])
        panel = np.vstack([a for _, a in generated])
        bases = np.vstack([np.random.default_rng(s).integers(16, size=(8, 69)) for s in fs.PLAN['seeds']])
        self.assertTrue(all(t.shape == (32, 69) for _, t in generated))
        self.assertEqual(np.unique(panel//2, axis=0).shape, (128, 69))
        expected = kernel[bases][:, None]*signs[None, :, None, [0, 1, 2, 2]]
        np.testing.assert_array_equal(kernel[panel].reshape(16, 8, 69, 4), expected)
        np.testing.assert_array_equal(panel[7::8], bases)
        # Every mother-month exhausts the first three signs. The fourth is
        # coupled with the third, not a fourth independent contrast.
        cube = panel.reshape(16, 8, 69)
        np.testing.assert_array_equal(np.sort(cube//2, axis=1), np.broadcast_to(np.arange(8)[None, :, None], cube.shape))
        self.assertEqual(set(np.bincount(panel.ravel())), {542, 562})

    def test_odd_and_even_modes(self):
        label, tape = next(fs.tapes())
        self.assertEqual(label, '202612236101_0')
        # Constant sign flips of an entire stream preserve products of two
        # dates in that stream, or the paired investment/collateral product.
        raw = 2*((tape[:, :, None] >> np.arange(3, -1, -1)) % 2)-1
        a, b, c, k = np.moveaxis(raw, -1, 0)
        for i, v in [(0, a[:, 1:]*a[:, :-1]), (0, c*k), (1, a), (2, b), (3, k),
                     (4, a*b), (5, a*c), (6, b*c), (7, a*b*k)]:
            x = centre(v)
            coeff = readout.modes(x)
            close(coeff, contrasts(x), rtol=0, atol=1.e-14)
            close(np.delete(coeff, i, axis=0), 0., atol=1.e-14)
            close(8*np.sum(coeff[i]**2), np.sum(x*x), rtol=1.e-14)


def panel():
    """Two synthetic cubes. Include zero net changes with nonzero changes in parts."""
    from types import SimpleNamespace
    m = SimpleNamespace(late=.25, tau=.375, e=.375, loss=.75, share=.125, charge_store=.01)
    rng = np.random.default_rng(1701)
    shape = (16, 12)
    z = {k: rng.uniform(.8, 1.2, shape) for k in ('spot', 'forward', 'planned', 'c', 'inv', 'q_sc', 'q_salt')}
    z['charge'] = rng.uniform(-.2, .2, shape)
    z['U'] = rng.uniform(0., .2, shape)
    z['q'] = rng.uniform(3., 5., shape)
    z['q'][:, 4] = z['q'][:, 3]
    z['q_mica'] = z['q'] - z['q_sc'] - z['q_salt']
    x = np.zeros((*shape, 25))
    x[:, 1:, 5] = z['c'][:, :-1]
    x[:, 0, 5] = 1.
    x[:, 1:, 17] = z['planned'][:, :-1]
    z['due_next'] = .75*z['c'] + .25*x[:, :, 5]
    x[:, 1:, 19] = z['due_next'][:, :-1]
    x[:, 0, 19] = 1.
    z['due'] = x[:, :, 19]
    held = z['due_next']/2.
    z['inv'][:, 5:7] = 2.-held[:, 5:7]
    x[:, 1:, 18] = z['inv'][:, :-1]
    x[:, 0, 18] = 1.
    z['client'], z['earmarked'] = .375*held, .625*held
    z['physical'] = z['inv']+held
    z['batch_new'] = .625*z['due']+held
    z['toll'], z['committed_own'] = .375*z['batch_new'], .625*z['batch_new']
    z['unassigned'] = z['q']-z['batch_new']
    z['ds'] = z['q']+.75*x[:, :, 18]-z['batch_new']-z['inv']
    z['physical_delivery'] = z['ds']+z['due']
    z['point_price'] = z['spot']+.375*z['charge']
    z['advance_price'] = z['point_price']-.125*z['U']+.01
    z['premium'] = z['spot']*.02
    z['forecast'] = z['forward']+z['premium']
    return m, z, x


class Accounting(TestCase):
    def test_release_totals_and_dates(self):
        from scipy.special import exprel
        m, z, x = panel()
        self.assertLess(max(readout.ledger(m, z, x).values()), 1.e-12)
        with self.assertRaises(ValueError):
            readout.ledger(m, dict(z, client=z['U']), x)
        u = readout.series(m, z, [2, 11])
        dt = np.arange(2, 11)
        def change(k, t):
            return z[k][:, t]-z[k][:, t-1]
        for key, level, lag in [('p', 'spot', 0), ('q', 'q', 0), ('s', 'physical', 0),
                                ('c', 'c', 0), ('free', 'inv', 0), ('lock', 'earmarked', 0),
                                ('point', 'point_price', 0), ('advance', 'advance_price', 0),
                                ('plan', 'planned', 0), ('future_q', 'q', 1), ('ahead', 'spot', 1)]:
            close(u[key], centre(np.diff(np.log(z[level]))[:, dt-1+lag]), atol=1.e-14)
        close(u['basis'], centre((np.log(z['forward'])-np.log(z['spot']))[:, dt]), atol=1.e-14)
        for key, parts in [('physical', ('inv', 'earmarked', 'client')),
                           ('q', ('toll', 'unassigned', 'committed_own', 'q_sc', 'q_mica', 'q_salt'))]:
            a, b = z[key][:, dt], z[key][:, dt-1]
            self.assertTrue(np.any(a == b))
            logmean = b * exprel(np.log(a)-np.log(b))
            for name in parts:
                close(u[name], centre(change(name, dt)/logmean), atol=1.e-14)
            if key == 'physical':
                close(u['latest'], centre(.375*change('c', dt)/logmean), atol=1.e-14)
                close(u['previous'], centre(.125*change('c', dt-1)/logmean), atol=1.e-14)
                # Different ownership fractions, identical growth in both locked buckets.
                close(u['client']*5, u['earmarked']*3, atol=1.e-14)
            else:
                scheduled = change('planned', dt-1)
                close(u['inherited'], centre(scheduled/logmean), atol=1.e-14)
                close(u['deviation'], centre((a-b-scheduled)/logmean), atol=1.e-14)

    def test_signed_cross_products(self):
        m, z, _ = panel()
        values = readout.series(m, z, [2, 11])
        result = readout.attribute(values)
        self.assertEqual([tuple(x) for x in readout.WHICH], SUBSETS)
        for label, (a, b) in readout.PAIRS.items():
            x, y = values[a], values[b]
            raw = np.corrcoef(x.ravel(), y.ravel())[0, 1]
            total = result['pairs'][label]
            close(total['cor'], raw, atol=1.e-14)
            def weights(component):
                xy = (contrasts(x)*contrasts(component)).mean(axis=(1, 2))
                return xy / np.sqrt((x*x).mean()*(y*y).mean())
            close(total['modes'], weights(y), atol=1.e-14)
            close(sum(total['modes']), raw, atol=1.e-14)
            for name, parts in result['blocks'].items():
                if name.split('_')[0] != label:
                    continue
                for k, block in parts.items():
                    close(block, weights(values[k]), atol=1.e-14)
                close(np.sum(list(parts.values()), axis=0), total['modes'], atol=1.e-14)
        self.assertLess(min(result['pairs']['pq']['modes']), 0.)
        self.assertGreater(max(result['pairs']['pq']['modes']), 0.)
        with self.assertRaises(ValueError):
            readout.modes(values['p'][:-1])
        with self.assertRaises(ValueError):
            readout.attribute(dict(values, q=np.zeros_like(values['q'])))
