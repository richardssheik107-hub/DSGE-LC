"""Synthetic history flips versus conditional signs. No policies or archived paths."""
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import conditional_channels as ch
from scripts.lc_evidence import history_components as hc, history_pairs as hp


EPS = np.array(list(product((-1, 1), repeat=4)))


def center(v):
    return v-v.mean(axis=2, keepdims=True)


def panel():
    # Opposite price slopes and unequal quantity scales make the ratio of pooled
    # moments distinct from the average of individually normalized correlations.
    d, m = np.array(hp.PLAN['masks']).T[:2, :, None]
    t = np.arange(68)
    scale = np.array([.01, .03])[:, None, None]
    q = scale*(np.cos(.4*t) + .3*d*np.sin(.5*t) + .2*m)
    p = q*np.array([3., -4.])[:, None, None]+.001*d
    def levels(growth):
        return np.exp(np.concatenate([np.zeros_like(growth[:, :, :1]),
                                      np.cumsum(growth, axis=2)], axis=2))
    output = levels(q)
    plan, revision = output.copy(), output.copy()
    plan[:, :, :-1] *= np.exp(.2*q)
    revision[:, :, 1:] = output[:, :, :-1]*np.exp(.65*q)
    z = dict(spot=levels(p), q=output, toll=.4*output, own=.6*output,
             capacity=4*levels(.1*q), active=2*levels(.4*q), planned=plan, revision=revision)
    return z, p, q


class HistoryMaskTests(unittest.TestCase):
    def test_common_random_numbers_are_whole_history_flips(self):
        self.assertEqual((hp.PLAN['seed'], hp.PLAN['seeds'], hp.PLAN['horizon']), (202612206301, 16, 69))
        random = np.random.default_rng(202612206301).integers(16, size=(16, 69))
        signs = hp.tapes(EPS)
        self.assertEqual(signs.shape, (16, 8, 69))
        np.testing.assert_array_equal(signs[:, 0], random)
        masks = np.array([(*bits, 1) for bits in product((1, -1), repeat=3)])
        for j, mask in enumerate(masks):
            np.testing.assert_array_equal(EPS[signs[:, j]], EPS[random]*mask)
        # Reusing the experiment across policies must restart the local RNG.
        for _ in hp.PLAN['models']:
            np.testing.assert_array_equal(hp.tapes(EPS.copy()), signs)
        with self.assertRaises(ValueError):
            hp.tapes(np.vstack([EPS[:-1], EPS[0]]))

    def test_each_parity_including_even_and_three_way(self):
        d, m, i, _ = np.asarray(hp.PLAN['masks']).T
        basis = np.stack([np.ones(8), d, m, d*m, i, d*i, m*i, d*m*i])
        names = ['even', 'demand', 'material', 'demand_material', 'investment',
                 'demand_investment', 'material_investment', 'all']
        self.assertEqual(hc.PLAN['order'], names)
        np.testing.assert_array_equal(hc.transform(hp.PLAN['masks']), basis)
        a, b = np.arange(1, 9), np.array([-2, 3, 1, 5, -1, -4, 6, -3])
        wave = np.array([-1., 1., 1., -1.])*np.array([1., 2.])[:, None, None]
        # Mask- and group-specific time constants must disappear before projection.
        fixed = np.arange(16).reshape(2, 8, 1)
        x = wave*(a@basis)[:, None]+fixed
        y = wave*(b@basis)[:, None]-3*fixed
        report = hc.parts(x, y, 17.)
        np.testing.assert_allclose([report[k] for k in names], 2.5*a*b/17)
        self.assertAlmostEqual(report['total'], 2.5*(a@b)/17)
        self.assertAlmostEqual(report['total'], np.mean(center(x)*center(y))/17)
        invalid = np.array(hp.PLAN['masks'])
        invalid[0, 3] = -1
        with self.assertRaises(ValueError):
            hc.transform(invalid)
        with self.assertRaises(ValueError):
            hc.transform(np.ones((8, 4)))

    def test_constant_across_time_is_not_constant_across_current_signs(self):
        wave = np.array([-1., 1., 1., -1.])
        x = wave+2*np.array(hp.PLAN['masks'])[None, :, 0, None]
        whole = hc.parts(x, x, 1.)
        self.assertEqual((whole['even'], whole['demand'], whole['total']), (1., 0., 1.))
        v = wave[None, :, None]+2*EPS[None, :, 0]
        now = ch.parts(v, v, EPS, 1.)
        self.assertEqual((now['history'], now['demand'], now['total']), (1., 4., 5.))


class HistoryAccountingTests(unittest.TestCase):
    def test_declared_windows_price_lags_and_production_clocks(self):
        z, p, q = panel()
        self.assertEqual(hc.PLAN['windows'], [[35, 63], [37, 64]])
        for lo, hi in hc.PLAN['windows']:
            now, lag, v = hc.changes(z, lo, hi)
            np.testing.assert_allclose(now, p[:, :, lo-1:hi-1], atol=1e-14)
            np.testing.assert_allclose(lag, p[:, :, lo-2:hi-2], atol=1e-14)
            target = q[:, :, lo-1:hi-1]
            shares = dict(output=1., planned=.2, revision=.45, execution=.35, capacity=.1,
                          utilization=.9, run=.3, intensity=.6, toll=.4, own=.6)
            for k, share in shares.items():
                np.testing.assert_allclose(v[k], target*share, atol=1e-14, err_msg=k)
        del z['revision']
        _, _, v = hc.changes(z, 35, 63)
        np.testing.assert_array_equal(v['revision'], 0.)
        np.testing.assert_allclose(v['execution'], .8*v['output'], atol=1e-14)

    def test_level_transfers_cancel_when_no_net_change(self):
        q = np.full((1, 8, 4), 2.)
        toll = np.broadcast_to([.8, .7, 1.2, .6], q.shape)
        z = dict(q=q, spot=q, planned=q, capacity=q, toll=toll, own=q-toll)
        _, _, v = hc.changes(z, 2, 4)
        np.testing.assert_allclose(v['toll'], np.diff(toll[:, :, 1:])/2.)
        np.testing.assert_allclose(v['own'], -v['toll'])
        np.testing.assert_array_equal(v['output'], 0.)

    def test_component_denominator_and_serial_normalization(self):
        z, _, _ = panel()
        report = hc.account(z, 35, 63)
        p, lag, v = hc.changes(z, 35, 63)
        p, lag, y = center(p), center(lag), center(v['output'])
        for key, price in [('current', p), ('lag', lag)]:
            den = np.linalg.norm(price)*np.linalg.norm(y)
            for k, value in v.items():
                self.assertAlmostEqual(report[key][k]['total'], np.sum(price*center(value))/den)
        pooled = np.sum(p*y)/(np.linalg.norm(p)*np.linalg.norm(y))
        self.assertGreater(abs(pooled), .5)  # Per-group correlations +1 and -1 average to zero.
        self.assertAlmostEqual(report['current']['output']['total'], pooled)
        self.assertAlmostEqual(report['capacity_ratio'], .1)
        self.assertAlmostEqual(report['serial']['total'], np.sum(p*lag)/np.sum(y*y))
        self.assertGreater(report['serial']['total'], 1.)  # This quantity is not an autocorrelation.

    def test_conditional_denominators_and_predetermined_price(self):
        h = np.array([-1., 1., -1., 1.])[None, :, None]*.01
        d = EPS[None, :, 0]*.01
        p, q = h+2*d, .5*h+3*d
        one = np.ones_like(p)
        old = dict(q=one, own=.6*one, toll=.4*one, spot=one, capacity=2*one)
        z = dict(q=np.exp(q), own=.6*np.exp(q), toll=.4*np.exp(q), spot=np.exp(p),
                 prior=np.exp(.25*h)*one, revised=np.exp(.5*h)*one, capacity=2*one,
                 previous=one, older=np.exp(-2*h)*one)
        report = ch.decompose(z, old, EPS)
        now, lag = report['current'], report['prior_price']
        den = np.sqrt(5*9.25)
        self.assertAlmostEqual(now['output']['history'], .5/den)
        self.assertAlmostEqual(now['output']['demand'], 6/den)
        self.assertAlmostEqual(now['toll']['total'], .4*6.5/den)
        self.assertAlmostEqual(now['initial']['history'], .25/den)
        self.assertAlmostEqual(lag['output']['total'], .5/np.sqrt(9.25))
        self.assertAlmostEqual(lag['output']['demand'], 0.)
        self.assertAlmostEqual(report['variance']['output']['demand'], 9/9.25)


class HistoryArchiveTests(unittest.TestCase):
    def test_path_sign_state_bridge_and_failed_bundle(self):
        tape = hp.tapes(EPS)[0]
        rho = np.array([.1, .3, .4, .5])
        scales = np.array([.01, .02, .03, .04])
        base = np.zeros(20)
        stats = dict(passed=552, requested=552, attempted=552, peak=1e-10,
                     minimum_slack=.01, settlement=0.)
        header = dict(eps=EPS, base=base, scales=scales, rho=rho, tapes=[tape],
                      blocks=[dict(sha256='synthetic', summary=stats)])
        records = []
        for j in range(8):
            x = base.copy()
            for t, s in enumerate(tape[j]):
                x[:4] = rho*x[:4]+EPS[s]*scales
                q = 1.+.01*t
                records.append(dict(path=j, t=t, sign=s, tag='history', state=json.dumps(x.tolist()),
                                    q=q, own=.6*q, toll=.4*q, planned=q+.03, capacity=3., spot=1.,
                                    physical=.3, inv=.1, client=.1, earmarked=.1, valid='True',
                                    peak=1e-10, floor=.01, settlement=0., raw='{"gap": 1e-10}', error=''))
                x[[4, 17, 18]] = q, q+.03, .1
        def load():
            with patch.object(hc, 'rows', return_value=records):
                return hc.block(header, 'R26', Path('.'), 0)
        self.assertEqual(load()[1]['bridge'], 0.)
        correct = records[1]
        records[1] = dict(correct, sign=(correct['sign']+1)%16)
        with self.assertRaisesRegex(ValueError, 'IDs'):
            load()
        y = json.loads(correct['state'])
        y[17] = 1.
        records[1] = dict(correct, state=json.dumps(y))
        with self.assertRaisesRegex(ValueError, 'Accounting'):
            load()
        records[1] = dict(correct, valid='False', floor=-.01)
        stats['passed'] = 551
        self.assertIsNone(load()[0])  # No dropping just the failed sign.

    def test_mc_error_uses_independent_histories_and_missing_group_blocks_summary(self):
        z, _, _ = panel()
        groups = [{k: v[i%2] for k, v in z.items()} for i in range(16)]
        header = dict(plan=hp.PLAN, model='R116', policy='demo', blocks=[dict(id=i) for i in range(16)],
                      eps=EPS, tapes=hp.tapes(EPS).tolist())
        def load():
            table = []
            with patch.object(hc, 'read', return_value=header), patch.object(hc, 'check_hashes'), \
                    patch.object(hc, 'digest', return_value='synthetic'), \
                    patch.object(hc, 'block', side_effect=[(v, {}) for v in groups]):
                r = hc.gather(Path('.'), 'R116', dict(policy='demo'), table)
            return r, table
        r, table = load()
        self.assertEqual(len(table), 32)  # Two windows over 16 independent bundles.
        for w in r['windows'].values():
            d = w['distribution']['total']
            self.assertEqual(d['above'], 8)
            self.assertAlmostEqual(d['mean'], 0.)
            self.assertAlmostEqual(d['mc_se_mean'], 1/np.sqrt(15))
            self.assertLess(w['current']['output']['total'], -.5)
            self.assertEqual(w['prefix'][-1], w['current']['output'])
        groups[-1] = None
        failed, table = load()
        self.assertFalse(failed['complete'])
        self.assertNotIn('windows', failed)
        self.assertEqual(table, [])


if __name__ == '__main__':
    unittest.main()
