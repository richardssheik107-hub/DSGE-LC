"""Independent calendar, normalization and archive tests. Uses no private inputs."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import operating_markets as markets


class OperatingMarkets(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(60891)
        # Deliberately unequal drift and scale. Stacking levels or averaging
        # normalized path correlations would give different answers.
        t = np.arange(69)
        self.z = {}
        for k, level in [('spot', 8), ('q', 1), ('active', 2), ('capacity', 4)]:
            shocks = rng.normal(size=(3, 69)) * np.array([.001, .003, .009])[:, None]
            drift = np.array([.003, -.002, .001])[:, None] * t
            self.z[k] = level * np.exp(drift + np.cumsum(shocks, axis=1))

    def test_actual_calendars_with_previous_price_and_separate_centering(self):
        bounds = markets.targets()
        for name, start, end in [('three', 37, 63), ('national', 35, 62)]:
            r, paths = markets.window(self.z, start, end, bounds[name])
            self.assertEqual(r['changes'], end-start+1)
            covs = []
            for i, path in enumerate(paths):
                def delta(k, shift=0):
                    a = self.z[k][i]
                    return np.array([np.log(a[j-shift]/a[j-shift-1]) for j in range(start, end+1)])
                p, lag, q = delta('spot'), delta('spot', 1), delta('q')
                k, a = delta('capacity'), delta('active')
                covs.append(np.cov([p, lag, q, k, a-k, q-a], ddof=1))
                self.assertAlmostEqual(path['Q_sd'], np.std(q, ddof=1))
                self.assertAlmostEqual(path['P'], np.std(p)/np.std(q))
                self.assertAlmostEqual(path['now_Q'], np.corrcoef(p, q)[0, 1])
                self.assertAlmostEqual(path['lag_Q'], np.corrcoef(lag, q)[0, 1])
                self.assertAlmostEqual(path['cov'], np.cov(p, lag)[0, 1]/np.var(q, ddof=1))
                self.assertAlmostEqual(path['autocorr'], np.corrcoef(p, lag)[0, 1])
            c = np.mean(covs, axis=0)
            x = r['pooled']
            self.assertAlmostEqual(x['P'], np.sqrt(c[0, 0]/c[2, 2]))
            self.assertAlmostEqual(x['cov'], c[0, 1]/c[2, 2])
            self.assertAlmostEqual(x['lag_Q'], c[1, 2]/np.sqrt(c[1, 1]*c[2, 2]))
            for j, field in [(3, 'now_K'), (4, 'now_U'), (5, 'now_load')]:
                self.assertAlmostEqual(x[field], c[0, j]/np.sqrt(c[0, 0]*c[2, 2]))
            scores = [u['now_Q'] for u in paths]
            self.assertAlmostEqual(r['dispersion']['now_Q']['sd'], np.std(scores, ddof=1))
            self.assertNotAlmostEqual(x['now_Q'], np.mean(scores))
            self.assertNotAlmostEqual(x['cov'], x['autocorr'])

    def test_window_endpoints_and_missing_active_series(self):
        z = {k: v.copy() for k, v in self.z.items() if k != 'active'}
        _, base = markets.covariances(z, 37, 63)
        z['q'][:, 35] *= 4
        z['spot'][:, 34] *= 5
        z['spot'][:, 64] *= 2
        fields, unchanged = markets.covariances(z, 37, 63)
        self.assertNotIn('U', fields)
        self.assertNotIn('load', fields)
        np.testing.assert_array_equal(unchanged, base)
        z['spot'][:, 35] *= 5
        _, changed = markets.covariances(z, 37, 63)
        self.assertFalse(np.array_equal(changed[:, 1, 1], base[:, 1, 1]))
        np.testing.assert_array_equal(changed[:, 0, 0], base[:, 0, 0])
        z['q'][:, 63] *= 2
        _, last = markets.covariances(z, 37, 63)
        self.assertFalse(np.array_equal(last[:, 2, 2], base[:, 2, 2]))

    def test_public_targets_do_not_mix_denominators_or_windows(self):
        t = markets.targets()
        self.assertAlmostEqual(t['national']['now_Q'][0], .4290307316038061)
        self.assertAlmostEqual(t['national']['lag_Q'][0], .41096726337464107)
        self.assertNotIn('K', t['national'])
        self.assertNotIn('cov', t['national'])
        self.assertAlmostEqual(t['three']['cov'][0], .48636887006408885)
        self.assertAlmostEqual(t['three']['K'][1], .19842313465712388)
        self.assertAlmostEqual(t['three']['P'][0], 1.331432878217109)
        self.assertNotIn('U', t['three'])

    def test_invalid_archive_cannot_silently_shrink_the_sample(self):
        tape = np.array([[4, 11]])
        rows = [dict(tag='fresh', path=0, t=t, sign=s, valid='True', error='', floor=1,
                     peak=1e-8, settlement=1e-12, spot=1+t, q=1, active=2, capacity=3)
                for t, s in enumerate(tape[0])]
        z = markets.panel([dict(tag='stress'), *reversed(rows)], tape, True)
        np.testing.assert_array_equal(z['spot'], [[1, 2]])
        for values in [rows[:1], [*rows, rows[0]]]:
            with self.assertRaises(ValueError):
                markets.panel(values, tape, True)
        for key, value in [('valid', 'False'), ('peak', 1.01e-8), ('settlement', -2e-12),
                           ('active', 3), ('capacity', np.nan), ('q', 0), ('sign', 2)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                markets.panel([dict(rows[0], **{key: value}), rows[1]], tape, True)

    def test_combined_table_does_not_fill_missing_line_choices(self):
        def archive(e, name):
            z = {k: v[np.arange(32) % len(v)] for k, v in self.z.items()
                 if name != 'R26' or k != 'active'}
            labels, covs = markets.covariances(z, 35, 62)
            v = markets.metrics(labels, covs.mean(0))
            previous = dict(now=dict(total=v['now_Q'], ratio=v['P']), price_ratio=v['P'],
                            lag=dict(total=v['lag_Q']))
            return z, dict(fresh=2208), previous
        with (patch.object(markets, 'archive', side_effect=archive),
              patch.object(markets, 'private_directory'),
              patch.object(markets, 'finish', side_effect=lambda folder, data, files: (data, files)),
              patch('builtins.print')):
            result, files = markets.run(None, None)
        rows = files['path_scores.csv']
        self.assertEqual(len(rows), 3*32*2)
        self.assertTrue(all((r['now_U'] == '') == (r['case'] == 'R26') for r in rows))
        result['cases']['O114']['windows']['three']['pooled']['lag_U'] += 1
        with self.assertRaises(ValueError):
            markets.validate(result)

    def test_undefined_and_inconsistent_scores_are_rejected(self):
        names, covs = markets.covariances(self.z, 37, 63)
        with self.assertRaises(ValueError):
            markets.metrics(names, np.zeros_like(covs[0]))
        v = markets.metrics(names, covs[0])
        for k in ['cov', 'now_K', 'lag_load', 'P_sd', 'offset_K']:
            with self.subTest(k=k), self.assertRaises(ValueError):
                markets.identities(dict(v, **{k: v[k]+1e-4}), True)


if __name__ == '__main__':
    unittest.main()
