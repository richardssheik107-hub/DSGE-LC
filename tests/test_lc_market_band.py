"""Portable checks for closed return rectangles and the dates used by market_band."""
import io
import unittest
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import market_band as band
from scripts.lc_evidence.record import read


def brute_force(y, lo, hi):
    """Integer toy ranges fit [-12,12]. Endpoints and minimax midpoints lie on this grid."""
    shifts = np.arange(-12., 12.5, .5)
    gaps = []
    for d in range(2):
        deficits = []
        for s in shifts:
            left = min(y[d])+s
            right = max(y[d])+s
            deficits.append([max(0., a-right, left-b) for a, b in zip(lo[d], hi[d], strict=True)])
        gaps.append(np.array(deficits))
    x, z = (v == 0 for v in gaps)
    zero = np.where(shifts == 0)[0].item()
    joint = max(np.count_nonzero(p & q) for p in x for q in z)
    return dict(zero=[int(h[zero].sum()) for h in (x, z)],
                zero_joint=int((x[zero] & z[zero]).sum()),
                shifted=[int(h.sum(1).max()) for h in (x, z)], shifted_joint=joint,
                worst=[g[zero].max() for g in gaps], minimax=[g.max(1).min() for g in gaps]), (
                    np.stack(gaps)[:, zero])


class JointRectangles(unittest.TestCase):
    def test_exact_touch_on_two_different_left_endpoints(self):
        # Only (1, 2) covers everyone. Neither date has that lower-left corner.
        y = np.zeros((2, 1))
        low = np.array([[0., 1.], [2., 0.]])
        high = np.array([[1., 3.], [4., 2.]])
        stats, gap = band.coverage(y, low, high)
        self.assertEqual(stats['shifted_joint'], 2)
        self.assertEqual(stats['zero_joint'], 0)
        self.assertEqual(stats['minimax'], [0., 0.])
        np.testing.assert_array_equal(gap, low)
        low[0, 1] = np.nextafter(1., 2.)
        split, _ = band.coverage(y, low, high)
        self.assertEqual(split['shifted_joint'], 1)
        self.assertGreater(split['minimax'][0], 0.)

    def test_single_common_pair_not_two_marginal_counts(self):
        y = np.zeros((2, 1))
        points = np.array([[1., 1., 5., 5.], [1., 5., 1., 5.]])
        s, _ = band.coverage(y, points, points)
        self.assertEqual(s['shifted'], [2, 2])
        self.assertEqual(s['shifted_joint'], 1)
        self.assertEqual(s['minimax'], [2., 2.])
        self.assertEqual(s['worst'], [5., 5.])
        # Different marginal extrema can be combined only in the outer rectangle.
        y = np.array([[0., 2.], [2., 0.]])
        origin = np.zeros((2, 1))
        s, _ = band.coverage(y, origin, origin)
        self.assertFalse(np.any(np.all(y == 0, axis=0)))
        self.assertEqual(s['zero_joint'], 1)

    def test_exhaustive_shift_pairs_and_minimax_on_small_grids(self):
        rng = np.random.default_rng(271604)
        for n in (1, 2, 4, 7, 12, 27):
            for m in (1, 3, 8):
                y = rng.integers(-3, 4, (2, m)).astype(float)
                low = rng.integers(-5, 6, (2, n)).astype(float)
                high = low+rng.integers(0, 4, (2, n))
                expected, distances = brute_force(y, low, high)
                observed, errors = band.coverage(y, low, high)
                for key, val in expected.items():
                    self.assertEqual(observed[key], val, (n, m, key))
                np.testing.assert_array_equal(errors, distances)
                self.assertEqual(observed['n'], m)

    def test_invalid_support(self):
        a = np.zeros((2, 4))
        for vals in ((a[:, :0], a, a), (a+np.nan, a, a), (a, a+1, a), (a, a, a[:, :-1])):
            with self.assertRaises(ValueError):
                band.coverage(*vals)


class MarketDates(unittest.TestCase):
    def test_level_bands_use_opposite_adjacent_endpoints(self):
        t = np.arange(36, 64)
        lo = t**2-.5*t
        hi = t**2+.75*t
        p = np.arange(37, 64)/100
        left, right = band.market((lo, hi), p)
        np.testing.assert_array_equal(left[0], p)
        np.testing.assert_array_equal(right[0], p)
        for j in range(27):
            changes = [b[j+1]-a[j] for a in (lo, hi) for b in (lo, hi)]
            self.assertEqual((left[1, j], right[1, j]), (min(changes), max(changes)))
        for levels, prices in [((lo[:-1], hi[:-1]), p), ((lo, hi), p[:-1]), ((hi, lo), p)]:
            with self.assertRaises(ValueError):
                band.market(levels, prices)

    def test_run_selects_contemporaneous_quotes_and_the_27_original_changes(self):
        # Retain public counts but supply deterministic artificial values. Capture
        # the would-be private table in memory, with no external data or writes.
        la = band.scales.ray.w.la
        reference = read(band.OUT)
        base = Path('unused')
        n = band.PLAN['ordinary']
        extra = 64200-n
        t = np.arange(28.)
        prices = {r: (t[1:]+100*r, t[:-1]-1000.) for r in (0, 1)}
        with ExitStack() as stack:
            def mock(obj, key, **kw):
                return stack.enter_context(patch.object(obj, key, **kw))
            mock(band, 'private_directory')
            mock(la, 'inputs', return_value=None)
            ledger = mock(la, 'ledger', return_value=((t**2, t**2), []))
            mock(la, 'price_clocks', return_value=prices)
            mock(band, 'ordinary', return_value=np.zeros((2, n)))
            mock(band, 'stress', side_effect=lambda e, k, v: (
                np.zeros((2, extra)), reference['models'][k]['ledger']))
            end = mock(band, 'finish', side_effect=lambda out, v, tables: tables['shortfall.csv'])
            stack.enter_context(redirect_stdout(io.StringIO()))
            rows = band.run(base, base, base)
            ledger.assert_called_once_with(None, 5, .5)
            end.assert_called_once()
        self.assertEqual(len(rows), 2*2*2*27)
        for name in ('O114', 'R116'):
            for rule in (0, 1):
                for scope in ('ordinary', 'expanded'):
                    seq = [r for r in rows if (r['name'], r['rule'], r['scope']) == (name, rule, scope)]
                    self.assertEqual([r['index'] for r in seq], list(range(37, 64)))
                    np.testing.assert_array_equal([r['price'] for r in seq], prices[rule][0])
                    np.testing.assert_array_equal([r['output'] for r in seq], np.diff(t**2))

    def test_branch_changes_use_the_parent_and_history_changes_stay_on_path(self):
        # The fork array has many current alternatives, all measured against
        # the inherited parent, never against the preceding sign in the file.
        name = 'O114'
        archive = read(band.hp.OUT)['cases'][name]
        i, t, sign = np.indices((32, 28, 16))
        growth = (sign-8)*.001+t*.0001+i*.00001
        parent = {'spot': 3.+i+t, 'q': 80.+2*i+t}
        fork = {'spot': parent['spot']*np.exp(growth), 'q': parent['q']*np.exp(-2*growth)}
        expected = [np.stack([growth.ravel(), -2*growth.ravel()])]

        def histories(header, label, folder, j):
            self.assertEqual(label, name)
            path, date = np.indices((8, 69))
            rate = (j+1)*.0001+path*.0002
            x = {'spot': (path+1)*np.exp(rate*date), 'q': (j+1)*np.exp(-rate*date)}
            expected.append(np.stack([rate[:, 1:].ravel(), -rate[:, 1:].ravel()]))
            return x, archive['records'][j]

        with ExitStack() as stack:
            stack.enter_context(patch.object(band.cond, 'read_archive', return_value={}))
            stack.enter_context(patch.object(band.cond, 'gather',
                                             return_value=(fork, parent, None, {'complete': True})))
            stack.enter_context(patch.object(band, 'digest', return_value=archive['archive']))
            stack.enter_context(patch.object(band, 'read', side_effect=lambda p:
                                             {} if p.name == 'audit.json' else read(p)))
            stack.enter_context(patch.object(band.hp, 'block', side_effect=histories))
            observed = band.ordinary(Path('unused'), name)
        self.assertEqual(observed.shape, (2, 23040))
        np.testing.assert_allclose(observed, np.hstack(expected), atol=2.e-15, rtol=0.)

    def test_stress_prefixes_keep_path_multiplicity_and_failed_rows(self):
        # One common origin, then separate continuations. Neither an inter-path
        # difference nor a synthetic successor after the failed state is allowed.
        csv = ('t,spot,q,paths,valid\n0,2,4,"[0, 1]",True\n'
               '1,4,8,[0],True\n1,1,1,[1],False\n2,4,2,[0],True\n')
        g = dict(digest='toy', distinct=4, attempted=5, failures=1, stopped=1)
        report = {'cases': {'test': {'groups': {'toy': g}}}}
        with patch.object(band, 'digest', return_value='toy'), patch.object(
                Path, 'open', return_value=io.StringIO(csv)):
            x, ledger = band.stress(Path('unused'), 'test', report)
        np.testing.assert_allclose(x, np.log([[2., .5, 1.], [2., .25, .25]]))
        self.assertEqual(ledger, dict(attempted=5, failed=1, stopped=1))
        with patch.object(band, 'digest', return_value='toy'), patch.object(
                Path, 'open', return_value=io.StringIO(csv.replace('2,4,2', '3,4,2'))):
            with self.assertRaises(ValueError):
                band.stress(Path('unused'), 'test', report)


class PublishedBands(unittest.TestCase):
    def test_coverage_and_common_market_span(self):
        v = band.validate(read(band.OUT))
        self.assertEqual(band.cond.PLAN['design']['dates'], [35, 63])
        origins = sum(len(tape) for _, tape in band.audit.design().values())
        self.assertEqual(origins, 592)
        implied = {}
        for name in ('O114', 'R116'):
            model = v['models'][name]
            self.assertEqual(model['ledger'], dict(attempted=41752, failed=0, stopped=0))
            for quote in model['quotes']:
                rule = quote['rule']
                for scope, n in [('ordinary', 32*28*16+16*8*68), ('expanded', 64200)]:
                    h = quote[scope]
                    self.assertEqual(h['n'], n)
                    self.assertEqual(h['zero'], [3 if rule == 0 else 1, 1])
                    self.assertEqual(h['zero_joint'], 0)
                    self.assertEqual(h['shifted'], [3 if scope == 'ordinary' else 5, 4])
                    self.assertEqual(h['shifted_joint'], 2)
                    for i in (0, 1):
                        low, high = h['minimum'][i], h['maximum'][i]
                        self.assertTrue(low < 0 < high)
                        self.assertGreater(h['minimax'][i], 0)
                        # Twice the optimal residual plus the simulated span
                        # must recover the same market separation for every pool.
                        key = ('P', rule) if i == 0 else ('Q',)
                        span = 2*h['minimax'][i]+high-low
                        self.assertAlmostEqual(implied.setdefault(key, span), span, places=12)
                        self.assertLessEqual(quote['expanded']['minimum'][i], low)
                        self.assertGreaterEqual(quote['expanded']['maximum'][i], high)
                        self.assertLessEqual(quote['expanded']['worst'][i], h['worst'][i])
        self.assertGreater(implied['P', 1], implied['P', 0])
        self.assertAlmostEqual(v['models']['O114']['quotes'][0]['expanded']['minimax'][0],
                               .382436285, places=8)

    def test_reject_changed_ledger_coverage_or_joint_count(self):
        v = read(band.OUT)
        for key, value in [('n', 64201), ('shifted_joint', 5), ('zero_joint', 2)]:
            bad = deepcopy(v)
            bad['models']['R116']['quotes'][0]['expanded'][key] = value
            with self.assertRaises(ValueError):
                band.validate(bad)
        bad = deepcopy(v)
        bad['models']['O114']['ledger']['attempted'] -= 1
        with self.assertRaises(ValueError):
            band.validate(bad)


if __name__ == '__main__':
    unittest.main()
