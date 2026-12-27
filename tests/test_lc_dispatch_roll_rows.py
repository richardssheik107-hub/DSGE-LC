"""#619. Synthetic paired dynamic residuals, without historical inputs."""
import copy
import json
import math
import unittest

from scripts.lc_evidence import dispatch_roll_rows as rows


def pair(sign=1, passed=(True, True)):
    return [dict(sign=sign-i, passed=flag, raw_rows=[0.]*32, scaled_rows=[0.]*32,
                 failed={}, bad={}, maxima={}, minima={}) for i, flag in enumerate(passed)]


class RollRows(unittest.TestCase):
    def test_dynamic_coordinates_and_each_single_row(self):
        expected = ('static',)*3 + ('production', 'production', 'contract') + ('bond',)*4
        expected += ('futures',)*3 + ('production',)*6 + ('inventory', 'contract')
        expected += ('production',)*5 + ('capacity',)*6
        self.assertEqual(sorted(i for g in rows.GROUPS.values() for i in g), list(range(32)))
        batch = []
        for i, name in enumerate(expected):
            check = pair(2*(i % 8)+1, (False, False))
            check[0]['raw_rows'][i] = -2.
            check[1]['raw_rows'][i] = 4.
            check[0]['scaled_rows'][i] = -3.
            batch.append(check)
            self.assertEqual(rows.summarize([check])['raw']['groups'][name]['peak_abs'], 4.)
        stats = rows.summarize(batch)
        self.assertEqual(stats['pairs'], 32)
        self.assertEqual(stats['verdict_disagreement_pairs'], 0)
        for scale, peak in [('raw', 4.), ('scaled', 3.)]:
            result = stats[scale]
            self.assertEqual(result['over_pairs'], 32)
            self.assertEqual(result['peak_abs'], peak)
            self.assertEqual(result['row_over_pairs'],
                             {str(i): 1 for i in (5, 7, 10, 11, 12, 18, 19, 20)})
            for name, group in result['groups'].items():
                n = expected.count(name)
                self.assertEqual(group, dict(peak_abs=peak, over_pairs=n, unique_largest_pairs=n))

    def test_same_pair_cross_group_tie_and_strict_cutoff(self):
        a, b, c = pair(15, (True, False)), pair(3, (False, False)), pair()
        a[1]['raw_rows'][7] = -1.e-8
        a[1]['scaled_rows'][5] = -2.e-8
        a[0]['scaled_rows'][20] = 2.e-8
        b[0]['raw_rows'][10] = math.nextafter(1.e-8, math.inf)
        b[1]['raw_rows'][19] = -b[0]['raw_rows'][10]
        b[1]['raw_rows'][11] = b[0]['raw_rows'][10]
        b[1]['scaled_rows'][12] = -3.e-8
        b[1]['scaled_rows'][18] = 4.e-8
        batch = [a, b, c]
        before = copy.deepcopy(batch)
        stats = rows.summarize(batch)
        self.assertEqual(before, batch)
        self.assertEqual(stats['threshold'], 1.e-8)
        raw, scaled = stats['raw'], stats['scaled']
        self.assertEqual(raw['over_pairs'], 1)
        self.assertEqual(raw['groups']['bond'], dict(peak_abs=1.e-8, over_pairs=0, unique_largest_pairs=1))
        self.assertEqual(raw['groups']['futures']['over_pairs'], 1)
        self.assertEqual(raw['groups']['inventory']['over_pairs'], 1)
        self.assertEqual(raw['tied_largest_pairs'], 1)
        self.assertEqual(raw['zero_peak_pairs'], 1)
        self.assertEqual(scaled['over_pairs'], 2)
        self.assertEqual(scaled['tied_largest_pairs'], 0)
        self.assertEqual(scaled['groups']['contract']['unique_largest_pairs'], 1)
        self.assertEqual(scaled['groups']['production']['unique_largest_pairs'], 1)
        self.assertEqual(scaled['groups']['futures']['unique_largest_pairs'], 0)

    def test_verdict_is_external_and_metadata_stays_private(self):
        a, b = pair(), pair(5, (False, True))
        b[0]['bad']['margin'] = -2.
        b[0]['maxima']['raw'] = 123.
        b[0]['private'] = object()
        result = rows.summarize([a, b])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result['verdict_disagreement_pairs'], 1)
        self.assertEqual(result['raw']['zero_peak_pairs'], 2)
        self.assertEqual(result['raw']['peak_abs'], 0.)
        self.assertEqual(result['scaled']['over_pairs'], 0)
        self.assertNotIn('private', json.dumps(result))
        blank = rows.summarize([])
        self.assertEqual(blank['pairs'], 0)
        self.assertIsNone(blank['raw']['peak_abs'])
        self.assertIsNone(blank['scaled']['groups']['static']['peak_abs'])

    def test_reject_missing_nonfinite_or_mispaired_vectors(self):
        for bad in (pair()[:1], pair()[::-1], pair(17), pair(4), pair(3, (1, True)), None):
            with self.assertRaises(ValueError):
                rows.summarize([bad])
        for field in ('raw_rows', 'scaled_rows'):
            for value in [None, [0.]*31, [0.]*33, [math.nan]*32, [math.inf]*32, [True]*32]:
                bad = pair()
                bad[1][field] = value
                with self.assertRaises(ValueError):
                    rows.summarize([bad])
