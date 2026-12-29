"""Synthetic lineage and threshold checks for the #802 aggregate."""
import unittest

from scripts.lc_evidence import dispatch_pool_bounds as bounds


def entry(pooled=2., tight=3., low=-3., floor=-2., rows=()):
    return dict(order=dict(pooled=pooled, tight=tight, tol=1.),
                bounds=dict(lower=low, lower_floor=floor, tol=1., floor_conflicts=0),
                addresses=list(rows)+[None]*(64-len(rows)))


def tag(row):
    return bounds.classify(row['order'], row['bounds'])


class TestPoolBounds(unittest.TestCase):
    def test_equality_unresolved(self):
        for x in (-1., 1.):
            result = tag(entry(pooled=x, tight=-1., floor=1.))
            self.assertEqual(result['sign'], 'within')
            self.assertFalse(result['either_out'])

    def test_distinct_sides_and_floor(self):
        left = tag(entry(pooled=-2., tight=-1.1))
        self.assertTrue(left['upper_out'] and left['either_out'])
        self.assertFalse(left['floor_out'])
        self.assertEqual(left['sign'], 'negative')
        right = tag(entry(floor=1.5))
        self.assertTrue(right['floor_out'] and right['either_out'])
        self.assertFalse(right['lower_out'])
        self.assertEqual(right['sign'], 'positive')
        self.assertTrue(tag(entry(low=1.1, floor=1.4))['lower_out'])

    def test_invalid_brackets(self):
        bad = entry()
        bad['bounds']['tol'] = .99
        for r in (bad, entry(low=-1.), entry(low=2.1, floor=3.), entry(floor=float('nan'))):
            with self.assertRaises(ValueError):
                tag(r)

    def test_same_address_same_parent(self):
        a = entry(rows=[(True, False), (False, True), (False, True), (True, True)])
        b = entry(floor=1.1, rows=[(False, True)])
        c = entry(pooled=-2., tight=-1.3, rows=[(False, True), (True, True)])
        r = bounds.tally({'2025-01': [a, b], '2025-02': [c]})
        count = r['addresses']
        self.assertEqual([count[k] for k in bounds.COLUMNS],
                         [192, 7, 3, 6, 2, 1, 4, 4, 3, 3, 2, 3, 1, 0])
        self.assertEqual(r['parents']['new'], 3)
        self.assertEqual(r['parents']['new_joint'], 1)
        self.assertEqual(r['windows']['new'], 2)
        self.assertEqual(r['windows']['new_joint'], 1)
        self.assertEqual(r['order']['either_out'], 2)

    def test_missing_and_corrupt_addresses(self):
        r = entry()
        self.assertEqual(bounds.count_parent(tag(r), r['addresses'])['growth'], 0)
        for rows in ([None]*63, [None]*63+[(1, True)]):
            with self.assertRaises(ValueError):
                bounds.count_parent(tag(r), rows)

    def test_expansion_in_either_month(self):
        for d in ('2024-10', '2024-11', '2025-01', '2025-02'):
            self.assertEqual(bounds.groups(d, [d]),
                             ('all', 'expansion', 'rising', 'rising_expansion'))
        self.assertEqual(bounds.groups('2024-12', []), ('all', 'other'))
        self.assertEqual(bounds.groups('2024-12', ['2024-12'])[-1], 'rising_other')


if __name__ == '__main__':
    unittest.main()
