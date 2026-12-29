"""Portable controls for #783. All months and log quotes below are synthetic."""
import json
import unittest

from scripts.lc_evidence import dispatch_gap_timing as timing


def quotes():
    return [dict(kind='rank', quote='close', key=str(i), month='2024-12',
                 current=f'2024-12-{i:02d}', previous=f'2024-11-{i:02d}',
                 contract='LC2501', spot=str(s), old_spot=str(p), future=str(f),
                 range_ok='True', inflation='1')
            for i, s, p, f in ((9, 10, 1, 17), (10, 11, 2, 19), (11, 12, 3, 13))]


def signed():
    return dict(center=[1, 0, 0, 2], target_error=[7, 0, 0, 6],
                model_signs=[[-1, 0, 0, -1], [1, 0, 0, -1], [-1, 0, 0, 1]],
                strict={'rows': {'spot+basis': 0}}, relaxed={'rows': {'spot+basis': 0}})


def evaluate(table, source=None):
    return timing.month_result(timing.panel(table), '2024-12', source or signed())[0]


class GapTimingTests(unittest.TestCase):
    def test_disjoint_gap_and_independent_lower_endpoints(self):
        z = evaluate(quotes())
        self.assertEqual(z['contract'], 'LC2501')
        self.assertEqual(z['errors'], dict(frozen=[7., 6.], gap=[6., 3.],
                                           lower=[5., 3.], aux=[6., 4.]))
        # A single current spot cannot give both independent lower endpoints.
        self.assertGreater(min(17-3-1-1-2, 19-3-1-1-2), sum(z['errors']['lower']))
        self.assertTrue(z['miss']['relaxed']['lower'])

    def test_quote_eleven_not_filled(self):
        z = evaluate(quotes()[:2])
        self.assertIsNone(z['errors']['gap'])
        self.assertIsNone(z['miss']['strict']['lower'])
        self.assertTrue(z['miss']['strict']['aux'])
        public, private = timing.summarize({'2024-12': z}, 0.)
        self.assertEqual(public['strict']['lower']['n'], 0)
        self.assertEqual(public['strict']['aux']['n'], 1)
        self.assertEqual(private['missing'], [['2024-12', 11]])
        self.assertEqual(private['strict_dates'], ['2024-12'])
        self.assertEqual(private['relaxed_dates'], ['2024-12'])
        self.assertEqual(private['survive_dates'], [])
        self.assertNotIn('2024-12', json.dumps(public, allow_nan=False))

    def test_lower_loss_is_not_a_recovered_quote(self):
        table = quotes()
        table[2]['old_spot'] = '9'
        z = evaluate(table)
        self.assertTrue(z['miss']['strict']['gap'])
        self.assertFalse(z['miss']['strict']['lower'])
        self.assertTrue(z['miss']['strict']['aux'])
        public, private = timing.summarize({'2024-12': z}, 0.)
        self.assertEqual(public['strict']['lower']['recovered_or_ambiguous'], 1)
        self.assertFalse(private['survive_dates'])

    def test_strict_and_relaxed_survivor_lists(self):
        table = quotes()
        table[0]['future'] = '14.005'
        older = evaluate(table)
        newer = evaluate(quotes())
        public, private = timing.summarize({'2024-11': older, '2024-12': newer}, 0.)
        self.assertEqual(public['strict']['lower']['persistent'], 2)
        self.assertEqual(public['relaxed']['lower']['persistent'], 1)
        self.assertEqual(private['survive_dates'], ['2024-12'])
        self.assertEqual(private['relaxed_dates'], ['2024-11', '2024-12'])

    def test_present_positive_pair_and_sign_audit(self):
        source = signed()
        source['model_signs'].append([1, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, 'address counts'):
            evaluate(quotes(), source)
        for mode in timing.BANDS:
            source[mode]['rows']['spot+basis'] = 1
        self.assertFalse(evaluate(quotes(), source)['miss']['strict']['lower'])
        source['model_signs'].pop(0)
        with self.assertRaisesRegex(ValueError, 'positive pair'):
            evaluate(quotes(), source)

    def test_no_roll_or_fallback(self):
        for field, value in [('contract', 'LC2412'), ('range_ok', 'False'),
                             ('previous', '2024-10-09'), ('inflation', '0')]:
            table = quotes()
            table[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(table)
        for table in (quotes()[1:], quotes()+quotes()[:1]):
            with self.assertRaises(ValueError):
                evaluate(table)
        table = quotes()
        table[1]['future'] = '18'
        with self.assertRaisesRegex(ValueError, 'original errors'):
            evaluate(table)


if __name__ == '__main__':
    unittest.main()
