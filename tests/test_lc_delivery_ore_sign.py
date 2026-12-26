import unittest

from scripts.lc_evidence import delivery_ore_sign as review


def dispatch_table(signed, lower, uncertain=0):
    n = len(signed)
    mask = [[8 * parent + child < n for child in range(8)] for parent in range(8)]
    return {
        'fixed_salt_child': {
            'counts': {'compatible': n, 'uncertain': uncertain, 'separated': 64 - n - uncertain}
        },
        'wedge': {'mask': mask, 'signed': signed, 'lower': lower, 'eligible': n},
    }


def quote(ending='2025-01-10', change='0.123'):
    return {
        'month': '2025-02', 'previous': '2025-01', 'cutoff': '2025-02-01',
        'left': '2025-01', 'right': ending[:7],
        'dates': '|'.join([f'2025-01-{i:02d}' for i in range(1, 10)] + [ending]),
        'bulletin': '2025-02-07', 'quote': '2025-02-12', 'ore_change': change,
    }


class DeliveryOreSignTests(unittest.TestCase):
    def test_all_physical_compatible_wedges_must_share_a_robust_direction(self):
        self.assertEqual(review.wedge_direction(dispatch_table([.4, .2], [.3, .1])), 'higher')
        self.assertEqual(review.wedge_direction(dispatch_table([-.4, -.2], [.3, .1])), 'lower')
        self.assertEqual(review.wedge_direction(dispatch_table([-.4, .2], [.3, .1])), 'mixed_edges')
        self.assertEqual(review.wedge_direction(dispatch_table([.4, .2], [.3, review.EPS])),
                         'zero_in_interval')
        self.assertEqual(review.wedge_direction(dispatch_table([.4], [.3], uncertain=1)),
                         'uncertain_edge')
        self.assertEqual(review.wedge_direction(dispatch_table([], [])), 'no_compatible_edge')

    def test_compatible_wedges_cannot_be_silently_omitted(self):
        table = dispatch_table([.4, .2], [.3, .1])
        table['wedge']['mask'][0][1] = False
        with self.assertRaisesRegex(ValueError, 'every compatible edge'):
            review.wedge_direction(table)
        table = dispatch_table([.4], [.5])
        with self.assertRaisesRegex(ValueError, 'wedge endpoints'):
            review.wedge_direction(table)

    def test_clock_cutoffs_exclude_the_cutoff_day(self):
        self.assertEqual(review.clock_window(quote(), 'calendar', '2025-02')[1], 'higher')
        self.assertEqual(review.clock_window(quote('2025-02-06'), 'announcement', '2025-02')[1],
                         'higher')
        with self.assertRaisesRegex(ValueError, 'strictly before'):
            review.clock_window(quote('2025-02-01'), 'calendar', '2025-02')
        with self.assertRaisesRegex(ValueError, 'strictly before'):
            review.clock_window(quote('2025-02-07'), 'announcement', '2025-02')
        row = dict(quote('2025-02-05'), quote='2025-02-05')
        with self.assertRaisesRegex(ValueError, 'strictly before'):
            review.clock_window(row, 'announcement', '2025-02')

    def test_zero_and_missing_signal_keep_separate_status(self):
        self.assertEqual(review.clock_window(quote(change='0'), 'calendar', '2025-02')[1],
                         'zero_signal')
        self.assertEqual(review.clock_window(quote(change=''), 'calendar', '2025-02')[1],
                         'missing_signal')
        row = dict(quote(), dates='')
        self.assertEqual(review.clock_window(row, 'calendar', '2025-02'), (None, 'missing_window'))

    def test_identical_real_windows_and_target_months_are_deduplicated(self):
        baseline = {'m1': 'higher', 'm2': 'lower', 'm3': 'zero_in_interval'}
        calendar = {'m1': (('a',), 'higher'), 'm2': (('b',), 'lower')}
        announcement = {'m1': (('a',), 'higher'), 'm2': (('c',), 'higher'),
                        'm3': (None, 'missing_window')}
        directions = {'r1': {'m1': 'higher', 'm2': 'lower', 'm3': 'uncertain_edge'},
                      'r2': {'m1': 'higher', 'm2': 'higher', 'm3': 'lower'}}
        result = review.summarize({'calendar': calendar, 'announcement': announcement},
                                  directions, baseline)
        self.assertEqual(result['target_months'], 3)
        self.assertEqual(result['available_unique_target_months'], 2)
        self.assertEqual(result['distinct_quote_windows'], 3)
        self.assertEqual(result['same_window_both_clocks'], 1)
        consensus = result['unique_target_months']
        self.assertEqual(consensus['wedge_direction'], {'higher': 1, 'disagreeing_policies': 1,
                                                         'unresolved_policy': 1})
        self.assertEqual(consensus['clocks']['calendar']['same_sample'],
                         {'n': 1, 'wedge': {'same': 1}, 'inverse_q': {'same': 1}})
        self.assertEqual(consensus['clocks']['calendar']['inverse_q'],
                         {'same': 2, 'unavailable': 1})

    def test_output_interval_includes_equality_and_tolerance(self):
        self.assertEqual(review.interval_sign(review.EPS, 1), 'zero_in_interval')
        self.assertEqual(review.interval_sign(-1, -review.EPS), 'zero_in_interval')
        self.assertEqual(review.interval_sign(-1, -2 * review.EPS), 'lower')


if __name__ == '__main__':
    unittest.main()
