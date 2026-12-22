"""Check source dates, local flexibility and the finite episode bound."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import outage_evidence as ev
from scripts.lc_evidence.record import read


class OutageEvidence(unittest.TestCase):
    def test_source_dates(self):
        seen = {r['key']: r for r in ev.src.SOURCES}
        self.assertEqual(len(seen), 23)
        self.assertEqual(ev.events()['blocks'], 37)
        self.assertEqual(ev.events()['stages']['days'], 56)
        self.assertEqual(round(100*ev.events()['stages']['ratio'], 2), 74.97)
        self.assertGreater(seen['salt']['date'], '2024-05-30')
        self.assertIn('139', seen['tianH']['anchors'])
        self.assertEqual(len(set(x['sha256'] for x in seen.values())), len(seen))

    def test_pools(self):
        self.assertEqual([len(ev.pool(k)) for k in ev.POOLS], [240, 244, 276, 288, 200])
        self.assertTrue(set(ev.pool('april_brine')) < set(ev.pool('carry')))
        self.assertFalse(set(ev.pool('carry')).issubset(ev.pool('april_all')))
        calendar = ev.pool('selected_dates')
        self.assertIn((2, 'sc', 3, 3), calendar)
        self.assertNotIn((2, 'salt', 3, 3), calendar)
        self.assertNotIn((4, 'salt', 1, 2), calendar)
        self.assertNotIn((6, 'mica', 0, 1), calendar)
        self.assertEqual(len(set(calendar)), len(calendar))

    def test_shift_window(self):
        # The earliest notice can precede January of the survey year.
        g = {key: np.repeat(np.arange(11)[:, None], 4, axis=1) for key in ev.st.SCENARIOS}
        labels, y = ev.movements(g, 'selected_dates')
        np.testing.assert_array_equal(y[labels.index((2, 'sc', 3, 3))], np.ones(20))
        np.testing.assert_array_equal(y[labels.index((7, 'mica', 0, 1))], np.tile([0, 0, 0, 1, 1], 4))

    def test_positive_span_not_rank_alone(self):
        x = np.array([[1., 0.], [0., 1.], [-1., -1.]])
        rec = ev.positive_span(x)
        self.assertTrue(rec['full'])
        ev.span_audit(x, rec)
        shifted = x + np.array([3., 0.])
        self.assertEqual(np.linalg.matrix_rank(x), np.linalg.matrix_rank(shifted))
        partial = ev.positive_span(shifted)
        self.assertFalse(partial['full'])
        ev.span_audit(shifted, partial)
        with self.assertRaises(ValueError):
            ev.span_audit(shifted, rec)
        with self.assertRaises(ValueError):
            ev.span_audit(x, partial)

    def test_saved_diagnostics(self):
        v = ev.validate(read(ev.OUT))
        for k in ev.st.PLAN['cases']:
            self.assertTrue(v['geometry'][k]['june_broad']['full'])
            self.assertFalse(v['geometry'][k]['june_dated']['full'])
            self.assertFalse(v['geometry'][k]['april_brine']['full'])
            self.assertTrue(v['geometry'][k]['selected_dates']['full'])
            self.assertEqual(v['single'][k]['triples'], 1204224)
            for unit in ev.PLAN['units']:
                r = v['single'][k]['cases'][unit]
                self.assertGreater(r['distance'], 80*r['radius'])
                self.assertEqual(v['cases'][k]['april_brine']['tests'][unit+'/quantities']['decision'],
                                 'inside')
                self.assertEqual(v['cases'][k]['april_brine']['tests'][unit+'/average']['decision'],
                                 'outside')
        broken = deepcopy(v['sample'])
        broken['quantities']['daily'][2][0] += .02
        with self.assertRaises(ValueError):
            ev.overlap(broken, read(ev.sup.OUT)['sample'])
        v['single'][ev.st.FOCUS]['cases']['daily']['radius'] *= 2
        with self.assertRaises(ValueError):
            ev.validate(v)
