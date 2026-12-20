"""Small synthetic witnesses for the operating switch recount. No policy files required."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import operating_switch_check as check
from scripts.lc_evidence.record import read


class OperatingSwitchCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, _, cls.schema = check.model('R116')
        cls.m.base = cls.m.center.copy()
        cls.tape = np.array([[1, 3], [1, 7]])
        # Constant choices produce a consistent ledger. Use controlled residual
        # values to exercise each archive decision without solving any policy.
        anchor = cls.m.base.copy()
        anchor[:4] += cls.m.eps[1]*cls.m.p.shock_scales
        cls.root, cls.children = cls.point(anchor, 0, 1, [0, 1])
        cls.left, _ = cls.point(cls.children[3], 1, 3, [0])
        cls.right, _ = cls.point(cls.children[7], 1, 7, [1])

    @classmethod
    def point(cls, x, t, sign, paths):
        m = cls.m
        z = m.recover(x[None], m.positive_anchor[None].copy(), np.zeros((1, 3)))
        values = {k: str(float(z[k][0])) for k in [*check.fields('R116'), 'chosen']}
        raw = dict.fromkeys(sorted(cls.schema), 0.)
        raw['activation'] = 1e-10
        row = dict(t=str(t), paths=json.dumps(paths), sign=str(sign), state=json.dumps(x.tolist()),
                   cause='', valid='True', peak='1e-10', binding='activation', floor='.0001',
                   inventory='0.', settlement='0.', resource='0.', raw=json.dumps(raw), **values)
        return row, m.successors(x[None], z)[0]

    def scan(self, rows, tape=None):
        witnesses = []
        summary, details = check.recount(self.m, 'R116', self.schema, 'toy', 1,
                                         self.tape if tape is None else tape, rows, witnesses)
        return summary, details, witnesses

    def test_tapes_and_condition_sets(self):
        groups = check.design()
        self.assertEqual(list(groups), check.source.PLAN['groups'])
        self.assertEqual(sum(t.size for _, t in groups.values()), 41752)
        np.testing.assert_array_equal(groups['new_0'][1], groups['new_1.5'][1])
        triples = groups['triples'][1]
        self.assertEqual(triples.shape, (512, 69))
        self.assertEqual(len(set(map(tuple, triples[:, ::23]))), 512)
        self.assertTrue(np.all(triples % 2 == 1))
        _, _, baseline = check.model('O114')
        self.assertEqual(len(baseline), 473)
        self.assertEqual(len(self.schema), 484)
        self.assertLess(baseline, self.schema)

    def test_reuse_and_all_excess_including_nonbinding(self):
        raw = json.loads(self.root['raw'])
        raw.update(activation=-2e-8, settlement=2e-12, stock_interior=1.5e-8)
        failed = dict(self.root, raw=json.dumps(raw), peak='2e-8', inventory='1.5e-8',
                      settlement='2e-12', cause='activation', valid='False')
        a, b, failures = self.scan([failed, self.left, self.right])
        self.assertEqual((a['requested'], a['attempted'], a['distinct']), (4, 4, 3))
        self.assertEqual((a['failures'], a['failed_nodes'], a['failed_paths']), (2, 1, 2))
        self.assertEqual(a['reasons'], {'activation': 2})
        self.assertEqual(b['excess'], dict(activation=2, settlement=2, stock_interior=2))
        self.assertEqual(b['excess_nodes'], dict(activation=1, settlement=1, stock_interior=1))
        self.assertEqual(b['first_times'], {'0': 2})
        self.assertEqual(len(failures), 1)
        self.assertLess(b['flow'], 1e-12)
        self.assertLess(b['bridge'], 1e-12)

    def test_only_domain_stops_leave_unvisited_periods(self):
        raw = dict(message='domain', successors=self.children.tolist(), stocks=[-.02]*16, minimum=-.02)
        row = dict(self.root, raw=json.dumps(raw), cause='domain', binding='domain', valid='False',
                   **dict.fromkeys(check.LABELS, ''))
        a, b, failures = self.scan([row])
        self.assertEqual((a['stopped'], a['missed'], a['first'], a['peak']), (2, 2, 0, None))
        self.assertEqual((len(failures), b['checked_nodes'], b['stop_times']), (1, 0, {'0': 2}))
        with self.assertRaises(ValueError):
            self.scan([row, self.left, self.right])
        raw['successors'][8][19] += .001
        with self.assertRaises(ValueError):
            self.scan([dict(row, raw=json.dumps(raw))])

    def test_all_thresholds_and_complete_residual_dictionary(self):
        raw = json.loads(self.root['raw'])
        raw.update(activation=1e-8, settlement=1e-12)
        limit = dict(self.root, raw=json.dumps(raw), settlement='1e-12', peak='1e-8')
        self.assertEqual(check.decision(limit, self.schema)[0], '')
        self.assertEqual(check.decision(dict(limit, floor='0', cause='margin', valid='False'),
                                        self.schema)[0], 'margin')
        raw['settlement'] = 1.0001e-12
        bad = dict(limit, raw=json.dumps(raw), settlement='1.0001e-12', cause='settlement', valid='False')
        self.assertEqual(check.decision(bad, self.schema)[0], 'settlement')
        del raw['next_charge']
        for changed in (dict(limit, raw=json.dumps(raw)), dict(limit, inventory='1'),
                        dict(limit, peak='0'), dict(limit, binding='stock_interior'),
                        dict(limit, floor='nan'), dict(limit, cause='domain'),
                        dict(limit, raw=limit['raw'][:-1]+', "activation": 1e-8}')):
            with self.assertRaises(ValueError):
                check.decision(changed, self.schema)

    def test_prefix_schedule_and_ownership(self):
        for rows in ([self.root], [self.root, self.left, self.left, self.right],
                     [dict(self.root, paths='[0]'), self.left, self.right],
                     [self.root, self.left, dict(self.right, sign='3')],
                     [self.root, self.left, dict(self.right, t='2')],
                     [self.root, self.left, dict(self.right, chosen='0')]):
            with self.assertRaises(ValueError):
                self.scan(rows)
        # Keeping total physical stock fixed cannot mask reclassification.
        changed = dict(self.root, client=str(float(self.root['client'])+.001),
                       earmarked=str(float(self.root['earmarked'])-.001))
        with self.assertRaises(ValueError):
            self.scan([changed, self.left, self.right])
        for i in (0, 6, 8, 9, 11, 15, 16, 17, 18, 19, 20):
            x = json.loads(self.right['state'])
            x[i] += .001
            with self.assertRaises(ValueError):
                self.scan([self.root, self.left, dict(self.right, state=json.dumps(x))])

    @unittest.skipUnless(check.OUT.is_file(), 'Long-run switch summary has not been published')
    def test_published(self):
        check.validate(read(check.OUT))


if __name__ == '__main__':
    unittest.main()
