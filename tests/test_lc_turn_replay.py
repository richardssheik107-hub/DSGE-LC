"""Portable checks of the D validation design and rejection accounting."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import turn_replay as study, turn_replay_report as report
from scripts.lc_evidence.record import read


def branch_rows():
    def make(h, n):
        a = np.ones((n, len(study.FIELDS)))
        a[:, 0] = -1 if h < 65 else np.arange(n)
        a[:, 1] = h
        a[:, 3:5] = (report.RAW, report.SETTLE)
        a[:, study.FIELDS.index('carry_error')] = report.RAW
        return a
    return (np.vstack([make(h, 8**(h-64)) for h in range(65, 69)]),
            np.vstack([make(h, 1) for h in range(3, 65)]))


def loss(array, h, code, column='peak', value=2e-8):
    r = (array[:, 1] == h) & (array[:, 0] == code)
    array[r, 2] = 0
    array[r, study.FIELDS.index(column)] = value


class DValidation(unittest.TestCase):
    def test_c_histories(self):
        items = list(study.historical())
        self.assertEqual([z[1] for z in items], [964, 965, 1013])
        ends = [[0, 10, 1, 5, 4, 1, 8, 8], [5, 4, 3, 15, 6, 14, 2, 1], [10, 13, 5, 14, 1]]
        for (_, event, pair, seed, tape), end in zip(items, ends, strict=True):
            full = list(divmod(pair, 16))+tape[0].tolist()
            self.assertEqual(full, [event % 16]*(event//16)+end)
            self.assertEqual(seed, 202612202819 if event == 1013 else 202612202916)
            self.assertEqual(len(full), 68)

    def test_panel_counts_and_streams(self):
        jobs = list(study.tasks())
        self.assertEqual(len(jobs), 917)
        self.assertEqual(sum(z[-1].size for z in jobs), 67914)
        for k in range(0, len(jobs), 7):
            batch = jobs[k:k+7]
            self.assertEqual([e[1] for e in batch], list(range(7)))
            for item in batch:
                np.testing.assert_array_equal(item[-1], batch[0][-1])
        streams = list(study.streams())
        actual = {mode: [row for row in streams if row[0] == mode] for mode in study.EXPECTED}
        for mode, n in study.EXPECTED.items():
            self.assertEqual(sum(len(row[-1]) for row in actual[mode]), n)
        for _, sign, pair, _, tape in actual['stress']:
            self.assertEqual(pair, 17*sign)
            self.assertTrue(np.all(tape[0] == sign))
            self.assertTrue(np.all(tape[1, :32] == sign))
            self.assertTrue(np.all(tape[1, 32:] == 15-sign))
        iid = np.random.default_rng(202612204161).integers(16, size=(32, 68))
        rng = np.random.default_rng(202612204162)
        for _, k, pair, _, seq in actual['iid']:
            np.testing.assert_array_equal(np.r_[divmod(pair, 16), seq[0]], iid[k])
        design = list(product([50, 57, 61, 63, 64], range(16)))
        for row, (h, j) in zip(actual['switch'], design, strict=True):
            _, k, pair, seed, seq = row
            self.assertEqual((k, pair, seed), (16*h+j, 17*j, 202612204162))
            np.testing.assert_array_equal(np.r_[divmod(pair, 16), seq[0]],
                                          np.r_[np.full(h, j), rng.integers(16, size=68-h)])
        full = lambda rows: {(*divmod(pair, 16), *z) for _, _, pair, _, tape in rows for z in tape}
        fresh = full(actual['iid']+actual['switch'])
        self.assertEqual(len(fresh), 112)
        for source in (study.joint, study.joint.old):
            self.assertFalse(fresh & full(source.streams()))

    def test_shared_economic_prefixes(self):
        overlap = report.prefix_overlap()
        self.assertEqual([overlap['panels'][k]['any_hit'] for k in ('iid', 'switch', 'known')], [0, 137, 8])
        self.assertEqual([v['terminal'] for v in overlap['panels'].values()], [0, 0, 0])
        self.assertEqual(overlap['tail'], {'65': 13, '66': 14, '67': 14, '68': 14})

    def test_c_is_not_d(self):
        with self.assertRaises(ValueError):
            study.check_model(None, dict(weights=study.PLAN['C_policy']))
        with self.assertRaises(ValueError):
            study.check_model(None, dict(weights=study.path.run.PLAN['weights']))
        law = np.array(list(product([-1, 1], repeat=4)))
        model = SimpleNamespace(branch_count=16, eps=law, prob=np.full(16, 1/16),
                                p=SimpleNamespace(shock_scales=[.01]*4, shock_persistence=[.8]*4))
        study.check_model(model, dict(weights='different'))
        model.eps = law[::-1]
        with self.assertRaises(ValueError):
            study.check_model(model, dict(weights='different'))

    def test_hits_do_not_count_descendants_twice(self):
        rows, prefix = branch_rows()
        loss(rows, 65, 0)
        loss(rows, 66, 1)
        loss(rows, 67, 64)
        loss(rows, 68, 4095)
        first, layers, before = report.hits(rows[::-1], prefix)
        self.assertEqual(before, 99)
        self.assertEqual([z['first'] for z in layers], [512, 0, 8, 1])
        self.assertEqual(int((first < 99).sum()), 521)
        self.assertTrue(np.all(first[:512] == 65))
        self.assertTrue(np.all(first[512:520] == 67))
        self.assertEqual(first[-1], 68)
        loss(prefix, 61, -1)
        first, layers, before = report.hits(rows, prefix)
        self.assertEqual(before, 61)
        self.assertTrue(np.all(first == 61))
        self.assertEqual(sum(z['first'] for z in layers), 0)
        self.assertEqual(sum(z['failed'] for z in layers), 4)

    def test_strict_slack_and_incomplete_tail(self):
        rows, prefix = branch_rows()
        loss(rows, 67, 8, 'debt', 0)
        loss(rows, 68, 3, 'carry_error')
        loss(rows, 68, 4095, 'settlement', 1.01e-12)
        first, _, _ = report.hits(rows, prefix)
        self.assertEqual(int((first < 99).sum()), 10)
        with self.assertRaises(ValueError):
            report.hits(rows[:-1], prefix)
        duplicate = rows.copy()
        duplicate[0, 0] = 1
        with self.assertRaises(ValueError):
            report.hits(duplicate, prefix)
        rows[0, study.FIELDS.index('collateral')] = 0
        with self.assertRaises(ValueError):
            report.hits(rows, prefix)

    def test_gate_requires_all_three_parts(self):
        bridge = [dict(passed=True)]
        group = [dict(failed=0, probe=dict(passed=True), parity=report.RAW)]
        tails = [dict(lost=0)]
        self.assertTrue(report.gate(bridge, group, tails))
        for row, key, value in [(bridge[0], 'passed', False), (group[0], 'failed', 1),
                                (group[0]['probe'], 'passed', False), (tails[0], 'lost', 1)]:
            prior = row[key]
            row[key] = value
            self.assertFalse(report.gate(bridge, group, tails))
            row[key] = prior

    def test_ledger_totals_without_private_files(self):
        # A small in-memory fixture exercises the report logic before the real job finishes.
        layers = [dict(h=h, n=16**h, failed=0, active=0, carry=0., settlement=0.,
                       peak=1e-9, min_slack=.03, min_inactive=.02, max_active=None) for h in range(4)]
        tail_layers = [dict(h=h, n=8**(h-64), failed=0, first=0, peak=1e-9) for h in range(65, 69)]
        slack = {k: .01 for k in report.rp.MARGINS}
        bridges, tails, groups = [], [], []
        for arm, v in enumerate(study.PLAN['opening']):
            bridges.append(dict(arm=arm, opening=v, layers=layers, scalar=True, passed=True, scaled=0.))
            tails.append(dict(arm=arm, leaves=4096, layers=tail_layers, peak=1e-9, n=4680, E24=.02,
                failed=0, lost=0, prefix_failed=0, prefix_first=None, matching=0., matched_first=None,
                settlement=0., carry=0., **slack))
            for mode, n in study.EXPECTED.items():
                groups.append(dict(mode=mode, arm=arm, paths=n, n=n*66, failed=0, rejected=0, first=None,
                    lag=0., accounting=0., checks=1, inventory=0., variance=.01, h=3, tag='test', at=0,
                    probe=dict(case='D', h=0, tag='test', passed=True, max_raw=1e-9),
                    peak=1e-9, worst='synthetic', settlement=0., parity=0., **slack))
        losses = {(964, 5): (1, 66), (964, 6): (1, 66), (965, 6): (1, 68),
                  (1013, 5): (1, 68), (1013, 6): (2, 67)}
        known = []
        for key in product(study.PLAN['known_ids'], range(7)):
            failed, first = losses.get(key, (0, None))
            known.append(dict(event=key[0], arm=key[1], h=3, failed_C=failed, first_C=first,
                         peak_C=1.1e-8 if failed else 1e-9, peak_D=1e-9, first_D=None, failed_D=0))
        by_length = [dict(groups[-1], length=h, n=16*7*66, paths=16*7) for h in study.PLAN['lengths']]
        r = dict(plan=study.PLAN, overlap=report.prefix_overlap(),
                 sha256_lf=report.fingerprints(report.FILES), weights='toy',
                 original=study.PLAN['C_policy'], n=67914, bad=0, rejected=0, lost=0, passed=True,
                 fit=dict(training=26168, derivatives=['a','b','c'], steps=[dict(step=j) for j in range(1, 5)]),
                 groups=groups, events=known, tails=tails, bridges=bridges, summary=report.counts(groups),
                 by_release=by_length)
        self.assertTrue(report.validate(r)['passed'])
        r['by_release'][1]['paths'] -= 1
        with self.assertRaises(ValueError):
            report.validate(r)

    def test_archive_guard(self):
        values = {str(k): 0. for k in range(431)}
        values['3'] = -1.1e-8
        report.check_errors(values, '3', 1.1e-8)
        with self.assertRaises(ValueError):
            report.check_errors(values, '0', 1.1e-8)
        values.pop('0')
        with self.assertRaises(ValueError):
            report.check_errors(values, '3', 1.1e-8)
        if report.OUT.exists():
            actual = report.validate(read(report.OUT))
            actual['passed'] = not actual['passed']
            with self.assertRaises(ValueError):
                report.validate(actual)


if __name__ == '__main__':
    unittest.main()
