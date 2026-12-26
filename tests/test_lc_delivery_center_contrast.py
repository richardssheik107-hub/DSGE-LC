"""Synthetic d4 contrasts, including the delayed target and synthetic replay receipts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_center_contrast as f


def move(n, start, end, reserved=.25):
    def levels(z):
        return np.tile([z, z-reserved, reserved], (n, 1))
    return f.movements(levels(start), levels(end))


def arm(n, opening, first, second, third):
    return [move(n, opening, first), move(n*8, first, second), move(n*64, second, third)]


def vintage():
    result = {}
    for d in f.DATES:
        history = f.months('2024-06', d)
        k = int(d == '2026-03')
        result[d] = dict(date=d, month=history[-3-k], root=history[-2-k], layer=k,
                         opening=.9 if d == f.DATES[-1] else 1.1, deadline=d+'-02',
                         published=history[-2]+'-01', volume_release=history[-2]+'-01')
    return result


def note():
    reports = [dict(month=j, n=8**j, over=0, nonpositive=0) for j in range(5)]
    checks = [dict(sign=h, passed=True, limit=0., margins=reports,
                   scan=dict(branches=9360, minimum=1., failed={}, bad={})) for h in (1, 0)]
    return dict(depth=4, cover=1., branch=1, scale=1., prior='origin', passed=True,
                checks=checks, trace=[dict(limit=0.)])


class CenterContrast(unittest.TestCase):
    def test_opening_subtraction_and_interaction(self):
        contrasts = f.paired(arm(1, 1., 1., 1., 1.), arm(1, 1.4, 1.3, 1.2, 1.1),
                             arm(8, 1., 1., 1., 1.), arm(8, 1.4, 1.2, 1.05, 1.1), .4)
        initial = contrasts['opening_to_first']
        self.assertAlmostEqual(initial['opening_signed']['mean']['start_free'], .4)
        self.assertAlmostEqual(initial['opening_signed']['mean']['end_free'], .2)
        self.assertAlmostEqual(initial['opening_signed']['mean']['free'], -.2)
        self.assertAlmostEqual(initial['interaction']['mean']['free'], -.1)
        self.assertAlmostEqual(initial['interaction']['mean']['protected'], 0.)
        self.assertAlmostEqual(contrasts['first_to_child']['interaction']['mean']['free'], -.05)
        self.assertEqual(contrasts['child_to_grandchild']['measured_signed']['nodes'], 512)

    def test_tiling_respects_leading_first_sign(self):
        c = move(8, 1., 1.)
        m = np.vstack([move(1, 1., 1.+k/100.) for k in range(8)])
        result = f.factorial(c, m, np.tile(c, (8, 1)), np.tile(m, (8, 1)))
        self.assertEqual(result['interaction']['up']['physical'], 0)
        self.assertEqual(result['interaction']['down']['physical'], 0)
        with self.assertRaises(ValueError):
            f.factorial(c, m, np.tile(c, (7, 1)), np.tile(m, (7, 1)))

    def test_reject_change_in_inherited_protection(self):
        c, a = arm(1, 1., 1., 1., 1.), arm(8, 1., 1., 1., 1.)
        shifted = arm(8, 1., 1., 1., 1.)
        shifted[0] = move(8, 1., 1., reserved=.5)
        with self.assertRaises(ValueError):
            f.paired(c, c, a, shifted, 0.)
        with self.assertRaises(ValueError):
            f.movements([[1., .5, .25]], [[1., .5, .5]])

    def test_single_delayed_date_one_weight_even_with_eight_times_as_many_paths(self):
        one = {'arm': f.describe(move(64, 1., .5))}
        two = {'arm': f.describe(move(512, 1., 1.5))}
        z = f.summary([one, two])['arm']
        self.assertEqual(z['branch_down']['physical'], .5)
        self.assertAlmostEqual(z['mean']['physical'], 0.)
        self.assertEqual(z['down']['physical'], 1)

    def test_february_and_march_share_one_balance(self):
        inputs = vintage()
        cells = f.calendar(inputs, 1.)
        self.assertEqual(len(cells), 26)
        self.assertEqual(cells['2025-12']['dates'], ['2026-02', '2026-03'])
        a = {'arm': f.describe(move(64, 1., .5))}
        b = {'arm': f.describe(move(512, 1., 1.5))}
        for z in cells.values():
            z.update(steps=dict(zip(f.STEPS, [a, a, b])), gap=z['cover']-1.)
        result = f.panels(cells)
        self.assertEqual(result['targets']['main']['arm']['down']['free'], 21)
        self.assertEqual(result['targets']['ordinary']['arm']['nodes'], 21)
        self.assertEqual(result['balances']['low']['first_to_child']['arm']['nodes'], 1)
        self.assertEqual(result['balances']['all']['first_to_child']['arm']['nodes'], 26)
        inputs['2026-03']['opening'] += .05
        with self.assertRaises(ValueError):
            f.calendar(inputs, 1.)

    def test_no_calendar_bridge_or_after_release(self):
        for key, value in [('month', '2025-02'), ('published', '2025-05-02')]:
            data = vintage()
            data['2025-05'][key] = value
            with self.assertRaises(ValueError):
                f.calendar(data, 1.)

    def test_intact_signed_identity_and_twins(self):
        f.signed_note(note(), {'depth': 4}, 1, 1., 'origin')
        for key, value in [('scale', .5), ('branch', 3), ('depth', 5), ('prior', 'wrong')]:
            with self.assertRaises(ValueError):
                f.signed_note({**note(), key: value}, {'depth': 4}, 1, 1., 'origin')
        for error in ['sign', 'branches', 'margin']:
            z = note()
            check = z['checks'][-1]
            if error == 'sign':
                check['sign'] = 1
            elif error == 'branches':
                check['scan']['branches'] -= 1
            else:
                check['margins'][-1]['over'] = 1
            with self.assertRaises(ValueError):
                f.signed_note(z, {'depth': 4}, 1, 1., 'origin')

    def test_replay_checks_both_replicas_and_all_eight_pairs(self):
        t = SimpleNamespace(ix=3, mode='near')
        x = dict(id=528, ix=3, mode='near', cover=1., high=25, low=1,
                 runs=[dict(depth=4, events=[dict(pair=j) for j in range(8)]), dict(depth=5)])
        for action in ('ok', 'mismatch', 'missing', 'duplicate'):
            a, b = deepcopy(x), deepcopy(x)
            if action == 'mismatch':
                b['cover'] = .9
            if action == 'missing':
                for rec in (a, b):
                    rec['runs'][0]['events'].pop()
            if action == 'duplicate':
                for rec in (a, b):
                    rec['runs'][0]['events'][-1]['pair'] = 6
            with patch.object(f, 'read', side_effect=[a, b]), patch.object(f, 'check_hashes'), \
                    patch.object(f, 'digest', return_value='synthetic'):
                if action == 'ok':
                    z, _ = f.replay_record(Path('synthetic'), t, 1.)
                    self.assertEqual(z['depth'], 4)
                else:
                    with self.assertRaises(ValueError):
                        f.replay_record(Path('synthetic'), t, 1.)

    def test_private_lower_opening_and_failed_rule_never_released(self):
        sample = dict(proof=dict(failed=[]), targets=dict(main={'arm': f.describe(move(22, 1., .5))}),
                      balances=dict(low=dict(private=789)))
        report = dict(id=531, version='A',
                      cases={f'i{i}_{m}': deepcopy(sample) for i, m in f.signed.keys()})
        report['cases']['i1_free']['proof']['failed'] = [7]
        right = deepcopy(report)
        right['version'] = 'B'
        result = f.publish(report, right)
        self.assertNotIn('i1_free', result)
        self.assertNotIn('789', str(result))
        self.assertEqual(result['i1_near']['arm']['physical'], 22)
        right['cases']['i1_near']['balances']['low']['private'] = 123
        with self.assertRaises(ValueError):
            f.publish(report, right)


if __name__ == '__main__':
    unittest.main()
