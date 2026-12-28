"""Synthetic #715 scores on matched signed openings, with no private inputs."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_exposure_score as exposure


def example():
    data = {a: [] for a in exposure.ARMS}
    obs = {k: [] for k in exposure.out.TYPES}
    truth = []
    for i in range(22):
        n = 512 if i == 18 else 64
        change = .125 if i < 11 else -.125
        truth.append([.03, 0., np.log1p(change), -.02])
        center = 1.-change/3.
        for values in obs.values():
            values.append([center, center-.001, center+.001])
        for arm, quantity in zip(exposure.ARMS, (2., 3.), strict=True):
            q, one = np.full(n, quantity), np.ones(n)
            dx = one*change
            if arm == 'candidate':
                dx += np.tile([-.09, .09], n//2)
            gate = q-dx-.01
            data[arm].append(dict(spot=.03*one, output=0.*one, stock=np.log1p(dx), basis=-.02*one,
                                  prev_q=q, q=q, gate=gate, picked=.5*one, flex=gate-.5,
                                  orders=one, prev_orders=one, free=.25*one,
                                  physical=one+dx, prev_physical=one))
    return data, np.array(truth), {k: np.array(v) for k, v in obs.items()}


class ExposureScore(TestCase):
    def test_original_moments_without_appointment_and_both_denominators(self):
        data, truth, obs = example()
        result = exposure.score(data, truth, obs)
        json.dumps(result, allow_nan=False)
        self.assertEqual(set(result), {'market', 'balance', 'diagnostics'})
        self.assertEqual(set(result['diagnostics']), {'D', 'candidate'})
        panel = result['diagnostics']['candidate']['all']
        self.assertAlmostEqual(panel['means']['q'], 1.5)
        self.assertAlmostEqual(panel['spread']['flex'], .09/2.)
        for kind in exposure.out.TYPES:
            row = result['balance'][kind]['all']['candidate']
            self.assertEqual(row['any_hit']+row['above']+row['below'], 0)
            self.assertAlmostEqual(row['mae'], 0.)
            self.assertAlmostEqual(row['nearest_mae'], .029)
        for row in data['candidate']:
            row.update(booked=row['flex'], booking_cost=0.*row['flex'], booking_gap=0.*row['flex'])
        original = exposure.book.diagnostics(data, truth)
        original.pop('appointment')
        self.assertEqual(result['diagnostics'], original)

    def test_reference_and_public_identity_checks(self):
        original = exposure.score(*example())
        with patch.object(exposure, 'read', return_value=original), patch.object(exposure.book, 'verify'):
            digest = exposure.check(original)
            self.assertEqual(digest, exposure.check(dict(original, id=715)))
            for path in (('market', 'D', 'joint_sign'),
                         ('diagnostics', 'D', 'build', 'spread', 'flex'),
                         ('balance', 'prior', 'other', 'D', 'bias'),
                         ('market', 'candidate', 'calendar_max_builds'),
                         ('balance', 'current', 'all', 'candidate', 'change', 'loss'),
                         ('balance', 'prior', 'build', 'candidate', 'above'),
                         ('diagnostics', 'candidate', 'all', 'means', 'gate')):
                changed = deepcopy(original)
                obj = changed
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] += 23
                with self.subTest(path=path), self.assertRaises((ValueError, AssertionError)):
                    exposure.check(changed)

    def test_no_partial_dates_or_misaligned_branches(self):
        data, truth, obs = example()
        data['candidate'][18]['prev_q'] = np.ones(64)
        with self.assertRaises(ValueError):
            exposure.score(data, truth, obs)
        data['candidate'].pop()
        with self.assertRaises(ValueError):
            exposure.score(data, truth, obs)
