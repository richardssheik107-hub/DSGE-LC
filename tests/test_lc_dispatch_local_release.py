"""Synthetic publication checks for #735/736. No private trees are opened."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_local_release as release


screen = release.s
LAB = Path('synthetic-release-lab')
STAMP = 'a' * 64


def derivative(month, pair, direction, step, shift):
    return (np.arange(5) + 100*direction + 10*pair + month + 1000*step + shift).tolist()


def items(month, pair):
    rows = []
    for i, parameter in enumerate(screen.NAMES):
        for j, h in enumerate(screen.STEPS):
            rows.append(dict(
                parameter=parameter, h=h, linear=1.e-12, max_state=0., max_control=0.,
                eq=0., transition=0., pinned=derivative(month, pair, i, j, 10000),
                fixed_controls=derivative(month, pair, i, j, 20000),
                total=derivative(month, pair, i, j, 30000),
                up={}, down={}, up_residual=0., down_residual=0., one_sided_gap=0.,
            ))
    for state in range(2):
        rows.append(dict(state=state, h=1.e-6, linear=1.e-12, max_state=0., max_control=0.,
                         total=derivative(month, pair, state, 0, 40000)))
    return rows


def roster():
    return {(day, pair): dict(values=dict.fromkeys(screen.NAMES, .5), items=items(i, pair),
                              passed=True)
            for i, day in enumerate(screen.DAYS) for pair in range(8)}


def finite_receipts():
    failures = [dict(parameter=name, step=sign*h, failed=[], error='NoFinalTree', stop='cap')
                for name in screen.NAMES for h in screen.STEPS for sign in (1., -1.)]
    comparisons = [dict(parameter=name, h=h, accepted=False)
                   for name in screen.NAMES for h in screen.STEPS]
    return dict(numerical=0, signed=0, accepted=0, accepted_pairs=0, observed=None,
                failures=failures, comparisons=comparisons)


def mock_archives(rows):
    """Model the receipts in memory, including the record and index digests."""
    files = {}

    def hashed(path):
        return screen.canonical(files[path])

    for pair in range(8):
        folder = LAB/'local735'/f'lane{pair}'
        hashes = []
        verdicts = []
        for day in screen.DAYS:
            path = folder/(day + '.json')
            result = rows[day, pair]
            opening = dict(id=607, rule='i1_near', arm='both', day=day, pair=pair,
                           sign=2*pair+1, layer=2 if day == '2026-03' else 1)
            files[path] = dict(id=735, source=STAMP, opening=opening, result=result)
            hashes.append(hashed(path))
            verdicts.append(result['passed'])
        stamp = dict(id=735, source=STAMP, lane=pair, passed=all(verdicts), items=hashes)
        files[folder/'index.json'] = stamp
        files[folder/'review.json'] = dict(stamp, edition='B', original=hashed(folder/'index.json'))
        if pair == 0:
            files[folder/'pilot.json'] = dict(stamp, passed=True,
                                            items=[hashes[screen.DAYS.index(d)] for d in screen.PILOT])
    return files, hashed


class LocalReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = roster()

    def test_each_month_uses_one_equal_weight_per_opening(self):
        # All three axes vary independently, so a swapped observable, step,
        # parameter, month, or unequal opening weight changes the answer.
        month = np.arange(22)[:, None, None]
        observable = np.arange(5)[None, :, None]
        parameter = 100*np.arange(8)[None, None, :]
        for name, shift in (('pinned', 10000), ('fixed_controls', 20000), ('total', 30000)):
            for step in range(2):
                expected = month + observable + parameter + 35 + 1000*step + shift
                np.testing.assert_array_equal(release.matrix(self.rows, step, name), expected)
        opening = month + observable + 100*np.arange(2)[None, None, :] + 35 + 40000
        np.testing.assert_array_equal(release.matrix(self.rows, 0, 'opening'), opening)

    def test_complete_panel_preserves_measured_plan_and_opening_axes(self):
        rng = np.random.default_rng(735)
        observed = rng.normal(size=(22, 5))
        market = dict(actual=observed[:, :4], plan=observed[:, 4], dates=screen.DAYS)
        with (
            patch.object(release, 'signature', return_value=STAMP),
            patch.object(release.forecast, 'load', return_value=market),
            patch.object(release, 'signed', return_value=self.rows),
            patch.object(release, 'checks', return_value=finite_receipts()),
            patch.object(release.rank, 'summary', wraps=release.rank.summary) as computed,
        ):
            result = release.project(None, LAB, 'B')
            args = computed.call_args.args
            np.testing.assert_array_equal(args[0], release.matrix(self.rows, 1, 'total'))
            np.testing.assert_array_equal(args[1], observed)
            self.assertEqual(tuple(args[2]), tuple(screen.DAYS))
            np.testing.assert_array_equal(args[3], release.matrix(self.rows, 0, 'opening'))
            self.assertEqual(release.verify(result), screen.canonical(result))
            self.assertEqual(result['openings'], 176)
            self.assertEqual(result['failed'], [])

    def test_failed_or_missing_openings_do_not_produce_an_implicit_summary(self):
        market = dict(actual=np.zeros((22, 4)), plan=np.zeros(22), dates=screen.DAYS)
        key = screen.DAYS[1], 3
        rows = self.rows.copy()
        rows[key] = dict(error='FloatingPointError', passed=False)
        with (
            patch.object(release, 'signature', return_value=STAMP),
            patch.object(release.forecast, 'load', return_value=market),
            patch.object(release, 'signed', return_value=rows),
            patch.object(release, 'checks', return_value=finite_receipts()),
            patch.object(release.rank, 'summary', side_effect=AssertionError('Partial panel')),
        ):
            result = release.project(None, LAB, 'A')
            self.assertEqual(result['failed'], [dict(month=key[0], pair=key[1], reason='FloatingPointError')])
            self.assertEqual(set(result), {'id', 'source', 'openings', 'failed', 'finite'})
            result['drift'] = [0.] * 8
            with self.assertRaisesRegex(ValueError, 'partial panels'):
                release.verify(result)

        with self.assertRaises((KeyError, ValueError)):
            release.matrix({k: v for k, v in self.rows.items() if k != key}, 1, 'total')

    def test_model_switches_kept_by_side_and_node(self):
        rows = deepcopy(self.rows)
        a = rows[screen.DAYS[0], 0]['items'][0]
        a.update(up=dict(stock=3), down=dict(stock=2, leaf_stock=10),
                 up_residual=1.e-4, down_residual=1.e-5, one_sided_gap=.3)
        b = rows[screen.DAYS[1], 1]['items'][0]
        b.update(up=dict(leaf_stock=4))
        for r in (rows[screen.DAYS[0], 0], rows[screen.DAYS[1], 1]):
            screen.validate(r)
        summary = release.columns(rows, 0)['adjustment_q']
        self.assertEqual(summary['switch_trials'], 3)
        self.assertEqual(summary['switch_nodes'], dict(stock=5, leaf_stock=14))
        self.assertEqual(summary['max_trial'], 1.e-4)
        self.assertEqual(summary['max_sided_gap'], .3)
        self.assertEqual(release.columns(rows, 1)['adjustment_q']['switch_trials'], 0)
        for face, amount in (('stock', 586), ('leaf_stock', 4097)):
            a['up'] = {face: amount}
            with self.assertRaisesRegex(ValueError, 'Registered response fields'):
                screen.validate(rows[screen.DAYS[0], 0])

    def test_wrong_target_layer_and_unreviewed_lanes_are_rejected(self):
        files, hashed = mock_archives(self.rows)
        with (
            patch.object(screen, 'signature', return_value=STAMP),
            patch.object(release, 'read', side_effect=files.__getitem__),
            patch.object(release, 'digest', side_effect=hashed),
        ):
            self.assertEqual(release.signed(LAB), self.rows)
            march = files[LAB/'local735'/'lane0'/'2026-03.json']
            march['opening']['layer'] = 1
            with self.assertRaisesRegex(ValueError, 'Signed original'):
                release.signed(LAB)
            march['opening']['layer'] = 2

            review = files[LAB/'local735'/'lane7'/'review.json']
            review['edition'] = 'A'
            with self.assertRaisesRegex(ValueError, 'B checks'):
                release.signed(LAB)

    def test_pilot_and_receipt_digests_are_required(self):
        files, hashed = mock_archives(self.rows)
        directory = LAB/'local735'/'lane0'
        pilot = files[directory/'pilot.json']
        with (
            patch.object(screen, 'signature', return_value=STAMP),
            patch.object(release, 'read', side_effect=files.__getitem__),
            patch.object(release, 'digest', side_effect=hashed),
        ):
            pilot['items'][0] = 'b' * 64
            with self.assertRaisesRegex(ValueError, 'pilot unchanged'):
                release.signed(LAB)
            pilot['items'][0] = hashed(directory/(screen.PILOT[0] + '.json'))
            files[directory/'review.json']['original'] = 'c' * 64
            with self.assertRaisesRegex(ValueError, 'all dated|All dated'):
                release.signed(LAB)

    def test_extrapolation_uses_candidate_faces_and_largest_residual(self):
        t = SimpleNamespace()
        x, v = [np.zeros((1, 27)), np.zeros((8, 27))], [np.zeros((1, 32)), np.zeros((8, 32))]
        dx = [np.full_like(a, 2.) for a in x]
        dv = [np.full_like(b, 3.) for b in v]
        old = dict(stock=np.array([0, 1, 0]), leaf_stock=np.array([0, 1]))
        new = dict(stock=np.array([1, 1, 1]), leaf_stock=np.array([0, 1]))

        @contextmanager
        def shifted(tree, name, h, root):
            self.assertIs(tree, t)
            self.assertEqual(name, 'pickup_r')
            np.testing.assert_array_equal(root, x[0][0])
            yield np.full(27, h)

        def faces(tree, states, controls):
            np.testing.assert_array_equal(states[0], np.full((1, 27), -.001))
            np.testing.assert_array_equal(states[1], -.001*dx[1])
            np.testing.assert_array_equal(controls[1], -.001*dv[1])
            return new

        residual = SimpleNamespace(eq=[np.array([-.2])], transition=[np.array([.5])])
        target = np.zeros((8, 5))
        with (
            patch.object(screen.par, 'shift', side_effect=shifted),
            patch.object(screen.obs, 'faces', side_effect=faces),
            patch.object(screen.tangent, 'residual', return_value=residual),
            patch.object(screen.obs, 'observables', return_value=target),
        ):
            response, switched, gap = screen.extrapolate(t, x, v, 1, dx, dv, old, 'pickup_r', -.001)
            np.testing.assert_array_equal(response, target)
            self.assertEqual(switched, dict(stock=2))
            self.assertEqual(gap, .5)
            new.pop('stock')
            with self.assertRaisesRegex(ValueError, 'No dropped constraints'):
                screen.extrapolate(t, x, v, 1, dx, dv, old, 'pickup_r', -.001)


if __name__ == '__main__':
    unittest.main()
