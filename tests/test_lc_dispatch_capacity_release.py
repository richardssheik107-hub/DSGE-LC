from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_capacity_release as capacity


def branches(room, ore, *, prior_stock=1., stock_change=0., output=1.):
    room, ore = np.asarray(room, dtype=float), np.asarray(ore, dtype=float)
    n = len(room)
    scale = 2.**np.arange(n)
    old = np.broadcast_to(prior_stock, (n,))
    flow = np.broadcast_to(stock_change, (n,))
    q = np.broadcast_to(output, (n,))
    data = dict(scale=scale, old=old * scale, q=q * scale, stock=(old + flow) * scale,
                room=room * scale[:, None], ore=ore * scale[:, None],
                future=np.broadcast_to((ore * scale[:, None])[:, None, :], (n, 16, 2)).copy(),
                free_gap=.25 * scale, toll_room=np.full((n, 3), 7.))
    log = np.column_stack((np.full(n, .02), np.log(q), np.log1p(flow / old), np.full(n, .04)))
    return data, log


class CapacityReleaseTests(unittest.TestCase):
    def test_exact_open_supremum_and_feasible_neighborhood_are_distinct(self):
        data, logs = branches([[1., 1., .25], [.25, .125, .125], [0., 0., .5]],
                              [[.125, .875], [.25, 1.], [2., 2.]])
        # Separate children limit the two feed routes in the first branch.
        data['future'][0, -1, 1] = .125
        truth = np.array([.02, np.log1p(.5), np.log1p(.5), .04])
        out = capacity.by_branch(data, logs, truth, .5)
        np.testing.assert_array_equal(out['safe_unattained'], [True, True, False])
        np.testing.assert_array_equal(out['now_unattained'], [False, True, False])
        np.testing.assert_array_equal(out['slot_unattained'], [False, False, False])
        # The test uses a nonzero tolerance, so it also accepts an increment
        # just below an unattainable exact target.
        np.testing.assert_array_equal(out['safe_physical'], [True, True, True])
        np.testing.assert_array_equal(out['ore_limits_now'], [True, False, False])
        np.testing.assert_array_equal(out['ore_limits_next'], [True, False, False])
        np.testing.assert_array_equal(out['safe_band_PQIB'], [True, True, True])
        np.testing.assert_array_equal(out['base_restore'], [False, False, False])
        np.testing.assert_array_equal(out['safe_restore'], [True, True, True])

    def test_linked_bands_exclude_ore_endpoint_and_keep_price_and_basis_fixed(self):
        edge = np.expm1(.03 - capacity.bands.BAND)
        data, logs = branches([[edge, 0., 0.]] * 3 + [[1., 0., 0.]],
                              [[edge, 1.], [1., 1.], [1., 1.], [2., 2.]],
                              prior_stock=[1., 1., 1., .35])
        logs[2, 3] = .07
        truth = np.array([.02, .03, .03, .04])
        out = capacity.by_branch(data, logs, truth, np.expm1(.03))
        np.testing.assert_array_equal(out['now_band_Q'], [False, True, True, True])
        np.testing.assert_array_equal(out['now_band_I'], [False, True, True, True])
        np.testing.assert_array_equal(out['now_band_QI'], [False, True, True, False])
        np.testing.assert_array_equal(out['now_band_PQI'], [False, True, True, False])
        np.testing.assert_array_equal(out['now_band_PQIB'], [False, True, False, False])
        np.testing.assert_array_equal(out['slot_band_PQIB'], [True, True, False, False])
        np.testing.assert_array_equal(out['open_band_PQIB'], [True, True, False, False])

    def test_net_exit_stays_fixed_even_when_stock_can_be_matched(self):
        data, logs = branches([[0., 0., 1.], [0., 0., 1.]], [[1., 1.], [1., 1.]],
                              stock_change=[.25, .25], output=[1.25, 1.5])
        truth = np.array([.02, np.log(1.5), np.log(1.5), .04])
        out = capacity.by_branch(data, logs, truth, .5)
        for mode in ('safe', 'now', 'slot', 'open'):
            np.testing.assert_array_equal(out[mode + '_physical'], [True, True])
            np.testing.assert_array_equal(out[mode + '_output_and_physical'], [True, False])
        np.testing.assert_array_equal(out['net_exit_equal'], [True, False])
        # Matching stock adds .25 to production and stock together, leaving
        # the production-minus-stock-change comparison unchanged.
        np.testing.assert_array_equal(np.array([1.25, 1.5]) + .25 - .5, [1., 1.25])
        overshoot = capacity.by_branch(data, logs, truth, .125)
        np.testing.assert_array_equal(overshoot['survey_below'], [True, True])
        np.testing.assert_array_equal(overshoot['open_physical'], [False, False])

    def test_net_exit_tolerance_and_two_quantity_bands_are_separate(self):
        data, logs = branches([[0., 0., 1.]], [[1., 1.]])
        eps = capacity.EPS
        observed = .75 * eps
        first = capacity.by_branch(data, logs, np.array([.02, np.log1p(1.5 * eps), observed, .04]), observed)
        self.assertTrue(first['net_exit_equal'][0])
        self.assertTrue(first['base_physical'][0])
        self.assertFalse(first['base_output_and_physical'][0])
        second = capacity.by_branch(data, logs, np.array([.02, np.log1p(2.25 * eps), observed, .04]), observed)
        self.assertFalse(second['net_exit_equal'][0])
        self.assertTrue(second['safe_output_and_physical'][0])

    def test_zero_increment_keeps_the_published_binary_boundary(self):
        data, logs = branches([[0., 0., 0.]], [[1., 1.]],
                              stock_change=np.expm1(.04), output=np.exp(.04))
        logs[:, 1:3] = .04
        target = np.array([.02, .03, .03, .04])
        result = capacity.by_branch(data, logs, target, np.expm1(.03))
        self.assertFalse(result['base_band_PQIB'][0])
        self.assertFalse(result['slot_band_PQIB'][0])

    def test_binary_zero_edge_is_checked_under_positive_and_unbounded_caps(self):
        inside = np.nextafter(.04, 0.)
        low = .03 - capacity.bands.BAND
        qi = np.array([[.04, .04], [.04, .03], [.03, .04], [inside, inside], [low, low]])
        data, logs = branches([[0., 0., .25]] * len(qi), [[1., 1.]] * len(qi),
                              stock_change=np.expm1(qi[:, 1]), output=np.exp(qi[:, 0]))
        logs[:, 1:3] = qi
        target = np.array([.02, .03, .03, .04])
        self.assertGreater(abs(.04 - .03), capacity.bands.BAND)
        self.assertGreater(abs(low - .03), capacity.bands.BAND)
        flags = capacity.by_branch(data, logs, target, np.expm1(.03))
        for mode in capacity.MODES:
            with self.subTest(mode=mode):
                # The upper edge can only be tested at zero. The lower
                # edge still admits strictly positive feasible increments.
                lower_hit = mode != 'base'
                np.testing.assert_array_equal(flags[mode + '_band_Q'], [False, False, True, True, lower_hit])
                np.testing.assert_array_equal(flags[mode + '_band_I'], [False, True, False, True, lower_hit])
                for pair in ('QI', 'PQI', 'PQIB'):
                    np.testing.assert_array_equal(flags[mode + '_band_' + pair],
                                                  [False, False, False, True, lower_hit])

    def test_summary_has_equal_date_weight_and_exact_support_counts(self):
        first = dict(hits=np.ones(64, dtype=bool), sparse=np.zeros(64, dtype=bool))
        delayed = dict(hits=np.arange(512) < 256, sparse=np.arange(512) == 0)
        result = capacity.summary([first, delayed])
        self.assertEqual(result, dict(hits=[2, 1, .75], sparse=[1, 0, .001]))
        for malformed in (dict(hits=delayed['hits']), dict(hits=np.ones(8, dtype=bool), sparse=delayed['sparse']),
                          dict(hits=delayed['hits'].astype(int), sparse=delayed['sparse'])):
            with self.assertRaises(ValueError):
                capacity.summary([first, malformed])

    def test_portable_check_rejects_relaxation_loss_and_inconsistent_quantity_bands(self):
        data, logs = branches([[0., 0., 1.]] * 64, [[1., 1.]] * 64)
        truth = np.array([.02, .08, .08, .04])
        flags = capacity.by_branch(data, logs, truth, np.expm1(.08))
        all_dates, builds = capacity.summary([flags] * 22), capacity.summary([flags] * 11)
        body = dict(id=662, source='test', series={arm: dict(all=deepcopy(all_dates), build=deepcopy(builds))
                                                  for arm in ('old', 'new')})
        parent = dict(physical={window: dict(joint_close={label: dict(support=0) for label in
                                                           ('reference', 'candidate')}) for window in ('all', 'build')})
        with (patch.object(capacity, 'read', return_value=parent), patch.object(capacity.joint, 'verify'),
              patch.object(capacity, 'signature', return_value='test')):
            capacity.verify(body)
            bad = deepcopy(body)
            bad['series']['old']['all']['slot_band_Q'] = [0, 0, 0.]
            with self.assertRaisesRegex(ValueError, 'No support lost'):
                capacity.verify(bad)
            bad = deepcopy(body)
            bad['series']['new']['all']['base_output_and_physical'] = [22, 22, 1.]
            with self.assertRaisesRegex(ValueError, 'Both quantity bands'):
                capacity.verify(bad)
