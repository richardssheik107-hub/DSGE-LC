"""Synthetic tests for the #662 physical production envelope."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_capacity_supply as capacity


def fixture(deferred=None):
    t = SimpleNamespace(m=SimpleNamespace(
        usable=1., other=np.full(3, .5), mix=np.array([.5, .25, .25]),
        ded=.5, feed0=np.array([2., 1.]), e=.25, late=.25, tau=.5,
        p=SimpleNamespace(inventory_survival=.75)))
    x = np.zeros((2, 27))
    x[:, (5, 19, 25, 26)] = [4., 4., 0., -.5]
    shift = np.zeros(2) if deferred is None else deferred[1] - deferred[0]
    batch = 3. + 4. / 3. + shift
    own = np.array([[4., 2., 3.], [4., 2., 3.]])
    toll = .5 * batch[:, None] * t.m.mix
    output = own + toll
    raw_buy = np.array([[2.5, 3.], [1.5, 4.5]])
    raw_use = np.array([[2., 2.], [2., 2.]])
    z = {k: v for field, values in
         (('a', np.full((2, 3), 10.)), ('q', output), ('toll', toll))
         for k, v in zip((field + '_' + r for r in capacity.ROUTES), values.T, strict=True)}
    z.update(q=output.sum(axis=1), toll=toll.sum(axis=1), own=own.sum(axis=1),
             c=np.full(2, 4.), due=np.full(2, 4.), batch_new=batch,
             unassigned=output.sum(axis=1) - batch,
             space=np.column_stack((5. - own, 5. * t.m.mix - toll)),
             raw_start=x[:, 25:27].copy(), raw_buy=raw_buy, raw_use=raw_use,
             raw_end=x[:, 25:27] + raw_buy - raw_use)
    if deferred is not None:
        z.update(defer=deferred[0], backlog=deferred[1])
    return t, x, z


class CapacitySupplyTests(TestCase):
    def test_partitions_opening_ore_both_slots_and_joint_bounds(self):
        t, x, z = fixture()
        q = capacity.measure(t, x, z)
        np.testing.assert_allclose(q['own'], [[4., 2., 3.], [4., 2., 3.]])
        np.testing.assert_allclose(q['toll_room'] + q['toll'], [[2.5, 1.25, 1.25]] * 2)
        np.testing.assert_allclose(q['room'], [[1., 3., 2.]] * 2)
        np.testing.assert_allclose(q['ore_open'], [[2., .5]] * 2)
        np.testing.assert_allclose(q['ore_available'] - q['ore_use'], q['ore'])
        np.testing.assert_allclose(q['ore'], [[3., 1.5], [1., 3.]])
        np.testing.assert_allclose(q['joint'], [[1., 1.5, 2.], [1., 3., 2.]])
        np.testing.assert_array_equal(q['joint_attained'], [[True, False, True], [False, False, True]])
        np.testing.assert_array_equal(q['defer'], [0., 0.])
        np.testing.assert_array_equal(q['backlog'], [0., 0.])

    def test_later_production_restoration_changes_batch_but_not_ore_ownership(self):
        baseline = capacity.measure(*fixture())
        t, x, z = fixture((np.array([.25, 0.]), np.array([0., .25])))
        q = capacity.measure(t, x, z)
        np.testing.assert_allclose(q['batch'] - baseline['batch'], [-.25, .25])
        np.testing.assert_allclose(q['unassigned'] - baseline['unassigned'], [.125, -.125])
        np.testing.assert_allclose(q['own'], baseline['own'])
        np.testing.assert_allclose(q['joint'], baseline['joint'])
        z['due'] += z['backlog'] - z['defer']
        with self.assertRaisesRegex(ValueError, 'unshifted state'):
            capacity.measure(t, x, z)

    def test_rejects_corrupted_balance_and_exhausted_ore(self):
        t, x, z = fixture()
        z['raw_end'][0, 0] += .25
        with self.assertRaisesRegex(ValueError, 'ore does not balance'):
            capacity.measure(t, x, z)

        t, x, z = fixture()
        z['raw_buy'][0, 0] = 1.
        z['raw_end'][0, 0] = -1.
        with self.assertRaisesRegex(ValueError, 'strictly positive'):
            capacity.measure(t, x, z)

    def test_distinguishes_numerical_boundary_from_overproduction(self):
        t, x, z = fixture()
        new_activity = 8. - capacity.FACE_TOL
        z['a_sc'][0] = new_activity
        z['space'][0, (0, 3)] += (new_activity - 10.) * np.array([.5, .25])
        q = capacity.measure(t, x, z)
        self.assertLess(q['room_signed'][0, 0], 0.)
        self.assertEqual(q['joint'][0, 0], 0.)

        invalid_activity = new_activity - 4. * capacity.FACE_TOL
        z['a_sc'][0] = invalid_activity
        z['space'][0, (0, 3)] += (invalid_activity - new_activity) * np.array([.5, .25])
        with self.assertRaisesRegex(ValueError, 'exceeds a capacity face'):
            capacity.measure(t, x, z)
