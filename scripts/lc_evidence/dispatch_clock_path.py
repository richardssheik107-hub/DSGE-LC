"""#643. Separate the opening and target demand innovations in a signed #608 path."""

from pathlib import Path

import numpy as np

from . import dispatch_market605 as market
from .record import require


screen = market.solver.screen
timed = screen.timed
FILES = list(dict.fromkeys([*market.FILES, Path(__file__).resolve()]))
STATE = screen.arrival.b.K['state']


def _opening(m, k, root, scales, persistence):
    expected = m.eps[2*k + 1] * scales
    # The signed #571 root changes inherited demand and material only. Demand
    # history has its own queue coordinate. Material has no such coordinate,
    # but its single-lag radius is strictly less than one innovation.
    observed = np.array([root[0] - root[23], root[2], root[3], root[24]])
    np.testing.assert_allclose(observed, np.r_[expected[[0, 2, 3]], 0.],
                               atol=STATE, rtol=0., err_msg='Signed opening innovations and empty late queue')
    radius = persistence[1] * scales[1]
    require(0. <= radius < scales[1] - STATE and
            abs(root[1] - expected[1]) <= radius + STATE, 'Opening material sign and single-lag history')


def _transition(t, parent, allocation, children, scales, persistence):
    m = t.m
    full = timed.transition(t, parent, allocation)
    require(full.shape == (len(parent), 16, 27), 'Sixteen ordered original outcomes')
    np.testing.assert_allclose(full, m.successors(parent, allocation), atol=STATE, rtol=0.,
                               err_msg='Original four-innovation state transition')
    np.testing.assert_allclose(full[:, 1::2].reshape(-1, 27), children, atol=STATE, rtol=0.,
                               err_msg='Ordered stored high-collateral children')
    demand_base = (persistence[0] * parent[:, 0] +
                   m.later / m.now * (parent[:, 0] - parent[:, 23]) + parent[:, 24])
    np.testing.assert_allclose(full[:, :, 23], np.broadcast_to(demand_base[:, None], full.shape[:2]),
                               atol=STATE, rtol=0., err_msg='Predetermined demand news')
    baseline = np.column_stack((demand_base, parent[:, 1:4] * persistence[1:]))
    innovations = full[:, :, :4] - baseline[:, None, :]
    np.testing.assert_allclose(innovations, np.broadcast_to(m.eps * scales, innovations.shape),
                               atol=STATE, rtol=0., err_msg='Demand, material, investment and collateral signs')
    return innovations[0, 1::2, 0]


def extract(t, k, j, x, v):
    """Return conditional target responses and unconditional log P/Q endpoints.

    k indexes the eight opening pairs. Stored paths use the positive collateral
    representative. The caller authenticates the input receipts and installs
    the full identity or both arm. The first output has target demand rows [-,+]
    and #608 columns [change in log P, log Q, log stock, level of log F/P].
    The second has [parent, child] rows and [log P, log Q] columns. All means
    use the original equal weights and retain each target's own parent.
    """
    screen.old.informed._index(k, range(8))
    screen.old.informed._index(j, (1, 2))
    screen.old.informed._layout(x, v)
    m = t.m
    require(t.ix in (1, 3) and t.mode in ('near', 'free') and not t.extra and
            m.title_excluded == 0. and not hasattr(m, 'guard_rho') and
            (m.pickup_r, m.flex_k) in ((0., 0.), (.5 * m.e * (1. - m.late), m.u)),
            'Original #608 identity or both arm')
    timed.center(t)  # Original branch order, weights and two demand clocks.
    scales = np.asarray(m.p.shock_scales)
    persistence = np.asarray(m.p.shock_persistence)
    require(tuple(m.p.shock_names) == ('z_omega', 'z_m', 'z_pj', 'z_kappa') and
            np.isfinite(scales).all() and (scales > STATE).all() and
            np.isfinite(persistence).all(), 'Original shock labels and positive scales')
    _opening(m, k, x[0][0], scales, persistence)

    allocations = [t.allocation(x[i], v[i]) for i in range(j + 1)]
    for i in range(j):
        demand = _transition(t, x[i], allocations[i], x[i + 1], scales, persistence)
    y = {i: market.levels(allocations[i], market.model.observed(m, allocations[i])) for i in (j - 1, j)}
    changes, = market.market.transitions(y, j, 1)
    changes = changes.reshape(8**(j - 1), 8, 4)
    branch = np.stack([changes[:, mask].mean(axis=(0, 1)) for mask in (demand < 0., demand > 0.)])
    levels = np.stack([np.log(y[i][:, :2]).mean(0) for i in (j - 1, j)])
    np.testing.assert_allclose(branch.mean(0), changes.mean(axis=(0, 1)), atol=STATE, rtol=0.)
    np.testing.assert_allclose(branch.mean(0)[:2], levels[1] - levels[0], atol=STATE, rtol=0.)
    return branch, levels
