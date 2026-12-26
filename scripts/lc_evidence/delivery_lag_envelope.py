"""#579. Within-date necessary support checks for the paired #571 scan."""
from pathlib import Path

import numpy as np

from . import delivery_flow as flow, delivery_lag_physical as lag
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_envelope_20261226.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*lag.FILES, *flow.FILES, REG, Path(__file__).resolve()]))
EPS = flow.EPS
check = lag.physical.check
validate_counts = lag.physical.report.validate_counts


def coordinates(pairs, arm, layer):
    """Use #486 units before relaxing any weights, never a ratio of branch means."""
    def col(key):
        parts = [pairs[k][arm]['values'][key] for k in range(8)]
        require(all(a.shape == (8**layer,) and np.isfinite(a).all() for a in parts),
                'Full support at the registered child layer')
        return np.concatenate(parts)
    q, start, end, growth, delivery, due, ds = map(col, (
        'output', 'opening', 'closing', 'log_output', 'delivery', 'due', 'ds'))
    means, exits, rate = lag.ratios(pairs, arm)
    previous = q/np.exp(growth)
    z = flow.coordinates(q, previous, end, start, 1.-rate)
    check(z[:, 2]-exits, 'Exit including loss', EPS)
    check(z[:, 3]-delivery/previous, 'Implied physical delivery', EPS)
    check(z[:, 3]-(due+ds)/previous, 'Committed and flexible delivery', EPS)
    check(z.mean(0)-means[:4], 'Same mean coordinates as #571', EPS)
    return z, rate


def extrema(z, a):
    """All vertices with a fixed mean production use at most two distinct rows."""
    same = z[z[:, 0] == a, 1:3]
    left, right = z[z[:, 0] < a], z[z[:, 0] > a]
    candidates = [same]
    if len(left) and len(right):
        p = left[:, None, :3]
        q = right[None, :, :3]
        w = ((a-p[:, :, 0])/(q[:, :, 0]-p[:, :, 0]))[:, :, None]
        require(np.all((w >= 0.) & (w <= 1.)), 'Nonnegative interpolating weights')
        mix = (1.-w)*p+w*q
        check(mix[:, :, 0]-a, 'Fixed production at every vertex')
        candidates.append(mix[:, :, 1:].reshape(-1, 2))
    values = np.concatenate(candidates)
    require(len(values), 'Unreachable exact production')
    lower, upper = values.min(0), values.max(0)
    check(lower+upper[::-1]-a, 'Opposite inventory and exit endpoints')
    return lower, upper


def day(z, y):
    """Private flags. Each common-weight hull and fixed-output LP is from #486."""
    require(z.ndim == 2 and z.shape[1] == 4 and len(z) and y.shape == (4,)
            and np.isfinite(z).all() and np.isfinite(y).all(), 'Finite #486 balance coordinates')
    check(z[:, 0]-z[:, 1]-z[:, 2], 'Branch net exit')
    check(y[0]-y[1]-y[2], 'Survey net exit')
    result = flow.test(z, y)
    hit = np.abs(z-y) <= EPS
    flags = {}
    for j, name in enumerate(flow.KINDS[:3]):
        flags[name+'_at_branch'] = hit[:, j].any()
        flags[name+'_in_range'] = result[name] <= EPS
    flags['joint_at_branch'] = hit[:, :2].all(1).any()
    flags['joint_in_hull'] = result['high'] <= EPS
    flags['marginals_only'] = (flags['production_in_range'] and flags['change_in_range']
                               and not flags['joint_in_hull'])
    reachable = result['slice_status'] == 'reachable'
    require(reachable == (z[:, 0].min() <= y[0] <= z[:, 0].max()),
            'Same unexpanded production interval as #486')
    flags.update(production_feasible=reachable, production_unreachable=not reachable,
                 fixed_exit_too_high=False, fixed_exit_too_low=False, fixed_exit_match=False,
                 fixed_direction_feasible=False, fixed_direction_impossible=False,
                 direction_only=False)
    if reachable:
        (bmin, cmin), (bmax, cmax) = extrema(z, y[0])
        gap = max(0., cmin-y[2], y[2]-cmax)
        check(gap-max(0., bmin-y[1], y[1]-bmax), 'Fixed inventory and exit gaps coincide')
        check(gap-result['fixed_exit_gap'], 'Enumerated and linear program exit gaps agree', EPS)
        require((gap <= EPS) == (result['fixed_exit_gap'] <= EPS), 'Unambiguous fixed-exit status')
        if y[1] > EPS:
            possible = bmax > EPS
        elif y[1] < -EPS:
            possible = bmin < -EPS
        else:
            possible = bmin <= EPS and bmax >= -EPS
        flags.update(fixed_exit_too_high=cmin-y[2] > EPS, fixed_exit_too_low=y[2]-cmax > EPS,
                     fixed_exit_match=gap <= EPS, fixed_direction_feasible=possible,
                     fixed_direction_impossible=not possible, direction_only=possible and gap > EPS)
        require(gap > EPS or flags['joint_in_hull'], 'Fixed-output match implies joint feasibility')
    return {k:int(v) for k, v in flags.items()}


def summarize(records, panel):
    """Complete signed in-memory records only. Internal arm 558 denotes the #571 candidates."""
    require(PLAN['id'] == 579 and PLAN['tolerance'] == EPS == lag.EPS and len(lag.DAYS) == 22
            and set(records) == set(lag.DAYS) <= set(panel)
            and all(set(r) == set(range(8)) and all(type(k) is int for k in r) for r in records.values()),
            'Complete 22-target paired support required')
    data = {'544': [], '571': []}
    for d in lag.DAYS:
        layer = lag.market.opening(d)[1]-1
        old, new = [coordinates(records[d], arm, layer) for arm in lag.physical.ARMS]
        check(old[1]-new[1], 'Matched survival convention')
        y = lag.survey(panel[d], old[1])[:4]
        for key, (z, _) in zip(data, (old, new), strict=True):
            data[key].append(day(z, y))
    output = {}
    for arm, rows in data.items():
        c = {k:sum(v[k] for v in rows) for k in rows[0]}
        n = c['production_feasible']
        require(n+c['production_unreachable'] == len(rows) == 22
                and n == c['fixed_exit_match']+c['fixed_exit_too_low']+c['fixed_exit_too_high']
                and n == c['fixed_direction_feasible']+c['fixed_direction_impossible'],
                'Separate directional and magnitude partitions at exact production')
        output[arm] = dict(targets=len(rows), **c)
    validate_counts(output)
    return output
