"""Check #637 strict margins on the full sibling support of each reduced node."""

import math
from pathlib import Path

import numpy as np

from . import dispatch_violation as violation
from .record import require


six, screen = violation.six, violation.screen
FILES = list(dict.fromkeys([*violation.FILES, *screen.FILES, Path(__file__).resolve()]))
EXCLUDED = {'urgency', 'inv', 'debt_D'}
PARENT_BATCH = 80
MARGIN_TOLERANCE = 1.e-11


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _registered(result, depth):
    expected = {}
    require(_finite(result['minimum']) and isinstance(result['issues'], dict), 'Original #637 minimum and issues')
    for name, layers in result['issues'].items():
        require(isinstance(layers, dict) and layers, 'Original #637 margin layers')
        for j, entry in layers.items():
            require(j in {str(k) for k in range(depth+1)}, 'Original #637 layer index')
            rows = entry['rows']
            limit = 8**int(j)
            require(type(rows) is list and rows and all(type(r) is int and 0 <= r < limit for r in rows),
                    'Original #637 row bounds')
            addresses = np.asarray(rows, dtype=np.intp)
            require(np.all(addresses[1:] > addresses[:-1]) and type(entry['worst']) is int
                    and entry['worst'] in rows and _finite(entry['minimum']) and entry['minimum'] <= 0.,
                    'Original #637 rows must be sorted, unique and include the worst address')
            expected[int(j),name] = dict(addresses=addresses, entry=entry, seen=0, worst=None, minimum=math.inf)
    return expected


def _margins(t, states, policy):
    allocation = t.allocation(states, policy)
    values = screen.accounts.detail(t, states, allocation)['margins']
    require(EXCLUDED < values.keys(), 'Original strict margin fields')
    result = {k:np.asarray(v) for k,v in values.items() if k not in EXCLUDED}
    require(all(v.shape == (len(states),) and np.isfinite(v).all() and np.isrealobj(v)
                for v in result.values()), 'One finite real strict margin per node')
    return result


def _block(expected, j, start, reduced, twins=None):
    if twins is not None:
        require(twins.keys() == reduced.keys(), 'The full and reduced margin fields differ')
    counts = [0, 0]
    minima = [math.inf, math.inf]
    for name, values in reduced.items():
        mask = values <= 0.
        expanded = values if twins is None else twins[name]
        if twins is not None:
            require(expanded.shape == (2*len(values),), 'One retained and one unretained twin per row')
            require(np.array_equal(expanded[1::2] <= 0., mask) and
                    np.array_equal(expanded[::2] <= 0., mask), 'Contrary strict violation coverage on a twin')
        local = int(np.argmin(values))
        minimum = float(values[local])
        minima[0] = min(minima[0], minimum)
        minima[1] = min(minima[1], float(expanded.min()))
        rows = np.flatnonzero(mask)+start
        if not len(rows):
            continue
        saved = expected.get((j,name))
        require(saved is not None, 'Missing #637 violations for a reconstructed margin')
        seen = saved['seen']
        require(np.array_equal(rows, saved['addresses'][seen:seen+len(rows)]),
                'Original #637 violation addresses differ')
        saved['seen'] += len(rows)
        if minimum < saved['minimum']:
            saved.update(worst=start+local, minimum=minimum)
        counts[0] += len(rows)
        counts[1] += int(np.count_nonzero(expanded <= 0.))
    return counts, minima


def _same_states(stored, rebuilt, shift, cutoff):
    difference = stored-rebuilt
    if shift:
        difference[:,3] -= shift
    screen.arrival.rr.close(difference, 0., cutoff)


def _scan_sign(t, x, v, opening, offset, rho, report):
    depth = len(v)-1
    expected = _registered(report, depth)
    cutoff = screen.arrival.b.K['state']
    current = opening[None].copy()
    _same_states(x[0], current, offset, cutoff)
    (reduced, expanded), (reduced_min, expanded_min) = _block(expected, 0, 0, _margins(t, current, v[0]))
    edges = 0
    for j in range(1, depth+1):
        next_states = np.empty_like(x[j]) if j < depth else None
        for start in range(0, len(current), PARENT_BATCH):
            stop = min(start+PARENT_BATCH, len(current))
            parents = current[start:stop]
            z = t.allocation(parents, v[j-1][start:stop])
            twins = screen.timed.transition(t, parents, z)
            retained = t.move(parents, z)
            require(twins.shape == (len(parents),16,27) and retained.shape == (len(parents),8,27),
                    'Full and reduced successor blocks')
            screen.arrival.rr.close(twins[:,1::2]-retained, 0., cutoff)
            keep = retained.reshape(-1,27)
            child_rows = slice(8*start,8*stop)
            _same_states(x[j][child_rows], keep, offset*rho**j, cutoff)
            if next_states is not None:
                next_states[child_rows] = keep
            policy = v[j][child_rows]
            actual = _margins(t, keep, policy)
            full = _margins(t, twins.reshape(-1,27), np.repeat(policy,2,axis=0))
            (nr,ne), (mr,me) = _block(expected, j, 8*start, actual, full)
            reduced += nr
            expanded += ne
            reduced_min = min(reduced_min, mr)
            expanded_min = min(expanded_min, me)
            edges += 16*len(parents)
        current = next_states
    for saved in expected.values():
        entry = saved['entry']
        require(saved['seen'] == len(saved['addresses']) and saved['worst'] == entry['worst'] and
                abs(saved['minimum']-entry['minimum']) <= MARGIN_TOLERANCE,
                'Original #637 layer minimum or worst address differs')
    require(all(abs(m-report['minimum']) <= MARGIN_TOLERANCE for m in (reduced_min,expanded_min)),
            'Original #637 minimum differs on the complete support')
    return edges, reduced, expanded


def census(t, x, v, key, results):
    """Return counts of strict condition violations, with roots counted once per sign."""
    six.layout(x, v)
    m = t.m
    h,k,title = six.d5.model.PLAN['arms']['both']
    require(t.lam == 1. and not hasattr(m, 'guard_rho') and
            (m.pickup_r,m.flex_k,m.title_excluded) == (h*m.e*(1.-m.late),k*m.u,title),
            'Install the original full both specification before census')
    sign = key['sign']
    screen.old.informed._index(sign, range(1,16,2))
    require(type(results) is list and len(results) == 2 and all(type(r['sign']) is int for r in results)
            and [r['sign'] for r in results] == [sign, sign-1], 'Original pair of opening signs')
    scale, rho = m.p.shock_scales[3], m.p.shock_persistence[3]
    require(np.isfinite(scale) and scale > 0. and np.isfinite(rho) and rho >= 0., 'Original collateral persistence')
    original = t.s
    reduced = expanded = 0
    try:
        for result in results:
            sibling = result['sign']
            start = screen.old.root(t, key['cover'], sibling, key['ratio'], key['delta'])
            t.s = six.d5.model.opening(m, start)
            shift = 0. if sibling == sign else 2.*scale
            edges,nr,ne = _scan_sign(t, x, v, t.s, shift, rho, result)
            require(edges == six.EDGES, 'Complete six-step expanded support')
            reduced += nr
            expanded += ne
    finally:
        t.s = original
    return dict(edges_per_sign=six.EDGES, signs=2, reduced=reduced, expanded=expanded)
