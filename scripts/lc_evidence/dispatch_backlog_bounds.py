"""#732. Is the implied pickup deficit deliverable now, later, or only in advance?"""
import argparse
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import dispatch_absorption_release as prior
from .record import ROOT, require, read, write_json


REG = ROOT/'references/lc_evidence_dispatch_backlog_20261229.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_backlog_20261229.json'
FILES = [*prior.FILES, REG, Path(__file__).resolve()]
A, B, EPS = prior.A, prior.B, prior.EPS
MODES = ('clear', 'replace', 'carry')
CASES = tuple(pre+m for pre in ('late_', 'either_') for m in MODES)


def raw_ranges(x, box):
    """Sharp balance projections *before* pickup and title restrictions.

    z = F1-f1. T = z+F2-f2. K = T-loss*max(z,0). All are increasing
    in the first deviation; after substitution their stock coefficients at
    the shared endpoint are +1, loss and either loss or zero. Both output
    coefficients are nonpositive. The same printed observation therefore
    attains each side of all three ranges (including the prior-Q divisor).
    """
    _, lo, hi = box
    loss = 1.-A
    net = x['picked']+x['flex']+loss*x['prev_physical']
    result = {}
    for key, left, right, sign in [('low', lo, hi, 1.), ('high', hi, lo, -1.)]:
        p, u, _, _, v, _ = right
        r = 1.+sign*B
        first = left[3]-right[2]-r*u
        # For either z sign, the net contribution divided by prior output
        # is negative, so take the smaller divisor at the lower bound.
        second = left[5]-left[3]-r*v+loss*u
        require(first < 0. and second+first < 0., 'Positive survey exits under the two bands')
        z = net[:, 0]+first/left[0]
        total = net[:, 1]-loss*x['q'][:, 0]+second/left[0]+(1.+loss)*z
        outstanding = total-loss*np.maximum(z, 0.)
        result.update({name+'_'+key: v for name, v in zip(('z', 'total', 'net'),
                                                           (z, total, outstanding), strict=True)})
    for key in ('z', 'total', 'net'):
        require((result[key+'_low'] <= result[key+'_high']+EPS).all(), 'Ordered shifts')
    return result


def rows(x, early, mode):
    """Az + bK <= h dot printed levels. p scales the frozen D units.

    f1=F1-z, f2=F2+a*z-K on a late branch, F2+z-K on early.
    Seller stock is physical stock net of the unchanged prepared and paid
    lots. Reserving the outstanding units *inside* this stock avoids a
    second subtraction in the next loss calculation.
    """
    require(mode in MODES, 'One registered terminal condition')
    n = len(x['q'])
    z, k, p, u, s0, s1, v, s2 = np.eye(8)[:, None, :]
    terms = []
    def add(*items):
        terms.extend(np.broadcast_to(t, (n, 8)) for t in items)

    def quantity(name, j):
        return x[name][:, j:j+1]*p

    f1, f2 = quantity('flex', 0), quantity('flex', 1)
    if early:
        add(z, -z-f2)
        pending, moved = 0., z
    else:
        add(-z)
        pending, moved = z, A*z
    add(-k)
    if mode == 'clear':
        add(k)
    if mode == 'replace':
        # After crediting the whole old lot, at most the unfilled part
        # of the second benchmark may be kept as a new backlog.
        add(k-f2-(z if early else 0.))
    stock = quantity('prev_physical', 0)
    for j, (output, change, pickup, reserve) in enumerate(
            ((u, s1-s0, f1-z, pending), (v, s2-s1, f2+moved-k, k))):
        delta = output-quantity('picked', j)-pickup-(1.-A)*stock
        stock = stock+delta
        unsold = stock-quantity('physical', j)+quantity('free', j)
        add(-pickup, quantity('batch', j)-output, reserve-unsold,
            change-delta-B*output, delta-change-B*output)
    constraints = np.stack(terms, axis=1)
    lhs = constraints[0, :, :2]
    require(np.array_equal(np.broadcast_to(lhs, constraints[:, :, :2].shape), constraints[:, :, :2]),
            'Common left-hand side for all paths')
    return lhs, -constraints[:, :, 2:]


def project(lhs, rhs):
    """Eliminate z from a*z+b*K <= rhs. Return the exact interval for K."""
    a, b = lhs.T
    lower, upper = np.full(len(rhs), -np.inf), np.full(len(rhs), np.inf)
    possible = np.ones(len(rhs), dtype=bool)

    def impose(slope, bound):
        if slope < -1.e-12:
            np.maximum(lower, bound/slope, out=lower)
        elif slope > 1.e-12:
            np.minimum(upper, bound/slope, out=upper)
        else:
            possible[:] &= bound >= -EPS

    for i in np.flatnonzero(abs(a) <= 1.e-12):
        impose(b[i], rhs[:, i])
    for i in np.flatnonzero(a > 1.e-12):
        for j in np.flatnonzero(a < -1.e-12):
            impose(b[i]/a[i]-b[j]/a[j], rhs[:, i]/a[i]-rhs[:, j]/a[j])
    return possible & (lower <= upper+EPS), lower, upper


def evaluate(x, box, early, mode):
    mid, lo, hi = box
    lhs, coef = rows(x, early, mode)
    rhs = coef@mid
    center, minimum, _ = project(lhs, rhs)
    # Independent row bounds can reject, never approve. Resolve every
    # remaining ambiguous address using *one* common vector of observations.
    outer = project(lhs, rhs+abs(coef)@(hi-mid))[0]
    rounded = center.copy()
    bounds = [(None, None), (0., None), *zip(lo, hi, strict=True)]
    with catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads.*', category=OptimizeWarning)
        for i in np.flatnonzero(outer & ~center):
            matrix = np.column_stack((lhs, -coef[i]))
            ans = linprog(np.zeros(8), A_ub=matrix, b_ub=np.zeros(len(lhs)), bounds=bounds,
                          method='highs-ds', options=dict(threads=1, primal_feasibility_tolerance=1.e-10,
                                                         dual_feasibility_tolerance=1.e-10))
            if ans.status == 2:
                continue
            require(ans.status == 0 and np.isfinite(ans.x).all() and ans.x[1] >= -EPS
                    and (ans.x[2:] >= lo-EPS).all() and (ans.x[2:] <= hi+EPS).all()
                    and (matrix@ans.x <= EPS).all(), 'Valid common physical witness')
            rounded[i] = True
    return center, rounded, np.where(center, minimum, np.inf)


def window(x, box):
    first = raw_ranges(x, (box[0],)*3)
    printed = raw_ranges(x, box)
    masks, levels = {}, {}
    for label, ranges in (('', first), ('_printed', printed)):
        for key, array in ranges.items():
            levels[key+label] = array
        masks['must_advance'+label] = ranges['z_high'] < -EPS
        masks['terminal_excess'+label] = ranges['net_high'] < -EPS
        masks['must_retain'+label] = ranges['net_low'] > EPS
    reference = prior.bounds.screen(x, box, True)
    for mode in MODES:
        late = evaluate(x, box, False, mode)
        if mode == 'clear':
            for ours, old in zip(late[:2], reference, strict=True):
                np.testing.assert_array_equal(ours, old)
        # For an early first delivery there is no first shortage to carry.
        if mode != 'carry':
            early = evaluate(x, box, True, mode)
        for i, suffix in enumerate(('', '_printed')):
            masks['late_'+mode+suffix] = late[i]
            masks['either_'+mode+suffix] = late[i] | early[i]
        for key, values in [('late_', late[2]), ('either_', np.minimum(late[2], early[2]))]:
            ok = masks[key+mode]
            require((np.isfinite(values) == ok).all() and (values[ok] >= -EPS).all(),
                    'Nonnegative retained inventory')
            if mode != 'clear':
                levels[key+mode+'_min_mass'] = np.where(ok, values, 0.)
    for suffix in ('', '_printed'):
        for pre in ('late_', 'either_'):
            a, b, c = (masks[pre+m+suffix] for m in MODES)
            require((a <= b).all() and (b <= c).all()
                    and not np.any(c & masks['terminal_excess'+suffix])
                    and not np.any(a & masks['must_retain'+suffix]),
                    'Physical histories respect projected ranges')
    return dict(n=len(x['q']), rates=prior.stats(masks), amounts=prior.stats(levels))


def pool(items):
    n = len(items)
    result = prior.pool([u['rates'] for u in items], tuple(items[0]['rates']))
    result['paths'] = sum(u['n'] for u in items)
    result['amounts'] = {k: sum(u['amounts'][k] for u in items)/n for k in items[0]['amounts']}
    return result


def signature():
    return prior.src.linked.choice.signature(FILES)


def calculate(folder):
    old = read(folder/'summary.json')
    prior.verify(old)
    data = list(prior.src.load(folder))
    details, build = {}, []
    for i in prior.src.linked.seq.pairs():
        day, first, arms = data[i]
        second = data[i+1][1]
        x = prior.prepare(arms['D'], arms['D']['prev_q'][:, :1])
        details[day] = window(x, prior.bounds.box(first, second))
        if first[6] > first[4]:
            build.append(details[day])
        print('Continuous windows', len(details), flush=True)
    summary = dict(id=732, source=signature(), all=pool(list(details.values())), build=pool(build))
    for suffix in ('', '_printed'):
        benchmark = old['scenarios']['D_matched']['pair']
        for key in ('mean', 'support', 'universal'):
            require(summary['build'][key]['late_clear'+suffix] == benchmark[key]['additive'+suffix],
                    'Same #726 D clearing test')
    return summary, details


def verify(summary):
    spec = read(REG)
    require(summary['source'] == signature() and summary['id'] == spec['id'] == 732 and
            spec['band'] == B == .01 and spec['survival'] == A == .99 and spec['tolerance'] == EPS,
            'Same signed sources and rules')
    for sample, n, paths in [('all', 20, 13824), ('build', 9, 8192)]:
        rec = summary[sample]
        stats, levels = rec['mean'], rec['amounts']
        require(rec['n'] == n and rec['paths'] == paths and all(np.isfinite(list(levels.values()))),
                'Complete paired support and finite moments')
        for name, mass in stats.items():
            count = rec['support'][name]
            full = rec['universal'][name]
            require(type(count) is type(full) is int and 0 <= full <= count <= n and
                    full/n-EPS <= mass <= count/n+EPS, 'Bounds from monthly coverage')
        for suffix in ('', '_printed'):
            for pre in ('late_', 'either_'):
                a, b, c = (stats[pre+m+suffix] for m in MODES)
                require(a <= b <= c and c+stats['terminal_excess'+suffix] <= 1.+EPS and
                        a+stats['must_retain'+suffix] <= 1.+EPS, 'Nested clearance and carry sets')
            for mode in MODES:
                require(stats['late_'+mode+suffix] <= stats['either_'+mode+suffix],
                        'Early credit is an option')
        for name in CASES:
            require(stats[name] <= stats[name+'_printed'], 'Joint precision relaxation')
        for key in ('z', 'total', 'net'):
            require(levels[key+'_low_printed'] <= levels[key+'_low']+EPS <= levels[key+'_high']+EPS
                    <= levels[key+'_high_printed']+2.*EPS, 'Projection ranges')
    return prior.src.linked.choice.hash_object(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    require(bool(args.inputs) == bool(args.out), 'Both private paths or neither')
    if args.inputs:
        require(not args.out.resolve().is_relative_to(ROOT), 'Outside source tree')
        body, detail = calculate(args.inputs)
        print('Verified physical paths', verify(body))
        for file, payload in [('details.json', detail), ('summary.json', body)]:
            path = args.out/file
            if not path.exists():
                write_json(path, payload)
            require(read(path) == payload, 'Same private replay')
    else:
        print('Portable aggregate checks', verify(read(PUBLIC)))
