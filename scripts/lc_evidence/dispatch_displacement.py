"""#740. Can makeup receipts alone displace enough new flexible purchases?"""
import argparse
from itertools import combinations
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import dispatch_backlog_bounds as old
from .record import ROOT, VERIFY, digest, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_displacement_20261229.json'
PUBLIC = VERIFY/REG.name
prior = old.prior
FILES = [*old.FILES, prior.PUBLIC, old.PUBLIC, REG, Path(__file__).resolve()]
A, B, EPS = old.A, old.B, old.EPS
CHILDREN = 8
MODES = ('direct', 'clear', 'limited', 'exact', 'loose')
RATES = (*MODES, 'retained', 'negative_K', 'negative_T', 'gap', 'extra', 'maximum', 'all_children')


def matrix(x, box, mode):
    """Rows in z,d,p,q1,s0,s1,q2,s2. The seller need not reserve canceled units."""
    require(mode in MODES, 'Known cancellation rule')
    raw = prior.bounds.constraints(x, box, match=True, displace=True)
    require(np.all(raw[:, :, -1] == 0.), 'Homogeneous matched-output accounting')
    z, d = np.eye(8)[:2]
    extra = dict(direct=[z, d], clear=[d], limited=[d-A*z],
                 exact=[d-A*z, A*z-d], loose=[])[mode]
    m = raw[:, :, :-1]
    if extra:
        m = np.concatenate([m, np.broadcast_to(extra, (len(m), len(extra), 8))], axis=1)
    require(np.all(m[:, :, :2] == m[0, :, :2]), 'Common first two columns')
    return m


def witness(block, box):
    """One z, six common survey levels and one d per selected successor."""
    _, lo, hi = box
    n, rows, size = block.shape
    require(size == 8 and 0 < n <= CHILDREN, 'A nonempty subset of one prefix')
    table = np.zeros((n, rows, 7+n))
    table[:, :, 0] = block[:, :, 0]
    table[:, :, 1:7] = block[:, :, 2:]
    for j in range(n):
        table[j, :, 7+j] = block[j, :, 1]
    terms = table.reshape(-1, 7+n)
    bounds = [(0., None), *zip(lo, hi, strict=True), *[(0., None)]*n]
    with catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads.*', category=OptimizeWarning)
        ans = linprog(np.zeros(7+n), A_ub=terms, b_ub=np.zeros(len(terms)), bounds=bounds,
                      method='highs-ds', options=dict(threads=1, primal_feasibility_tolerance=1.e-10,
                                                     dual_feasibility_tolerance=1.e-10))
    if ans.status == 2:
        return False
    require(ans.status == 0 and np.isfinite(ans.x).all(), 'Definite joint feasibility outcome')
    z, levels, d = ans.x[0], ans.x[1:7], ans.x[7:]
    check = np.column_stack((np.full(n, z), d, np.broadcast_to(levels, (n, 6))))
    require(z >= -EPS and d.min() >= -EPS and (levels >= lo-EPS).all() and (levels <= hi+EPS).all()
            and (np.einsum('nri,ni->nr', block, check) <= EPS).all(), 'Validated original constraints')
    return True


def feasible(m, box):
    mid, lo, hi = box
    lhs, coef = m[0, :, :2], -m[:, :, 2:]
    rhs = coef@mid
    center = old.project(lhs, rhs)[0]
    # Separate row extrema are only a rejection filter.
    outer = old.project(lhs, rhs+abs(coef)@np.maximum(hi-mid, mid-lo))[0]
    require((center <= outer).all(), 'Enclosing interval test')
    printed = center.copy()
    for j in np.flatnonzero(outer & ~center):
        printed[j] = witness(m[j:j+1], box)
    return center, printed


def intervals(x, mid):
    """Independently eliminate d. The second stock band constrains d-z."""
    q = mid[[1, 4]]
    shift = q-x['q']
    gap = mid[[3, 5]]-mid[[2, 3]]-(x['physical']-x['prev_physical'])-shift
    gap[:, 1] += (1.-A)*shift[:, 0]
    (l, a), (u, b) = (v.T for v in (gap-B*q, gap+B*q))
    f1, f2 = x['flex'].T
    floor = np.maximum(0., -x['free'][:, 1]-A*shift[:, 0]-shift[:, 1])
    base = ((q+EPS >= x['batch']).all(1) & (x['free'][:, 0]+shift[:, 0] >= -EPS)
            & (floor <= f2+EPS))
    lower = np.maximum.reduce([l, floor-b, floor/A])
    upper = np.minimum.reduce([u, f1, f2-a, -a/(1.-A)])
    ok = base & (lower <= upper+EPS)
    return np.where(ok, lower, np.inf), np.where(ok, upper, -np.inf)


def overlap(lower, upper):
    """For closed nonempty intervals a maximum occurs at a left endpoint."""
    lo, hi = (v.reshape(-1, CHILDREN) for v in (lower, upper))
    hit = (lo[:, :, None] <= lo[:, None, :]+EPS) & (hi[:, :, None] >= lo[:, None, :]-EPS)
    return hit.sum(1).max(1)


def common(m, box, counts, printed):
    """Try subsets largest first. Center overlap is a certified lower bound."""
    best = counts.copy()
    for i, hit in enumerate(printed.reshape(-1, CHILDREN)):
        candidates = np.flatnonzero(hit)+CHILDREN*i
        for k in range(len(candidates), counts[i], -1):
            if any(witness(m[list(indices)], box) for indices in combinations(candidates, k)):
                best[i] = k
                break
    return best


def deficits(x, box):
    """#732 relaxation before title restrictions, including possible early delivery."""
    raw = old.raw_ranges(x, box)
    t, k = raw['total_high'], raw['net_high']
    # Independent most favorable survey corner. Maximize both balance allowances.
    _, lo, hi = box
    first = (hi[3]-lo[2]-(1.-B)*lo[1])/hi[0]
    second = (hi[5]-hi[3]-(1.-B)*lo[4])/hi[0]
    opening = x['prev_physical'][:, 0]
    gate = x['picked']+x['flex']
    z = gate[:, 0]+first+(1.-A)*opening
    # The first stock change, not first net exit, enters second-period spoilage.
    prior_change = first+lo[1]/hi[0]
    total = z+gate[:, 1]+second+(1.-A)*(opening+prior_change)
    np.testing.assert_allclose(t, total, atol=EPS, rtol=0.)
    np.testing.assert_allclose(k, total-(1.-A)*np.maximum(z, 0.), atol=EPS, rtol=0.)
    return k < -EPS, t < -EPS


def window(x, box):
    modes = {}
    for mode in MODES:
        m = matrix(x, box, mode)
        modes[mode] = feasible(m, box)
        if mode == 'limited':
            lo, hi = intervals(x, box[0])
            np.testing.assert_array_equal(np.isfinite(lo), modes[mode][0])
            center = overlap(lo, hi)
            maxima = center, common(m, box, center, modes[mode][1])
    modes['retained'] = old.evaluate(x, box, False, 'replace')[:2]
    for mode in ('clear', 'loose'):
        benchmark = prior.bounds.screen(x, box, True, displace=(mode == 'loose'))
        for result, previous in zip(modes[mode], benchmark, strict=True):
            np.testing.assert_array_equal(result, previous)
    out = {}
    for j, label in enumerate(('center', 'printed')):
        tests = {name: both[j] for name, both in modes.items()}
        k, t = deficits(x, box if j else (box[0],)*3)
        tests.update(negative_K=k, negative_T=t, gap=k & ~t,
                     extra=tests['limited'] & ~tests['clear'])
        for first, second in (('direct', 'clear'), ('direct', 'exact'), ('exact', 'limited'),
                              ('clear', 'limited'), ('limited', 'loose'), ('clear', 'retained'),
                              ('retained', 'loose'), ('negative_T', 'negative_K')):
            require((tests[first] <= tests[second]).all(), 'Nested physical sets')
        counts = maxima[j]
        require(not (k & tests['loose']).any() and
                (counts <= tests['limited'].reshape(-1, CHILDREN).sum(1)).all(),
                'Upper bound from individual children and joint balance')
        rates = prior.stats(tests)
        rates.update(maximum=float(counts.mean()/CHILDREN), all_children=float((counts == CHILDREN).mean()))
        out[label] = rates
    return out


def signature():
    return prior.src.linked.choice.signature(FILES)


def pool(series):
    items = [u for u, _ in series]
    result = dict(paths=sum(n for _, n in series), prefixes=sum(n//CHILDREN for _, n in series))
    for label in ('center', 'printed'):
        result[label] = prior.pool([u[label] for u in items], RATES)
    return result


def compute(folder):
    spec = read(REG)
    require(not folder.resolve().is_relative_to(ROOT) and
            digest(folder/'manifest.json') == spec['manifest_sha256'],
            'Exact original #726 archive outside the repository')
    require(read(folder/'summary.json') == read(prior.PUBLIC), 'Same #726 release')
    prior.verify(read(prior.PUBLIC))
    data = list(prior.src.load(folder))
    full, build = {}, []
    for i in prior.src.linked.seq.pairs():
        day, row, arms = data[i]
        d = arms['D']
        x = prior.prepare(d, d['prev_q'][:, :1])
        v = window(x, prior.bounds.box(row, data[i+1][1]))
        full[day] = v, len(x['q'])
        if row[6] > row[4]:
            build.append(full[day])
    counts = {}
    for label in ('center', 'printed'):
        for which in ('negative_K', 'negative_T'):
            dates = [dt for dt, (v, _) in full.items() if v[label][which] == 1.]
            require(set(spec['counterexamples']) <= set(dates), 'Four #732 counterexamples survive')
            if label == 'printed':
                require(dates == spec['counterexamples'], 'Exact four negative upper bounds')
            counts[label+'_'+which] = len(dates)
    return dict(id=740, source=signature(), all=pool(list(full.values())), build=pool(build),
                universal_deficits=counts)


def verify(body):
    spec = read(REG)
    back = read(old.PUBLIC)
    old.verify(back)
    require(set(body) == {'id', 'source', 'all', 'build', 'universal_deficits'} and
            body['id'] == spec['id'] == 740 and body['source'] == signature()
            and spec['children'] == CHILDREN == 8 and spec['survival'] == A == .99
            and spec['band'] == B == .01 and spec['tolerance'] == EPS == 1.e-9
            and spec['counterexamples'] == ['2024-11', '2025-08', '2025-10', '2026-03'],
            'Signed sources, original benchmark and assessment rules')
    for group, n, paths in [('all', 20, 13824), ('build', 9, 8192)]:
        rec = body[group]
        require(set(rec) == {'paths', 'prefixes', 'center', 'printed'} and
                rec['paths'] == paths == CHILDREN*rec['prefixes'], 'Original two-date support')
        for label, suffix in [('center', ''), ('printed', '_printed')]:
            block = rec[label]
            require(block['n'] == n and set(block) == {'n', 'mean', 'support', 'universal'}
                    and all(set(block[key]) == set(RATES) for key in ('mean', 'support', 'universal')),
                    'Fixed set of aggregate results')
            mean = block['mean']
            for name, value in mean.items():
                full, count = block['universal'][name], block['support'][name]
                require(type(full) is type(count) is int and 0 <= full <= count <= n and
                        0. <= value <= 1. and full/n-EPS <= value <= count/n+EPS, 'Valid window mass')
            for key in ('mean', 'support', 'universal'):
                vals = block[key]
                require(vals['direct'] <= vals['clear'] <= vals['limited'] <= vals['loose']
                        and vals['direct'] <= vals['exact'] <= vals['limited']
                        and vals['clear'] <= vals['retained'] <= vals['loose']
                        and vals['all_children'] <= vals['maximum'] <= vals['limited']
                        and vals['negative_T'] <= vals['negative_K'], 'Physical nesting')
                for current, previous in [('negative_K', 'terminal_excess'), ('clear', 'late_clear'),
                                          ('retained', 'late_replace')]:
                    require(vals[current] == back[group][key][previous+suffix], 'Reproduce #732')
            require(abs(mean['negative_K']-mean['negative_T']-mean['gap']) <= EPS
                    and abs(mean['limited']-mean['clear']-mean['extra']) <= EPS
                    and mean['negative_K']+mean['loose'] <= 1.+EPS, 'Rate identities')
            if group == 'build':
                match = read(prior.PUBLIC)['scenarios']['D_matched']['pair']['mean']
                require(mean['loose'] == match['displace'+suffix], 'Reproduce #726 cancellation')
        for key in ('mean', 'support', 'universal'):
            c, p = rec['center'][key], rec['printed'][key]
            for name in (*MODES, 'retained', 'maximum', 'all_children'):
                require(c[name] <= p[name], 'Joint uncertainty includes printed centers')
            for name in ('negative_K', 'negative_T'):
                require(c[name] >= p[name], 'Unavoidable deficits cannot increase')
    require(body['universal_deficits'] ==
            {label+'_'+which: body['all'][label]['universal'][which]
             for label in ('center', 'printed') for which in ('negative_K', 'negative_T')}
            and body['universal_deficits']['printed_negative_T'] ==
            body['universal_deficits']['printed_negative_K'] == 4, 'Counterexample counts')
    return prior.src.linked.choice.hash_object(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.inputs is not None, 'Publication requires the signed input panel')
    if args.inputs:
        result = compute(args.inputs)
        verify(result)
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC, result)
        require(read(PUBLIC) == result, 'Exact local replay of all aggregates')
    print('Private replay' if args.inputs else 'Portable summaries only', verify(read(PUBLIC)))
