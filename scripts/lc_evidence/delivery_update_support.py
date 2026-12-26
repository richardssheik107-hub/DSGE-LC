"""#554. Weight-only support of announced plans and prior quotes in saved #544 trees."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from .record import ROOT, check_hashes, digest, fingerprints, mapped, private_directory, read, require, rows, write_json

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
from scipy.optimize import linprog


REG = ROOT/'references/lc_evidence_delivery_update_support_20261226.json'
TOL = 1.e-9
LINK = 1.e-11
METHODS = ('log', 'levels')
OPTIONS = ('point', 'plan_display')
SCENARIOS = ('parent_plan', 'execution_fixed_children', 'execution_free_children')
STATES = ('inside', 'outside', 'uncertain')
MEASURES = ('plan', 'premium', 'joint')


def classify(lower, upper):
    if upper <= TOL:
        return 'inside'
    return 'outside' if lower > TOL else 'uncertain'


def feasibility(numerators, denominators, bounds, method):
    """Minimize common nonnegative slack and certify primal and dual bounds."""
    require(method in METHODS and numerators.ndim == 2 and numerators.shape == denominators.shape
            and numerators.shape[1] == 2 and len(numerators) > 0 and
            min(numerators.min(), denominators.min()) > 0. and np.isfinite(numerators).all()
            and np.isfinite(denominators).all() and bounds.shape == (2, 2)
            and np.isfinite(bounds).all() and np.all(bounds[:, 0] <= bounds[:, 1]),
            'Two positive model ratios and two closed log observation intervals')
    lo, hi = bounds.T
    if method == 'log':
        points = np.log(numerators/denominators)
        A = np.concatenate((points-hi, lo-points), axis=1).T
    else:
        scale = np.median(denominators, axis=0)
        A = np.concatenate(((numerators-np.exp(hi)*denominators)/scale,
                            (np.exp(lo)*denominators-numerators)/scale), axis=1).T
    return certify(A)


def certify(A):
    """For A w <= slack, any feasible dual mass gives a direct finite lower bound."""
    n = A.shape[1]
    require(A.shape == (4, n) and n > 0 and np.isfinite(A).all(), 'Finite normalized support constraints')
    scale_guard = 64*np.finfo(float).eps*(1.+float(np.abs(A).max()))
    marginals = {}
    for j, label in enumerate(MEASURES[:2]):
        marginal_gap = max(0., float(A[j].min()), float(A[j+2].min()))
        # The two residuals sum to a nonpositive quantity for every admissible row.
        # If opposite sides bracket zero, independent mixing has zero slack.
        marginals[label] = dict(status=classify(max(0., marginal_gap-scale_guard),
                                                marginal_gap+scale_guard), gap=marginal_gap)
    result = linprog(np.r_[np.zeros(n), 1.], A_ub=np.column_stack((A, -np.ones(4))),
                     b_ub=np.zeros(4), A_eq=np.r_[np.ones(n), 0.][None, :], b_eq=[1.],
                     bounds=(0., None), method='highs-ds',
                     options={'dual_feasibility_tolerance': 1.e-10, 'primal_feasibility_tolerance': 1.e-10})
    require(result.success and np.isfinite(result.x).all(), 'Bounded joint simplex optimization')
    weights = np.maximum(0., result.x[:-1])
    require(weights.sum() > 0., 'Nonzero simplex witness')
    weights /= weights.sum()
    dual = np.maximum(0., -result.ineqlin.marginals)
    dual /= max(1., float(dual.sum()))*(1.+16*np.finfo(float).eps)
    require(np.isfinite(dual).all() and dual.sum() <= 1., 'Feasible nonnegative dual mass')
    lower = max(0., float((dual@A).min())-scale_guard)
    upper = max(0., float((A@weights).max()))+scale_guard
    require(0. <= lower <= upper and upper-lower < max(5*TOL, 8*scale_guard),
            'Independent primal and dual bounds reconcile')
    indices = np.flatnonzero(weights)
    return dict(**marginals, joint=dict(status=classify(lower, upper), lower=lower, upper=upper,
                                        indices=indices.tolist(), weights=weights[indices].tolist(),
                                        dual=dual.tolist()))


def support(parent, execution, bounds):
    """Columns of parent are H, Q, F, P. Execution contains eight next Q per row."""
    parent = np.asarray(parent, dtype=float)
    execution = np.asarray(execution, dtype=float)
    require(parent.ndim == 2 and parent.shape[1] == 4 and execution.shape == (len(parent), 8)
            and np.isfinite(parent).all() and np.isfinite(execution).all() and
            min(parent.min(), execution.min()) > 0., 'One positive parent decision and eight child executions')
    numerator, denominator = parent[:, [0, 2]], parent[:, [1, 3]]
    child_num = np.repeat(numerator, 8, axis=0)
    child_num[:, 0] = execution.ravel()
    child_den = np.repeat(denominator, 8, axis=0)
    free = (child_num, child_den)
    result = {}
    for method in METHODS:
        # With original uniform child probabilities, average in the requested coordinates.
        fixed = numerator.copy()
        fixed[:, 0] = (np.exp(np.log(execution).mean(1)) if method == 'log' else execution.mean(1))
        data = dict(zip(SCENARIOS, ((numerator, denominator), (fixed, denominator), free), strict=True))
        result[method] = {label: feasibility(*pair, bounds, method) for label, pair in data.items()}
        for key in MEASURES:
            restricted = result[method]['execution_fixed_children'][key]['status']
            relaxed = result[method]['execution_free_children'][key]['status']
            require(not (restricted == 'inside' and relaxed == 'outside'),
                    'Free execution weights must contain fixed conditional weights')
    return result


def observations(study, version, book, market, official):
    market_panel = market.panel(study, version)
    pin = book.level.PIN['live_plan']
    source = study/'实据校核_20261225'/('排产'+version)/'issues.csv'
    signed = mapped(rows(source, read(pin)['local_sha256']['issues.csv']), 'target')
    out = {}
    for d in book.DATES:
        row = signed[d]
        plan, prior = (float(row[k]) for k in ('planned', 'prior'))
        p_half, q_half = (float(row[k]) for k in ('plan_half', 'prior_half'))
        require(np.isfinite([plan, prior, p_half, q_half]).all() and
                plan > p_half >= 0. and prior > q_half >= 0., 'Signed positive display intervals')
        observed = market_panel[d]
        g, prev = np.log(plan/prior), float(observed['prev'])
        require(np.isfinite(prev) and abs(g-observed['g']) <= LINK and
                observed['g'] == official[d]['g'] and prev == official[d]['prev'],
                'Same target bulletin and previous tenth-session log quote as #547')
        plan_box = [float(np.log((plan-p_half)/(prior+q_half))),
                    float(np.log((plan+p_half)/(prior-q_half)))]
        out[d] = dict(point=[[float(g), float(g)], [prev, prev]], plan_display=[plan_box, [prev, prev]],
                      issue=row['forecast'], quote_precision='point')
    return out


def accepted(root, index, news, stamp):
    entries = {(entry['month'], entry['pair']): entry for entry in index['events']}
    review = read(root/'review.json')
    require(index == dict(**stamp, events=index['events']) and
            list(entries) == [(m, n) for m in sorted(news) for n in range(8)] and
            len(entries) == len(index['events']) == 168 and
            review == dict(edition='B', first=digest(root/'index.json'),
                           accepted=sum(row['passed'] for row in entries.values())),
            'Only the independently reviewed #544 archive')
    return entries, review


def load(src, t, root, month, pair, entry, item, stamp, last):
    folder = root/month/f'pair{pair}'
    require(entry['selected'] in ('direct', 'retry'), 'A reported tree must use the full announced shift')
    chosen = None
    for event in entry['events']:
        path = folder/event['name']/'audit.json'
        note = read(path)
        key = note['key']
        require(digest(path) == event['receipt'] and note['passed'] == event['passed'] and
                all(key[k] == value for k, value in stamp.items()) and
                (key['month'], key['sign'], key['attempt'], key['news'], key['cover']) ==
                (month, 2*pair+1, event['name'], item, item['cover']), 'No substituted signed attempt')
        if event['name'] == entry['selected']:
            chosen = note
    require(chosen is not None and chosen['passed'] == entry['passed'] and
            chosen['key']['ratio'] == item['ratio'], 'Same frozen full-amplitude tree')
    if not entry['passed']:
        return None
    path = folder/entry['selected']/'solution.npz'
    require(digest(path) == chosen['artifact'] and len(chosen['checks']) == 2 and
            [z['sign'] for z in chosen['checks']] == [2*pair+1, 2*pair] and
            all(z['passed'] and z['scan']['branches'] == 9360 for z in chosen['checks']),
            'Accepted twin checks and immutable witness')
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {f'{k}{j}' for k in 'xv' for j in range(5)}, 'Full signed tree witness')
        x, v = ([data[f'{k}{j}'] for j in range(last+1)] for k in 'xv')
    require(all(a.shape == (8**j, 27) and u.shape == (8**j, 32) and
                np.isfinite(a).all() and np.isfinite(u).all()
                for j, (a, u) in enumerate(zip(x, v, strict=True))), 'Canonical read-only decision slices')
    src.h.cv.rr.close(x[0][0], src.root(t, chosen['key']), LINK)
    return x, v


def slice_decisions(t, tree, child):
    x, v = tree
    j = child-1
    parent, after = (t.allocation(x[k], v[k]) for k in (j, child))
    require(np.max(np.abs(t.move(x[j], parent).reshape(x[child].shape)-x[child])) <= LINK and
            np.max(np.abs(x[child][:, 17].reshape(-1, 8)-parent['planned'][:, None])) <= LINK,
            'The plan is fixed at the verified previous decision')
    return np.column_stack([parent[k] for k in ('planned', 'q', 'forward', 'spot')]), after['q'].reshape(-1, 8)


def summarize(details, dates):
    require(set(details) == set(dates) and len(dates) == 22, 'Whole registered market window')
    full = all(row['status'] == 'accepted' for row in details.values())

    def counts(option, method, scenario, field):
        if not full:
            return dict.fromkeys(STATES)
        events = Counter(row['conditions'][option][method][scenario][field]['status'] for row in details.values())
        return {key: events[key] for key in STATES}

    return dict(window_months=22 if full else None,
                support={o: {m: {s: {f: counts(o, m, s, f) for f in MEASURES}
                                 for s in SCENARIOS} for m in METHODS} for o in OPTIONS})


def report_inputs(report, base, ix, mode):
    folder = base/'排产比较547'/f'i{ix}_{mode}'
    paths = [folder/v/'audit.json' for v in 'AB']
    require(all(p.is_file() for p in paths), 'Both original #547 comparison receipts are required')
    first, second = map(read, paths)
    check_hashes(first, report.FILES)
    require(first == second and first['scored']['id'] == 546 and first['scored']['family'] == 544 and
            first['scored']['policy'] == f'i{ix}_{mode}', 'Same #547 result from both original editions')
    return first, paths


def review_dates(t, src, market, root, entries, info, news, stamp, prior, observed):
    signed = prior['scored']
    market_model = signed['models']['544']
    result = {}
    for month, dates in market.market.calendar(info).items():
        layers = {d: late_child-1 for d, late_child in dates.items()}
        options = signed['openings'][month]
        missing = [i for i in range(8) if not entries[month, i]['passed']]
        require(options == dict(targets=list(dates), missing_pairs=missing, accepted_pairs=8-len(missing)),
                'Original #547 date grouping and all failed pairs')
        samples = {d: [] for d in dates}
        for pair in range(8):
            tree = load(src, t, root, month, pair, entries[month, pair], news[month], stamp,
                        max(layers.values()))
            if tree is not None and not missing:
                for d, j in layers.items():
                    samples[d].append(slice_decisions(t, tree, j))
        for d, j in layers.items():
            if missing:
                other = market_model['coverage']['missing'][d]
                require(d not in market_model['series'] and other['month'] == month and
                        other['missing_pairs'] == missing, 'Retain the original missing #547 support')
                result[d] = dict(status='missing_verified_root_pairs', month=month, missing_pairs=missing)
                continue
            parent, execution = (np.concatenate(items, axis=0) for items in zip(*samples[d], strict=True))
            other = market_model['series'][d]
            require((other['month'], other['child_layer'], other['branches'], len(parent), execution.size) ==
                    (month, j, 8**(j+1), 8**j, 8**(j+1)) and
                    abs(float(np.log(execution/parent[:, 1, None]).mean())-other['mean'][1]) <= LINK,
                    'Matched #547 target, tree depth and execution slice')
            data = observed[d]
            result[d] = dict(status='accepted', month=month, parent_layer=j-1, child_layer=j,
                             parents=parent.tolist(), execution=execution.tolist(), observations=data,
                             conditions={o: support(parent, execution, np.asarray(data[o])) for o in OPTIONS})
    return result


def compute(study, base, ix, mode, edition, report):
    src, market = report.src, report.market
    require(edition in 'AB' and len(edition) == 1 and (ix, mode) in src.h.r.keys() and
            read(REG)['id'] == 554 and not study.resolve().is_relative_to(ROOT)
            and not base.resolve().is_relative_to(ROOT), 'One authorized signed group and edition')
    prior, proofs = report_inputs(report, base, ix, mode)
    t, info, news, _, _, stamp = src.system(study, base, ix, mode, edition)
    require(np.array_equal(t.prob, np.full(8, .125)) and np.array_equal(t.m.prob, np.full(16, 1/16)),
            'The original institutional tree probabilities')
    root = src.b.group(base/'实报排产544', ix, mode, src.a.H)
    index_file = root/'index.json'
    inputs = [*proofs, index_file, root/'review.json']
    initial = [digest(p) for p in inputs]
    entries, review = accepted(root, read(index_file), news, stamp)
    require(review['first'] == prior['index'] and review['accepted'] == prior['stats']['accepted'],
            'Original #547 result binds the same reviewed tree archive')
    observed = observations(study, edition, src.b, market.seq.market, prior['scored']['market'])
    details = review_dates(t, src, market, root, entries, info, news, stamp, prior, observed)
    require(initial == [digest(p) for p in inputs], 'Read-only upstream receipts remained unchanged')
    return dict(id=554, ix=ix, mode=mode, sha256_lf=fingerprints(files(report)), inputs=initial,
                dates=details, summary=summarize(details, list(src.b.DATES)))


def files(report):
    return list(dict.fromkeys([*report.FILES, REG, Path(__file__)]))


def output(base, ix, mode, edition):
    return base/'公告界554'/edition/f'i{ix}_{mode}'/'audit.json'


def run(study, base, ix, mode, edition):
    from . import delivery_informed_report as report
    path = output(base, ix, mode, edition)
    require(path.resolve().is_relative_to(base.resolve()) and
            (not path.parent.exists() or not any(path.parent.iterdir())), 'Fresh private edition output')
    result = compute(study, base, ix, mode, edition, report)
    write_json(private_directory(path.parent)/path.name, dict(edition=edition, **result))
    return result['summary']


def compare(base, ix, mode):
    from . import delivery_informed_report as report
    require(not base.resolve().is_relative_to(ROOT), 'Authorized local comparison')
    a, b = [read(output(base, ix, mode, v)) for v in 'AB']
    check_hashes(a, files(report))
    require(a.pop('edition') == 'A' and b.pop('edition') == 'B' and a == b and
            (a['id'], a['ix'], a['mode']) == (554, ix, mode), 'Independently reproduced #554 reports agree')
    return a['summary']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--ix', type=int, choices=(1, 3))
    parser.add_argument('--mode', choices=('free', 'near'))
    parser.add_argument('--edition', choices=('A', 'B'))
    args = parser.parse_args()
    require((args.ix is None) == (args.mode is None), 'Select both setting components or all four settings')
    groups = [(args.ix, args.mode)] if args.ix else [(i, m) for i in (1, 3) for m in ('free', 'near')]
    if args.edition:
        for ix, mode in groups:
            run(args.study, args.base, ix, mode, args.edition)
            print('Checked #554', args.edition, ix, mode, flush=True)
    else:
        print(json.dumps({f'i{ix}_{mode}': compare(args.base, ix, mode) for ix, mode in groups},
                         ensure_ascii=False))


if __name__ == '__main__':
    main()
