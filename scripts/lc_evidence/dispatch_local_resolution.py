"""#775. Can two rounded level histories hide one symmetric tangent displacement?"""
import argparse
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import ConvexHull

from . import (delivery_news_timing as timing, dispatch_local_span as span,
               dispatch_round_inputs as levels)
from .record import ROOT, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_local_resolution_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*span.FILES, span.PUBLIC, *timing.FILES, *levels.FILES,
                            REG, Path(__file__).resolve()]))
prior = span.prior
canonical = prior.s.canonical
PARAMETERS = ('k', 'storage_linear', 'demand_rho')
STEPS = (.0005, .001)
SAMPLES = ('full', 'timed')
BLOCKS = {'Q': (0,), 'S': (1,), 'QS': (0, 1)}
TOL = 1.e-8


def signature():
    spec = read(REG)
    require(spec['id'] == 775 and tuple(spec['parameters']) == PARAMETERS
            and tuple(spec['sets']) == SAMPLES and tuple(spec['blocks']) == tuple(BLOCKS)
            and tuple(spec['steps']) == STEPS and spec['tolerance'] == TOL
            and tuple(prior.s.NAMES[k] for k in (1, 3, 5)) == PARAMETERS
            and tuple(prior.s.STEPS) == STEPS[::-1], 'Registered #735 columns and step sizes')
    return canonical(fingerprints(FILES))


def classify(value):
    require(np.isfinite(value) and value >= 0., 'Finite nonnegative resolution ratio')
    return 'hidden' if value < 1.-TOL else 'separated' if value > 1.+TOL else 'boundary'


def eligible(clock):
    return (timing.fit_status(clock) == 'before'
            and timing.classify(clock['safe']['previous_stock'], clock['score']) == 'before')


def chains(dates, rows, issues):
    """One signed vintage per reused endpoint. A missing edge starts a new chain."""
    require(len(dates) > 0 and tuple(dates) == tuple(sorted(set(dates))), 'Ordered distinct edges')
    out = []
    values = {}
    for i, day in enumerate(dates):
        prev = levels._previous(day)
        arr = np.array(rows[day], dtype=float).reshape(2, 2, 2)
        require(np.isfinite(arr).all() and (arr[:, :, 0] > arr[:, :, 1]).all()
                and arr[:, :, 1].min() > 0., 'Positive levels and printed half-steps')
        for k, month in enumerate((prev, day)):
            record = (issues[day][k], arr[:, k].tolist())
            require(month not in values or values[month] == record,
                    'A shared month must repeat the same issue, levels and widths')
            values[month] = record
        if not i or dates[i-1] != prev:
            out.append([prev])
        out[-1].append(day)
    result = []
    for run in out:
        a = np.asarray([values[s][1] for s in run])
        # Difference of two log levels drawn independently from the same interval.
        widths = np.log1p(2.*a[:, :, 1]/(a[:, :, 0]-a[:, :, 1]))
        result.append((tuple(run), widths))
    return result


def program(design, runs, cols):
    """Variables are v, lambda and one endpoint displacement in units of its log width."""
    require(design.shape == (sum(len(r)-1 for r, _ in runs), 2, 3)
            and np.isfinite(design).all(), 'Two growth rates, three shared directions')
    n = sum(len(r) for r, _ in runs)*len(cols)
    eye = np.eye(4+n)
    bound = np.vstack((eye[:3], -eye[:3], eye[4:]-eye[3], -eye[4:]-eye[3]))
    rhs = np.r_[np.ones(6), np.zeros(2*n)]
    equal = []
    i, k = 0, 4
    for dates, widths in runs:
        length = len(dates)
        for col in cols:
            w = widths[:, col]
            endpoint = eye[k:k+length]*w[:, None]
            changes = design[i:i+length-1, col]@eye[:3]
            equal.extend((np.diff(endpoint, axis=0)-changes)/(w[:-1]+w[1:])[:, None])
            k += length
        i += length-1
    require(k == len(eye), 'Every dated endpoint used')
    return bound, rhs, np.array(equal)


def face(system, axis, sign):
    """Certify a lower and an upper bound on a single face of the unit cube."""
    A, b, D = system
    eye = np.eye(A.shape[1])
    c = eye[3]
    E, f = np.vstack((D, eye[axis])), np.r_[np.zeros(len(D)), sign]
    with catch_warnings():
        filterwarnings('ignore', message='Unrecognized options detected.*threads.*', category=OptimizeWarning)
        r = linprog(c, A_ub=A, b_ub=b, A_eq=E, b_eq=f, bounds=(None, None), method='highs-ds',
                    options=dict(threads=1, primal_feasibility_tolerance=1.e-10,
                                 dual_feasibility_tolerance=1.e-10))
    require(r.success and np.isfinite(r.x).all(), 'Optimal endpoint program')
    u, v = r.ineqlin.marginals, r.eqlin.marginals
    x = r.x
    lower, upper = float(b@u+f@v), float(c@x)
    checks = np.array([max(0., (A@x-b).max()), abs(E@x-f).max(), max(0., u.max()),
                       abs(c-A.T@u-E.T@v).max(), abs((A@x-b)*u).max(), abs(lower-upper)])
    require(np.isfinite(checks).all() and checks.max() <= TOL and lower >= -TOL,
            'Primal feasibility, dual feasibility, complementarity and gap')
    return dict(lower=lower, upper=upper, primal=x.tolist(), dual_ub=u.tolist(),
                dual_eq=v.tolist(), error=float(checks.max()))


def collapsed(design, runs, cols):
    """Eliminate the level intercept per series and run by pairwise interval intersection."""
    forms = []
    step = 0
    for labels, widths in runs:
        for col in cols:
            for i in range(len(labels)-1):
                total = np.zeros(3)
                for j in range(i+1, len(labels)):
                    total += design[step+j-1, col]
                    forms.append(total/(widths[i, col]+widths[j, col]))
        step += len(labels)-1
    return np.array(forms)


def geometry(forms):
    """Radius of the largest centered l1 ball in the hull of the signed rows.

    Its support in direction v is radius * ||v||_infinity. A supporting facet
    of the symmetric hull gives a second direction attaining the radius.
    """
    require(forms.ndim == 2 and forms.shape[1] == 3 and np.isfinite(forms).all(),
            'Finite interval directions')
    scale = max(float(abs(forms).max()), 1.e-20)
    a = forms/scale
    if np.linalg.matrix_rank(a) < 3:
        v = np.linalg.svd(a, full_matrices=True)[2][-1]
        radius = 0.
    else:
        facets = ConvexHull(np.vstack((a, -a))).equations
        normals = facets[:, :-1]
        limits = -facets[:, -1]/abs(normals).max(1)
        j = int(np.argmin(limits))
        radius = scale*float(limits[j])
        v = normals[j]
    v = v/abs(v).max()
    require(radius >= -TOL and abs(abs(forms@v).max()-radius) <= TOL,
            'Independent support witness for the inradius')
    return max(0., radius), v


def evaluate(design, runs, cols):
    system = program(design, runs, cols)
    proofs = [face(system, i, s) for i in range(3) for s in (-1., 1.)]
    C = collapsed(design, runs, cols)
    radius, witness = geometry(C)
    axis = abs(C).max(0)
    lower = min(p['lower'] for p in proofs)
    upper = min(p['upper'] for p in proofs)
    gap = max(abs(radius-lower), abs(radius-upper), max(p['error'] for p in proofs))
    for j, p in enumerate(proofs):
        price = abs(C@np.asarray(p['primal'][:3])).max()
        gap = max(gap, abs(price-p['upper']), abs(proofs[j ^ 1]['upper']-p['upper']))
    require(gap <= TOL, 'All six signed faces agree with cumulative physical changes')
    result = dict(value=radius, classification=classify(radius), isolated=axis.tolist(),
                  lower=lower, upper=upper, max_error=float(gap))
    return result, dict(proofs=proofs, supporting_normal=witness.tolist())


def provenance(study, edition, dates):
    plans, stocks = levels.signed.sources(study, edition)
    result = {}
    for day in dates:
        prev = levels._previous(day)
        p, old = plans[day], plans[prev]
        require(p['plan_source'] == old['report_source'] and p['forecast'] == old['release'],
                'Original prior output and actual issue')
        result[day] = [(q, t, stocks[d]['stock_url'], stocks[d]['stock_sha256'])
                       for q, t, d in ((p['plan_source'], p['forecast'], prev),
                                       (p['report_source'], p['release'], day))]
        require(all(all(token) for token in result[day]), 'Source identifiers on both endpoints')
    return result


def project(lab, edition):
    stamp = signature()
    study = lab.parent.parent
    base = read(prior.PUBLIC)
    prior.verify(base)
    span.verify(read(span.PUBLIC))
    require(not base['failed'] and read(lab/f'screen735{edition}.json') == base, 'All #735 derivatives passed')
    tangents = prior.signed(lab)
    dates = span.DATES
    clocks = timing.series(study, edition)
    require(tuple(clocks) == dates and timing.aggregate(clocks) == read(prior.forecast.CLOCK)['timing'],
            'Original dated #567 audit')
    source_rows = levels.levels(study, edition, dates)
    issues = provenance(study, edition, dates)
    signed = study/'交付与货权_20261227'
    score, registry, _ = prior.forecast._signed_score(signed)
    truth = prior.forecast._model_rows(signed, score, registry)[0]
    table = np.asarray([source_rows[t] for t in dates])
    np.testing.assert_allclose(np.log(table[:, [2, 6]]/table[:, [0, 4]]), truth[:, 1:3], atol=1.e-11, rtol=0.)
    flags = [eligible(clocks[d]) for d in dates]
    groups = dict(full=list(range(len(dates))), timed=np.flatnonzero(flags).tolist())
    designs = []
    for h in STEPS:
        step = prior.s.STEPS.index(h)
        matrix = prior.matrix(tangents, step, 'total')[:, 1:3, :][:, :, [1, 3, 5]]
        require(matrix.shape == (22, 2, 3) and np.isfinite(matrix).all(), 'Original unscaled response block')
        designs.append(2.*h*matrix)
    groups_out = {}
    local = dict(dates=list(dates), audit=flags, levels=table.tolist(), issues_sha=canonical(issues),
                 designs=[v.tolist() for v in designs], proofs={})
    for name, rows in groups.items():
        sample = [dates[i] for i in rows]
        runs = chains(sample, source_rows, issues)
        reports, private = [], []
        for h, design in zip(STEPS, designs, strict=True):
            fields, results = {}, {}
            for label, cols in BLOCKS.items():
                fields[label], results[label] = evaluate(design[rows], runs, cols)
            reports.append(dict(h=h, measures=fields))
            private.append(results)
        groups_out[name] = dict(months=len(rows), segments=len(runs), endpoints=len(rows)+len(runs), steps=reports)
        local['proofs'][name] = private
    body = dict(id=775, source=stamp, private_sha=canonical(local), parameters=list(PARAMETERS),
                fit_before=sum(timing.fit_status(c) == 'before' for c in clocks.values()),
                prior_stock_before=sum(timing.classify(c['safe']['previous_stock'], c['score']) == 'before'
                                       for c in clocks.values()), groups=groups_out)
    verify(body)
    return body, local


def verify(body):
    require(set(body) == {'id', 'source', 'private_sha', 'parameters', 'fit_before', 'prior_stock_before', 'groups'}
            and body['id'] == 775 and body['source'] == signature() and body['parameters'] == list(PARAMETERS)
            and len(body['private_sha']) == 64 and set(body['private_sha']) <= set('0123456789abcdef')
            and tuple(body['groups']) == SAMPLES and body['fit_before'] == 6 and body['prior_stock_before'] == 14,
            'Signed #775 summary and pre-score counts')
    for key, r in body['groups'].items():
        n = r['months']
        require(set(r) == {'months', 'segments', 'endpoints', 'steps'}
                and all(type(r[k]) is int for k in ('months', 'segments', 'endpoints'))
                and n+r['segments'] == r['endpoints'] and 1 <= r['segments'] <= n
                and ((key == 'full' and (n, r['segments']) == (22, 2))
                     or (key == 'timed' and n <= min(body['fit_before'], body['prior_stock_before'])))
                and [s['h'] for s in r['steps']] == list(STEPS), 'Calendar and block counts')
        for i, s in enumerate(r['steps']):
            fields = s['measures']
            require(set(s) == {'h', 'measures'} and tuple(fields) == tuple(BLOCKS), 'All physical blocks')
            for label, row in fields.items():
                v, err = row['value'], row['max_error']
                axes = row['isolated']
                require(set(row) == {'value', 'classification', 'isolated', 'lower', 'upper', 'max_error'}
                        and len(axes) == 3 and np.isfinite([*axes, v, row['lower'], row['upper'], err]).all()
                        and min(axes) >= 0. and v <= min(axes)+TOL and row['classification'] == classify(v)
                        and max(abs(v-row['lower']), abs(v-row['upper'])) <= err <= TOL
                        and row['lower'] <= row['upper']+TOL, 'Bounded primal, dual and geometric agreement')
                if key == 'timed':
                    whole = body['groups']['full']['steps'][i]['measures'][label]
                    require(v <= whole['value']+TOL and np.all(np.asarray(axes) <= np.asarray(whole['isolated'])+TOL),
                            'Removing dates cannot make precision constraints tighter')
            joint = fields['QS']
            require(joint['value']+TOL >= max(fields[f]['value'] for f in ('Q', 'S'))
                    and np.allclose(joint['isolated'], np.maximum(fields['Q']['isolated'], fields['S']['isolated']),
                                    atol=TOL, rtol=0.), 'Joint and separate physical support')
    return canonical(body)


def run(lab, edition, publish=False):
    folder = lab.resolve()/'resolution775'
    require(edition in ('A', 'B') and (not publish or edition == 'B')
            and folder.resolve() == folder and not folder.is_relative_to(ROOT), 'Separate private receipts')
    body, local = project(lab.resolve(), edition)
    for prefix, item in (('audit', local), ('summary', body)):
        path = folder/f'{prefix}{edition}.json'
        if not path.exists():
            write_json(path, item)
        require(read(path) == item, 'Immutable resolution record')
        if edition == 'B':
            require(read(folder/f'{prefix}A.json') == item, 'Same signed endpoint and directional checks in A/B')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC, body)
    if PUBLIC.exists():
        require(read(PUBLIC) == body, 'Matching public aggregate')
    print('Verified', edition, verify(body))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab', type=Path)
    cli.add_argument('--edition', choices=('A', 'B'))
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(bool(args.lab) == bool(args.edition) and (not args.publish or args.edition == 'B'),
            'Private A or B with --lab, or public verification with no options')
    if args.lab:
        run(**vars(args))
    else:
        print('Aggregates only', verify(read(PUBLIC)))

