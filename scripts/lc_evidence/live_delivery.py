"""#388. Does a reconstructed one-off delivery basis rescue joint price compatibility?"""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import contract_target as ct, contract_hedge as ch, live_timing_score as score
from .record import (ROOT, VERIFY, check_hashes, close, finish, fingerprints, mapped,
                     months, private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_delivery_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*score.FILES, score.OUT, ct.OUT, ch.OUT,
                            Path(ct.__file__).resolve(), Path(ch.__file__).resolve(),
                            DOC, Path(__file__).resolve()]))
AXIS = np.array([[1., 0.], [0., 1.], [-1., 1.]])
PRIMARY = ('overlap', 'close')
LENGTHS = {k: len(months(*dates)) for k, dates in P['windows'].items()}
EPS = P['rules']


def collect(study):
    old = study/'夜间推进_20261223/合约终值_D'
    original = ct.validate(read(ct.OUT))
    require(original['coverage']['official'] == 0, 'Revisit if official prices become available')
    historical = ch.validate(read(ch.OUT))
    fields = original['local_sha256']
    a = rows(old/'contracts.csv', fields['contracts.csv'])
    d = rows(old/'delivery_days.csv', fields['delivery_days.csv'])
    require(ch.observed(old)[0] == historical['proxy'], '#148 level comparisons')
    new = study/'实据校核_20261225/曲线A'
    quotes = rows(new/'strip.csv', read(score.curve.OUT)['local_sha256']['strip.csv'])
    clock = mapped([v for v in quotes if v['rank'] == '10'], 'day')
    current = mapped([v for v in a if v['start'] in clock and v['expiry'] in clock], 'start')
    require(len(a) == 20 and len(d) == 200 and [k[:7] for k in current] == months(*P['windows']['overlap']),
            'Whole overlap')
    require([r['start'][:7] for r in a[5:]] == months(*P['windows']['extended148']) and
            [r['start'][:7] for r in a[5:16]] == months(*P['windows']['short148']), '#148 windows')
    result = []
    for date, r in current.items():
        b, c = clock[date], clock[r['expiry']]
        tag = r['contract']
        e = c['day']
        require(b['code1'] == c['code0'] == tag == 'LC'+e[2:4]+e[5:7] and
                b['code2'] == c['code1'] and date < e < r['delivery'] and
                r['delivery'][:7] == e[:7], 'Trading and delivery calendar')
        for z, h in [(b, '1'), (b, '2'), (c, '1')]:
            require(int(z['vol'+h]) > 0 and int(z['interest'+h]) > 0 and z['in_range'+h] == '1',
                    'Only quoted active M+1 and M+2 legs')
        for key, z, field in [('before_cpi', b, 'cpi'), ('end_cpi', c, 'cpi'), ('spot10', b, 'spot'),
                              ('close10', b, 'close1'), ('settle10', b, 'settle1')]:
            close(float(r[key]), float(z[field]))
        tenor = [v for v in d if v['contract'] == tag]
        session = [v for v in quotes if v['month'] == e[:7]]
        require(len(tenor) == len(session) == 10 and tenor[-1]['date'] == e, 'Days one to ten')
        for j, (v, z) in enumerate(zip(tenor, session, strict=True), 1):
            require(z['day'] == v['date'] and j == int(z['rank']) and z['code0'] == tag,
                    'Expiry sessions, code only for F0')
            for field in ('volume', 'turnover'):
                close(float(v[field]), float(v[field+'_bars']))
        def col(k):
            return np.array([float(v[k]) for v in tenor])
        q, m, p = (col(k) for k in ('volume', 'turnover', 'spot'))
        require((q >= 0).all() and (p > 0).all() and ((m > 0) == (q > 0)).all() and
                (m[q == 0] == 0).all() and q.sum() > 0, 'Trading-month volume')
        for x, k in [(m.sum(), 'turnover'), (q.sum(), 'volume'), (m.sum()/q.sum(), 'vwap'),
                     (p[-1], 'expiry_spot'), (p@q/q.sum(), 'weighted_spot')]:
            close(x, float(r[k]))
        alt = np.asarray([float(z['spot']) for z in session])
        changed = abs(alt-p) > 1.e-6
        targets = dict(weighted361=float(q@alt/q.sum()), smm=float(c['spot']), wind=float(c['wind']), expiry=float(r['expiry_spot']),
                       weighted=float(p@q/q.sum()), last=float(r['delivery_spot']), vwap=float(m.sum()/q.sum()))
        require(targets['expiry'] == targets['smm'] and min(targets.values()) > 0, 'Identical E survey')
        candidates = [*targets.values(), *p, *alt]
        row = dict(start=date, expiry_day=e, last_day=r['delivery'], first=tag, second=b['code2'],
                   changed=int(changed.sum()), changed_with_trade=int((changed & (q > 0)).sum()),
                   no_trade=int(q[-1] == 0), total=q.sum(), final_share=q[-1]/q.sum(),
                   ratio=float(b['cpi'])/float(c['cpi']), **targets, low=min(candidates), high=max(candidates))
        for field in P['quotes']:
            row.update({field+'1': float(b[field+'1']), field+'2': float(b[field+'2']),
                        field+'next': float(c[field+'1'])})
        result.append(row)
    return result


def realized(data, quote, name):
    def series(k):
        return np.asarray([v[k] for v in data])
    before = series(quote+'1')
    deflated = series('ratio')
    y = np.log(series(quote+'next')*deflated/series(quote+'2'))
    lo, hi = ('low', 'high') if name == 'interval' else (name, name)
    x = [np.log(series(k)*deflated/before) for k in (lo, hi)]
    require(np.isfinite([*x, y]).all() and np.all(x[0] <= x[1]), 'Deflated log ratios')
    return np.column_stack([*x, y])


def hull(w):
    """Horizontal section of the zonotope. Include the projection onto the y-axis."""
    n = score.planes(w)
    h = abs(AXIS@w).sum(1)
    require(min(h) > 0., 'Nondegenerate projections')
    n = np.vstack([n, [0., 1./h[1]], [0., -1./h[1]]])
    # The dual is a nonnegative combination of support planes with zero slope
    # and mass one. Every extremum has a representative with <=3 active normals.
    dual = []
    m = np.vstack([n.T, np.ones(len(n))])
    for subset in combinations(range(len(n)), 3):
        z = m[:, subset]
        if abs(np.linalg.det(z)) < 1.e-12:
            continue
        u = np.linalg.solve(z, [0., 0., 1.])
        if min(u) >= -1.e-11:
            row = np.zeros(len(n))
            row[list(subset)] = u
            dual.append(row)
    dual = np.asarray(dual)
    require(len(dual) and np.max(abs(dual@n)) < EPS['scale_epsilon'] and
            np.max(abs(dual.sum(1)-1)) < EPS['identity'], 'Zero-sum supports')
    return n, h, dual


def project(x, directions):
    # Each interval must intersect the region cut out by all normals.
    # The y bounds guarantee a non-empty section. For a given y the
    # remaining tests are exactly whether lo <= right and hi >= left.
    return np.where(directions[:, 0] >= 0, x[:, :1], x[:, 1:2])*directions[:, 0]+x[:, 2:]*directions[:, 1]


def diagnose(g, x):
    n, h, dual = g
    raw = project(x, n)
    axis = np.maximum(project(x, AXIS), project(x, -AXIS))
    outer = axis > h+EPS['axis_epsilon']
    marginal = outer[:, :2].any(1)
    distance = raw.max(1)
    valid = distance <= 1.+EPS['compatible_epsilon']
    require(not np.any(valid & outer.any(1)), 'Marginal outside simultaneous bounds')
    # After the same two additive constants at every date.
    support = raw.max(0)
    scale = max(0., float((dual@support).max()))
    minima = (project(x, AXIS).max(0)+project(x, -AXIS).max(0))/(2*h)
    peaks = (support+project(x, -n).max(0))/2
    lower = float(max(0., max(minima)))
    facet = float(max(0., max(peaks)))
    y = dict(n=len(x), inside=int(valid.sum()), rate=float(valid.mean()),
             first=int(outer[:, 0].sum()), second=int(outer[:, 1].sum()), spread=int(outer[:, 2].sum()),
             only_joint=int((~valid & ~marginal).sum()), unshifted=float(max(distance)),
             second_floor=float(minima[1]), lower=lower, facet=facet, shifted=scale)
    require(lower <= facet+EPS['scale_epsilon'] and facet <= scale+EPS['scale_epsilon'] and
            scale <= max(distance)+EPS['scale_epsilon'], 'Translated containment')
    return y, valid, distance


def summarize(values):
    keys = ['inside', 'rate', 'first', 'second', 'spread', 'only_joint', 'unshifted', 'shifted',
            'lower', 'facet', 'second_floor', 'rescued', 'lost']
    def group(rows0):
        result = dict(scenarios=len(rows0), n=rows0[0]['n'], translated_fit=sum(
            y['shifted'] <= 1.+EPS['compatible_epsilon'] for y in rows0))
        for k in keys:
            col = [y[k] for y in rows0]
            result[k] = [float(min(col)), float(np.median(col)), float(max(col))]
        return result
    groups, examples = {}, []
    for w, q, name in product(P['windows'], P['quotes'], P['endpoints']):
        take = [r for r in values if (r['window'], r['quote'], r['target']) == (w, q, name)]
        groups['/'.join((w, q, name))] = group(take)
        if (w, q) == PRIMARY:
            for r in take:
                i, key, variant = score.tim.CASES[r['ix']]
                if i in (6, 16) and variant == 'energy':
                    examples.append(dict(case=i, kernel=key, **r))
    return groups, examples


def run(study, folder, dest):
    dest = private_directory(dest)
    y = score.validate(read(score.OUT))
    sample = collect(study)
    windows = {k: [v for v in sample if v['start'][:7] in months(*dates)]
               for k, dates in P['windows'].items()}
    obs = {(w, q, name): realized(windows[w], q, name)
           for w, q, name in product(windows, P['quotes'], P['endpoints'])}
    benchmark = score.prices(study/'实据校核_20261225/曲线A')
    for q, name in product(P['quotes'], ('smm', 'wind')):
        np.testing.assert_allclose(obs['overlap', q, name][:, [0, 2]],
                                   benchmark['spot' if name == 'smm' else name, q][:16],
                                   atol=EPS['identity'], rtol=0.)
    values, details = [], []
    for ix, entry in enumerate(y['cases']):
        r, z = score.tim.load(folder, ix)
        require(entry['ok'] and r['ok'] and r['artifact'] == entry['artifact'], '#384 policy')
        w = z['M'][[5, 6]]@z['W']
        np.testing.assert_allclose(z['M'][[5, 6]]@z['T'], z['M'][[6, -1]], rtol=0., atol=EPS['identity'])
        np.testing.assert_allclose(abs(z['signs']@w.T).max(0), abs(w).sum(1), rtol=0., atol=EPS['identity'])
        g = hull(w)
        for (window, quote, name), x in obs.items():
            v, mask, margin = diagnose(g, x)
            if name == 'smm':
                base = mask
                second = v['second'], v['second_floor']
            require(second == (v['second'], v['second_floor']), 'Common deferred contract')
            if name == 'interval':
                require(not np.any(base & ~mask), 'Interval contains original benchmark')
            group = dict(ix=ix, window=window, quote=quote, target=name)
            values.append(dict(**group, **v, rescued=int((mask & ~base).sum()), lost=int((base & ~mask).sum())))
            for t, src in enumerate(windows[window]):
                details.append(dict(**group, contract=src['first'], next_code=src['second'],
                                    low=x[t, 0], high=x[t, 1], repriced=x[t, 2],
                                    compatible=int(mask[t]), dilation=margin[t]))
    groups, examples = summarize(values)
    summary = dict(plan=P, sha256_lf=fingerprints(FILES), coverage=LENGTHS, official=0,
                   day_changes=sum(v['changed'] for v in sample),
                   traded_changes=sum(v['changed_with_trade'] for v in sample),
                   last_day_no_trade=sum(v['no_trade'] for v in sample), identical_expiry=len(sample),
                   policies=len(y['cases']), comparisons=len(values), links=len(details),
                   statistics=groups, examples=examples, estimated=False)
    return validate(finish(dest, summary, {'matched.csv': sample, 'cases.csv': values, 'links.csv': details}))


def validate(y):
    check_hashes(y, FILES)
    require(y['plan'] == P and y['coverage'] == LENGTHS and y['policies'] == 56 and
            not y['estimated'] and y['identical_expiry'] == LENGTHS['overlap'] and y['official'] == 0 and
            all(r['ok'] for r in read(score.OUT)['cases']), 'Scope')
    k = len(P['quotes'])*len(P['endpoints'])
    require(len(y['statistics']) == len(LENGTHS)*k and len(y['examples']) == 8*len(P['endpoints']) and
            y['comparisons'] == len(LENGTHS)*k*56 and y['links'] == sum(LENGTHS.values())*k*56,
            'All comparisons')
    for w, q in product(LENGTHS, P['quotes']):
        block = {name: y['statistics']['/'.join((w, q, name))] for name in P['endpoints']}
        ref = block['smm']
        require(ref == block['expiry'] and block['interval']['lost'][-1] == 0., 'Endpoint identity')
        for v in block.values():
            require(v['scenarios'] == 56 and v['n'] == LENGTHS[w] and 0 <= min(v['rate']) <= max(v['rate']) <= 1
                    and v['second'] == ref['second'] and v['second_floor'] == ref['second_floor']
                    and np.all(np.diff([v[j] for j in ['second_floor', 'lower', 'facet',
                                                         'shifted', 'unshifted']], axis=0)
                               >= -EPS['scale_epsilon']), 'Summary support')
    return y


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, nargs=3)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.local:
        result = run(*args.local)
        if args.publish:
            write_json(OUT, result)
        elif OUT.exists():
            require(result == read(OUT), 'Second batch')
    else:
        require(not args.publish, 'Local inputs required')
        result = validate(read(OUT))
    print('Policies, comparisons, links', result['policies'], result['comparisons'], result['links'])
