"""#864. Necessary monthly output caps after relaxing all links across dates."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_industry_dispatch_span as span
from .record import ROOT, VERIFY, digest, fingerprints, read, require

seq, trace, basis = span.seq, span.seq.trace, span.basis
REG = ROOT/'references/lc_evidence_dispatch_industry_flow_cap_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*span.FILES, span.PUBLIC, *trace.FILES, trace.PUBLIC, REG,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_flow_cap.py']))
MODES = ('observed', 'same_rate_first', 'same_rate_all', 'other_rate_first', 'other_rate_all')
CASES = tuple(product(span.rings.WIDTHS, span.ex.LINE))
EPS = 1.e-8


def signature():
    require(read(REG)['id'] == 864 and trace.old.BAND == .01, 'Signed tolerance')
    return basis.canonical(fingerprints(FILES))


def envelope(q0, use, initial_hi, stock, exports):
    """Each column can take a different parent and shock, but q0 stays with its own use."""
    require(use.shape == (len(q0), 3) and stock.shape == (4, 2) and exports.shape == (3,)
            and initial_hi > 0 and (q0 > 0).all() and (use >= 0).all() and (exports >= 0).all()
            and (stock[:, 1] >= stock[:, 0]).all() and (stock[:, 0] > 0).all(), 'Physical bounds')
    allowance = stock[1:, 1]-.99*stock[:-1, 0]+exports
    upper = allowance + use*(initial_hi/q0)[:, None]
    cap = upper.max(0)
    require(np.isfinite(upper).all() and (cap > 0).all(), 'Finite positive output ceiling')
    return cap, upper.argmax(0)


def compare(q, cap, other_growth):
    """Endpoint floors and normalized shortfalls. No averaging across dates."""
    require(q.shape == (4, 2) and cap.shape == other_growth.shape == (3,)
            and (q[:, 1] >= q[:, 0]).all() and (q[:, 0] > 0).all()
            and (cap > 0).all() and np.isfinite(other_growth).all(), 'Positive output and growth')
    lo, hi = q.T
    rates = {'same_rate': np.log(lo[1:]/hi[:-1]), 'other_rate': other_growth}
    floors = {'observed': lo[1:]}
    for name, growth in rates.items():
        path = lo[0]*np.exp(np.cumsum(growth-trace.old.BAND))
        floors[name+'_first'] = np.r_[path[0], lo[2:]]
        floors[name+'_all'] = path
    log_gap = {name: np.log(x/cap).tolist() for name, x in floors.items()}
    # Relative to the previous observed output, use its highest printed level.
    relative = {name: (np.maximum(0., x-cap)/hi[:-1]).tolist() for name, x in floors.items()}
    # With a different physical path the denominator itself changes.
    # Q_t/Q_prev - cap/Q_prev increases in Q_prev at a fixed lower growth.
    x = floors['same_rate_all']
    changed = np.maximum(0., x-cap)/np.r_[lo[0], x[:-1]]
    return dict(log_gap=log_gap, relative=relative, changed=changed.tolist(),
                floors={name: x.tolist() for name, x in floors.items()})


def review(cells):
    """A single step valid in every scope and resolution suffices to reject a window."""
    examples = read(REG)['examples']
    details = {}
    for day in span.STRICT:
        group = [cells[f'{day}_{w}_{line}'] for w, line in CASES]
        failed = {v['prior_failed'] for v in group}
        require(len(failed) == 1, 'Prior classification across scopes')
        excluded = {}
        for name in MODES:
            margins = np.asarray([v['log_gap'][name] for v in group])
            require(np.isfinite(margins).all() and np.all((margins.max(1) > EPS) == (day in examples)), 'Every tested scope')
            excluded[name] = bool(margins.min(0).max() > EPS)
        free = np.asarray([v['log_gap']['observed'][1:] for v in group])
        require((day in examples) == failed.pop() and all(v == (day in examples) for v in excluded.values()),
                'Same seven windows, including prior physical failures')
        row = details[day] = dict(excluded=excluded, arbitrary_first=bool(free.min(0).max() > EPS))
        if day not in examples:
            continue
        j = examples[day]-1
        require(0 <= j < 3 and all(v['log_gap'][name][j] > EPS for v in group for name in MODES),
                'Published single-month certificate')
        row.update(step=j+1,
                   log_lower=min(v['log_gap']['same_rate_all'][j] for v in group),
                   observed=min(v['relative']['observed'][j] for v in group),
                   after_band=min(v['relative']['same_rate_all'][j] for v in group),
                   path_base=min(v['changed'][j] for v in group))
    return details


def batch(lab, ed):
    home = lab/'夜间_20261229'/'物量反例'
    evidence = read(REG)['private_check']
    require(digest(home/'cap.py') == evidence['script'] and digest(home/'cap.json') == evidence['evidence'],
            'Private independent screen')
    cross = read(home/'cap.json')['rows']
    prior = read(span.PUBLIC)
    folder, windows, panel, stock, levels, _, _ = span.inputs(lab, ed)
    require(digest(folder/f'span{ed}.json') == prior['private'], 'Same #856 archive')
    truth, _ = trace.load(lab.parent.parent/'交付与货权_20261227')
    cells = {}
    for day in span.STRICT:
        dates = windows[day]['dates']
        i = trace.market.DATES.index(day)
        require(windows[day]['group'] == 'strict' and tuple(dates[1:]) == tuple(trace.market.DATES[i:i+3]),
                'Strict window and common targets')
        data = {k: np.asarray(v, float) for k, v in levels[day].items()}
        seq.source._check_path(data, {k: v[::64, :2] for k, v in data.items()})
        use = (data['picked']+data['flex'])[:, 1:]
        exports = np.asarray([panel[t]['exports'] for t in dates[1:]])
        for width, line in CASES:
            key = f'{day}_{width}_{line}'
            totals = np.asarray([span.rings.bounds(stock[t], width)['total'] for t in dates], float)
            q = np.asarray([panel[t][line] for t in dates])
            best, idx = envelope(data['q'][:, 0], use, q[0, 1], totals, exports)
            result = compare(q, best, truth[i:i+3, 1])
            row = cross[key]
            failed = prior['cases'][key]['full']['paths'] == 0
            require(failed == row['prior_failed'] and idx.tolist() == row['index_best']
                    and np.max(np.abs(best-row['max_quantity'])) <= EPS, 'Same ceiling per date')
            for name in MODES:
                other = row['log_margin'] if name == 'observed' else row['after_band'][name]
                require(np.max(np.abs(np.array(result['log_gap'][name])-other)) < 1.e-12,
                        'Cross-check independent growth bounds')
            result.update(prior_failed=failed, cap=best.tolist(), address=idx.tolist(), output=q.tolist())
            cells[key] = result
    require(set(cells) == set(cross), 'No dropped windows')
    output = home/f'flow_cap{ed}.json'
    basis.seal(output, cells)
    return dict(private=digest(output), windows=review(cells))


def compute(lab):
    code = signature()
    a, b = [batch(lab, ed) for ed in 'AB']
    require(a == b and signature() == code, 'Both archives and code agree')
    return dict(id=864, code=code, **a)


def verify(body):
    prior = read(span.PUBLIC)
    span.verify(prior)
    require(set(body) == {'id', 'private', 'code', 'windows'} and body['id'] == 864
            and body['code'] == signature() and len(bytes.fromhex(body['private'])) == 32
            and set(body['windows']) == set(span.STRICT), 'Signed coverage')
    examples = read(REG)['examples']
    for day, v in body['windows'].items():
        rejected = day in examples
        require(all((prior['cases'][f'{day}_{w}_{line}']['full']['paths'] == 0) == rejected for w, line in CASES)
                and set(v['excluded']) == set(MODES) and all(x is rejected for x in v['excluded'].values())
                and v['arbitrary_first'] is (rejected and examples[day] > 1), 'Rejections and timing')
        keys = {'excluded', 'arbitrary_first'}
        if rejected:
            keys.update(('step', 'observed', 'after_band', 'path_base', 'log_lower'))
            require(v['step'] == examples[day] and 0 < v['after_band'] <= v['observed'] < 1
                    and v['after_band'] <= v['path_base'] < 1 and 0 < v['log_lower'] < 1,
                    'Positive conservative proportions')
        require(set(v) == keys, 'Only summary fields')
    return dict(windows=len(span.STRICT), rejected=len(examples),
                arbitrary_first=sum(x['arbitrary_first'] for x in body['windows'].values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=lambda p: Path(p).resolve())
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish, 'Require both private editions')
    result = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        basis.seal(PUBLIC, result)
