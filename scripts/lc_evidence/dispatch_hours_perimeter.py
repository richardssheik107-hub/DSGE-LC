"""#904. Same-history net retention, stock perimeter and quantity/ratio directions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_hours_units as units, dispatch_hours_demand as demand
from . import dispatch_round_inputs as steel
from .record import ROOT, VERIFY, digest, fingerprints, months, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_hours_perimeter_20261230.json'
PUBLIC = VERIFY/REG.name
DOC = ROOT/'docs/904_lc_dispatch_hours_perimeter.md'
FILES = list(dict.fromkeys([*units.FILES, units.PUBLIC, *demand.FILES, demand.PUBLIC,
                            *steel.FILES, REG, DOC, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_hours_perimeter.py']))
p = units.p
canonical = p.span.basis.canonical
DATES = months('2025-09', '2025-12')
SURVIVAL = dict(D=(.99, .99), no=(1., 1.), flex=(.99, 1.))
WIDTH = dict(five=('center', 'printed'), two=('center', 'printed'),
             five_other=('center', 'T', 'printed', 'quad'))
ORDER = ('Q', 'U', 'UQ', 'SQ', 'S')
EPS = 1.e-7


def registration():
    r = read(REG)
    require(r['id'] == 904 and months(r['first'], r['last']) == DATES and r['count'] == len(DATES)
            and list(map(tuple, r['survival'])) == list(SURVIVAL.values())
            and p.A == .99 and read(p.table.REG)['radius_tonnes'] == [.5, 2],
            'Four dated post-hoc windows and original survival and stock widths')
    return r


def net(q, use, stock):
    """Same production and same allocations. Return both readings for separate tests."""
    require(q.ndim == 2 and q.shape == use.shape == stock.shape and q.shape[1] == 3 and
            np.isfinite([q, use, stock]).all() and (q > 0.).all() and
            (use > 0.).all() and (stock >= 0.).all(), 'One positive production path')
    by_use = 1.-use[:, 1:]/q[:, 1:]
    by_stock = (stock[:, 1:]-p.A*stock[:, :-1])/q[:, 1:]
    require(np.max(abs(by_use-by_stock)) < 1.e-11, 'Net retention per unit of current output')
    return by_use, by_stock


def perimeter(x, h, mode):
    """Use T's half-step only for the single reported total, not for R+C."""
    x, h = np.asarray(x, float), np.asarray(h, float)
    require(x.shape == h.shape == (3, 5) and np.isfinite([x, h]).all() and
            (x >= 0.).all() and (h >= 0.).all() and mode in WIDTH['five_other'], 'Report endpoints')
    q, r, c, m, e = x.T
    w, dr, dc, dm, de = (np.zeros_like(h) if mode == 'center' else h).T
    width = dr+dc
    if mode in ('T', 'quad'):
        require(np.all(width == 1.5), 'Only the three-component table has this check')
        width = np.full(3, .5 if mode == 'T' else 6.)
    require(np.all(r+c > width) and np.all(q > w), 'Positive box')
    return r+c-width, r+c+width, q[1:], w[1:], (m+dm)[1:], (e+de)[1:]


def flows(g, box):
    _, _, q, half, imp, exp = box
    require(g.ndim == 2 and g.shape[1] == 2 and np.isfinite(g).all(), 'Same two months')
    # The sign of net retention chooses the output endpoint. Q on both sides is identical.
    return g*q-abs(g)*half-exp, g*q+abs(g)*half+imp


def forward(g, box, a, b, extra=0.):
    """Reachable nonnegative T intervals, intersecting once at each endpoint."""
    low, high = box[:2]
    require(0 < a <= b <= 1 and np.all(np.asarray(extra) >= 0.), 'Valid loss interval and extension')
    lo, hi = flows(g, box)
    left, right = np.maximum(0., low[0]-extra), high[0]+extra
    ok = np.ones(len(g), bool)
    for j in range(2):
        left = np.maximum(np.maximum(0., low[j+1]-extra), a*left+lo[:, j])
        right = np.minimum(high[j+1]+extra, b*right+hi[:, j])
        ok &= left <= right+EPS
    return ok


def radius(g, box):
    """Three segment bounds at free survival. Used only while extensions preserve positivity."""
    low, high = box[:2]
    lo, hi = flows(g, box)
    bounds = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        a = p.A**(j-i)
        minimum = a*low[i]+lo[:, i:j]@(p.A**np.arange(j-i-1, -1, -1))
        maximum = high[i]+hi[:, i:j].sum(1)
        bounds.extend(((minimum-high[j])/(1+a), (low[j]-maximum)/2))
    rows = np.stack(bounds, axis=1)
    e = np.maximum(0., rows.max(1))
    k = int(e.argmin())
    require(e[k] < low.min() and forward(g, box, p.A, 1., e[k])[k],
            'Positive optimizing endpoints and attainable common extension')
    return float(e[k]), int(rows[k].argmax())


def direction(x):
    require(x.shape == (2, 2) and np.isfinite(x).all() and (x > 0.).all()
            and np.all(x[:, 0] <= x[:, 1]), 'Two positive print intervals')
    return int(x[1, 0] > x[0, 1])-int(x[1, 1] < x[0, 0])


def observations(levels, strict, pair):
    a, b = pair
    require(all(m in strict for m in pair) and levels[a][2:4] == levels[b][:2]
            and levels[a][6:] == levels[b][4:6], 'Strict date and original Q and S endpoints')
    boxes = {}
    for key, ix in (('S', 6), ('Q', 2), ('U', None)):
        rows = np.array([levels[m][ix:ix+2] if ix is not None else
                         (float(strict[m]['value']), .5) for m in pair])
        boxes[key] = rows[:, :1] + rows[:, 1:]*np.array([-1., 1.])
    for key in ('U', 'S'):
        boxes[key+'Q'] = boxes[key]/boxes['Q'][:, ::-1]
    signs = {k: direction(z) for k, z in boxes.items()}
    require(all(signs.values()), 'No ambiguous commercial directions counted')
    return signs


def same_path(q, use, stock, signs):
    """First match quantities Q,U. Add ratios before testing the factory level direction."""
    changes = {}
    for name, z in (('Q', q), ('S', stock), ('U', use)):
        changes[name] = z[:, 2]-z[:, 1]
        if name != 'Q':
            changes[name+'Q'] = z[:, 2]/q[:, 2]-z[:, 1]/q[:, 1]
            pieces = changes[name]/q[:, 2]+z[:, 1]*(1/q[:, 2]-1/q[:, 1])
            require(np.max(abs(changes[name+'Q']-pieces)) < 1.e-12,
                    'Current denominator for the numerator term')
    require(set(signs) == set(ORDER) and all(v in (-1, 1) for v in signs.values()),
            'Compare only definite signs')
    joint = np.ones(len(q), bool)
    hit, counts = {}, {}
    for key in ORDER:
        match = signs[key]*changes[key] > 1.e-11
        hit[key] = int(match.sum())
        joint &= match
        counts[key] = int(joint.sum())
    return hit, counts


def files(lab, edition):
    folder = lab/'结构续验_20261230'/'口径分叉'
    receipt = folder/'SHA256SUMS'
    spec = registration()['prior']
    require(digest(receipt) == spec['receipt'] and digest(folder/'登记.md') == spec['registration'],
            'Registered private hashes')
    lines = receipt.read_text(encoding='utf8').splitlines()
    for line in lines:
        sha, name = line.split('  ')
        require(Path(name).name == name and digest(folder/name) == sha, 'Unchanged private check')
    prior = folder.parent/'同单位'/f'{edition}.json'
    require(digest(prior) == read(units.REG)['proof'], 'Original signed common failure set')
    results = read(prior)
    failures = [d for d in p.book.pairs.CALENDAR if all(
        (k := results.get(d+'_'+name)) and k['printed']['hits']['prod_band'] and
        not k['printed']['hits']['fixed'] and not k['printed']['hits']['band'] for name in p.MAIN)]
    raw, extra = read(folder/f'复核{edition}.json'), read(folder/'独立消元.json')
    require(failures == list(raw) == list(extra) == DATES, 'All four failures with production support')
    return raw, extra, results


def edition(lab, ed, inputs):
    raw, extra, results = files(lab, ed)
    levels = steel.levels(lab.parent.parent, ed, p.book.pairs.CALENDAR)
    _, _, strict, _ = demand.clocks(inputs, ed)
    sources = p.panels(lab, ed)
    checks, spans, signs = {}, {}, {}
    for day, rows in p.book.load(lab, ed):
        if day not in DATES:
            continue
        z = p.paths(rows)
        q, u, stock = z['Q'], z['picked']+z['flex'], z['stock']
        gu, gs = net(q, u, stock)
        ref, independent = raw[day], extra[day]
        require(len(q) == ref['n'] == 512, 'Original paired histories')
        i = p.book.pairs.CALENDAR.index(day)
        pair = p.book.pairs.CALENDAR[i:i+2]
        observed = observations(levels, strict, pair)
        hit, counts = same_path(q, u, stock, observed)
        require(observed == independent['observed'] and
                all(hit[k] == ref['split'][k]['match'] for k in ORDER) and
                counts['UQ'] == independent['Q U UQ'] and counts['SQ'] == independent['Q U UQ SQ']
                and counts['S'] == independent['Q U UQ S SQ'],
                'Same paths and strict survey directions')
        signs[day] = dict(hit=hit, counts=counts, observed=observed)
        panel = p.observe(sources, day)
        for name, modes in WIDTH.items():
            x, h, same = panel[name]
            require(same, 'One printing for all three stock endpoints')
            if name == 'five_other':
                days = p.book.pairs.CALENDAR[i-1:i+2]
                for m, row, base in zip(days, x, panel['five'][0], strict=True):
                    line = sources[0][-1][m]
                    require(row[1]+row[2] == line['T'] and row[2]-base[2] == line['O']
                            and row[:2]+row[3:] == base[:2]+base[3:], 'Third component once')
            for mode in modes:
                box = perimeter(x, h, mode)
                for loss, (a, b) in SURVIVAL.items():
                    ids = forward(gu, box, a, b)
                    require(np.array_equal(ids, forward(gs, box, a, b)) and
                            ids.sum() == ref[name][mode][loss]['ok'], 'Total balance by both readings')
                    if loss == 'D' and name in p.MAIN:
                        require(ids.sum() == results[day+'_'+name][mode]['hits']['fixed'],
                                'Original unit-free test')
                    checks.setdefault(name+'_'+mode+'_'+loss, []).append(int(ids.sum()))
                if mode == 'printed':
                    e, side = radius(gs, box)
                    lo, hi = ref[name][mode]['flex']['extra']
                    value, signed_side = independent[name]
                    require(e > 0 and abs(value-e) < 2.e-6 and lo-2.e-6 <= e <= hi+2.e-6
                            and signed_side == side and side in (0, 2, 4)
                            and not forward(gu, box, p.A, 1., e-1.e-4).any(),
                            'Independent extension and strictly excluded interior')
                    spans.setdefault(name, []).append(side//2)
    require(list(signs) == DATES and all(len(z) == 4 for z in checks.values()), 'Complete panel')
    return checks, spans, signs


def aggregate(checks, spans, signs):
    support = {k: dict(windows=sum(n > 0 for n in rows), addresses=sum(rows))
               for k, rows in checks.items()}
    tight = {k: [v.count(i) for i in range(3)] for k, v in spans.items()}
    chain = {k: dict(windows=sum(z['counts'][k] > 0 for z in signs.values()),
                     addresses=sum(z['counts'][k] for z in signs.values())) for k in ORDER}
    reversal = [z for z in signs.values() if all(z['observed'][k] > 0 for k in ('Q', 'U', 'S'))
                and all(z['observed'][k] < 0 for k in ('UQ', 'SQ'))]
    return dict(windows=len(signs), addresses=512*len(signs), support=support, tight=tight, chain=chain,
                factory_misses=sum(z['hit']['S'] == 0 for z in signs.values()),
                reversal=dict(windows=len(reversal), before=sum(z['counts']['SQ'] for z in reversal),
                              after=sum(z['counts']['S'] for z in reversal),
                              factory=sum(z['hit']['S'] for z in reversal)))


def signature():
    return canonical(fingerprints(FILES))


def review(lab):
    require(lab.is_dir() and not lab.resolve().is_relative_to(ROOT), 'Private archives outside repository')
    stamp = signature()
    units.verify(read(units.PUBLIC))
    demand.verify(read(demand.PUBLIC))
    _, inputs = demand.sealed(lab, demand.plan())
    first, second = [edition(lab, ed, inputs) for ed in 'AB']
    require(first == second and stamp == signature(), 'Dual replay without changed inputs')
    report = aggregate(*first)
    return dict(id=904, editions=2, code=stamp, prior=registration()['prior'],
                aggregate=report, aggregate_sha256=canonical(report))


def verify(result):
    spec = registration()
    require(set(result) == {'id', 'editions', 'code', 'prior', 'aggregate', 'aggregate_sha256'} and
            result['id'] == 904 and result['editions'] == 2 and result['code'] == signature()
            and result['prior'] == spec['prior'], 'Portable sources and registered experiment')
    z = result['aggregate']
    require(set(z) == {'windows', 'addresses', 'support', 'tight', 'chain', 'factory_misses', 'reversal'}
            and canonical(z) == result['aggregate_sha256'] and z['windows'] == 4 and z['addresses'] == 2048,
            'Aggregate coverage')
    expected = {name+'_'+mode+'_'+loss: dict(windows=0, addresses=0)
                for name, modes in WIDTH.items() for mode in modes for loss in SURVIVAL}
    require(z['support'] == expected and set(z['tight']) == set(WIDTH) and
            all(len(t) == 3 and sum(t) == 4 and min(t) >= 0 for t in z['tight'].values())
            and z['tight']['five_other'] == [1, 1, 2], 'Stock, trade and survival checks')
    require(set(z['chain']) == set(ORDER) and z['factory_misses'] == 2 and
            z['reversal'] == dict(windows=1, before=136, after=0, factory=0),
            'One common denominator counterexample')
    last = dict(windows=4, addresses=2048)
    for k in ORDER:
        c = z['chain'][k]
        require(set(c) == set(last) and 0 <= c['windows'] <= last['windows']
                and c['windows'] <= c['addresses'] <= min(512*c['windows'], last['addresses']),
                'Same histories, nested sign checks')
        last = c
    require(last == dict(windows=2, addresses=56), 'Full five-sign match')
    return z['chain']


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab', type=lambda v: Path(v).resolve())
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish, 'Publishing requires dual private verification')
    doc = review(args.lab) if args.lab else read(PUBLIC)
    print(verify(doc))
    if args.publish:
        write_json(PUBLIC, doc)
