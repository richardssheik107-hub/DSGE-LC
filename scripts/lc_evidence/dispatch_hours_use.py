"""#897. Conditional two-site use intervals and a within-tree unit diagnostic."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_hours_pickup as prior, dispatch_opening_inputs as start
from . import dispatch_dated_inputs as clock
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_hours_use_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES, prior.PUBLIC, *start.FILES, *clock.FILES, REG,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_hours_use.py']))
A = prior.A
SOURCES = prior.MAIN
MODES = ('center', 'printed')
DATES = ('2026-02', '2026-03')
EPS = 1.e-6  # tonnes, applied only to numerical checks
WEIGHT = np.array([1., 1., 1.+A])


def signature():
    spec = read(REG)
    require(spec['id'] == 897 and spec['early_targets'] == 8 and spec['retention'] == A == .99
            and tuple(spec['perimeters']) == SOURCES, 'Original conditional use test')
    return prior.span.basis.canonical(fingerprints(FILES))


def box(x, h):
    """Q, factory, downstream and maximum gross trade. The first row is the opening."""
    v, w = np.asarray(x, float), np.asarray(h, float)
    require(v.shape == w.shape == (3, 5) and np.isfinite([v, w]).all() and
            (v[:, :3] > w[:, :3]).all() and (v >= 0.).all() and (w >= 0.).all(),
            'Three positive endpoints and valid print widths')
    return (v-w).T[:3], (v+w).T


def segments(x, h):
    """Bounds on discounted use on [1], [2], and [1,2]. Middle stocks cancel only in [1,2]."""
    (q, r, c), (Q, R, C, M, X) = box(x, h)
    low, high = [], []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        powers = A**np.arange(j-i-1, -1, -1)
        low.append(A**(j-i)*(r[i]+c[i])+powers@(q-X)[i+1:j+1]-R[j]-C[j])
        high.append(A**(j-i)*(R[i]+C[i])+powers@(Q+M)[i+1:j+1]-r[j]-c[j])
    return np.array(low), np.array(high), q[0], Q[0]


def intervals(u, bands):
    """Minimize max |change| at one common opening conversion on each path.

    u is D use divided by its own prior model production. E is in tonnes.
    Each of the three segment constraints on measured opening production
    widens by E times the sum of retention powers divided by segment use.
    """
    lo, hi, q, Q = bands
    u = np.asarray(u, float)
    require(u.ndim == 2 and u.shape[1] == 2 and len(u) > 0 and (u > 0.).all()
            and np.isfinite(u).all() and lo.shape == hi.shape == (3,)
            and np.isfinite([lo, hi]).all() and (lo <= hi).all() and 0. < q <= Q < np.inf,
            'Two positive uses, a positive anchor and three segments')
    total = np.column_stack((u, A*u[:, 0]+u[:, 1]))
    l, h, step = lo/total, hi/total, WEIGHT/total
    # Every lower endpoint must meet every upper endpoint, including the fixed anchor.
    between = (l[:, :, None]-h[:, None, :])/(step[:, :, None]+step[:, None, :])
    radius = np.maximum.reduce((np.zeros(len(u)), between.max((1, 2)),
                                ((l-Q)/step).max(1), ((q-h)/step).max(1)))
    left = np.maximum(q, (l-radius[:, None]*step).max(1))
    right = np.minimum(Q, (h+radius[:, None]*step).min(1))
    low, high = lo[:2]-Q*u, hi[:2]-q*u
    yes = np.maximum(q, l.max(1)) <= np.minimum(Q, h.min(1))+EPS
    require(np.all(left <= right+EPS) and np.array_equal(radius <= EPS, yes),
            'Common scale and inventory path')
    return dict(low=low, high=high, radius=radius, orig=yes,
                plus=h.min(1) >= q-EPS, minus=l.max(1) <= Q+EPS)


def confirm(p, x, h, saved, result):
    """Validate a minimizing witness and the original contract floors separately."""
    (q, r, c), (Q, R, C, M, X) = box(x, h)
    worst = q[1:]+A*r[:-1]-R[1:]-X[1:]
    paid = Q[0]*p['picked'][:, 1:]
    require(np.all(worst >= paid-EPS) and np.all(worst-C[1:]+A*c[:-1] >= paid-EPS)
            and np.all(q[1:] >= Q[0]*p['batch'][:, 1:]-EPS),
            'Sector and trade limits allow the full use interval with original pickup')
    for k, y in result.items():
        v = saved[k]
        require(y.shape == v.shape and np.allclose(y, v, rtol=0., atol=EPS),
                'Signed private use projections: '+k)
    F, B, prod, imp, exp, anchor, shift = (
        saved[k] for k in ('factory', 'buyer', 'production', 'imp', 'exp', 'chosen', 'shift'))
    require(F.shape == B.shape == (len(anchor), 3) and
            prod.shape == imp.shape == exp.shape == shift.shape == (len(anchor), 2)
            and np.all((anchor >= q[0]-EPS) & (anchor <= Q[0]+EPS)),
            'Shared dated measurement levels')
    P = anchor[:, None]*p['picked'][:, 1:]
    d = anchor[:, None]*p['flex'][:, 1:]+shift
    f = prod+A*F[:, :-1]-F[:, 1:]-exp-P
    require(all(np.min(z) >= -EPS for z in (F-r, R-F, B-c, C-B, prod-q[1:], Q[1:]-prod,
                imp, exp, M[1:]-imp, X[1:]-exp, f, d)) and
            np.max(abs(B[:, 1:]-A*B[:, :-1]-f-imp+d)) <= EPS and
            np.max(abs(np.max(abs(shift), 1)-result['radius'])) <= EPS,
            'Both locations, retained deliveries and the common change bound')
    floors = p['held']+p['reserve']
    sure = np.all(r >= Q[0]*floors-EPS, axis=1)
    possible = np.all(R >= q[0]*floors-EPS, axis=1)
    require(np.array_equal(sure, possible) and np.array_equal(sure, saved['covered'])
            and np.all(r >= Q[0]*p['reserve']-EPS),
            'Classify any paid-lot coverage exceptions explicitly')
    return sure


def classify(result, covered):
    ok = result['orig']
    up, down = result['low'] > EPS, result['high'] < -EPS
    can = ~(up | down)
    require(np.all(~ok | can.all(1)) and np.all(~ok | (result['plus'] & result['minus'])),
            'Address-level implications')
    first, second = can.any(0)
    return dict(paths=len(ok), count=int(ok.sum()), covered=int((ok & covered).sum()),
                uncovered=int((~covered).sum()), first=int(not first),
                second=int(first and not second), linking=int(first and second and not ok.any()),
                up=int(not result['minus'].any()), down=int(not result['plus'].any()),
                both=int((~result['plus'] & ~result['minus']).sum()),
                forced_down_paths=int(down.any(1).sum()), gap=float(result['radius'].min()))


def aggregate(rows):
    keys = ('paths', 'count', 'covered', 'uncovered', 'first', 'second', 'linking',
            'up', 'down', 'both', 'forced_down_paths')
    rejected = {k for k, z in rows.items() if not z['count']}
    return dict(windows=len(rows), common=sum(int(s['shared']) for s in rows.values()),
                pass_windows=len(rows)-len(rejected),
                pass_covered=sum(int(s['covered'] > 0) for s in rows.values()),
                worst=max(s['gap'] for s in rows.values()),
                **{k: sum(s[k] for s in rows.values()) for k in keys})


def roots(lab, ed, source):
    """Read prior signed #571 keys and #607 identities. No calls to model solvers."""
    study = lab.parent.parent
    directory = study/'交付与货权_20261227'/'runs607'
    origin = read(directory/'both/i1_near/lane0/index.json')['origin']
    targets = {(d, k) for d in clock.DAYS for k in range(8)}
    sealed = clock.source.clock._sealed(directory, clock.RULE, origin, targets)
    schedule = start.vintage.BOOK.vintages(study, ed)
    keys = []
    for j, day in enumerate(DATES):
        meta = schedule[day]
        saved = source['roots'][day]
        require((meta['root'], meta['month'], meta['layer']) == ('2026-01', '2025-12', j)
                and saved['deadline'] == meta['deadline'] and saved['survey'] == meta['published'],
                'Same December balance, delayed March target')
        records = []
        for k in range(8):
            root = clock.solver.lag.prev.path(study/'交付与存量_20261226'/'前期载荷571', 1, 'near', k % 4)
            sub = Path(day)/f'pair{k}'/'audit.json'
            initial, sha = clock.receipts._receipt(root/sub)
            final, mark = clock.receipts._receipt(directory/clock.ARM/clock.RULE/f'lane{k%4}'/sub)
            key = initial['key']
            require(sealed[day, k] == mark and initial['passed'] and [sha, mark] == saved['checks'][k]
                    and (key['id'], key['month'], key['day'], key['layer'], key['sign']) ==
                    (571, '2025-12', day, 1+j, 2*k+1), 'Original dated state and sign')
            clock.source.clock._accepted(final, key, sha)
            records.append([key['cover'], key['ratio'], *key['delta']])
        require(np.all(np.ptp(records, axis=0) == 0.) and records[0] == saved['open'],
                'Single correction within each target')
        keys.append(records[0])
    require(keys[0][:2] == keys[1][:2] and keys[0][2] != keys[1][2] and keys[0][3] == keys[1][3],
            'Different inherited demand corrections')


def dated_trees(orders, opening):
    """Only align histories inside each tree. Suppress the eight repeated April outcomes."""
    f, m = (orders[d] for d in DATES)
    a, b = (opening[d] for d in DATES)
    for panel, prev in ((f, a), (m, b)):
        require(np.array_equal(panel['Q'], prev['Q']) and
                np.array_equal(panel['pair'], prev['pair']) and np.array_equal(panel['parent'], prev['parent']),
                'Same #764 and #789 address')
    require(np.array_equal(b['Q0'], np.repeat(b['Q0'][::8], 8))
            and np.min(abs(f['Q1'].reshape(-1, 1)-m['Q'][None, :])) > 1.e-11,
            'No common February state between the two target trees')
    return dict(F=((f['picked2']+f['flex2']).ravel(), np.repeat(f['Q'], 64), f['Q1'].ravel().repeat(8)),
                M=((m['picked1']+m['flex1']).ravel(), b['Q0'].repeat(8), m['Q'].repeat(8)))


def anchors(use, production, measured, half, low, high, denominator):
    """One March interval, one conversion per address. No across-tree pairing."""
    require(use.shape == production.shape == (512,) and np.all(use > 0.) and np.all(production > 0.)
            and measured > half >= 0. and 0. < low <= high and denominator > 0.,
            'One target, one positive unit per history')
    left = low-(measured+half)*use/production
    right = high-(measured-half)*use/production
    return ((left <= EPS) & (right >= -EPS)), float(left.min()/denominator)


def march(sources, trees, data, md, saved):
    f, m = (prior.observe(sources, d) for d in DATES)
    out = {}
    for name in SOURCES:
        x, h, _ = f[name]
        y, g, _ = m[name]
        tags = [saved[d][name]['source']['tag'] for d in DATES]
        same = tags[0] == tags[1] if name == 'five' else bool(set(tags[0]) & set(tags[1]))
        require(same and x[1][:3] == y[0][:3] and h[1][:3] == g[0][:3] and
                x[2] == y[1] and h[2] == g[1], 'Identical March print and opening balances')
        for mode in MODES:
            width = np.asarray(h)*int(mode == 'printed')
            lo, hi, *_ = segments(x, width)
            a, b, *_ = segments(y, np.asarray(g)*int(mode == 'printed'))
            require(abs(lo[1]-a[0]) < EPS and abs(hi[1]-b[0]) < EPS, 'Same March use bounds')
            for tree, (use, jan, feb) in trees.items():
                prefix = '_'.join((name, mode, tree))
                require(np.all((x[1][0]+width[1][0])*jan < (x[0][0]-width[0][0])*feb),
                        'Second unit is smaller on every retained history')
                flags = []
                for j, prod in enumerate((jan, feb)):
                    mask, gap = anchors(use, prod, x[j][0], width[j][0], lo[1], hi[1], x[1][0])
                    old = md['table'][prefix+'_'+str(j)]
                    require(mask.sum() == old['n'] and abs(gap*100-old['pct'][0]) < EPS,
                            'Dated unit diagnostic')
                    flags.append(mask)
                u, v = flags
                if tree == 'F':
                    row = data[DATES[0]+'_'+name][mode]
                    require(u.sum() == row['joint'] == row['second_ok'], 'February tree')
                else:
                    require(8*v.sum() == data[DATES[1]+'_'+name][mode]['first_ok'], 'March tree')
                out[prefix] = dict(january=int(u.sum()), february=int(v.sum()),
                                   lost=int((u & ~v).sum()), gained=int((~u & v).sum()),
                                   february_floor=gap)
    return out


def edition(lab, ed):
    base = lab/'结构续验_20261230'
    folder = base/'合计用料'
    private = read(REG)['private']
    files = dict(plan=folder/'事前登记.md', index=folder/ed/'sha256.json',
                 march=folder/ed/'march.json', cross=folder/'cross.json')
    require({k: digest(v) for k, v in files.items()} == private, 'Signed private editions')
    idx, cross, md = (read(files[k]) for k in ('index', 'cross', 'march'))
    other = base/'批次'/ed/'summary.json'
    archive = folder/ed/'witness.npz'
    info = folder/ed/'details.json'
    require(digest(other) == idx['sources'] == read(prior.REG)['private']['summary'] and
            idx['module'] == prior.signature() and idx['plan'] == cross['source'] == private['plan']
            and idx['summary'] == digest(info) == cross['main'] and digest(archive) == idx['points']
            and private['march'] == cross['march'] and digest(folder/ed/'march.npz') == md['files']
            and md['core'] == idx['program'] and cross['lp_count'] == 240 and 0 <= cross['lp_gap'] < EPS,
            'Original sealed inputs and independent LP checks')
    data, saved = read(info), read(other)['rows']
    sources = prior.panels(lab, ed)
    windows = {name: {mode: {} for mode in MODES} for name in SOURCES}
    orders = {}
    with np.load(archive, allow_pickle=False) as blob:
        for day, z in prior.book.load(lab, ed):
            p = prior.paths(z)
            if day in DATES:
                orders[day] = z
            require(np.array_equal(blob[day+'_node'], list(np.ndindex(len(z['Q']), 8, 8))),
                    'Natural parent, child, grandchild order')
            u = p['picked'][:, 1:]+p['flex'][:, 1:]
            for name, (x, h, common) in prior.observe(sources, day).items():
                if name not in SOURCES:
                    continue
                key = day+'_'+name
                old = saved[day][name]['source']
                early = prior.book.pairs.CALENDAR.index(day)+1 < 8
                require(old['x'] == x and old['h'] == h and common == old['common'] == data[key]['common']
                        and early == data[key]['early'], 'Original splits and measurement boxes')
                for mode in MODES:
                    widths = np.asarray(h)*int(mode == 'printed')
                    calc = intervals(u, segments(x, widths))
                    pre = key+'_'+mode+'_'
                    fields = (*calc, 'factory', 'buyer', 'production', 'imp', 'exp', 'chosen', 'shift', 'covered')
                    covered = confirm(p, x, widths, {k: blob[pre+k] for k in fields}, calc)
                    rec = classify(calc, covered)
                    rec.update(shared=common, early=early)
                    rec['gap'] /= x[0][0]
                    test = data[key][mode]
                    require(rec['count'] == test['joint'] and rec['covered'] == test['joint_covered']
                            and abs(100*rec['gap']-test['gap_pct']) < EPS, 'Replayed minima')
                    windows[name][mode][day] = rec
    require(sum(len(windows[k]['center']) for k in SOURCES) == len(data) == 31,
            'All eligible windows')
    roots(lab, ed, md['roots'])
    opening = {d: z for d, z in start.load(lab, ed) if d in DATES}
    diagnostic = march(sources, dated_trees(orders, opening), data, md, saved)
    samples = {}
    overlap = {}
    for mode in MODES:
        v, w = (windows[name][mode] for name in SOURCES)
        shared = set(v) & set(w)
        common = {d for d in shared if v[d]['shared'] and w[d]['shared']}
        rejected = {d for d in shared if not v[d]['count'] and not w[d]['count']}
        overlap[mode] = dict(windows=len(shared), common=len(common), rejected=len(rejected),
                             common_rejected=len(common & rejected))
        for name in SOURCES:
            for label in ('early', 'remaining'):
                group = {d: r for d, r in windows[name][mode].items() if r['early'] == (label == 'early')}
                samples['_'.join((name, label, mode))] = aggregate(group)
    return dict(samples=samples, overlap=overlap, diagnostic=diagnostic)


def compute(lab):
    code = signature()
    require(lab.is_dir() and not lab.resolve().is_relative_to(ROOT), 'Private input directory')
    prior.verify(read(prior.PUBLIC))
    one, two = [edition(lab, ed) for ed in 'AB']
    require(one == two and code == signature(), 'Same signed inputs and aggregate results')
    return dict(id=897, code=code, evidence=read(REG)['private']['cross'], **one)


def verify(body):
    require(body['id'] == 897 and body['code'] == signature() and
            body['evidence'] == read(REG)['private']['cross'] and
            body['overlap'] == {k: dict(windows=13, common=13, rejected=5, common_rejected=5)
                                for k in MODES}, 'Original coverage and fingerprints')
    groups = body['samples']
    result = {}
    for key, n in zip(('five_early', 'five_remaining', 'two_early', 'two_remaining'), (5, 11, 2, 13)):
        center, printed = (groups[key+'_'+k] for k in MODES)
        for z in (center, printed):
            failures = n-z['pass_windows']
            require(z['windows'] == n and z['common'] == n-int(key == 'two_remaining')
                    and z['paths'] == 512*n+3584*int('remaining' in key)
                    and z['pass_covered'] == z['pass_windows'] <= z['covered'] <= z['count'] <= z['paths']
                    and 0 <= z['count']-z['covered'] <= z['uncovered'] <= z['paths']
                    and z['first']+z['second'] == failures == z['up']
                    and z['linking'] == z['both'] == z['down'] == 0
                    and 0. <= z['worst'] < 1. and bool(z['worst']) == bool(failures),
                    'Address, sign and window implications')
        require(center['count'] <= printed['count'] and center['worst'] >= printed['worst']-1.e-12
                and center['pass_windows'] == printed['pass_windows'], 'Printed bounds nest centers')
        result[key] = printed['pass_windows']
    for name in SOURCES:
        for tree in ('F', 'M'):
            u, v = (body['diagnostic']['_'.join((name, k, tree))] for k in MODES)
            require(0 < u['january'] <= v['january'] <= 512 and
                    0. < v['february_floor'] <= u['february_floor']+1.e-12 and
                    all(s['january'] == s['lost'] and s['february'] == s['gained'] == 0 for s in (u, v)),
                    'Within-tree comparison only')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', type=lambda p: Path(p).resolve())
    ap.add_argument('--publish', action='store_true')
    args = ap.parse_args()
    require(args.lab or not args.publish, 'Both private editions required to publish')
    report = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish:
        write_json(PUBLIC, report)
