"""#893. Two common pickup shares on dated D paths. No tree solve."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_commit_inputs as book, dispatch_transfer_evidence as table
from . import dispatch_industry_dispatch_span as span, dispatch_trade_bridge as trade
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_hours_pickup_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*book.FILES, *table.FILES, table.PUBLIC, *span.FILES, span.PUBLIC,
                            *trade.FILES, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_hours_pickup.py']))
A, R, OLD, BAND = .99, .1875, .09375, .01
EPS = 1.e-10
MAIN = ('five', 'two')
TYPES = (*MAIN, 'five_older', 'five_other', 'two_primary', 'two_check')
GATES = ('protection', 'seller', 'buyer', 'first', 'center', 'original', 'r_only', 'k_only',
         'inherited_K', 'band', 'print_outer')
# Row order: share box, opening cover, then batch, stock, export pair and import pair by date.
FLOW = (7, 8, 9, 10, 13, 14, 15, 16)


def signature():
    spec = read(REG)
    require(spec['id'] == 893 and spec['early_targets'] == 8 and
            [spec[k] for k in ('retention', 'r_max', 'r_original', 'k_max', 'stress')] ==
            [A, R, OLD, 1, BAND], 'Registered release and retention rules')
    return span.basis.canonical(fingerprints(FILES))


def paths(z):
    """q0-normalized levels. Do not reset to the next monthly D parent."""
    n = len(z['Q'])
    require(n in (8, 64) and np.all(z['Q'] > 0.) and np.all(z['loss'] == A) and
            np.all(z['pickup_r'] == OLD), 'Original roots, units and timing')
    series = {}
    for name in ('due', 'held', 'Cprev', 'reserve', 'batch', 'flex', 'picked', 'stock', 'Q'):
        block = np.broadcast_arrays(z[name][:, None, None], z[name+'1'][:, :, None], z[name+'2'])
        series[name] = (np.stack(block, -1)/z['Q'][:, None, None, None]).reshape(n*64, 3)
    due, held, reserve, picked, stock = (series[k] for k in ('due', 'held', 'reserve', 'picked', 'stock'))
    errors = (held-OLD*series['Cprev'], due[:, 1:]+A*held[:, :-1]-held[:, 1:]-picked[:, 1:],
              due[:, 1:]+reserve[:, 1:]-A*reserve[:, :-1]-series['batch'][:, 1:],
              A*stock[:, :-1]+series['Q'][:, 1:]-picked[:, 1:]-series['flex'][:, 1:]-stock[:, 1:])
    require(max(np.max(abs(u)) for u in errors) < 1.e-8 and
            np.all(due[:, 1:] >= R*series['Cprev'][:, 1:]) and np.all(series['flex'] > 0.),
            'Same cohort and nonnegative releases throughout the share box')
    return series


def matrix(p, levels, widths=None, inherited=False):
    """Return homogeneous slacks c + b*r + d*k >= 0. Rows share both dates."""
    x = np.asarray(levels, float)
    h = np.zeros_like(x) if widths is None else np.asarray(widths, float)
    require(x.shape == h.shape == (3, 5) and np.isfinite([x, h]).all() and
            np.all(x[:, :3] > h[:, :3]) and np.all(h >= 0.) and np.all(x >= 0.),
            'Three consecutive observations: Q, R, C, gross imports, gross exports')
    Q, S, C, M, X = x.T
    q, s, c, m, e = h.T
    den = Q[0]
    out = []
    zero = np.zeros(len(p['due']))

    def put(level, width, base, r=0., k=0.):
        # This independent outer guard allows the anchor error its best sign in
        # every row, and bounds its coefficient on the full parameter rectangle.
        extra = 0.
        if q[0]:
            extra = q[0]*np.maximum.reduce([abs(base+i*r+j*k) for i in (0., R) for j in (0., 1.)])
        out.append(np.column_stack((zero+(level+width+extra)/den+base, zero+r, zero+k)))

    for b, u, v in ((0., 1., 0.), (R, -1., 0.), (0., 0., 1.), (1., 0., -1.)):
        put(0., 0., b, u, v)
    prior = p['held'][:, 0]
    d = p['flex']
    prior_k = d[:, 0] if inherited else zero
    put(S[0], s[0], -prior-p['reserve'][:, 0], 0., -prior_k)
    prior_r = zero
    for t in (1, 2):
        new_r, new_k = p['Cprev'][:, t], d[:, t]
        put(Q[t], q[t], -p['batch'][:, t])
        put(S[t], s[t], -p['reserve'][:, t], -new_r, -new_k)
        # Full current obligations less newly deferred amounts, plus surviving old lots.
        base = p['due'][:, t]+A*prior+d[:, t]
        dr, dk = new_r-A*prior_r, new_k-A*prior_k
        gate, spread = Q[t]+A*S[t-1]-S[t], q[t]+A*s[t-1]+s[t]
        change, error = C[t]-A*C[t-1], c[t]+A*c[t-1]
        put(gate, spread, -base, dr, dk)
        put(X[t]-gate, spread+e[t], base, -dr, -dk)
        put(change, error, 0., 0., dk)
        put(M[t]-change, error+m[t], 0., 0., -dk)
        prior, prior_r, prior_k = zero, new_r, new_k
    return np.stack(out, 1)


def select(h, mode):
    if mode in ('original', 'r_only', 'k_only', 'band'):
        h = h.copy()
        if mode in ('original', 'k_only'):
            h[:, :2, 0] = (-OLD, OLD)
        if mode in ('original', 'r_only'):
            h[:, 3, 0] = 0.
        if mode == 'band':
            h[:, FLOW, 0] += BAND
    if mode == 'first':
        return h[:, :11]
    if mode in ('protection', 'buyer', 'seller'):
        omit = [i for j, i in enumerate(FLOW) if mode != ('seller' if j % 4 < 2 else 'buyer')]
        return np.delete(h, omit, 1)
    require(mode in GATES, 'Known pickup screen')
    return h


def project(h):
    """Vertices of bounded two-dimensional sets, including faces and singletons."""
    require(h.ndim == 3 and h.shape[2] == 3 and np.isfinite(h).all(), 'Finite homogeneous rows')
    i, j = np.triu_indices(h.shape[1], 1)
    bounds = np.full((len(h), 2, 2), np.nan)
    for start in range(0, len(h), 192):
        part = h[start:start+192]
        v = np.cross(part[:, i], part[:, j])
        valid = v[:, :, 0] != 0.
        v /= np.where(valid, v[:, :, 0], 1.)[:, :, None]
        ok = valid & (np.einsum('bak,bvk->bva', part, v) >= -EPS).all(2)
        chosen = np.flatnonzero(ok.any(1))
        for side, sign in enumerate((1., -1.)):
            limits = np.where(ok[:, :, None], sign*v[:, :, 1:], np.inf).min(1)
            bounds[start+chosen, side, :] = sign*limits[chosen]
    return bounds


def cut(p, levels, widths):
    """Single period, even without buyer observations. Positive means a necessary gap."""
    Q, S, _, _, X = np.asarray(levels, float).T
    q, s, _, _, x = np.asarray(widths, float).T
    release = p['due'][:, 1]+A*p['held'][:, 0]+p['flex'][:, 1]
    # H1 and K1 cannot also pay for unallocated sales. The opposite inequality
    # sets both first deferrals to zero, assuming no inherited flexible lot.
    smallest = np.min(release+p['reserve'][:, 1])
    largest = np.max(release)
    hi = (Q[0]-q[0])*smallest-Q[1]-q[1]-A*(S[0]+s[0])
    lo = Q[1]-q[1]+A*(S[0]-s[0])-S[1]-s[1]-(Q[0]+q[0])*largest-X[1]-x[1]
    return float(hi/Q[0]), float(lo/Q[0])


def panels(lab, edition):
    table.verify(read(table.PUBLIC))
    printed = table.records(lab.parent.parent, read(table.REG))
    history = lab/'行业检验_20261229'/f'history{edition}.json'
    require(digest(history) == read(span.rings.PUBLIC[0])['private'], 'Two-location source')
    versions = read(history)['series']
    stock = versions['early_aug2023']
    require(all(v == versions['late_aug2023'][d] for d, v in stock.items() if d >= '2024-07'),
            'One inventory history in the D coverage')
    panel = span.report(lab, stock)
    imports = trade._load(lab.parent.parent/'Agent'/'公开数据补采_20261227')
    return printed, stock, panel, imports


def observe(sources, day):
    printed, stock, panel, customs = sources
    i = list(stock).index(day)
    dates = list(stock)[i-1:i+2]
    j = book.pairs.CALENDAR.index(day)
    require(dates[1:] == list(book.pairs.CALENDAR[j:j+2]), 'No gap or spliced endpoints')
    eligible = [p for p in printed if all(d in p for d in dates)]
    choices = {}
    if eligible:
        for name in ('five', 'five_other', 'five_older'):
            if name == 'five_older' and len(eligible) < 2:
                continue
            issue = eligible[0] if name == 'five_older' else eligible[-1]
            extra = int(name == 'five_other')
            x = [[z['Q'], z['R'], z['C']+extra*z['O'], z['M'], z['X']] for z in (issue[d] for d in dates)]
            choices[name] = (x, [[.5, .5, .5*(1+extra), .5, .5]]*3, True)
    if all(d in customs for d in dates[1:]):
        shared = set.intersection(*[{b['sha256'] for b in stock[d]['prints']} for d in dates])
        for name in ('two', 'two_primary', 'two_check'):
            x, h = [], []
            for t, d in enumerate(dates):
                lo, hi = panel[d]['primary' if name == 'two_primary' else 'all']
                flow = [] if not t else [getattr(customs[d], 'check' if name == 'two_check' else 'main')[k]
                                         for k in ('import', 'export')]
                x.append([(lo+hi)/2., stock[d]['refinery_t'], stock[d]['downstream_t']]+
                         ([float(n.point) for n in flow] or [0., 0.]))
                h.append([(hi-lo)/2., .5, .5]+([float(n.half) for n in flow] or [0., 0.]))
            choices[name] = (x, h, bool(shared))
    return choices


def certificate(h, doc):
    """Check a previously sealed minimax bracket by geometry below and a witness above."""
    low, high = max(0., doc['low']-2.e-8), doc['high']
    require(0. <= low <= high < low+3.e-8, 'Ordered conservative bracket')
    if low:
        b = h.copy()
        b[:, FLOW, 0] += low
        require(np.isnan(project(b)).all(), 'No parameter pair below certificate')
    u = h[doc['best']].copy()
    u[list(FLOW), 0] += high
    require(np.min(u@np.r_[1., doc['point'][:2]]) >= -1.e-9, 'Same point at upper endpoint')
    return low, high


def replay(p, levels, indices, point, inherited):
    """Separate node accounts. A deferred lot is picked up only once."""
    Q, S, C, M, X = np.asarray(levels, float).T
    r, k = point[:, 1], point[:, 2]
    def amount(name, t):
        return Q[0]*p[name][indices, t]
    H = amount('held', 0)
    K = k*amount('flex', 0) if inherited else 0.
    free = S[0]-amount('reserve', 0)-H-K
    for t in (1, 2):
        d = amount('flex', t)
        h, j = r*amount('Cprev', t), k*d
        paid = amount('due', t)-h+A*H
        sent = d-j+A*K
        exp = Q[t]+A*S[t-1]-S[t]-paid-sent
        imp = C[t]-A*C[t-1]+d-sent
        end = A*free+Q[t]-amount('batch', t)-d-exp
        require(all(np.min(x) >= -1.e-9*Q[0] for x in
                    (free, end, paid, sent, exp, X[t]-exp, imp, M[t]-imp)) and
                np.max(abs(end+h+j+amount('reserve', t)-S[t])) < 1.e-9*Q[0],
                'Free stock, dated lots and both trade legs')
        H, K, free = h, j, end


def check_panel(p, key, source, saved, archive, main):
    x, h, common = source
    require(x == saved['source']['x'] and h == saved['source']['h'] and
            common == saved['source']['common'], 'Same printed levels and widths')
    center = matrix(p, x)
    variants = dict(inherited_K=matrix(p, x, inherited=True), print_outer=matrix(p, x, h))
    result = dict(common=common, paths=len(center))
    for mode in GATES:
        constraints = select(variants.get(mode, center), mode)
        bounds = project(constraints)
        ids = np.flatnonzero(np.isfinite(bounds[:, 0, 0]))
        n = len(ids)
        require(n == saved[mode]['n'], 'Independent geometric replay: '+mode)
        result[mode] = n
        if n:
            for j, name in enumerate(('r', 'k')):
                parts = saved[mode][name]
                require(abs(bounds[ids, 0, j].min()-parts[0][0]) < 1.e-8 and
                        abs(bounds[ids, 1, j].max()-parts[-1][1]) < 1.e-8, 'Axis projections')
        if mode in ('center', 'print_outer', 'band', 'inherited_K'):
            prefix = key+'_'+mode
            require(np.array_equal(archive[prefix+'_ids'], ids) and
                    np.max(abs(archive[prefix]-constraints)) < 1.e-12, 'Original pathwise restrictions')
            if n and mode in ('center', 'inherited_K'):
                points = archive[prefix+'_w']
                require(points.shape == (n, 3) and np.all(points[:, 0] == 1.) and
                        np.min(np.einsum('bmk,bk->bm', constraints[ids], points)) > -1.e-9,
                        'One joint witness per survivor')
                replay(p, x, ids, points, mode == 'inherited_K')
        if mode == 'center' and n:
            result['projected'] = {name: saved[mode][name] for name in ('r', 'k')}
    if main:
        result['gap'] = certificate(center, saved['radius'])
        result['outer'] = certificate(variants['print_outer'], saved['print_radius'])
        result['seller_cut'] = cut(p, x, h)
    return result


def common_axis(parts):
    """A disjoint marginal projection suffices to reject a common pair."""
    left = [(0., 1.)]
    for sets in parts:
        left = [(max(l, p), min(h, q)) for l, h in left for p, q in sets
                if max(l, p) <= min(h, q)+EPS]
    return bool(left)


def aggregate(group, main):
    rows = [z for z in group if z['center']]
    out = dict(windows=len(group), paths=sum(z['paths'] for z in group),
               same_print=sum(int(z['common']) for z in group),
               same_print_pass=sum(int(z['common']) for z in rows),
               accepted=sum(z['center'] for z in rows),
               passes={k: sum(int(z[k] > 0) for z in group) for k in GATES})
    if main:
        out['separate_axes'] = [k for k in ('r', 'k') if len(rows) > 1 and not common_axis(
            [z['projected'][k] for z in rows])]
        out['worst_window'] = [max(z['gap'][i] for z in group) for i in (0, 1)]
        out['worst_outer_lower'] = max(z['outer'][0] for z in group)
        out['seller_cuts'] = [max(0., max(z['seller_cut'][i] for z in group)) for i in (0, 1)]
    return out


def edition(lab, ed):
    folder = lab/'结构续验_20261230'/'批次'
    private = read(REG)['private']
    check = folder/'crosscheck.json'
    file = folder/ed/'summary.json'
    seal = file.with_name('sha256.json')
    blob = file.with_name('domain.npz')
    require(digest(folder/'事前登记.md') == private['plan'] and digest(check) == private['certificates']
            and digest(file) == private['summary'] and digest(seal) == read(check)['editions']['AB'.index(ed)]
            and digest(blob) == read(seal)[blob.name], 'Sealed independent pathwise certificates')
    saved = read(file)['rows']
    inputs = panels(lab, ed)
    result = {k: dict(early=[], remaining=[]) for k in TYPES}
    with np.load(blob, allow_pickle=False) as archive:
        for day, z in book.load(lab, ed):
            rows = observe(inputs, day)
            require(set(rows) == set(saved[day]), 'Complete source coverage')
            p = paths(z)
            split = 'early' if book.pairs.CALENDAR.index(day)+1 < 8 else 'remaining'
            for k, values in rows.items():
                result[k][split].append(check_panel(p, day+'_'+k, values, saved[day][k], archive, k in MAIN))
    return {k: {t: aggregate(group, k in MAIN) for t, group in entry.items()} for k, entry in result.items()}


def compute(lab):
    code = signature()
    require(lab.is_dir() and not lab.resolve().is_relative_to(ROOT), 'Private input directory')
    first, second = [edition(lab, ed) for ed in 'AB']
    require(first == second and code == signature(), 'Same signed results, no input change')
    return dict(id=893, code=code, evidence=read(REG)['private']['certificates'], samples=first)


def verify(body):
    require(body['id'] == 893 and signature() == body['code'] and
            body['evidence'] == read(REG)['private']['certificates'] and
            set(body['samples']) == set(TYPES), 'Signed pickup audit')
    for name, blocks in body['samples'].items():
        expected = (1, 7) if name == 'five_older' else (5, 11) if name.startswith('five') else (2, 13)
        require(set(blocks) == {'early', 'remaining'}, 'Preserve split')
        for split, n in zip(('early', 'remaining'), expected, strict=True):
            z = blocks[split]
            g = z['passes']
            seam = int(name.startswith('two') and split == 'remaining')
            require(z['windows'] == n and z['same_print'] == n-seam and set(g) == set(GATES)
                    and z['paths'] == 512*n+(3584 if split == 'remaining' and name != 'five_older' else 0)
                    and all(isinstance(x, int) and 0 <= x <= n for x in g.values())
                    and g['protection'] == n and g['original'] <= min(g['r_only'], g['k_only'])
                    and max(g['r_only'], g['k_only']) <= g['center']
                    and g['center'] <= min(g[k] for k in ('first', 'buyer', 'seller', 'print_outer', 'band'))
                    and 0 <= z['same_print_pass'] <= g['center'] <= z['same_print_pass']+seam
                    and g['center'] <= z['accepted'] <= z['paths'] and
                    bool(g['center']) == bool(z['accepted']), 'Coverage, physical guards and nesting')
            if split == 'early':
                require(all(g[k] < n for k in ('center', 'band', 'inherited_K', 'print_outer')),
                        'At least one impossible window, no common estimate')
            if name in MAIN:
                lo, hi = z['worst_window']
                require(0. < z['worst_outer_lower'] <= hi and 0. < lo <= hi <= lo+3.e-8 and
                        all(0. <= d <= hi for d in z['seller_cuts']) and
                        g['center'] == (2 if name == 'two' and seam else 0) and
                        z['same_print_pass'] == (1 if name == 'two' and seam else 0) and
                        z['separate_axes'] == (['r', 'k'] if name == 'two' and seam else []),
                        'Individual bounds and disjoint surviving projections')
    return {k: [body['samples'][k][s]['passes']['center'] for s in ('early', 'remaining')] for k in MAIN}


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
