"""#386. Separate conditional price exposures, delayed physical information and hypothetical orders."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_timing as tim, live_news as news, live_curve_data as curve
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_angles_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
ROUTES = VERIFY/'lc_evidence_emp_routes_20261225.json'
FILES = list(dict.fromkeys([*tim.FILES, *news.FILES, news.OUT, *curve.FILES, curve.OUT,
                            ROUTES, DOC, Path(__file__).resolve()]))
KEYS = ['spot', 'front', 's', 'q', 'u', 'ore', 'brine', 'c', 'plan', 'd', 'rel']
SIGNS = np.asarray(list(product((-1., 0., 1.), repeat=3)))
RANK = P['rank_tolerance']


def data(study):
    run = study/'真实校准_20261225'
    f = study/'实据校核_20261225/曲线A/strip.csv'
    table = [r for r in rows(f, read(curve.OUT)['local_sha256']['strip.csv']) if r['rank'] == '10'][:26]
    routes = mapped(rows(run/'工艺A/routes.csv', read(ROUTES)['local_sha256']['routes.csv']), 'month')
    stocks = tim.score.ST.split.load(study)[10]
    dates = [r['month'] for r in table]
    require(dates == months(P['start'], '2026-06') and [r['month'] for r in stocks] == dates[:17],
            'Observed calendars')
    for a, b in zip(table[:-1], table[1:], strict=True):
        require(a['code2'] == b['code1'] and a['code1'] == b['code0'], 'Maturity continuity')
    def log(k, source=table):
        return np.log([float(r[k]) for r in source])
    p, f, g = [log(k)-log('cpi') for k in ('spot', 'close1', 'close2')]
    sc, mi, br = [np.array([float(routes[t][k+'_t']) for t in dates]) for k in ('sc', 'mica', 'salt')]
    np.testing.assert_allclose(np.log(sc+mi+br), log('q'), atol=1.e-13, rtol=0.)
    panel = dict(spot=p[1:]-f[:-1], front=f[1:]-g[:-1], s=(g-f)[1:],
                 q=np.diff(np.log(sc+mi+br)), ore=np.diff(np.log(sc/(mi+br))),
                 brine=np.diff(np.log(mi/br)))
    result = {}
    for n in P['dates']:
        x = {k: y[:n-1] for k, y in panel.items()}
        if n == 17:
            x.update(u=np.diff(log('U', stocks)), d=np.diff(log('D', stocks)))
            x['rel'] = x['u']-x['d']
        else:
            x['u'] = np.diff(log('mysteel')[:n])
        require(all(len(y) == n-1 and np.isfinite(y).all() for y in x.values()), 'Same support')
        result[n] = {k: float(z.std(ddof=1)) for k, z in x.items()}
    return result


def regime(z, n):
    """Return immediate and inherited loadings, with the latter on the previous state."""
    M, T, W = z['M'], z['T'], z['W']
    require(len(M) in (18, 23), 'Unique shadow quote')
    np.testing.assert_allclose(M[[5, 6]]@T, M[[6, -1]], atol=1.e-10, rtol=0.)
    a = [M[5], M[6], M[-1]-M[6], M[4], M[8], M[0]-M[3], M[1]-M[2], M[11], M[10]]
    if n == 17 and len(M) == 23:
        a.extend([M[17], M[8]-M[17]])
    a = np.asarray(a)
    H = a@W
    L = a@T-a
    L[:2] = 0.  # M[5]T=M[6], M[6]T=M[-1]
    L[2] = a[2]@T
    require(np.max(abs(H[:, 3])) < RANK, 'Slack collateral')
    return KEYS[:len(a)], H, L


def inherited(z, n, H, L):
    """Finite-start covariance, no stationary wealth. Prior states include the first retained level."""
    T, Q = z['T'], z['W']@z['W'].T
    omega = np.zeros_like(Q)
    total = np.zeros_like(Q)
    for j in range(P['burn']+n-1):
        omega = T@omega@T.T+Q
        if j >= P['burn']:
            total += omega
    nuisance = L@(total/(n-1))@L.T
    # Same dates and demeaning as the actual standard deviations, for unobserved series only.
    r = np.zeros((n-1, len(H), P['burn']+n, 4))
    r[0, :, P['burn']+1] = H
    term = z['W']
    for j in range(P['burn']+1):
        r[0, :, P['burn']-j] = L@term
        term = T@term
    for j in range(1, n-1):
        r[j, :, 1:] = r[j-1, :, :-1]
        # The finite sample starts before the first prefix. Retain the earliest shock in each row.
        r[j, :, 0] = L@term
        term = T@term
    total2 = np.einsum('tijk,thjk->ih', r, r)/(n-1)
    np.testing.assert_allclose(total2, nuisance+H@H.T, rtol=1.e-9, atol=1.e-12)
    zero = r-r.mean(axis=0)
    model_sd = np.sqrt((zero**2).sum((0, 2, 3))/(n-2))
    return .5*(nuisance+nuisance.T), model_sd


def whiten(keys, h, covariance, scales, scenario, known):
    sd = np.asarray([scales[k] for k in keys])
    require(np.isfinite(sd).all() and min(sd) > 0, 'Nonzero observed or model scale')
    noise = P['noise'][scenario]
    r = np.eye(len(keys))
    r[0, 1] = r[1, 0] = noise.get('price_corr', 0.)
    if 's' in keys:
        r[1, 2] = r[2, 1] = noise.get('repricing_slope_corr', 0.)
    total = np.outer(sd, sd)*noise['size']**2
    error = r*total
    if not known:
        error += covariance
    return np.linalg.solve(np.linalg.cholesky(error), h[:, :3])


def diagnostics(a):
    """Continuous column geometry and half-distance across opposing discrete signs."""
    norm = np.linalg.norm(a, axis=0)
    require(min(norm) > 0, 'Nonzero economic effects')
    cosine = (a/norm).T@(a/norm)
    singular = np.linalg.svd(a, compute_uv=False)
    s = np.r_[singular, np.zeros(3-len(singular))]
    rank = int(sum(s > RANK*s[0]))
    distance = np.linalg.norm(SIGNS@a.T, axis=1)
    gap = [float(min(distance[SIGNS[:, j] == 1])) for j in range(3)]
    residual = []
    for i in range(3):
        other = np.delete(a, i, axis=1)
        weight = np.linalg.lstsq(other, a[:, i], rcond=RANK)[0]
        residual.append(float(np.linalg.norm(a[:, i]-other@weight)))
    return dict(cos=float(cosine[0, 1]), sin=float(np.sqrt(max(0., 1.-cosine[0, 1]**2))),
                cos_db=float(cosine[0, 2]), cos_cb=float(cosine[1, 2]), rank=rank,
                largest=float(s[0]), middle=float(s[1]), smallest=float(s[2]),
                r_d=residual[0], r_c=residual[1], r_b=residual[2],
                d_d=gap[0], d_c=gap[1], d_b=gap[2], d=min(gap[:2]))


def panel(ix, z, n, scales):
    keys, H, L = regime(z, n)
    nuisance, implied = inherited(z, n, H, L)
    units = dict(scales, c=implied[7], plan=implied[8])
    for name, add in P['series'].items():
        if set(add)-set(keys):
            continue
        observed = ['spot', 'front', *add]
        use = [keys.index(k) for k in observed]
        cov = nuisance[np.ix_(use, use)]
        for state, noise in product(P['states'], P['noise']):
            a = whiten(observed, H[use], cov, units, noise, state == 'known')
            yield dict(ix=ix, n=n, set=name, state=state, noise=noise, **diagnostics(a))


def report(values, trials):
    # Compare only within one observable set. Avoid ranking missing series as zero.
    grouped = {}
    for r in values:
        label = r['ix'], r['n'], r['state'], r['noise']
        grouped.setdefault(label, {})[r['set']] = r
    counts, primary, compact = {}, [], []
    focus = P['primary']
    for (ix, n, state, noise), rows_here in grouped.items():
        i, kind, family = trials[ix]['case']
        covered = 'downstream' in rows_here
        keys = [k for k in P['singlet'] if k in rows_here]
        designation = 'with_D' if covered else 'no_D'
        label = f'{n}-{designation}-{state}-{noise}'
        batch = counts.setdefault(label, dict(count=0, winner={k: 0 for k in keys}, tie=0))
        batch['count'] += 1
        top = max(rows_here[k]['d'] for k in keys)
        matches = [k for k in keys if abs(rows_here[k]['d']-top) <= 1.e-10]
        if len(matches) == 1:
            batch['winner'][matches[0]] += 1
        else:
            batch['tie'] += 1
        pair = rows_here['pair']['d']
        require(all(row['d']+1.e-9 >= pair for row in rows_here.values()), 'Additional row decreases distance')
        compact.append(dict(ix=ix, n=n, state=state, noise=noise, options=len(keys), baseline=pair,
                            best=','.join(matches), d=top))
        if n == focus['calendar'] and state == focus['state'] and noise == focus['noise']:
            primary.append(dict(ix=ix, case=[i, kind, family], sets={
                name: {k: r[k] for k in ('cos', 'sin', 'rank', 'smallest', 'r_d', 'r_c', 'r_b',
                                          'd_d', 'd_c', 'd_b', 'd')} for name, r in rows_here.items()}))
    return primary, counts, compact


def case(folder, ix, version, vol):
    file = folder/f's{ix:02}.json'
    r = read(file)
    i, key, scheme = tim.CASES[ix]
    require(r['trial'] == [i, key, scheme] and r['ix'] == ix and r['sha256_lf'] == version, 'Timing stamp')
    if not r['ok']:
        return dict(ix=ix, case=r['trial'], ok=False, reason=r['reason']), None
    src = file.with_suffix('.npz')
    require(r['artifact'] == digest(src), 'Timing hash')
    name = tim.sc.CASES[i][-1]
    sd = vol[key if scheme == 'energy' else 'original'][name]
    require(abs(r['sigma']-sd) < 1.e-12 and tuple(tim.P['designs'][key]) == news.kernel(key),
            'Demand calibration')
    with np.load(src, allow_pickle=False) as file:
        z = dict(file)
    require(z['W'].shape[1] == 4 and z['signs'].shape == (16, 4) and
            abs(z['W'][0, 0]*.01-news.kernel(key)[0]*sd) < 1.e-12 and
            np.max(abs(z['W'][[23, 24]])) < 1.e-12, 'Primitive support')
    return dict(ix=ix, case=r['trial'], ok=True, artifact=r['artifact'], nonlinear=r['direct']['meets']), z


def run(study, policies, dest):
    where = private_directory(dest)
    sd = data(study)
    terms = {k: news.scales(k) for k in tim.P['designs']}
    signature = fingerprints(tim.FILES)
    cells, cases = [], []
    for ix in range(len(tim.CASES)):
        entry, z = case(policies, ix, signature, terms)
        cases.append(entry)
        if entry['ok']:
            for n in P['dates']:
                cells.extend(panel(ix, z, n, sd[n]))
    primary, counts, compact = report(cells, cases)
    v = dict(section=386, plan=P, sha256_lf=fingerprints(FILES), cases=cases, rows=len(cells),
             primary=primary, counts=counts, estimated=False, nonlinear_accepted=False)
    return check(finish(where, v, {'comparisons.csv': cells, 'single.csv': compact}))


def check(v):
    check_hashes(v, FILES)
    require(v['plan'] == P and len(v['cases']) == len(tim.CASES) == 56 and
            [r['case'] for r in v['cases']] == [list(x) for x in tim.CASES] and
            not v['estimated'] and not v['nonlinear_accepted'], 'Preset')
    require(len(v['primary']) == sum(r['ok'] for r in v['cases']) and
            all(sum(r['winner'].values())+r['tie'] == r['count'] for r in v['counts'].values()), 'Counts')
    for r in v['primary']:
        pair = r['sets']['pair']
        require(pair['rank'] == 2 and pair['smallest'] == 0. and all(
            0 <= x['d_b'] and 0 <= x['d'] and x['d'] == min(x['d_d'], x['d_c'])
            for x in r['sets'].values()), 'Joint distances')
    return v


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, nargs=3)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not args.local:
        require(not args.publish, 'Private inputs')
        item = check(read(OUT))
    else:
        item = run(*args.local)
        if args.publish:
            write_json(OUT, item)
        elif OUT.exists():
            require(item == read(OUT), 'Second timing batch')
    print('Cases, distances:', len(item['primary']), item['rows'])
