"""Which operating rate could be compared with the fixed 50a production experiments?"""
import argparse
import csv
import json
import re
import subprocess
from calendar import monthrange
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, linprog, lsq_linear

from . import active_lines as lines, capacity as cap, pq_routes as routes
from .record import (ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     measurement, months, private_directory, read, require, rows, write_json)

OUT = VERIFY / 'lc_evidence_line_observation_20261220.json'
REF = ROOT / 'references/lc_evidence_line_observation_20261220.json'
ARCHIVE = ROOT / 'references/lc_phase1_sources_20261216.csv'
FILES = list(dict.fromkeys([*lines.FILES, lines.OUT, *cap.FILES, routes.OUT, REF, ARCHIVE,
                            Path(__file__).resolve()]))
PLAN = dict(levels=['2023-01', '2025-09'], clock=['2020-01', '2025-09'], first=37, end=69,
            seed=202612205003, paths=16384, kernel='independent signs, fixed 50a local filters',
            output=['aggregate', 'three', 'sc', 'mica', 'salt'], pct_halfwidth=.5,
            test_weights=[5., -4.5, .5], directions=3,
            note='Post hoc descriptor. Rates have no verified denominator. Weighted sum in 34 '
                 'is compared separately. Printed tonnes fixed. No changes to model or data.')
ROUTES = list(cap.ROUTES)
MAP = {'utilization': 'K', 'running': 'K_load'}
STAT = ('P', 'lag', 'Q', 'K', 'U', 'load', 'R', 'K_load')


def source_index():
    ref = read(REF)
    index = {row['key']: row for row in rows(ARCHIVE)}
    sample = ref['sample']
    require(ref['archive'] == ARCHIVE.relative_to(ROOT).as_posix() and
            list(sample['months']) == months('2023-01', '2024-07') and
            sample['sample_firms'] == 39 and sample['covered_capacity_10kt'] == 44 and
            sample['capacity_coverage_pct_est'] == 95, 'Coverage statements')
    for item in sample['months'].values():
        require(index[item['key']]['url'] == item['url'], 'Sample publication')
        for g in ('header', 'row'):
            x = item[g]
            require(x['url'].startswith('https://imgqn.smm.cn/production/admin/news/') and
                    x['url'].split('?')[0].split('/')[-1] == x['file'] and
                    re.fullmatch('[0-9a-f]{64}', x['sha256']), 'Image provenance')
    for key, item in ref['th'].items():
        require(index[key]['url'] == item['url'] and item['pages'] ==
                list(map(int, index[key]['pages'].split(','))), 'Wrong source pages')
    return ref, index


def verify_originals(home, site):
    # Only local, previously saved open source pages. Images were hand-read,
    # so hashes and placement can be checked here, not the visual transcription.
    from bs4 import BeautifulSoup
    ref, index = source_index()
    original = home / '来源原件'
    sample = ref['sample']['months']
    for item in sample.values():
        k = item['key']
        html = original / (k + '.html')
        require(digest(html) == index[k]['sha256'], 'Archived article')
        doc = BeautifulSoup(html.read_bytes(), 'lxml', from_encoding='utf8')
        require(item['title'] in doc.title.get_text(), 'Coverage headline')
        body = str(doc.select_one('.news-detail-main-article') or doc)
        pos = body.rfind('样本介绍')
        for tag in ('header', 'row'):
            im = item[tag]
            require(pos >= 0 and im['url'] in body[pos:] and
                    digest(site / im['file']) == im['sha256'], 'Header or sample row')
    for key, item in ref['metadata'].items():
        html = site / (key + '.html')
        require(digest(html) == item['sha256'], 'Catalogue or notice')
        doc = BeautifulSoup(html.read_bytes(), 'lxml', from_encoding='utf8')
        content = ''.join(doc.get_text(strip=True).split())
        require(item['anchor'] in content, 'Missing public field')
        if key.startswith('coli_'):
            require('暂无介绍' in content and '请登录' in content, 'Access boundary')
    printed = {}
    for key, item in ref['th'].items():
        pdf = original / (key + '.pdf')
        require(digest(pdf) == index[key]['sha256'], 'Report changed')
        pages = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(pdf), '-'],
                                        stderr=subprocess.DEVNULL).decode().split('\f')
        q_page, rate_page = item['pages']
        for page in (q_page, rate_page):
            text = pages[page - 1]
            require(all(term in ''.join(text.split()) for term in item['names'] + ['锂辉石', '锂云母', '盐湖']),
                    'Page credits and routes')
            for line in text.splitlines():
                match = re.search(r'(20\d\d)/(\d{1,2})/(\d{1,2})\s+(.*)$', line)
                if match:
                    year, month, d = map(int, match.groups()[:3])
                    require(d == monthrange(year, month)[1], 'Not the end of a month')
                    printed[key, page, f'{year}-{month:02d}'] = match[4].split()
    count = 0
    for row in measurement(home, '开工率版本.csv'):
        if row['reliable_pair'] != 'True':
            continue
        key, m = row['key'], row['month']
        q_page, rate_page = ref['th'][key]['pages']
        a = list(map(float, printed[key, q_page, m]))
        b = list(map(float, printed[key, rate_page, m]))
        require(len(a) == (6 if q_page == 13 else 7) and len(b) in (4, 5), 'Report columns')
        q = [sum(a[:2]) if q_page == 13 else a[0], *a[-4:]]
        for x, label in zip(q, ['total_t', 'sc_t', 'mica_t', 'salt_t', 'recycle_t'], strict=True):
            close(x, float(row[label]))
        for x, (_, label) in zip([b[0], *b[-3:]], cap.ROUTES.values(), strict=True):
            close(x, float(row[label]))
        count += 1
    return dict(pdf_pairs=count, sample_months=len(sample),
                distinct_rows=len({s['row']['sha256'] for s in sample.values()}),
                catalogues=3, notices=2)


def possible(percent, n):
    # Use integer arithmetic. Exactly half a percentage point is allowed either way.
    r = (percent * n) % 100
    return 2 * min(r, 100 - r) <= n


def count_check(q, u):
    require(np.all(u == np.rint(u)) and np.all((u > 0) & (u < 100)), 'Integer percentages')
    u = u.astype(int)
    candidates = range(1, 101)  # 100 always works
    minimum = [next(n for n in candidates if all(possible(x, n) for x in a)) for a in u]
    local = np.array([[next(n for n in candidates if possible(x, n)) for x in a] for a in u])
    ref = read(REF)['sample']
    limit, n = len(ref['months']), ref['sample_firms']
    conditional = [not possible(x, n) for x in u[0, :limit]]
    require(u[0, 11] == 46, 'SMM Dec 2023 national cross-check')
    # Treat coverage text as rounded annual capacity *only* for this conditional check.
    upper_capacity = (ref['covered_capacity_10kt'] + .5) * 10000 / (
        (ref['capacity_coverage_pct_est'] - .5) / 100)
    annual_lower = 12 * 100 * q[0, :limit] / (u[0, :limit] + .5)
    headroom = (100*q[0] / (u[0]+.5) - (100*q[1:] / (u[1:]-.5)).sum(0)
                - (q[0] - q[1:].sum(0)))
    return dict(december_2023_check=True, min_fixed=minimum, max_monthly_min=local.max(1).tolist(),
                incompatible_count=sum(conditional),
                disjoint_min_above_sample=int((local[1:, :limit].sum(0) > n).sum()),
                conditional_capacity_excess=int((annual_lower > upper_capacity).sum()),
                positive_residual_capacity=int((headroom > 0).sum()),
                positive_remaining_output=int((q[0] > q[1:].sum(0)).sum()))


def sd_box(lo, hi):
    """Sharp range of the sample SD of adjacent changes on a level box."""
    n = len(lo) - 1
    require(n >= 2 and lo.shape == hi.shape and np.all(lo < hi), 'Input box')
    D = np.diff(np.eye(n + 1), axis=0)
    H = D - D.mean(0)
    fit = lsq_linear(H, np.zeros(n), bounds=(lo, hi), method='bvls', tol=1e-13)
    require(fit.success, 'Lower bound not solved')
    length = np.linalg.norm(H @ fit.x)
    if length > 1e-9:
        # Linear lower certificate by projection on the minimizing direction.
        g = (H @ fit.x / length) @ H
        close(length, np.minimum(g*lo, g*hi).sum(), 2e-9)
    return float(length / np.sqrt(n - 1)), sd_upper(lo, hi)


def sd_upper(lo, hi):
    n = len(lo)-1
    # Convex objective attains a maximum at a vertex. For each choice of
    # both endpoints maximize path energy, then subtract the squared drift.
    ends = np.column_stack((lo, hi))
    path = np.full((2, 2), -np.inf)
    np.fill_diagonal(path, 0.)
    for a, b in zip(ends, ends[1:]):
        path = np.max(path[:, :, None] + (b[None, :] - a[:, None])**2, axis=1)
    high = np.max(path - (ends[-1][None, :] - ends[0][:, None])**2/n)
    return float(np.sqrt(high / (n - 1)))


def corr_floor(beta_lo, b_lo, b_hi, r_lo):
    # corr(b,r) = (beta/x - x)/y where beta=cov(q,b)/var(q), x=sd(b)/sd(q),
    # y=sd(r)/sd(q). At beta_lo this numerator is decreasing or concave.
    if min(b_lo, r_lo) <= 1e-10:
        return -1.
    floor = min(beta_lo/x - x for x in (b_lo, b_hi))
    return max(-1., min(0., floor/r_lo))


def halfwidth(level, rate, target):
    """Necessary perturbation in percentage points for sd(implied)/sd(q) to reach target."""
    denom = np.std(np.diff(np.log(level)), ddof=1)
    def gap(h):
        return sd_upper(np.log(level/(rate+h)), np.log(level/(rate-h)))/denom - target
    if gap(0.) >= 0:
        return 0.
    return float(100*brentq(gap, 0., rate.min()*.999))


def compare(p, lag, y, rate, lower, upper):
    q = np.diff(np.log(y))
    r = np.diff(np.log(rate))
    b = q - r
    s = np.std(q, ddof=1)
    l, h = np.log(lower), np.log(upper)
    require(np.all((lower <= rate) & (rate <= upper)), 'Rate out of interval')
    record = dict(n=len(p), sd_q=float(s))
    for name, price in [('now', p), ('lag', lag)]:
        z = (price - price.mean())/(len(price)-1)/s
        den = np.std(price, ddof=1)
        d = z/den
        w = np.r_[-d[0], d[:-1] - d[1:], d[-1]]
        record[name] = dict(q=float(d@q), rate=float(d@r), implied=float(d@b),
                            rate_lo=float(np.minimum(w*l, w*h).sum()),
                            rate_hi=float(np.maximum(w*l, w*h).sum()))
        record[name]['price_over_q'] = float(den/s)
    for key, x, a, c in [('rate', r, l, h), ('implied', b, np.log(y)-h, np.log(y)-l)]:
        low, high = sd_box(a, c)
        record[key] = dict(ratio=float(np.std(x, ddof=1)/s), lo=low/s, hi=high/s,
                           peak_floor=float(np.maximum(0., np.maximum(a[1:]-c[:-1], a[:-1]-c[1:])).max()))
    d = (q-q.mean())/(s**2 * (len(q)-1))
    w = np.r_[-d[0], d[:-1] - d[1:], d[-1]]
    low = float(1-np.maximum(w*l, w*h).sum())
    high = float(1-np.minimum(w*l, w*h).sum())
    bnd = record['implied']
    record['offset'] = dict(beta=float(d@b), beta_lo=low, beta_hi=high,
                            corr=float(np.corrcoef(b, r)[0, 1]),
                            floor=corr_floor(low, bnd['lo'], bnd['hi'], record['rate']['lo']))
    return record


def market(base):
    home = base / '第一阶段_产业依据与方程检验' / '研究复核'
    vintage = cap.vintages(home)
    panel = routes.setup.po.sp.sc.panel(base)
    require([x['month'] for x in panel[2:]] == months(*PLAN['levels']), 'Price window')
    ret = np.diff(np.log([float(x['monthly_spot'])/float(x['cpi']) for x in panel]))
    samples, raw = {}, {}
    for name, data in vintage.items():
        q = np.array([[float(x[k]) for x in data] for k, _ in cap.ROUTES.values()])
        u = np.array([[float(x[k]) for x in data] for _, k in cap.ROUTES.values()])
        dates = [x['month'] for x in data]
        require(dates == [x['month'] for x in panel[-len(data):]], 'Vintage alignment')
        p, lag = ret[1-len(data):], ret[-len(data):-1]
        days = np.array([monthrange(*map(int, date.split('-')))[1] for date in dates])
        for route in PLAN['output']:
            if route == 'three':
                y = q[1:].sum(0)
                def rate(h):
                    return y / (q[1:] / ((u[1:]+h)/100)).sum(0)
            else:
                j = ROUTES.index('all' if route == 'aggregate' else route)
                y = q[j]
                def rate(h):
                    return (u[j] + h)/100
            for clock, amount in [('monthly', y), ('daily', y/days)]:
                if route not in ('aggregate', 'three') and (name, clock) != ('latest', 'monthly'):
                    continue
                tag = '_'.join((name, route, clock))
                samples[tag] = compare(p, lag, amount, rate(0), rate(-.5), rate(.5))
                raw[tag] = (p, lag, amount, rate(0), rate(-.5), rate(.5))
        if name != 'latest':
            continue
        for i, row in enumerate(panel[2:]):
            for j, (a, b) in enumerate(cap.ROUTES.values()):
                close(float(row['paired_t' if not j else a]), q[j, i])
                if j:
                    close(float(row[b]), u[j, i])
        coverage = count_check(q, u)
        book = np.array([float(row['book_t']) for row in panel[2:]])
        components = {k: np.array([float(x[k+'_t']) for x in panel[2:]]) for k in routes.ROUTES}
        rates = {k: u[j]/100 for j, k in enumerate(ROUTES) if j}
        observed, _ = routes.split(p, book, components, rates, np.ones(len(p), bool), 'book_main')
        archive = [r for r in read(routes.OUT)['summary']['summary'] if r['case'] == 'book_main']
        require(observed == archive, 'Chapter 34 not reproduced')
        bridge = {x['part']: x['contribution'] for x in observed}
        d = (p-p.mean())/(len(p)-1)/np.std(p, ddof=1)/np.std(np.diff(np.log(book)), ddof=1)
        bridge['paired'] = float(d @ np.diff(np.log(q[0])))
        bridge['national_rate'] = float(d @ np.diff(np.log(u[0])))
        bridge['national_implied'] = bridge['paired'] - bridge['national_rate']
        bridge['book_gap'] = bridge['all'] - bridge['paired']
        three = raw['latest_three_monthly']
        weights = routes.meanlog(three[2]) / routes.meanlog(book)
        bridge['pooled_three_rate'] = float((d * weights) @ np.diff(np.log(three[3])))
        bridge['within_shift'] = bridge['pooled_three_rate'] - bridge['sum_use']
        bridge['pooled_three_base'] = bridge['sum_base'] - bridge['within_shift']
    return dict(samples=samples, bridge=bridge, count=coverage), raw


def filters(a, start=37, end=69):
    """Each slot is a change in an outcome, by date, innovation date and source."""
    require(a.shape == (69, 21, 4) and np.all(np.isfinite(a)), 'Missing responses')
    require(np.max(np.abs(a[:, [0, 1, 4, 15, 16, 17], 3])) < 1e-12 and
            np.max(np.abs(a[:, 1] - a[:, 15:18].sum(1))) < 1e-10 and
            np.max(np.abs(a[1:, 1] - a[:-1, 4])) < 1e-10, 'Response identity')
    t = np.arange(start, end)[:, None] - np.arange(end)
    def levels(i, k):
        return np.where((k >= 0)[:, :, None], a[np.maximum(k, 0), i, :3], 0.)
    def step(i, k):
        return levels(i, k) - levels(i, k-1)
    q, k, u, load = [step(i, t) for i in (1, 15, 16, 17)]
    return np.stack([step(0, t), step(0, t-1), q, k, u, load, u+load, k+load])


def scaled(x):
    y = (x - x.mean(1, keepdims=True)).reshape(len(x), -1)
    m = y @ y.T/(x.shape[1]-1)
    sigma = np.sqrt(m.diagonal())
    require(np.all(sigma > 0), 'Moment denominator')
    stats = {k: float(sigma[j]/sigma[2]) for j, k in enumerate(STAT)}
    for n, name in enumerate(('now', 'lag')):
        for j, k in enumerate(STAT[2:], 2):
            stats[name+'_'+k] = float(m[n, j]/(sigma[n]*sigma[2]))
    for j, k in enumerate(STAT):
        stats['sd_'+k] = float(sigma[j])
        stats['peak_'+k] = float(np.abs(x[j]).sum((1, 2)).max())
    for label, rate in [('K', 'R'), ('K_load', 'U')]:
        a, b = STAT.index(label), STAT.index(rate)
        stats['beta_'+label] = float(m[2, a]/m[2, 2])
        stats['offset_'+label] = float(m[a, b]/(sigma[a]*sigma[b]))
    return stats


def components(p, lag, q):
    def cross(x, y):
        return (x.T@y + y.T@x)/2
    return np.stack([cross(p, q), cross(lag, q), p.T@p]), q.T@q


def score_parts(r):
    a, b = r['now'], r['lag']
    return np.array([a['q']*a['price_over_q'], b['q']*b['price_over_q'], a['price_over_q']**2])


def ceilings(center):
    # Keep transfer functions fixed. Relax the covariance of the three
    # contemporaneous physical shocks, with no serial correlation.
    p, lag, q = center[:3]
    coeff, B = components(p, lag, q)
    require(np.linalg.eigvalsh(B).min() > 1e-16, 'Degenerate filters')
    a = np.einsum('i,iab->ab', PLAN['test_weights'], coeff)
    out = {}
    for key in MAP.values():
        x = center[STAT.index(key)]
        C = a - x.T@x
        lam, V = eigh(C, B)
        d = V[:, -1]
        close(lam[-1], (d@C@d)/(d@B@d))
        require(np.min(np.linalg.eigvalsh(lam[-1]*B-C))/np.linalg.norm(B) > -1e-9, 'PSD certificate')
        out[key] = float(lam[-1])
        out['diag_'+key] = float((C.diagonal()/B.diagonal()).max())
        out['fixed_'+key] = float(C.trace()/B.trace())
    out['diag_price_max'] = float(np.sqrt((coeff[2].diagonal()/B.diagonal()).max()))
    return out


def price_only(center, target):
    """Sufficient finite directions to exhibit a feasible PSD mix; failure is inconclusive."""
    coeff, B = components(*center[:3])
    lam, v = eigh(B)
    dirs = PLAN['directions']
    rays = np.array([a for a in product(range(-dirs, dirs+1), repeat=3)
                     if a > (0, 0, 0) and np.gcd.reduce(a) == 1])
    z = (rays/np.linalg.norm(rays, axis=1, keepdims=True)) @ (v/np.sqrt(lam)).T
    values = np.einsum('ca,hab,cb->hc', z, coeff, z)
    fit = linprog(np.zeros(len(z)), A_eq=np.vstack([values, np.ones(len(z))]), b_eq=np.r_[target, 1],
                  bounds=(0, None), method='highs')
    if fit.status == 2:
        return None
    require(fit.success, fit.message)
    s = z.T@(z*fit.x[:, None])
    miss = np.einsum('iab,ba->i', coeff, s) / np.trace(B@s) - target
    require(np.max(np.abs(miss)) < 1e-8 and np.linalg.eigvalsh(s).min() >= -1e-8*np.trace(s),
            'Price and quantity moment witness')
    return (s/np.trace(s)).tolist()


def markets_witness(r):
    subtotal = float(score_parts(r) @ PLAN['test_weights'])
    return dict(center=subtotal-r['implied']['ratio']**2,
                conservative=subtotal-r['implied']['hi']**2, price_terms=subtotal)


def history(x, signs, main):
    H = x[[0, 1, 2, 3, 7]].reshape(5*x.shape[1], -1)
    counts = {}
    for block in np.split(signs, len(signs)//1024):
        samples = (block @ H.T).reshape(len(block), 5, x.shape[1])
        G = samples @ samples.transpose(0, 2, 1)
        sd = np.sqrt(G.diagonal(axis1=1, axis2=2))
        require(np.min(sd) > 0, 'Degenerate sample')
        corr = G[:, :2, 2]/(sd[:, :2]*sd[:, 2, None])
        price = sd[:, 0]/sd[:, 2]
        parts = G[:, [0, 1, 0], [2, 2, 0]] @ PLAN['test_weights'] / G[:, 2, 2]
        good = (corr[:, 0] >= main['now']['q']) & (corr[:, 1] >= main['lag']['q'])
        rich = good & (price >= main['now']['price_over_q'])
        below = main['implied']['hi']
        cutoff = markets_witness(main)['conservative']
        flags = dict(both_price=good, both_and_size=rich)
        for j, key in enumerate(MAP.values(), 3):
            small = sd[:, j]/sd[:, 2] <= below
            flags['small_'+key] = small
            flags['joint_'+key] = rich & small
            flags['score_'+key] = parts - G[:, j, j]/G[:, 2, 2] >= cutoff
        for k, b in flags.items():
            counts[k] = counts.get(k, 0) + int(np.count_nonzero(b))
    return counts


def ranges(series):
    return {k: [float(min(x[k] for x in series)), float(max(x[k] for x in series))] for k in series[0]}


def sensitivity(raw, ceilings_by_window, model_info):
    result, cases = {}, []
    for tag, sample in raw.items():
        if '_aggregate_' not in tag and '_three_' not in tag:
            continue
        m = compare(*sample)
        test = markets_witness(m)
        code = 'single' if m['n'] == 23 else 'full'
        model = ceilings_by_window[code]
        for k in MAP.values():
            floor = max(0., test['price_terms']-model[k])
            test[k+'_sd_floor'] = float(np.sqrt(floor))
            test[k+'_gap'] = test['conservative']-model[k]
        result[tag] = test
    # Keep both adjacent observations of each retained change. A single drop
    # removes one growth rate, not a level. Removing a row cannot increase SSE
    # about the new mean. Use that inequality for a conservative rounding band.
    p, l, y, r, lo, hi = raw['latest_aggregate_monthly']
    main = result['latest_aggregate_monthly']
    for k in MAP.values():
        main[k+'_minimum_pp'] = dict(relaxed=halfwidth(y, r, main[k+'_sd_floor']),
                                    fixed=halfwidth(y, r, model_info['full'][k][0]),
                                    positive=halfwidth(y, r, model_info['same_sign'][k][0]))
    n = len(p)
    mass = (n-1)*sd_box(np.log(y/hi), np.log(y/lo))[1]**2
    for j in range(n):
        z = np.delete(np.stack((p, l, np.diff(np.log(y)), np.diff(np.log(y/r)))), j, 1)
        z -= z.mean(1, keepdims=True)
        q = z[2]
        denom = q@q
        score = np.array([z[0]@q, z[1]@q, z[0]@z[0]]) @ PLAN['test_weights']
        center, safe = (score-z[3]@z[3])/denom, (score-mass)/denom
        require(center >= safe-1.e-10, 'Delete-one variance bound')
        row = dict(omitted=j, center=float(center), conservative=float(safe))
        for k in MAP.values():
            row[k] = ceilings_by_window[str(j)][k]
        cases.append(row)
    dropped = {k: {t: sum(c[t] > c[k]+1.e-9 for c in cases)
                   for t in ('center', 'conservative')} for k in MAP.values()}
    return result, dropped, cases


def model(source, main):
    public = lines.validate(read(lines.OUT))
    require(public == read(source/'audit.json'), 'Wrong experiment archive')
    file = source/'ir.csv'
    require(digest(file) == public['local_sha256'][file.name], 'IR changed')
    rng = np.random.default_rng(PLAN['seed'])
    signs = rng.integers(0, 2, size=(PLAN['paths'], 69*3))*2.-1.  # 4th shock loading is zero
    cases, history_table, support, price_examples = [], [], [], []
    bounds = {}
    nested = {}
    with file.open(encoding='utf-8-sig', newline='') as f:
        for j, (row, old) in enumerate(zip(csv.DictReader(f), public['cases'], strict=True)):
            require(int(row['id']) == j and old['supported'], 'Missing or unsupported local case')
            a = np.array(json.loads(row['impulse']))
            prev = scaled(filters(a, 35, 63))
            for key, column in [('Q', 'now'), ('K', 'capacity'), ('U', 'running'), ('load', 'intensity')]:
                close(prev['now_'+key], old[column][0] if key == 'Q' else old[column], 1e-10)
            close(prev['lag_Q'], old['lag'][0], 1e-10)
            x = filters(a, PLAN['first'], PLAN['end'])
            stats = scaled(x)
            h = x - x.mean(1, keepdims=True)
            raw = h.reshape(len(x), -1, 3)
            alpha = ceilings(raw)
            for k in MAP.values():
                vals = [stats['now_Q']*stats['P'], stats['lag_Q']*stats['lag'], stats['P']**2]
                score = np.dot(vals, PLAN['test_weights']) - stats[k]**2
                close(alpha['fixed_'+k], score, 1e-10)
            cases.append(stats)
            support.append(alpha)
            history_table.append(history(h, signs, main))
            example = price_only(raw, score_parts(main))
            if example is not None:
                price_examples.append(dict(id=j, sigma=example))
            c = old['case']
            if not c['lag'] and not c['friction']:
                group = (c['advance'], c['schedule'])
                nested.setdefault(group, []).append((j, a[:, [0, 1, 4, 15, 16, 17]], c['elasticity']))
            for label in ['full', 'single', *map(str, range(32))]:
                if label == 'full':
                    lim = alpha
                else:
                    y = x[:, -23:] if label == 'single' else np.delete(x, int(label), 1)
                    lim = ceilings((y-y.mean(1, keepdims=True)).reshape(len(x), -1, 3))
                bound = bounds.setdefault(label, {})
                for k in MAP.values():
                    bound[k] = max(bound.get(k, -np.inf), lim[k])
    equivalent = []
    for group in nested.values():
        require([v[2] for v in group] == [.25, .5, .75], 'Static coverage')
        mats = []
        for j, a, share in group:
            value = a[:, 1]-a[:, 3]
            require(np.max(np.abs(a[:, 4]-share*value)) < 1.e-9, 'Static line share')
            mats.append(a)
        same = np.stack(mats)[:, :, :4]
        gap = float(np.max(np.ptp(same, axis=0)))
        distinct = float(np.max(np.ptp(np.stack(mats)[:, :, 4], axis=0)))
        require(gap < 1e-9 and distinct > 1.e-6, 'Observational equivalence')
        equivalent.append(dict(ids=[p[0] for p in group], common_gap=gap, running_gap=distinct))
    ids = [i for i, r in enumerate(cases) if r['now_Q'] > 0]
    summary = dict(n=len(cases), positive=ids, full=ranges(cases), same_sign=ranges([cases[i] for i in ids]),
                   history=ranges(history_table), relaxed=ranges(support), nested=equivalent,
                   supported=sum(r['supported'] for r in public['cases']),
                   raw_failed=sum(r['raw']['failed'] for r in public['cases']),
                   price_only=price_examples, ir_sha256=public['local_sha256']['ir.csv'])
    rows_out = [dict(id=i, **{'design_'+k: z for k,z in public['cases'][i]['case'].items()},
                     **cases[i], **{'bound_'+k: z for k,z in support[i].items()}, **history_table[i])
                for i in range(len(cases))]
    return summary, bounds, rows_out


def validate(v):
    check_hashes(v, FILES)
    source_index()
    m = v['market']
    r = v['model']
    require(v['plan'] == PLAN and r['n'] == r['supported'] == 96 and
            v['evidence']['sample_months'] == 19 and v['evidence']['distinct_rows'] == 15 and
            r['ir_sha256'] == read(lines.OUT)['local_sha256']['ir.csv'], 'Scope')
    require(len(m['samples']) == 15 and len(v['comparisons']) == 12 and
            len(r['nested']) == 4 and r['raw_failed'] == 96*16, 'Missing alternatives')
    for g in r['nested']:
        require(len(g['ids']) == 3 and 0 <= g['common_gap'] < 1e-9 and g['running_gap'] > 1e-6,
                'Static branch')
    require(len(set(r['positive'])) == len(r['positive']) and
            all(0 <= j < 96 for j in r['positive']), 'Case indexes')
    for name, s in m['samples'].items():
        require(s['n'] == (23 if name.startswith('single') else 32), 'Sample size')
        for col in ('now', 'lag'):
            x = s[col]
            close(x['q'], x['rate']+x['implied'])
            require(x['rate_lo'] <= x['rate'] <= x['rate_hi'], 'Sign interval')
        for col in ('implied', 'rate'):
            require(s[col]['lo'] <= s[col]['ratio'] <= s[col]['hi'], 'SD interval')
        c = s['offset']
        require(c['floor'] <= c['corr'] and c['beta_lo'] <= c['beta'] <= c['beta_hi'], 'Offset bound')
        close(c['corr'], (c['beta']-s['implied']['ratio']**2) /
              (s['implied']['ratio']*s['rate']['ratio']))
        if name in v['comparisons']:
            y = v['comparisons'][name]
            for key, z in markets_witness(s).items():
                close(y[key], z)
            if not name.startswith('single'):
                for key in MAP.values():
                    close(y[key+'_gap'], y['conservative']-r['relaxed'][key][1])
    for example in r['price_only']:
        a = np.array(example['sigma'])
        close(np.trace(a), 1.)
        require(a.shape == (3,3) and np.linalg.eigvalsh(a).min() > -1e-8, 'PSD example')
    b = m['bridge']
    close(b['all'], b['national_rate']+b['national_implied']+b['book_gap'])
    close(b['all'], b['pooled_three_rate']+b['pooled_three_base']+b['recycle']+b['unallocated'])
    return v


def run(base, source, site, out):
    private_directory(out)
    sig = fingerprints(FILES)
    evidence = verify_originals(base / '第一阶段_产业依据与方程检验' / '研究复核', site)
    m, raw = market(base)
    summary, bounds, details = model(source, m['samples']['latest_aggregate_monthly'])
    tests, dropped, cases = sensitivity(raw, bounds, summary)
    rec = validate(dict(plan=PLAN, sha256_lf=sig, evidence=evidence, market=m, model=summary,
                        comparisons=tests, leave_one=dropped))
    levels = []
    for tag, (p, l, y, rate, a, b) in raw.items():
        dates = months(*PLAN['levels'])[-len(y):]
        for i, month in enumerate(dates):
            levels.append(dict(tag=tag, month=month, y=y[i], rate=rate[i], lo=a[i], hi=b[i],
                               implied=y[i]/rate[i], p=p[i-1] if i else '', lag=l[i-1] if i else ''))
    return finish(out, rec, {'levels.csv': levels, 'designs.csv': details, 'leave_one.csv': cases})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'source', 'site', 'out'):
        cli.add_argument('--'+name, required=True, type=Path)
    cli.add_argument('--publish', action='store_true')
    opts = cli.parse_args()
    result = run(opts.base, opts.source, opts.site, opts.out)
    if opts.publish:
        write_json(OUT, result)
    print(result['market']['count'], len(result['model']['positive']), result['leave_one'])
