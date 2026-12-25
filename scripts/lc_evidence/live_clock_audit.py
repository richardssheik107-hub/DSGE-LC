"""Alternative dates, QR and deletion checks, keeping source values in the authorized folders."""
import argparse
from datetime import date, timedelta
from itertools import combinations
from math import log
from pathlib import Path

import numpy as np

from . import live_split_audit as bars
from .record import (VERIFY, check_hashes, close, fingerprints, finish, intake, private_directory,
                     read, require, rows, write_json)

MAIN = VERIFY/'lc_evidence_live_clock_20261225.json'
GAP = VERIFY/'lc_evidence_live_clock_gap_20261225.json'
OUT = VERIFY/'lc_evidence_live_clock_audit_20261225.json'
FILES = [Path(__file__).resolve(), MAIN, GAP, *bars.FILES]
MONTH = bars.DATES


def label_map(levels, day):
    inside = [k for k in levels if k[:7] == day[:7]]
    pre = [k for k in inside if k < day]
    after = [k for k in inside if k > day]
    return dict(end=max(inside), pre=max(pre, default=''), by=day if day in levels else max(pre, default=''),
                post=min(after, default=''))


def calendar(study):
    from .emp_steel_timing_source import market
    days, _, _, _ = market(study/'真实校准_20261225')
    trading = list(map(date.fromisoformat, days))
    closed = set()
    for a, b in zip(trading, trading[1:]):
        if (b-a).days >= 5:
            closed.update((a+timedelta(days=j)).isoformat() for j in range(1, (b-a).days))
    weekly = intake(study/'第一阶段_产业依据与方程检验/研究复核', 'lc_inventory.csv')
    w = {r['date']: log(float(r['downstream_t'])) for r in weekly}
    missing = {b for a, b in zip(sorted(w), sorted(w)[1:]) if (date.fromisoformat(b)-date.fromisoformat(a)).days > 7}
    return w, closed, missing


def recalc(w, closed, missing, raw, quote, price):
    dates = [label_map(w, z['day']) for z in raw]
    values = bars.reconstruct_links(raw, price, quote)
    output = []
    for i, r in enumerate(values, 1):
        a, b = dates[i-1:i+1]
        old, now = raw[i-1:i+1]
        start, end = a['end'], b['end']
        def diff(x, y, weekly=False):
            if not x or not y or (weekly and y == x):
                return None
            return (w[y]-w[x]) * (7/(date.fromisoformat(y)-date.fromisoformat(x)).days if weekly else 1.)
        def duration(t):
            m = np.datetime64(t, 'M')
            return int(((m+1).astype('datetime64[D]')-m.astype('datetime64[D]')).astype(int))
        lag_b = log(old[quote+'1'])-log(old[price])
        lag_s = log(old[quote+'2'])-log(old[quote+'1'])
        z = dict(rank=r['rank'], quote=quote, spot=price, day=now['day'], month=now['month'], prev=old['month'],
                 b=r['b'], s=r['s'], db=r['b']-lag_b, ds=r['s']-lag_s, lag_b=lag_b, lag_s=lag_s,
                 price=r['p'], prod=r['qg'],
                 daily_q=log(now['q']/duration(now['month']))-log(old['q']/duration(old['month'])),
                 alert=int(min(old['in_range1'], old['in_range2'], r['ok']) == 0),
                 same_day=int(old['day'] in w or now['day'] in w),
                 long_gap=int(any(start < d <= end for d in closed)),
                 missed_week=int(any(start < d <= end for d in missing)))
        z.update({'d_'+k:diff(a[k], b[k]) for k in b})
        z.update(early=diff(start, b['pre']), through=diff(start, b['by']), to_post=diff(start, b['post']),
                 after_pre=diff(b['pre'], end), after_by=diff(b['by'], end), tail=diff(b['post'], end),
                 same=diff(b['pre'], b['by']), cross=diff(b['by'], b['post']),
                 weekly_early=diff(start, b['pre'], True), weekly_after_by=diff(b['by'], end, True),
                 weekly_tail=diff(b['post'], end, True))
        output.append(z)
    return dates, output


def filter_rows(group, key):
    name = key['subset']
    if name == 'omit':
        idx = MONTH.index(key['omitted'])
        return [r for j, r in enumerate(group) if j != idx and j != idx-1]
    if name == 'common':
        return [r for r in group if all(r[k] is not None for k in ['d_pre', 'd_by', 'd_post', 'd_end'])]
    if name == 'all':
        return group
    label = 'alert' if name == 'range' else name
    return [r for r in group if not r[label]]


def projection(group, columns, mode='pq', extra=None):
    controls = dict(pq=['price', 'prod'], pqs=['price', 'prod', 'lag_s'], lag=['lag_s'],
                    daily=['price', 'daily_q'], raw=[])[mode]
    if extra:
        controls.append(extra)
    y = np.array([[r[k] for k in columns] for r in group])
    mat = np.array([[1., *(r[k] for k in controls)] for r in group])
    q, upper = np.linalg.qr(mat)
    require(np.min(abs(np.diag(upper))) > 1.e-10, 'Dependent regressors')
    return y-q@(q.T@y)


def review(group, row):
    item, mode = row['item'], row['mode']
    z = [r for r in filter_rows(group, row) if r[item] is not None]
    require(len(z) == int(row['n']), 'Alternate support')
    active = ['b', 's']
    if mode in ('raw', 'pq'):
        active.extend(['db', 'ds', 'lag_b', 'lag_s'])
    if mode == 'raw':
        active.extend(['prod', 'price'])
    numeric = ['b', 's', 'db', 'ds', 'lag_b', 'lag_s', 'prod', 'price']
    known = {k: '' for key in numeric for k in [key, 'c_'+key]}
    if len(z) >= 8:
        y = projection(z, [item, 'd_end', *active], mode)
        matrix = np.cov(y.T)
        sd = np.sqrt(np.diag(matrix))
        for j, k in enumerate(active, 2):
            if sd[0] > 1.e-12 and sd[j] > 1.e-12:
                known[k] = float(matrix[0, j]/(sd[0]*sd[j]))
            if not item.startswith(('d_', 'weekly_')):
                known['c_'+k] = float(matrix[0, j]/(sd[1]*sd[j]))
    return bars.compare({k: row[k] for k in known}, known)


def all_deletions(group, flag):
    n = sum(r[flag] for r in group)
    facts = {}
    for removed in combinations(range(16), n):
        keep = [r for j, r in enumerate(group) if j not in removed]
        values = projection(keep, ['s', 'd_end', 'early'])
        r = np.corrcoef(values.T)[0]
        key = '_'.join(str(i) for i in removed)
        count = sum(group[j][flag] for j in removed)
        facts[key] = dict(common=count, target=int(count == n), d_end=float(r[1]), early=float(r[2]))
    return facts


def event_decomposition(records, flag, mode):
    mask = np.array([r[flag] for r in records], bool)
    names = ['d_end', 'early', 'after_pre', 'tail', 's', 'b']
    all_data = projection(records, names, mode)
    other = [r for r in records if not r[flag]]
    omitted = np.corrcoef(projection(other, names, mode).T)
    controls = np.corrcoef(projection(records, names, mode, flag).T)
    out = {}
    for i in range(4):
        for j in [4, 5]:
            v = all_data[:, [i, j]]
            denom = np.prod(np.std(v, axis=0, ddof=1))*(len(v)-1)
            total = float(np.corrcoef(v.T)[0, 1])
            event = float(np.cov(v[mask].T)[0, 1]*(sum(mask)-1)/denom)
            rest = float(np.cov(v[~mask].T)[0, 1]*(sum(~mask)-1)/denom)
            out[names[i]+'_'+names[j]] = dict(event=event, other=rest, between=total-event-rest, full=total,
                                              excluded=float(omitted[i, j]), indicator=float(controls[i, j]))
    return out


def run(study, first, second, out):
    dest = private_directory(out)
    original, supplemental = read(MAIN), read(GAP)
    cert = original['local_sha256']
    contract = bars.reconstruct(study)
    w, closed, missing = calendar(study)
    cases, comparisons = {}, []
    for rank, tape in contract.items():
        for price in (['spot', 'wind'] if rank == 10 else ['spot']):
            for quote in ('close', 'settle'):
                cases[rank, price, quote] = recalc(w, closed, missing, tape, quote, price)
    def key(r):
        return int(r['rank']), r['spot'], r['quote']
    labels = rows(first/'labels.csv', cert['labels.csv'])
    for r in labels:
        rank, i = int(r['rank']), MONTH.index(r['month'])
        expected = cases[rank, 'spot', 'close'][0][i]
        bars.compare(r, dict(rank=rank, day=contract[rank][i]['day'], month=MONTH[i], **expected))
    linked = rows(first/'linked.csv', cert['linked.csv'])
    for row in linked:
        values = cases[key(row)][1][MONTH.index(row['month'])-1]
        bars.compare(row, {k: '' if v is None else v for k, v in values.items()})
    specs = rows(first/'specs.csv', cert['specs.csv'])
    for i, r in enumerate(specs):
        checks = review(cases[key(r)][1], r)
        comparisons.append(dict(index=i, checked=checks))
    omissions = {}
    for quote in ('close', 'settle'):
        group = cases[10, 'spot', quote][1]
        for flag in ('long_gap', 'missed_week'):
            omissions[quote, flag] = all_deletions(group, flag)
            for mode in ['raw', 'pq']:
                prior = supplemental['tenth'][quote+'.'+flag+'.'+mode]
                for item, result in event_decomposition(group, flag, mode).items():
                    bars.compare(prior[item], result)
    registry = rows(second/'equal_count.csv', supplemental['local_sha256']['equal_count.csv'])
    for r in registry:
        ref = omissions[r['quote'], r['flag']].pop(r['subset'])
        bars.compare({k: r[k] for k in ref}, ref)
    require(not any(omissions.values()), 'All omissions covered')
    v = dict(sha256_lf=fingerprints(FILES), links=len(linked), labels=len(labels), specifications=len(specs),
             fields=sum(r['checked'] for r in comparisons), equal_count=len(registry), decompositions=64)
    return finish(dest, v, {'row_checks.csv': comparisons})


def verify(v):
    check_hashes(v, FILES)
    require([v[k] for k in ['links', 'labels', 'specifications', 'fields', 'equal_count', 'decompositions']]
            == [352, 170, 6975, 111600, 4760, 64], 'Coverage')
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('study', 'first', 'second', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--public', action='store_true')
    a = p.parse_args()
    r = run(a.study, a.first, a.second, a.out)
    verify(r)
    if a.public:
        write_json(OUT, r)
    else:
        require(read(OUT) == r, 'Recalculation changed')
    print(r['specifications'], r['equal_count'], r['decompositions'])
