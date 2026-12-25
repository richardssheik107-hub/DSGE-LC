"""Same-month weekly downstream inventory clocks. Dates are labels, not public release timestamps."""
import argparse
import calendar
from datetime import date
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from . import live_split as split, live_split_audit as archive
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, intake,
                     months, private_directory, read, require, write_json)

PLAN = ROOT/'references/lc_evidence_live_clock_plan_20261225.json'
require(digest(PLAN, True) == 'fa98ef3e3b5752f9b4a5d6e805d0f35ff12460609f5306a25166b99462403a05',
        'Changed chronology protocol')
RULE = read(PLAN)
OUT = VERIFY/'lc_evidence_live_clock_20261225.json'
FILES = list(dict.fromkeys([PLAN, Path(__file__).resolve(), *split.FILES, *archive.FILES, archive.OUT]))
DATES = months(*RULE['levels'])
CLOCKS = ['pre', 'by', 'post', 'end']
CHANGES = ['d_'+k for k in CLOCKS]
SEGMENTS = ['early', 'through', 'to_post', 'after_pre', 'after_by', 'tail', 'same', 'cross']
SCALED = ['weekly_early', 'weekly_after_by', 'weekly_tail']
SIGNALS = ['b', 's', 'db', 'ds', 'lag_b', 'lag_s']
EXTRA = ['prod', 'price']
FOCUS = CHANGES + ['early', 'after_pre', 'through', 'after_by', 'cross', 'tail']


def gap(a, b):
    return (date.fromisoformat(b)-date.fromisoformat(a)).days


def stamp(weekly, day):
    dates = sorted(k for k in weekly if k[:7] == day[:7])
    require(dates, 'Unobserved calendar month')
    return dict(pre=max((d for d in dates if d < day), default=''),
                by=max((d for d in dates if d <= day), default=''),
                post=min((d for d in dates if d > day), default=''), end=dates[-1])


def load(study):
    import json
    home = study/'第一阶段_产业依据与方程检验/研究复核'
    raw = intake(home, 'lc_inventory.csv')
    weekly = {z['date']: float(z['downstream_t']) for z in raw}
    require(len(weekly) == len(raw) == 118 and min(weekly.values()) > 0, 'Weekly labels')
    lookup = {r['name']: r['sha256'] for r in read(archive.PRIOR)['files']}
    new = read(archive.EXTRA)['sources']
    daily = set()
    for t in months('2024-01', '2026-12'):
        k = 'sina'+t[2:].replace('-', '')
        if t <= '2026-09':
            path = home/'补采_期货'/('sina_lc'+k[4:]+'.txt')
            wanted = lookup[path.name]
        else:
            path = study/'真实校准_20261225/后段核对来源A'/(k+'.txt')
            wanted = new[k]['sha256']
        require(digest(path) == wanted, 'Calendar source')
        raw_text = path.read_text(encoding='utf8')
        bars = json.JSONDecoder().raw_decode(raw_text[raw_text.index('[{'):])[0]
        daily.update(z['d'] for z in bars)
    quotes = split.load(study)
    for rank, group in quotes.items():
        for x in group:
            require(sorted(d for d in daily if d[:7] == x['month'])[rank-1] == x['day'], 'Calendar')
    return weekly, sorted(daily), quotes


def month_length(t):
    return calendar.monthrange(*map(int, t.split('-')))[1]


def panel(weekly, days, tape, spot, quote):
    dated = []
    for z in tape:
        labs = stamp(weekly, z['day'])
        require(labs['end'] == z['label'] and weekly[labs['end']] == z['D'], 'Last label')
        dated.append(dict(rank=z['rank'], month=z['month'], day=z['day'], **labs))
    values = split.links(tape, spot, quote)
    pairs = []
    for i, v in enumerate(values, 1):
        a, b = dated[i-1], dated[i]
        before = tape[i-1]
        f = before[quote+'1']
        prev_b, prev_s = log(f/before[spot]), log(before[quote+'2']/f)

        def movement(x, y, scaled=False):
            if not x or not y:
                return None
            delta = gap(x, y)
            require(delta >= 0, 'Reversed dates')
            if scaled:
                return log(weekly[y]/weekly[x])*7/delta if delta else None
            return log(weekly[y]/weekly[x])

        seq = sorted(k for k in weekly if a['end'] <= k <= b['end'])
        holes = any(gap(x, y) > 7 for x, y in zip(seq, seq[1:]))
        # A gap intersects the stock interval if at least one absent day lies in (prior, end].
        closure = any(gap(x, y) >= 5 and x < b['end'] and gap(a['end'], y) >= 2
                      for x, y in zip(days, days[1:]))
        qty_day = v['qg'] - log(month_length(b['month'])/month_length(a['month']))
        intervals = dict(early=(a['end'], b['pre']), through=(a['end'], b['by']),
                         to_post=(a['end'], b['post']), after_pre=(b['pre'], b['end']),
                         after_by=(b['by'], b['end']), tail=(b['post'], b['end']),
                         same=(b['pre'], b['by']), cross=(b['by'], b['post']))
        row = dict(month=b['month'], prev=a['month'], rank=v['rank'], spot=spot, quote=quote,
                   day=b['day'], b=v['b'], s=v['s'], db=v['b']-prev_b, ds=v['s']-prev_s,
                   lag_b=prev_b, lag_s=prev_s, price=v['p'], prod=v['qg'], daily_q=qty_day,
                   same_day=int(a['by'] == a['day'] or b['by'] == b['day']),
                   alert=int(not (v['ok'] and before['in_range1'] and before['in_range2'])),
                   long_gap=int(closure), missed_week=int(holes))
        row.update({'d_'+k: movement(a[k], b[k]) for k in CLOCKS})
        row.update({k: movement(*pair) for k, pair in intervals.items()})
        row.update({k: movement(*intervals[k[7:]], scaled=True) for k in SCALED})
        close(row['d_end'], v['D'], 1.e-12)
        for k, j in [('early', 'after_pre'), ('through', 'after_by'), ('to_post', 'tail')]:
            if row[k] is not None and row[j] is not None:
                close(row[k]+row[j], v['D'], 1.e-12)
        if all(row[k] is not None for k in ('early', 'same', 'cross', 'tail')):
            close(sum(row[k] for k in ('early', 'same', 'cross', 'tail')), v['D'], 1.e-12)
        pairs.append(row)
    return dated, pairs


def estimate(data, item, mode):
    z = [r for r in data if r[item] is not None]
    n = len(z)
    keys = SIGNALS if mode in ('pq', 'raw') else ['b', 's']
    keys = keys+EXTRA if mode == 'raw' else keys
    base = dict(n=n, r={}, c={})
    if n < 8:
        return base
    items = [item, 'd_end', *keys]
    X = [np.ones(n)]
    controls = dict(raw=[], pq=['price', 'prod'], lag=['lag_s'], pqs=['price', 'prod', 'lag_s'],
                    daily=['price', 'daily_q'])[mode]
    X.extend([[r[k] for r in z] for k in controls])
    X = np.column_stack(X)
    y = np.array([[r[k] for k in items] for r in z])
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        return base
    residual = y-X@beta
    denom = np.linalg.norm(residual, axis=0)
    for j, key in enumerate(keys, 2):
        cov = float(residual[:, 0] @ residual[:, j])
        if min(denom[0], denom[j]) > 1.e-12:
            base['r'][key] = float(cov/(denom[0]*denom[j]))
        if item in SEGMENTS and min(denom[1], denom[j]) > 1.e-12:
            base['c'][key] = float(cov/(denom[1]*denom[j]))
    return base


def compare(data, mode):
    rows_in = {k: estimate(data, k, mode) for k in CHANGES+SEGMENTS+SCALED}
    whole = rows_in['d_end']
    for keys in [('early', 'after_pre'), ('through', 'after_by'), ('to_post', 'tail'),
                 ('early', 'same', 'cross', 'tail')]:
        if all(rows_in[k]['n'] == whole['n'] for k in keys):
            for name, value in whole['r'].items():
                close(sum(rows_in[k]['c'][name] for k in keys), value, 1.e-10)
    return rows_in


def variations(data):
    yield 'all', '', data
    yield 'common', '', [r for r in data if all(r[c] is not None for c in CHANGES)]
    if any(r['alert'] for r in data) and data[0]['quote'] == 'settle':
        yield 'range', '', [r for r in data if not r['alert']]
    if data[0]['rank'] == 10:
        for key in ('long_gap', 'missed_week', 'same_day'):
            yield key, '', [r for r in data if not r[key]]
    for month in DATES:
        yield 'omit', month, [r for r in data if month not in (r['month'], r['prev'])]


def specs(rank, price, family):
    if family == 'all':
        return ['raw', 'pq', 'lag', 'pqs', 'daily'] if rank == 10 else ['raw', 'pq']
    return ['pq']


def flatten(key, info, obs):
    return dict(**key, item=info, n=obs['n'],
                **{name: obs['r'].get(name, '') for name in SIGNALS+EXTRA},
                **{'c_'+name: obs['c'].get(name, '') for name in SIGNALS+EXTRA})


def summarize(variants, fields):
    out = {}
    for item, signal in fields:
        values = [r[item] for r in variants if signal in r[item]['r']]
        x = [r['r'][signal] for r in values]
        if not values:
            continue
        out[item+'_'+signal] = dict(n=len(x), negative=sum(y < 0. for y in x), low=min(x), high=max(x),
                                    support=[min(r['n'] for r in values), max(r['n'] for r in values)])
    return out


def run(study, out):
    private = private_directory(out)
    weekly, days, group = load(study)
    local, tied, dates = [], [], []
    signals, primary, stress, clock, ranks = [], {}, {}, {}, {}
    all_cases = {}
    for rank, quote in product(RULE['ranks'], RULE['quotes']):
        for source in (['spot', 'wind'] if rank == 10 else ['spot']):
            labels, links = panel(weekly, days, group[rank], source, quote)
            if quote == 'close' and source == 'spot':
                dates.extend(labels)
                clock[rank] = dict(same=sum(r['day'] == r['by'] for r in labels),
                                   counts={k: sum(r[k] is not None for r in links) for k in CHANGES},
                                   overlaps=sum(all(r[c] is not None for c in CHANGES) for r in links))
                if rank == 10:
                    clock[rank]['deltas'] = {k: [min(gap(r['day'], r[k]) for r in labels),
                                                 max(gap(r['day'], r[k]) for r in labels)] for k in CLOCKS}
                    clock[rank]['flags'] = {k: sum(r[k] for r in links)
                                            for k in ['same_day', 'long_gap', 'missed_week']}
            tied.extend(links)
            for family, deleted, data in variations(links):
                for mode in specs(rank, source, family):
                    tag = dict(rank=rank, quote=quote, spot=source, subset=family, omitted=deleted,
                               mode=mode)
                    obs = compare(data, mode)
                    local.extend(flatten(tag, k, v) for k, v in obs.items())
                    signals.append(tag)
                    case = f'{rank}.{source}.{quote}.{mode}.{family}'
                    all_cases[case, deleted] = obs
                    if rank == 10 and source == 'spot' and family == 'all' and quote == 'close':
                        primary[mode] = obs
                    if rank == 10 and family != 'omit' and mode == 'pq':
                        stress[case] = {k: [v['n'], v['r'].get('b'), v['r'].get('s'), v['c'].get('s')]
                                        for k, v in obs.items() if k in FOCUS}
                    if family == 'common' and source == 'spot':
                        ranks[case] = {k: [v['n'], v['r'].get('b'), v['r'].get('s')]
                                       for k, v in obs.items() if k in FOCUS}
                    if family == 'range':
                        ranks[case] = {k: [v['n'], v['r'].get('b'), v['r'].get('s')]
                                       for k, v in obs.items() if k in FOCUS}
    details = {}
    for rank_group, subset in [('complete_ranks', 'all'), ('complete_leave', 'omit'), ('tenth_leave', 'omit')]:
        used = [all_cases[f'{r}.spot.{q}.pq.{subset}', m] for r in RULE['ranks']
                if clock[r]['overlaps'] == 16 and (rank_group != 'tenth_leave' or r == 10)
                for q in RULE['quotes'] for m in (DATES if subset == 'omit' else [''])]
        details[rank_group] = dict(cases=len(used),
            earlier_larger=sum(abs(v['early']['c']['s']) > abs(v['after_pre']['c']['s']) for v in used),
            earlier_negative=sum(v['early']['c']['s'] < 0 for v in used),
            results=summarize(used, list(product(FOCUS, ['b', 's']))))
    z = read(split.OUT)
    for source in split.RULE['spots']:
        for quote in RULE['quotes']:
            old = z['main'][f'10.{source}.{quote}.real.full']
            result = all_cases[f'10.{source}.{quote}.pq.all', '']['d_end']['r']
            for signal in ['b', 's']:
                close(result[signal], old['D_'+signal], 1.e-11)
    report = dict(sha256_lf=fingerprints(FILES), counts=[len(dates), len(tied), len(signals), len(local)],
                  labels={str(k): v for k, v in clock.items()}, main=primary, stability=details,
                  stress_order=['n', 'b', 's', 'contribution_s'], tenth=stress, rank_common=ranks)
    return finish(private, report, {'labels.csv': dates, 'linked.csv': tied, 'specs.csv': local})


def verify(r):
    check_hashes(r, FILES)
    require(r['counts'][:2] == [170, 352] and r['counts'][2]*15 == r['counts'][3], 'Input coverage')
    require(len(r['labels']) == 10 and r['labels']['10']['overlaps'] == 16 and
            r['labels']['1']['overlaps'] == 0 and r['labels']['10']['same'] == 2, 'Calendar')
    for mode, result in r['main'].items():
        require(result['d_end']['n'] == 16 and len(result) == 15 and
                mode in ('raw', 'pq', 'pqs', 'daily', 'lag'), 'Clock fields')
        for target in ['s', 'b']:
            value = result['d_end']['r'][target]
            for parts in [('early', 'after_pre'), ('early', 'same', 'cross', 'tail')]:
                close(value, sum(result[k]['c'][target] for k in parts), 1.e-10)
    for name, n in {'complete_ranks': 10, 'complete_leave': 170, 'tenth_leave': 34}.items():
        v = r['stability'][name]
        require(v['cases'] == n and 0 <= v['earlier_larger'] <= n and 0 <= v['earlier_negative'] <= n,
                'Counterexample grid')
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--public', action='store_true')
    args = p.parse_args()
    report = run(args.study, args.out)
    verify(report)
    if args.public:
        write_json(OUT, report)
    else:
        require(report == read(OUT), 'Clock certificate differs')
    print(report['counts'])
