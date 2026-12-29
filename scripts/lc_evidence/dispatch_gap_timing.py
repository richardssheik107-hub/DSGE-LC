"""#783. Can alternate quote clocks remove the missing positive error pair?

Only the gap contrast keeps distinct spot endpoints by construction. Each
lower bound relaxes the two coordinates separately, including the use of
different current spot endpoints. It need not describe a simultaneous trade.
"""
from itertools import product
from math import isfinite
from pathlib import Path

from . import dispatch_error_support as support, quote_clock_check as clock
from .record import read, require, rows

FILES = list(dict.fromkeys([*support.FILES, support.PUBLIC, *clock.FILES,
                            clock.DOC, clock.OUT, Path(__file__).resolve()]))
BANDS = {'strict': 0., 'relaxed': .01}
# Current spot in growth, prior spot, current same-contract close, basis spot.
RANKS = {
    'frozen': ((10,), (10,), (10,), (10,)),
    'gap': ((9,), (10,), (9, 10), (11,)),
    'lower': ((9, 10), (9, 10, 11), (9, 10), (10, 11)),
    'aux': ((9, 10), (9, 10), (9, 10), (9, 10)),
}


def _shift(month, k):
    year, n = divmod(support.month(month)-1+k, 12)
    return f'{year:04d}-{n+1:02d}'


def panel(table):
    data = {}
    for r in table:
        if (r['kind'] != 'rank' or r['quote'] != 'close'
                or r['key'] not in ('9', '10', '11')):
            continue
        key = r['month'], int(r['key'])
        require(key not in data, 'Duplicate day rank for same month')
        data[key] = r
    return data


def _quotes(data, m):
    ids = [i for i in (9, 10, 11) if (m, i) in data]
    require(ids[:2] == [9, 10], 'Missing required rank 9 or 10')
    prev = _shift(m, -1)
    contract = 'LC'+_shift(m, 1)[2:].replace('-', '')
    inflation = float(data[m, 10]['inflation'])
    for i in ids:
        c = data[m, i]
        require(c['contract'] == contract and c['current'][:7] == m
                and c['previous'][:7] == prev and c['range_ok'] == 'True',
                'Calendar, next-month contract and quote ranges')
        if i > 9:
            require(all(c[k] > data[m, i-1][k] for k in ('current', 'previous')),
                    'Ordered trading days on both dates')
        if (prev, i) in data:
            last = data[prev, i]
            require(last['current'] == c['previous'] and last['spot'] == c['old_spot'],
                    'Same prior spot level and date across rows, including score gaps')
        require(abs(float(c['inflation'])-inflation) <= 1.e-12,
                'One ex-post CPI change per month')
    series = [{i: float(data[m, i][k]) for i in ids} for k in ('spot', 'old_spot', 'future')]
    require(all(isfinite(x) for leg in series for x in leg.values()), 'Finite log prices')
    return contract, inflation, *series


def bounds(spot, old, future, inflation, mr, mb):
    """Keep CPI and original D means fixed. Never fill rank 11 with rank 10."""
    result = {}
    for name, (now, prior, fut, denom) in RANKS.items():
        if name in ('gap', 'lower') and 11 not in spot:
            result[name] = None
            continue
        u = min(spot[i] for i in now)-max(old[i] for i in prior)-inflation-mr
        v = min(future[i] for i in fut)-max(spot[i] for i in denom)-mb
        # Independent endpoint enumeration on the relaxed product set.
        pairs = [(spot[a]-old[b]-inflation-mr, future[c]-spot[d]-mb)
                 for a, b, c, d in product(now, prior, fut, denom)]
        require((u, v) in pairs and all(u <= x and v <= y for x, y in pairs),
                'Sharp coordinate minima on the relaxed box')
        result[name] = [u, v]
    return result


def month_result(data, m, signed):
    contract, inflation, spot, old, future = _quotes(data, m)
    signs = {(s[0], s[3]) for s in signed['model_signs']}
    require({(-1, -1), (1, -1), (-1, 1)} <= signs <= set(product((-1, 1), repeat=2)),
            'Only the positive pair can be missing in these signed D rows')
    absent = (1, 1) not in signs
    center = signed['center']
    errors = bounds(spot, old, future, inflation, center[0], center[3])
    diff = [abs(val-signed['target_error'][i]) for i, val in zip((0, 3), errors['frozen'])]
    require(all(x <= 1.e-12 for x in diff), 'Rank 10 recovers both original errors')
    miss = {}
    for mode, band in BANDS.items():
        # Strict exceedance only. Do not claim a certificate on a band edge.
        flags = {k: None if v is None else absent and min(v) > band for k, v in errors.items()}
        require(flags['frozen'] == (signed[mode]['rows']['spot+basis'] == 0),
                'Original pair failures reconcile with the address counts')
        miss[mode] = flags
    return dict(contract=contract, no_pp=absent, errors=errors, miss=miss), max(diff)


def summarize(months, max_diff):
    missing = [[m, 11] for m, r in months.items() if r['errors']['gap'] is None]
    public = dict(n=len(months), no_pp=sum(z['no_pp'] for z in months.values()),
                  missing_rank11=len(missing), max_diff=max_diff, same_survivors={})
    private = dict(missing=missing, months=months)
    for mode in BANDS:
        flags = {m: r['miss'][mode] for m, r in months.items()}
        private[mode+'_dates'] = [m for m, r in flags.items() if r['frozen']]
        if mode == 'relaxed':
            private['survive_dates'] = [m for m, r in flags.items() if r['frozen'] and r['lower']]
        public[mode] = {}
        public['same_survivors'][mode] = sum(
            bool(r['frozen'] and r['lower'] and r['aux']) for r in flags.values())
        for name in RANKS:
            joint = [r for r in flags.values() if r[name] is not None]
            public[mode][name] = dict(
                n=len(joint), original=sum(r['frozen'] for r in joint),
                persistent=sum(r['frozen'] and r[name] for r in joint),
                recovered_or_ambiguous=sum(r['frozen'] and not r[name] for r in joint),
                newly_flagged=sum(not r['frozen'] and r[name] for r in joint))
    return public, private


def verify(public):
    """Frozen exploratory replication. Reject stale coverage or added row labels."""
    require(set(public) == {'n', 'no_pp', 'missing_rank11', 'max_diff', 'same_survivors',
                            'strict', 'relaxed'} and public['n'] == 22 and public['no_pp'] == 21
            and public['missing_rank11'] == 1 and 0 <= public['max_diff'] <= 1.e-12
            and public['same_survivors'] == dict(strict=4, relaxed=4),
            'Original sign support, missing quote and paired survivor counts')
    for mode, original in [('strict', 6), ('relaxed', 5)]:
        require(public[mode].keys() == RANKS.keys(), 'All four clock comparisons')
        for name, count in dict(frozen=original, gap=original-1, lower=4, aux=4).items():
            n = 21 if name in ('gap', 'lower') else 22
            require(public[mode][name] == dict(n=n, original=original, persistent=count,
                                               newly_flagged=0, recovered_or_ambiguous=original-count),
                    'Replication on the stated intersection')
    return True


def calculate(study, lab, edition):
    require(edition in ('A', 'B'), 'Select one signed edition')
    agg, prices = read(support.PUBLIC), read(clock.OUT)
    support.verify(agg)
    clock.validate(prices)
    details = read(Path(lab)/'support781'/f'details{edition}.json')
    require(support.canonical(details) == agg['private_sha']
            and tuple(details['rows']) == support.DAYS and support.BAND == BANDS['relaxed'],
            'Signed D error archive, calendar and relaxed band')
    folder = '报价时点D' if edition == 'A' else '报价时点E'
    links = Path(study)/'改期与市场_20261225'/folder/'links.csv'
    data = panel(rows(links, prices['local_sha256']['links.csv']))
    months, diffs = {}, []
    for m, signed in details['rows'].items():
        months[m], diff = month_result(data, m, signed)
        diffs.append(diff)
    public, private = summarize(months, max(diffs))
    require(private['missing'] == [['2026-06', 11]], 'Preserve rank 11 cutoff')
    verify(public)
    return public, private
