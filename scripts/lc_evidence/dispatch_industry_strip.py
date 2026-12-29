"""#825. A listed calendar pair vs the current relative tenor, with no estimated parameters.

The calendar is the union of #330's original contract dates. Supplemental
contracts supply prices only. Each mark and session has its own forecast
history. This module never writes an archive or publishes individual prices.
"""
from datetime import date
from itertools import combinations, permutations
from math import fsum, log
from pathlib import Path

from . import live_curve as curve, live_interest, live_interest_data as extra
from .record import ROOT, digest, months, read, require, rows


REG = ROOT/'references/lc_evidence_dispatch_industry_futures_20261229.json'
FILES = list(dict.fromkeys([*curve.FILES, curve.OUT, live_interest.REG,
                            Path(live_interest.__file__).resolve(), Path(extra.__file__).resolve(),
                            REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_strip.py']))
MARKS = ('close', 'settle')
METHODS = ('S', 'A', 'zero', 'expanding')
RANKS = tuple(range(1, 11))
MONTHS = tuple(months('2023-12', '2026-12'))
METRICS = ('mse', 'mae')
EPS = 1.e-10
src = curve.src


def _sources(study, edition):
    """Authenticate the shared raw archive and the separate A/B #361 extracts."""
    require(edition in ('A', 'B') and read(REG)['id'] == 825, 'Registered calendar comparison')
    old = curve.validate(read(curve.OUT))
    dates, _, bars, checked = src.src.market(study/'真实校准_20261225')
    home = study/'实据校核_20261225'
    folder = home/'持仓来源A'
    supplements = read(live_interest.REG)
    require(read(folder/'manifest.json') == supplements and checked == old['known_shared'],
            'Common #330 original overlaps and #377 supplement')
    for c in extra.CODES:
        name = c+'.txt'
        receipt = supplements[name]
        require(receipt['ok'] and receipt['status'] == 200 and receipt['url'] == extra.URLS[name]
                and digest(folder/name) == receipt['sha256']
                and (folder/name).stat().st_size == receipt['nbytes'], 'Additional contract '+c)
        bars[c] = src.src.ev.bars(folder/name, c, receipt['url'])
    require(set(bars) == {src.name(m, 0) for m in months('2024-01','2027-06')}
            and dates == sorted({d for block in bars.values() for d in block if d <= dates[-1]}),
            '42 original codes with unchanged observed dates')
    prior = rows(home/('曲线'+edition)/'strip.csv', old['local_sha256']['strip.csv'])
    panel = {(v['month'], int(v['rank'])): v for v in prior}
    require(len(prior) == len(panel) == 310 and set(panel) ==
            {(m, r) for m in src.MONTH for r in RANKS}, 'Complete matching #361 cohort')
    return dates, bars, panel


def _leg(bars, day, code):
    item = src.quote(bars, day, code)
    active = bool(item['vol'] and item['interest'])
    return dict(item, active=active, missing=item['vol'] == '')


def inputs(study, edition):
    """Read and cross-check dated raw fields only. No forecast or score here."""
    dates, bars, panel = _sources(Path(study), edition)
    cal = {m:[d for d in dates if d[:7] == m][:10] for m in MONTHS}
    support = [sum(all(day in db for day in days) for db in bars.values()) for days in cal.values()]
    require(all(len(d) == 10 for d in cal.values()) and min(support) >= 2 and
            cal[MONTHS[0]][9] == '2023-12-14' and cal[MONTHS[-1]][9] == '2026-12-14',
            'Unchanged ten observed sessions and independent date coverage')
    levels = {}
    for rank in RANKS:
        group = []
        for m in MONTHS:
            day = cal[m][rank-1]
            legs = [_leg(bars, day, src.name(m, k)) for k in (1, 2, 3)]
            if (m, rank) in panel:
                old = panel[m, rank]
                require(old['day'] == day and all(
                    str(leg[k]) == old[k+str(i)]
                    for i, leg in enumerate(legs, 1) if i <= 2 or old['code3']
                    for k in ('code','close','settle','vol','interest','in_range')),
                    'Same #361 session and original leg fields')
            group.append(dict(month=m, day=day, legs=legs))
        levels[str(rank)] = group
    legs = [leg for seq in levels.values() for r in seq for leg in r['legs']]
    marks = [date.fromisoformat(d[9]) for d in cal.values()]
    gaps = [(b-a).days for a,b in zip(marks, marks[1:])]
    coverage = dict(contracts=len(bars), months=len(cal), pairs=len(gaps),
                    first=marks[0].isoformat(), last=marks[-1].isoformat(),
                    days=[min(gaps),max(gaps)], prefix_min=min(support), matched=len(panel),
                    legs=len(legs), active=sum(v['active'] for v in legs),
                    missing=sum(v['missing'] for v in legs),
                    inactive=sum(not v['active'] and not v['missing'] for v in legs),
                    bad_settle=sum(v['active'] and not v['in_range'] for v in legs))
    return levels, coverage


def _spread(legs, mark):
    if not all(v['active'] and (mark == 'close' or v['in_range']) for v in legs):
        return None
    a, b = (v[mark] for v in legs)
    require(min(a,b) > 0., 'Positive observed legs')
    return log(b/a)


def pairs(levels, mark):
    """Construct the forecasts before inspecting next month's availability."""
    require(mark in MARKS and len(levels) >= 2, 'One observed session and mark')
    result, history = [], []
    for x, y in zip(levels, levels[1:]):
        left, right = x['legs'], y['legs']
        codes = [leg['code'] for leg in left]
        require(len(left) == len(right) == 3 and x['day'][:7] == x['month']
                and y['day'][:7] == y['month'] == src.src.shift(x['month'], 1)
                and codes == [src.name(x['month'], k) for k in (1, 2, 3)]
                and [leg['code'] for leg in right[:2]] == codes[1:],
                'Strict natural adjacency and exactly the same two contracts')
        S, A = _spread(left[:2], mark), _spread(left[1:], mark)
        if S is not None:
            history.append(S)
        f = dict(S=S, A=A, zero=0., expanding=fsum(history)/len(history) if history else None)
        target = _spread(right[:2], mark)
        absent = [k for k,v in dict(S=S, A=A, target=target).items() if v is None]
        row = dict(origin=x['month'], target=y['month'], prediction=f, actual=target,
                   history=len(history), omitted=absent)
        if not absent:
            c, u = A-S, target-A
            error = abs((target-S)**2-u*u-(c*c+2*c*u))
            require(error <= EPS and abs(fsum(history)-len(history)*f['expanding']) <= EPS,
                    'Calendar rotation and relative repricing identity')
            row.update(c=c, u=u, identity=error)
        result.append(row)
    return result


def _sign(x):
    return int(x > EPS)-int(x < -EPS)


def _losses(data):
    require(len(data) > 0, 'No fair comparison for this group')
    return {k:[abs(v['prediction'][k]-v['actual']) for v in data] for k in METHODS}


def _mean(a):
    return fsum(a)/len(a)


def _means(values):
    return dict(mse=_mean([v*v for v in values]), mae=_mean(values))


def _compare(data):
    """Loss differences use the same rows, including exact ties."""
    losses = _losses(data)
    estimates = {k:_means(v) for k,v in losses.items()}
    for name in METHODS:
        for key, base in (('direction',None), ('change','S')):
            def signs(v):
                ref = v['prediction'][base] if base else 0.
                return _sign(v['prediction'][name]-ref), _sign(v['actual']-ref)
            directions = [signs(v) for v in data]
            estimates[name][key] = dict(
                same=sum(a*b > 0 for a,b in directions),
                opposite=sum(a*b < 0 for a,b in directions),
                flat=sum(a*b == 0 for a,b in directions))
    wins = {}
    for a,b in combinations(METHODS, 2):
        sides = [_sign(y-x) for x,y in zip(losses[a],losses[b],strict=True)]
        wins[a+'_vs_'+b] = [sides.count(1), sides.count(-1), sides.count(0)]
    shift = _mean([r['c']**2 for r in data])
    cross = _mean([2.*r['c']*r['u'] for r in data])
    diff = estimates['S']['mse']-estimates['A']['mse']
    require(abs(diff-shift-cross) <= EPS, 'Paired squared loss is rotation plus interaction')
    return dict(n=len(data), methods=estimates, wins=wins,
                rotation=shift, interaction=cross, difference=diff,
                identity=max(v['identity'] for v in data))


def score(records):
    usable = [v for v in records if not v['omitted']]
    return dict(_compare(usable), omitted=len(records)-len(usable),
                rejected={k:sum(k in v['omitted'] for v in records) for k in ('S','A','target')})


def _deletions(records, levels):
    """Drop both adjacent errors. Do not retrain forecasts or bridge a gap."""
    usable = [v for v in records if not v['omitted']]
    result = {}
    for m in levels:
        keep = [v for v in usable if m not in (v['origin'],v['target'])]
        result[m] = dict(n=len(keep), methods={k:_means(x) for k,x in _losses(keep).items()})
    return result


def _difference(result, a, b):
    return {k:result['methods'][a][k]-result['methods'][b][k] for k in METRICS}


def _dominance(sessions, deleted):
    """One failed metric, mark, primary level deletion or rank defeats strict dominance."""
    out = {}
    for a,b in permutations(METHODS, 2):
        failures, ranges = {}, {}
        for mark in MARKS:
            by_rank = {r:_difference(row[mark], a,b) for r,row in sessions.items()}
            by_month = {m:_difference(row, a,b) for m,row in deleted[mark].items()}
            failures[mark] = {
                k:dict(sessions=[int(r) for r,z in by_rank.items() if z[k] >= -EPS],
                       deletions=sum(z[k] >= -EPS for z in by_month.values()))
                for k in METRICS}
            ranges[mark] = {k:[min(z[k] for z in by_month.values()),
                               max(z[k] for z in by_month.values())] for k in METRICS}
        lost = any(v['sessions'] or v['deletions'] for f in failures.values() for v in f.values())
        out[a+'_over_'+b] = dict(dominates=not lost, exceptions=failures,
                                  deletion_difference=ranges)
    return out


def evaluate(levels):
    """Private target rows and public counts and loss summaries. Never pool sessions."""
    require(tuple(levels) == tuple(str(r) for r in RANKS)
            and all(tuple(v['month'] for v in group) == MONTHS for group in levels.values()),
            'Exact 37 level months for each of the ten trading clocks')
    detail = {rank:{m:pairs(group,m) for m in MARKS} for rank,group in levels.items()}
    sessions = {rank:{m:score(block[m]) for m in MARKS} for rank,block in detail.items()}
    main = detail['10']
    deleted = {m:_deletions(main[m], MONTHS) for m in MARKS}
    primary = {}
    for m in MARKS:
        checks = list(deleted[m].values())
        primary[m] = dict(
            **sessions['10'][m],
            years={y:score([r for r in main[m] if r['target'][:4] == y])
                   for y in ('2024','2025','2026')},
            deletion=dict(count=len(checks), n=[min(r['n'] for r in checks), max(r['n'] for r in checks)],
                          methods={k:{p:[min(r['methods'][k][p] for r in checks),
                                         max(r['methods'][k][p] for r in checks)]
                                      for p in METRICS} for k in METHODS}))
    return (dict(levels=levels, records=detail, deleted=deleted),
            dict(primary=primary, sessions=sessions, dominance=_dominance(sessions,deleted)))


def compute(study, edition):
    """Return JSON-native (private detail, public summary) to the authorized caller."""
    levels, coverage = inputs(study, edition)
    detail, summary = evaluate(levels)
    return detail, dict(coverage=coverage, **summary)
