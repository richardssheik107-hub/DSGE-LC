"""#787. What can the two shared buyer inventory perimeters actually bound?"""
import argparse
from fractions import Fraction as F
from pathlib import Path

from . import dispatch_source_cross as cross
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_buyer_scope_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*cross.FILES, cross.PUBLIC, REG, Path(__file__).resolve()]))
table = cross.b
canonical = cross.c.buyer.canonical
STARTS = ('2025-10', '2026-03')
SCOPES = ('C', 'CO')
WIDTHS = (.5, 2)
RATES = (100, 99)
KEYS = ('磷酸铁锂产量', '三元材料产量', '3系NCM', '5系NCM', '6系NCM', '8系NCM',
        'NCA', '磷酸锰铁锂产量', '钴酸锂产量', '锰酸锂产量', '六氟磷酸锂')
USE = '锂电碳酸锂总耗用量'
TRADE = '中国碳酸锂月度进出口_202501至202611.csv'


def signature():
    spec = read(REG)
    require(spec['id'] == 787 and tuple(spec['windows']) == STARTS and
            tuple(spec['steps_tonnes']) == WIDTHS and tuple(spec['survival_percent']) == RATES and
            tuple(spec['perimeters']) == SCOPES, 'Post hoc sample and boundaries')
    return canonical(fingerprints(FILES))


def minimum(intervals, a):
    """Common middle stock. Nonnegative arrivals can fill an increase at zero exits."""
    require(len(intervals) == 3 and 0 < a <= 1 and all(0 < l <= h for l, h in intervals),
            'Three positive stock intervals and a valid survival rate')
    (start, _), (lo, hi), (_, end) = intervals
    # Slopes change at a*start and end/a. Slopes cannot be positive
    # before the first term vanishes, or negative afterwards.
    mid = min(hi, max(lo, a*start))
    def total(x):
        return max(0, a*start-x) + max(0, a*x-end)
    options = [x for x in (lo, hi, a*start, end/a) if lo <= x <= hi]
    require(total(mid) == min(map(total, options)), 'Shared middle optimum')
    return total(mid), (start, mid, end)


def free_classification(panel, a, h):
    """Intersection for X_i=a**i X_0 with C included and part of O unclassified."""
    require(len(panel) == 3 and 0 < a <= 1 and h >= 0, 'Three-date envelope')
    # Inner box: largest lower endpoint, smallest upper endpoint over rounding.
    lo = max((r['C']+h)/a**i for i, r in enumerate(panel))
    hi = min((r['C']+r['O']-2*h)/a**i for i, r in enumerate(panel))
    return lo, hi


def bounds(panel, scope, rate, radius):
    require(scope in SCOPES and rate in RATES and radius in WIDTHS, 'Registered case')
    a, h = F(rate, 100), F(radius)
    stocks = [sum(r[k] for k in scope) for r in panel]
    intervals = [(x-len(scope)*h, x+len(scope)*h) for x in stocks]
    need, levels = minimum(intervals, a)
    lo, hi = free_classification(panel, a, h)
    require(lo <= hi, 'Common pure-survival path even inside the rounding boxes')
    for i, row in enumerate(panel):
        require(row['C']+h <= lo*a**i <= row['C']+row['O']-2*h, 'All dates in the inner box')
    return dict(exit_t=str(need), levels=list(map(str, levels)), opening_upper=str(intervals[0][1]),
                ppm=int(1_000_000*need//intervals[0][1]), common=list(map(str, (lo, hi))))


def checked_sources(study):
    """Only historical columns of the same page in the two prior editions."""
    from pypdf import PdfReader
    meta = read(table.REG)
    inputs = read(table.prior.REG)
    supplement = study/'Agent/公开数据补采_20261227'
    _, old, new = table.records(study, meta)
    require(all(old[d][key] == new[d][key] for d in old
                for key in ('R', 'C', 'O', 'T', 'Q', 'M', 'X', 'I')), 'Fixed physical history')
    path = supplement/'09_balance/20260223.pdf'
    require(digest(path) == meta['reports'][1]['sha256'], 'Earlier page')
    with path.open('rb') as stream:
        early = PdfReader(stream).pages[4].extract_text()
    late = table.prior.report_pages(study, {'reports': {'F309': inputs['reports']['F309']}})['F309']
    compare = {}
    for key in (*KEYS, USE, '传统工碳需求'):
        a = table.prior.table_row(early, key, 14)
        b = table.prior.table_row(late, key, 19)
        compare[key] = [int(y > x)-int(y < x) for x, y in zip(a[:12], b[:12], strict=True)]
    require(len(old) == 12 and all(compare[USE][i] == table.definite(new[d]['B']-old[d]['B'], 0)
                                  for i, d in enumerate(old)), 'Historical year of use estimates')
    def signed(key, field):
        return mapped(rows(supplement/key, inputs['files'][key]), field)
    trade = signed(TRADE, '月份')
    use = signed('05_use/data.csv', 'date')
    strict = signed('05_use/strict.csv', 'date')
    return new, compare, trade, use, strict


def revisions(change):
    """Listed rows overlap, so compare their revisions separately and never sum."""
    require(set(change) == set(KEYS) | {USE, '传统工碳需求'} and
            all(len(x) == 12 and set(x) <= {-1, 0, 1} for x in change.values()), 'Revision signs')
    same, higher = [], []
    for i in range(12):
        moved = [k for k in KEYS if change[k][i]]
        if change[USE][i] < 0:
            if not moved:
                same.append(i+1)
            if moved == ['磷酸锰铁锂产量'] and change[moved[0]][i] == 1:
                higher.append(i+1)
    return dict(months=12, material_rows=len(KEYS), unchanged_and_use_down=len(same),
                spring_all_unchanged=all(i in same for i in (3, 4, 5)),
                autumn_only_lmfp_up=all(i in higher for i in (10, 11)))


def project(study, folder):
    spec = read(REG)
    for name, file in [('program', 'check.py'), ('result', 'check.json')]:
        require(digest(folder/file) == spec['exploration'][name], 'Signed pre-registration archive')
    trial = read(folder/'check.json')
    panel, change, trade, use, strict = checked_sources(study)
    require(change == trial['comparisons'], 'Same material rows and demand revisions')
    checks, private = {}, {}
    for d in STARTS:
        dates = table.triple(d)
        block = [panel[m] for m in dates]
        previous = trial['coverage'][d]
        require(dates == previous['calendar'] and table.transfers(panel, d, 2.) ==
                previous['stock_changes'] == read(table.PUBLIC)['stock'][d], 'Same stock signs')
        differences, quality = {}, []
        for m in dates[1:]:
            differences[m] = {k: panel[m][k]-float(trade[m][v])
                              for k, v in [('M', '进口吨'), ('X', '出口吨')]}
            quality.append(use[m]['quality'])
            old = previous['checks'][m]
            require(old['trade_vs_supplement'] == differences[m] and old['use_quality'] == quality[-1]
                    and (m in strict) == old['strict_use'] == (quality[-1] == 'strict'),
                    'Signed historical trade legs and use release screen')
        detail = {}
        results, intersections = {}, {}
        for scope in SCOPES:
            results[scope] = {}
            for rate in RATES:
                series = []
                for radius in WIDTHS:
                    item = bounds(block, scope, rate, radius)
                    label = f'{scope}_{rate/100}_{float(radius)}'
                    before = previous['bounds'][label]
                    require(abs(float(F(item['exit_t']))-before['minimum_nonloss_exits_t']) <= 1.e-8
                            and before['unclassified_O_allows_zero_exits_at_survival'],
                            'Original exploration reproduced with rational arithmetic')
                    require(intersections.setdefault((rate, radius), item['common']) == item['common'],
                            'The unknown perimeter is shared by the two fixed-scope checks')
                    detail[label] = item
                    series.append(item['ppm'])
                results[scope][str(rate)] = series
        checks[d] = dict(exit_lower_ppm=results, inner_intersections=len(intersections),
                         use_quality=quality, trade_disagreements=sum(x != 0 for r in differences.values()
                                                                     for x in r.values()),
                         repeated_trade_legs=sum(block[1][k] == block[2][k] for k in ('M', 'X')))
        private[d] = dict(dates=dates, differences=differences, bounds=detail)
    evidence = dict(rows=private, revisions=change)
    core = dict(id=787, source=signature(), private_sha=canonical(evidence), rows=checks,
                revisions=revisions(change))
    return dict(core, fingerprint=canonical(core)), evidence


def verify(body):
    source = read(cross.PUBLIC)
    cross.verify(source)
    table.verify(read(table.PUBLIC))
    selected = tuple(d for d, row in source['rows'].items()
                     if all(set(row[m]) == {'1111'} for m in cross.MODES))
    require(selected == STARTS == tuple(body['rows']) and set(body) ==
            {'id', 'source', 'private_sha', 'rows', 'revisions', 'fingerprint'}
            and body['id'] == 787 and body['source'] == signature()
            and len(body['private_sha']) == 64 and set(body['private_sha']) <= set('0123456789abcdef')
            and canonical({k: v for k, v in body.items() if k != 'fingerprint'}) == body['fingerprint'],
            'Earlier full four-cell failures and signed aggregate')
    for i, (d, row) in enumerate(body['rows'].items()):
        require(set(row) == {'exit_lower_ppm', 'inner_intersections', 'use_quality',
                             'trade_disagreements', 'repeated_trade_legs'}
                and row['inner_intersections'] == len(WIDTHS)*len(RATES)
                and row['use_quality'] == read(table.prior.PUBLIC)['windows'][d]['quality']
                and row['trade_disagreements'] == 4*i and row['repeated_trade_legs'] == 2*i
                and tuple(row['exit_lower_ppm']) == SCOPES, 'Complete historical screen')
        for k, rates in row['exit_lower_ppm'].items():
            require(set(rates) == {'100', '99'} and all(len(r) == 2 for r in rates.values())
                    and all(type(n) is int and n >= 0 for r in rates.values() for n in r)
                    and all(v[0] >= v[1] for v in rates.values())
                    and all(a >= b for a, b in zip(rates['100'], rates['99'], strict=True))
                    and all((n > 0) == (i == 0 or k == 'C') for r in rates.values() for n in r),
                    'Rounding and survival monotonicity')
    require(body['revisions'] == dict(months=12, material_rows=11, unchanged_and_use_down=3,
                                      spring_all_unchanged=True, autumn_only_lmfp_up=True),
            'Same year and comparison of component rows')
    return body['fingerprint']


def run(study, lab, publish):
    folder = lab.resolve()/'buyer_evidence'
    require(folder.is_dir() and folder.resolve() == folder and not folder.is_relative_to(ROOT)
            and study.resolve() == lab.resolve().parents[1], 'Private signed study and lab')
    body, details = project(study.resolve(), folder)
    seal = verify(body)
    path = folder/'verified787.json'
    require(path.resolve() == path, 'Dedicated private result')
    if not path.exists():
        write_json(path, details)
    require(read(path) == details, 'Immutable local evidence')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC, body)
    if PUBLIC.exists():
        require(read(PUBLIC) == body, 'Portable and private aggregates agree')
    print('Checked private evidence', seal)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study', type=Path)
    cli.add_argument('--lab', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(bool(args.study) == bool(args.lab) and (not args.publish or args.lab),
            'Paired archive locations or portable verification')
    if args.study:
        run(**vars(args))
    else:
        print('Portable aggregate only', verify(read(PUBLIC)))
