"""#806. How much lithium carbonate use can opening stocks and domestic output cover?"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from . import dispatch_trade_bridge as customs, dispatch_transfer_evidence as source
from .record import ROOT, VERIFY, fingerprints, months, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_external_supply_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*source.FILES, source.PUBLIC, *customs.FILES, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_external_supply.py']))
PPM = 1_000_000


def seal(public):
    return sha256(json.dumps([fingerprints(FILES), public], sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest()


def ppm(x, upper=False):
    """Outward rounding, even when a signed margin is negative."""
    y = Fraction(x)*PPM
    return -(-y.numerator//y.denominator) if upper else y.numerator//y.denominator


def closed(opening, use, output, method):
    """Minimum cumulative external deliveries, with unrestricted nonnegative carry."""
    require(len(use) == len(output) > 0 and opening >= 0 and min(use) > 0 and min(output) >= 0,
            'One positive use and nonnegative output for every consecutive month')
    if method == 'A':
        return [max([0]+[sum(use[:j])-sum(output[:j])-opening for j in range(1, i+1)])
                for i in range(1, len(use)+1)]
    require(method == 'B', 'Prefix or physical inventory replay')
    # Keep all surplus available and import only when the shelf runs out.
    paid, stock, external = 0, opening, []
    for b, q in zip(use, output, strict=True):
        shortage = max(0, b-q-stock)
        stock += q+shortage-b
        paid += shortage
        external.append(paid)
        require(stock >= 0 and stock*shortage == 0, 'Minimum replenishment')
    return external


def ratio(lo, hi, denom):
    require(0 <= lo <= hi and 0 < denom[0] <= denom[1], 'Nonnegative interval ratio')
    return [ppm(Fraction(lo, denom[1])), ppm(Fraction(hi, denom[0]), True)]


def bounds(opening, block, radius, method):
    """Independent outer boxes, in hundredths of tonnes times two (exact integer)."""
    h = int(200*radius)
    require(h == 200*radius and h >= 0 and block, 'Display precision')
    initial = {k:200*opening[k] for k in ('R', 'T')}
    B = [200*row['B'] for row in block]
    Q = [200*row['Q'] for row in block]
    M = [200*row['M'] for row in block]
    # D is the table's total demand. No extra error for B or industrial
    # use here. The trade legs are each included once.
    if method == 'B':
        require(initial['T'] == 200*sum(opening[k] for k in 'RCO'), 'Total at entry')
        require(B == [200*(r['D']-r['I']) for r in block]
                and Q == [200*(r['S']-r['M']+r['X']) for r in block], 'Totals in the same edition')
    n = len(block)
    require(min(*initial.values(), *B, *M, *Q) > h, 'Positive printed intervals')
    paths, summary = {}, {}
    for scope in ('R', 'T'):
        amounts = []
        for sign in (-1, 1):
            use = [b+sign*h for b in B]
            q = [y-sign*h for y in Q]
            amounts.append(closed(initial[scope]-sign*h, use, q, method))
        low, high = amounts
        # The total use denominator includes both the prefix and the tail.
        # Using its opposite endpoint gives a conservative simultaneous box.
        summary[scope] = ratio(low[-1], high[-1], (sum(B)-n*h, sum(B)+n*h))
        paths[scope] = amounts
    relaxed = closed(initial['T']+h, [b-h for b in B], [(y+h)*101//100 for y in Q], method)
    require(all((y+h)*101 % 100 == 0 for y in Q), 'Exact hundredth increment')
    lo, hi = (step[-1] for step in paths['T'])
    summary['plus_one_lower'] = ppm(Fraction(relaxed[-1], sum(B)+n*h))
    summary['imports'] = ratio(lo, hi, (sum(M)-n*h, sum(M)+n*h))
    # At the adverse endpoints can domestic production and gross imports
    # pay all demand plus exports, with no mandated closing reserve?
    use = [200*(r['D']+r['X'])+2*h for r in block]
    output = [200*(r['Q']+r['M'])-2*h for r in block]
    full = closed(initial['T']-h, use, output, method)
    summary['trade_covers_all'] = full[-1] == 0
    paths.update(relaxed=relaxed, full=full)
    return summary, paths


def windows(panel):
    dates = list(panel)
    require(len(dates) >= 2 and dates == months(dates[0], dates[-1]), 'Complete calendar')
    for start in range(1, len(dates)):
        for end in range(start, len(dates)):
            yield dates[start], dates[end], panel[dates[start-1]], [
                panel[d] for d in dates[start:end+1]]


def trade_range(trade, days):
    """#615 publications may refer to the same customs source. Preserve conflicts."""
    total = [0, 0]
    flags = 0
    for d in days:
        row = trade[d]
        flags += int('import' in row.conflicts)
        bands = [v['import'].band for v in (row.main, row.check)]
        total[0] += min(Fraction(b.lower) for b in bands)*200
        total[1] += max(Fraction(b.upper) for b in bands)*200
    return flags, total


def summarize(panel, spec, h, method, trade):
    dates = list(panel)
    cases, traces, counts = {}, {}, [0]*4
    targets = {tuple(v):k for k, v in spec['windows'].items()}
    for first, last, opening, block in windows(panel):
        s, paths = bounds(opening, block, h, method)
        counts[0] += 1
        counts[1] += int(paths['R'][0][-1] > 0)
        counts[2] += int(paths['T'][0][-1] > 0)
        counts[3] += int(s['trade_covers_all'])
        name = targets.get((first, last))
        if name is None:
            continue
        if name == 'main':
            conflicts, denom = trade_range(trade, months(first, last))
            lo, hi = (p[-1] for p in paths['T'])
            s.update(customs=ratio(lo, hi, denom), conflicts=conflicts)
        cases[name], traces[name] = s, paths
    return dict(levels=len(dates), counts=counts, cases=cases), traces


def generous(tables, spec, radius, method):
    """More permissive than any one vintage. No corresponding observed path."""
    dates = months(*spec['windows']['main'])
    h = int(200*radius)
    opening = max(t['2025-04']['T'] for t in tables)*200+h
    need = [min(t[d]['B'] for t in tables if d in t)*200-h for d in dates]
    made = [max(t[d]['Q'] for t in tables if d in t)*200+h for d in dates]
    path = closed(opening, need, made, method)
    # All admissible total-use denominators, not just the minimum-use one.
    total = sum(max(t[d]['B'] for t in tables if d in t)*200+h for d in dates)
    return ppm(Fraction(path[-1], total))


def compute(study):
    spec, parent = read(REG), read(source.REG)
    source.verify(read(source.PUBLIC))
    require(source.compute(study) == read(source.PUBLIC), 'Reproduce the #741 transfer checks')
    tables = source.records(study, parent)
    trade = customs._load(study/'Agent/公开数据补采_20261227')
    require([r['cover'] for r in parent['reports']] == spec['sources'], 'Pinned editions')
    for panel, report in zip(tables, parent['reports'], strict=True):
        require(list(panel) == months(report['first'], report['last']), 'Historical months only')
        for row in panel.values():
            source.identities(row)
    results = []
    for method in ('A', 'B'):
        pub, private = {}, {}
        for h in spec['radii_tonnes']:
            reports, detail = [], []
            for panel in tables:
                report, traces = summarize(panel, spec, h, method, trade)
                reports.append(report)
                detail.append(traces)
            pub[str(h)] = dict(reports=reports, outer=generous(tables, spec, h, method))
            private[str(h)] = detail
        results.append((pub, private))
    require(results[0] == results[1], 'All prefix sums and exact replenishment replays agree')
    public, private = results[0]
    return dict(id=806, results=public, source=seal(public)), private


def verify(data):
    spec = read(REG)
    source.verify(read(source.PUBLIC))
    require(spec['id'] == data['id'] == 806 and set(data) == {'id', 'results', 'source'}
            and spec['radii_tonnes'] == [.5, 2] and set(data['results']) == {'0.5', '2'}
            and data['source'] == seal(data['results']), 'Signed aggregate and input files')
    for item in data['results'].values():
        require(set(item) == {'reports', 'outer'} and 0 < item['outer'] < PPM,
                'Even the permissive envelope excludes closure')
        reports = item['reports']
        require([v['levels'] for v in reports] == [11, 12, 16], 'Three complete historical blocks')
        for idx, v in enumerate(reports):
            n, cases = v['levels'], v['cases']
            total, plant, all_stock, trade = v['counts']
            allowed = [set(), set(spec['windows'])-{'long'}, set(spec['windows'])][idx]
            require(set(cases) == allowed and total == n*(n-1)//2
                    and 0 <= all_stock <= plant <= total and 0 <= trade <= total,
                    'All consecutive intervals with an observed opening')
            for name, c in cases.items():
                keys = {'R', 'T', 'plus_one_lower', 'imports', 'trade_covers_all'}
                require(set(c) == (keys | {'customs', 'conflicts'} if name == 'main' else keys)
                        and type(c['trade_covers_all']) is bool
                        and 0 <= c['plus_one_lower'] <= c['T'][0]
                        and all(0 <= c['T'][i] <= c['R'][i] <= PPM for i in (0, 1)),
                        'Nested scopes and sensitivity')
                for field in ('R', 'T', 'imports', 'customs'):
                    if field in c:
                        require(0 <= c[field][0] <= c[field][1], 'Ordered outer interval')
            if idx:
                main = cases['main']
                require(main['conflicts'] == 1 and main['trade_covers_all']
                        and min(main['imports'][0], main['customs'][0], main['plus_one_lower']) > 0
                        and main['T'][0] >= item['outer'] and cases['autumn']['T'][1] == 0,
                        'Gross import comparison, main result and shorter counterexample')
        require(reports[1]['cases']['skip_may']['T'][0] > 0
                and reports[2]['cases']['skip_may']['T'][1] == 0,
                'Changing starting month exposes dependence on vintage')
    return data['source']


def save_new(path, data):
    if path.exists():
        require(read(path) == data, 'Preserve existing receipt')
    else:
        write_json(path, data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--lab', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(bool(args.study) == bool(args.lab) and (args.study or not args.publish),
            'Paired study and lab, or no-argument portable verification')
    if args.study:
        folder = args.lab.resolve()/'external806'
        require(folder.name == read(REG)['private'] and folder.resolve() == folder
                and args.study.resolve() == args.lab.resolve().parents[1]
                and not folder.is_relative_to(ROOT), 'Private replay directory')
        data, private = compute(args.study)
        verify(data)
        save_new(folder/'prefixes.json', dict(source=data['source'], units_per_tonne=200, paths=private))
        if args.publish:
            save_new(PUBLIC, data)
        require(data == read(PUBLIC), 'Replayed signatures and results')
    print('Full replay' if args.study else 'Portable only', verify(read(PUBLIC)))


if __name__ == '__main__':
    main()
