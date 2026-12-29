"""#807. Monthly stock endpoints, gross imports, and the implied balancing quantity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from . import dispatch_external_supply as previous
from .record import ROOT, VERIFY, fingerprints, months, read, require

source = previous.source
REG = ROOT/'references/lc_evidence_dispatch_stock_bridge_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*previous.FILES, previous.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_stock_bridge.py']))
MODES = ('total', 'battery', 'printed')


def seal(data):
    return sha256(json.dumps([fingerprints(FILES), data], sort_keys=True).encode()).hexdigest()


def printed(study, spec, table):
    """Read the additional signed row omitted from #741. Never use forecast columns."""
    from pypdf import PdfReader
    if spec.get('code') == 'F309':
        report = read(source.prior.REG)['reports']['F309']
        page = source.prior.report_pages(study, {'reports': {'F309':report}})['F309']
    else:
        pdf = study/'Agent/公开数据补采_20261227/09_balance'/(spec['cover'].replace('-', '')+'.pdf')
        require(source.digest(pdf) == spec['sha256'], 'Earlier balance sheet')
        page = PdfReader(pdf).pages[spec['page']-1].extract_text()
    lines = [line for line in page.splitlines() if '碳酸锂供需差' in line]
    require(len(lines) == 1, 'One signed balance row')
    values = lines[0].split('吨')[-1].replace(',', '').replace('−', '-').split()
    require(len(values) == len(table)+spec['forecasts']
            and all(re.fullmatch(r'[+-]?\d+(?:\.00)?', v) for v in values), 'Signed column count')
    return {d:int(values[i].split('.')[0]) for i, d in enumerate(table)}


def feasible(stock, flow, initial, capacity):
    """Forward intervals for T+W, then recover one consistent path backwards."""
    if min(initial, capacity) < 0:
        return None
    require(len(stock) == len(flow)+1 and flow and all(a <= b for a,b in stock+flow),
            'Ordered bounds and one opening')
    ranges = [(stock[0][0], stock[0][1]+min(initial, capacity))]
    for (a,b),(l,u) in zip(flow, stock[1:], strict=True):
        x, y = ranges[-1]
        left, right = max(l, x+a), min(u+capacity, y+b)
        if left > right:
            return None
        ranges.append((left, right))
    total = [ranges[-1][0]]
    for i in reversed(range(len(flow))):
        a, b = flow[i]
        l, u = ranges[i]
        x = max(l, total[-1]-b)
        require(x <= min(u, total[-1]-a), 'Consistent predecessor')
        total.append(x)
    total.reverse()
    W = [max(0, y-u) for y,(_,u) in zip(total, stock, strict=True)]
    T = [y-w for y,w in zip(total, W, strict=True)]
    require(W[0] <= initial and min(W) >= 0 and max(W) <= capacity
            and all(l <= t <= u for t,(l,u) in zip(T, stock, strict=True))
            and all(a <= total[i+1]-total[i] <= b for i,(a,b) in enumerate(flow)),
            'Common-endpoint witness')
    return dict(W=W, T=T)


def least(upper, ok):
    require(ok(upper), 'Feasible outer bound')
    lower = -1
    while upper-lower > 1:
        mid = (upper+lower)//2
        if ok(mid):
            upper = mid
        else:
            lower = mid
    return upper


def segments(stock, flow):
    """Possible changes W_j-W_i. Retain every shared intermediate endpoint."""
    rows = []
    for i in range(len(flow)):
        lo, hi = stock[i]
        for j in range(i+1, len(stock)):
            a, b = flow[j-1]
            lo, hi = lo+a, hi+b
            rows.append((i, j, lo-stock[j][1], hi-stock[j][0]))
    return rows


def limits(rows, opening):
    """For initial stock only downward prefixes count. Capacity covers both signs."""
    possible = [(0, 0, 0, 0, 0)]
    for i, j, lo, hi in rows:
        if not opening or i == 0:
            possible.append((-hi, -lo, i, j, -1))
        if not opening:
            possible.append((lo, hi, i, j, 1))
    best = max(possible, key=lambda v:v[0])
    gap, _, i, j, sign = best
    bounds = (gap, max(v[1] for v in possible))
    unique = gap > 0 and all(v == best or gap > v[1] for v in possible)
    return bounds, (i, j, sign) if unique else None


def count(rows):
    return [sum(lo > 0 for _,_,lo,_ in rows), sum(hi < 0 for _,_,_,hi in rows),
            sum(lo <= 0 <= hi for _,_,lo,hi in rows)]


def ppm(bounds, denominator):
    """Signed outward bounds relative to a fixed printed total, not an uncertain ratio."""
    lo, hi = bounds
    require(denominator > 0 and lo <= hi, 'Ordered relative range')
    return [lo*1_000_000//denominator, -((-hi)*1_000_000//denominator)]


def evaluate(dates, stock, flow, denominator):
    rows = segments(stock, flow)
    monthly = [v for v in rows if v[1] == v[0]+1]
    prefixes = [v for v in rows if v[0] == 0]
    # An arbitrary center path shifted up by its largest shortfall works
    # within this coarse shelf. Search without using the segment extrema.
    upper = max(u for _,u in stock) + sum(max(abs(a), abs(b)) for a,b in flow)
    initial = least(upper, lambda x: feasible(stock, flow, x, upper))
    capacity = least(upper, lambda x: feasible(stock, flow, x, x))
    proof = feasible(stock, flow, initial, capacity)
    require(proof and proof['W'][0] == initial and max(proof['W']) == capacity,
            'Same trajectory attains both minima')
    item = dict(monthly=count(monthly), prefixes=count(prefixes), net=ppm(prefixes[-1][2:], denominator),
                closed=feasible(stock, flow, 0, 0) is not None,
                free_terminal=all(stock[0][0]+sum(f[0] for f in flow[:i]) >= 0
                                  for i in range(1, len(stock))))
    for name, best in [('initial', initial), ('capacity', capacity)]:
        bounds, binding = limits(rows, name == 'initial')
        require(bounds[0] == best, 'Independent recurrence and segment extrema agree')
        interval = [] if binding is None else [dates[binding[0]], dates[binding[1]], binding[2]]
        item[name] = dict(ppm=ppm(bounds, denominator), binding=interval)
    return item, dict(proof=proof, stock=stock, flow=flow, segments=rows)


def box(values, width):
    return [(2*v-width, 2*v+width) for v in values]


def panel(table, literal, dates, h):
    """All internal physical levels use half-tonnes. One error per primitive number."""
    entries = [table[d] for d in dates]
    block = entries[1:]
    denom = 2*sum(r['D'] for r in block)
    stock = box([r['T'] for r in entries], h)
    balances, private = {}, {}
    for key in MODES:
        if key == 'printed':
            flow = box([literal[d] for d in dates[1:]], h)
        else:
            demand = 'D' if key == 'total' else 'B'
            flow = box([r['Q']+r['M']-r['X']-r[demand] for r in block], 4*h)
        balances[key], private[key] = evaluate(dates, stock, flow, denom)
    omitted = sum(r['I'] for r in block)
    require(all(r['I']*len(block) == omitted for r in block), 'Constant traditional industrial use')
    balances['industrial_ppm'] = ppm((2*omitted, 2*omitted), denom)
    for d, r, (l,u), (a,b) in zip(dates[1:], block, private['total']['flow'],
                                   private['battery']['flow'], strict=True):
        require(a-l == b-u == 2*r['I'] and literal[d] == r['S']-r['D'],
                'Industrial contribution and literal supply balance in the selected window')
    return balances, private


def compute(study):
    spec = read(REG)
    base = read(previous.PUBLIC)
    previous.verify(base)
    require(source.compute(study) == read(source.PUBLIC), 'Original #741 full replay')
    tables = source.records(study, read(source.REG))
    dates = months(*spec['window'])
    reports = read(source.REG)['reports']
    require([r['cover'] for r in reports] == spec['vintages'] and len(dates) == 9,
            'Pinned editions and length')
    result, private = [], {}
    for k, (r, table) in enumerate(zip(reports, tables, strict=True)):
        literal = printed(study, r, table)
        differences = {d:literal[d]-t['S']+t['D'] for d,t in table.items() if literal[d] != t['S']-t['D']}
        require(differences == ({} if k == 0 else {'2025-04':-1}), 'Keep printed discrepancies')
        require(len(set(t['I'] for t in table.values())) == 1, 'Constant industrial series')
        audit = dict(levels=len(table), gap_mismatches=len(differences), checks={})
        private[r['cover']] = dict(mismatches=differences)
        for h in spec['bands_tonnes']:
            width = int(2*h)
            flows = [t['Q']+t['M']-t['X']-t['D'] for t in list(table.values())[1:]]
            stocks = [t['T'] for t in table.values()]
            rec = dict(changes=count([v for v in segments(box(stocks, width), box(flows, 4*width))
                                      if v[1] == v[0]+1]))
            if k:
                rec['window'], raw = panel(table, literal, dates, width)
                private[r['cover']][str(h)] = raw
                require(rec['window']['total']['free_terminal'] ==
                        base['results'][str(h)]['reports'][k]['cases']['main']['trade_covers_all'],
                        'Reproduce #806 unrestricted endpoint')
            audit['checks'][str(h)] = rec
        result.append(audit)
    old, new = tables[1:]
    for d in dates:
        require(all(old[d][f] == new[d][f] for f in 'QMXIRCOT'), 'Only battery use revised')
        if d != dates[0]:
            require(old[d]['B']-new[d]['B'] > 4 and old[d]['D']-new[d]['D'] == old[d]['B']-new[d]['B'],
                    'Every revised estimate fell outside the broadest rounding box')
    return dict(id=807, reports=result, source=seal(result)), private


def verify(data):
    previous.verify(read(previous.PUBLIC))
    spec = read(REG)
    reports = data['reports']
    require(spec['id'] == data['id'] == 807 and spec['bands_tonnes'] == [.5, 2]
            and spec['window'] == ['2025-04', '2025-12'] and set(data) == {'id','source','reports'}
            and data['source'] == seal(reports), 'Public aggregate and source signatures')
    require([v['levels'] for v in reports] == [11, 12, 16]
            and [v['gap_mismatches'] for v in reports] == [0, 1, 1], 'Complete historical editions')
    for k, report in enumerate(reports):
        require(set(report['checks']) == {'0.5', '2'}, 'Both display ranges')
        for row in report['checks'].values():
            require(sum(row['changes']) == report['levels']-1 and row['changes'][2] == 0,
                    'No exact demand backsolve from printed supply and measured T')
            if k == 0:
                require('window' not in row, 'No cross-edition splice')
                continue
            cases = row['window']
            for m in MODES:
                case = cases[m]
                require(not case['closed'] and case['free_terminal'] and
                        sum(case['monthly']) == sum(case['prefixes']) == 8
                        and case['monthly'][2] == case['prefixes'][2] == 0
                        and 0 <= case['initial']['ppm'][0] <= case['capacity']['ppm'][0],
                        'Full monthly failure, free endpoint comparison, ordered minima')
            total, direct, battery = (cases[m] for m in ('total', 'printed', 'battery'))
            require(total['monthly'] == direct['monthly'] and total['prefixes'] == direct['prefixes']
                    and total['net'][0] <= direct['net'][0] <= direct['net'][1] <= total['net'][1]
                    and (total['net'][1] < 0 if k == 1 else total['net'][0] > 0)
                    and total['initial']['ppm'][0] > 0
                    and (battery['initial']['ppm'][0] == 0 if k == 2 else battery['initial']['ppm'][0] > 0),
                    'Demand revision and nonbattery allocation')
            for name in ('initial', 'capacity'):
                require(total[name]['binding'] == direct[name]['binding'] and total[name]['binding'],
                        'Stable binding interval')
        if k == 0:
            continue
        for m in MODES:
            tight, broad = (report['checks'][key]['window'][m] for key in ('0.5', '2'))
            for x,y in [(tight['net'], broad['net'])]+[
                    (tight[key]['ppm'], broad[key]['ppm']) for key in ('initial', 'capacity')]:
                require(y[0] <= x[0] <= x[1] <= y[1], 'Nested precision boxes')
    return data['source']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--lab', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(bool(args.study) == bool(args.lab) and (args.study or not args.publish),
            'Study and lab together, or no-argument verification')
    if args.study:
        folder = args.lab.resolve()/'bridge_supply'
        require(folder.name == read(REG)['folder'] and folder.resolve() == folder
                and args.study.resolve() == args.lab.resolve().parents[1]
                and not folder.is_relative_to(ROOT), 'Private audit folder')
        data, private = compute(args.study)
        verify(data)
        previous.save_new(folder/'witness807.json',
                          json.loads(json.dumps(dict(source=data['source'], units_per_tonne=2, panels=private))))
        if args.publish:
            previous.save_new(PUBLIC, data)
        require(read(PUBLIC) == data, 'Local reconstruction matches public receipt')
    print('Full replay' if args.study else 'Portable only', verify(read(PUBLIC)))


if __name__ == '__main__':
    main()
