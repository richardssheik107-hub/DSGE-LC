"""#741. Within-edition stock conservation and sensitivity to demand revisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from . import dispatch_downstream_evidence as prior
from .record import ROOT, VERIFY, digest, fingerprints, mapped, months, read, require, rows, write_json


REG = ROOT/'references/lc_evidence_dispatch_transfer_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [*prior.FILES, prior.PUBLIC, REG, Path(__file__).resolve()]
STOCK = dict(R='冶炼厂库存', C='正极库存', O='其他', T='SMM总库存')
FLOW = dict(Q='碳酸锂产量总', M='碳酸锂进口量', X='碳酸锂出口量', N='碳酸锂净进口',
            S='碳酸锂总供给量', D='碳酸锂总需求量', B='锂电碳酸锂总耗用量', I='传统工碳需求')
SCOPES = ('R', 'C', 'O', 'CO', 'RC', 'RCO')
CALENDAR = months('2024-09', '2026-04')


def signature():
    return sha256(json.dumps(fingerprints(FILES), sort_keys=True).encode()).hexdigest()


def calendar(header, first, last, forecasts):
    """The first forecast column may still contain printed stocks. Drop it too."""
    header = ''.join(header.split()).split('单位')[-1]
    pattern = r'(?:(\d{4})年)?(\d{1,2})月(E?)'
    items = list(re.finditer(pattern, header))
    labels = months(first, last)
    require(''.join(m[0] for m in items) == header and len(items) == len(labels)+forecasts,
            'Month header and width')
    year = None
    for i, match in enumerate(items):
        y, month, forecast = match.groups()
        year = y or year
        require(year is not None and int(month) in range(1, 13) and bool(forecast) == (i >= len(labels)),
                'Explicit starting year and uninterrupted historical block')
        y0, m0 = map(int, first.split('-'))
        require(int(year)*12+int(month) == y0*12+m0+i, 'Unbroken published calendar')
    return labels


def identities(row):
    require(row['T'] == row['R']+row['C']+row['O'], 'Three stock components without warrants')
    require(row['M']-row['X'] == row['N'] and row['S'] == row['Q']+row['N'], 'Supply and both trade legs')
    require(row['D'] == row['B']+row['I'], 'Both components of estimated demand')


def parse(page, spec):
    header = [s for s in page.splitlines() if '单位' in s and '月' in s]
    require(len(header) == 1 and '国内碳酸锂供需平衡表' in ''.join(page.split()), 'One balance table')
    labels = calendar(header[0], spec['first'], spec['last'], spec['forecasts'])
    result = {d: {} for d in labels}
    for k, label in (STOCK | FLOW).items():
        n = len(labels) + spec['extra_stock' if k in STOCK else 'forecasts']
        values = prior.table_row(page, '其中：其他' if k == 'O' else label, n)
        for d, v in zip(labels, values[:len(labels)], strict=True):
            result[d][k] = v
    for row in result.values():
        identities(row)
    return result


def records(study, spec):
    from pypdf import PdfReader
    folder = study/'Agent/公开数据补采_20261227/09_balance'
    source = read(prior.REG)
    older = mapped(rows(folder/'latest.csv', source['files']['09_balance/latest.csv']), 'date')
    tables = []
    for item in spec['reports'][:2]:
        stamp = item['cover']
        pdf = folder/(stamp.replace('-', '')+'.pdf')
        require(digest(pdf) == item['sha256'], 'Earlier edition fingerprint')
        with pdf.open('rb') as stream:
            book = PdfReader(stream)
            require(stamp.replace('-', '/') in book.pages[0].extract_text(), 'Earlier cover date')
            table = parse(book.pages[item['page']-1].extract_text(), item)
        # latest.csv retains one edition per month. At their overlap only
        # compare the PDF that supplied the row in the archived extraction.
        seen = 0
        for d, values in table.items():
            row = older[d]
            if row['version'] != stamp:
                continue
            require(row['sha256'] == item['sha256'] and row['url'] == item['url']
                    and all(int(row[label]) == values[k] for k, label in (STOCK | FLOW).items() if k != 'S'),
                    'Same edition and levels as the independent text extraction')
            seen += 1
        require(seen == (4 if not tables else 12), 'Full earlier archive coverage')
        tables.append(table)
    item = spec['reports'][2]
    page = prior.report_pages(study, {'reports': {'F309': source['reports']['F309']}})['F309']
    tables.append(parse(page, item))
    return tables


def triple(start):
    i = CALENDAR.index(start)
    require(0 < i < len(CALENDAR)-1, 'Two months and a previous endpoint')
    return CALENDAR[i-1:i+2]


def definite(value, margin):
    """Sign over an outer rounding interval. Touching zero is inconclusive."""
    require(margin >= 0, 'Nonnegative printing error')
    return int(value > margin)-int(value < -margin)


def transfers(panel, start, radius):
    a, b, c = (panel[d] for d in triple(start))
    def change(x, y, scope):
        return definite(sum(y[k]-x[k] for k in scope), 2*len(scope)*radius)
    return {k: [change(i, j, k) for i, j in ((a, b), (b, c), (a, c))] for k in SCOPES}


def balance(panel, start):
    a, b, c = (panel[d] for d in triple(start))
    gap = sum(r['Q']+r['M']-r['X']-r['D'] for r in (b, c))
    return gap, gap-(c['T']-a['T'])


def compare(old, new, start, radius):
    days = triple(start)
    for d in days:
        require(all(old[d][k] == new[d][k] for k in ('R','C','O','T','Q','M','X','N','S','I')),
                'Same reported stocks, production, gross trade and traditional demand')
    x, y = balance(old, start), balance(new, start)
    revision = sum(new[d]['B']-old[d]['B'] for d in days[1:])
    require(x[0]-y[0] == x[1]-y[1] == revision, 'Difference due to battery demand alone')
    # Two months of Q, M, X, D. Opening and closing T enter once each.
    return dict(demand=definite(revision, 4*radius),
                supply_gap=[definite(v[0], 8*radius) for v in (x, y)],
                remainder=[definite(v[1], 10*radius) for v in (x, y)])


def compute(study):
    spec = read(REG)
    earlier, old, new = records(study, spec)
    require(list(old) == months('2025-01','2025-12'), 'Common historical year')
    results = []
    for radius in spec['radius_tonnes']:
        stock = {d: transfers(earlier if d == prior.EVENTS[0] else new, d, radius) for d in spec['windows']}
        contrasts = {d: compare(old, new, d, radius) for d in list(old)[1:-1]}
        require(all(transfers(old,d,radius) == stock[d] for d in spec['pairs']), 'Unchanged stock histories')
        counts = {k: sum(v[k][0]*v[k][1] == -1 for v in contrasts.values()) for k in ('supply_gap','remainder')}
        results.append(dict(id=741, source=signature(), stock=stock, revisions={d: contrasts[d] for d in spec['pairs']},
                            overlap=dict(months=len(old), windows=len(contrasts), flips=counts)))
    require(results[0] == results[1], 'Fourfold display errors retain all reported signs and counts')
    return results[0]


def verify(result):
    spec = read(REG)
    archive, meta = read(prior.PUBLIC), read(prior.REG)
    prior.verify(archive)
    pairs = [d for d, v in archive['windows'].items() if v['quality'] == ['strict','strict']]
    require(spec['windows'] == list(prior.EVENTS) and spec['pairs'] == pairs == ['2025-08','2025-10']
            and spec['radius_tonnes'] == [.5,2] and spec['id'] == result['id'] == 741
            and set(result) == {'id','source','stock','revisions','overlap'} and result['source'] == signature(),
            'Registered vintages and prior windows')
    require([r['cover'] for r in spec['reports']] == ['2025-09-20','2026-02-23','2026-05-23']
            and all(r['page'] == 5 for r in spec['reports'])
            and spec['reports'][0]['sha256'] == meta['older_balance']['sha256']
            and spec['reports'][2]['code'] == 'F309'
            and spec['reports'][2]['sha256'] == meta['reports']['F309']['sha256'], 'Prior inventory sources')
    require(list(result['stock']) == spec['windows'] and list(result['revisions']) == pairs, 'Full selection')
    for d, item in result['stock'].items():
        parent = archive['windows'][d]
        require(set(item) == set(SCOPES) and item['C'] == parent['steps']+[parent['monthly']], 'Same cathode signs')
        for k in SCOPES:
            signs = item[k]
            require(len(signs) == 3 and all(type(x) is int and abs(x) == 1 for x in signs)
                    and (signs[0] != signs[1] or signs[2] == signs[1]), 'Definite stock comparisons')
        for a, b, c in [('R','C','RC'), ('C','O','CO'), ('RC','O','RCO'), ('R','CO','RCO')]:
            require(all(x != y or x == z for x,y,z in zip(item[a],item[b],item[c],strict=True)),
                    'Additive survey directions')
    for i, d in enumerate(pairs):
        item = result['stock'][d]
        require(item['C'] == item['CO'] and item['R'] == item['RC'] == item['RCO'] == [-1]*3,
                'Both boundaries decline in all four months')
        v = result['revisions'][d]
        require(v == dict(demand=-1, supply_gap=[-1,1 if i == 0 else -1], remainder=[-1,1])
                and type(v['demand']) is int and all(type(x) is int for x in v['supply_gap']+v['remainder']),
                'Demand revision and accounting signs only')
    item = result['stock'][prior.EVENTS[0]]
    require(item['C'][2] == item['RC'][2] == 1 and item['CO'][2] == item['RCO'][2] == -1,
            'Earlier window reverses with coverage')
    obj = result['overlap']
    require(set(obj) == {'months','windows','flips'} and obj['months'] == 12 and obj['windows'] == 10
            and set(obj['flips']) == {'supply_gap','remainder'}, 'Common-year diagnostic')
    for k, n in obj['flips'].items():
        count = sum(v[k][0]*v[k][1] == -1 for v in result['revisions'].values())
        require(type(n) is int and count <= n <= 8+count, 'All common-year flips include the two selected windows')
    require(obj['flips'] == dict(supply_gap=5, remainder=7), 'Common-year counts')
    require(result['stock']['2026-03']['RC'][:2] == [1,-1]
            and result['stock']['2026-03']['RCO'][:2] == [-1,1], 'Spring monthly counterexample')
    return result['source']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.study, 'Private recomputation needed for initial publication')
    data = compute(args.study) if args.study else None
    if data:
        verify(data)
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC, data)
    saved = read(PUBLIC)
    require(data is None or data == saved, 'Private and portable results agree')
    print('Reconciled local evidence' if data else 'Portable checks only', verify(saved))
