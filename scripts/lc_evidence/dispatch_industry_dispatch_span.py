"""#856. Three consecutive dispatch decisions under one report and one stock print."""
import argparse
from calendar import monthrange
from itertools import product
from pathlib import Path
import re
import subprocess

import numpy as np

from . import dispatch_industry_sequence as seq, dispatch_industry_routing as routing
from .record import ROOT, VERIFY, digest, read, require, fingerprints, months

ex, basis = routing.ex, seq.basis
rings = ex.gate.rings
REG = ROOT/'references/lc_evidence_dispatch_industry_dispatch_span_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*seq.FILES, seq.PUBLIC, *routing.FILES, routing.PUBLIC, REG,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_dispatch_span.py']))
TRADE = {'full': (True, True), 'no_x': (True, False),
         'no_m': (False, True), 'closed': (False, False)}
STRICT = tuple(months('2025-08', '2026-02'))
EDGES = {'2025-07': 'missing_prior_crosscheck', '2026-04': 'stock_print_break'}
ORIGINS = {**dict.fromkeys(STRICT, 'strict'), **EDGES}


def signature():
    require(read(REG)['id'] == 856, 'Frozen coverage definition')
    return basis.canonical(fingerprints(FILES))


def table(text, header, columns):
    """One row per closed calendar month in the original PDF table."""
    require(header in ''.join(text.split()), 'Original monthly headers')
    result = {}
    for y, m, d, values in re.findall(r'(?<!\d)(20\d{2})/(\d{1,2})/(\d{1,2})[ \t]+(.*)$', text, re.M):
        y, m, d = int(y), int(m), int(d)
        key = f'{y:04d}-{m:02d}'
        cells = values.split()
        require(len(cells) == columns and d == monthrange(y, m)[1] and key < '2026-08'
                and key not in result, 'Closed months with unique rows')
        result[key] = cells
    return result


def report(lab, stock):
    """Read only the August issue, without the independent #615 trade series."""
    folder = lab/'跨界物量审查'/'产量'
    receipt = folder/'签收.json'
    require(digest(receipt) == read(ex.REG)['source_files'][receipt.name], 'Original issue receipt')
    pdf = (lab.parent.parent/read(receipt)['anchor']['pdf_path']).resolve()
    require(pdf.is_relative_to(lab.parent.parent) and digest(pdf) == read(ex.PUBLIC)['source']['anchor'],
            'Original production and trade PDF')
    pages = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(pdf), '-'])
    pages = pages.decode('utf8').split('\f')
    p4 = table(pages[3], '供应需求进口量出口量库存变化累计平衡样本库存样本变化', 8)
    p13 = table(pages[12], '总产量同比环比锂辉石锂云母盐湖回收', 7)
    p15 = table(pages[14], '总计阿根廷智利', 3)
    require(sorted(p4) == list(months('2025-07', '2026-07')) and
            sorted(p13) == sorted(p15) == list(months('2024-03', '2026-07')), 'Complete page coverage')
    panel = {}
    for day, row in p13.items():
        primary, combined = sum(map(int, row[3:6])), int(row[0])
        item = panel[day] = dict(primary=(primary-1.5, primary+1.5), all=(combined-.5, combined+.5))
        if day < '2025-06':
            continue
        require(primary+int(row[6]) == combined, 'Four routes counted once')
        if day in p4:
            total, _, imp, exp, _, _, printed, _ = map(int, p4[day])
            require(total == combined and imp == int(p15[day][0]) and imp > exp > 0
                    and printed == stock[day]['subtotal_t'], 'Production, trade and inventory cross-checks')
            item.update(imports=imp+.5, exports=exp+.5)
    return panel


def classify(dates, panel, stock):
    require(len(dates) == 4 and list(months(dates[0], dates[-1])) == list(dates), 'Four adjacent endpoints')
    missing = [t for t in dates if t not in panel or 'imports' not in panel[t] or 'exports' not in panel[t]]
    shared = set.intersection(*[{p['sha256'] for p in stock[t]['prints']} for t in dates])
    if not missing:
        return 'strict' if shared else 'stock_print_break'
    if missing == [dates[0]] and dates[0] in panel and shared:
        return 'missing_prior_crosscheck'
    return 'no_flow_coverage'


def inputs(lab, ed):
    require(ed in ('A', 'B'), 'Signed edition')
    home = lab/'行业检验_20261229'
    folder = lab/'夜间_20261229'/'发货识别'
    fixed = read(REG)['sources']
    files = {'private_plan': folder/'登记.json', 'independent_script': folder/'independent.py',
             'inventory_print': lab/'长期补采_20261229/库存分版/原件/citic0621.pdf',
             'independent_summary': folder/f'check{ed}.json',
             'independent_positions': folder/f'positions{ed}.npz'}
    require({k: digest(p) for k, p in files.items()} == fixed, 'Independent evidence and source PDF')

    def signed(name, ref, field='private'):
        file = home/f'{name}{ed}.json'
        require(digest(file) == read(ref)[field], 'Signed '+name)
        return read(file)

    series = signed('history', rings.PUBLIC[0])['series']
    stock = series['early_aug2023']
    require(all(stock[d] == series['late_aug2023'][d] for d in stock if d >= '2024-07'),
            'Original inventory vintages agree here')
    panel = report(lab, stock)
    levels = signed('sequence_levels', seq.PUBLIC, 'levels')['levels']
    rows = signed('sequence', seq.PUBLIC)['rows']
    prior = signed('routing', routing.PUBLIC)
    dates = list(stock)
    windows = {}
    for day, n in seq.calendar().items():
        if n != 3:
            continue
        j = dates.index(day)
        span = dates[j-1:j+3]
        require(rows[day+'_3']['n'] == 4096, 'Dynamic #850 path count')
        group = classify(span, panel, stock)
        require(group == ORIGINS.get(day, 'no_flow_coverage'), 'Prior calendar split')
        if group in ('strict', 'missing_prior_crosscheck'):
            require(all(fixed['inventory_print'] in {p['sha256'] for p in stock[t]['prints']}
                        for t in span), 'Common inventory edition')
        windows[day] = dict(dates=span, group=group)
    require(len(windows) == 17 and set(ORIGINS) <= set(windows), 'Every dynamic origin')
    return folder, windows, panel, stock, levels, prior, files['independent_positions']


def fixed_test(levels, qlo, qhi, M, X, use, left, right):
    """Fixed f=d needs C-r*Cprev=i and Q+r*Rprev-R-lambda*use=x."""
    rl, rh, cl, ch = levels
    zlo, zhi = cl[1:]-ch[:-1], ch[1:]-.99*cl[:-1]
    if np.any((zhi < -routing.EPS) | (zlo > M+routing.EPS)):
        return 'buyer'
    lower = (qlo+.99*rl[:-1]-rh[1:]-X)/use
    upper = (qhi+rh[:-1]-rl[1:])/use
    gap = np.maximum(left, lower.max(1))-np.minimum(right, upper.min(1))
    require((gap > routing.EPS).all(), 'Fixed dispatch unresolved: joint location check needed')
    return 'seller_or_total'


def evaluate(data, bounds, q, M, X):
    """Test all four trade caps. Full participation means permitted, never compulsory."""
    low, high = np.asarray([v['total'] for v in bounds], float).T
    levels = np.asarray([[*v['refinery'], *v['downstream']] for v in bounds], float).T
    qlo, qhi = q[1:].T
    left, right = q[0, 0]/data['q'][:, 0], q[0, 1]/data['q'][:, 0]
    picked, flex = data['picked'][:, 1:], data['flex'][:, 1:]
    use = picked+flex
    require((picked > 0).all() and (flex >= 0).all() and (left > 0).all(), 'Fixed pickup and positive scale')
    answer, summary = {}, {}
    for name, (receive, sell) in TRADE.items():
        m, x = receive*M, sell*X
        ok, proof = ex.feasible(use, low, high, qlo-x, qhi+m, left, right)
        error = proof['error']
        if name == 'full':
            summary['fixed_exclusion'] = fixed_test(
                levels, qlo, qhi, m, x, use, np.array(proof['min_scale']), np.array(proof['max_scale']))
        if ok.any():
            lam = np.asarray(proof['witness_lambda'])
            witness = routing.locate(np.asarray(proof['witness_total']), levels, lam, qlo, qhi,
                                     m, x, picked[ok], flex[ok])
            proof['locations'] = witness
            error = max(error, witness['error'])
        answer[name] = proof
        summary[name] = dict(paths=int(ok.sum()), roots=int(ok.reshape(8, -1).any(1).sum()), error=error)
    return answer, summary

def batch(lab, ed):
    folder, windows, panel, stock, levels, prior, reference = inputs(lab, ed)
    details, summary = {}, {}
    with np.load(reference, allow_pickle=False) as baseline:
        for day in sorted(ORIGINS):
            dates = windows[day]['dates']
            data = {k: np.asarray(v, float) for k, v in levels[day].items()}
            seq.source._check_path(data, {k: v[::64, :2] for k, v in data.items()})
            M, X = np.asarray([[panel[t]['imports'], panel[t]['exports']] for t in dates[1:]]).T
            for width, line in product(rings.WIDTHS, ex.LINE):
                key = f'{day}_{width}_{line}'
                boxes = [rings.bounds(stock[t], width) for t in dates]
                q = np.asarray([panel[t][line] for t in dates])
                proof, counts = evaluate(data, boxes, q, M, X)
                for name, record in proof.items():
                    mask = baseline[key+'_'+name+'_support']
                    require(mask.shape == (4096,) and mask.dtype == bool and
                            record['indices'] == np.flatnonzero(mask).tolist(), 'Independent address equality')
                if day in ex.EVENTS:
                    require(proof['full']['indices'] == prior[key+'_report']['aggregate']['indices'],
                            'Preserve #848 original report addresses')
                details[key], summary[key] = proof, counts
    path = folder/f'span{ed}.json'
    basis.seal(path, dict(windows=windows, cases=details))
    return dict(private=digest(path), cases=summary)


def compute(lab):
    code = signature()
    a, b = [batch(lab, ed) for ed in 'AB']
    require(a == b and code == signature(), 'Both full replays agree')
    return dict(id=856, code=code, **a)


def verify(body):
    seq.verify(read(seq.PUBLIC))
    routing.verify(read(routing.PUBLIC))
    require(set(body) == {'id', 'code', 'private', 'cases'} and body['id'] == 856 and
            body['code'] == signature() and len(bytes.fromhex(body['private'])) == 32, 'Signed study')
    cases = body['cases']
    keys = {f'{d}_{w}_{line}' for d, w, line in product(ORIGINS, rings.WIDTHS, ex.LINE)}
    require(set(cases) == keys, 'All strict and boundary cases, separately')
    old = read(routing.PUBLIC)['results']
    for key, row in cases.items():
        require(set(row) == set(TRADE) | {'fixed_exclusion'} and
                row['fixed_exclusion'] in ('buyer', 'seller_or_total'), 'Fixed flow ruled out')
        for name in TRADE:
            item = row[name]
            n, roots = item['paths'], item['roots']
            require(set(item) == {'paths', 'roots', 'error'} and type(n) is type(roots) is int and
                    0 <= roots <= 8 and roots <= n <= roots*512 and 0 <= item['error'] <= routing.EPS,
                    'Paths per origin and witness checks')
        for col in ('paths', 'roots'):
            for middle in ('no_m', 'no_x'):
                require(row['closed'][col] <= row[middle][col] <= row['full'][col], 'Nested trade sets')
        if key+'_report' in old:
            require(row['full']['paths'] == old[key+'_report']['adjustable'], 'Original reports')
    return dict(strict=len(STRICT), boundary=len(EDGES), cases=len(cases),
                strict_hits={line: sum(cases[f'{d}_printed_{line}']['full']['paths'] > 0 for d in STRICT)
                             for line in ex.LINE})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=lambda path: Path(path).resolve())
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish, 'Publishing needs full private inputs')
    result = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        basis.seal(PUBLIC, result)
