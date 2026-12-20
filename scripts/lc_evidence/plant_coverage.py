"""Cross-survey inventory, title boundaries and publication-clock checks."""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
import re
from urllib.parse import urljoin

import numpy as np

from . import survey_rounding as volumes
from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints,
                     finish, intake, mapped, months, private_directory, read,
                     require, write_json)

REF = ROOT/'references/lc_evidence_plant_coverage_20261220.json'
OUT = VERIFY/REF.name
GRID = VERIFY/'lc_evidence_reserved_grid_20261220.json'
EARLIER = ROOT/'references/lc_evidence_inventory_title_20261220.json'
BOOK = ROOT/'references/trade_inventory_bridge_20261210.json'
FILES = [REF, EARLIER, BOOK, doc('intake'), GRID, volumes.REF, Path(volumes.__file__),
         Path(__file__)]
SPAN = volumes.WINDOW
LATER = '2025-02'
THRESHOLD = '2025-07-14'
A = .99
STOCK = ('smelter_t', 'downstream_t', 'other_t')
DAYS = ('up_days', 'down_days', 'other_days')
PIXELS = (1, 3, 6, 8)


def limits():
    case = next(c for c in read(GRID)['cases'] if c['id'] == 26)
    d, g = case['design'], case['support']
    require(d['processing'] == .5 and d['advance'] == .25 and case['raw_failed'] == 16,
            'Reference case')
    return dict(free=g['upper']['free']/g['lower']['q'], processing=d['processing'],
                advance=d['advance'], survival=A, direct_fail=case['raw_failed'])


def bars(image):
    """Only the relative lengths of contiguous solid red columns. No OCR or digitized levels."""
    mask = (image[:, :, 0] > 135) & (image[:, :, 1] < 65) & (image[:, :, 2] < 65)
    length = mask.sum(axis=0)
    active = np.flatnonzero(length >= 18)
    require(len(active) > 0, 'Missing columns')
    pieces = np.split(active, np.flatnonzero(np.diff(active) > 1)+1)
    return [int(np.median(length[g])) for g in pieces]


def incompatible(y, height, pad):
    """Pairwise intersections suffice for a common chart scale on the line."""
    require(len(y) == len(height) and min(y) > .5 and min(height) > pad >= 0, 'Bar data')
    bounds = [((v-.5)/(h+pad), (v+.5)/(h-pad)) for v, h in zip(y, height, strict=True)]
    return [(j, k) for j, k in combinations(range(len(y)), 2)
            if max(bounds[j][0], bounds[k][0]) > min(bounds[j][1], bounds[k][1])]


def diagnostic_cover(text, charts, pad, detail):
    """Smallest set of month labels touching all incompatible pairs, not data removal."""
    edges = set()
    bad = 0
    for issue, series in charts.items():
        keys = list(series)
        pairs = incompatible([text[k] for k in keys], list(series.values()), pad)
        bad += bool(pairs)
        for j, k in pairs:
            edges.add((keys[j], keys[k]))
            detail.append(dict(edition=issue, pad=pad, left=keys[j], right=keys[k]))
    for count in range(len(text)+1):
        hits = [list(s) for s in combinations(text, count)
                if all(j in s or k in s for j, k in edges)]
        if hits:
            return dict(pad=pad, charts=bad, distinct_pairs=len(edges), smallest=hits)


def publications(folder):
    from bs4 import BeautifulSoup
    from PIL import Image

    ref = read(REF)

    def page(root, row):
        f = root/row['file']
        require(digest(f) == row['sha256'] and f.stat().st_size == row['bytes'], 'Source '+f.name)
        html = BeautifulSoup(f.read_bytes(), 'html.parser')
        if 'seen_label' in row:
            require(row['seen_label'] in html.get_text(' ', strip=True)
                    and row['title'] == html.title.get_text(strip=True), 'Page identity')
        return html

    older = read(EARLIER)['sources']
    for key in ref['also_checked']:
        r = older[key]
        s = page(folder/'订单与货权_20261220/库存分层/原件', r)
        full = re.sub(r'\s+', '', s.get_text())
        require(all(re.sub(r'\s+', '', k) in full for k in r['locators']['html']), 'SMM versions')
    root = folder/'排产时点_20261220/库存口径/原件'
    for r in ref['method'].values():
        article = page(root, r)
        paragraphs = ''.join(x.get_text(strip=True) for x in article.select('p, li'))
        require(all(k in paragraphs for k in r['anchors']), r['file'])
    text, charts = {}, {}
    for month, r in ref['monthly'].items():
        year, num = map(int, month.split('-'))
        content = page(root, r).select_one('#article-content')
        pattern = f"{year}年{num}月，中国{r['label']}碳酸锂月度库存量为"+r'(\d+)吨'
        values = re.findall(pattern, content.get_text('', strip=True))
        require(len(values) == 1 and r['seen_label'][:7] > month, 'Stock date and amount')
        text[month] = int(values[0])
        c = r['chart']
        file = root/c['file']
        require(c['url'] == urljoin(r['url'], content.select_one('img')['src'])
                and file.stat().st_size == c['bytes'] and digest(file) == c['sha256'], 'Chart')
        dates = months(c['first_month'], month)
        with Image.open(file) as img:
            heights = bars(np.asarray(img.convert('RGB')))
        all_months = dict(zip(dates, heights, strict=True))
        charts[month] = {k: all_months[k] for k in text}
    require(list(text) == SPAN, 'Archive coverage')
    return text, charts


def from_book(base, path):
    import openpyxl
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    stock, days, q = [mapped(intake(home, name+'.csv'), 'date')
                      for name in ['lc_inventory', 'inventory_days', 'weekly_production']]
    ctx = mapped(intake(home, 'monthly_context.csv'), 'month')
    require(digest(path) == read(BOOK)['source_workbook_sha256'], 'Weekly book')
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book['SMM碳酸锂周度产量库存&天数']
        cells = list(sheet.iter_rows(max_col=41, values_only=True))
        require(cells[0][36:40] == ('日期', '分环节库存天数：上游(天)',
                                    '分环节库存天数：下游(天)', '分环节库存天数：其他(天)')
                and cells[0][1:4] == ('下游碳酸锂库存(吨)', '冶炼厂碳酸锂库存(吨)', '其他碳酸锂库存(吨)'),
                'Original labels')
        for data, j, cols in [(stock, 0, dict(zip(STOCK, (2, 1, 3)))),
                              (days, 36, dict(zip(DAYS, (37, 38, 39)))), (q, 17, {'total_t': 21})]:
            for stamp, item in data.items():
                row = cells[int(item['source_row'])-1]
                require(row[j].date().isoformat() == stamp, 'Block dates')
                for name, k in cols.items():
                    close(row[k], float(item[name]))
    finally:
        book.close()
    return stock, days, q, ctx


def common(tonnes, days, pad=.05):
    """A positive common conversion factor, not necessarily a monthly volume."""
    require(0 < pad < min(days) and min(tonnes) > .5, 'Positive measurements')
    lo, hi = zip(*[((v-.5)/(d+pad), (v+.5)/(d-pad))
                   for v, d in zip(tonnes, days, strict=True)])
    return max(lo) <= min(hi)


def timing(stock, days, q, ctx, detail):
    def fit(n, y, h, s, d):
        require(y > h, 'Positive production or implied dispatch')
        return n*(s-.5)/(y+h) <= d+.05 and n*(s+.5)/(y-h) >= d-.05

    def vals(t, keys):
        return [float(t[k]) for k in keys]

    for t, r in days.items():
        v = vals(r, DAYS)
        choices = [k for k, x in stock.items() if common(vals(x, STOCK), v)]
        rec = dict(date=t, possible='|'.join(choices), same=t in choices,
                   month=None, week=None, dispatch=None)
        if t in stock:
            m = t[:7]
            s = float(stock[t]['smelter_t'])
            n = monthrange(*map(int, m.split('-')))[1]
            rec['month'] = fit(n, float(ctx[m]['lc_output_t']), .5, s, v[0])
            if t in q:
                value = float(q[t]['total_t'])
                rec['week'] = fit(7, value, .5, s, v[0])
                prev = (date.fromisoformat(t)-timedelta(days=7)).isoformat()
                if prev in q and prev in stock:
                    out = value+float(stock[prev]['smelter_t'])-s
                    rec['dispatch'] = fit(7, out, 1.5, s, v[0])
        detail.append(rec)
    recent = [r for r in detail if r['date'] >= THRESHOLD]
    widened = [sum(common(vals(stock[x['date']], STOCK), vals(days[x['date']], DAYS), pad)
                   for x in recent) for pad in (.1, .25, .5)]
    return dict(raw_counts=[len(stock), len(days), len(q)], all_matches=sum(r['same'] for r in detail),
                same_day_pads=[.1, .25, .5], same_day_hits=widened,
                all_tests={k: [sum(r[k] is not None for r in detail), sum(bool(r[k]) for r in detail)]
                           for k in ['month', 'week', 'dispatch']},
                after=[dict(date=r['date'], eligible=r['possible'].split('|') if r['possible'] else [])
                       for r in recent])

def align(articles, monthly, stock, ctx):
    panel = []
    for r in monthly:
        m = r['month']
        dates = [t for t in stock if t.startswith(m)]
        last, smm = max(dates), ctx[m]
        require(last == smm['inventory_on'] and smm['smelter_t'] == stock[last]['smelter_t'],
                'Survey dates and monthly selection')
        levels = [float(stock[t]['smelter_t']) for t in dates]
        q, y = float(r['actual_t']), articles[m]
        half = float(r['actual_half_t'])
        v = float(smm['lc_output_t'])
        panel.append(dict(month=m, announced_change=r['sample_changed'] == 'True', text=y,
                          volume=q, half=half, reported=r['reported'], book_volume=v,
                          book_date=last, book=float(smm['smelter_t']), low=min(levels),
                          high=max(levels), n=len(dates), m_low=(y-.5)/(q+half),
                          m_high=(y+.5)/(q-half), s_low=(min(levels)-.5)/(v+.5),
                          s_high=(max(levels)+.5)/(v-.5)))
    require([r['month'] for r in panel] == SPAN, 'No missing data or interpolation')
    return panel


def cross(panel, ceiling, title):
    """M = k*((1-title)*S + title*I), normalized by each source's production.

    S may be anywhere in the monthly envelope of available weekly readings.
    Title here is the assumed share of pre-built stock excluded from M only.
    """
    require(0 <= title < 1 and 0 <= ceiling < min(x['s_low'] for x in panel), 'Title range')
    lo = max((r['m_low']/((1-title)*r['s_high']+title*ceiling), r['month']) for r in panel)
    hi = min((r['m_high']/((1-title)*r['s_low']), r['month']) for r in panel)
    return dict(omitted=title, lower=lo[0], lower_date=lo[1], upper=hi[0], upper_date=hi[1],
                smallest_symmetric_relative_error=max(0., (lo[0]-hi[0])/(lo[0]+hi[0])))


def flows(q0, q, y0, y, cap, a, e, r):
    """Relax the order law and delivery plan. Only nonnegative uncommitted outflow is required.

    y = I + r*E. If 0<r<=1, raising I up to min(y, cap*q) is favorable for
    both adjacent inequalities. Low observed stock and high output are favorable.
    """
    require(min(q0, q, y0, y) > 0 and 0 < e <= 1 and 0 < a <= 1 and 0 < r <= 1
            and 0 <= cap < 1, 'Positive levels and admissible ratios')
    i0, i = min(y0, cap*q0), min(y, cap*q)
    u0, u = y0-i0, y-i
    available = q+a*i0-i
    needed = (u+a*(1-e)*u0/e)/r
    slack = available-needed
    # Equivalent physical accounting at the favorable corner.
    shipments = q+a*(i0+u0/r)-(i+u/r)
    close(slack, shipments-a*u0/(e*r), 1e-6)
    required = None if shipments <= 0 else a*u0/(r*shipments)
    return dict(slack=slack, balance_flow=shipments, required_advance=required,
                required_inclusion=(u+a*(1-e)*u0/e)/available)


def needed_free(q0, q, y0, y, a, e, r):
    """Least common free-stock allowance for this pair, independent of other pairs."""
    def works(h):
        return flows(q0, q, y0, y, h, a, e, r)['slack'] >= 0
    if works(0.):
        return 0.
    lo, hi = 0., max(y0/q0, y/q)
    require(hi < 1 and works(hi), 'This sample requires a feasible all-free endpoint')
    for _ in range(52):
        mid = (lo+hi)/2
        if works(mid):
            hi = mid
        else:
            lo = mid
    require(works(hi) and not works(lo), 'Free-stock boundary')
    return hi


def chain(panel, source, relaxed, r, detail):
    def levels(x):
        if source == 'Mysteel':
            if relaxed:
                return x['volume']+x['half'], x['text']-.5
            return x['volume'], x['text']
        if relaxed:
            return x['book_volume']+.5, x['low']-.5
        return x['book_volume'], x['book']

    cfg = limits()
    pairs = []
    for prev, row in zip(panel[:-1], panel[1:], strict=True):
        require(months(prev['month'], row['month']) == [prev['month'], row['month']], 'Missing month')
        q0, y0 = levels(prev)
        q, y = levels(row)
        item = flows(q0, q, y0, y, cfg['free'], A, cfg['advance'], r)
        require(item['required_advance'] is not None, 'Nonpositive implied outflow in this sample')
        floor = needed_free(q0, q, y0, y, A, cfg['advance'], r)
        if r == 1:
            close(floor, max(0., ((1-cfg['advance'])*y0+cfg['advance']*(y-q)/A)/q0))
        pairs.append(dict(month=row['month'], source=source, relaxed=relaxed, inclusion=r,
                          free_floor=floor,
                          **item, after=prev['month'] >= LATER,
                          changed=prev['announced_change'] or row['announced_change']))
    detail.extend(pairs)

    def group(samples):
        top = max(samples, key=lambda x: x['required_advance'])
        low = min(samples, key=lambda x: x['required_advance'])
        return dict(n=len(samples), fails=sum(z['slack'] < 0 for z in samples),
                    minimum=low['required_advance'], peak=top['required_advance'],
                    free_floor=max(z['free_floor'] for z in samples),
                    peak_date=top['month'], impossible_count=sum(z['required_advance'] > 1 for z in samples))

    return dict(source=source, relaxed=relaxed, inclusion=r, all=group(pairs),
                later=group([z for z in pairs if z['after']]),
                no_expansion_endpoints=group([z for z in pairs if not z['changed']]))


def validate(v):
    check_hashes(v, FILES)
    ref = read(REF)
    require(v['scenario'] == limits() and list(ref['monthly']) == SPAN
            and all(r['label'] == ('厂家' if m < LATER else '冶炼厂家') for m, r in ref['monthly'].items())
            and len(ref['method']) == 6, 'Versions')
    tc = v['clock']
    require(tc['raw_counts'] == [118, 109, 111] and 0 <= tc['all_matches'] <= tc['all_tests']['month'][0]
            and all(0 <= k <= n for n, k in tc['all_tests'].values()), 'Weekly count')
    require(len(tc['after']) == 11 and all(r['date'] >= THRESHOLD for r in tc['after']), 'Later releases')
    require(tc['same_day_hits'] == sorted(tc['same_day_hits']) and
            len(tc['same_day_hits']) == len(tc['same_day_pads']) == 3, 'Rounding sensitivity')
    require([x['pad'] for x in v['charts']] == list(PIXELS), 'Chart precision')
    for a, b in zip(v['charts'], v['charts'][1:]):
        require(a['distinct_pairs'] >= b['distinct_pairs'] and a['charts'] >= b['charts']
                and len(a['smallest'][0]) >= len(b['smallest'][0]), 'Nested scale conflicts')
    require(len(v['flows']) == 8 and 0 <= v['below_all_weeks'] <= len(SPAN), 'Stock pairing')
    for key, obj in v['conversion'].items():
        require(key in {'all', 'later', 'chart_sensitivity', 'no_expansion'} and len(obj) == 2,
                'Comparisons')
        for row in obj:
            lo, hi = row['lower'], row['upper']
            close(row['smallest_symmetric_relative_error'], max(0., (lo-hi)/(lo+hi)))
    for k in ('all', 'later', 'no_expansion_endpoints'):
        for x in v['flows']:
            z = x[k]
            require(0 <= z['impossible_count'] <= z['fails'] <= z['n'] and
                    0 <= z['minimum'] <= z['peak'] and
                    (z['fails'] > 0) == (z['free_floor'] > v['scenario']['free']), 'Flow test counts')
            if k != 'no_expansion_endpoints':
                require(z['n'] == (16 if k == 'all' else 7), 'No fictitious pairs')
            if x['relaxed']:
                orig = next(t for t in v['flows'] if t['source'] == x['source'] and not t['relaxed']
                            and x['inclusion'] == t['inclusion'])[k]
                require(z['peak'] <= orig['peak'] and z['fails'] <= orig['fails'], 'Adverse rounding')
    return v


def run(base, book, out):
    text, charts = publications(base)
    actual = volumes.archive(base/'生产决策_20261220/Mysteel')[1:]
    stock, days, q, ctx = from_book(base, book)
    panel = align(text, actual, stock, ctx)
    pairs, day_rows, bad = [], [], []
    tests = [diagnostic_cover(text, charts, pad, bad) for pad in PIXELS]
    require(len(tests[1]['smallest']) == 1, 'Ambiguous issue labels')
    views = dict(all=panel, later=[x for x in panel if x['month'] >= LATER],
                 chart_sensitivity=[x for x in panel if x['month'] not in tests[1]['smallest'][0]],
                 no_expansion=[x for x in panel if not x['announced_change']])
    cfg = limits()
    comp = {k: [cross(group, cfg['free'], h) for h in (0., cfg['processing'])] for k, group in views.items()}
    v = dict(sha256_lf=fingerprints(FILES), scenario=cfg, charts=tests,
             below_all_weeks=sum(x['text']+.5 < x['low']-.5 for x in panel),
             posted_url_difference=[m for m, r in read(REF)['monthly'].items()
                                    if r['seen_label'][2:10].replace('-', '') != r['url'].split('/')[4][:6]],
             clock=timing(stock, days, q, ctx, day_rows), conversion=comp,
             flows=[chain(panel, name, relaxed, r, pairs) for name in ['Mysteel', 'SMM']
                    for relaxed in [False, True] for r in [1., 1-cfg['processing']]])
    return finish(private_directory(out), validate(v), {'pairs.csv': pairs, 'monthly.csv': panel,
                  'dates.csv': day_rows, 'chart_pairs.csv': bad})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['base', 'book', 'out']:
        p.add_argument('--'+k, type=Path)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    if args.base or args.book or args.out:
        require(args.base and args.book and args.out, 'Supply all paths')
        result = run(args.base, args.book, args.out)
        if args.publish:
            write_json(OUT, result)
    else:
        require(not args.publish, 'Recompute to publish')
        result = validate(read(OUT))
    print(result['charts'][1], result['below_all_weeks'], result['clock']['all_tests'])
    for line in result['flows']:
        if line['relaxed']:
            print(line['source'], line['inclusion'], line['all'], line['later'])
