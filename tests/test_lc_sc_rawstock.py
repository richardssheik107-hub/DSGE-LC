"""Independent checks for text, plot reading, survey transitions and 291 calendar matching.

python -B -X utf8 -W error -m tests.test_lc_sc_rawstock --local DAY OUT
"""
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal
from itertools import product
from pathlib import Path
import re
import sys
import unittest

from scripts.lc_evidence import sc_rawstock as rs
from scripts.lc_evidence.record import digest, mapped, read, require, rows


def calendar():
    first = date(2024, 6, 1)
    result = []
    while first < date(2026, 7, 1):
        result.append(first.isoformat()[:7])
        first = (first + timedelta(days=32)).replace(day=1)
    return result


DATES = calendar()


def public():
    require(rs.OUT.is_file(), 'Missing 297 certificate')
    v = rs.validate(read(rs.OUT))
    require(rs.DATES == DATES and rs.TIMES == DATES[12:] and len(rs.SOURCES) == 48, 'Calendar')
    for doc in rs.SOURCES.values():
        require(doc['url'].startswith('https://') and len(bytes.fromhex(doc['sha256'])) == 32
                and doc['status'] == 200 and doc['size'] > 1000, 'Receipt')
    require(rs.SOURCES['hc2505']['sha256'] == rs.feed.SOURCES['hc2505']['sha256']
            and set(v['local_sha256']) == set(rs.TABLES), 'Old and new sources')
    p = v['plant']
    require(p['growth_mismatch'] == DATES[12:15] and p['gross_mismatch'] == ['2025-07']
            and p['secondary_change_mismatch'] == ['2026-05'], 'Keep conflicts')
    for j, s in enumerate(v['screen']):
        robust = set(s['robust'])
        require(len(robust) == [1, 3, 4, 3][j] and not robust.intersection(s['possible'])
                and robust.issubset(DATES[12:]), 'Screen coverage')
        for i, typ in enumerate(['mixed_sign', 'wide_sign', 'ms_sign', 'print_sign']):
            hist = Counter(p['comparison'][t][i] for t in robust)
            require(s['distribution'][typ] == {k: hist[k] for k in ('up', 'down', 'unclear', 'missing')},
                    'Check group counts')
    require(p['comparison']['2026-04'] == ['up', 'up', 'down', 'up']
            and '2026-04' not in p['flag_free'], 'Flag the discrepant March bar')
    return v


def verify_hc(file, panel):
    """Read the original PDF path commands and enumerate corner perturbations."""
    from pypdf import PdfReader

    with file.open('rb') as f:
        page = PdfReader(f).pages[8]
        ops = page.get_contents().operations
        series = []
        for i, (values, op) in enumerate(ops):
            if op == b'm' and all(ops[i+j][1] == b'l' for j in range(1, 21)) and ops[i+21][1] == b'S':
                series.append([tuple(map(float, x[0])) for x in ops[i:i+21]])
        points, = series
        coord = [tuple(map(float, a)) for a, cmd in ops if cmd in (b'l', b'm')]
        require((81.48, 71.28) in coord and (81.48, 210.96) in coord, 'Axis coordinates')
    for t, (x, y) in zip(DATES[1:22], points, strict=True):
        r = panel[t]
        require(abs(float(r['x'])-x) < .001 and abs(float(r['y'])+y-540) < .001, 'Raw PDF path')
        stamp = date(2024, 1, 23) + timedelta(days=(x-81.48)*762/331.2)
        require(stamp.isoformat()[:7] == t and (stamp+timedelta(days=1)).day == 1, 'Month-end')
        values = [140000*(y+i-71.28-j)/(210.96+k-71.28-j)
                  for i, j, k in product((-.12, .12), repeat=3)]
        require(abs(float(r['chart_t_lce'])-(max(values)+min(values))/2) < .01, 'Scale')
        if t < '2026-03':
            require(0 <= min(values)-float(r['mixed_lo']) < 1.1 and
                    0 <= float(r['mixed_hi'])-max(values) < 1.1, 'Outward propagation')
        else:
            require(min(values) <= float(r['direct_t_lce']) <= max(values), 'Overlap')
    require(not panel['2024-06']['mixed_lo'] and not panel['2024-06']['direct_t_lce'], 'No backfill')


def verify_orient(file, panel):
    """Use the embedded JPEG at the centre of each bin. Check the raster scale, not exact levels."""
    from io import BytesIO
    from PIL import Image
    from pypdf import PdfReader

    with file.open('rb') as f:
        x = PdfReader(f).pages[6]['/Resources']['/XObject']['/IM227']
        data = x.get_data()
    with Image.open(BytesIO(data)) as fig:
        for i, t in enumerate(DATES[6:-1]):
            x = round(96 + (i+.5)*510/18)
            red = []
            for y in range(74, 408):
                for dx in range(-2, 3):
                    a, b, c = fig.getpixel((x+dx, y))
                    if a > 130 and b < 110 and c < 110 and a-b > 70:
                        red.append(y)
            middle = (red[(len(red)-1)//2]+red[len(red)//2])/2
            amount = 150000 - 70000*(middle-74)/333
            r = panel[t]
            require(abs(amount-float(r['orient_t_lce'])) < .01 and
                    float(r['mixed_lo'])-1100 <= amount <= float(r['mixed_hi'])+1100, 'Second chart')


def verify_surveys(paths, surveys, bars, panel):
    from bs4 import BeautifulSoup
    from PIL import Image

    current = mapped([a for a in surveys if a['coverage'] == 'current'], 'month')
    previous = mapped([a for a in surveys if a['coverage'] == 'previous'], 'month')
    require(list(current) == DATES[10:] and list(previous) == ['2026-03', '2026-06'], 'Survey dates')
    for t, row in current.items():
        k = row['source']
        html = BeautifulSoup(paths[k].read_text('utf8'), 'html.parser')
        line = ''.join(html.select_one('#article-content > p').stripped_strings)
        require(str(row['firms'])+'家外采矿锂盐厂' in line and
                row['issued'] in html.select_one('.article-content-info').text, 'Article')
        if t == '2026-06':
            require(all(not a['plant_t'] and not a['gross_t'] and a['mean_t']
                        for a in [row, previous[t]]), 'Do not multiply the June means')
            continue
        numbers = re.findall(r'([\d.]+)(万?吨)', line)
        gross = numbers[0]
        facility, pipe = re.findall(r'([\d.]+)(万?吨)', line.split('其中锂盐厂在厂库存')[1])[:2]
        require(gross[0] == row['gross_read'] and facility[0] == row['plant_read']
                and facility[1] == row['plant_unit'] and pipe[0] == row['pipeline_read'], 'Amounts')
        if facility[1] == '吨':
            require(t == '2025-05' and not row['plant_t'], 'Print conflict')
        else:
            error = Decimal(gross[0])-Decimal(facility[0])-Decimal(pipe[0])
            require(error*10000 == Decimal(row['sum_error_t']), 'No silent stock repairs')
        if t == '2026-03':
            plant = line.split('其中锂盐厂在厂库存')[2].split('万吨')[0]
            require(Decimal(plant)*10000 == Decimal(previous[t]['plant_t']) and
                    not previous[t]['gross_t'], 'Old plant split retained')
    for k in sorted(set(r['source'] for r in bars)):
        group = [r for r in bars if r['source'] == k]
        first, zero, top, cap = rs.CHART['external_axes'][group[0]['asof'][2:].replace('-', '')]
        require([r['month'] for r in group] ==
                DATES[DATES.index(first):DATES.index(group[0]['asof'])+1], 'Visible labels')
        with Image.open(paths[k]) as source, source.convert('RGB') as im:
            for r in group:
                x = int(r['x'])
                red, blue = [], []
                for y in range(110, zero):
                    a, g, b = im.getpixel((x, y))[:3]
                    if a > 120 and g < 90 and b < 90:
                        red.append(y)
                    if b > 88 and g < 100 and a < 40:
                        blue.append(y)
                key = 'mean_t' if r['mean_t'] else 'plant_t'
                require(abs((zero-min(red))*cap/(zero-top)-int(r[key])) <= .51, 'Plant pixels')
                if key == 'plant_t':
                    require(abs((zero-min(blue))*cap/(zero-top)-int(r['gross_t'])) <= .51,
                            'Total pixels')
    for i, t in enumerate(DATES[12:], 12):
        p = panel[t]
        a, b = current[DATES[i-1]], previous.get(t, current[t])
        require(a['firms'] == b['firms'] == p['ms_n'] and p['ms_end_t'] == b['plant_t']
                and p['ms_base_t'] == a['plant_t'], 'Adjacent equal-N edge')
        if not a['plant_t'] or not b['plant_t']:
            require(not p['ms_change_t'] and p['ms_sign'] == 'missing', 'Missing survey')
            continue
        require(int(p['ms_change_t']) == int(b['plant_t'])-int(a['plant_t']), 'On-site change')
        bounds = []
        for u in (a, b):
            h = 5000 if '.' not in u['plant_read'] else 500
            ends = [int(u['plant_t'])+h, int(u['plant_t'])-h]
            if u['coverage'] == 'current':
                for z in bars:
                    if z['month'] == u['month'] and z['plant_t']:
                        ends += [int(z['plant_t'])+s*(1+float(z['pixel_radius_t'])) for s in (-1, 1)]
            bounds.append(ends)
        changes = [d-c for c, d in product(*bounds)]
        require(abs(min(changes)-float(p['ms_change_lo'])) < .01 and
                abs(max(changes)-float(p['ms_change_hi'])) < .01, 'External bounds')


def verify_links(day, tables, panel, record):
    monthly = day/'精矿A/核验/monthly.csv'
    old = mapped(rows(monthly, read(rs.feed.OUT)['local_sha256']['monthly.csv']), 'month')
    require(list(old) == list(panel) == DATES, '291 coverage')
    pairs = tables['screen.csv']
    require(len(pairs) == 52, 'All four lags')
    for lag in range(4):
        robust, possible = [], []
        for j, t in enumerate(DATES[12:], 12):
            linked = pairs[lag*13+j-12]
            arrival = DATES[j-lag]
            require((int(linked['lag']), linked['month'], linked['import_month']) == (lag, t, arrival),
                    'Lead or lag mismatch')
            y, m = Decimal(old[t]['sc_t']), Decimal(old[arrival]['smm_lce_t'])
            h = Decimal(old[arrival]['smm_lce_half_t'])
            if y-5 > m+h:
                robust.append(t)
            elif y+5 > m-h:
                possible.append(t)
            require(Decimal(linked['q_minus_import_lo']) == y-5-m-h and
                    Decimal(linked['q_minus_import_hi']) == y+5-m+h, 'Available feed')
            r, prior = panel[t], panel[DATES[j-1]]
            for key in ('mixed', 'wide'):
                lo, hi = Decimal(r[key+'_lo']), Decimal(r[key+'_hi'])
                sign = ('up' if lo > Decimal(prior[key+'_hi']) else
                        'down' if hi < Decimal(prior[key+'_lo']) else 'unclear')
                require(sign == linked[key+'_sign'] == r[key+'_sign'], 'Mixed-ore sign')
            for key in ('ms_sign', 'print_sign'):
                require(linked[key] == r[key], 'No survey switch')
        require(robust == record['screen'][lag]['robust'] and
                possible == record['screen'][lag]['possible'], 'All effective breaches')


def local(day, out):
    v = public()
    require(read(out/'audit.json') == v, 'Full report')
    tables = {k: rows(out/k, h) for k, h in v['local_sha256'].items()}
    paths = {}
    for k, r in rs.SOURCES.items():
        file = day/('精矿A' if k == 'hc2505' else '原料库存A')/'原件'/r['filename']
        require(digest(file) == r['sha256'] and file.stat().st_size == r['size'], 'Source identity')
        paths[k] = file
    panel = mapped(tables['monthly.csv'], 'month')
    verify_hc(paths['hc2604'], panel)
    verify_orient(paths['dz2606'], panel)
    verify_surveys(paths, tables['mysteel.csv'], tables['attachments.csv'], panel)
    for r in tables['text.csv']:
        t = r['month']
        if t >= '2026-03':
            text = re.sub(r'\s+', '', paths[r['source']].read_text('utf8', errors='replace'))
            require(r['printed_t_lce']+'吨，环比' in text and
                    str(abs(int(r['change_t'])))+'吨（折LCE）' in text, 'Text continuation')
        p = panel[t]
        require(Decimal(p['mixed_lo'])-Decimal(r['half_t']) <= Decimal(r['printed_t_lce'])
                <= Decimal(p['mixed_hi'])+Decimal(r['half_t']), 'Text cross-check')
    verify_links(day, tables, panel, v)
    print('48 receipts, 21 PDF path vertices, 18 JPEG bins, 15 external reports, 143 bars, '
          'two cohort bridges and 52 import links checked')


class Stocks(unittest.TestCase):
    def test_public(self):
        public()

    def test_interval(self):
        self.assertEqual(rs.direction(0, 0), 'unclear')
        self.assertEqual(rs.direction(-2, 0), 'unclear')
        self.assertRaises(ValueError, rs.direction, 1, 0)
        r = dict(coverage='current', plant_read='2.0', plant_t=20000, month='2026-03')
        plot = [dict(month='2026-03', plant_t=15000, pixel_radius_t=120)]
        self.assertEqual(rs.inplant_bounds(r, plot), (14879, 20500))
        self.assertEqual(rs.inplant_bounds(dict(r, coverage='previous'), plot), (19500, 20500))

    def test_reject_tamper(self):
        record = deepcopy(read(rs.OUT))
        record['sha256_lf']['scripts/lc_evidence/sc_rawstock.py'] = '0'*64
        self.assertRaises(ValueError, rs.validate, record)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
