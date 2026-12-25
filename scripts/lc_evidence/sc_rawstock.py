"""Section 297. Separately audit mixed ore stocks and externally sourced material.

The clock is the survey month. A plotted point, an article date, and a material
balance have different meanings. No conversions of raw mineral mass into LCE.
"""
import argparse
from calendar import monthrange
from datetime import date
from decimal import Decimal
from io import BytesIO
from pathlib import Path
import re
import subprocess

import numpy as np

from . import sc_feed as feed
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT / 'references/lc_evidence_sc_rawstock_20261225.json'
OUT = VERIFY / DOC.name
REG = read(DOC)
SOURCES = {**REG['series'], **REG['context']}
PLAN = REG['plan']
CHART = PLAN['chart']
DATES = months(*PLAN['range'])
TIMES = months(*PLAN['screen'])
REPORTS = months('2025-04', '2026-06')
FILES = [*feed.FILES, feed.OUT, DOC, Path(__file__).resolve()]
TABLES = ['monthly.csv', 'text.csv', 'mysteel.csv', 'attachments.csv', 'reprints.csv',
          'screen.csv', 'sources.csv']
NUMBER = r'(\d+(?:\.\d+)?)'


def stamp(t):
    return t[2:4] + t[5:]


def article(t):
    return 'ms' + stamp(t) + ('origin' if t == '2026-01' else '')


def compact(s):
    return re.sub(r'\s+', '', s)


def cn(t):
    return t[:4] + '年' + str(int(t[5:])) + '月'


def end(t):
    y, m = int(t[:4]), int(t[5:])
    return date(y, m, monthrange(y, m)[1])


def get_sources(day):
    from bs4 import BeautifulSoup

    files, text = {}, {}
    for k, src in SOURCES.items():
        folder = day / ('精矿A' if k == 'hc2505' else '原料库存A') / '原件'
        file = folder / src['filename']
        meta = read(folder / (k + '.meta'))
        require(all(meta[field] == src[field] for field in ('url', 'time', 'size', 'filename',
                'sha256', 'status')) and meta['final'] == src['url'] and file.stat().st_size == src['size']
                and digest(file) == src['sha256'] and src['status'] == 200, 'Original ' + k)
        files[k] = file
        if file.suffix != '.html':
            continue
        html = BeautifulSoup(file.read_text('gbk' if k == 'smm2510' else 'utf8',
                                            errors='replace'), 'html.parser')
        issue = src['issued']
        if k == 'msindex':
            links = {a['href'] for a in html.select('a[href]') if '外采矿锂盐厂锂矿库存' in a.text}
            require(all(SOURCES[article(t)]['url'] in links for t in REPORTS), 'Monthly archive')
        elif k.startswith('ms') and k != 'ms2503':
            # Exclude AI summaries, menus and links to later news.
            require(html.select_one('.article-content-info').get_text(strip=True).startswith(issue),
                    'Article label ' + k)
            text[k] = compact(''.join(a.get_text() for a in html.select('#article-content > p')))
            images = [a['src'] for a in html.select('#article-content > p img[src]')]
            if k == 'ms2606user':
                require(SOURCES['ms2606balance']['url'] in images and '6月数据为根据海运情况预测' in text[k]
                        and '碳酸锂及氢氧化锂' in text[k] and '提前1-2月' in text[k], 'H1 estimate')
            elif k == 'ms2601b':
                require('代工' in text[k] and '锂矿库存' in text[k], 'Processing context')
            else:
                require(SOURCES[k+'chart']['url'] in images, 'Missing attachment')
        else:
            text[k] = compact(''.join(html.stripped_strings))
            require(issue in text[k] or any(m.get('content', '').startswith(issue)
                    for m in html.select('meta')), 'Article date ' + k)
    require('3月15家样本企业锂矿库存' in text['ms2503'], 'Early unmatched sample')
    for k in ('hc2505', 'hc2506', 'hc2507', 'hc2604', 'mix', 'dz2606'):
        d = date.fromisoformat(SOURCES[k]['issued'])
        front = page(files[k], 1)
        require(re.search(f'{d.year}年0?{d.month}月0?{d.day}日', front) or
                f'{d.year}-{d.month}-{d.day}' in front, 'Cover date ' + k)
    return files, text


def page(file, n):
    result = subprocess.check_output(['pdftotext', '-f', str(n), '-l', str(n), '-layout',
                                     '-enc', 'UTF-8', str(file), '-'], stderr=subprocess.DEVNULL)
    return compact(result.decode('utf8'))


def tonnes(x):
    return int(Decimal(x) * 10000)


def labels(files, text):
    """Check dated text. Keep implied prior levels as checks, never observations."""
    records, reprints = [], []

    def add(t, k, q, half, change='', date_scope='end'):
        records.append(dict(month=t, source=k, issued=SOURCES[k]['issued'], date_scope=date_scope,
                            printed_t_lce=q, half_t=half, change_t=change,
                            implied_previous_t='' if change == '' else q - change))

    body = page(files['mix'], 4)
    label = re.search(r'截至2月底，锂盐厂锂矿库存（锂辉石\+锂云母，但大多数是锂辉石）约'
                      + NUMBER + r'万吨LCE', body)
    require(label is not None, 'Mixed ore definition')
    add('2025-02', 'mix', tonnes(label[1]), 50)
    for t, k, p in [('2025-04', 'hc2505', 5), ('2025-05', 'hc2506', 4), ('2025-06', 'hc2507', 4)]:
        body = page(files[k], p)
        d = end(t)
        match = re.search(f'据SMM统计，截止{d.month}月{d.day}日，锂盐厂锂矿月度库存为'
                          + NUMBER + r'万吨(?:，较上月([+-]\d+)吨)?', body)
        require(match is not None and (match[2] is None) == (p == 5 or d.month == 5), 'HC month end')
        add(t, k, tonnes(match[1]), 50, int(match[2]) if match[2] else '')
    for t in ('2025-06', '2025-08', '2025-10'):
        k = 'smm' + stamp(t)
        d = end(t)
        match = re.search(f'截至{d.month}月{d.day}日，锂盐厂锂矿库存为'
                          + r'(\d+)吨（折LCE）(?:，环比(增长|减少)(\d+)吨)?', text[k])
        require(match is not None and '华西证券' in text[k], 'Huaxi quote ' + t)
        change = int(match[3]) * (1 if match[2] == '增长' else -1) if match[2] else ''
        add(t, k, int(match[1]), .5, change)
    for t in months('2026-03', '2026-06'):
        k = 'zt' + stamp(t)
        body = text[k]
        match = re.search('截至' + cn(t) + r'，锂盐厂(?:原料|锂矿)库存共(\d+)吨，环比([+-]\d+)吨（折LCE）', body)
        require(match is not None, 'Rounded month label ' + k)
        add(t, k, int(match[1]), .5, int(match[2]), 'month_only')
        m = re.search('截至' + cn(t) + '，锂盐厂外采锂矿总库存达' + NUMBER + '万吨。环比'
                      + r'([+-][\d.]+)万吨，其中，厂内库存、在途库存分别达' + NUMBER + '、' + NUMBER
                      + r'万吨，环比([+-][\d.]+)、([+-][\d.]+)万吨', body)
        require(m is not None, 'Secondary survey figures')
        gross, dg, plant, pipeline, dp, dt = map(tonnes, m.groups())
        require(gross == plant + pipeline, 'Reprint stock identity')
        reprints.append(dict(month=t, source=k, gross_t=gross, plant_t=plant, pipeline_t=pipeline,
                             gross_change_t=dg, plant_change_t=dp, pipeline_change_t=dt,
                             change_error_t=dg-dp-dt))
    return records, reprints


def vector(file):
    """One grid step per vertex or tick. Bound the ratio jointly at endpoint extrema."""
    import pdfplumber

    with pdfplumber.open(file) as pdf:
        p = pdf.pages[8]
        title = compact(p.extract_text())
        require('锂矿库存（万吨）' in title and 'SMM:锂矿样本库存:锂盐厂:月度' in title,
                'HC chart uses a misleading title unit')
        curve, = [c for c in p.curves if c['top'] > 300 and c['x1'] < 450 and
                  c['stroking_color'] == (.357, .608, .835) and len(c['pts']) > 10]
        yaxis, = [r for r in p.lines if r['x0'] < 100 and r['top'] > 300 and r['height'] > 100]
        xticks = sorted(r['x0'] for r in p.lines if r['bottom'] == yaxis['bottom']
                        and 2 < r['height'] < 4 and r['x1'] < 450)
        yticks = sorted(r['top'] for r in p.lines if r['x0'] == yaxis['x0'] and 2 < r['width'] < 4)
        words = p.extract_words()
        dates = [date.fromisoformat(w['text'].replace('/', '-')) for w in words
                 if 470 < w['top'] < 485 and w['x1'] < 450 and '/' in w['text']]
        values = [int(w['text']) for w in words if w['x1'] < yaxis['x0'] and
                  320 < w['top'] < 470 and w['text'].isdigit()]
        raw = curve['pts']
    maximum = CHART['tick_max_t']
    require(values == list(range(maximum, -1, -20000)) and len(yticks) == 8 and
            len(xticks) == len(dates) == 6 and dates == sorted(dates), 'Ticks')
    top, bottom = yticks[0], yticks[-1]
    scale = maximum / (bottom-top)
    radius = CHART['pt_radius']
    require(max(abs((bottom-y)*scale-v) for y, v in zip(yticks, values)) < radius*scale,
            'Check all ordinate labels')
    output = {}
    for t, (x, y) in zip(months(CHART['first'], CHART['last']), raw, strict=True):
        # Use the outer printed tick dates as the calendar. Check the four intermediate ticks too.
        dx = (dates[-1]-dates[0]).days/(xticks[-1]-xticks[0])
        # A month-end occupies one day on this continuous date axis, not one instant.
        err = abs((x-xticks[0])*dx - (end(t)-dates[0]).days - .5)
        require(err < CHART['day_radius'] and top < y < bottom, 'Month-end grid ' + t)
        output[t] = (round(x, 3), round(y, 3), round(err, 4), round((bottom-y)*scale, 2),
                     round(2*radius*scale, 2))
    require(all(abs((a-xticks[0])*dx-(b-dates[0]).days) < CHART['day_radius']
                for a, b in zip(xticks, dates)), 'Month spacing')
    return output


def raster(file):
    """Audit the red LCE series in Orient's separate rendering, never use for missing values."""
    import pdfplumber
    from PIL import Image

    with pdfplumber.open(file) as pdf:
        p = pdf.pages[6]
        require('锂矿样本月度库存' in compact(p.extract_text()), 'Wrong orient figure')
        obj, = [im for im in p.images if im['name'] == 'IM227']
        with Image.open(BytesIO(obj['stream'].get_rawdata())) as im:
            require(im.size == (672, 488), 'JPEG scale')
            r, g, b = np.asarray(im.convert('RGB'), dtype=int).transpose(2, 0, 1)
    mask = (r > 130) & (g < 110) & (b < 110) & (r - g > 70)
    result = {}
    for j, t in enumerate(months('2024-12', '2026-05')):
        x = round(96 + (j+.5)*510/18)
        y = np.where(mask[74:408, x-2:x+3])[0] + 74
        require(len(y) > 0, 'Missing independent red series')
        result[t] = round(80000 + (407-float(np.median(y)))*70000/333, 2)
    return result


def monthly(files, labels_seen):
    """Keep one chart rule through 2026-02. Text overlaps are an audit, not a fit."""
    plot, duplicate = vector(files['hc2604']), raster(files['dz2606'])
    out = {}
    for t in DATES:
        x, y, dx, center, half = plot.get(t, ('',)*5)
        direct = sorted([a for a in labels_seen if a['month'] == t], key=lambda r: r['half_t'])
        label = direct[0] if direct else {}
        # Preserve a printed change even when a second source printed more precise levels.
        changes_seen = [a for a in direct if a['change_t'] != '']
        require(len(changes_seen) <= 1, 'Check multiple changes')
        diff = changes_seen[0] if changes_seen else {}
        source = 'hc2604' if t in plot and t < '2026-03' else label.get('source', '')
        if source == 'hc2604':
            # Round outwards, including the printed two-decimal intermediate display.
            lo, hi = int(center-half-.02), int(center+half+.02)+1
            wide_lo, wide_hi = int(center)-CHART['wide_t'], int(center)+CHART['wide_t']+1
            scope = 'chart_month_end'
        elif source:
            value, error = label['printed_t_lce'], label['half_t']
            lo, hi = value-error, value+error
            wide_lo, wide_hi = lo, hi
            scope = label['date_scope']
        else:
            lo = hi = wide_lo = wide_hi = scope = ''
        if t in duplicate:
            require(lo-5*70000/333 <= duplicate[t] <= hi+5*70000/333, 'Independent scale ' + t)
        for a in direct:
            require(lo-a['half_t'] <= a['printed_t_lce'] <= hi+a['half_t'], 'Level ' + t)
            if t in plot:
                require(abs(center-a['printed_t_lce']) <= half+a['half_t'], 'Vector vs print ' + t)
            if a['change_t'] != '':
                last = out[DATES[DATES.index(t)-1]]
                require(last['mixed_lo']-a['half_t']-.5 <= a['implied_previous_t']
                        <= last['mixed_hi']+a['half_t']+.5, 'Check the change, not a filled month')
        out[t] = dict(month=t, source=source, issued=SOURCES[source]['issued'] if source else '',
                      label=scope, mixed_lo=lo, mixed_hi=hi, wide_lo=wide_lo, wide_hi=wide_hi,
                      x=x, y=y, calendar_err_days=dx, chart_t_lce=center, plot_half_t=half,
                      orient_t_lce=duplicate.get(t, ''), direct_source=label.get('source', ''),
                      direct_t_lce=label.get('printed_t_lce', ''), direct_half=label.get('half_t', ''),
                      change_source=diff.get('source', ''), change_t_lce=diff.get('change_t', ''))
    return out


def survey(text):
    """Read the original report, not a generated abstract. Keep old and new March cohorts."""
    main, old = {}, {}

    def record(t, n, **kw):
        k = article(t)
        r = dict(month=t, source=k, issued=SOURCES[k]['issued'], firms=n, coverage='current',
                 gross_read='', gross_unit='', plant_read='', plant_unit='', pipeline_read='',
                 pipeline_definition='', mean_t='', days='', printed_change='', change_unit='',
                 plant_t='', pipeline_t='', gross_t='', sum_error_t='', mom_error='',
                 historical_discordance=False)
        r.update(kw)
        if r['plant_unit'] == '万吨':
            r['plant_t'] = tonnes(r['plant_read'])
        if r['pipeline_read']:
            r['pipeline_t'] = tonnes(r['pipeline_read'])
        if r['gross_unit'] == '万吨':
            r['gross_t'] = tonnes(r['gross_read'])
            if r['plant_t']:
                r['sum_error_t'] = r['gross_t'] - r['plant_t'] - r['pipeline_t']
        return r

    for t in REPORTS:
        line = text[article(t)]
        if t == '2026-06':
            m = re.search(r'6月(\d+)家外采矿锂盐厂平均锂矿库存为' + NUMBER
                          + r'万吨（原口径(\d+)家锂盐厂平均锂矿库存为' + NUMBER + '万吨', line)
            require(m is not None, 'June means only')
            main[t] = record(t, int(m[1]), mean_t=tonnes(m[2]))
            old[t] = record(t, int(m[3]), coverage='previous', mean_t=tonnes(m[4]))
            continue
        m = re.search(cn(t) + r'调研(\d+)家外采矿锂盐厂(?:（原口径17家，新增样本）)?锂矿库存为：'
                      + NUMBER + '万吨(.{0,34}?)其中锂盐厂在厂库存' + NUMBER
                      + r'(万?)吨，后续在途（包含(一周内到厂)?港口海漂，陆运）库存为' + NUMBER + '万吨', line)
        require(m is not None, 'External sample ' + t)
        change = re.search('环比(上升|下降)' + NUMBER + '(%|万吨)', m[3])
        days = re.search('平均锂矿库存天数为' + NUMBER + '天', line)
        main[t] = r = record(t, int(m[1]), gross_read=m[2], gross_unit='万吨',
                              plant_read=m[4], plant_unit=m[5]+'吨', pipeline_read=m[7],
                              pipeline_definition='one_week' if m[6] else 'unlabelled_horizon',
                              days=days[1] if days else '')
        if t == '2026-03':
            m = re.search(r'原口径(\d+)家外采矿锂盐厂锂矿库存为' + NUMBER
                          + r'万吨/吨,环比下降' + NUMBER + '万吨，其中锂盐厂在厂库存'
                          + NUMBER + '万吨，在途库存为' + NUMBER + '万吨', line)
            require(m is not None, 'March coverage bridge')
            old[t] = record(t, int(m[1]), coverage='previous', gross_read=m[2], gross_unit='万吨/吨',
                            plant_read=m[4], plant_unit='万吨', pipeline_read=m[5],
                            pipeline_definition='prior_wording_unclear', printed_change=-float(m[3]),
                            change_unit='万吨')
        if change:
            r['printed_change'] = float(change[2]) * (1 if change[1] == '上升' else -1)
            r['change_unit'] = change[3]
            prev = main.get(DATES[DATES.index(t)-1])
            if prev and prev['firms'] == r['firms']:
                delta = r['gross_t'] - prev['gross_t']
                calc = 100*delta/prev['gross_t'] if change[3] == '%' else delta/10000
                r['mom_error'] = round(calc - r['printed_change'], 4)
    return main, old


def check_attachments(files, main):
    """Read visible bars under their printed month. No backfilling from later figures."""
    from PIL import Image

    readings = []
    for t in REPORTS:
        key = article(t) + 'chart'
        first, zero, top, maxval = CHART['external_axes'][stamp(t)]
        scale = maxval/(zero-top)
        avg = t == '2026-06'
        with Image.open(files[key]) as im:
            r, g, b = np.asarray(im.convert('RGB')).transpose(2, 0, 1)
        red = (r > 120) & (g < 90) & (b < 90)
        blue = (b > 88) & (g < 100) & (r < 40)
        ix, = np.where(red[110:zero].sum(axis=0) > 10)
        bins = [int(a.mean()) for a in np.split(ix, np.where(np.diff(ix) != 1)[0] + 1) if len(a) > 5]
        for x, u in zip(bins, months(first, t), strict=True):
            row = main.get(u)
            a = 110 + int(np.flatnonzero(red[110:zero, x])[0])
            c = a if avg else 110 + int(np.flatnonzero(blue[110:zero, x])[0])
            plant = '' if avg else round((zero-a)*scale)
            gross = round((zero-c)*scale)
            mismatch = []
            if row:
                # Retain labels as given even where subsequent charts appear shifted by a month.
                for field, value in [('mean_t' if avg else 'gross_t', gross), ('plant_t', plant)]:
                    if row[field] != '' and value != '':
                        unit = '0.1' if avg else row[field[:-2]+'_read']
                        precision = float(Decimal(10)**Decimal(unit).as_tuple().exponent)*5000
                        if abs(row[field]-value) > 3*scale + precision:
                            mismatch.append(field)
                if mismatch and t > u:
                    row['historical_discordance'] = True
            readings.append(dict(source=key, month=u, asof=t, x=x, plant_t=plant,
                                 gross_t='' if avg else gross, mean_t=gross if avg else '',
                                 pixel_radius_t=round(3*scale, 2), discordant='|'.join(mismatch)))
    return readings


def inplant_bounds(r, charts):
    """Envelope of the visible facility amounts. Keep all vintages under their printed months."""
    stated_error = float(Decimal(10)**Decimal(r['plant_read']).as_tuple().exponent)*5000
    lo, hi = r['plant_t'] - stated_error, r['plant_t'] + stated_error
    if r['coverage'] == 'current':
        for plot in charts:
            if plot['month'] == r['month'] and plot['plant_t'] != '':
                lo = min(lo, plot['plant_t'] - plot['pixel_radius_t'] - 1)
                hi = max(hi, plot['plant_t'] + plot['pixel_radius_t'] + 1)
    return lo, hi


def pair(main, old, t, charts):
    """Compare the in-plant leg only. Same headcount does not prove unchanged plants."""
    last = main[DATES[DATES.index(t)-1]]
    curr = old.get(t, main[t])
    require(last['firms'] == curr['firms'], 'Coverage mismatch')
    eligible = all(a['plant_t'] != '' for a in (last, curr))
    flags = []
    if not eligible:
        flags.append('mean_only' if curr['mean_t'] else 'ambiguous_plant_unit')
    for a in (last, curr):
        if a['sum_error_t'] != 0:
            flags.append('total_unverified')
        if a['historical_discordance']:
            flags.append('retrospective_chart')
        if a['mom_error'] != '' and abs(a['mom_error']) > .05:
            flags.append('growth_conflict')
    if last['pipeline_definition'] != curr['pipeline_definition']:
        flags.append('pipeline_scope')
    change = curr['plant_t'] - last['plant_t'] if eligible else ''
    lo = hi = ''
    if eligible:
        a, b = inplant_bounds(last, charts)
        c, d = inplant_bounds(curr, charts)
        lo, hi = round(c-b, 2), round(d-a, 2)
    return dict(ms_n=curr['firms'], ms_base_t=last['plant_t'], ms_end_t=curr['plant_t'],
                ms_change_lo=lo, ms_change_hi=hi,
                ms_coverage=curr['coverage'], ms_change_t=change, ms_paired=eligible,
                ms_checked=eligible and not flags, ms_flags='|'.join(sorted(set(flags))))


def direction(lo, hi):
    require(lo <= hi, 'Reversed bounds')
    return 'up' if lo > 0 else 'down' if hi < 0 else 'unclear'


def changes(panel, main, old, pictures):
    for t in TIMES:
        r, p = panel[t], panel[DATES[DATES.index(t)-1]]
        for prefix in ('mixed', 'wide'):
            lo = r[prefix+'_lo'] - p[prefix+'_hi']
            hi = r[prefix+'_hi'] - p[prefix+'_lo']
            r[prefix+'_change_lo'], r[prefix+'_change_hi'] = lo, hi
            r[prefix+'_sign'] = direction(lo, hi)
        r['print_sign'] = 'missing'
        if r['change_t_lce'] != '':
            d = r['change_t_lce']
            r['print_sign'] = direction(d-.5, d+.5)
            require(r['mixed_change_lo']-.5 <= d <= r['mixed_change_hi']+.5,
                    'Reported change outside the stock envelope')
            if p['direct_t_lce'] != '' and r['direct_t_lce'] != '':
                require(abs(r['direct_t_lce']-p['direct_t_lce']-d) <=
                        p['direct_half'] + r['direct_half'] + .5, 'Two printed endpoints')
        r.update(pair(main, old, t, pictures))
        r['ms_sign'] = direction(r['ms_change_lo'], r['ms_change_hi']) if r['ms_paired'] else 'missing'
    blank = dict.fromkeys(set(panel[TIMES[0]]) - set(panel[DATES[0]]), '')
    for t in DATES:
        if t not in TIMES:
            # Do not iterate over a set when writing a reproducible CSV header.
            panel[t].update({k: '' for k in panel[TIMES[0]] if k in blank})


def comparison(panel, paths):
    detail, result = [], []
    for lag in PLAN['lags']:
        gaps = []
        for t in TIMES:
            prior = paths[t, lag]
            source = DATES[DATES.index(t)-lag]
            require(prior['arrival'] == source, 'No import timing splice')
            raw = float(prior['output_t']) - float(prior['lce_t'])
            h = feed.PLAN['q_half_t'] + float(prior['lce_half_t'])
            lo, hi = raw-h, raw+h
            require((lo > 0) == (float(prior['instant_low']) > 1) and
                    (hi > 0) == (float(prior['instant_high']) > 1), '291 rounding bounds')
            kind = 'gap' if lo > 0 else 'possible' if hi > 0 else 'covered'
            item = dict(lag=lag, month=t, import_month=source, q_minus_import_lo=lo,
                        q_minus_import_hi=hi, status=kind, **{k: panel[t][k] for k in (
                            'mixed_sign', 'wide_sign', 'ms_sign', 'print_sign', 'ms_paired', 'ms_checked')})
            detail.append(item)
            if kind == 'gap':
                gaps.append(item)
        result.append(dict(lag=lag, robust=[g['month'] for g in gaps],
                           possible=[s['month'] for s in detail if s['lag'] == lag and
                                     s['status'] == 'possible'],
                           distribution={k: {s: sum(g[k] == s for g in gaps)
                                         for s in ('up', 'down', 'unclear', 'missing')}
                                         for k in ('mixed_sign', 'wide_sign', 'ms_sign', 'print_sign')}))
    return result, detail


def validate(v):
    check_hashes(v, FILES)
    prior = feed.validate(read(feed.OUT))
    require(v['plan'] == PLAN and PLAN['lags'] == feed.PLAN['lags'] and DATES == feed.DATES
            and TIMES == feed.TIMES and len(v['screen']) == 4, '291 clock')
    require(v['counts'] == dict(sources=48, mixed_months=24, vector=21, cross_image=18,
            labels=11, external_issues=15, old_cohorts=2, charts=143, paired=11, checked=3,
            links=52), '297 coverage')
    require(set(v['local_sha256']) == set(TABLES) and len(SOURCES) == 48
            and not set(SOURCES) & set(REG['unused']), 'Local tables')
    for j, item in enumerate(v['screen']):
        earlier = prior['screen'][j]
        n = len(item['robust'])
        require(item['lag'] == j and earlier['low']['above'] == n and
                earlier['high']['above'] == n + len(item['possible']) and
                all(sum(d.values()) == n for d in item['distribution'].values()), 'Screen')
    require(v['plant']['flag_free'] == ['2025-12', '2026-01', '2026-05'] and
            v['screen'][0]['robust'] == ['2026-04'] and
            v['screen'][0]['distribution']['mixed_sign']['up'] == 1 and
            v['screen'][0]['distribution']['ms_sign']['down'] == 1, 'Opposite surveys')
    return v


def run(day, out):
    private_directory(out)
    files, html = get_sources(day)
    printed, reprints = labels(files, html)
    panel = monthly(files, printed)
    main, old = survey(html)
    pictures = check_attachments(files, main)
    changes(panel, main, old, pictures)
    pri = read(feed.OUT)
    path = rows(day/'精矿A/核验/screen.csv', pri['local_sha256']['screen.csv'])
    keyed = {(r['target'], int(r['lag'])): r for r in path}
    require(len(keyed) == len(path) == 52, 'Complete import checks')
    summary, detail = comparison(panel, keyed)
    by_date = list(panel.values())
    counts = dict(sources=len(files), mixed_months=sum(r['source'] != '' for r in by_date),
                  vector=sum(r['x'] != '' for r in by_date),
                  cross_image=sum(r['orient_t_lce'] != '' for r in by_date),
                  labels=len(printed), external_issues=len(main), old_cohorts=len(old),
                  charts=len(pictures), paired=sum(panel[t]['ms_paired'] for t in TIMES),
                  checked=sum(panel[t]['ms_checked'] for t in TIMES), links=len(detail))
    plant = dict(flag_free=[t for t in TIMES if panel[t]['ms_checked']],
                 missing=[t for t in TIMES if not panel[t]['ms_paired']],
                 conflicting_history=[t for t, r in main.items() if r['historical_discordance']],
                 gross_mismatch=[t for t, r in main.items() if r['sum_error_t'] not in (0, '')],
                 growth_mismatch=[t for t, r in main.items() if r['mom_error'] != '' and
                                  abs(r['mom_error']) > .05],
                 secondary_change_mismatch=[r['month'] for r in reprints if r['change_error_t']],
                 comparison={t: [panel[t][k] for k in ('mixed_sign', 'wide_sign', 'ms_sign', 'print_sign')]
                             for t in TIMES})
    evidence = [by_date, printed, list(main.values()) + list(old.values()), pictures, reprints,
                detail, [dict(source=k, **a) for k, a in SOURCES.items()]]
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), counts=counts, plant=plant, screen=summary)
    validate(dict(v, local_sha256=dict.fromkeys(TABLES)))
    return finish(out, v, dict(zip(TABLES, evidence, strict=True)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--day', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    a = parser.parse_args()
    report = run(a.day, a.out)
    if a.publish:
        write_json(OUT, report)
    print(report['counts'], report['plant'])
    for screen in report['screen']:
        print(screen)
