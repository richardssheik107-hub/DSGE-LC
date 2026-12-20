"""Audit physical unit, period and process scope behind the 50c operating-rate denominators."""
import argparse
import csv
import json
import re
import subprocess
from calendar import isleap, monthrange
from pathlib import Path

import numpy as np

from . import line_observation as obs
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_line_denominator_20261220.json'
REF = ROOT/'references/lc_evidence_line_denominator_20261220.json'
FILES = [*obs.FILES, obs.OUT, REF, Path(__file__).resolve()]
PLAN = dict(route_order=['sc', 'mica', 'salt'], through='2025-04', start='2023-01',
            clocks=['month', 'days30', 'daysYear', 'inverse30', 'inverseYear'],
            pixel_radius=[1, 3, 5], point_radius=[.12, .50], shifts=[-1, 0, 1],
            tonne_radius=.5, percentage_radius=.5,
            note='Public chart geometry read locally. Last open month excluded. '
                 'These are deterministic reading sensitivities, not statistical intervals. '
                 'No extrapolation of obscured values. Sources can share SMM inputs. '
                 'No model fitting or change of shock law.')
LEVELS = months(PLAN['start'], PLAN['through'])


def page_text(pdf, page):
    args = ['pdftotext', '-layout', '-enc', 'UTF-8', '-f', str(page), '-l', str(page), str(pdf), '-']
    s = subprocess.check_output(args, stderr=subprocess.DEVNULL).decode()
    return ''.join(s.split())


def verify(site, ref):
    from bs4 import BeautifulSoup
    for entry in [*ref['charts'], *ref['annual'], ref['process']]:
        p = site/entry['file']
        require(digest(p) == entry['sha256'] and p.with_suffix('.url').read_text('utf8') == entry['url'],
                'Published original or URL changed')
    for item in ref['annual']:
        p = site/item['file']
        if p.suffix == '.pdf':
            t = page_text(p, item['page'])
            require('锂业分会' in t and str(item['capacity_10kt'])+'万吨' in t, 'Annual industry basis')
            if item['year'] == 2024:
                require('SMM' in t and '2024年12月' in t and
                        str(item['december_smm_monthly_capacity_10kt'])+'万吨' in t, 'December')
        else:
            t = ''.join(BeautifulSoup(p.read_bytes(), 'lxml', from_encoding='utf8').get_text().split())
        require('碳酸锂' in t and str(item['output_10kt'])+'万吨' in t, 'Annual output')
    top = site/ref['process']['file']
    require('2024年07月30号' in page_text(top, 1), 'Cover date')
    s = page_text(top, ref['process']['page'])
    require(all(x in s for x in ['SMM', '2024年7月', '4.7万吨', '3.8万吨', '1.7万吨']), 'Capacity text')


def span(value, err):
    return value-err, value+err


def intersects(x, y):
    return (x[0] <= y[1]) & (y[0] <= x[1])


def hits(x):
    return int(np.count_nonzero(x))


def implied(q, u, delta=.5):
    """Monthly tonnes. Percentages expressed in percentage points."""
    require(np.all(u > delta) and np.all(q > .5), 'Unit or sign')
    return (q-.5)*100/(u+delta), (q+.5)*100/(u-delta)


def survey(home):
    out = {}
    for v, seq in obs.cap.vintages(home).items():
        if v == 'single':
            continue
        require([r['month'] for r in seq] == months(*obs.PLAN['levels']), 'Survey alignment')
        q = np.array([[float(r[k]) for r in seq] for k, _ in obs.cap.ROUTES.values()])
        u = np.array([[float(r[k]) for r in seq] for _, k in obs.cap.ROUTES.values()])
        lo, hi = implied(q, u)
        out[v] = (q, u, lo, hi)
    return out


def process_images(site, ref):
    import pypdf
    p = pypdf.PdfReader(str(site/ref['file'])).pages[ref['page']-1]
    images = {x.name: x for x in p.images}
    plots = []
    for chart in ('capacity', 'idle'):
        r = ref[chart]
        im = images[r['file']].image
        require(list(im.size) == r['size'], 'Changed original chart')
        plots.append(np.asarray(im.convert('RGB')))
    return extract(*plots)


def extract(top, idle):
    # Plot coordinates refer to the two native PDF rasters, not page thumbnails.
    # Blue denotes spodumene in both line plots, mica in the idle SHARE bars.
    colors = [(91, 155, 213), (237, 125, 49), (165, 165, 165)]
    capacity = np.full((3, 19), np.nan)
    share = np.full((3, 18), np.nan)
    tonnes = share.copy()
    masks = [np.all(idle[:243] == color, 2) for color in colors]
    for j in range(19):
        x = round(74.5+(j+.5)*729/19)
        cell = top[70:327, x-1:x+2]
        for a, color in enumerate(colors):
            if a == 2:
                hit = (np.ptp(cell, axis=2) == 0) & (cell[:, :, 0] <= 190) & (cell[:, :, 0] >= 120)
            else:
                hit = np.all(cell == color, 2)
            y = np.where(hit.any(1))[0]+70
            if len(y) and np.ptp(y) <= 8:
                capacity[a, j] = (328.-y.mean())/249*50000
        if j == 18:
            continue  # July still open, no corresponding idle bars or lines
        x = round(75+(j+.5)*569/19)
        for a, (mask, dx) in enumerate(zip((masks[1], masks[0], masks[2]), (-7, 0, 7), strict=True)):
            left = x+dx
            tick = np.where(mask[:, left-3:left+4].sum(1) >= 4)[0]
            for t in tick:
                near = mask[t:t+4, [left-6, left+6]]
                clear = np.mean(np.all(idle[t-3:t, left-2:left+3] == 255, 2))
                if not near.any() and clear > .9 and mask[t:t+3, left-3:left+4].sum() >= 11:
                    share[a, j] = (243.5-t)/185*100
                    break
        for a, mask in enumerate(masks):
            y = np.where(mask[:242, x-1:x+2].any(1))[0]
            if len(y) and np.ptp(y) <= 8:
                tonnes[a, j] = (243.5-y.mean())/185*30000
    return capacity, share, tonnes


def process_audit(images, survey_data):
    c, s, t = images
    # The July observation is shown on the upper chart, not treated as realized.
    require(np.all(abs(c[:, -1]-[47000, 38000, 17000]) <= 500+3*50000/249), 'July text')
    C = c[:, :-1]
    records = []
    for tag, (q, u, lo, hi) in survey_data.items():
        Q, U, L, H = (x[1:, :18] for x in (q, u, lo, hi))
        k = Q*100/U
        err = [C-k, s-(100-U), t-(k-Q), t+Q-C]
        for px in PLAN['pixel_radius']:
            dc, ds, dt = px*50000/249, px*100/185, px*30000/185
            # For idle tonnes, use Q*(100/S-1) with the same Q throughout.
            checks = [intersects(span(C, dc), (L, H)),
                      intersects(span(s, ds), span(100-U, .5)),
                      intersects(span(t, dt), (L-(Q-.5), H-(Q+.5))),
                      np.abs(t+Q-C) <= dc+dt+.5]
            for key, z, ok in zip(['capacity', 'idle_pct', 'idle_t', 'accounting'], err, checks, strict=True):
                present = np.isfinite(z)
                records.append(dict(vintage=tag, px=px, kind=key, n=hits(present),
                                    route_n=present.sum(1).tolist(), agree=hits(ok & present),
                                    by_route=(ok & present).sum(1).tolist(), maximum=float(np.nanmax(abs(z)))))
    detail = []
    for j, m in enumerate(months('2023-01', '2024-07')):
        for i, route in enumerate(PLAN['route_order']):
            def take(matrix):
                return float(matrix[i, j]) if j < matrix.shape[1] and np.isfinite(matrix[i, j]) else ''
            detail.append(dict(month=m, route=route, closed=j < 18, capacity=take(c),
                               idle_pct=take(s), idle_t=take(t)))
    return records, detail


def bars(page, r):
    # Identify only the two bar sets inside the left chart and verify abscissae.
    figures = [o for o in page.rects if 55 < o['x0'] < 100 and o['width'] > 160
               and o['x1'] < 300 and o['height'] > 40]
    frame = min(figures, key=lambda o:o['top'])
    x, y = frame['x0'], frame['bottom']
    ticks = [int(t['text']) for t in page.extract_words() if x-35 < t['x0'] < x-1 and
             frame['top']-7 < t['top'] < y and t['text'].isdigit()]
    require(max(ticks) == r['top_t'] and min(ticks) == 0, 'Tonnage axis')
    result = []
    for color, shift in [((.859, 0., .0667), 3/14), (.247, .5)]:
        bars = [obj for obj in page.rects if obj['non_stroking_color'] == color and
                x <= obj['x0'] and obj['x1'] <= frame['x1']+.001 and abs(obj['bottom']-y) < .12]
        xbars = np.array([o['x0'] for o in bars])
        # A second, clipped chart can reuse this vertical coordinate.
        n = next((j+1 for j in range(len(xbars)-1) if xbars[j+1] < xbars[j]), len(xbars))
        require(n == r['bars'], 'Wrong number of bars')
        step = frame['width']/r['slots']
        require(np.max(abs((xbars[:n]-x)/step-np.arange(n)-shift)) < .04, 'Month slot')
        result.append(np.array([z['height'] for z in bars[:n]])*max(ticks)/frame['height'])
    return *result, max(ticks)/frame['height']


def rate_series(page, r):
    words = page.extract_words()
    name = next(t for t in words if '月度开工率' in t['text'] and t['x0'] > 308)
    headers = [int(t['text']) for t in words if 312 < t['x0'] < 557 and
               name['top'] < t['top'] < name['top']+50 and re.fullmatch(r'20\d\d', t['text'])]
    axis = [w for w in page.lines if 318 < w['x0'] < 369 and abs(w['x1']-w['x0']) < .1 and
            name['top'] < w['top'] < name['top']+125 and w['height'] > 70]
    require(len(axis) == 1, 'Multiple percentage scales')
    y = axis[0]
    ticks = [int(t['text']) for t in words if y['x0']-28 < t['x0'] < y['x0']-1 and
             y['top']-7 < t['top'] < y['bottom'] and t['text'].isdigit()]
    paths = [w for w in page.curves if abs(w['x0']-y['x0']-8.7) < 1 and w['top'] >= y['top']
             and w['bottom'] <= y['bottom'] and len(w['pts']) <= 12]
    require(min(ticks) == 0 and max(ticks) == r['top_pct'] and len(headers) == len(paths) and
            headers == list(range(r['legend_first_year'], headers[-1]+1)), 'Percentage series')
    step = next(w['width']/12 for w in page.lines if w['width'] > 180 and
                abs(w['x0']-y['x0']) < .12 and abs(w['top']-y['bottom']) < .12)
    values = []
    for year, path in zip(headers, paths, strict=True):
        if year < 2023:
            continue
        for month, (x, h) in enumerate(path['pts']):
            require(abs(x-y['x0']-(month+.5)*step) < .15, 'Monthly line axis')
            values.append((y['bottom']-h)*max(ticks)/y['height'])
    require(len(values) == r['rate_months_since_2023'], 'Wrong line count')
    return np.array(values), max(ticks)/y['height']


def charts(site, ref):
    import pdfplumber
    out = {}
    for r in ref['charts']:
        p = site/r['file']
        release = r['issue']
        with pdfplumber.open(p, pages=sorted({r['page_CQ'], r['page_rate']})) as pdf:
            for page, fig, label in ((pdf.pages[0], r['fig_CQ'], '产能产量'),
                                     (pdf.pages[-1], r['fig_rate'], '开工率')):
                s = ''.join(page.extract_text().split())
                require('SMM' in s and f'图{fig}:中国碳酸锂月度{label}' in s, 'Chart label or source')
            k, q, unit = bars(pdf.pages[0], r)
            u, pct = rate_series(pdf.pages[-1], r)
        dates = months(r['first'], '2025-12')
        i = dates.index(PLAN['start'])
        require(dates[len(q)-1] <= release[:7], 'Unexpected future bar')
        n = min(len(q), dates.index(release[:7]))
        out[release] = dict(C=k[i:n], Q=q[i:n], rate=u, unit=unit, pct=pct, open_bar=len(q)-n)
    return out


def scope(survey_data, chart, point):
    q, u, lo, hi = survey_data
    c, y, r = chart['C'], chart['Q'], chart['rate']
    n, m, k = len(c), len(r), min(len(c), len(r))
    # Either axis endpoint and an ordinate may each move by 'point'.
    # The fraction (bottom-v)/(bottom-top) is monotone in all three.
    dt, du = 2*point*chart['unit'], 2*point*chart['pct']
    a, b = span(c, dt)
    samerate = span(r, du+.5)  # also allow a whole-point display rounded before charting
    total = q[0, :n]
    three = q[1:, :n].sum(0)
    implied3 = (q[1:, :n]*100/u[1:, :n]).sum(0)
    implied_all = total*100/u[0, :n]
    # Least possible required capacity if every residual tonne also needs
    # one separate unit of capacity. Do not count any tonne twice.
    needed = total-.5+(lo[1:, :n]-(q[1:, :n]-.5)).sum(0)
    low_r = 100*(y[:k]-dt)/b[:k]
    high_r = 100*(y[:k]+dt)/a[:k]
    chart_rate = 100*y[:k]/c[:k]
    agree = intersects(samerate, span(u[0, :m], .5))
    own = intersects((low_r, high_r), tuple(z[:k] for z in samerate))
    return dict(n=n, printed_rates=m, joint=k, open_bar_excluded=chart['open_bar'],
                tonne_err=dt, rate_err=du, same_output=hits(abs(y-total) <= dt+.5),
                three_output=hits(abs(y-three) <= dt+1.5), max_output_diff=float(max(abs(y-total))),
                rate_matches=hits(agree), rate_mismatch=[i for i in range(m) if not agree[i]],
                own_ratio=hits(own), own_agreement=np.where(own)[0].tolist(),
                median_abs_pp=float(np.median(abs(chart_rate-r[:k]))),
                three=hits(intersects((a,b), (lo[1:, :n].sum(0), hi[1:, :n].sum(0)))),
                all=hits(intersects((a,b), (lo[0, :n], hi[0, :n]))),
                enough_with_recycle=hits(b >= needed),
                max_three_pct=float(100*max(abs(implied3/c-1))),
                all_pct=[float(100*g(implied_all/c-1)) for g in (min, max)])


def clock_table(chart, raw):
    q, u, lo, hi = raw
    c = chart['C']
    require(len(c) == len(LEVELS), 'Calendar')
    dt = np.array([monthrange(*map(int,t.split('-')))[1] for t in LEVELS])
    dy = np.array([365+int(isleap(int(t[:4]))) for t in LEVELS])
    clocks = [np.ones(len(c)), dt/30, 12*dt/dy, 30/dt, dy/(12*dt)]
    report = []
    for point in PLAN['point_radius']:
        error = 2*point*chart['unit']
        for shift in PLAN['shifts']:
            # Compare the denominator in t to C(t+shift). Do not fill missing endpoints.
            i = np.arange(max(-shift, 0), len(c)-max(shift, 0))
            j = i+shift
            for clock, factor in zip(PLAN['clocks'], clocks, strict=True):
                for basis, L, H in [('all', lo[0], hi[0]), ('three', lo[1:].sum(0), hi[1:].sum(0))]:
                    low = L[i]/((c[j]+error)*factor[i])
                    high = H[i]/((c[j]-error)*factor[i])
                    report.append(dict(point=point, shift=shift, clock=clock, basis=basis, n=len(i),
                                       matched=hits((low <= 1) & (high >= 1)),
                                       factor_min=float(low.max()), factor_max=float(high.min()),
                                       days_strata_incompatible=sum(
                                           bool(max(low[dt[i] == d]) > min(high[dt[i] == d]))
                                           for d in np.unique(dt[i]))))
    return report


def years(chart, data, ref):
    q, u, lo, hi = data
    c = chart['C']
    out = {}
    for year, start in [(2023, 0), (2024, 12)]:
        idx = slice(start, start+12)
        annual = next(x for x in ref['annual'] if x['year'] == year and 'page' in x)
        review = next(x for x in ref['annual'] if x['year'] == year and 'page' not in x)
        b = q[:, idx]*100/u[:, idx]
        record = dict(annual_report_capacity=annual['capacity_10kt'],
                      annual_report_output=annual['output_10kt'], industry_output=review['output_10kt'],
                      survey_output=float(q[0, idx].sum()/1e4), chart_output=float(chart['Q'][idx].sum()/1e4))
        for label, z in [('chart', c[idx]), ('all', b[0]), ('three', b[1:].sum(0))]:
            record[label+'_sum'] = float(z.sum()/1e4)
            record[label+'_last_x12'] = float(12*z[-1]/1e4)
        if year == 2024:
            other = annual['december_smm_monthly_capacity_10kt']*1e4
            record['december_note'] = other/1e4
            record['december_chart_matches'] = [
                bool(abs(c[start+11]-other) <= 2*point*chart['unit']+50) for point in PLAN['point_radius']]
            record['december_three_matches'] = bool(intersects(span(other, 50),
                (lo[1:, start+11].sum(), hi[1:, start+11].sum())))
        out[str(year)] = record
    return out


def joint_bounds(quantity, rate, idle, capacity):
    """Eliminate a common latent q. For each K, all three q intervals must meet."""
    ql, qh = quantity
    l, h = rate
    dl, dh = idle
    kl, kh = capacity
    require(ql > 0 and ql <= qh and 0 < l < 1 and 0 < h < 1 and 0 <= dl <= dh,
            'Quantity bounds')
    if l > h:
        return np.inf, -np.inf
    # max(ql, l*K, K-dh) <= min(qh, h*K, K-dl)
    return max(kl, ql/h, ql+dl, dl/(1-l)), min(kh, qh/l, qh+dh, dh/(1-h))


def joint_check(raw, images, charts_by_date):
    """Use the same q and K in the quantity, rate, idle and chart inequalities."""
    c, s, t = images
    out, detail = [], []
    for tag, (q, u, _, _) in raw.items():
        for px in PLAN['pixel_radius']:
            for pt in PLAN['point_radius']:
                excluded, cross, last_fail = [], [], []
                for j, m in enumerate(LEVELS):
                    bounds = []
                    for i in range(3):
                        low, high = span(u[i+1, j], .5)
                        k, gap = (0., np.inf), (0., np.inf)
                        if j < 18:
                            if np.isfinite(c[i, j]):
                                k = span(c[i, j], px*50000/249)
                            if np.isfinite(s[i, j]):
                                l, h = span(100-s[i, j], px*100/185)
                                low, high = max(low, l), min(high, h)
                            if np.isfinite(t[i, j]):
                                gap = span(t[i, j], px*30000/185)
                        quantity = span(q[i+1, j], .5)
                        b = joint_bounds(quantity, (low/100, high/100), gap, k)
                        bounds.append(b)
                    L, H = np.array(bounds).T
                    individual = bool(np.all(L <= H))
                    target = [span(v['C'][j], 2*pt*v['unit']) for v in charts_by_date.values()
                              if j < len(v['C'])]
                    common = max(x[0] for x in target), min(x[1] for x in target)
                    last = target[-1]
                    def fits(window):
                        return individual and max(L.sum(), window[0]) <= min(H.sum(), window[1])
                    if not individual:
                        excluded.append(j)
                    if not fits(common):
                        cross.append(j)
                    if not fits(last):
                        last_fail.append(j)
                    detail.append(dict(base=tag, px=px, pt=pt, month=m, local=int(individual),
                                       matches_last=int(fits(last)), matches_all=int(fits(common)),
                                       reports=len(target), shared_band=int(common[0] <= common[1])))
                out.append(dict(base=tag, px=px, pt=pt, rejected_local=excluded,
                                rejected_latest=last_fail, rejected_common=cross))
    return out, detail


def by_version(charts_raw, data):
    record, detail = [], []
    for issue, chart in charts_raw.items():
        for rev, z in data.items():
            for point in PLAN['point_radius']:
                item = scope(z, chart, point)
                record.append(dict(issue=issue, base=rev, error_pt=point, **item))
        c, q, r = (chart[k] for k in ('C', 'Q', 'rate'))
        for j in range(max(len(c), len(r))):
            detail.append(dict(issue=issue, month=months('2023-01', '2025-09')[j],
                               C=c[j] if j < len(c) else '', Q=q[j] if j < len(q) else '',
                               rate=r[j] if j < len(r) else ''))
    return record, detail


def market_window(chart, raw, base):
    panel = obs.routes.setup.po.sp.sc.panel(base)
    n = len(chart['C'])
    require([x['month'] for x in panel[2:2+n]] == LEVELS, 'Price dates')
    ret = np.diff(np.log([float(x['monthly_spot'])/float(x['cpi']) for x in panel]))
    price, lag = ret[2:n+1], ret[1:n]
    q = raw[0]
    data = {}
    for key, y in [('all', q[0, :n]), ('three', q[1:, :n].sum(0))]:
        for point in PLAN['point_radius']:
            dc = 2*point*chart['unit']
            c = chart['C']
            # Compare independently plotted capacity directly. The composite y/c
            # is NEVER substituted for a reported operating rate.
            m = obs.compare(price, lag, y, y/c, y/(c+dc), y/(c-dc))
            score = obs.markets_witness(m)
            data[key+'_'+str(point)] = dict(moment=m, score=score)
    return data


def filters(source):
    meta = read(obs.lines.OUT)
    require(meta == read(source/'audit.json') and digest(source/'ir.csv') == meta['local_sha256']['ir.csv'],
            'Wrong linear experiment')
    start = obs.PLAN['first']
    end = start+len(LEVELS)-1
    require(months(*obs.PLAN['clock'])[start:end] == LEVELS[1:], 'Unaligned experiment')
    scores = []
    with (source/'ir.csv').open(encoding='utf-8-sig', newline='') as file:
        for i, row in enumerate(csv.DictReader(file)):
            require(int(row['id']) == i, 'Not all designs')
            a = np.array(json.loads(row['impulse']))
            x = obs.filters(a, start, end)
            stats = obs.scaled(x)
            c = (x-x.mean(1, keepdims=True)).reshape(len(x), -1, 3)
            scores.append(dict(id=i, now=stats['now_Q'], capacity=stats['K'], lag=stats['lag_Q'],
                               utilization=stats['R'], offset=stats['offset_K'],
                               psd_limit=obs.ceilings(c)['K']))
    require(len(scores) == len(meta['cases']) == 96, 'Missing experiment')
    positive = [item for item in scores if item['now'] > 0]
    return dict(n=len(scores), positive=len(positive), all=obs.ranges(scores),
                same_sign=obs.ranges(positive), start=start, end=end), scores


def validate(v):
    check_hashes(v, FILES)
    ref = read(REF)
    require(v['plan'] == PLAN and len(ref['charts']) == 7 and
            len(v['editions']) == 28 and len(v['clocks']) == 60 and len(v['route']) == 24, 'Scope')
    require(len(v['joint']) == 12, 'Common quantity check')
    for r in v['joint']:
        require(set(r['rejected_local']) <= set(r['rejected_latest']) <=
                set(r['rejected_common']) <= set(range(28)), 'Nested chart scopes')
    for r in v['route']:
        require(0 <= r['agree'] <= r['n'] <= 54 and sum(r['route_n']) == r['n']
                and sum(r['by_route']) == r['agree'], 'Raster points')
    for entry in v['editions']:
        require(entry['joint'] == min(entry['n'], entry['printed_rates']) and
                entry['rate_matches']+len(entry['rate_mismatch']) == entry['printed_rates']
                and len(entry['own_agreement']) == entry['own_ratio'] <= entry['joint']
                and all(0 <= entry[name] <= entry['n'] for name in
                        ('three', 'all', 'same_output', 'three_output', 'enough_with_recycle')),
                'Availability by release')
    for r in v['clocks']:
        require(0 <= r['matched'] <= r['n'] == len(LEVELS)-abs(r['shift']), 'Clock sample')
    require(v['filters']['n'] == 96 and v['filters']['end']-v['filters']['start'] == 27, 'Clock')
    for s in v['window'].values():
        require(s['moment']['n'] == 27, 'Complete sample')
        close(obs.markets_witness(s['moment'])['conservative'], s['score']['conservative'])
    return v


def run(base, site, source, out):
    private_directory(out)
    sig = fingerprints(FILES)
    obs.validate(read(obs.OUT))
    ref = read(REF)
    verify(site, ref)
    require([r['issue'] for r in ref['charts']] == sorted(set(x['issue'] for x in ref['charts'])),
            'Issue order')
    z = survey(base/'第一阶段_产业依据与方程检验/研究复核')
    images = process_images(site, ref['process'])
    process, points = process_audit(images, z)
    all_charts = charts(site, ref)
    versions, medium = by_version(all_charts, z)
    joint, proof = joint_check(z, images, all_charts)
    chart = all_charts['2025-08-03']
    records = clock_table(chart, z['latest'])
    controls, local = filters(source)
    review = validate(dict(plan=PLAN, sha256_lf=sig, route=process, editions=versions, joint=joint,
                           clocks=records, annual=years(chart, z['latest'], ref), filters=controls,
                           window=market_window(chart, z['latest'], base)))
    return finish(out, review, {'process.csv': points, 'reports.csv': medium, 'designs.csv': local, 'feasibility.csv': proof})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'site', 'source', 'out'):
        cli.add_argument('--'+name, required=True, type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    result = run(args.base, args.site, args.source, args.out)
    if args.publish:
        write_json(OUT, result)
    print(result['filters']['n'], result['filters']['positive'], result['editions'][-4])
