"""Compare two inventory surveys on a month key. Preserve article dates and chart uncertainty."""
import argparse
from pathlib import Path
import re
from urllib.parse import urljoin

import numpy as np

from . import plant_coverage as pc
from .record import (ROOT, VERIFY, check_hashes, digest, doc, finish, fingerprints, intake,
                     mapped, months, private_directory, read, require, rows, write_json)


REG = ROOT/'references/lc_evidence_survey_extension_20261225.json'
OUT = VERIFY/REG.name
LATE = VERIFY/'lc_evidence_late_overlap_20261225.json'
FILES = [REG, pc.REF, pc.OUT, Path(pc.__file__), LATE, doc('intake'), Path(__file__).resolve()]
OFFSET = [-1, 0, 1]  # SMM growth in t versus Mysteel growth in t + offset
EXACT = {'old_native': ('2024-06', '2025-08'), 'old_common': ('2024-07', '2025-07'),
         'extended_old': ('2024-06', '2025-08'), 'all_common': ('2024-03', '2025-09'),
         'all_native': ('2024-01', '2025-09'),
         'before': ('2024-03', '2024-05'), 'new_names': ('2025-04', '2025-09')}
EARLY = months('2023-08', '2024-03')
ANCHOR = months('2025-09', '2026-02')
PLAN = dict(offset=OFFSET, exact={k:list(v) for k,v in EXACT.items()},
            growth='log change, last observed SMM week vs article month of Mysteel',
            early=EARLY, editions=['2024-07', '2024-11'], pixels=[3, 6],
            short=EARLY[-4:], short_editions='all charts covering 2023-10 through 2024-04',
            late=ANCHOR[1:], common_late=ANCHOR[1:-1], separate_late=ANCHOR[2:-1], charts='interval only, never pooled')
TABLES = ['late.csv', 'articles.csv', 'weekly_last.csv', 'disagreement.csv', 'pairs.csv']


def shift(m, k):
    return str(np.datetime64(m, 'M')+k)


def source(folder, rec):
    file = folder/rec['file']
    require(file.stat().st_size == rec['bytes'] and digest(file) == rec['sha256'], 'Source '+file.name)
    return file


def articles(base, raw):
    from bs4 import BeautifulSoup
    from PIL import Image

    reg = read(REG)
    listed = set()
    for index in reg['discovery']:
        html = BeautifulSoup(source(raw, index).read_bytes(), 'html.parser')
        listed.update(a.get('href') for a in html.select('a'))
    legacy = read(pc.REF)['monthly']
    old = base/'排产时点_20261220/库存口径'
    saved = mapped(rows(old/'正式/monthly.csv', read(pc.OUT)['local_sha256']['monthly.csv']), 'month')
    dates, values, charts = [], {}, {}
    for m in months('2024-01', '2026-02'):
        if m in legacy:
            folder, rec = old/'原件', legacy[m]
        else:
            folder, rec = raw, reg['monthly'][m]
            require(rec['url'] in listed, 'Inventory index')
        h = BeautifulSoup(source(folder, rec).read_bytes(), 'html.parser')
        text = h.select_one('#article-content')
        body = re.sub(r'\s+', '', text.get_text('', strip=True))
        year, month = map(int, m.split('-'))
        pattern = rf"{year}年0?{month}月，中国{rec['label']}碳酸锂月度库存量为(\d+)吨"
        hits = re.findall(pattern, body)
        when = rec['seen_label']
        require(len(hits) == 1 and when in h.get_text(' ', strip=True) and when[:7] > m and
                h.title.get_text(strip=True) == rec['title'] and '环比' not in body.split('资讯编辑')[0],
                'Article date, wording or newly supplied revision')
        values[m] = int(hits[0])
        if m in saved:
            require(values[m] == int(saved[m]['text']), 'Original article series changed')
        dates.append(dict(month=m, stock_mysteel=values[m], published=when, source_url=rec['url'],
                          sha256=rec['sha256']))
        c = rec['chart']
        require(urljoin(rec['url'], text.select_one('img')['src']) == c['url'], 'Chart link')
        with Image.open(source(folder, c)) as image:
            heights = pc.bars(np.asarray(image.convert('RGB')))
        charts[m] = dict(zip(months(c['first_month'], m), heights, strict=True))
    return dates, values, charts


def chart_audit(charts, text):
    """Compare the growth implied by adjoining bars against the two monthly texts."""
    axis = read(REG)['monthly']
    ledger = []
    for edition, bars in charts.items():
        base, top, span = axis.get(edition, {}).get('chart', {}).get('positive_axis', [0., 1., 1.])
        offset = base*span/(top-base)
        for right, h in bars.items():
            left = shift(right, -1)
            if left not in bars:
                continue
            # A nonzero lower axis requires an additive offset before taking ratios.
            pad = 3.*(1+base/(top-base))
            a, b = bars[left]+offset, h+offset
            lo, hi = (b-pad)/(a+pad), (b+pad)/(a-pad)
            known = left in text and right in text
            conflict = known and (lo > (text[right]+.5)/(text[left]-.5) or
                                  hi < (text[right]-.5)/(text[left]+.5))
            ledger.append(dict(edition=edition, left=left, right=right, lower=lo, upper=hi,
                               text_pair=known, conflict=conflict))
    return ledger


def growth(x, dates):
    return np.array([np.log(x[t]/x[shift(t, -1)]) for t in dates])


def vector(v):
    return v-np.mean(v)


def corr(x, y):
    a, b = vector(x), vector(y)
    require(min(np.linalg.norm(a), np.linalg.norm(b)) > 1.e-12, 'Constant path')
    return float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def exact(smm, steel):
    data, report = [], {}
    for name, (start, end) in EXACT.items():
        report[name] = []
        for k in OFFSET:
            dates = months(start, end)
            if name == 'old_native':
                dates = [t for t in dates if start <= shift(t, k) <= end]
            if name == 'all_native':
                dates = [t for t in dates if shift(t, k-1) in steel and shift(t, k) in steel]
            other = [shift(t, k) for t in dates]
            x, y = growth(smm, dates), growth(steel, other)
            # Adjacent changes share a level. Omit all pairs touching one calendar month.
            omit = []
            for m in months(min(dates[0], other[0]), max(dates[-1], other[-1])):
                keep = [i for i, (a, b) in enumerate(zip(dates, other))
                        if m not in (a, b, shift(a, -1), shift(b, -1))]
                if len(keep) >= 3:
                    omit.append(corr(x[keep], y[keep]))
            report[name].append(dict(n=len(x), r=corr(x, y), remove_month=[min(omit),max(omit)] if omit else []))
            for i, m in enumerate(dates):
                data.append(dict(sample=name, offset=k, smm=m, steel=other[i], x=x[i], y=y[i]))
    return report, data


def synchronized_deletion(pairs):
    # All three columns retain the SAME t's after omitting each calendar month.
    frame = {(u['smm'],u['offset']): (u['x'],u['y']) for u in pairs if u['sample'] == 'all_common'}
    target = months(*EXACT['all_common'])
    margins = []
    for m in months(shift(target[0], -2), shift(target[-1], 1)):
        keep = [t for t in target if not shift(t, -2) <= m <= shift(t, 1)]
        r = [corr(*np.asarray([frame[t,k] for t in keep]).T) for k in OFFSET]
        margins.append([r[0]-r[1], r[0]-r[2]])
    a = np.asarray(margins)
    return dict(trials=len(a), higher=(a>0).sum(0).tolist(), minimum=a.min(0).tolist(), maximum=a.max(0).tolist())


def interval(fixed, low, high, mid):
    """Bound Pearson r over a box of uncertain *levels*, preserving shared endpoints.

    The numerator is linear in log levels. A projected norm gives a lower
    bound for the denominator. Its maximum is attained at a corner.
    """
    low, high, mid = np.log(np.array([low, high, mid], dtype=float))
    require(len(low) == len(fixed)+1 and len(low) <= 12 and
            np.all(low <= mid) and np.all(mid <= high), 'Reading bounds')
    def linear(w):
        coeff = np.r_[0., w]-np.r_[w, 0.]
        return float(np.minimum(coeff*low, coeff*high).sum()), float(np.maximum(coeff*low, coeff*high).sum())
    def unit(x):
        x = vector(x)
        require(np.linalg.norm(x) > 1.e-12, 'Flat interval reference')
        return x/np.linalg.norm(x)
    v = np.diff(mid)
    a, b = linear(unit(fixed))
    dmin = max(0., linear(unit(v))[0])
    masks = np.arange(2**len(low))[:, None] >> np.arange(len(low)) & 1
    changes = np.diff(np.where(masks, high, low), axis=1)
    dmax = np.max(np.linalg.norm(changes-changes.mean(1, keepdims=True), axis=1))
    lo = a/dmax if a >= 0 else (a/dmin if dmin else -1.)
    hi = b/dmax if b <= 0 else (b/dmin if dmin else 1.)
    return dict(mid=corr(fixed, v), lower=float(max(-1., lo)), upper=float(min(1., hi)),
                nonflat=bool(dmin > 0.))


def interval_reports(smm, steel, charts, late):
    report = []
    eligible = [m for m, bars in charts.items() if '2023-10' in bars and '2024-04' in bars]
    for target, editions, pads in [(EARLY, PLAN['editions'], PLAN['pixels']),
                                   (PLAN['short'], eligible, [3])]:
        for issue in editions:
            for pad in pads:
                tested = []
                for k in OFFSET:
                    dates = months(shift(target[0], k-1), shift(target[-1], k))
                    h = np.array([charts[issue][m] for m in dates])
                    tested.append(interval(growth(smm, target), h-pad, h+pad, h))
                report.append(dict(edition=issue, pad=pad, n=len(target), bounds=tested))
    for scope in ['late', 'common_late', 'separate_late']:
        target = PLAN[scope]
        entries = [late[m] for m in months(shift(target[0], -1), target[-1])]
        box = [[float(v['chart_'+k]) for v in entries] for k in ('lo', 'hi', 'mid')]
        tested = []
        for k in OFFSET:
            if shift(target[-1], k) not in steel:
                tested.append(None)
            else:
                tested.append(interval(growth(steel, [shift(t, k) for t in target]), *box))
        report.append(dict(edition=scope, pad=None, n=len(target), bounds=tested))
    return report


def build(base, raw, output):
    private_directory(output)
    dates, steel, charts = articles(base, raw)
    d = chart_audit(charts, steel)
    early_ratio = [u for u in d if u['right'] == '2023-11' and u['edition'] >= '2024-04']
    revision = dict(above=[u['edition'] for u in early_ratio if u['lower'] > 1.],
                    below=[u['edition'] for u in early_ratio if u['upper'] < 1.])
    smm = {}
    for u in intake(base/'第一阶段_产业依据与方程检验/研究复核', 'lc_inventory.csv'):
        key = u['date'][:7]
        if key not in smm or smm[key]['date'] < u['date']:
            smm[key] = u
    require(sorted(smm) == months('2023-06', '2025-09'), 'Weekly original')
    last = {m:float(smm[m]['smelter_t']) for m in smm}
    prior = base/'排产时点_20261220/库存口径/正式/monthly.csv'
    for r in rows(prior, read(pc.OUT)['local_sha256']['monthly.csv']):
        require(last[r['month']] == float(r['book']) and smm[r['month']]['date'] == r['book_date'],
                'Week aggregation')
    late = mapped(rows(base/'改期与市场_20261225/后期核验A/levels.csv',
                       read(LATE)['local_sha256']['levels.csv']), 'month')
    require(list(late) == ANCHOR and float(late[ANCHOR[0]]['stock_mysteel']) == steel[ANCHOR[0]] and
            all(not late[m]['stock_smm'] and not late[m]['stock_mysteel'] for m in ANCHOR[1:]),
            'Later observations must remain separate')
    exact_report, pairs = exact(last, steel)
    disagreement = sorted({r['right'] for r in d if r['conflict']})
    stamp = [r['month'] for r in dates if r['published'][2:10].replace('-', '') != r['source_url'].split('/')[4][:6]]
    record = dict(sha256_lf=fingerprints(FILES), plan=PLAN, original_levels=len(set(last) & set(steel)), articles=len(dates),
                  new_articles=len(read(REG)['monthly']), url_date_mismatch=stamp,
                  adjacent_conflicts=disagreement, conflicts=sum(r['conflict'] for r in d),
                  november_revision=revision,
                  distinct_pair_count=len({(u['smm'],u['steel']) for u in pairs}),
                  exact=exact_report, synchronized=synchronized_deletion(pairs),
                  intervals=interval_reports(last, steel, charts, late))
    tables = [dates[-6:], dates, [dict(month=m, date=u['date'], stock_smm=u['smelter_t'])
                                  for m, u in sorted(smm.items())], d, pairs]
    return finish(output, record, dict(zip(TABLES, tables, strict=True)))


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and (v['articles'],v['new_articles'],v['original_levels']) == (26,9,21) and
            v['distinct_pair_count'] == 60 and set(v['local_sha256']) == set(TABLES) and
            all(re.fullmatch('[0-9a-f]{64}', h) for h in v['local_sha256'].values()), 'Survey scope')
    require(v['conflicts'] == 66 and v['adjacent_conflicts'] == months('2024-05', '2024-09') and
            len(v['url_date_mismatch']) == 7, 'Article and chart checks')
    x = v['exact']
    sizes = {'old_native':[14,15,14], 'all_native':[19,20,21]}
    require(set(x) == set(EXACT), 'Windows')
    for k, limits in EXACT.items():
        require([r['n'] for r in x[k]] == sizes.get(k, [len(months(*limits))]*3) and
                all(-1. <= r['r'] <= 1. for r in x[k]), 'Pair coverage')
    require(x['all_native'][0] == x['all_common'][0] and x['old_native'][1] == x['extended_old'][1] and
            v['synchronized']['trials'] == 22 and v['synchronized']['higher'] == [19,12], 'Shared dates')
    inter = v['intervals']
    require(len(inter) == 27 and [r['n'] for r in inter] == [8]*4+[4]*20+[5,4,3] and
            [r['edition'] for r in inter[-3:]] == ['late','common_late','separate_late'], 'Chart windows')
    rev = v['november_revision']
    require(len(rev['above']) == 14 and len(rev['below']) == 6 and
            sorted(rev['above']+rev['below']) == [r['edition'] for r in inter[4:-3]], 'Chart vintages')
    for r in inter:
        require(len(r['bounds']) == 3, 'Offsets')
        for k, b in zip(OFFSET, r['bounds']):
            require((b is None) == (r['edition']=='late' and k==1), 'No extra forward month')
            if b is not None:
                require(-1. <= b['lower'] <= b['mid'] <= b['upper'] <= 1. and
                        (b['nonflat'] or (b['lower'],b['upper']) == (-1.,1.)), 'Interval')
    return v


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ['base', 'raw', 'out']:
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    summary = validate(build(args.base, args.raw, args.out))
    if args.publish:
        write_json(OUT, summary)
    print(summary['articles'], summary['original_levels'], summary['local_sha256']['late.csv'])
