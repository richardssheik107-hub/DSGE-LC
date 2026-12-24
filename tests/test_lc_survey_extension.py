"""Independent calendar, archive, leave-month-out and interval checks for section 246."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import median
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import survey_extension as se
from scripts.lc_evidence.record import digest, intake, mapped, months, read, require, rows


def near(a, b):
    np.testing.assert_allclose(a, b, atol=1.e-11, rtol=0., equal_nan=False)


def box_check(fixed, lo, hi, mid, b):
    # Vertex and interior evaluations check the analytic enclosure, not just a point estimate.
    points = np.array(list(product(*zip(lo, hi))))
    rnd = np.random.default_rng(202612250246).uniform(lo, hi, (100, len(lo)))
    y = np.diff(np.log(np.vstack([mid, points, rnd])), axis=1)
    y -= y.mean(axis=1, keepdims=True)
    x = fixed-np.mean(fixed)
    r = (y@x)/(np.linalg.norm(y, axis=1)*np.linalg.norm(x))
    near(r[0], b['mid'])
    require(r.min() >= b['lower']-1.e-11 and r.max() <= b['upper']+1.e-11, 'Box bounds')


class Surveys(unittest.TestCase):
    def test_archive(self):
        v = se.validate(read(se.OUT))
        self.assertEqual(len(read(se.REG)['monthly']), 9)
        self.assertEqual([round(r['r'], 3) for r in v['exact']['old_native']], [.684, .199, .304])
        self.assertEqual([round(r['r'], 3) for r in v['exact']['all_common']], [.564, .425, .538])
        early = [u['bounds'][0] for u in v['intervals'][4:-3]]
        self.assertEqual((sum(b['lower']>0 for b in early),sum(b['upper']<0 for b in early)), (5,6))
        self.assertEqual(v['intervals'][-3]['bounds'][2], None)
        for change in (lambda u:u['exact']['old_native'][0].update(n=15),
                       lambda u:u['intervals'][0]['bounds'][0].update(lower=2.),
                       lambda u:u['intervals'][-3]['bounds'].__setitem__(2, early[0])):
            broken = deepcopy(v)
            change(broken)
            self.assertRaises(ValueError, se.validate, broken)

    def test_corners(self):
        mid = np.array([18., 28., 21., 20., 33., 35.])
        for dy in (np.diff(np.log(mid)), np.arange(5.), -np.arange(5.)):
            lo, hi = mid-.8, mid+.5
            box_check(dy, lo, hi, mid, se.interval(dy, lo, hi, mid))
            b = se.interval(dy, lo*20, hi*20, mid*20)
            box_check(dy, lo, hi, mid, b)


def private(base, raw, out):
    from bs4 import BeautifulSoup
    from PIL import Image

    v = se.validate(read(se.OUT))
    require(v == read(out/'audit.json'), 'Report identity')
    data = {k:rows(out/k, sha) for k, sha in v['local_sha256'].items()}
    reg = read(se.REG)['monthly']
    all_pages = {**read(se.pc.REF)['monthly'], **reg}
    require(data['articles.csv'][-6:] == data['late.csv'] and
            [u['month'] for u in data['articles.csv']] == months('2024-01','2026-02'), 'Calendar')
    steel, bars = {}, {}
    for rec in data['articles.csv']:
        t = rec['month']
        folder = raw if t in reg else base/'排产时点_20261220/库存口径/原件'
        ref = all_pages[t]
        file = folder/ref['file']
        require(ref['sha256'] == digest(file) == rec['sha256'] and ref['url'] == rec['source_url'],
                'Article identity')
        html = BeautifulSoup(file.read_bytes(), 'html.parser')
        article = ''.join(html.find(id='article-content').stripped_strings)
        require(re.findall(r'库存量为\s*(\d+)\s*吨', article) == [rec['stock_mysteel']] and
                rec['published'] in html.get_text(' ', strip=True), 'Text and publication date')
        steel[t] = float(rec['stock_mysteel'])
        chart = ref['chart']
        p = folder/chart['file']
        require(digest(p) == chart['sha256'], 'Chart identity')
        # A single center column can shift by 1–2 pixels. Check against the archived median rule.
        with Image.open(p) as im:
            r, g, b = np.asarray(im.convert('RGB')).transpose(2,0,1)
        height = ((r > 135) & (g < 65) & (b < 65)).sum(axis=0)
        starts, ends = np.where(np.diff(np.r_[0, (height>=18).astype(int), 0]) != 0)[0].reshape(-1,2).T
        h = [int(median(height[a:b].tolist())) for a,b in zip(starts, ends)]
        if t in v['november_revision']['above']+v['november_revision']['below']:
            require(max(abs(height[(a+b)//2]-y) for a,b,y in zip(starts,ends,h))<=3, 'Pixel agreement')
        bars[t] = dict(zip(months(chart['first_month'], t), h, strict=True))

    smm = {}
    raw_weeks = intake(base/'第一阶段_产业依据与方程检验/研究复核', 'lc_inventory.csv')
    for m in months('2023-06','2025-09'):
        batch = [u for u in raw_weeks if u['date'].startswith(m)]
        row = max(batch, key=lambda u:u['date'])
        smm[m] = float(row['smelter_t'])
        check = mapped(data['weekly_last.csv'], 'month')[m]
        require(row['date'] == check['date'] and smm[m] == float(check['stock_smm']), 'Month end')

    old = read(se.VERIFY/'lc_evidence_market_joint_20261223.json')
    calendar = rows(base/'续期联合_20261223/市场核验B/calendar.csv', old['local_sha256']['calendar.csv'])
    require(len(calendar) == 204 and all(smm[r['month']] == float(r['smm']) and
            steel[r['month']] == float(r['mysteel']) for r in calendar), 'Section 207 overlap')
    require([u['published'][:10] for u in data['late.csv'][-2:]] == ['2026-03-04']*2,
            'Two issues sharing a date')

    def differences(levels):
        return dict(zip(sorted(levels)[1:], np.diff(np.log([levels[m] for m in sorted(levels)]))))
    x, y = differences(smm), differences(steel)
    pairs = data['pairs.csv']
    keys = set()
    for sample, report in v['exact'].items():
        for offset, item in zip([-1,0,1], report):
            a = [u for u in pairs if u['sample']==sample and int(u['offset'])==offset]
            dates = months(*v['plan']['exact'][sample])
            hits = [(t, str(np.datetime64(t)+offset)) for t in dates]
            hits = [(t,m) for t,m in hits if m in y and (sample!='old_native' or m in dates)]
            keys.update(hits)
            require([(u['smm'],u['steel']) for u in a] == hits and len(hits) == item['n'], 'Pair support')
            values = np.array([[x[t],y[m]] for t,m in hits])
            near(values, [[float(u['x']),float(u['y'])] for u in a])
            near(np.corrcoef(values.T)[0,1], item['r'])
            omit = []
            for m in months('2023-12','2025-10'):
                keep = [i for i,pair in enumerate(hits) if not {m,str(np.datetime64(m)+1)}.intersection(pair)]
                if len(keep) >= 3 and len(keep)<len(hits):
                    omit.append(np.corrcoef(values[keep].T)[0,1])
            near(item['remove_month'], [min(omit),max(omit)] if omit else [])
    require(len(keys) == 60 and len(pairs) == sum(r['n'] for k in v['exact'].values() for r in k),
            'Duplicate count')
    shared = []
    for m in months('2024-01','2025-10'):
        keep = [t for t in months('2024-03','2025-09') if int((np.datetime64(t)-np.datetime64(m)) /
                np.timedelta64(1,'M')) not in (-1,0,1,2)]
        r = [np.corrcoef([x[t] for t in keep],[y[str(np.datetime64(t)+k)] for t in keep])[0,1]
             for k in (-1,0,1)]
        shared.append([r[0]-r[1],r[0]-r[2]])
    near(np.min(shared,0), v['synchronized']['minimum'])
    near(np.max(shared,0), v['synchronized']['maximum'])
    near((np.array(shared)>0).sum(0), v['synchronized']['higher'])

    late = mapped(rows(base/'改期与市场_20261225/后期核验A/levels.csv',
                       read(se.LATE)['local_sha256']['levels.csv']), 'month')
    for u in v['intervals']:
        name, pad = u['edition'], u['pad']
        for k, b in zip([-1,0,1], u['bounds']):
            if b is None:
                continue
            if pad is None:
                dates = v['plan'][name]
                f = [y[str(np.datetime64(m)+k)] for m in dates]
                point_months = [str(np.datetime64(dates[0])-1)] + dates
                box = [[float(late[m]['chart_'+s]) for m in point_months] for s in ('lo','hi','mid')]
            else:
                dates = months('2023-08' if u['n']==8 else '2023-12', '2024-03')
                f = [x[m] for m in dates]
                point_months = [str(np.datetime64(dates[0])-1)] + dates
                mid = np.array([bars[name][str(np.datetime64(m)+k)] for m in point_months])
                box = [mid-pad, mid+pad, mid]
            box_check(np.array(f), *box, b)
    print('26 articles, 60 distinct pairs, 22 shared deletions and 80 interval checks')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        private(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
