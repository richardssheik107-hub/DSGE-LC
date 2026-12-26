"""Public checks plus an independent local regex audit of all 181 HTML files."""
import csv
from datetime import datetime
import hashlib
from pathlib import Path
import re
import sys
import unittest

from scripts.lc_evidence import delivery_clock as clock


class TestTimes(unittest.TestCase):
    def test_receipt(self):
        report = clock.verify()
        self.assertEqual(set(report),{'version','sha256','sha256_lf','counts'})
        a,b,c,d = (report['counts'][key] for key in clock.P['slices'])
        self.assertEqual(a['published'],dict(missing=19,same_minute=142,same_day=8,different_day=12))
        self.assertEqual(a['modified']['different_day'],36)
        self.assertEqual([x['shifted_months'] for x in (a,b,c,d)],[23,17,0,0])
        self.assertEqual([x['published']['same_minute'] for x in (c,d)],[24,22])
        self.assertEqual([x['meta_is_modified'] for x in (a,b,c,d)],[162,102,24,22])

    def test_missing_not_imputed(self):
        times = clock.article(b'<span class="publish-time">2025-06-12 10:20</span>')
        self.assertEqual(times,('2025-06-12 10:20','','',''))
        result = clock.compare(*times,'2025-06-19')
        self.assertEqual(result['conservative'],'2025-06-19 23:59:59')
        self.assertEqual(result['pub_check'],'missing')
        self.assertEqual(result['mod_check'],'missing')
        self.assertEqual(result['first_seen_verified'],0)

    def test_later_metadata(self):
        html = b'''<span class="publish-time">2025-06-29 17:12</span>
        <meta name="publish" content="published at 2025-07-02 10:13:21 from unknown"/>
        <script type="application/ld+json">{"@graph":[{"@type":"NewsArticle",
        "datePublished":"2025-06-29T09:12:59Z","dateModified":"2025-06-30T16:00:00Z"}]}</script>'''
        a = clock.compare(*clock.article(html),'2025-06-29')
        self.assertEqual((a['pub_check'],a['mod_check']),('same_minute','different_day'))
        self.assertEqual(a['conservative'],'2025-07-02 10:13:21')
        self.assertEqual(clock.tag('2025-01-01 13:12','2025-01-01 13:13:00'),'same_day')
        with self.assertRaises(ValueError):
            clock.ts('2026-03-01T14:23:02')
        with self.assertRaises(ValueError):
            clock.article(html+html)


def local(study):
    check = unittest.TestCase()
    first = clock.inputs(study)
    check.assertEqual(first,clock.inputs(study,'B'))
    src = study/'钢联补充_20261225'
    folder = study/clock.ARCHIVE
    def read(f):
        with f.open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    paths = {r['来源']:r for r in read(src/'研究表/抓取索引.csv')}
    review = src/'登录页复核_20261225晚'
    selected = {r['来源'] for r in read(review/'正文筛选表.csv')}
    upgrade = {r['来源'] for r in read(review/'登录正文数值.csv')}
    check.assertEqual(set(first),{r['来源'] for r in read(review/'全量数值长表.csv')})
    check.assertEqual(len(first),181)
    for suffix in 'AB':
        out = folder/('披露时点'+suffix)
        check.assertEqual({p.name for p in out.iterdir()},{'audit.json','clocks.csv'})
        check.assertEqual((out/'audit.json').read_bytes(),clock.OUT.read_bytes())
    for url,r in first.items():
        item = paths[url]
        file = (src/item['本地相对路径']).resolve()
        check.assertEqual(file.parent,(src/'原始资料').resolve())
        content = file.read_bytes()
        check.assertEqual(hashlib.sha256(content).hexdigest(),r['html_sha256'])
        h = content.decode('utf8')
        displayed = re.findall(r'<span[^>]*\bpublish-time\b[^>]*>\s*([0-9 :\-]{16})',h)
        check.assertEqual(displayed,[r['shown']])
        meta = set(re.findall(r'name="publish"\s+content="published at ([0-9 :\-]{19})',h))
        check.assertEqual(meta,{r['meta']})
        for tag,field in [('datePublished','published'),('dateModified','modified')]:
            vals = re.findall('"'+tag+r'"\s*:\s*"([^"]+)"',h)
            check.assertLessEqual(len(vals),1)
            if vals:
                check.assertTrue(vals[0].endswith('+08:00'))
            value = vals[0][:19].replace('T',' ') if vals else ''
            check.assertEqual(r[field],value)
        url_day = datetime.strptime(url.split('/')[-2][:6],'%y%m%d').date().isoformat()
        check.assertEqual(url_day,r['url_day'])
        latest = max([r[k][:10] for k in ('shown','modified','published','meta')]+[url_day])
        check.assertEqual(r['safe_day'],latest)
        check.assertEqual((int(r['screened']),int(r['upgraded'])),(url in selected,url in upgrade))
        check.assertEqual(r['capture'],item['采集时刻'][:19].replace('T',' '))
        check.assertNotIn('数值',r)
    for row in read(review/'全量数值长表.csv'):
        r = first[row['来源']]
        check.assertEqual(r['plan_month' if row['指标']=='下月计划吨' else 'period'],row['统计期'])
        check.assertEqual(r['end'],row['区间终日'])
        check.assertEqual(r['topic'],row['数据表'])
    for name,counts in [('磷酸铁锂产量与计划',[11,10]),('碳酸锂产量与排产',[4,3])]:
        sample = [r for r in first.values() if r['topic']==name]
        check.assertEqual(len(sample),11)
        check.assertEqual([sum(r[k][:7]<r['plan_month'] for r in sample)
                           for k in ('shown','safe_day')],counts)
    print('181 articles, 335 indicator clocks, two archives independently checked')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
