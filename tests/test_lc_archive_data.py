"""Portable archive audit. No access to licensed series required."""
from collections import Counter
import unittest
from scripts import archive_lc_data as a
from scripts import archive_lc_catalog as catalog


class DataArchive(unittest.TestCase):
    def test_public(self):
        catalog.verify()
        files, additions = catalog.split(a.inventory())
        self.assertEqual([v['records'] for v in additions], [55, 23, 16])
        self.assertTrue(all(v['source'] == 'source_register' for v in additions))
        self.assertEqual(len(files),len({v['path'] for v in files}))
        c = Counter(v['source'] for v in files)
        self.assertEqual([c[k] for k in ('schema','source_register','audit_or_diagnostic','model_output')],
                         [6,3,26,3])
        for v in files + additions:
            self.assertFalse(any(s in v['path'] for s in ('local_only','licensed','processed')))

    def test_versions_fail_closed(self):
        rows = a.inventory()
        for suffix in ('_20261227.csv', '_20261216.csv'):
            bad = [dict(v) for v in rows]
            next(v for v in bad if v['path'].endswith(suffix))['sha256_lf'] = '0'*64
            with self.assertRaises(ValueError):
                catalog.split(bad)
        for invalid in [rows[1:], rows + [rows[0]], rows + [dict(rows[0], path='unknown.csv')]]:
            with self.assertRaises(ValueError):
                catalog.split(invalid)

    def test_separation(self):
        rows = a.records(a.PUBLIC/'month_coverage.csv')
        by = {r['month']:r for r in rows}
        self.assertEqual(by['2026-07']['wind_216'],'partial')
        self.assertEqual(by['2026-07']['primary_routes'],'extension')
        self.assertFalse(by['2026-07']['market'])
        self.assertFalse(by['2026-08']['primary_routes'])
        self.assertFalse(by['2026-12']['actual'])
        self.assertEqual(by['2026-12']['plan'],'manual')
        self.assertEqual(sum(bool(r['plan'] and r['actual']) for r in rows),16)
        self.assertEqual(sum(bool(r['rank10_future'] and r['market']) for r in rows),26)
        self.assertEqual(set(by['2026-06'])-{'month'},set('inputs cost_proxies primary_routes market '
                         'wind_216 rank10_future plan actual stock'.split()))

    def test_survey_windows(self):
        a.verify_surveys()
        s = {r['专题']:r for r in a.records(a.SURVEY)}
        sea = s['澳矿发运至中国']
        self.assertEqual([sea[k] for k in ('统计起点','统计终点','非七天发运期')],
                         ['2026-06-22','2026-12-20','2'])
        cost = s['分工艺即期成本利润']
        self.assertEqual((cost['记录数'],cost['不同统计期']),('42','23'))
        self.assertEqual(s['碳酸锂月耗用']['正文筛选项'],'3')
        for k in ('碳酸锂产量与排产','磷酸铁锂产量与计划'):
            self.assertEqual([s[k][f] for f in ('统计终点','计划末月')],['2026-11','2026-12'])
        self.assertEqual([sum(int(x[f]) for x in s.values()) for f in ('长表数值项','正文筛选项')],
                         [335,179])

    def test_local_list(self):
        rows = a.records(a.PUBLIC/'private_tables.csv')
        self.assertEqual(len(rows),51)
        self.assertEqual(len(set(v['asset'].split('/')[0] for v in rows)),9)
        self.assertEqual(len([v for v in rows if v['source']=='steel_v1']),24)
        self.assertEqual([(r['records'],r['columns']) for r in rows if
                          r['asset'].startswith('07_') and r['file']=='calendar.csv'],
                         [('78','97'),('259','235'),('264','266')])
        official = a.read(a.OFFICIAL/'raw_manifest.json')
        self.assertEqual(sum(r['status']=='HTTP_200_EMPTY' for r in official),46)
        self.assertEqual(len(official),341)
        self.assertEqual(a.file_sha(a.OFFICIAL/'raw_manifest.json',True),
                         a.read(a.PUBLIC/'receipts.json')['official']['sha256_lf'])
