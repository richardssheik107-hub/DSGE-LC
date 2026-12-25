"""Portable field dictionary audit with optional authorized table cross-check."""
import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
from pathlib import Path
import re
import unittest

from scripts import archive_lc_fields as a


class FieldDictionary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = a.verify()
        cls.idx = {r['field']:r for r in cls.info}

    def test_names_and_sources(self):
        self.assertEqual(len(self.idx),266)
        self.assertEqual([int(r['position']) for r in self.info],list(range(1,267)))
        self.assertEqual(list(Counter(r['section'] for r in self.info).values()),[32,20,42,4,120,17,31])
        for r in self.info:
            self.assertRegex(r['field'],r'^[a-z][a-z0-9_]*$')
            self.assertRegex(r['label'],r'[\u4e00-\u9fff]')
            self.assertTrue(all(r[k] for k in a.DEFS))
            self.assertNotRegex(' '.join(r.values()),r'://|[A-Za-z]:[\\/]|[\\]|@|[0-9a-f]{40}')
            self.assertFalse(any(v.startswith(('=','+','-','@')) for v in r.values()))

    def test_public_anchors(self):
        coverage = a.rows(a.CAT/'month_coverage.csv')
        for alias,k in [('inputs','inputs_primary_t'),('cost_proxies','inputs_mica_cny_t'),
                        ('market','market_spot'),('wind_216','p216_lc_battery_wind_count'),
                        ('plan','supp_plan_t'),('actual','supp_q_t')]:
            months = [v['month'] for v in coverage if v[alias]]
            rec = self.idx[k]
            self.assertEqual((len(months),months[0],months[-1]),
                             (int(rec['covered']),rec['covered_first'],rec['covered_last']))
        self.assertEqual([r['field'] for r in self.info if r['nonempty']=='0'],['routes_recycle_pct'])
        self.assertEqual(self.idx['market_basis']['unit'],'自然对数')
        self.assertEqual(self.idx['supp_i_later_t']['nonempty'],'3')
        self.assertEqual(self.idx['supp_i_t']['nonempty'],'13')
        self.assertEqual(self.idx['supp_i_time']['nonempty'],'16')

    def test_no_equity_and_no_fake_observations(self):
        self.assertFalse(any('ganfeng' in k for k in self.idx))
        for k,r in self.idx.items():
            if k.startswith('p216_') and k.endswith('_thin'):
                self.assertEqual(r['nonempty'],'259')
                self.assertEqual(r['covered'],self.idx[k[:-5]+'_mean']['nonempty'])
        rec = self.idx['p216_lc_xj_wind_mean']
        self.assertEqual(rec['internal_empty'],'16')
        self.assertEqual(self.idx['p216_lioh_xj_wind_last']['internal_empty'],'17')
        self.assertEqual(self.idx['p216_lc_battery_wind_partial']['covered'],'112')
        self.assertEqual(self.idx['p216_battery_industrial_atk_low']['unit'],'元/吨')
        self.assertEqual(self.idx['has_market']['nonempty'],'78')
        self.assertEqual(self.idx['has_market']['covered'],'26')

    def test_zero_and_empty_are_distinct(self):
        calendar = [dict(month='2025-0'+str(i),has_inputs=q,role=q) for i,q in
                    enumerate(['0','','1','0'],1)]
        z = a.describe(self.idx['has_inputs'],calendar)
        self.assertEqual((z['nonempty'],z['internal_empty'],z['covered']),('3','1','1'))
        self.assertEqual(a.describe(self.idx['role'],calendar)['covered'],'3')
        self.assertEqual(z['covered_first'],'2025-03')
        self.assertEqual(z['last_month'],'2025-04')

    def test_reject_changes(self):
        changed = [r.copy() for r in self.info]
        changed[-1]['timing'] = '无时点'
        with self.assertRaises(ValueError):
            a.validate(changed)
        with self.assertRaises(ValueError):
            a.unique_month([dict(month='2026-01'),dict(month='2026-03')])
        with self.assertRaises(ValueError):
            a.build(a.ROOT,a.CAT)

    def test_full_markdown_index(self):
        text = (a.CAT/'fields.md').read_text('utf8')
        self.assertEqual(re.findall(r'^\|\d+\|.([a-z][a-z0-9_]+).\|',text,re.M),list(self.idx))
        self.assertNotRegex(text,r'https?://|[A-Za-z]:[\\/]|[0-9a-f]{40}')


def independent(folder):
    """Compute coverage from raw CSV positions, independently of the main column builder."""
    summary = a.rows(a.CAT/'fields.csv')
    [asset] = [r for r in a.rows(folder/'private_tables.csv')
               if r['source']=='emp_steel' and r['file']=='calendar.csv']
    table = folder/asset['asset']
    a.require(sha256(table.read_bytes()).hexdigest()==asset['sha256'],'Calendar digest')
    with table.open(encoding='utf-8-sig',newline='') as f:
        grid = csv.reader(f)
        header = next(grid)
        cells = list(grid)
    a.require(header==[r['field'] for r in summary] and len(cells)==264,'Independent dimensions')
    dates = [date.fromisoformat(r[0]+'-01') for r in cells]
    for ix,r in enumerate(summary):
        name = header[ix]
        seen = [j for j,row in enumerate(cells) if len(row[ix])]
        a.require(len(seen)==int(r['nonempty']),'Nonempty')
        if seen:
            a.require(dates[min(seen)].strftime('%Y-%m')==r['first_month'] and
                      dates[max(seen)].strftime('%Y-%m')==r['last_month'] and
                      max(seen)-min(seen)+1-len(seen)==int(r['internal_empty']),'Limits')
        if name.startswith('has_'):
            covered = [j for j in seen if cells[j][ix]=='1']
        elif name.startswith('p216_') and name.endswith(('_partial','_thin','_count')):
            mean = header.index(name.rsplit('_',1)[0]+'_mean')
            covered = [j for j in seen if cells[j][mean]!='']
        elif name.startswith('p216_') and name.endswith('_days'):
            amount = header.index(name[:-5]+'_difference')
            covered = [j for j in seen if cells[j][amount]!='']
        else:
            covered = seen
        a.require(len(covered)==int(r['covered']),'Independent coverage count')
        if covered:
            a.require(r['covered_first']==cells[min(covered)][0] and
                      r['covered_last']==cells[max(covered)][0],'Independent coverage endpoints')
    print('Local positions and coverage verified',len(summary))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    args = p.parse_args()
    a.verify(args.archive)
    independent(args.archive)
