"""Portable receipt checks and independent read-back of the protected local calendar."""
import csv
from pathlib import Path
import sys
import unittest

from scripts.lc_evidence import emp_steel as st


class Steel(unittest.TestCase):
    def test_cover(self):
        v = st.validate(st.read(st.OUT))
        c = v['coverage']
        self.assertEqual(sum(a['n'] for a in c['studies'].values()),181)
        self.assertEqual(sum(c['evidence'].values()),335)
        self.assertEqual(c['evidence'][st.DIRECT]+c['evidence'][st.LOGIN]-c['screened'],9)
        self.assertEqual(v['new']['before_quote'],5)
        self.assertEqual(v['new']['preceding_stock'],0)
        self.assertEqual(v['new']['pairs']-v['new']['open_pair'],3)
        self.assertEqual(v['columns'],266)

    def test_failure(self):
        v = st.read(st.OUT)
        v['joint_extension'] = 1
        with self.assertRaises(ValueError):
            st.validate(v)

    def test_no_replacement(self):
        def source(key):
            return [{'统计月':'2026-09','发布时点':'x','来源':'z','数量吨':'72',
                     '证据':st.CROSS,'复核来源':'2026-12-22'}]
        tab = {'2026-09':dict(stock='',published='x',url='z')}
        result,counts = st.align_inventory(source,{},tab)
        self.assertEqual(counts,{'secondary_only':1})
        self.assertEqual(result['2026-09']['i_t'],'')
        self.assertEqual(result['2026-09']['i_later_t'],'72')
        tab['2026-09']['stock'] = '71'
        with self.assertRaises(ValueError):
            st.align_inventory(source,{},tab)


def replay(study,out):
    v = st.validate(st.read(st.OUT))
    def load(path):
        with path.open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    old = load(out.parent/'216联合A/calendar.csv')
    new = load(out/'calendar.csv')
    check = unittest.TestCase()
    for f,sha in v['local_sha256'].items():
        check.assertEqual(st.digest(out/f),sha)
    check.assertEqual([{k:r[k] for k in old[0]} for r in new[:len(old)]],old)
    check.assertTrue(all(not r[k] for r in new[len(old):] for k in old[0] if k!='month'))
    table = {r['month']:r for r in new}
    folder = study/'钢联补充_20261225/研究表'
    forecast = load(folder/'碳酸锂产量与排产.csv')
    for r in forecast:
        t = table[r['统计月']]
        u = table[r['下月']]
        check.assertEqual(t['supp_q_t'],r['调研产量吨'])
        check.assertEqual(u['supp_plan_t'],r['下月计划吨'])
        check.assertEqual(u['supp_plan_time'],r['发布时点'])
        if u['supp_q_t']:
            check.assertEqual(int(u['supp_gap_t']),int(u['supp_q_t'])-int(r['下月计划吨']))
    check.assertFalse(table['2026-12']['supp_q_t'])
    for r in load(folder/'冶炼厂月库存.csv'):
        a = table[r['统计月']]
        check.assertTrue(bool(a['supp_i_t'])!=bool(a['supp_i_later_t']))
        check.assertEqual(a['supp_i_t'] or a['supp_i_later_t'],r['数量吨'])
    print('Prior cells',len(old)*len(old[0]),'plans',len(forecast),'inventory',12)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        replay(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
