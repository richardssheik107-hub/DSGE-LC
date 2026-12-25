"""Portable signature checks and a separate column-by-column local reconstruction."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import emp_calendar as cal, emp_anchor as a
from scripts.lc_evidence.record import VERIFY, read, require, rows, digest, months


def independent(root,out):
    v = cal.validate(read(cal.OUT))
    require(v==read(out/'audit.json'),'Summary')
    values = rows(out/'calendar.csv',v['local_sha256']['calendar.csv'])
    require([r['month'] for r in values]==months('2020-01','2026-06'),'One row per month')
    checks = 0
    for key,name in [('inputs','inputs.csv'),('routes','routes.csv'),('market','monthly.csv')]:
        path,sha,first,last = cal.PLAN['tables'][key]
        ref = read(VERIFY/f'lc_evidence_emp_{key}_20261225.json')
        require(ref['local_sha256'][name]==sha==digest(root/path),'Link '+key)
        actual = {r['month']:r for r in rows(root/path)}
        require(list(actual)==months(first,last),'Dates')
        columns = list(actual[first])
        for r in values:
            t = r['month']
            present = t in actual
            require(bool(int(r['has_'+key]))==present,'Coverage')
            for field in columns:
                if field!='month':
                    require(r[key+'_'+field]==actual.get(t,{}).get(field,''),'Field '+field)
                    checks += 1
    require([r['month'] for r in values if r['vintage_gap']=='1']==['2024-06'],'Vintages')
    checks_by_month = [r['month'] for r in values if r['inputs_cost_spodumene_cny_t']
                       and r['inputs_cost_lepidolite_cny_t'] and r['market_close']
                       and r['routes_primary_t']]
    require(checks_by_month==months('2024-05','2025-09'),'Overlapping observations')
    require(a.verify_source()==v['origin'],'Recompute training weights')
    print(checks,'cells verified across',len(values),'months')


class Calendar(unittest.TestCase):
    def test_certificate(self):
        v = cal.validate(read(cal.OUT))
        self.assertEqual(v['shares'],a.PLAN['shares'])
        self.assertEqual(v['joint_pairs'],16)

    def test_vintage_must_not_disappear(self):
        for k,x in [('different_route_tonnes',[]),('aligned_pairs',15),('joint',26)]:
            v = deepcopy(read(cal.OUT))
            v[k] = x
            with self.assertRaises(ValueError):
                cal.validate(v)

    def test_factory(self):
        base = a.ja.Joint(dict(s=4,label='separate'))
        for name in a.NAMES:
            m = a.Empirical(a.spec(name))
            np.testing.assert_allclose(m.other+m.mix*m.ded,m.shares,rtol=0.,atol=1.e-14)
            self.assertAlmostEqual(m.ded+m.other@m.expo,1.)
            self.assertTrue(np.all(m.other>0.))
            self.assertTrue(np.array_equal(base.eps,m.eps))
            self.assertEqual(base.p,m.p)
            self.assertTrue(np.array_equal(base.center,m.center))
            q = m.recover(m.center[None],m.positive_anchor[None],np.zeros((1,3)))
            observed = np.array([q['q_'+k][0] for k in cal.ROUTES])/m.c0.q
            np.testing.assert_allclose(observed,m.shares,rtol=0.,atol=1e-13)

    def test_legacy_factory(self):
        a.Empirical(a.spec('rock'))
        base = a.ja.Joint(dict(s=4,label='separate'))
        np.testing.assert_array_equal(base.shares,[.4,.35,.25])
        np.testing.assert_array_equal(base.expo,np.ones(3))

    def test_months(self):
        for seq in ([0.],[-1.],[1,np.nan]):
            with self.assertRaises(ValueError):
                cal.positive(seq)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(*map(Path,sys.argv[2:]))
    else:
        unittest.main()

