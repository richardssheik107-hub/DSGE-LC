"""Portable checks plus all private path identities reconstructed from upper survey prefixes."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import supply_duration as sd
from scripts.lc_evidence.record import digest, read, rows


class Bounds(unittest.TestCase):
    def test_portable(self):
        audit = sd.validate(read(sd.OUT))
        for group in audit['cases'].values():
            for clock in sd.PLAN['clocks']:
                d = group[clock]
                for case,cut in [('preserve',1),('draw',3)]:
                    for lag,row in d[case].items():
                        self.assertEqual(row['late'],256 if int(lag)>=cut else 0)
                        self.assertEqual(row['within'],256-row['late'])
                self.assertLess(d['draw']['0']['less_imports'][2],
                                d['preserve']['0']['most_favourable'][0])

    def test_prefix_program(self):
        # Inventory nonnegative at every date. A late delivery cannot cover an earlier deficit.
        needs = np.array([[-3.,5.,1.],[-1.,-2.,-1.],[1.,3.,4.],[0.,0.,5.]])
        for lag in range(4):
            imports = np.array([4.,5.,9.,6.])
            a,b = sd.available(imports,np.zeros(4),np.ones(3),lag)
            np.testing.assert_array_equal(a,b)
            arrival = np.array(([0.]*lag+[1.,5.,2.])[:3])
            np.testing.assert_array_equal(a,np.cumsum(arrival))
            for need,f in zip(needs,sd.fraction(needs,a),strict=True):
                matrix = np.column_stack((-arrival,np.eye(3)-np.eye(3,k=-1)))
                lp = linprog([1,0,0,0],A_eq=matrix,b_eq=-np.diff(np.r_[0.,need]))
                if lp.success:
                    self.assertAlmostEqual(f,lp.fun)
                else:
                    self.assertEqual(lp.status,2)
                    self.assertTrue(np.isinf(f))
        with self.assertRaises(ValueError):
            sd.available(np.array([4.,3.,8.,6.]),np.zeros(4),np.ones(3),0)

    def test_rounding(self):
        # The eligibility maximum uses the same low June reading in all months.
        d = np.array([31/30,31/30,1.])
        values = np.array([50.,75.,65.,80.])
        half = np.array([.5,1.,1.,1.])
        from itertools import product
        corners = np.array([values+half*x for x in product((-1,1),repeat=4)])
        total = np.cumsum(corners[:,1:]-corners[:,[0]]*d,axis=1)
        lo,hi = sd.available(values,half,d,0)
        np.testing.assert_allclose(lo,total.min(0))
        np.testing.assert_allclose(hi,total.max(0))


def local(base,out):
    audit = sd.validate(read(sd.OUT))
    assert read(out/'audit.json')==audit
    src = base/'高库存持续降载_20261223/降载证据A'
    for key,x in audit['sources'].items():
        assert digest(src/(key+('.pdf' if x['pages'] else '.html')))==x['sha256']
    def table(name):
        return rows(out/name,audit['local_sha256'][name])
    project = {r['fiscal']:r for r in table('project.csv')}
    assert len(project)==7
    a,b,c = [project[k] for k in ['3Q25','4Q25','1Q26']]
    value = -sum(int(x['net_t']) for x in (a,b))/sum(int(x['production_t']) for x in (a,b))
    np.testing.assert_allclose(value,audit['greenbushes']['opening_floor_vs_h1'])
    assert int(b['net_t'])<0<int(c['net_t'])
    imports = table('imports.csv')
    inputs = sd.la.validate(read(sd.la.OUT))
    upper = rows(base/'库存产线_20261223/设备核对B/materials.csv',inputs['local_sha256']['materials.csv'])
    v = {(x['role'],x['clock'],x['path'],x['date']):(float(x['high']),float(x['initial']))
         for x in upper if x['route']=='sc'}
    q = sd.la.panel(base)[0][-4:,0]
    detail = table('scenarios.csv')
    assert len(detail)==2*2*256*2*4
    seen = set()
    for row in detail:
        role,clock,path,case,lag = (row[k] for k in ('role','clock','path','stock','lag'))
        key = (role,clock,path,case,lag)
        assert key not in seen
        seen.add(key)
        demand,flows = 0.,0.
        pool = [0.,0.]
        required = [0.,0.]
        for t,m in enumerate(sd.PLAN['months'][1:],1):
            hi,initial = v[role,clock,path,m]
            demand += q[t]-5.
            flows = (sum(q[1:t+1]+5.)/(q[0]-5.)-hi)*(q[0]+5.)
            need = demand-flows-(initial*(q[0]+5.) if case=='draw' else 0.)
            assert abs(need-float(row[('jul_need','aug_need','sep_need')[t-1]]))<1.e-7
            j = t-int(lag)
            for z,sign in enumerate([1.,-1.]):
                if j>0:
                    factor = 31./30 if j<3 and clock=='daily' else 1.
                    pool[z] += (float(imports[j]['lce_t'])+sign*float(imports[j]['half_t'])
                                -factor*(float(imports[0]['lce_t'])-sign*float(imports[0]['half_t'])))
                if need>0.:
                    required[z] = max(required[z],need/pool[z] if pool[z]>0 else np.inf)
        for z,field in enumerate(['more','less']):
            if np.isinf(required[z]):
                assert row[field]=='' and row['late']=='1'
            else:
                assert row['late']=='0' and abs(required[z]-float(row[field]))<1.e-10
    print('Verified all',len(seen),'path scenarios from upper prefixes and source digests.')


if __name__=='__main__':
    if '--local' in sys.argv:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
