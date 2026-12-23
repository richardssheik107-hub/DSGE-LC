"""Verify full-history counts and separately recalculate interior terminal cases."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import terminal_census as tc
from scripts.lc_evidence.record import digest,read,require
from tests import test_lc_joint_read as verify
from tests.test_lc_high_read import euler, near


class Census(unittest.TestCase):
    def test_enumeration(self):
        v = tc.validate(read(tc.OUT))
        rows = [r for job in v['jobs'].values() for r in job['rows'].values()]
        self.assertEqual(len(rows),52)
        self.assertEqual(sum(a['n'] for a in rows),212992)
        self.assertTrue(all(a['corner_gap']<1.e-12 for a in rows))
        self.assertTrue(all(a['fail'][0]>=8 and a['fail'][1]>=8 for a in rows))

    def test_history_order(self):
        ids = np.arange(4096)
        expected = np.zeros_like(ids)
        for j in [256,16,1]:
            expected = 8*expected+(ids//j%16)//2
        np.testing.assert_array_equal(tc.rr.ea.groups(3),expected)
        self.assertTrue((np.bincount(expected)==8).all())


def local(base,folder):
    audit = tc.collect(folder)
    require(audit==read(tc.OUT),'Census signatures')
    home = base/'高库存持续降载_20261223'
    fixed = np.array([16*16*2+16*6+4,16*16*13+16*7+12,16*16*6+16*5+10,16*16+16*11+2])
    total = 0
    for key,job in audit['jobs'].items():
        role,sign = key.split('_')
        m,_ = tc.rr.ot.c.load(base/'夜间推进_20261223',tc.rr.hs.PLAN['roles'][role])
        with np.load(folder/key/'values.npz',allow_pickle=False) as data:
            require(data.files==list(job['rows']),'Archives')
            for name,module,file in [('D',tc.rr,'joint.npz'),('E',tc.tt.fr,'funding.npz')]:
                src = home/('高库存求解'+name)/key/file
                require(digest(src)==read(module.OUT)['jobs'][key]['policy'],'Numerical inputs')
                with np.load(src,allow_pickle=False) as d:
                    for tag,rec in job['rows'].items():
                        if not tag.startswith(name+'_'):
                            continue
                        a = data[tag]
                        require(a.shape==(4096,3) and np.isfinite(a).all(),'Enumeration')
                        total += len(a)
                        near(a.min(0),rec['minimum'])
                        near(a.max(0),rec['peak'])
                        near(np.median(a,axis=0),rec['median'])
                        near(np.count_nonzero(a>1.e-8,axis=0),rec['fail'])
                        require(np.count_nonzero(a.max(1)>1.e-8)==rec['any'],'Union')
                        # Check four ordinary histories plus every exception to the dominant
                        # pattern, including any futures failure anywhere in the full tree.
                        exceptions = np.flatnonzero((a[:,0]<=1.e-8)|(a[:,1]<=1.e-8)|(a[:,2]>1.e-8))
                        interior = np.union1d(fixed,exceptions)
                        case = tag[2:]
                        i = int(case[1])
                        x = np.tile(m.base,(len(interior),1))
                        x[:,:4] += m.eps[int(sign)]*m.p.shock_scales
                        x[:,18] += verify.STOCK[i]*m.c0.q
                        if name=='E':
                            x[:,12:14] += np.array([-1.,1.])*.36*m.c0.q*m.c0.spot
                        rank = np.zeros(len(x),dtype=int)
                        limit = verify.SHOCK if case.endswith('joint3') else verify.CONTROL
                        for t,j in enumerate([256,16,1]):
                            v = d[case][(8**t-1)//7+rank]
                            z = tc.rr.ot.operating(m,x,v,*limit)
                            sign_index = interior//j%16
                            rank = 8*rank+sign_index//2
                            x = m.successors(x,z)[np.arange(len(x)),sign_index]
                        prefix = 'i'+str(i) if name=='E' else 'curve'+str(i)+(
                            '_half' if case.endswith('half_step') else '_main')
                        bank = [d[prefix+'_'+s] for s in ['state','value','slope','square']]
                        z = verify.polynomial(m,x,[b[0] for b in bank])
                        y = m.successors(x,z)
                        f = verify.polynomial(m,y.reshape(-1,27),[b[1] for b in bank])
                        raw = euler(m,x,z,f)
                        for j,family in enumerate(tc.FIELDS):
                            expected = np.maximum.reduce([abs(b) for label,b in raw.items()
                                                          if label.startswith(family)])
                            near(expected,a[interior,j],1.e-12)
                            require(np.array_equal(expected>1.e-8,a[interior,j]>1.e-8),'Gate')
                        if len(exceptions):
                            full = tc.rr.hr.ca.audit(m,x,z,y,f)
                            for j,family in enumerate(tc.FIELDS):
                                native = np.array([max(abs(v) for k,v in item['raw'].items()
                                                       if k.startswith(family)) for item in full])
                                near(native,a[interior,j],1.e-12)
                                require(np.array_equal(native>1.e-8,a[interior,j]>1.e-8),'Native')
        print(key,'checked')
    require(total==212992,'Every history')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
