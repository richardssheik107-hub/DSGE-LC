"""Portable algebra checks; raw-table witness reconstruction only with an authorized local archive."""
import argparse
from collections import defaultdict
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import stock_branch as sb
from scripts.lc_evidence.record import read, require, rows


class Checks(unittest.TestCase):
    def test_upper_bound_and_attainment(self):
        # Pick the ratio of previous working stock to a unit shipment. No spot
        # delivery and no unused early stock attain both simultaneous equalities.
        for f in np.linspace(0.,.25,19):
            i = .25*(1-f)
            self.assertLessEqual(i+f, .4375+1.e-14)
            self.assertLessEqual(f/.25, 1.)
        x0 = (.25+.75*.25)/.99
        self.assertAlmostEqual(sb.ceiling(x0,.2,1-.99*x0+.2),.4375)

    def test_release(self):
        v = sb.validate(read(sb.OUT))
        a=v['results']['all']['0']
        self.assertEqual((a['calendar_forced'],a['independent']['forced']),(12,9))
        self.assertGreater(a['by_route']['any_min']['value'],6*v['panel_peak'])
        self.assertLess(a['by_route']['any_wait']['value'],a['by_route']['seller_wait']['value'])
        self.assertAlmostEqual(a['independent']['difference'],a['by_route']['two_active']['value'])
        self.assertAlmostEqual(a['independent']['scale_upper'],a['by_route']['active_scale']['weight'])

    def test_labels(self):
        v = read(sb.OUT)
        v['results']['all']['0']['aggregate']['any_min']['value']=0.
        with self.assertRaises(ValueError):
            sb.validate(v)


def local(base,folder):
    v=sb.validate(read(sb.OUT))
    require(read(folder/'audit.json')==v, 'Archive')
    grp=defaultdict(list)
    for r in rows(folder/'witness.csv',v['local_sha256']['witness.csv']):
        grp[r['window'],int(r['shift']),r['rule'],r['case']].append(r)
    gaps=[]
    for window,span in sb.WINDOWS.items():
        for shift in sb.PLAN['shifts']:
            z=sb.data(base,shift,*span)
            for label in ('aggregate','by_route'):
                for name,(branch,book,span0,obj) in sb.QUESTIONS.items():
                    series=grp[window,shift,label,name]
                    require([r['month'] for r in series]==z['months'],'Months')
                    def col(k):
                        return np.array([float(r[k]) for r in series])
                    y,q,i,f,b,c = (col(k) for k in ('reported','output','free','early','custody','new'))
                    k=float(series[0]['coverage'])
                    level=v['results'][window][str(shift)][label][name]['value']
                    prev=np.r_[float(series[0]['prior']),c[:-1]]
                    L=.75*c+.25*prev
                    first=.75*prev[0]
                    batch=f+.75*np.r_[first,L[:-1]]
                    spot=q[1:]+.99*i[:-1]-batch[1:]-i[1:]
                    leaving=spot+L[:-1]
                    urge=.25*(spot+.75*L[:-1])-.99*i[:-1]
                    np.testing.assert_allclose(.99*f,.25*L,atol=1.e-7)
                    np.testing.assert_allclose(y,i+f+b,atol=1.e-7)
                    np.testing.assert_allclose(leaving,q[1:]+.99*(y-b)[:-1]-(y-b)[1:],atol=1.e-7)
                    lo,hi=k*z['N'].T
                    checks = [min(spot),min(q-batch),min(leaving+b[:-1]-b[1:]),min(q-z['q'][:,0]),
                              min(z['q'][:,1]-q),min(i),min(f),min(b),min(c),min(prev)]
                    if span0:
                        checks.append(min(leaving-b[1:]))
                    else:
                        checks.append(-max(abs(b)))
                    if branch=='active':
                        checks.append(min(urge))
                    elif branch=='switch_panel':
                        checks.append(min(q*v['panel_peak']-i))
                    if label=='by_route':
                        checks.append((z['cap']-batch[:,None]*np.array([.3,.1,.1])).min())
                    if book!='single':
                        bottom=i+.5*f if book=='seller' else i
                        top=dict(partial=i+f,seller=bottom,wide=y)[book]
                        err=level if obj=='gap' else 0.
                        checks.extend([min(hi+err-bottom),min(top+err-lo)])
                    require(min(checks)>-1.e-7,'Inventory or delivery arithmetic')
                    prob,_=sb.program(z,branch,book,span0,v['panel_peak'],label=='by_route',obj,obj=='scale')
                    cost,mat,rhs,eq,d=prob
                    sol=linprog(cost,A_ub=mat,b_ub=rhs,A_eq=eq,b_eq=d,bounds=(0,None),method='highs-ipm')
                    require(sol.success,sol.message)
                    gaps.append(abs(sol.fun-level))
    require(len(gaps)==len(grp)==312 and max(gaps)<1.e-7,'Independent optimizer')
    print('Local witnesses:',len(grp),'IPM max gap:',max(gaps))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',type=Path,nargs=2)
    o=p.parse_args()
    if o.local:
        local(*o.local)
    else:
        unittest.main()
