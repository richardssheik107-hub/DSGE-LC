"""#439. Synthetic geometry and independent local review of every released count."""
import argparse
from copy import deepcopy
from math import hypot, log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_parent_support as s
from scripts.lc_evidence.record import read, rows, require


def boundary(z):
    """Andrew monotone chains in place of Qhull."""
    u = sorted(set(map(tuple,z)))
    def side(src):
        seq = []
        for x,y in src:
            while len(seq)>=2:
                (a,b),(c,d) = seq[-2:]
                if (c-a)*(y-b)>(d-b)*(x-a):
                    break
                seq.pop()
            seq.append((x,y))
        return seq[:-1]
    return side(u)+side(reversed(u))


def minimum(shape,target):
    """Signed supporting lines, with a separate check of all vertices."""
    x,y = target
    inside = True
    best = min(hypot(x-p,y-q) for p,q in shape)
    for (a,b),(c,d) in zip(shape,shape[1:]+shape[:1],strict=True):
        u,v = c-a,d-b
        cross = u*(y-b)-v*(x-a)
        inside &= cross>=-1e-14
        if 0.<u*(x-a)+v*(y-b)<u*u+v*v:
            best = min(best,abs(cross)/hypot(u,v))
    return 0. if inside else best


class ParentSupport(unittest.TestCase):
    def test_rectangle_can_fail(self):
        p = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,0.]])
        y = np.array([[.8,.8],[.2,.2],[.5,.5],[2.,-1.],[0.,0.]])
        g = s.geometry(p,y)
        np.testing.assert_allclose(g['d'],[.6/np.sqrt(2),0.,0.,np.sqrt(2.),0.],atol=1.e-12)
        self.assertTrue(np.all(g['box'][0]==0.))
        self.assertGreater(g['near'][1],0.)
        with self.assertRaises(ValueError):
            s.certify(p,y[0],np.array([0,1,2]),np.array([1.,0.,0.]))
        with self.assertRaises(ValueError):
            s.certify(p,y[0],np.array([0,1,2]),np.array([-.6,.8,.8]))

    def test_segments_and_singletons(self):
        g = s.geometry(np.array([[1.,2.],[.5,1.],[0.,0.]]),np.array([[0.,1.],[2.,2.]]))
        np.testing.assert_allclose(g['d'],[1./np.sqrt(5),1.],atol=1.e-12)
        g = s.geometry(np.array([[0.,1.]]),np.array([[4.,4.]]))
        self.assertAlmostEqual(g['d'][0],5.)

    def test_alternative_hull(self):
        random = np.random.default_rng(439)
        z,y = random.normal(size=(128,2)),random.normal(size=(91,2))*2
        ref = boundary(z)
        np.testing.assert_allclose(s.geometry(z,y)['d'],[minimum(ref,i) for i in y],atol=1.e-12)

    def test_clock(self):
        strip = []
        for j,date in enumerate(['2024-07',*s.months(*s.P['calendar'])]):
            strip.append(dict(month=date,day=date+'-14',rank='10',code0=str(j),code1=str(j+1),
                              code2=str(j+2),close1=j+2.,settle1=j+2.,spot=j+3.,wind=j+3.))
        issues = [dict(target=d['month'],forecast=d['month']+('-14' if i==8 else '-10'),
                       planned=5.,prior=4.) for i,d in enumerate(strip[1:])]
        y = s.clock(issues,strip)
        self.assertEqual(len(y),22)
        self.assertAlmostEqual(y[0]['spot_close'],log(2/3))
        strip[-1]['close1'] = 1234.
        self.assertEqual(s.clock(issues,strip),y)
        issues[-1]['forecast'] = strip[-1]['day']
        with self.assertRaises(ValueError):
            s.clock(issues,strip)

    def test_release(self):
        r = s.validate(read(s.OUT))
        self.assertEqual(len(r['panels']),56)
        for i in (0,6):
            bad = deepcopy(r)
            bad['panels'][i]['windows']['early']['outside'] += 1
            with self.assertRaises(ValueError):
                s.validate(bad)


def load(root,name,module):
    manifest = read(module.OUT)
    require(read(root/'audit.json')==manifest,'Evidence version')
    return rows(root/name,manifest['local_sha256'][name])


def audit(study,folder):
    """Use version B, daily archives and #437's own unmodified reconstruction ledger."""
    source = read(s.OUT)
    home = study/'实据校核_20261225'
    raw = load(folder,'coordinates.csv',s)
    index = {(r['method'],r['quote'],r['case'],r['month']):r for r in raw}
    require(len(index)==len(raw)==56*22,'Unique rows')
    curves = {v['month']:v for v in load(home/'曲线B','strip.csv',s.q.market.curve)
              if v['rank']=='10'}
    plans = [v for v in load(home/'排产B','issues.csv',s.q.market.plan)
             if '2024-08'<=v['target']<='2026-06' and v['forecast'][:10]<curves[v['target']]['day']]
    dated = {(v['case'],v['method'],v['month']):v for v in
             load(home/'信息映射B','diagnostics.csv',s.q) if v['early']=='1'}
    prior = {k:v for k,v in zip(sorted(curves)[1:],sorted(curves)[:-1],strict=True)
             if '2024-08'<=k<='2026-06'}
    require(len(prior)==23 and len(plans)==22,'Unchanged dates')
    points = {}
    for key in s.P['cases']:
        lines = load(home/'内生排产B',key,s.q.inner)
        points[key] = np.array([[float(row[col]) for col in ('schedule','physical','lag_basis')]
                                for row in lines])
    points['pooled'] = np.vstack(list(points.values()))
    checks,maximum = 0,0.
    for group in source['panels']:
        mode,tag,case = (group[t] for t in ('method','quote','case'))
        coord = points[case][:,[int(mode=='physical'),2]]
        scaled = coord*np.array([20.,40.])
        polygon = boundary(scaled)
        spot,quote = tag.split('_')
        items = []
        for v in plans:
            date = v['target']
            row = index[mode,tag,case,date]
            earlier = curves[prior[date]]
            y = np.array([log(float(v['planned']))-log(float(v['prior'])),
                          log(float(earlier[quote+'1']))-log(float(earlier[spot]))])
            u = y*np.array([20.,40.])
            require(earlier['day']==row['prior_day'] and earlier['day']<v['forecast'][:10]
                    <row['quote_day']==curves[date]['day'],'Announcement timing')
            # Alternative hull and radial support, independent of all saved vertex ids.
            gap = minimum(polygon,u)
            dx = np.hypot(*(scaled-u).T)
            maximum = max(maximum,abs(float(row['hull_distance'])-gap))
            require(abs(float(row['nearest_distance'])-dx.min())<1.e-10 and maximum<1.e-10,
                    'Independent finite and convex bounds')
            def vector(prefix):
                return np.array([float(row[prefix+'_'+c]) for c in ('plan','lag')])
            uhat = sum(float(row['weight'+str(i)])*coord[int(row['vertex'+str(i)])] for i in range(3))
            np.testing.assert_allclose(uhat,vector('hull'),rtol=0.,atol=1.e-12)
            if case!='pooled':
                w = np.exp(-np.square(dx)/2)
                prod = w@coord/w.sum()
                np.testing.assert_allclose(prod,vector('kernel'),rtol=0.,atol=1.e-12)
                if tag=='spot_close':
                    r = dated[case,'physical_both' if mode=='physical' else 'both',date]
                    np.testing.assert_allclose(prod,[float(r[mode]),float(r['lag_basis'])],rtol=0.,atol=1.e-12)
            outside = (y<coord.min(0)-1.e-10)|(y>coord.max(0)+1.e-10)
            items.append([int(gap>1.e-9),float(gap**2),int(outside.any()),float(dx.min()**2),
                          int(gap>1.+1.e-9)])
            checks += 1
        for key,panel in group['windows'].items():
            by = np.asarray(items)[{'early':slice(None),'initial':slice(13),'extension':slice(13,None)}[key]]
            np.testing.assert_allclose(by.mean(0),[panel['outside']/len(by),panel['hull']['distance']**2,
                panel['box_out']/len(by),panel['nearest']['distance']**2,panel['outside_one']/len(by)],
                rtol=0.,atol=1.e-11)
    print('Local coordinate pairs:',checks,'maximum hull distance discrepancy:',maximum)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--local',type=Path)
    a,rest = p.parse_known_args()
    if a.local:
        audit(a.study,a.local)
    else:
        unittest.main(argv=[__file__,*rest])
