"""Independent timing, correlation and conditional-rank checks. No licensed inputs required by unittest."""
from itertools import permutations, product
from math import fsum, log, sqrt
from pathlib import Path
from statistics import correlation, mean
import unittest

import numpy as np

from scripts.lc_evidence import revision_clock as rc
from scripts.lc_evidence.record import close, digest, mapped, read, require, rows


def repeat(folder):
    """Independent arithmetic on an authorized audit directory. Run explicitly, not by unittest."""
    root = Path(folder)
    rec = read(root/'audit.json')
    for name,sha in rec['local_sha256'].items():
        require(digest(root/name)==sha,'Private file')
    chronology = rows(root/'versions.csv')
    volume = mapped(rows(root/'quantities.csv'),'month')
    d = [r for r in rows(root/'markets.csv') if r['action']=='second']
    bars = [r for r in rows(root/'minutes.csv') if r['action']=='second']
    require([v['month'] for v in d]==[t['month'] for t in bars]==rc.PAIRS,'Months')
    x,who = [],[]
    counts = []
    for m in rc.PAIRS:
        dated = sorted((v['stamp'],v['source'],float(v['daily'])) for v in chronology if v['month']==m)
        t,a,value = dated[0]
        u,_,next_value = next(r for r in dated if r[1]!=a)
        require(t<u<min(volume[m]['smm_at'],volume[m]['steel_at']),'Report ordering')
        x.append(next_value-value)
        who.append(a)
        close(x[-1],float(volume[m]['gap']),1.e-10)
    y = []
    for i,r in enumerate(d):
        require(r['lead_date1']<r['cross_date0']<r['event'][:10]<r['cross_date1']<r['after_date0']
                and (i==0 or d[i-1]['after_date1']<r['lead_date0']),'Overlap')
        def direction(w):
            f,s = [100*(log(float(r[w+'_'+k+'1']))-log(float(r[w+'_'+k+'0']))) for k in ['future','spot']]
            return [s,f,f-s]
        a,b,c = [direction(w) for w in ('lead','cross','after')]
        q = bars[i]
        event,control = [100*log(float(q[v])/float(q[u])) for v,u in [('new','old'),('control1','control0')]]
        y.append(a+b+c+[v-u for v,u in zip(b,a)]+[event,event-control])
    main = rec['signals']['gap']
    for name,col in zip(rec['followup']['keys'],zip(*y),strict=True):
        if name.startswith('bar'):
            obs = main['bars']['cross' if name=='bar' else 'delta']
        else:
            stage,field = name.split('_')
            obs = main['daily'][stage][field]
        err = abs(correlation(x,col)-obs['r'])
        require(err<1e-10,'Full-sample score')
        counts.append(err)
        leave = [correlation(x[:k]+x[k+1:],col[:k]+col[k+1:]) for k in range(len(x))]
        for a,b in zip([min(leave),max(leave)],obs['leave'],strict=True):
            close(a,b,1e-10)
    centered = [a-mean(v for v,c in zip(x,who) if c==group) for a,group in zip(x,who)]
    # Count each exchange explicitly using scalar sums, independently of the matrix implementation.
    for part,expected in [(slice(9,12),main['swaps']),(slice(13,14),main['stamp_swaps'])]:
        products = [[a*b for a,b in zip(centered,col)] for col in zip(*(r[part] for r in y))]
        totals = [sqrt(fsum(v*v for v in col)) for col in products]
        score = [abs(fsum(col))/den for col,den in zip(products,totals)]
        tails,joint = [0]*len(products),[0]*len(products)
        for sign in product([-1,1],repeat=len(x)):
            values = [abs(fsum(a*b for a,b in zip(sign,col)))/den for col,den in zip(products,totals)]
            for j,target in enumerate(score):
                tails[j] += values[j]>=target-1e-10
                joint[j] += max(values)>=target-1e-10
        require(tails==expected['tail'] and joint==expected['family'],'Conditional swaps')
    return dict(columns=len(counts),maximum=max(counts),deletions=11*len(counts),swaps=2*(2**11))


class RevisionClockTests(unittest.TestCase):
    def test_calendar_controls_do_not_touch(self):
        days = [f'2024-11-{v:02d}' for v in range(1,30) if v not in [12,13]]
        for event,steps in [('2024-11-12 16:35',1),('2024-11-14 10:00',2)]:
            v = rc.daily_windows(days,'2024-11-09 11:00',event)
            for a,b in v.values():
                self.assertEqual(days.index(b)-days.index(a),steps)
            self.assertLess(v['lead'][1],v['cross'][0])
            self.assertLess(v['cross'][1],v['after'][0])
            self.assertLess(v['cross'][0],event[:10])
            self.assertGreater(v['cross'][1],event[:10])
        self.assertEqual(rc.contract('2024-12'),'LC2501')
        self.assertEqual(rc.contract('2025-01'),'LC2502')
        with self.assertRaises(ValueError):
            rc.daily_windows(days,'2024-11-01 20:00','2024-11-04 08:00')

    def test_bar_crossing_strict_publication_minute(self):
        days = [f'2024-08-{i:02d}' for i in range(5,20)]
        first = '2024-08-08 11:20'
        event = '2024-08-09 10:20'
        points = ['2024-08-09 '+k for k in ('10:15:00','10:20:00','10:25:00','10:30:00')]
        expected = ('2024-08-06 10:15:00','2024-08-06 10:30:00')
        window,control = rc.stamp_windows(points,days,first,event)
        self.assertIsNone(control)
        self.assertEqual(window,(points[0],points[-1]))
        _,control = rc.stamp_windows(points+list(expected),days,first,event)
        self.assertEqual(control,expected)
        evening = '2024-08-09 19:00'
        points.extend(['2024-08-09 15:00:00','2024-08-10 09:05:00'])
        self.assertEqual(rc.stamp_windows(points,days,first,evening)[0],tuple(points[-2:]))

    def test_conditioning_removes_group_location(self):
        rng = np.random.default_rng(113)
        order = np.arange(11)<7
        x = rng.normal(size=11)
        y = rng.normal(size=(11,3))
        a = rc.swaps(x,order,y)
        b = rc.swaps(x+30*order,order,y)
        self.assertEqual(a['trials'],2048)
        self.assertEqual(a['tail'],b['tail'])
        self.assertEqual(a['family'],b['family'])
        np.testing.assert_allclose(a['scores'],b['scores'],atol=1e-11)
        c = rc.swaps(x,order,-y)
        self.assertEqual(a['tail'],c['tail'])
        np.testing.assert_allclose(a['scores'],-np.array(c['scores']))

    def test_stratified_reassignments(self):
        x = np.array([1.,2.,7.,9.,0.])
        groups = np.array([1,1,0,0,0],bool)
        y = np.array([[1.,1.],[0.,0.],[4.,6.],[2.,2.],[3.,-4.]])
        info = rc.reorder(x,groups,y)
        for group in [groups,~groups]:
            x[group] -= x[group].mean()
            y[group] -= y[group].mean(0)
        scores = []
        for a,b in product(permutations(x[:2]),permutations(x[2:])):
            scores.append([abs(correlation(a+b,col)) for col in y.T])
        expected = np.array(scores)
        self.assertEqual(info['trials'],12)
        self.assertEqual(info['tail'],(expected>=expected[0]-1e-10).sum(axis=0).tolist())
        self.assertEqual(info['family'],(expected.max(axis=1)[:,None]>=expected[0]-1e-10).sum(axis=0).tolist())

    def test_small_sample_and_omissions(self):
        a = np.arange(11.)
        x = a*a
        y = np.sin(a)
        z = np.column_stack([a,a<5])
        self.assertIsNone(rc.score(x[:3],y[:3])['r'])
        self.assertIsNone(rc.score(x[:4],y[:4])['leave'])
        self.assertIsNone(rc.score(x,x*0.)['r'])
        self.assertAlmostEqual(rc.score(x,y,z)['r'],rc.score(x+5*a,y-8*(a<5),z)['r'])
        self.assertEqual(rc.score(x,y,z)['deleted'],11)

    def test_receipt_and_plan(self):
        result = rc.validate(read(rc.OUT))
        self.assertEqual(rc.digest(rc.SPEC,True),rc.SCOPE_HASH)
        self.assertEqual(result['signals']['gap']['daily']['separate']['future']['n'],4)
        self.assertEqual(result['signals']['gap']['bars']['separate']['n'],10)
        self.assertEqual(sum(r['either'] for r in result['calendar']),0)
        self.assertEqual(sum(r['either_dates'] for r in result['calendar']),1)
        result['followup']['within'][0] += 1.
        with self.assertRaises(ValueError):
            rc.validate(result)
