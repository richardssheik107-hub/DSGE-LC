"""Independent daily target and paired history check for the locked research roles."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import main_candidate as m
from scripts.lc_evidence.record import read, require, rows


class TestReference(unittest.TestCase):
    def test_roles(self):
        result = m.validate(read(m.OUT))
        self.assertEqual(len(set(result['plan']['roles'].values())),2)
        self.assertTrue(all(g['passed']==20 for g in result['replay'].values()))
        self.assertFalse(result['estimation_ready'])
        self.assertEqual(result['summary']['prices']['contracts'],20)
        self.assertLess(result['summary']['prices']['forecast_difference'],0)
        self.assertGreater(result['summary']['prices']['budget_difference'],0)

    def test_no_silent_promotion(self):
        result = deepcopy(read(m.OUT))
        result['estimation_ready'] = True
        with self.assertRaises(ValueError):
            m.validate(result)
        result['estimation_ready'] = False
        result['plan']['roles']['reference'] = result['plan']['roles']['alternative']
        with self.assertRaises(ValueError):
            m.validate(result)

    def test_date_specific(self):
        r = read(m.OUT)
        m.check_calendar(r)
        s,l = (r['calendar'][w] for w in ('short','extended'))
        self.assertLess(max(s['better_pq_and_pr']),min(l['better_pq_and_pr']))
        self.assertLess(l['bounds'][2][1],0.)
        self.assertGreater(s['bounds'][2][1],0.)
        self.assertLess(s['bounds'][2][0],0.)
        r['calendar']['short']['common_carry'][1][-1] = -1
        with self.assertRaises(ValueError):
            m.check_calendar(r)


def local(base,folder):
    record = read(m.OUT)
    audit = rows(folder/'replay.csv',record['local_sha256']['replay.csv'])
    grid = {(i,t) for i in [0,5,10,15] for t in [0,34,53,64,68]}
    for role,key in m.ROLES.items():
        subset = [u for u in audit if u['key']==key]
        require(len(subset)==20 and {(int(u['path']),int(u['t'])) for u in subset}==grid,'Grid')
        require(all(u['passed']=='True' and float(u['slack'])>0 and float(u['peak'])<=1.e-8 and
                    float(u['settlement'])<=1.e-12 for u in subset),'Original tolerances')
        require(max(float(u['peak']) for u in subset)==record['replay'][role]['peak'],'Summary')
    def corr(p,q,pr,basis,following):
        def coef(x,y):
            return np.corrcoef(x,y)[0,1]
        return [coef(p,q),coef(following,basis),coef(p,pr)]
    br = m.pc.qa.bridge
    price,b,real = br.load(base,base/'排产时点_20261220/库存口径/正式',br.tp.validate(read(br.tp.OUT)))
    targets = {}
    for w,n in [('short',11),('extended',15)]:
        x = np.diff(price[5:n+7],axis=0)
        targets[w] = np.array([corr(x[:-1,j],real[0,:n],real[1,:n],b[5:n+5,j],x[1:,j])
                               for j in range(10)])
        np.testing.assert_allclose(targets[w],m.dates()[w],atol=1.e-11,rtol=0.)
    snapshots = read(m.pc.wr.OUT)
    work = base/'夜间推进_20261223'/'双窗实物B'
    losses = {w:[] for w in targets}
    for key in m.pc.RULES:
        levels = np.full((256,69,5),np.nan)
        for u in rows(work/key/'rows.csv',snapshots['cases'][key]['rows']):
            levels[int(u['path']),int(u['t'])] = [float(u[k]) for k in
                                                   ['spot','q','q_mica','q_sc','forward']]
        require(np.min(levels)>0,'Every realization')
        for w,n in [('short',11),('extended',15)]:
            stats = []
            for series in levels:
                p,q,mica,sc,f = np.log(series[52:n+54]).T
                stats.append(corr(np.diff(p)[:-1],np.diff(q)[:-1],np.diff(mica-sc)[:-1],
                                  (f-p)[1:-1],np.diff(p)[1:]))
            losses[w].append(np.abs(np.array(stats)[:,None,:]-targets[w]))
    for w,(a,b,c,d) in losses.items():
        r = record['calendar'][w]
        for x,y,k in [(b,d,'common_vs_separate'),(b,a,'common_carry'),(d,c,'separate_carry')]:
            np.testing.assert_array_equal(np.sum(y-x>1.e-12,0).T,r[k])
        for left,right,k in [(b,d,'better_pq_and_pr'),(d,b,'worse_pq_and_pr')]:
            np.testing.assert_array_equal(np.all((right-left)[:,:,[0,2]]>1.e-12,2).sum(0),r[k])
    print('40 holdout nodes and all 4 x 256 paths, 2 windows and 10 observed price dates agree')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
