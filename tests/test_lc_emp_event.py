from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_event_report as ev
from scripts.lc_evidence.record import read,digest,rows


class FiniteShock(unittest.TestCase):
    def test_unchanged_tail(self):
        q = ev.validate(read(ev.OUT))
        self.assertTrue(q['passed'])
        self.assertFalse(q['permanent'])
        self.assertEqual(sum(c['count'] for r in q['reports'] for c in r['checks']),7776)
        self.assertLess(max(c['peak'] for r in q['reports'] for c in r['checks']),1.e-8)
        self.assertLess(max(c['cash'] for r in q['reports'] for c in r['checks']),1.e-12)

    def test_signs(self):
        for r in read(ev.OUT)['effects']:
            own = r['route']
            if r['key']=='q_'+own:
                self.assertEqual(r['positive'],512)
            if r['key']=='reserve_'+own:
                self.assertEqual(r['positive'],512 if r['event']=='arrivals' else 0)

    def test_pair_axes(self):
        x = np.zeros((16,16,2,2,1))+10.
        x[:,:,1,:,:] += 2.
        x[:,:,:,1,:] -= 3.
        for axis,answer in [('sc',2.),('mica',-3.)]:
            row = ev.impacts(x,['spot'],axis)[0]
            self.assertEqual(row['mean'],answer)
            self.assertAlmostEqual(row['percent'],100.*answer/9.5)


def offline(run):
    cert = ev.validate(read(ev.OUT))
    check = unittest.TestCase()
    for case in cert['reports']:
        folder = run/'事件核验B'/case['state']/case['event']
        data = {}
        for j in range(0,16,2):
            p = folder/str(j)
            check.assertEqual(digest(p/'audit.json'),case['archives'][j//2])
            r = read(p/'audit.json')
            a = rows(p/'nodes.csv',r['local_sha256']['nodes.csv'])
            for row in a:
                key = tuple(int(row[k]) for k in ['t','t0','t1','pair','t2'])
                check.assertNotIn(key,data)
                data[key] = row
        check.assertEqual(len(data),1296)
        for i in range(16):
            parent = data[0,i,-1,-1,-1]
            px = np.array([float(data[1,i,j,k,-1]['spot']) for j in range(16) for k in range(4)])
            check.assertAlmostEqual(float(parent['premium']),np.mean(px)-float(parent['forward']),12)
            check.assertAlmostEqual(float(parent['variance']),px.var(),12)
        for i in range(0,16,2):
            for j in range(0,16,2):
                for k in range(4):
                    check.assertIn((2,i,j,k,(i+j+k)%16),data)
        for z in cert['effects']:
            if (z['state'],z['event'])!=(case['state'],case['event']):
                continue
            b = 2 if z['route']=='sc' else 1
            changes = [float(data[1,i,j,k+b,-1][z['key']])-float(data[1,i,j,k,-1][z['key']])
                       for i in range(16) for j in range(16) for k in range(4) if not k&b]
            check.assertEqual(len(changes),512)
            check.assertAlmostEqual(float(np.mean(changes)),z['mean'],12)
    print('7776 unique records, sign-pair effects and price risks independently read')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        offline(Path(sys.argv[2]))
    else:
        unittest.main()
