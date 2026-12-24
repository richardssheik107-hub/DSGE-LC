"""Check the production decomposition from the vintage files and raw branch records."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import stock_schedule as c
from scripts.lc_evidence.record import read, rows, require, mapped, digest


def independent(base,root,work,out):
    rec = c.validate(read(out/'audit.json'))
    dates = rows(out/'calendar.csv',rec['local_sha256']['calendar.csv'])
    windows = rows(out/'windows.csv',rec['local_sha256']['windows.csv'])
    steel = mapped(c.pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    coverage = c.read(c.pc.REF)['monthly']
    stock = mapped(rows(base/'排产时点_20261220/库存口径/正式/monthly.csv',
                        read(c.pc.OUT)['local_sha256']['monthly.csv']),'month')
    plans = mapped(rows(base/'排产时点_20261220/预告版本/正式核验/same.csv',
                        read(c.pv.OUT)['local_sha256']['same.csv']),'month')
    p = mapped(c.st.mj.bridge.tp.tc.costs.panel(base),'month')
    levels = np.log([sum(float(p[m][k+'_t']) for k in ('sc','mica','salt'))
                     for m in c.st.mj.DATES[1:-1]])
    y = np.diff(levels)
    fast = np.log([float(steel[t]['planned_t'])/float(steel[t]['prior_t']) for t in c.MONTHS])
    actual = np.log([float(steel[t]['actual_t'])/float(steel[t]['prior_t']) for t in c.MONTHS])
    for j,d in enumerate(dates):
        t = d['month']
        prior = max(coverage[k]['seen_label'] for k in c.st.mj.DATES[j:j+2])
        require(prior==d['prior_inventory'] and steel[t]['plan_reported']==d['plan'],'Time labels')
    for name,k in [('SMM','book'),('Mysteel','text')]:
        inv = np.diff(np.log([float(stock[t][k]) for t in c.st.mj.DATES[:-2]]))
        examples = rec['market']['sample'][name]
        for key in ['monthly','smm_vintages9']:
            n = examples[key]['n']
            if n==9:
                v = [np.array([float(plans[t][f]) for t in c.MONTHS[:9]])
                     for f in ('first','last','initial','book')]
            else:
                v = [fast,actual]
            weights = []
            a = inv[:n]
            b = y[:n]
            for j,g in enumerate([*v,b]):
                u = g if j==0 else g-v[j-1]
                weights.append(np.cov(a,u)[0,1]/(a.std(ddof=1)*b.std(ddof=1)))
            np.testing.assert_allclose(weights,examples[key]['parts'],atol=1.e-12,rtol=0)
    for data in rec['cases']:
        s = data['factor']
        directory = work/str(s)
        require(digest(directory/'audit.json')==data['source'],'Conditional file')
        raw = rows(directory/'tree.csv',read(directory/'audit.json')['local_sha256']['tree.csv'])
        source = root/f'audit6A/{s}'
        panel = rows(source/'rows.csv',read(source/'audit.json')['local_sha256']['rows.csv'])
        for result in [w for w in windows if int(w['factor'])==s]:
            i,t = int(result['path']),int(result['start'])
            path = panel[i::16][t:t+16]
            seq = [r for r in raw if int(r['path'])==i and int(r['start'])==t]
            g = []
            for j,row in enumerate(seq):
                parent,child = path[j+1:j+3]
                q = np.array([float(row['q'+str(k)]) for k in range(16)])
                w = np.array([float(row['w'+str(k)]) for k in range(16)])
                require(row['selected']==child['sign'],'Chosen state')
                c.close(q[int(child['sign'])],float(child['q']),1.e-12)
                c.close(np.average(q,weights=w),float(row['weighted']),1.e-12)
                c.close((w@(q-float(parent['planned'])))/16,float(row['gap']),1.e-12)
                g.append(np.log(q)-np.log(float(parent['q'])))
            g = np.asarray(g)
            x = np.diff(np.log([float(v['inv'])+float(v['physical']) for v in path[:-1]]))
            z = np.column_stack([np.ones(len(x)),x])
            yy = np.mean(g,axis=1)
            coef = np.linalg.lstsq(z,yy,rcond=None)[0][1]
            c.close(coef*x.std()/g.std(),float(result['integrated']),1.e-11)
            c.close(np.sum((g-yy[:,None])**2)/np.sum((g-g.mean())**2),
                    float(result['uncertain_share']),1.e-11)
    print('Rechecked 14 and 9 monthly pairs and 21,504 one-step outcomes.')


class ScheduleTest(unittest.TestCase):
    def test_registry(self):
        v = c.validate(read(c.OUT))
        self.assertEqual(v['selection'],digest(c.st.OUT,True))
        self.assertEqual(v['market']['known_before_plan'],['2025-01','2025-02','2025-04'])
        self.assertEqual(v['market']['smm_before_inventory'],9)
        for k in c.PLAN['stock']:
            r = v['market']['sample'][k]['monthly']
            self.assertLess(r['parts'][1],0)
            self.assertLess(r['omit_min'][1],0)
            self.assertGreater(r['omit_max'][1],0)

    def test_exact_conditioning(self):
        x = np.arange(10.)
        g = (2*x+1)[:,None]+np.array([1.,-1.])
        stats = c.mixture(x,g)
        c.close(stats['signal'],1.)
        c.close(stats['integrated'],np.sqrt(33/34))
        c.close(stats['uncertain_share'],1/34)

    def test_joint_scale(self):
        x = np.arange(10.)
        r = c.split(x,2*x,c.components(2*x,3*x,4*x))
        np.testing.assert_allclose(r['parts'],[1.5,.5,-1.],atol=1.e-13)
        with self.assertRaises(AssertionError):
            c.split(x,2*x,c.components(2*x,3*x)[:,0:1])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
