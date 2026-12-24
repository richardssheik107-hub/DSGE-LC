"""Independent sign-group means and covariance contributions, including all reporting dates."""
import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from scripts.lc_evidence import schedule_information as v
from scripts.lc_evidence.record import close, read, require, digest, rows


def independent(root,work,out):
    rec = v.validate(read(out/'audit.json'))
    results = rows(out/'information.csv',rec['local_sha256']['information.csv'])
    require(len(results)==3*32*17,'All choices')
    for case in rec['cases']:
        s = case['factor']
        with v.sc.st.fit.design(s) as key:
            signs = v.sc.st.fit.fj.model(v.sc.st.fit.fj.CASES[key]).eps
        home = root/f'audit6A/{s}'
        source = work/str(s)
        panel = rows(home/'rows.csv',read(home/'audit.json')['local_sha256']['rows.csv'])
        branch = rows(source/'tree.csv',read(source/'audit.json')['local_sha256']['tree.csv'])
        grid = {(int(r['path']),int(r['t'])):r for r in branch}
        summaries = {mask:[] for mask in range(16)}
        for row in [r for r in results if int(r['factor'])==s]:
            t,i,m = [int(row[k]) for k in ('start','path','mask')]
            known = [j for j in range(4) if m>=0 and m&(1<<j)]
            path = panel[i::16][t:t+16]
            g = np.array([float(r['inv'])+float(r['physical']) for r in path])
            q = np.array([float(r['q']) for r in path[1:]])
            error,ratio = [],[]
            for j in range(14):
                item = grid[i,t+j+1]
                if m==-1:
                    f = float(path[j+1]['planned'])
                else:
                    ids = signs[:,known]
                    y = np.array([float(item['q'+str(h)]) for h in range(16)])
                    hits = np.all(ids==ids[int(item['selected'])],axis=1)
                    f = y[hits].mean()
                    parts = {}
                    for k,a in enumerate(ids):
                        parts.setdefault(tuple(a),[]).append(y[k])
                    rem = np.mean([np.var(p) for p in parts.values()])
                    ratio.append([rem/q[j]**2,y.var()/q[j]**2])
                error.append((q[j+1]-f)/q[j])
            if m>=0:
                a,b = np.mean(ratio,axis=0)
                summaries[m].append(a/b)
            x = np.diff(g)/g[:-1]
            output = np.diff(q)/q[:-1]
            for k,u in [('lag',x[:-1]),('current',x[1:])]:
                close(np.cov(u,error)[0,1]/u.std(ddof=1)/output.std(ddof=1),float(row[k]),1.e-10)
            close(np.std(error)/np.std(output),float(row['relative']),1.e-10)
        for m,values in summaries.items():
            close(float(np.mean(values)),case['table'][m]['remaining'],1.e-10)
    print('All 1,632 forecasts and 48 information-specific variance shares independently checked.')


class ScheduleInformation(unittest.TestCase):
    def test_record(self):
        result = v.validate(read(v.OUT))
        self.assertEqual(result['source'],digest(v.sc.OUT,True))
        self.assertTrue(all(s['all']['omit_max'][0]<0 for s in result['observed'].values()))

    def test_projections(self):
        a = np.array(list(product([-1,1],repeat=4)))
        P = v.matrices(a)
        np.testing.assert_allclose(P@P,P)
        np.testing.assert_allclose(P[3]@P[5],P[1])
        q = (1+a[:,0]*a[:,1]+2*a[:,2])[None,None,:]
        _,risk,_ = v.exposure(q,P)
        close(risk[1,0],1.)
        close(risk[3,0],.8)
        close(risk[4,0],.2)
        with self.assertRaises(ValueError):
            v.matrices(np.tile(a[0],(16,1)))

    def test_denominator(self):
        q = np.arange(6.)
        x = np.arange(7.)
        np.testing.assert_allclose(v.profile(x,q,-2*q),[-2.,-2.,2.])
        np.testing.assert_allclose(v.profile(x,q,0.*q),0.)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
