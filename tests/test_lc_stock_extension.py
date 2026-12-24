"""Recheck extension with a second time ordering and independent correlation calculations."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import stock_extension as t
from scripts.lc_evidence.record import read, rows, require, close, digest


def independent(base,root,work,out):
    data = t.validate(read(out/'audit.json'))
    records = rows(out/'comparisons.csv',data['local_sha256']['comparisons.csv'])
    require(len(records)==240,'Window coverage')
    raw = t.st.mj.observations(base,base/'夜间推进_20261223')[0][:,:15]
    observed = t.st.profiles(raw)
    lo,hi = [np.r_[f(observed['full'],axis=0)[[0,1,6]],f(observed['lag'],axis=0)[3]] for f in (np.min,np.max)]
    for group in data['cases']:
        s = group['factor']
        h = work/str(s)
        require(digest(h/'audit.json')==group['source'],'Changed paths')
        panel = rows(h/'paths.csv',read(h/'audit.json')['local_sha256']['paths.csv'])
        with t.st.fit.design(s) as key:
            m = t.st.fit.fj.model(t.st.fit.fj.CASES[key])
            with np.load(t.st.proj.paths(base,root,s,6)[0]) as f:
                m.base = f['base']
            for row in panel:
                for k in t.rep.FIELDS:
                    row[k] = float(row[k])
            close(t.st.a.link_error(m,panel,t.tape()),group['max_link'],1.e-13)
        for g,(low,high) in [('early',(0,60)),('late',(60,120)),('full',(0,120))]:
            bad = [(int(r['path']),int(r['t'])) for r in panel if low<=int(r['t'])<high and
                   (float(r['peak'])>1.e-8 or float(r['floor'])<=0 or float(r['settlement'])>1.e-12)]
            v = group['periods'][g]
            require(v['failures']==len(bad) and v['paths']==16-len({i for i,_ in bad}) and
                    v['first_month']==(min(k for _,k in bad)+1 if bad else None),'Passing paths')
        for g,meta in group['comparison'].items():
            scores = []
            for r in [u for u in records if int(u['s'])==s and u['group']==g]:
                j,i = int(r['t']),int(r['path'])
                window = panel[i::16][j:j+16]
                P,F,Q,I,S = [np.array([v[k] for v in window]) for k in
                             ('spot','forward','q','inv','physical')]
                p,q,x = [np.diff(np.log(a)) for a in (P,Q,I+S)]
                b = np.log(F[1:]/P[1:])
                controls = np.column_stack((np.ones(15),p,q))
                z = np.column_stack((x,b))
                residual = z-controls@np.linalg.lstsq(controls,z,rcond=None)[0]
                row = [np.corrcoef(p,q)[0,1],np.corrcoef(p,x)[0,1],np.corrcoef(residual.T)[0,1],
                       np.corrcoef(q[1:],x[:-1])[0,1]]
                scores.append(row)
                np.testing.assert_allclose(row,[float(r[k]) for k in data['columns']],rtol=0,atol=1.e-10)
            np.testing.assert_allclose(meta['medians'],np.median(scores,axis=0),atol=1.e-10,rtol=0)
            keep = (np.array(scores)>=lo)&(np.array(scores)<=hi)
            require(meta['joint']==int(keep.all(1).sum()) and
                    meta['inside']==keep.sum(0).tolist(),'Simultaneous comparisons')
    print('Rechecked 5,760 decisions, three sets of transitions and all 240 market windows.')


class Extension(unittest.TestCase):
    def test_public(self):
        rec = t.validate(read(t.OUT))
        self.assertEqual(rec['selection'],digest(t.st.OUT,True))
        priors = t.st.validate(read(t.st.OUT))
        for r,v in zip(rec['cases'],priors['cases'],strict=True):
            self.assertEqual(r['policy'],v['high']['policy'])
            self.assertEqual(r['correction'],v['high']['projection'])

    def test_fresh(self):
        self.assertEqual(t.tape().shape,(16,120))
        self.assertEqual(set(t.tape()[:,0]),set(range(16)))
        self.assertFalse(np.any((t.tape()[:,:60]==t.rep.tape()).all(1)))

    def test_metric(self):
        x = np.array([[1.,-2.],[8.,7.]])
        o = np.array([[0.,-1.],[4.,7.]])
        np.testing.assert_array_equal(t.between(x,o),[[True,False],[False,True]])
        np.testing.assert_array_equal(t.distance(x,o),[[0.,1.],[4.,0.]])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
