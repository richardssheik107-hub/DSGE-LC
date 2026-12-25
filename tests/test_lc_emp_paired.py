from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_retained as keep
from scripts.lc_evidence.record import digest,read,rows

pair = keep.pair


class Paired(unittest.TestCase):
    def test_cases(self):
        v = keep.validate(read(pair.OUT))
        self.assertEqual([p['complete'] for p in v['paths']],[16,16,15])
        self.assertEqual([p['failures'] for p in v['paths']],[0,0,5])
        self.assertFalse(v['numerical'])
        self.assertFalse(any(z['all_eight'] for z in v['comparison']))
        self.assertEqual([r['t'] for r in v['diagnostic']],[104,108,109,110,118])

    def test_no_lost_failures(self):
        v = read(pair.OUT)
        v['diagnostic'].pop()
        with self.assertRaises(ValueError):
            keep.validate(v)

    def test_no_gap_splice(self):
        for n in (22,26):
            for k,idx in enumerate(pair.excludes(n)[1:]):
                self.assertEqual(idx.tolist(),[j for j in range(n-1) if k not in (j,j+1)])


def local(run):
    cert = keep.validate(read(pair.OUT))
    raw = rows(run/'联检C/matched.csv',cert['local_sha256']['matched.csv'])
    test = unittest.TestCase()
    test.assertEqual(len(raw),3*2*3*4*16)
    rng = np.random.default_rng(202612251439)
    tape = np.c_[np.arange(16),rng.integers(16,size=(16,119))]
    for h in cert['paths']:
        d = run/'重解A/histories'/h['label']/'paired'
        files = read(d/'audit.json')['blocks']
        history = []
        for t,block in zip(range(0,120,12),files,strict=True):
            f = d/('t%d.npz'%t)
            test.assertEqual(digest(f),block['sha'])
            with np.load(f,allow_pickle=False) as z:
                p = abs(z['raw']).max(2)
                test.assertEqual(z['raw'].shape,(12,16,560))
                flags = (p<=1.e-8)&(z['floor']>0)&(z['settlement']<=1.e-12)
                np.testing.assert_array_equal(flags,z['passed'])
                np.testing.assert_array_equal(z['sign'],tape[:,t:t+12].T)
                np.testing.assert_allclose(z['q_sc']+z['q_mica']+z['q_salt'],z['q'],atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(z['inv']+z['earmarked']+z['client'],z['physical'],atol=1.e-12,rtol=0.)
                history.append(np.stack([z[k] for k in
                    ('spot','forward','q','inv','physical','q_sc','q_mica','q_salt','passed')],axis=2))
        a = np.concatenate(history)
        test.assertEqual(int((a[:,:,8]==0).sum()),h['failures'])
        for v in (v for v in raw if v['label']==h['label']):
            t,i,w = int(v['t']),int(v['path']),float(v['weight'])
            n = 22 if v['view']=='prior' else 26
            p,f,q,inv,gross,sc,mica,salt,flag = a[t:t+n,i].T
            test.assertEqual(int(v['bad']),int(min(flag)==0))
            price = np.diff(np.log(p))
            total = np.diff(np.log(q))
            stock = np.diff(np.log((1-w)*inv+w*gross))
            basis = np.log(f[1:]/p[1:])
            z = np.stack((np.ones(n-1),price,total),axis=1)
            x = np.stack([stock,basis],axis=1)
            x -= z@np.linalg.lstsq(z,x,rcond=None)[0]
            values = [np.corrcoef(price,total)[0,1],np.corrcoef(price,stock)[0,1],
                      np.corrcoef(x.T)[0,1],np.corrcoef(stock[:-1],total[1:])[0,1],
                      np.mean(np.diff(sc)*np.diff(mica+salt)<0)]
            keys = ['p_q','p_i','i_b_given_pq','prev_i_q','opposite']
            np.testing.assert_allclose(values,[float(v[k]) for k in keys],atol=1.e-10,rtol=0.)
    print('Validated 5760 complete state records,',len(raw),'paired window rows')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
