"""Independent signs, training support, raw gates and market statistics."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_resolution as cmp
from scripts.lc_evidence.record import digest,read


class PolicyComparisons(unittest.TestCase):
    def test_signs(self):
        a = cmp.long.driver(None)
        b = cmp.high.driver(None)
        np.testing.assert_array_equal(a.tape('comparison'),b.tape('fresh'))
        np.testing.assert_array_equal(a.tape('replay'),b.tape('replay'))
        self.assertGreater(np.mean(a.tape('comparison')[:,1:]!=a.tape('untouched')[:,1:]),.9)

    def test_functions(self):
        rng = np.random.default_rng(3315)
        x = rng.normal(size=(21,18))
        c = cmp.long.COLS
        y = cmp.long.basis(x)
        np.testing.assert_allclose(y[:,:442],cmp.long.rp.gp.basis(x[:,:16]))
        np.testing.assert_allclose(y[:,442:],np.array(
                   [np.prod(x[:,idx],axis=1) for idx in c]).T,atol=1.e-12)
        self.assertTrue(all(len(k)<=7 and set(k)<={0,1,2,3,16,17} for k in c))

    def test_scope(self):
        v = cmp.validate(read(cmp.OUT))
        self.assertEqual(sum(r['points'] for r in v['records']),19200)
        self.assertEqual(v['comparison']['rock_replay_vs_initial']['fail_both'],4)
        self.assertEqual(v['comparison']['rock_replay_vs_initial']['new_fail'],0)
        self.assertEqual(v['records'][1]['complete'],16)
        self.assertFalse(v['estimated'])

    def test_false_pass(self):
        v = read(cmp.OUT)
        v['records'][0]['failures'] = 0
        with self.assertRaises(ValueError):
            cmp.validate(v)


def offline(run):
    v = cmp.validate(read(cmp.OUT))
    test = unittest.TestCase()
    base = run/'重解A'
    rich = run/'扩阶A'
    long = run/'长程布点A'
    with np.load(base/'rules/rock/training.npz',allow_pickle=False) as z, \
         np.load(long/'rule/training.npz',allow_pickle=False) as q, \
         np.load(rich/'rule/training.npz',allow_pickle=False) as r:
        for k in ('now','after','errors'):
            np.testing.assert_array_equal(q[k][:6144],z[k])
            np.testing.assert_array_equal(r[k][:6144],z[k])
        # Generate first-order sites separately, in physical coordinates.
        s = cmp.long.cost
        m = s.Stress(0,'rock',.01)
        sol,_ = m.select()
        anchor = s.s.center(m,sol['holdings'])
        T = sol['transition']*m.scale[:,None]/m.scale[None,:]
        W = m.shock*m.scale[:,None]
        rng = np.random.default_rng(202612251754)
        draws = rng.integers(16,size=(240,512))
        np.testing.assert_array_equal(draws,q['signs'])
        sites = []
        x = np.zeros((27,512))
        for t,j in enumerate(draws,1):
            x = T@x + W@m.signs[j].T
            if t%60==0:
                sites.append(x.T+anchor)
        np.testing.assert_allclose(np.vstack(sites),q['sites'],rtol=0,atol=3.e-11)
    points = 0
    for row in v['records']:
        label,name = row['tag'].split('_')
        path = (long if label=='long' else rich)/'histories'/row['label']/name
        blocks = read(path/'audit.json')['blocks']
        table = []
        for b in blocks:
            f = path/('t%d.npz'%b['time'])
            test.assertEqual(digest(f),b['sha'])
            with np.load(f,allow_pickle=False) as q:
                valid = ((q['floor']>0)&(q['settlement']<=1.e-12)&
                         (np.abs(q['raw'])<=1.e-8).all(axis=2))
                np.testing.assert_array_equal(valid,q['passed'])
                np.testing.assert_allclose(q['q_sc']+q['q_mica']+q['q_salt'],q['q'],atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(q['inv']+q['client']+q['earmarked'],q['physical'],atol=1.e-12,rtol=0.)
                table.append(np.stack([q[k] for k in ['spot','forward','q','inv','physical','sign','passed']],axis=2))
        mat = np.vstack(table)
        points += mat.shape[0]*16
        rng = np.random.default_rng(row['seed'])
        np.testing.assert_array_equal(mat[:,:,5].T,np.c_[np.arange(16),rng.integers(16,size=(16,len(mat)-1))])
        test.assertEqual(row['complete'],int(mat[:,:,6].all(axis=0).sum()))
        test.assertEqual(row['failures'],int((mat[:,:,6]==0).sum()))
        for r in row['checks']:
            n = 22 if r['period']=='prior' else 26
            values = []
            for t in (20,42,64,86):
                for i in range(16):
                    p,f,q,free,g,_,flag = mat[t:t+n,i].T
                    a,b = np.diff(np.log(p)),np.diff(np.log(q))
                    inv = np.diff(np.log(free+r['stock']*(g-free)))
                    h = np.log(f[1:]/p[1:])
                    x = np.column_stack((np.ones(n-1),a,b))
                    y = np.column_stack((inv,h))
                    u = y-x@np.linalg.lstsq(x,y,rcond=None)[0]
                    values.append([np.corrcoef(a,b)[0,1],np.corrcoef(a,inv)[0,1],np.corrcoef(u.T)[0,1]])
            np.testing.assert_allclose(np.median(values,axis=0),r['median'][2:5],rtol=0,atol=1.e-10)
    print('Independent support: 2048. Independent records:',points)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        offline(Path(sys.argv[2]))
    else:
        unittest.main()
