"""#423 portable checks against literal paths and optional byte-for-byte local evidence."""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_signal_sampling as s
from scripts.lc_evidence.record import digest,read,require


def sample_data():
    obs = np.arange(32).reshape(16,2)/41.-.4
    scale = (.24,.16)
    sd = (.17,.16)
    likelihood = s.law(obs,scale,sd)
    return obs,scale,sd,likelihood,s.exact(likelihood)


def weight(path,obs,scale,sd):
    j = len(path)-1
    c = scale[1]*(1 if int(path[-1])&2 else -1)
    penalty = ((obs[j,1]-c)/sd[1])**2
    if j>=2:
        d = sum((1 if int(x)>=4 else -1)*m for x,m in zip(path[-3:],(.25,.5,.25),strict=True))
        penalty += ((obs[j,0]-scale[0]*d)/sd[0])**2
    return np.exp(-.5*penalty)


class TestSignals(unittest.TestCase):
    def test_exact_literal_filter(self):
        obs,scale,sd,lik,truth = sample_data()
        require(s.enumerate_check(obs,scale,sd,truth)<1.e-12,'Independent sign check')
        mass = np.zeros(512)
        for history in product('01234567',repeat=4):
            path = ''.join(history)
            mass[int(path[-3:],8)] += np.prod([weight(path[:i],obs,scale,sd) for i in range(1,5)])
        np.testing.assert_allclose(truth[3],mass/mass.sum(),rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(truth@s.J,0.,rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(truth@(s.A*s.J),0.,
                                   rtol=0.,atol=1.e-14)

    def test_timing_and_queue(self):
        obs,scale,sd,lik,truth = sample_data()
        changed = obs.copy()
        changed[:2,0] += 1.8
        np.testing.assert_array_equal(lik,s.law(changed,scale,sd))
        changed[6:] -= .17
        new = s.exact(s.law(changed,scale,sd))
        np.testing.assert_array_equal(truth[:6],new[:6])
        self.assertGreater(abs(truth[6]-new[6]).sum(),.001)
        for q in range(64):
            one = 1 if q%8>=4 else -1
            two = 1 if q//8>=4 else -1
            self.assertEqual(s.BASIS[q,s.FEATURES.index('queued')],.5*one+.25*two)

    def test_clumping_is_a_sorting_property(self):
        for n in (8,16,32,64):
            paths = np.arange(8*n)[None,:]
            w = np.full((1,n*8),1./(8*n))
            u = np.array([[.213]])
            old = s.draw(paths,w,u,'history')
            new = s.draw(paths,w,u,'latest')
            np.testing.assert_array_equal(old[0]%8,np.full(n,1))
            np.testing.assert_array_equal(np.bincount(new[0]%8),np.full(8,n//8))

    def test_latest_block_count_bound(self):
        rng = np.random.default_rng(91)
        for n in (8,16,32,64):
            w = rng.dirichlet(np.full(8*n,.12),size=40)
            keys = np.broadcast_to(np.arange(8*n),w.shape)
            out = s.draw(keys,w,rng.random((len(w),1)),'latest')
            q = np.stack([np.bincount(y%8,minlength=8) for y in out])
            self.assertLess(abs(q-n*w.reshape(-1,n,8).sum(1)).max(),1.+1.e-12)

    def test_literal_strings_and_duplicate_prefixes(self):
        obs,scale,sd,lik,truth = sample_data()
        n,seed = 8,2026122602
        for mode in s.METHODS:
            rng = np.random.default_rng(seed)
            c = {'':n}
            stats,trace = s.simulate(lik,truth,n,[seed],mode,True)
            self.assertEqual(len(trace),16)
            self.assertFalse(trace[-1]['choices'])
            for j in range(15):
                paths = [x+str(a) for x in c for a in range(8)]
                order = (lambda x:(x[-1],x[:-1])) if mode=='latest' else (lambda x:x)
                keys = sorted(paths,key=order)
                w = np.array([c[x[:-1]]*weight(x,obs,scale,sd) for x in keys])
                d = np.cumsum(w)/sum(w)
                if mode=='stratified':
                    u = [rng.random() for _ in range(n)]
                else:
                    u = [rng.random()]*n
                c = Counter(keys[next(h for h,t in enumerate(d) if t>(k+u[k])/n)] for k in range(n))
                self.assertEqual(c,trace[j]['choices'])
                m = np.zeros(512)
                for key,v in c.items():
                    m[int(key[-3:],8)] += v/n
                err = m-truth[j]
                self.assertAlmostEqual(err@s.J,stats[0,j,18])
                self.assertAlmostEqual(.5*abs(err.reshape(-1,8).sum(0)).sum(),stats[0,j,29])
                self.assertAlmostEqual(0.,stats[0,j,2])
        partial,history = s.simulate(lik,truth,n,[seed],'history',True,10)
        self.assertEqual(len(history),10)
        self.assertEqual(partial.shape[1],10)

    def test_public_certificate_rejects_truncation(self):
        cert = s.validate(read(s.OUT))
        self.assertEqual(len(cert['archive']),6)
        self.assertEqual(len(cert['simulation']),12)
        wrong = deepcopy(cert)
        wrong['simulation'].pop()
        with self.assertRaises(ValueError):
            s.validate(wrong)
        wrong = deepcopy(cert)
        wrong['archive'][0]['comparable'] -= 1
        with self.assertRaises(ValueError):
            s.validate(wrong)

    def test_batched_vs_individual(self):
        *_,lik,truth = sample_data()
        seeds = [202612264000,202612264001,202612264002]
        for method in s.METHODS:
            x,_ = s.simulate(lik,truth,16,seeds,method)
            for j,k in enumerate(seeds):
                y,_ = s.simulate(lik,truth,16,[k],method)
                np.testing.assert_allclose(x[j],y[0],rtol=0.,atol=1.e-13)
            np.testing.assert_allclose(x[:,:,16:29],x[:,:,:13]+x[:,:,32:45],rtol=0.,atol=1.e-13)


def check_local(study):
    public = s.validate(read(s.OUT))
    for version in ('A','B'):
        root = study/'实据校核_20261225'/('信号抽样'+version)/'正式'
        require(read(root/'audit.json')=={k:v for k,v in public.items() if k!='matched'},'Local record')
        require(all(digest(root/k)==key for k,key in public['local_sha256'].items()),'Table fingerprint')
        src,obs,sc,sd = s.inputs(study,version)
        for case in public['archive']:
            raw = s.rows(src/f"c{case['case']}"/'prefix.csv')
            seed,n = case['seed'],case['n']
            rng = np.random.default_rng(seed)
            counts = {'':n}
            for j in range(1,case['draws']+1):
                keys = sorted(x+str(a) for x in counts for a in range(8))
                w = np.array([counts[k[:-1]]*weight(k,obs,sc,sd) for k in keys])
                cut = np.ceil(n*np.cumsum(w/w.sum())-rng.random()).astype(int)
                counts = {k:int(q) for k,q in zip(keys,np.diff(cut,prepend=0),strict=True) if q}
                require(counts=={r['path']:int(r['particles']) for r in raw
                                 if int(r['trial'])==case['trial'] and int(r['step'])==j},
                        'Independent chronological resampling')
        print(version,'matched tables and literal archived prefixes')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    check_local(cli.parse_args().study)
