"""Check nonoverlapping quote updates, including the full sign orbit. No policy solves."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import quote_updates as qu
from scripts.lc_evidence.record import digest, months, read, require, rows


FIELDS = ['close', 'settlement']
DAYS = [1, 4, 7, 10]
FIRST = months('2024-06', '2026-02')
LAST = months('2026-03', '2026-06')
PROB = [[.15,.15], [.25,.25], [.5,.5]]
SEED = 202612252581
N = 32768


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0., equal_nan=False)


def components(early, late):
    """Normalize each of the four cross-products by uncentered lengths."""
    cols = []
    for a,b in product(range(2), repeat=2):
        x, y = early[...,a], late[...,b]
        scale = np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
        value = np.divide(x*y, scale[...,None], out=np.zeros_like(x, dtype=float),
                          where=scale[...,None]>0)
        cols.append(value)
    return np.stack(cols, axis=-1)


def full_sign_count(a):
    # Enumerate both signs of EVERY row, including the last one. A single
    # sign flips both late asset updates and therefore all four products.
    def partial(data):
        values = np.zeros((1,4))
        for row in data:
            values = np.concatenate([values+row, values-row])
        return values
    j = len(a)//2
    x, y = partial(a[:j]), partial(a[j:])
    observed = np.max(np.abs(a.sum(0)))
    hits = 0
    for block in range(0,len(x),8):
        totals = x[block:block+8,None,:]+y
        hits += np.count_nonzero(np.max(abs(totals),axis=2) >= observed-1.e-13)
    return int(hits), len(x)*len(y)


def public():
    v = qu.validate(read(qu.OUT))
    p = v['plan']
    require(digest(qu.DOC,True) == 'bd7124379886ef9267ac9cd949d9a42fc0d2a421fe9162bb45999715ee0a26ba'
            and p['days'] == [[1,4],[7,10]] and p['dates'] == [[FIRST[0],FIRST[-1],21],[LAST[0],LAST[-1],4]]
            and [p['primary'],p['check']] == FIELDS and qu.LABELS == ['PP','PF','FP','FF']
            and p['allocations'] == PROB and p['seed'] == SEED and p['replications'] == N, 'Protocol')
    for q in FIELDS:
        both = [v[k][q] for k in ('full','short')]
        require(set(both[1]) == {'n','moments','stat','winner'}, 'No four-month inference')
        for r in both:
            a = np.abs(r['moments'])
            require(a.shape==(4,) and r['winner'] == a.argmax() and r['stat']==max(a)<=1.+1.e-12,
                    'Absolute maximum')
        r = both[0]
        exact = r['exact']
        require(exact['distinct'] == 2**20 and 1 <= exact['hit'] <= 2**20 and
                exact['p'] == exact['hit']/2**20, 'Conditional orbit')
    for k in ('full','short'):
        close(v[k]['close']['moments'][0], v[k]['settlement']['moments'][0])
    order = list(product((4,1), ('separate','plus','minus'), PROB))
    require([(b['s'],b['label'],b['prob']) for b in v['blocks']] == order, 'Missing design')
    for b in v['blocks']:
        require(0 <= b['q95'] <= 1.+1.e-12 and set(b['tails']) == set(FIELDS) and
                b['empty'] == (2 if b['prob']==PROB[0] else 0), 'Timing support')
        for q in FIELDS:
            tail, cut = b['tails'][q], v['full'][q]['stat']
            require(0 <= tail <= N and (tail <= N-1-int(np.ceil(.95*(N-1)))) == (cut > b['q95']),
                    'Quantile and tail counts')
    idx = v['full']['close']['winner']
    primary = v['full']['close']['moments'][idx]
    direction = all(r[k][idx]*primary > 0 for r in v['full'].values() for k in ('lower','upper'))
    above = all(r['stat'] > b['q95'] for r in v['full'].values() for b in v['blocks'])
    passed = all(r['exact']['p'] <= .05 for r in v['full'].values())
    require(v['verdict'] == dict(common_direction=direction, above_all=above, both_sign_tests=passed,
                                 discrepancy=direction and above and passed), 'Joint decision')
    return v


class QuoteUpdates(unittest.TestCase):
    def test_public(self):
        v = public()
        self.assertEqual([v['full'][q]['exact']['hit'] for q in FIELDS], [496871,574267])
        self.assertFalse(v['verdict']['discrepancy'])

    def test_absolute_orbit_and_ties(self):
        a = np.array([[3,2,4,5],[0,0,0,0],[-3,5,-4,-5],[6,1,0,0],[1,-1,0,1]], dtype=float)
        for term in (a, -a, a[::-1], a*0.):
            h,n = full_sign_count(term)
            self.assertEqual(qu.exact(term), dict(hit=h//2, distinct=n//2, p=h/n))
        raw = np.random.default_rng(873).normal(size=(4,2,2))
        with patch.object(qu, 'exact', side_effect=AssertionError('Short sample inference')):
            r = qu.observed(raw)
        self.assertEqual(set(r), {'n','moments','stat','winner'})
        close(r['moments'], components(raw[:,0],raw[:,1]).sum(0))

    def test_empty_designs(self):
        # All designs share timing. Count no-news legs on the complete tape
        # independently of the price map and without generating any policies.
        rng = np.random.default_rng(SEED)
        missing = np.zeros(3, dtype=int)
        for _ in range(N//1024):
            rng.integers(2,size=(1024,21,4))
            draws = rng.random((1024,21,4))[:,:,:3]
            for j,(p,r) in enumerate(PROB):
                first = (draws<p).any(axis=(1,2))
                second = ((draws>=p)&(draws<p+r)).any(axis=(1,2))
                missing[j] += np.count_nonzero(~(first & second))
        for block in read(qu.OUT)['blocks']:
            self.assertEqual(block['empty'], missing[PROB.index(block['prob'])])

    def test_synthetic_tape(self):
        # Check a boundary-crossing subsample at each allocation. Reconstruct
        # signed news explicitly in three mutually exclusive revelation bins.
        w = np.array([[2.,-1.,.5],[1.,.25,-.5]])
        synthetic = np.zeros((1,2,4,3))
        synthetic[0,0,0], synthetic[0,0,3], synthetic[0,1,0] = w[0], w[1]-w[0], w[1]
        with patch.object(qu.ms, 'native', return_value=synthetic):
            close(qu.price_map(4,'separate'), w)
        for prob in PROB:
            rng = np.random.default_rng(SEED)
            values, flat = [], 0
            for n in (1024,7):
                s = rng.integers(2,size=(n,21,4))*2-1
                u = rng.random(s.shape)
                group = np.digitize(u, np.cumsum(prob))
                legs = [np.einsum('ntj,aj->nta', s*(group==k), np.column_stack([w,[0.,0.]]))
                        for k in (0,1,2)]
                close(sum(legs), s[:,:,:3]@w.T)
                flat += int(sum(np.any(np.all(np.stack(legs[:2],axis=2)==0.,axis=1),axis=(1,2))))
                scores = components(legs[0], legs[1]).sum(1)
                values.extend(np.max(abs(scores), axis=1))
            actual, count = qu.simulate(w,prob,1031,SEED)
            close(values, actual)
            self.assertEqual(flat,count)
        zero, empty = qu.simulate(w,[0.,0.],3,SEED)
        self.assertEqual(empty,3)
        close(zero,np.zeros(3))


def local(path):
    v = public()
    prices = rows(path, read(qu.qc.OUT)['local_sha256']['links.csv'])
    relevant = [r for r in prices if r['kind']=='rank' and int(r['key']) in DAYS]
    table = {(u['month'],int(u['key']),u['quote']):u for u in relevant}
    require(len(table)==len(relevant)==200, 'All endpoints')
    # The two rank-seven range flags in the source remain in both panels.
    flags = {(m,j,q) for (m,j,q),r in table.items() if r['range_ok'] != 'True'}
    require(flags == set(product(['2025-08','2025-09'],[7],FIELDS)), 'Quote flags')
    panels = qu.series(path)
    for q in FIELDS:
        for label,dates in [('full',FIRST),('short',LAST)]:
            pairs = []
            for m in dates:
                batch = [table[m,j,q] for j in DAYS]
                code = 'LC'+str(np.datetime64(m)+1)[2:].replace('-','')
                endpoints = [r['current'] for r in batch]
                require(len(set(endpoints))==4 and endpoints==sorted(endpoints) and
                        all(d[:7]==m for d in endpoints) and {r['contract'] for r in batch}=={code},
                        'Same next-month LC contract on four dates')
                for j,r in zip(DAYS,batch):
                    require(all(r[k]==table[m,j,'close'][k] for k in ('current','contract','spot')),
                            'Shared spot and calendar')
                early, late = [[float(batch[j+1][k])-float(batch[j][k]) for k in ('spot','future')]
                               for j in (0,2)]
                pairs.append((early,late))
            x = np.array(pairs)
            close(x,panels[q][:21] if label=='full' else panels[q][21:])
            a = components(x[:,0],x[:,1])
            r = v[label][q]
            close(a.sum(0),r['moments'])
            if label == 'short':
                continue
            deleted = [components(np.delete(x[:,0],j,0),np.delete(x[:,1],j,0)).sum(0) for j in range(21)]
            close(np.min(deleted,0),r['lower'])
            close(np.max(deleted,0),r['upper'])
            hit,total = full_sign_count(a)
            e = r['exact']
            require(total==2**21==2*e['distinct'] and hit==2*e['hit'] and e['p']==hit/total,
                    'Full sign enumeration')
    print('200 endpoints; 42 deletions; both full sign orbits; no inference on four late months')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
