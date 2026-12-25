"""Portable ledger checks plus independent replay of private path blocks."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_cross_read as eq
from scripts.lc_evidence.record import digest, read


class PairedRuns(unittest.TestCase):
    def test_scope(self):
        z = eq.validate(read(eq.OUT))
        self.assertEqual(sum(r['points'] for r in z['rows']),30720)
        for k in eq.PLAN['designs']:
            self.assertEqual(sorted(eq.PLAN['run'][k]+eq.PLAN['reuse'][k]),
                             sorted(eq.PLAN['policies']))
            self.assertEqual(sum(r['draw']==k for r in z['rows']),4)
        self.assertEqual(len({r['policy'] for r in z['rows']}),2)
        self.assertEqual(len({r['correction'] for r in z['rows']}),4)
        self.assertEqual(sum(len(r['windows']) for r in z['rows']),48)

    def test_tapes(self):
        driver = eq.cross.driver(None,None,'rock')
        for key,(n,h,seed) in eq.PLAN['designs'].items():
            rng = np.random.default_rng(seed)
            np.testing.assert_array_equal(np.c_[np.arange(n),rng.integers(16,size=(n,h-1))],
                                          driver.tape(key))

    def test_changed_binding(self):
        v = read(eq.OUT)
        v['rows'][0]['correction'] = 'incorrect'
        with self.assertRaises(ValueError):
            eq.validate(v)

    def test_lost_pairs(self):
        v = read(eq.OUT)
        v['contrasts'][0]['pass_both'] -= 1
        with self.assertRaises(ValueError):
            eq.validate(v)


def offline(run):
    out = eq.validate(read(eq.OUT))
    case = unittest.TestCase()
    # Eight *input* folders, including those reused and already audited in 352/354.
    dirs = {
        ('comparison','mix'):'扩阶A/histories/mix/fresh',
        ('comparison','expanded'):'扩阶A/histories/rock/fresh',
        ('comparison','proposal'):'长程布点A/histories/rock/comparison',
        ('untouched','proposal'):'长程布点A/histories/rock/untouched'}
    raw = {}
    for r in out['rows']:
        k,v = r['draw'],r['variant']
        name = dirs.get((k,v),'配对补全A/'+v+'/histories/'+r['label']+'/'+k)
        folder = run/name
        groups = []
        for part in read(folder/'audit.json')['blocks']:
            p = folder/('t%d.npz'%part['time'])
            case.assertEqual(digest(p),part['sha'])
            with np.load(p,allow_pickle=False) as a:
                case.assertEqual(a['raw'].shape,(12,16,560))
                valid = ((np.abs(a['raw'])<=1.e-8).all(2)&(a['floor']>0)&(a['settlement']<=1.e-12))
                np.testing.assert_array_equal(a['passed'],valid)
                groups.append(np.stack([a['sign'],valid]+[a[field] for field in eq.audit.KEYS],axis=2))
        x = np.vstack(groups).transpose(1,0,2)
        case.assertEqual(x.shape[:2],(16,240))
        rng = np.random.default_rng(r['seed'])
        np.testing.assert_array_equal(x[:,:,0],np.c_[np.arange(16),rng.integers(16,size=(16,239))])
        case.assertEqual(int((x[:,:,1]==0).sum()),r['failures'])
        case.assertEqual(int(x[:,:,1].all(1).sum()),r['complete'])
        raw[k,v] = x[:,:,2:]
        g = eq.audit.pair
        a = {field:x[:,:,i+2] for i,field in enumerate(eq.audit.KEYS)}
        for win in r['windows']:
            n = 22 if win['period']=='prior' else 26
            ref = read(g.OUT)['observations'][win['period']]
            values = []
            for i in range(16):
                for t in (20,42,64,86):
                    def lvl(key):
                        return a[key][i,t:t+n]
                    w = win['weight']
                    p,q = [np.diff(np.log(lvl(j))) for j in ('spot','q')]
                    stocks = np.diff(np.log(lvl('inv')*(1-w)+lvl('physical')*w))
                    basis = np.log(lvl('forward')/lvl('spot'))[1:]
                    y = np.stack((stocks,basis),axis=1)
                    xmat = np.column_stack([np.ones(n-1),p,q])
                    errors = y-xmat@np.linalg.lstsq(xmat,y,rcond=None)[0]
                    values.append([np.corrcoef(p,q)[0,1],np.corrcoef(p,stocks)[0,1],
                        np.corrcoef(errors.T)[0,1],np.corrcoef(stocks[:-1],q[1:])[0,1]])
            np.testing.assert_allclose(np.median(values,axis=0),win['median'][2:6],atol=1.e-10,rtol=0)
            values = np.asarray(values)
            case.assertEqual(win['inside'],int(((values>=ref['low'][:4])&
                                                (values<=ref['high'][:4])).all(1).sum()))
    for pair in out['contrasts']:
        k = pair['draw']
        d = np.log(raw[k,pair['target']])-np.log(raw[k,pair['source']])
        for i,field in enumerate(eq.audit.KEYS):
            b = pair['changes'][field]
            np.testing.assert_allclose([np.max(abs(d[:,:,i])),np.linalg.norm(d[:,:,i])/np.sqrt(3840)],
                                       [b['maximum'],b['rms']],atol=2.e-15,rtol=0)
    print('Independent check: 30,720 path months, 48 window groups and 6 contrasts.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        offline(Path(sys.argv[2]))
    else:
        unittest.main()
