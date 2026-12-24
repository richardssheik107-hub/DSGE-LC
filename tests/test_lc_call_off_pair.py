import csv
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import call_off_pair as a
from scripts.lc_evidence.record import check_hashes, digest, read, require


def certificate():
    doc = a.validate(read(a.OUT))
    for r in doc['cases']:
        require(max(r['root_peak'],r['return_peak'])<1.e-8 and r['floor']>0
                and r['settlement']<1.e-12 and not r['failed'] and not r['terminal_failures'],
                'Reported finite coverage')
        require(r['paired_cost_bp'][0]>0 and r['total']['predicted']==r['total']['aligned']==28,
                'Opening contrast')
        counts = r['total']
        require(counts['same_free']==28 and counts['same_prepared']==0 and
                counts['same_output']==0 and counts['same_price']==0 and counts['same_next_q']==28,
                'Economic signs')
        low,mean,high = counts['threshold']
        require(0<low<=mean<=high and (high<1 if r['s']==4 else low>1),'Cutoff')
    return doc


class TestTiming(unittest.TestCase):
    def test_inputs_and_results(self):
        v = certificate()
        self.assertEqual(sum(r['trees'] for r in v['cases']),168)
        self.assertEqual(sum(r['rechecked_without_optimizer_trace'] for r in v['cases']),147)

    def test_cannot_drop_failures(self):
        v = deepcopy(certificate())
        v['cases'][1]['terminal_failures'] = 1
        with self.assertRaises(ValueError):
            a.validate(v)

    def test_timing_and_fee(self):
        m = a.tr.c.CallOff(4,1.)
        x = m.center[None].copy()
        levels = m.positive_anchor[None].copy()
        for frac in [-.01,.01]:
            levels[0,24] = 1.+frac
            z = m.recover(x,levels,np.zeros((1,3)))
            y = m.successors(x,z).reshape(16,28)
            false = np.tile(m.positive_anchor,(16,1))
            f = m.recover(y,false,np.zeros((16,3)))
            np.testing.assert_allclose(z['due']+f['due'],x[:,19]+y[:,19],rtol=0,atol=1.e-13)
            np.testing.assert_allclose(z['fee_move'],.5*frac**2*m.P*m.C,rtol=0,atol=1.e-13)
            self.assertTrue((m.successors(y,f)[:,:,27]==0.).all())


def local(work):
    v = certificate()
    summary = work/'改期汇总B'
    require(read(summary/'audit.json')==v and
            digest(summary/'pairs.csv')==v['local_sha256']['pairs.csv'],'Output')
    with (summary/'pairs.csv').open(encoding='utf-8-sig') as fh:
        pairs = list(csv.DictReader(fh))
    require(len(pairs)==84,'All observations')
    step = 0
    for case in v['cases']:
        top,tail = [work/d/str(case['s']) for d in ('双期重求B','续期检查B')]
        r,s = (read(p/'audit.json') for p in (top,tail))
        check_hashes(r,a.tr.FILES)
        check_hashes(s,a.reentry.FILES)
        require(case['source']==digest(top/'audit.json')==s['input'] and
                case['continuation']==digest(tail/'audit.json'),'Fingerprints')
        peaks,checkpoints = [],[]
        anchor = a.tr.c.CallOff(case['s'],1.).C
        for j,(t,i) in enumerate(a.tr.starts()):
            pair = pairs[step]
            step += 1
            require((case['s'],t,i)==tuple(int(pair[k]) for k in ('s','t','i')),'Matched case')
            levels = []
            for k in (2*j,2*j+1):
                c,d = r['cases'][k],s['cases'][k]
                name = f't{t}_p{i}_d{k%2}.npz'
                require(name==c['file']==d['file'] and c['hash']==digest(top/name) and
                        d['hash']==digest(tail/name),'Event fingerprint')
                with np.load(top/name) as bank:
                    x,y,terminal = bank['x'][0],bank['y'][0],bank['end']
                    z,f = bank['root'][0],bank['child']
                    move = z[7]-x[19]
                    require(abs(move+bank['controls'][26]*anchor)<1.e-11,'Raised or deferred')
                    np.testing.assert_allclose(y[:,27],-move,atol=1.e-13,rtol=0)
                    np.testing.assert_allclose(f[:,7],.75*z[4]+.25*x[5]-move,atol=1.e-13,rtol=0)
                    require(np.all(terminal[:,:,27]==0.) and bank['floors'].min()>0 and
                            bank['settle'].max()<1.e-12 and bank['raw'].shape[0]==17,
                            'Event constraints')
                    levels.append((z,f,x))
                    peaks.append(abs(bank['raw']).max())
                with np.load(tail/name) as b:
                    require(b['raw'].shape[0]==256 and len(b['invalid'])==0 and
                            b['floor'].min()>0 and b['settlement'].max()<1.e-12,'G6 re-entry')
                    checkpoints.append(abs(b['raw']).max())
            (z,f,x),(u,w,y) = levels
            np.testing.assert_array_equal(x,y)
            dI = u[5]-z[5]
            dE = .75*.25/.99*(u[4]-z[4])
            tests = dict(free=dI,prepared=dE,all_stock=dI+dE,critical=-dI/dE,
                         move=z[7]-u[7],next_q=(w[:,2]-f[:,2]).mean(),
                         premium=(w[:,0]-f[:,0]).mean()-(u[1]-z[1]),basis=u[1]-z[1]-u[0]+z[0])
            for k,b in tests.items():
                require(abs(float(pair[k])-b)<2.e-10,'Independent '+k)
        require(max(peaks)==case['root_peak'] and max(checkpoints)==case['return_peak'],'Raw peaks')
    print('84 pairs; 168 roots; 2688 reversal states; 43008 G6 continuation states')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
