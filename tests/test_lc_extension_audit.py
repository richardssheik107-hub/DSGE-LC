"""Portable coverage tests and an optional frozen G6 positive/negative control."""
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import extension_audit as ext


def example():
    """Synthetic check grid. No archived results are needed here."""
    rec = dict(case='base_known',peak_group='t0',peak=0.,binding='identity',critical=0,
               slack=.5,settlement=0.,passed=True)
    for label,n in ext.COUNTS.items():
        raw = [dict(raw={'identity':0., 'reduced_crosscheck':0.},peak=0.,binding='identity',
                    settlement=0.,floor=.5,forecast=1.,premium=0.) for _ in range(n)]
        z = {k:np.zeros(n) for k in ext.FIELDS}
        z.update(spot=np.ones(n),forward=np.ones(n))
        rec[label] = ext.collect(label,raw,z)
    return rec


class TestExtensionAudit(unittest.TestCase):
    def test_order(self):
        for d in range(4):
            independent = [sum((digit//2)*8**k for k,digit in enumerate(reversed(path)))
                           for path in product(range(16),repeat=d)]
            ids = ext.groups(d)
            np.testing.assert_array_equal(ids, independent)
            np.testing.assert_array_equal(np.bincount(ids), np.full(8**d,2**d))
        with self.assertRaises(ValueError):
            ext.groups(4)

    def test_information(self):
        m = SimpleNamespace(c0=SimpleNamespace(q=5.))
        for case in ext.CASES:
            for i in range(3):
                loss,slot = ext.event(m,case,i)
                mica = .25 if case=='hard25' and i==0 else (.15 if case=='both_known' and i==1 else 0.)
                np.testing.assert_array_equal(loss,[0.,mica,0.])
                self.assertEqual(slot,1. if case=='both_known' and i==1 else 0.)
        with self.assertRaises(ValueError):
            ext.event(m,'both_surprise',1)

    def test_coverage(self):
        rec = ext.validate(example())
        self.assertEqual([rec[k]['n'] for k in ('t0','t1','t2','t3','probes','t4')],
                         [1,16,256,4096,8,128])
        self.assertEqual(ext.PROBE,[0,15,240,255,3840,3855,4080,4095])
        for label,field,replacement in [('probes','critical',1),('t2','n',64),('t3','slack',0.),
                                        ('t4','settlement',2.e-12),('t0','failed',1)]:
            old = rec[label][field]
            rec[label][field] = replacement
            with self.assertRaises(ValueError):
                ext.validate(rec)
            rec[label][field] = old
        rec['t2']['mean']['forecast'] += .1
        rec['t2']['mean']['premium'] += .1
        with self.assertRaises(ValueError):
            ext.validate(rec)

    def test_thresholds(self):
        self.assertTrue(ext.accepted(1.e-8,1.e-12,1.e-12))
        self.assertFalse(ext.accepted(1.1e-8,.1,0.))
        self.assertFalse(ext.accepted(0.,.1,1.1e-12))
        self.assertFalse(ext.accepted(0.,0.,0.))
        r = [dict(raw={'raw':0., 'reduced_crosscheck':0.}, peak=0.,binding='raw',
                  settlement=0.,floor=.1,forecast=1.,premium=0.) for _ in range(8)]
        r[5].update(peak=1.e-4,raw={'raw':-1.e-4,'reduced_crosscheck':0.})
        r[6]['floor'] = -.1
        r[7]['settlement'] = 2.e-12
        q = ext.collect('probes',r,{k:np.zeros(8) for k in ext.FIELDS})
        self.assertEqual((q['critical'],q['slack_at'],q['settlement_at']),(3855,4080,4095))
        self.assertEqual(q['failed'],3)
        self.assertFalse(q['passed'])


def local(base):
    """Use the original no-event controls unchanged, even for two deliberately wrong calendars."""
    m,f = ext.c.load(base/'夜间推进_20261223',ext.c.mc.ROLES['reference'])
    x = m.base[None].copy()
    x[0,:4] += m.eps[0]*m.p.shock_scales
    compressed = x.copy()
    blocks = []
    for _ in range(3):
        y,h,_ = f.adjusted(compressed)
        blocks.append(ext.c.encode(m,y,h))
        compressed = m.successors(compressed,m.recover(compressed,y,h))[:,::2].reshape(-1,27)
    v = np.vstack(blocks)
    for case in ext.CASES:
        rec,local_data = ext.audit(m,f,x,v,case)
        ext.validate(json.loads(json.dumps(rec,allow_nan=False)))
        if rec['passed'] != (case=='base_known'):
            raise AssertionError('Original no-event rule must fail under the two unsolved treatments')
        for label,n in ext.COUNTS.items():
            entries = local_data['raw'][label]
            if len(entries)!=n or max(max(abs(z) for z in row['raw'].values()) for row in entries)!=rec[label]['peak']:
                raise AssertionError('All condition errors must be retained')
        if case=='base_known':
            ids = [0,1,15,16,109,240,255,302,1025,2630,3840,3855,4080,4095]
            state = np.asarray(local_data['states']['t3'])[ids]
            direct = f(state)
            for field in ('spot','q','forward','inv','q_mica'):
                np.testing.assert_allclose(np.array(local_data['decisions']['t3'][field])[ids],
                                           direct[field],atol=1.e-12,rtol=0.)
        print(case,rec['passed'],rec['peak'],rec['binding'],flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
