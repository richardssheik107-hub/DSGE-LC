"""Audit all blocks and all joint comparisons; same independent routines as the previous cohort."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import ratio_joint as rj
from scripts.lc_evidence.record import read,require
from tests import test_lc_joint_comparison as original


def public():
    v = rj.validate(read(rj.OUT))
    expected = [('ratio',s,l,g) for g in ('first','long') for s in (4,1) for l in original.RHO]
    require([original.key(k) for k in v['cases']]==expected,'Full paired design')
    for group in ('first','long'):
        u = original.public(group)
        for i,o in enumerate(u['cases']):
            r = v['cases'][i+6*(group=='long')]
            n,t,_ = original.DRAWS[group]
            require(o['policy']==r['policy'] and r['points']==n*t and
                    r['market']['count']==n*len(original.starts(group)),'Matched sampling')
    return v


def local(base,old,root,out):
    v = public()
    require(v==read(out/'audit.json'),'Local certificate')
    for u in v['cases']:
        original.metadata(base,old,root,u)
    for k,bounds in original.observed(base).items():
        original.close(bounds,v['observed'][k],1.e-10)
    print('Windows and retained failures:',original.audit_tables(root,out,v))


class RatioJoint(unittest.TestCase):
    def test_complete(self):
        v = public()
        self.assertEqual(sum(u['points'] for u in v['cases']),57600)
        self.assertEqual(sum(u['market']['count'] for u in v['cases']),2784)
        self.assertEqual(len({r['ratio'] for r in v['cases']}),6)
        for u in v['cases']:
            self.assertTrue(np.isfinite(u['market']['miss_decomposition']).all())
            self.assertLessEqual(u['market']['criteria'],u['market']['count'])

    def test_reject_wrong_training(self):
        v = read(rj.OUT)
        v['cases'][7]['training'] = 'b'*64
        with self.assertRaises(ValueError):
            rj.validate(v)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
