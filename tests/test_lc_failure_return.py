"""Test the chronological mapping, equation extrema and archived controls."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import failure_return as rr
from scripts.lc_evidence.record import read,digest,require


def local(source,bank,out):
    v = rr.validate(read(rr.OUT))
    require(v==read(out/'audit.json'),'Portable and private')
    for c in v['cases']:
        l = c['label']
        path = out/l/'raw.npz'
        original = source/l/'replay.npz'
        control = bank/l/'transfer.npz'
        require(digest(path)==c['file'] and digest(original)==c['original'] and
                digest(control)==c['control'] and digest(bank/l/'rule.npz')==c['policy'],'Hashes')
        with np.load(path,allow_pickle=False) as z,np.load(original,allow_pickle=False) as a,\
             np.load(control,allow_pickle=False) as b:
            np.testing.assert_array_equal(z['key'],a['key'])
            np.testing.assert_array_equal(z['columns'],a['columns'])
            np.testing.assert_array_equal(z['columns'],b['columns'])
            require((np.abs(a['raw'][0]).max(1)>1.e-8).all(),'Original failures')
            n = len(np.unique(z['key'],axis=0))
            require(z['raw'].shape==(c['n'],560) and c['n']==n,'Counts')
            err = np.maximum(z['raw'].max(1),-z['raw'].min(1))
            cash,slack = z['settlement'],z['floor']
            np.testing.assert_array_equal(err,z['peak'])
            failed = (err>1.e-8)|(cash>1.e-12)|(slack<=0)
            require((int(sum(failed)),max(err),max(cash),min(slack))==
                    (c['failed'],c['peak'],c['cash'],c['floor']),'Thresholds')
            print(l,n,int(failed.sum()),float(err.max()))


class FailureReturn(unittest.TestCase):
    def test_public(self):
        v = rr.validate(read(rr.OUT))
        self.assertEqual(sum(c['n'] for c in v['cases']),1396)
        v['cases'][0]['policy'] = '0'*64
        with self.assertRaises(ValueError):
            rr.validate(v)

    def test_false_pass(self):
        v = read(rr.OUT)
        v['cases'][1].update(failed=0,peak=1.01e-8)
        with self.assertRaises(ValueError):
            rr.validate(v)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
