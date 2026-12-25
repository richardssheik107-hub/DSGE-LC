"""Reconcile economic labels for the three stock weights used in section 299."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_market as sm
from scripts.lc_evidence.record import read, require


def check(z):
    i,h,b,c = (z[k] for k in ('inv','physical','earmarked','client'))
    require((b>0.).all() and (c>0.).all(), 'Non-sale stocks')
    np.testing.assert_allclose(i+b+c,h,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(b,c,atol=1.e-12,rtol=0.)
    for w,ledger in zip((0,.5,1),(i,i+b,h),strict=True):
        np.testing.assert_allclose(i+w*(h-i),ledger,atol=1.e-12,rtol=0.)


class Weights(unittest.TestCase):
    def test_plan_and_frozen_shares(self):
        self.assertEqual(sm.PLAN['stock'],[.5,0,1])
        for group,l in sm.CONFIG:
            cls = sm.t.rule.ss
            m = cls.Supply(cls.spec(l)) if group=='supply' else cls.ja.Joint(
                dict(label=l,s=1 if group=='reference1' else 4))
            self.assertEqual(m.tau,.5)

    def test_equal_quantities_do_not_identify_title(self):
        row = dict(inv=np.array([7.]),physical=np.array([9.]),earmarked=np.array([1.]),client=np.array([1.]))
        check(row)
        with self.assertRaises(AssertionError):
            check(dict(row,earmarked=np.array([.5]),client=np.array([1.5])))


def local(night,expanded,supply,market):
    total = 0
    pub = sm.validate(read(sm.OUT))
    for group,l in sm.CONFIG:
        meta,_ = sm.verify(market,group,l)
        require(meta['sha']==next(x['source'] for x in pub['results'] if x['group']==group and x['label']==l),
                'Window data')
        for d in sm.PLAN['designs']:
            h,z,m = sm.t.frozen(night/'交互A',expanded,supply,group,l,d)
            require(h['archive']==meta['inputs'][d]['archive'] and m.tau==.5,'Physical split')
            check(z)
            total += z['inv'].size
    require(total==115200,'All dates')
    print('Three mappings checked on',total,'original dates.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
