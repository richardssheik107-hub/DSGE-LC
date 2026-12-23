"""Price-target and hedge accounting, chronology, sharp cell limits and optional full replay."""
import itertools
import unittest
from pathlib import Path
import sys

import numpy as np

from scripts.lc_evidence import quote_use as q
from scripts.lc_evidence.record import read, rows


class QuoteUse(unittest.TestCase):
    def test_clock(self):
        series = [dict(start=i,expiry=i+1,p=100.,f=100.+i) for i in range(8)]
        raw=q.median_forecast(series,'f','p')
        self.assertEqual(raw[:2],[(0,100.),(0,100.)])
        self.assertEqual(raw[4],(3,100.))
        self.assertEqual(raw[5],(4,101.5))
        series[4]['f']=5000.
        self.assertEqual(q.median_forecast(series,'f','p')[5],raw[5])

    def test_account(self):
        r=dict(spot10=100.,expiry_spot=91.,entry=101.,exit=95.,exit_spot=92.)
        d=q.account(r,'entry','exit')
        self.assertEqual(d,dict(cash=-9.,hedged=-3.,upfront=1.,later=-1.,spread=-3.))
        r.update(exit=86.,exit_spot=80.)
        self.assertEqual(q.account(r,'entry','exit')['hedged'],6.)

    def test_missing(self):
        self.assertIsNone(q.positive([],dict(vol=0.,amount=0.)))
        with self.assertRaises(ValueError):
            q.positive([],dict(vol=1.,amount=100.))
        a = [dict(vol=1.,amount=5.,date=1)]*2
        with self.assertRaises(ValueError):
            q.positive(a,dict(vol=2.,amount=10.))

    def test_adverse_bounds(self):
        for delta,low,spread,u in itertools.product(range(-6,7),range(-4,5),range(5),range(4)):
            high=low+spread
            exact=min(abs(x)-abs(x-p) for x in range(delta-u,delta+u+1)
                      for p in range(low,high+1))
            self.assertEqual(q.weakest(delta,low,high,u),exact)
        with self.assertRaises(ValueError):
            q.weakest(1.,3.,2.,1.)
        toy=dict(expiry_spot=120.,spot10=100.,start_lo=100.,start_hi=100.,end_lo=110.,end_hi=110.)
        b=q.lower_envelope([toy]*6,'start','end')
        np.testing.assert_allclose(b['error_radius'],[15.]*3)

    def test_scores(self):
        data=q.validate(read(q.OUT))
        self.assertEqual(data['price']['all/expiry_spot/level/close10']['improvement'],-9.5)
        self.assertEqual(data['hedge']['all/close10/day10']['unavailable'],3)
        self.assertEqual(data['hedge']['all/close10/prior_end']['score']['improvement'],1829.)
        self.assertEqual(data['hedge']['all/close10/prior_end']['envelope']['bar_gain'][0],1457.5)


def independent(folder):
    """Rebuild price forecasts, all nominal cash errors and rectangle bounds with vector algebra."""
    ref = q.validate(read(q.OUT))
    d=rows(folder/'contracts.csv',ref['local_sha256']['contracts.csv'])
    for f,sha in ref['local_sha256'].items():
        rows(folder/f,sha)
    def v(k):
        return np.array([float(t[k]) if t[k] else np.nan for t in d])
    def mae(u):
        return np.nanmean(abs(u))
    def cmp(y,z,item):
        flag=np.isfinite(z)
        x=y[flag]
        zz=z[flag]
        g=abs(x)-abs(zz)
        assert item['n']==len(x) and item['win']==(g>0).sum()
        calc=[mae(x),mae(zz),np.linalg.norm(zz)/np.sqrt(len(zz)),np.std(zz),g.mean()]
        np.testing.assert_allclose(calc,[item[k] for k in ['base_mae','mae','rms','sd','improvement']])
        for m,h in [(1,'drop_one'),(3,'drop_three')]:
            a=np.array([np.mean(np.delete(g,np.arange(i,i+m))) for i in range(len(g)-m+1)])
            np.testing.assert_allclose([a.min(),a.max()],item[h])
    def guard(g):
        return [g.mean(),(g.sum()-g.max())/(len(g)-1),
                (g.sum()-np.convolve(g,np.ones(3),mode='valid').max())/(len(g)-3)]
    for key,item in ref['price'].items():
        w,target,method,tag=key.split('/')
        a,b=ref['plan']['windows'][w]
        def pred(k):
            diff=v(target)-v(k)
            # This archive is a chain. At t the immediately preceding contract expires on t.
            shift=np.zeros(len(diff))
            if method=='median':
                for i in range(5,len(shift)):
                    shift[i]=np.median(diff[:i-1])
            return (diff-shift)[a:b]
        cmp(pred('spot10'),pred(tag),item)
    for key,item in ref['hedge'].items():
        w,k,h=key.split('/')
        a,b=ref['plan']['windows'][w]
        delta=(v('expiry_spot')-v('spot10'))[a:b]
        err=delta+(v(k)-v(h))[a:b]
        cmp(delta,err,item['score'])
        r=item['envelope']
        if r:
            def bound(u):
                g=[]
                for s,e,m in itertools.product(['lo','hi'],['lo','hi'],[-1,1]):
                    residual=delta+u*m+(v(k+'_'+s)-v(h+'_'+e))[a:b]
                    g.append(abs(delta+u*m)-abs(residual))
                return guard(np.min(g,axis=0))
            np.testing.assert_allclose(bound(0.),r['bar_gain'],atol=1.e-8)
            for j,limit in enumerate(r['error_radius']):
                if limit is not None:
                    assert bound(limit-.01)[j]>0 and bound(limit+.01)[j]<=0
    print('Replayed', len(ref['price']), 'price and', len(ref['hedge']), 'cash comparisons')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        independent(Path(sys.argv[2]))
    else:
        unittest.main()
