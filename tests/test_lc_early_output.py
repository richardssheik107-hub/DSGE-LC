"""Portable tests. No requests, workbook or redistributable survey extracts."""
from itertools import product
import unittest
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from scripts.lc_evidence import early_output as e, early_output_vintage as vintage
from scripts.lc_evidence.record import read

pv=e.pv


class EarlyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # HiGHS owns a process-wide thread pool. Keep its explicit one-thread
        # jobs independent of other tests that initialize it with defaults.
        cls.solver = ProcessPoolExecutor(1, mp_context=get_context('spawn'))
        cls.addClassCleanup(cls.solver.shutdown)

    def test_archives(self):
        r=read(e.OUT)
        z=e.validate(r)
        self.assertTrue(all(t['original'] for t in r['source']['raw']))
        self.assertEqual(len({v['sha256']for v in pv.SOURCES}),len(pv.SOURCES))
        self.assertNotIn('residual',z['dates'])
        self.assertEqual(z['pulses']['strongest']['month'],'2020-02')
        self.assertLess(z['pulses']['strongest']['ratio'],32/33)
        self.assertEqual(z['release']['fields']['mom']['typo'],[12])
        self.assertEqual(z['release']['fields']['total']['outside'],[])
        self.assertFalse(z['release']['annual']['review_within'])
        self.assertTrue(z['release']['annual']['december_within'])

    def test_corruption(self):
        for change in ('hash','count','curve'):
            r=read(e.OUT)
            if change=='hash':
                r['source']['raw'][0]['sha256']='0'*64
            if change=='count':
                r['summary']['release']['fields']['yoy']['matches']-=1
            if change=='curve':
                r['summary']['sensitivity']['12']['centers']['early']['same']+=.01
            with self.assertRaises(ValueError):
                e.validate(r)

    def test_holidays(self):
        before=pv.holidays(True)
        after=pv.holidays(False)
        self.assertEqual((sum(before),sum(after)),(44,47))
        np.testing.assert_equal(after-before,np.r_[1,2,np.zeros(67)])
        np.testing.assert_equal(after[24:26],[1,6])
        np.testing.assert_equal(after[60:62],[4,4])
        rng=np.random.default_rng(91)
        p=rng.normal(size=69)
        q=np.log(e.DAYS-after)
        q[4:]+=rng.normal(size=65)
        got,terms,traces=e.calendar(p,q)
        self.assertEqual(len(traces),69*6)
        np.testing.assert_allclose(np.diff(q[:3]),terms['final_calendar'])
        np.testing.assert_allclose(np.diff(q[:3]),sum(np.array(terms[k]) for k in
                                     ('month_length','plan_effect','extension')),atol=1e-11)
        self.assertEqual(got['planned_0.0'],got['final_0.0'])

    def test_preview_parser(self):
        msg=('2020年2月中国碳酸锂产量为1.20万吨，环比下滑9.0%%，同比增加10%。'
             '1-2月累计产量3万吨，累计同比减少18%。登录后查看全文')
        item,flag=pv.parse_month(msg,2)
        self.assertTrue(flag)
        self.assertEqual(item['total'],(12000.,50.))
        self.assertEqual(item['mom'],(-9.,.05))
        self.assertEqual(item['ytd'],(30000.,5000.))
        self.assertEqual(item['yoy_ytd'],(-18.,.5))
        with self.assertRaises(ValueError):
            pv.parse_month(msg,3)
        with self.assertRaises(ValueError):
            pv.parse_month(msg.replace('产量为','产量预计为'),2)

    def test_two_year_relaxation(self):
        z=vintage.validate(read(vintage.OUT))
        fits={(x['end'],x['mode'],x['name']):x for x in z['rows']}
        self.assertTrue(fits[3,'all','original']['fits'])
        self.assertFalse(fits[4,'all','vary_2020']['fits'])
        self.assertTrue(fits[4,'all','vary_2019']['fits'])
        self.assertFalse(fits[12,'no_dec_typo','vary_both']['fits'])
        self.assertTrue(fits[12,'no_annual_growth','original']['fits'])
        self.assertGreater(fits[12,'all','vary_both']['lower'],837.)
        # Positive prior-year volumes imply a weighted average of the two rates.
        self.assertAlmostEqual(min(8.5-.05,8.6-.05)-(6.4+.05),2.)

    def test_synthetic_vintage_inconsistency(self):
        history=np.full(24,100.)
        a=dict(j=1,typo=False,values=dict(total=(100.,.5),mom=(0.,.05),yoy=(0.,.05)))
        b=dict(j=2,typo=False,values=dict(total=(100.,.5),mom=(0.,.05),yoy=(0.,.05),
                                           ytd=(200.,.5),yoy_ytd=(0.,.05)))
        args=[a,b]
        self.assertTrue(self.solver.submit(vintage.fit,args,'all',(False,False),history).result()[0]['fits'])
        b['values']['yoy_ytd']=(-10.,.05)
        z,traces=self.solver.submit(vintage.fit,args,'all',(True,True),history).result()
        self.assertFalse(z['fits'])
        self.assertGreater(z['lower'],1.)
        self.assertLess(z['upper']-z['lower'],1e-6)
        # Independently inspect the proposed witness in the unscaled units.
        x=np.array(traces['x'])
        actual=max(t@x-y for _,t,y in vintage.pairs(args,'all'))
        self.assertAlmostEqual(actual,z['upper'],places=8)

    def test_box(self):
        rng=np.random.default_rng(1928)
        q=rng.normal(scale=.08,size=69)+4.
        box=np.stack([np.exp(q[:3]),np.full(3,15.)],axis=1)
        got=e.rounding(q,box)
        ratios=[]
        for offset in product([-1,0,1],repeat=3):
            v=q.copy()
            v[:3]=np.log(box[:,0]+box[:,1]*offset)
            ratios.append(np.var(np.diff(v[34:]),ddof=1)/np.var(np.diff(v[:34]),ddof=1))
        self.assertAlmostEqual(got['ratio_low'],min(ratios),places=12)
        self.assertGreaterEqual(got['ratio_high']+1e-12,max(ratios))
        self.assertAlmostEqual(got['ratio_high'],got['maximizing'],places=11)

    def test_unspecified_change_at_any_date(self):
        r=np.random.default_rng(912)
        p,q=r.normal(size=(2,12))
        for i in range(12):
            y,stat=e.pulse(p,q,[i])
            if 0<i<11:
                self.assertAlmostEqual(y[i],.5*(q[i-1]+q[i+1]))
            for amount in np.linspace(-2.,2.,15):
                z=y.copy()
                z[i]+=amount
                self.assertGreaterEqual(np.var(np.diff(z),ddof=1)+1e-12,stat['residual_var'])
            self.assertAlmostEqual(stat['event_same']+stat['remainder_same'],
                                   np.corrcoef(np.diff(q),np.diff(p))[0,1])


if __name__=='__main__':
    unittest.main()
