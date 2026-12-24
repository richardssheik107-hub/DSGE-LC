"""Independent closed-form bounds and PDFium replay of the source calendar."""
from copy import deepcopy
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import contract_balance as cb
from scripts.lc_evidence.record import close, digest, read, require


def limits(key,name,report):
    return [w['value'] for w in report['result'][key]['bounds'][name]]


class TestContractBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=cb.validate(read(cb.OUT))

    def test_accounting_and_calendar(self):
        z=self.report['result']
        self.assertEqual([v['n'] for v in z['calendar']],[1,9,13])
        self.assertEqual(z['calendar'][1]['last_receipt'],'2025-11-20')
        self.assertEqual(z['daily']['earliest_with_daily_cap'],'2025-11-23')
        self.assertAlmostEqual(z['daily']['pooled_at_full_yield'],5.73)
        self.assertAlmostEqual(z['daily']['rounding_floor']['pooled'],9.07)
        np.testing.assert_allclose(z['daily']['possible_uncovered_october_in_month_total'],[49.5,49.63])
        flows=z['ledger']['months']
        self.assertAlmostEqual(flows[-1]['plan_minus_accepted'],1670.-1274.9)
        self.assertAlmostEqual(flows[-1]['own_minus_accepted'],1314.9-1274.9)
        self.assertAlmostEqual(flows[-1]['plan_minus_available'],355.1)

    def test_bounds_without_optimization(self):
        z=self.report
        nov_min=360+30
        nov_max=660-210
        dec_surplus=584.9-570
        b1_min=660+584.9-(1070+570-1200)
        b1_max=nov_max+584.9-10.5
        self.assertGreater(b1_min,800)
        for name,bounds in [('nov_credited_dec',[dec_surplus,1070-660]),
                            ('nov_b1_credited_dec',[0,800-nov_min]),
                            ('b1_nov',[nov_min,nov_max]),('b1_dec',[b1_min-nov_max,584.9-10.5]),
                            ('b1_cumulative',[b1_min,b1_max])]:
            np.testing.assert_allclose(limits('closed',name,z),bounds)
        np.testing.assert_allclose(limits('b1_first','nov_b1_credited_dec',z),[800-nov_max,800-nov_min])
        np.testing.assert_allclose(limits('added_orders','nov_credited_dec',z),[0.,1070.-660.])
        _,d=cb.source_data()
        for amount in [0.,1.,14.8,14.9,15.,100.]:
            answer=cb.transport(d,extra=amount)['bounds']['nov_credited_dec'][0]['value']
            self.assertAlmostEqual(answer,max(0.,dec_surplus-amount))

    def test_originals_not_physical_labels(self):
        for label in ('amendment_observed','gate_times_observed'):
            with self.assertRaises(ValueError):
                cb.validate(dict(self.report,**{label:True}))
        bad=deepcopy(self.report)
        bad['result']['closed']['bounds']['nov_credited_dec'][0]['alloc'][-1]=1.
        with self.assertRaises(ValueError):
            cb.validate(bad)
        ref,d=cb.source_data()
        ref['pairs']['B1'][0][1]='12-01'
        with self.assertRaises(ValueError):
            cb.calendar(ref['pairs'])
        with self.assertRaises(ValueError):
            cb.transport(d,priority=True,extra=1.)


def local(root,out):
    import pypdfium2 as pdf
    ref,d=cb.source_data()
    report=cb.validate(read(out/'audit.json'))
    require(report['checked']==read(cb.OUT)['checked'],'Original artifacts')
    for key,row in ref['sources'].items():
        file=root/row['file']
        require(digest(file)==report['checked'][key],'Filing digest')
        with pdf.PdfDocument(file) as volume:
            def page(n,compact=True):
                p=volume[n-1]
                t=p.get_textpage()
                text=t.get_text_bounded()
                t.close()
                p.close()
                return re.sub(r'\s+','',text) if compact else text
            if key=='djn':
                require('生产量吨1,314.90100.00%库存量吨40.00' in page(18),'Year-end balance')
                continue
            if key=='dj3q':
                require(len(volume)==10 and all('吨' not in page(i) for i in range(1,11)),
                        'Cannot attribute consolidated amounts')
                continue
            i,j,k,m,r,u=((43,16,39,60,52,53) if key=='sxd' else (54,26,49,75,65,66))
            pairs=re.findall(r'(1[012]-\d\d)\s+(1[012]-\d\d)',page(i,False)+'\n'+page(i+1,False))
            require([list(v) for v in pairs]==sum(ref['pairs'].values(),[]),'PDFium day pairs')
            latest=max(a for a,b in pairs if b.startswith('11'))
            end=max(b for a,b in pairs if b.startswith('11'))
            require(latest=='11-19' and end=='11-20','Final November sale')
            def value(n,pat):
                return float(re.search(pat,page(n))[1])
            capacity=value(j,r'实际产能为([\d.]+)吨/天')
            produced=value(k,r'合计自产电池级碳酸锂([\d.]+)吨')
            input_t=value(r,r'11月运抵原材料(\d+)吨')
            toll=value(u,r'11月交付(\d+)吨')
            rate=value(u,r'加工收率(\d+)%')/100.
            target=report['result']['daily']
            require('30.0030.0030.00-' in page(m) and '1,070.00660.00300.00360.00' in page(m)
                    and '570.00584.90440.00144.90' in page(m),'Orders and credits')
            close(target['own_gap_at_last_bill'],30+660-toll-produced)
            close(target['own_gap_at_last_accept'],30+660-toll-produced-capacity)
            close(target['pooled_at_contract_yield'],30+660-produced-capacity-input_t*rate)
            close(d['months'][1]['delivered_input'],input_t)
            print(key,'23 date pairs and three cutoffs verified')
    print('All four filings independently checked.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
