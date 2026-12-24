"""LC 229. Calendar, level identities and direct covariance checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import plan_error as pe
from scripts.lc_evidence.record import close, intake, mapped, read, require, rows


def covscore(x,q,u):
    return np.cov(x,u)[0,1]/np.std(x,ddof=1)/np.std(q,ddof=1)


def dates(m,n=1):
    return str(np.datetime64(m,'M')-n)


class TestPlanError(unittest.TestCase):
    def test_controls(self):
        rng=np.random.default_rng(2035)
        x,q,u,old=rng.normal(size=(4,20))
        panel=[dict(case='smm',month=m,prior=a,current=a,q=b,f=b-c,
                    prev_error=d,lo=c-.05,hi=c+.05)
               for m,a,b,c,d in zip(pe.FULL,x,q,u,old,strict=True)]
        v=pe.profile(panel)
        self.assertAlmostEqual(v['lag'],covscore(x,q,u))
        controls=np.column_stack((np.ones(20),old,q-u))
        xr=x-controls@np.linalg.lstsq(controls,x,rcond=None)[0]
        self.assertAlmostEqual(v['lagged']['old_plan'],np.cov(xr,u)[0,1]/np.sqrt(np.var(x,ddof=1)*np.var(q,ddof=1)))
        self.assertAlmostEqual(v['bound'][1],covscore(x,q,u+.05*np.sign(x-x.mean())))
        with self.assertRaises(ValueError):
            pe.score(x,np.ones(20),u)
        with self.assertRaises(ValueError):
            pe.profile(panel[::-1])

    def test_calendar(self):
        rng=np.random.default_rng(101)
        t=pe.TONNES
        self.assertNotIn('2024-06',t)
        a,b,e=rng.normal(size=(3,len(t)))
        h=np.array(t,dtype='datetime64[M]').astype(int)
        for span in (1,3):
            vals=[]
            for start in range(h[0]-2,h[-1]-span+2):
                keep=(h<start)|(h>start+span+1)
                vals.append(covscore(a[keep],b[keep],e[keep]))
            got=pe.omit(t,a,b,e,span)
            self.assertEqual(len(vals),got['total'])
            self.assertAlmostEqual(min(vals),got['low']['value'])
            self.assertAlmostEqual(max(vals),got['high']['value'])

    def test_summary(self):
        summary=pe.validate(read(pe.OUT))
        self.assertEqual(summary['clock']['prior_after'],['2024-06','2025-01'])
        self.assertEqual(summary['results']['smm_inside']['n'],16)
        self.assertEqual(summary['results']['smm_tail']['quarter']['total'],19)
        self.assertEqual(summary['results']['smm']['quarter']['total'],20)
        self.assertEqual(summary['tail']['steel_tail']['intervals'][0]['low_days'],6)
        self.assertFalse(summary['estimation'])


def local(base,out):
    data=pe.validate(read(out/'audit.json'))
    require(data==read(pe.OUT),'Different public result')
    def saved(folder,name,summary):
        return mapped(rows(folder/name,read(summary)['local_sha256'][name]),'month')
    root=base/'排产时点_20261220'
    smm=saved(root/'预告版本/正式核验','same.csv',pe.pv.OUT)
    ton=saved(base/'生产决策_20261220/产量预期/实物量级','levels.csv',pe.ol.OUT)
    stock=saved(root/'库存口径/正式','monthly.csv',pe.pc.OUT)
    steel=mapped(rows(base/'生产决策_20261220/Mysteel/monthly.csv',
                       read(pe.pv.co.REF)['private_sha256']['monthly.csv']),'month')
    week=intake(base/'第一阶段_产业依据与方程检验/研究复核','lc_inventory.csv')
    weekly={r['date']:float(r['smelter_t']) for r in week}
    def tag(m,n=1):
        return sorted(d for d in weekly if d[:7]==m)[-n]
    cal=rows(out/'calendar.csv',data['local_sha256']['calendar.csv'])
    require([r['month'] for r in cal]==pe.FULL,'All releases')
    for r in cal:
        m=r['month']
        t=dates(m)
        require(r['first']==smm[m]['first_at'] and r['actual']==smm[m]['initial_at']
                and r['prior_tag']==tag(t) and r['earlier_tag']==tag(t,2)
                and r['prior_actual']==smm[t]['initial_at'],'Calendar clocks')
    raw=rows(out/'pairs.csv',data['local_sha256']['pairs.csv'])
    for key,info in data['results'].items():
        group=[r for r in raw if r['case']==key]
        def growth(m):
            if key.startswith('steel'):
                a=steel[m]
                return np.array([float(a[k]) for k in ('actual_t','planned_t')])/float(a['prior_t'])-1
            if key in ('tonnes','tonnes_log','no_base'):
                a=ton[m]
                q,f,b=[float(a[k]) for k in ('actual_t','projected_t','lag')]
                nums=np.array([q,f])
                if key=='tonnes_log':
                    return np.log(nums)-np.log(b)
                return nums-b if key=='no_base' else (nums-b)/b
            a=smm[m]
            logs=[float(a['book' if key=='smm_book' else 'initial']),
                  float(a['last' if key=='smm_last' else 'first'])]
            if key=='smm_log':
                return np.array(logs)
            factor=1.
            if key=='smm_daily':
                start=np.datetime64(m,'M')
                factor=float((start.astype('datetime64[D]')-(start-1).astype('datetime64[D]'))/
                             ((start+1).astype('datetime64[D]')-start.astype('datetime64[D]')))
            return np.exp(logs)*factor-1
        def inventory(m):
            if key in ('steel','steel_steel','smm_steel'):
                return float(stock[m]['text'])/float(stock[dates(m)]['text'])-1
            if 'tail' in key:
                return weekly[tag(m)]/weekly[tag(m,2)]-1
            n=2 if key=='smm_week' else 1
            a,b=weekly[tag(m,n)],weekly[tag(dates(m),n)]
            if key in ('smm_log','tonnes_log'):
                return np.log(a)-np.log(b)
            return a-b if key=='no_base' else (a-b)/b
        values=[]
        for line in group:
            m=line['month']
            q,f=growth(m)
            actual=[inventory(dates(m)),inventory(m),q,f]
            np.testing.assert_allclose(actual,[float(line[k]) for k in ('prior','current','q','f')],
                                       atol=1.e-10,rtol=0.)
            if line['prev_error']:
                u,v=growth(dates(m))
                close(float(line['prev_error']),u-v,1.e-11)
            values.append(actual)
        a,b,q,f=np.asarray(values).T
        close(covscore(a,q,q-f),info['lag'],1.e-11)
        close(covscore(b,q,q-f),info['current'],1.e-11)
        if key in data['tail']:
            for r in data['tail'][key]['intervals']:
                def prior(m):
                    ix=sorted(weekly).index(tag(dates(m)))-r['rank']+1
                    labels=sorted(weekly)
                    return weekly[labels[ix]]/weekly[labels[ix-1]]-1
                close(covscore([prior(z['month']) for z in group],q,q-f),r['lag'],1.e-11)
    print('Independent publication calendar and covariance replay:',len(raw),'scenario pairs.')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
