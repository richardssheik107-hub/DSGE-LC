"""Independent rate-corner enumeration. Private replay uses the original dates and quote levels."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import route_calendar_split as rc
from scripts.lc_evidence.record import doc, mapped, measurement, read, rows


def evaluate(p,r,rates,ix,normal=True):
    """Center by all pairwise products, using observed r for both denominators."""
    a,b=np.triu_indices(len(ix),1)
    i,j=ix[a],ix[b]
    diff=p[i]-p[j]
    raw=(rates[:,i]-rates[:,j])@diff
    if not normal:
        return raw/len(ix)
    return raw/(np.linalg.norm(diff)*np.linalg.norm(r[i]-r[j]))


class TestRouteSplit(unittest.TestCase):
    def test_archive(self):
        d=rc.validate(read(rc.OUT))
        x=d['slots']['10']
        self.assertTrue(x['short']['u'][0]<0.<x['short']['u'][2])
        self.assertGreater(x['short']['c'][0],0.)
        for entry in d['slots'].values():
            self.assertLess(entry['long']['u'][2],0.)
            self.assertLess(entry['increment']['u'][2],0.)
            self.assertEqual(entry['strongest_negative_update'],'2025-08')

    def test_adjacent(self):
        # Adjacent differences share the level at the common date.
        z=np.array([[1.,2.,3.],[2.,3.,4.],[3.,4.,5.]])
        v=rc.split(np.ones(2),np.array([1.,2.]),z)
        np.testing.assert_allclose(v['u'],[0.,2.,4.])
        np.testing.assert_allclose(v['c'],[-1.,1.,3.])
        with self.assertRaises(ValueError):
            rc.bracket(np.array([.5]),np.array([70.]),.5)

    def test_all_corners(self):
        rng=np.random.default_rng(142)
        p,r=rng.normal(size=(2,15))
        u=rc.bracket(*rng.uniform(30.,80.,size=(2,16)),.5)
        z,details=rc.measure(p,r,u)
        bits=np.arange(2**16)[:,None] >> np.arange(16) & 1
        rates=np.diff(np.where(bits,u[0],u[2]),axis=1)
        rates=np.vstack([rates,np.diff(u[1])])
        a,b=np.arange(11),np.arange(15)
        # Explicit products of each realized growth vector at all endpoint choices.
        def num(i):
            return rates[:,i]@(p[i]-p[i].mean())
        def corr(i):
            return num(i)/np.sqrt(np.var(p[i])*np.var(r[i]))/len(i)
        for k,v in [('short',corr(a)),('long',corr(b)),('increment',num(b)-num(a)),
                    ('shift',corr(b)-corr(a))]:
            np.testing.assert_allclose(z[k]['u'],[v.min(),v[-1],v.max()],atol=1.e-12,rtol=0.)


def local(base,folder):
    panel=read(rc.OUT)
    dates=rc.PLAN['levels']
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    rows1=mapped(rc.ud.rd.sr.cost.panel(base),'month')
    daily=mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    sequence=sorted({r['trade_date'] for r in rows(home/'补采_期货/数据表/market.csv',
                       read(doc('gfex_extra'))['local_sha256']['market.csv'])})
    def z(k):
        return np.array([float(rows1[t][k]) for t in dates])
    real=rc.pc.qa.bridge.tp.tc.ec.rates.cpi()
    q=np.array([[float(daily[d]['P'])/real[m][0] for d in [t for t in sequence if t[:7]==m][:10]]
                for m in dates])
    r=np.diff(np.log(z('mica_t'))-np.log(z('sc_t')))
    u=np.diff(np.log(z('mica_pct'))-np.log(z('sc_pct')))
    vals=np.stack([r,u,r-u])
    details=rows(folder/'calendar.csv',panel['local_sha256']['calendar.csv'])
    changed=rows(folder/'quote_months.csv',panel['local_sha256']['quote_months.csv'])
    for k,a in panel['slots'].items():
        p=np.diff(np.log(q.mean(1) if k=='mean10' else q[:,int(k)-1]))
        def calc(ix,c=True):
            return evaluate(p,r,vals,ix,c)
        i,j=np.arange(11),np.arange(15)
        for field,y in [('short',calc(i)),('long',calc(j)),('increment',calc(j,False)-calc(i,False)),
                        ('shift',calc(j)-calc(i))]:
            got=a[field]
            np.testing.assert_allclose(y,[got['total'],got['u'][1],got['c'][1]],atol=1.e-11,rtol=0.)
        for row in details:
            if row['slot']!=k:
                continue
            t=dates.index(row['date'])
            label=row['kind']
            if label=='prefix':
                value=calc(j[:t])
            elif label=='add':
                value=calc(j[:t],False)-calc(j[:t-1],False)
            else:
                key,n=label.split('_')
                value=calc(np.delete(i if key=='short' else j,np.arange(t-1,t-1+int(n))))
            np.testing.assert_allclose(value,[float(row[col]) for col in ('total','u','c')],atol=1.e-11,rtol=0.)
    for row in changed:
        n=rc.PLAN[row['window']]
        p=np.log(q[:n+1,int(row['start'])-1])
        s=p.copy()
        t=dates.index(row['month'])
        s[t]=np.log(q[t,9])
        added=evaluate(np.diff(s)-np.diff(p),r,vals,np.arange(n),False)
        np.testing.assert_allclose(added[0],float(row['term']),atol=1.e-11,rtol=0.)
    print(len(details),len(changed),'all private comparisons agree')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
