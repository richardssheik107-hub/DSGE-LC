"""Independent centered projection and adjacent-vintage identities. --local BASE NIGHT SRC OUT."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import plan_levels as lv
from scripts.lc_evidence.record import close,read,require,rows


def direct(data,indices,kind):
    def column(k):
        return np.array([float(data[i][k]) for i in indices])
    x,g,h = [column(k) for k in ('x','y','f')]
    old = np.expm1(-column('remove_last_miss'))
    terms = [x,g,h,g-h,np.log1p(g),np.log1p(h)+np.log1p(old),-np.log1p(old),
             np.log1p(g)-np.log1p(h)]
    Y = np.column_stack(terms)
    Y -= Y.mean(0)
    if kind!='raw':
        X = np.column_stack([column('nominal'),column(kind+'_basis')])
        Q = np.linalg.qr(X-X.mean(0))[0]
        Y -= Q@(Q.T@Y)
    x,g,f,e,u,v,w,b = Y.T
    den = np.linalg.norm(x)*np.linalg.norm(g)
    scale = np.linalg.norm(x)*np.linalg.norm(u)
    original = dict(plan=x@f/den,miss=x@e/den,total=x@g/den,corr=np.corrcoef(x,e)[0,1],n=len(g))
    log = dict(plan_change=x@v/scale,base_effect=x@w/scale,execution=x@b/scale,
               forecast=x@(u-b)/scale,total=x@u/scale)
    return original,log


def local(base,night,src,out):
    v = lv.validate(read(lv.OUT))
    require(v==read(out/'audit.json'),'Output record')
    terms = rows(out/'terms.csv',v['local_sha256']['terms.csv'])
    previous = rows(src/'history.csv',read(lv.ex.OUT)['local_sha256']['history.csv'])
    source = {}
    for p in [base/'生产决策_20261220/Mysteel/monthly.csv',night/'排产延续A/核验/monthly.csv']:
        source.update({a['month']:a for a in rows(p)})
    quotes = {a['month']:a for a in rows(night/'报价时点E/links.csv') if
              (a['kind'],a['quote'],a['key'])==('rank','close','10')}
    cpi = {a['month']:a['release_date'] for a in rows(lv.ex.qc.q.lo.NBS)
           if a['series']=='CPI' and a['measure']=='mom'}
    for i,(row,old) in enumerate(zip(terms,previous,strict=True)):
        m = row['month']
        prev = sorted(source)[sorted(source).index(m)-1]
        quote = quotes[prev]
        require(m==old['month'] and row['cpi']==cpi[prev] and
                quote['current']<old['plan_release'][:10],'Source and cutoff')
        close(float(row['nominal']),float(quote['spot'])-float(quote['old_spot']))
        close(float(row['x']),float(old['x']))
        for k,a,b in [('plan_to_plan',(m,'planned_t'),(prev,'planned_t')),
                      ('remove_last_miss',(prev,'planned_t'),(prev,'actual_t')),
                      ('current_miss',(m,'actual_t'),(m,'planned_t'))]:
            close(float(row[k]),np.log(float(source[a[0]][a[1]])/float(source[b[0]][b[1]])),1.e-13)
    for tag,index in [('early',list(range(14))),('primary',list(range(14,24)))]:
        rec = v['results'][tag]
        for k in ('raw','close','settlement'):
            orig,log = direct(terms,index,k)
            for name,y in [('original',orig),('log',log)]:
                for j,val in y.items():
                    close(val,rec[k][name][j],1.e-12)
            removed = [direct(terms,[i for i in index if i!=t],k)[1] for t in index]
            for j,limits in rec[k]['omit'].items():
                z = [r[j] for r in removed]
                np.testing.assert_allclose(limits,[min(z),max(z)],rtol=0.,atol=1.e-12)
    print('Verified 24 different months, 6 full decompositions and 72 omissions')


class PlanLevels(unittest.TestCase):
    def test_archive(self):
        v = lv.validate(read(lv.OUT))
        for key,clock in [('early',[6,2,6]),('primary',[0,0,10])]:
            r = v['results'][key]
            self.assertEqual([r['cpi'][j] for j in ('prior','same','later')],clock)
            for k in ('raw','close','settlement'):
                x = r[k]
                bounds = x['omit']['plan_change']
                self.assertTrue(bounds[0]<bounds[1])
                if key=='primary':
                    self.assertLess(bounds[1],0.)
                else:
                    self.assertLess(bounds[0],0.)
                    self.assertGreater(bounds[1],0.)

    def test_constructed_panel(self):
        rng = np.random.default_rng(2034)
        sample = []
        for i in range(12):
            x,g,h,o,p,b = rng.normal(size=6)/8
            sample.append(dict(x=x,y=g,f=h,miss=g-h,nominal=p,close_basis=b,
                               plan_to_plan=np.log1p(h)+np.log1p(o),remove_last_miss=-np.log1p(o),
                               current_miss=np.log1p(g)-np.log1p(h)))
        expected = direct(sample,range(12),'close')[1]
        actual = lv.contributions(sample,['nominal','close_basis'])
        for k in actual:
            self.assertAlmostEqual(expected[k],actual[k],12)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
