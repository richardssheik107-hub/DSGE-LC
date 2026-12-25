"""Use direct growth differences and attainable endpoint choices, independently of emp_split."""
import itertools
import math
import sys
import unittest
from copy import deepcopy
from pathlib import Path
import numpy as np

from scripts.lc_evidence import emp_split as s
from scripts.lc_evidence.record import require,read,rows,months


def verify_one(pair,rate,reference,days,lag,mask):
    # The log change of a sum is a scalar convex combination. Recover that
    # weight by solving the one-dimensional equation rather than using shares.
    ch = np.log(pair[lag:]/pair[:-lag])
    rest = pair[:,1:].sum(1)
    combined = np.log(rest[lag:]/rest[:-lag])
    dif = ch[:,1]-ch[:,2]
    a = np.divide(combined-ch[:,2],dif,out=pair[:-lag,1]/rest[:-lag],where=dif!=0)
    qty = ch[:,0]-combined
    x,y = (qty if reference is None else reference)[mask],qty[mask]
    denom = np.std(x)*np.std(y)*len(x)
    factor = (x-x.mean())/denom
    coef = np.zeros_like(pair)
    for i,v in zip(np.where(mask)[0],factor,strict=True):
        for col,w in enumerate((1.,-a[i],a[i]-1.)):
            coef[i+lag,col] += v*w
            coef[i,col] -= v*w

    def change(q):
        r = np.log(q[lag:]/q[:-lag])
        u = r[:,0]-a*r[:,1]-(1.-a)*r[:,2]
        return float(factor@u[mask])
    return [len(x),float(factor@y),change(rate),change(rate-.5*np.sign(coef)),
            change(rate+.5*np.sign(coef))]


def local(root,out):
    summary = s.validate(read(s.OUT))
    require(summary==read(out/'audit.json'),'Frozen diagnostics')
    results = rows(out/'cuts.csv',summary['local_sha256']['cuts.csv'])
    edges = rows(out/'edges.csv',summary['local_sha256']['edges.csv'])
    require(len(results)==795 and len(edges)==156,'Rows')
    sources = {k:rows(root/name,sha) for k,(name,sha,*_) in s.c.PLAN['tables'].items()}
    for key,limits in s.c.PLAN['periods'].items():
        cal = months(*limits)
        data = [r for r in sources['routes'] if r['month'] in cal]
        q,u = [np.array([[float(r[j+suffix]) for j in s.c.ROUTES] for r in data])
               for suffix in ('_t','_pct')]
        grp = summary['windows'][key]
        for row in [r for r in results if r['period']==key]:
            j = int(row['lag'])
            price = None
            if row['source']!='quantity':
                rank = int(row['source'][5:])
                price = np.diff([math.log(float(r['spot']))-math.log(float(r['cpi']))
                                 for r in sources['clocks'] if r['month'] in cal and int(r['rank'])==rank])
            mask = np.array([row['drop'] not in (t0,t1)
                             for t0,t1 in zip(cal[:-j],cal[j:],strict=True)])
            check = verify_one(q,u,price,cal,j,mask)
            np.testing.assert_allclose(check,[float(row[k]) for k in ('n','total','rate','rate_lo','rate_hi')],
                                       rtol=0,atol=1e-10)
            for f,h in [('rate','residual'),('rate_lo','residual_hi'),('rate_hi','residual_lo')]:
                require(abs(float(row[f])+float(row[h])-check[1])<1.e-10,'Closure')
        # With integer rates all sign switch fractions have denominator no
        # larger than the largest absolute difference of changes.
        da,db,dc = np.diff(u,axis=0).T.astype(int)
        bound = int(max(1,max(abs(db-dc))))
        minimum = min(sum(((da>1)&(db*j+dc*(n-j)< -n))|
                          ((da< -1)&(db*j+dc*(n-j)>n)))
                      for n in range(1,bound+1) for j in range(n+1))
        require(minimum==grp['signs']['fixed_min'],'Ratio envelope')
        for row in [r for r in edges if r['period']==key]:
            t1,t0 = cal.index(row['end']),cal.index(row['start'])
            require(t1-t0==int(row['lag']),'Dates')
            change = lambda v: math.log(v[t1]/v[t0])
            ref = change(q[:,0])-change(q[:,1:].sum(1))
            require(abs(ref-float(row['relative']))<1.e-12 and
                    abs(ref-float(row['load'])-float(row['residual']))<1.e-12,'Edge')
    print('Independent rate, scale and price checks:',len(results),'contrasts,',len(edges),'edges')


class Split(unittest.TestCase):
    def test_certificate(self):
        v = s.validate(read(s.OUT))
        self.assertEqual((v['n_cuts'],v['n_edges']),(795,156))
        self.assertEqual(v['windows']['prior']['signs']['fixed_min'],5)

    def test_deletion_never_increases_n(self):
        v = deepcopy(read(s.OUT))
        v['windows']['routes']['quantity1']['n'] += 1
        with self.assertRaises(ValueError):
            s.validate(v)

    def test_identity_exact_and_flat_shares(self):
        q = np.array([[1.,3.,1.],[1.,6.,2.],[3.,6.,2.],[3.,5.,4.]])
        y,c = s.edge(q,1)
        np.testing.assert_allclose(c[:2],[[1,-.75,-.25]]*2,atol=1.e-14)
        np.testing.assert_allclose(y,[math.log(.5),math.log(3.),math.log(8/9)],atol=1.e-14)

    def test_exact_support_small_example(self):
        u = np.array([[53.,63.,33.],[43.,48.,31.],[44.,49.,35.]])
        c = np.array([[1.,-.3,-.7],[1.,-.7,-.3]])
        f = np.array([-4.,-2.])
        lo,_,hi = s.contribution(u,1,c,f)
        points = [np.sum(np.diff(np.log(u+np.reshape(a,u.shape)),axis=0)*c*f[:,None])
                  for a in itertools.product([-.5,.5],repeat=u.size)]
        np.testing.assert_allclose([min(points),max(points)],[lo,hi],rtol=0.,atol=1.e-13)

    def test_ties_not_classified(self):
        r = np.array([[50,50,50],[51,40,40],[49,41,41],[51,39,39]])
        b = s.signs(r)
        self.assertEqual((b['fixed_min'],b['moving_min']),(1,1))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()

