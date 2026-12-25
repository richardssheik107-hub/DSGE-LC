"""Independent reconstitution of #345 and its calendar accounting from dated fields."""
from collections import Counter
from copy import deepcopy
from datetime import date
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp216_dynamic as d, emp216_dynamic_tail as tail
from scripts.lc_evidence.record import digest, read, require, rows

PAIRS = list(zip(*np.triu_indices(6), strict=True))
LAGS = [(2,1), (0,0), (3,0), (1,1)]


def check_tables(mod, root):
    cert = mod.validate(read(mod.OUT))
    require(read(root/'audit.json')==cert, 'Corresponding local output')
    return cert, {k:rows(root/k, sig) for k,sig in cert['local_sha256'].items()}


def panel(log_price, data, fut):
    def log(key):
        return np.log([float(t[key]) for t in data])
    a,b,c = [log(k) for k in ('sc','mica','salt')]
    bc = np.logaddexp(b,c)
    return np.c_[np.diff(log_price-log('cpi')),np.diff(np.logaddexp(a,bc)),
                 np.diff(log('mysteel')),(log(fut)-log_price)[1:],np.diff(a-bc),np.diff(b-c)]


def raw(z, sel):
    idx = np.flatnonzero(np.diff(sel)==1)
    x = z[sel]
    V = np.cov(x.T)
    joint = np.cov(np.c_[x[idx],x[idx+1]].T)
    return np.r_[V[np.triu_indices(6)], [joint[a,b+6] for a,b in LAGS]]


def terms(z, sel):
    # Explicit intersection, never append neighboring observations across a gap.
    k = np.array(sorted(set(sel).intersection(set(sel-1))))
    p,b,q,i = z[k,0], z[k,3], z[k,1], z[k,2]
    pn,qn = z[k+1,0], z[k+1,1]
    g = np.cov(np.stack([p,b,q,i,pn,qn,pn-b]))
    return [g[0,4], g[1,4], g[2,5], g[3,5], g[0,1], g[0,6], g[1,1], g[1,6]]


def polynomials(mid, width, sel, sd):
    """Rebuild raw moments with explicit current and previous-month loadings."""
    n = len(mid)+1
    Z = np.zeros((len(mid),6,n+1))
    Z[:,:,0] = mid
    for j in range(n-1):
        Z[j,0,j+1] = -width[j]
        Z[j,0,j+2] = width[j+1]
        Z[j,3,j+2] = -width[j+1]
    Z = (Z/sd[:,None])[sel]
    t = np.flatnonzero(np.diff(sel)==1)
    def product_matrix(a,b):
        A = a.T@b-np.outer(a.sum(0),b.sum(0))/len(a)
        return (A+A.T)/(2.*(len(a)-1))
    return np.stack([product_matrix(Z[:,i],Z[:,j]) for i,j in PAIRS]+
                    [product_matrix(Z[t,i],Z[t+1,j]) for i,j in LAGS])


def cap(Z):
    # Separate each single-coordinate interval from the pair terms.
    diag = np.diag(Z)[1:]
    lin = 2*Z[0,1:]
    stationary = np.divide(-.5*lin,diag,out=np.zeros_like(diag),where=diag!=0.)
    u = stationary.clip(-1.,1.)
    univariate = np.maximum(diag+abs(lin), diag*u*u+lin*u)
    return Z[0,0]+univariate.sum()+2.*abs(Z[1:,1:][np.tril_indices(len(diag),-1)]).sum()


def check_profiles(layers, cert, tables):
    rules = read(d.v.OUT)['reports']+read(d.lag.OUT)['reports']
    bounds, values = {}, {}
    for name, key, items in [('bounds.csv','index',bounds), ('terms.csv','term',values)]:
        for r in tables[name]:
            k = r['period'],int(r['rank']),r['quote'],int(r['omit']),r[key]
            require(k not in items, 'No duplicate check')
            items[k] = r
    rng = np.random.default_rng(d.PLAN['seed'])
    gap_error, terms_error = 0., 0.
    checks = 0
    for period,n in [('prior',22),('extended',26)]:
        sd = np.array(cert['frozen_scales'][period])
        active = [i for i,r in enumerate(rules) if r['period']==period and r['result']=='separated']
        for rank in range(1,15 if n==22 else 11):
            dates = [t for t in layers if int(t['rank'])==rank][:n]
            y1, y2 = np.log([[float(t[j]) for t in dates] for j in ('spot','p216_lc_battery_wind')])
            mid, half = (y1+y2)/2., (y2-y1)/2.
            for quote in ('close','settle'):
                paths = [panel(q, dates, quote) for q in [y1, y2, mid+rng.uniform(-1.,1.,n)*half]]
                center = panel(mid, dates, quote)
                for omit in range(-1,n):
                    tag = period, rank, quote, omit
                    keep = np.array([i for i in range(n-1) if omit not in [i,i+1]])
                    direct = np.stack([raw(z/sd, keep) for z in paths])
                    factors = np.stack([terms(z,keep) for z in paths])
                    for t,k in enumerate(d.FIELDS):
                        r = values.pop((*tag,k))
                        orig, wind = float(r['original']),float(r['wind'])
                        terms_error = max(terms_error,abs(orig-factors[0,t]),abs(wind-factors[1,t]))
                        require(float(r['lower'])<=factors[:,t].min()+1.e-11 and
                                float(r['upper'])>=factors[:,t].max()-1.e-11 and
                                int(r['pairs'])==int(sum(np.diff(keep)==1)), 'Direct lag record')
                    G = polynomials(center, half, keep, sd)
                    for j in active:
                        r = rules[j]
                        if r['target']=='primary' and (rank!=10 or quote!='close' or omit!=-1):
                            continue
                        z = bounds.pop((*tag,str(j)))
                        count = 4 if r['block']=='market' else 6
                        ix = [k for k,(a,b) in enumerate(PAIRS) if b<count]
                        if r['block']=='dynamic':
                            ix.extend(range(21,25))
                        diag = [PAIRS.index((l,l)) for l in range(count)]
                        weights = np.array(r['weight'])
                        if 'mask' in r:
                            for b in range(4):
                                if not r['mask'] & (1<<b):
                                    weights[21+b] = 0.
                        model = min(r['report'],r['spectral'])
                        test = model-direct[:,ix]@weights/direct[:,diag].mean(1)
                        D = G[diag].mean(0)
                        Q = np.tensordot(weights,G[ix], axes=1)-model*D
                        bound = cap(Q)
                        require(-cap(-D)>0, 'Bounded away from zero')
                        lower = -bound/(cap(D) if bound<=0. else -cap(-D))
                        attainable = mid+half*np.where(Q[0,1:]>=0,1.,-1.)
                        direct_switch = raw(panel(attainable,dates,quote)/sd, keep)
                        switch = model-direct_switch[ix]@weights/direct_switch[diag].mean()
                        gap_error = max(gap_error, abs(switch-float(z['switch'])),
                                        abs(test[0]-float(z['original'])),
                                        abs(test[1]-float(z['wind'])),abs(lower-float(z['interval'])))
                        require(lower<=min(test.min(),switch)+1.e-9, 'All feasible quote profiles')
                        checks += 1
    require(len(bounds)==len(values)==0 and checks==cert['comparison_rows'] and
            gap_error<1.e-9 and terms_error<1.e-10, 'Independent source replay')
    print('Verified fixed directions, four feasible paths, lag terms',
          checks, 4*checks, cert['term_rows'], 'max errors', gap_error, terms_error, flush=True)


def accounting(layers, data):
    # No output or inventory is multiplied by the number of market quote profiles.
    items = {(int(r['rank']),r['quote'],r['source'],r['term'],r['month']):r
             for r in data['updates.csv']}
    switches = {(r['period'],int(r['rank']),r['quote']):r for r in data['switches.csv']}
    error = 0.
    for rank in range(1,11):
        records = [t for t in layers if int(t['rank'])==rank]
        p, w = np.log([[float(t[k]) for t in records] for k in ('spot','p216_lc_battery_wind')])
        for quote in ('close','settle'):
            for source, x in [('original',p),('wind',w)]:
                y = panel(x, records, quote)
                prev = np.array(terms(y[:21], np.arange(21)))
                for n in range(23,27):
                    u = terms(y[:n-1], np.arange(n-1))
                    for j,f in enumerate(d.FIELDS):
                        r = items.pop((rank, quote, source, f, records[n-1]['month']))
                        error = max(error,abs(float(r['level'])-u[j]),
                                    abs(float(r['change'])-u[j]+prev[j]))
                    prev = u
            mid = panel((p+w)/2., records, quote)
            for period,n in [('prior',22),('extended',26)]:
                G = polynomials(mid[:n-1],(w[:n]-p[:n])/2.,np.arange(n-1),np.ones(6))
                r = switches.pop((period,rank,quote))
                sign = np.where(G[22,0,1:]<0.,-1.,1.)
                for name, u in [('up',sign),('down',-sign)]:
                    spot = np.where(u>0,w[:n],p[:n])
                    y = panel(spot,records[:n],quote)
                    own = np.cov(y[:-1,0],y[1:,0])[0,1]
                    error = max(error, abs(own-float(r[name])))
    require(not items and not switches, 'Every added month')
    qs = np.array([[float(r[c]) for c in ('sc','mica','salt')] for r in records])
    h = [date.fromisoformat(r['month']+'-01') for r in records]+[date(2026,7,1)]
    days = np.array([(y-x).days for x,y in zip(h[:-1],h[1:],strict=True)])
    routes = {(r['period'],int(r['omit']),r['metric']):r for r in data['routes.csv']}
    for row in data['calendar.csv']:
        n = 22 if row['period']=='prior' else 26
        omit = int(row['omit'])
        ii = np.array([j for j in range(n-2) if omit not in (j,j+1,j+2)])
        def cov(a,b):
            return np.cov(a[ii], b[ii+1])[0,1]
        day = np.diff(np.log(days))
        rate = np.diff(np.log(qs.sum(1)/days))
        for label, a, b in [('rate_days',rate,day),('days_rate',day,rate),('days',day,day)]:
            error = max(error, abs(float(row[label])-cov(a,b)))
        for mode, v0 in [('monthly',qs),('daily',qs/days[:,None])]:
            r = routes.pop((row['period'],omit,mode))
            total = v0.sum(1)
            growth = np.log(total[1:]/total[:-1])
            error = max(error, abs(float(row[mode])-cov(growth,growth)))
            d0 = np.diff(total)/total[:-1]
            scale = np.divide(np.log1p(d0), d0, out=np.ones_like(d0), where=d0!=0)
            seq = (np.diff(v0,axis=0)/total[:-1,None])*scale[:,None]
            for a,b in product(range(3),repeat=2):
                j = tail.ROUTES[a]+'_'+tail.ROUTES[b]
                error = max(error,abs(float(r[j])-cov(seq[:,a],seq[:,b])))
    require(not routes and error<1.e-10, 'Calendar, routes, adjacent pairs')
    print('Verified monthly increments, day count and route accounting', error)


def local(join, root, extra):
    cert, tables = check_tables(d, root)
    _, more = check_tables(tail, extra)
    levels = rows(join/'clocks.csv',read(d.s.layer.OUT)['local_sha256']['clocks.csv'])
    check_profiles(levels, cert, tables)
    accounting(levels, more)


class Dynamic(unittest.TestCase):
    def test_coverage(self):
        cert = d.validate(read(d.OUT))
        tail.validate(read(tail.OUT))
        self.assertEqual(cert['comparison_rows'], 15197)
        self.assertEqual(cert['term_rows'], 9472)
        self.assertEqual(Counter(r['fixed_direction'] for r in cert['checks']),
                         Counter(certified=57,witness=1))

    def test_false_promotion(self):
        x = deepcopy(read(d.OUT))
        x['checks'][0]['interval'] = x['checks'][0]['original']+.1
        with self.assertRaises(ValueError):
            d.validate(x)

    def test_vertex_and_feasible_paths(self):
        q = np.array([[0.,.25],[.25,-1.]])
        self.assertAlmostEqual(d.upper(q),.0625)
        rng = np.random.default_rng(50)
        for _ in range(6):
            Q = rng.normal(size=(8,8))
            z = np.c_[np.ones(500),rng.uniform(-1.,1.,(500,7))]
            self.assertGreaterEqual(d.upper(Q),np.max(((z@Q)*z).sum(1)))

    def test_adjacent_pairs_and_zeros(self):
        rng = np.random.default_rng(149)
        X = np.zeros((15,6,17))
        X[:,:,0] = rng.normal(size=(15,6))
        X[:,[0,3],1:] = rng.normal(size=(15,2,16))
        keep = np.array([0,1,2,5,6,7,8,10,12,13,14])
        G = d.parts(X,keep)
        u = np.r_[1.,rng.uniform(-1.,1.,16)]
        np.testing.assert_allclose([u@A@u for A in G.values()],terms(X@u,keep),atol=1.e-12)
        self.assertEqual(d.sign(0.),0)

    def test_constant_quantity(self):
        q = np.array([[3.,5.,2.],[4.,4.,2.],[3.,5.,4.]])
        y = tail.contributions(q)
        np.testing.assert_allclose(y[0],[.1,-.1,0.])
        np.testing.assert_allclose(y.sum(1),np.diff(np.log(q.sum(1))),atol=1.e-14)

    def test_updates(self):
        a = np.arange(24.)
        b = np.sin(a)
        for n,(v,step) in enumerate(tail.updates(a,b),21):
            self.assertAlmostEqual(v,np.cov(a[:n],b[:n])[0,1])
            self.assertAlmostEqual(v-step,np.cov(a[:n-1],b[:n-1])[0,1])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
